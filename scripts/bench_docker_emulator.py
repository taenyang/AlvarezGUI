#!/usr/bin/env python3
"""Benchmark warm, disposable Emulator slots without contacting the scheduler or a model."""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Barrier, Lock

from alvarezgui.node_agent.android_world_tasks import DOCKER_TASKS, task_registry
from alvarezgui.node_agent.docker_emulator import DockerEmulatorConfig, DockerEmulatorRuntime, DockerEmulatorSlot

LABEL = "docker-emulator-pilot"


def slot_from_inspect(info: dict) -> DockerEmulatorSlot:
    # Don't inherit worker.env: the benchmark changes app state and freezes every slot on exit.
    if (info["Config"].get("Labels") or {}).get("alvarez.experiment") != LABEL:
        raise ValueError(f"{info['Name']} is not a disposable benchmark container")
    ports = info["NetworkSettings"]["Ports"]["5000/tcp"]
    if len(ports) != 1 or ports[0]["HostIp"] != "127.0.0.1":
        raise ValueError("publish the HTTP API on loopback only")
    return DockerEmulatorSlot(info["Name"].lstrip("/"), f"http://127.0.0.1:{int(ports[0]['HostPort'])}")


def cpu_seconds(pid: int) -> float | None:
    """Container CPU, including adb, QEMU and the AndroidWorld server; not Docker CLI or the worker."""
    try:
        for line in Path(f"/proc/{pid}/cgroup").read_text().splitlines():
            _, controllers, path = line.split(":", 2)
            root = Path("/sys/fs/cgroup")
            if path == "/":
                continue
            if "cpuacct" in controllers.split(","):
                return int((root / "cpuacct" / path.lstrip("/") / "cpuacct.usage").read_text()) / 1e9
            if not controllers:
                stats = (root / path.lstrip("/") / "cpu.stat").read_text()
                return int(dict(line.split() for line in stats.splitlines())["usage_usec"]) / 1e6
    except OSError:
        pass
    return None


def pss_mib(name: str) -> float | None:
    top = subprocess.check_output(["docker", "top", name, "-eo", "pid,comm"], text=True).splitlines()[1:]
    total = 0
    for line in top:
        pid, comm = line.split(None, 1)
        if comm.startswith("kvm-"):
            continue
        try:
            for field in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
                if field.startswith("Pss:"):
                    total += int(field.split()[1])
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError:
            return None
    return round(total / 1024, 1) if total else None


def summary(samples: list[float]) -> dict:
    values = sorted(samples)
    return {"n": len(values), **{f"p{q}_ms": round(values[math.ceil(q * len(values) / 100) - 1], 2)
                                for q in (50, 95)}}


class TimedRuntime(DockerEmulatorRuntime):
    def __init__(self, config):
        super().__init__(config)
        self.samples = defaultdict(list)
        self.lock = Lock()

    @contextmanager
    def measure(self, key):
        start = time.perf_counter()
        yield
        elapsed = (time.perf_counter() - start) * 1000
        with self.lock:
            self.samples[key].append(elapsed)

    def _request(self, method, path, **kwargs):
        with self.measure(path):
            return super()._request(method, path, **kwargs)

    def _docker(self, *args, **kwargs):
        with self.measure("docker." + args[0]):
            return super()._docker(*args, **kwargs)

    def _capture_png(self, sandbox_id, screenshot):
        screen = self._screens.get(sandbox_id)
        source = "adb" if screen is None else "transition" if screen.transition else "grpc"
        with self.measure("capture"), self.measure(f"capture.{source}"):
            image = super()._capture_png(sandbox_id, screenshot)
        if self.config.grpc_screenshot and sandbox_id not in self._screens:
            raise RuntimeError("unexpected gRPC failure; refusing to report degraded timings")
        return image

    def _foreground_package(self, sandbox_id):
        with self.measure("foreground"):
            return super()._foreground_package(sandbox_id)

    def _set_screen(self, sandbox_id, screen):
        with self.measure("set_screen"):
            return super()._set_screen(sandbox_id, screen)


def episode(runtime, sid, task, steps, barrier):
    try:
        with runtime.measure("create"):
            runtime.create(sid)
        try:
            with runtime.measure("initialize"):
                runtime.initialize_task(sid, "android_world", f"android_world:{task}:1000000", "")
            barrier.wait(timeout=180)
            started = time.perf_counter()
            for _ in range(steps):
                # Fixed point in the empty SMS list, away from the search bar / IME.
                # This is a throughput test, not a policy score.
                with runtime.measure("step"):
                    with runtime.measure("observe"):
                        obs = runtime.observe(sid)
                        if task == "SimpleSmsSend" and obs.get("foreground_package") != "com.simplemobiletools.smsmessenger":
                            raise RuntimeError(f"unexpected SMS foreground: {obs.get('foreground_package')}")
                    with runtime.measure("pause"):
                        runtime.pause(sid)
                    with runtime.measure("resume"):
                        runtime.resume(sid)
                    with runtime.measure("tap"):
                        runtime.execute(sid, {"type": "tap", "x": 500, "y": 500})
            finished = time.perf_counter()
            barrier.wait(timeout=180)
            with runtime.measure("terminate"):
                runtime.observe(sid)
                runtime.pause(sid)
                runtime.resume(sid)
                runtime.execute(sid, {"type": "terminate", "reason": "benchmark"})
                runtime.observe(sid)
            return started, finished
        finally:
            with runtime.measure("destroy"):
                runtime.destroy(sid)
    except Exception:
        barrier.abort()
        raise


def benchmark(infos, task, steps, rounds, transport):
    slots = tuple(slot_from_inspect(info) for info in infos)
    n = len(slots)
    if len(set(slots)) != n:
        raise ValueError("duplicate benchmark container")
    for slot, info in zip(slots, infos):
        if not info["State"]["Running"]:
            raise ValueError(f"{slot.container_name} is stopped; prepare the pool first")
        if not info["State"]["Paused"]:
            subprocess.run(["docker", "pause", slot.container_name], check=True, capture_output=True)
    before = [cpu_seconds(info["State"]["Pid"]) for info in infos]
    elapsed = 0.0
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(n) as pool:
        runtime = TimedRuntime(DockerEmulatorConfig("docker", Path(tmp), slots=slots, grpc_screenshot=transport == "grpc"))
        for r in range(rounds):
            barrier = Barrier(n)
            futures = [pool.submit(episode, runtime, f"bench-{r}-{i}", task, steps, barrier) for i in range(n)]
            intervals = [f.result() for f in futures]
            elapsed += max(end for _, end in intervals) - min(start for start, _ in intervals)
    after = [cpu_seconds(info["State"]["Pid"]) for info in infos]
    cpu = None if None in before + after else round(sum(after) - sum(before), 2)
    return {"slots": n, "task": task, "transport": transport, "rounds": rounds, "steps_per_episode": steps,
            "steps_per_second": round(steps * n * rounds / elapsed, 2), "episode_batch_cpu_s": cpu,
            "paused_pss_mib": [pss_mib(s.container_name) for s in slots],
            "timings": {k: summary(v) for k, v in sorted(runtime.samples.items())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("containers", nargs="+", help=f"dedicated containers labeled alvarez.experiment={LABEL}")
    parser.add_argument("--task", choices=sorted(DOCKER_TASKS), default="SimpleSmsSend")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--transport", choices=("adb", "grpc"), default="adb")
    args = parser.parse_args()
    if args.steps < 1 or args.rounds < 1:
        parser.error("steps and rounds must be positive")
    infos = json.loads(subprocess.check_output(["docker", "inspect", "--type", "container", "--", *args.containers]))
    task_registry()  # don't include the one-time local SDK import in task initialization
    print(json.dumps(benchmark(infos, args.task, args.steps, args.rounds, args.transport)))


if __name__ == "__main__":
    main()
