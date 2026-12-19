"""Run mixed AndroidWorld workloads in fresh, disposable Golden AVD pools (no worker or model)."""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

from alvarezgui.node_agent.android_world_tasks import task_registry
from alvarezgui.node_agent.docker_emulator import DockerEmulatorConfig, DockerEmulatorRuntime, DockerEmulatorSlot
from alvarezgui.node_agent.emulator_template import metadata, prefetch

if __package__:
    from . import build_emulator_template as builder
    from .bench_docker_emulator import cpu_seconds, pss_mib, summary
else:
    import build_emulator_template as builder
    from bench_docker_emulator import cpu_seconds, pss_mib, summary

TASKS = (
    "SimpleSmsSend", "CameraTakePhoto", "SystemWifiTurnOff", "OpenAppTaskEval",
    "SimpleSmsReply", "CameraTakeVideo", "MarkorCreateNoteAndSms", "SystemBluetoothTurnOff",
    "SimpleSmsResend", "TurnOffWifiAndTurnOnBluetooth", "SimpleSmsSendClipboardContent", "CameraTakePhoto",
    "SimpleSmsReplyMostRecent", "TurnOnWifiAndOpenApp", "SimpleSmsSendReceivedAddress", "CameraTakeVideo",
)


def resources(cid: str) -> dict:
    pid = int(builder.docker("inspect", "-f", "{{.State.Pid}}", cid))
    # Includes all private AVD files but not the shared read-only backing or linked RAM.
    path = Path(f"/proc/{pid}/root{builder.AVD_PATH}")
    size = int(subprocess.check_output(["du", "-sk", path]).split()[0])
    qemu = next(int(line.split()[0]) for line in builder.docker("top", cid, "-eo", "pid,comm").splitlines()
                if "qemu-system" in line)
    proc = Path(f"/proc/{qemu}")
    dirty = next(int(line.split()[1]) for line in (proc / "smaps_rollup").read_text().splitlines()
                 if line.startswith("Private_Dirty:"))
    io = dict(line.split(": ") for line in (proc / "io").read_text().splitlines())
    return {"pss_mib": pss_mib(cid), "avd_mib": round(size / 1024, 2), "cpu_s": cpu_seconds(pid),
            "qemu_private_dirty_mib": round(dirty / 1024, 2), "qemu_read_bytes": int(io["read_bytes"]),
            "qemu_write_bytes": int(io["write_bytes"]), "pid": pid}


def run_level(target: Path, count: int, rounds: int, steps: int, report, *, elastic: bool = False) -> None:
    manifest = metadata(target)
    prefix = "avd-mixed-" + uuid.uuid4().hex[:10]
    cids = {}

    def launch(i):
        name = f"{prefix}-{i}"
        cid = builder.start(manifest["image"], name, 0, template=target, boot_id=manifest["boot_id"])
        cids[i] = cid
        url = "http://" + builder.docker("port", cid, "5000/tcp")
        builder.wait_health(cid, url, 180)
        return DockerEmulatorSlot(name, url)

    def record(**fields):
        row = {"count": count, **fields}
        print(json.dumps(row), file=report, flush=True)
        print({k: v for k, v in row.items() if k not in ("resources", "tasks")}, flush=True)

    try:
        with ThreadPoolExecutor(count) as pool, tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            start = time.monotonic()
            if elastic:
                runtime = DockerEmulatorRuntime(DockerEmulatorConfig(
                    "docker", Path(tmp), elastic=True, template_dir=target, golden_reset=True, capacity=count,
                ))
                manager = runtime.pool
                manager.start(prefix)
                stack.callback(manager.close)
                # Exercise normal admission and the startup limit, then measure the same warm
                # cohort on every round. A replacement must not hide a failed device.
                slots = tuple(pool.map(lambda _: manager.acquire(), range(count)))
                ids = [slot.container_name for slot in slots]
                for slot in slots:
                    manager.release(slot, bad=False)
                ready = time.monotonic() - start
            else:
                slots = tuple(pool.map(launch, range(count)))
                ready = time.monotonic() - start
                ids = [cids[i] for i in range(count)]
                list(pool.map(lambda cid: builder.docker("pause", cid), ids))
                runtime = DockerEmulatorRuntime(DockerEmulatorConfig(
                    "docker", Path(tmp), slots=slots, golden_reset=True,
                ))
            before = list(pool.map(resources, ids))
            record(event="ready", seconds=round(ready, 3), resources=before, elastic=elastic)
            for iteration in range(rounds):
                cases = [{"task": TASKS[(iteration * count + i) % len(TASKS)], "sid": f"b{iteration}-{i}"}
                         for i in range(count)]

                def prepare(case):
                    sid = case["sid"]
                    start = time.monotonic()
                    runtime.create(sid)
                    case["slot"] = runtime._slot_for[sid].container_name
                    case["restore_ms"] = round((time.monotonic() - start) * 1000, 1)
                    result = runtime._adb(sid, "shell", f"test ! -e /data/local/tmp/avd_mixed && "
                                          f"echo {sid} >/data/local/tmp/avd_mixed && echo clean")
                    if result.strip() != b"clean":
                        raise RuntimeError("disk marker survived reset or could not be written")
                    start = time.monotonic()
                    runtime.initialize_task(sid, "android_world", f"android_world:{case['task']}:1000000", "")
                    case["init_ms"] = round((time.monotonic() - start) * 1000, 1)

                def interact(case):
                    sid = case["sid"]
                    case["steps_ms"] = []
                    for _ in range(steps):
                        start = time.monotonic()
                        obs = runtime.observe(sid)
                        if (obs["screen_width"], obs["screen_height"]) != (1080, 2400):
                            raise RuntimeError("wrong screen size")
                        runtime.pause(sid)
                        runtime.resume(sid)
                        # A short vertical gesture, not a send button or a policy answer.
                        runtime.execute(sid, {"type": "swipe", "x1": 500, "y1": 600,
                                              "x2": 500, "y2": 450, "duration_ms": 150})
                        case["steps_ms"].append(round((time.monotonic() - start) * 1000, 1))

                def finish(case):
                    sid = case["sid"]
                    if runtime._adb(sid, "shell", "cat /data/local/tmp/avd_mixed").strip() != sid.encode():
                        raise RuntimeError("cross-slot marker mismatch")
                    runtime.execute(sid, {"type": "terminate", "reason": "benchmark"})
                    runtime.observe(sid)

                def phase(operation):
                    def attempt(case):
                        if "error" in case:
                            return
                        try:
                            operation(case)
                        except Exception as exc:
                            case["error"] = f"{operation.__name__}: {exc}"[:300]
                    started = time.monotonic()
                    list(pool.map(attempt, cases))
                    return round(time.monotonic() - started, 3)

                def release(case):
                    if "slot" not in case:
                        return
                    try:
                        runtime.destroy(case["sid"])
                    except Exception as exc:
                        case["cleanup_error"] = str(exc)[:300]

                try:
                    setup_s = phase(prepare)
                    pids = [i["pid"] for i in before]
                    cpu_start = list(map(cpu_seconds, pids))
                    step_s = phase(interact)
                    cpu_end = list(map(cpu_seconds, pids))
                    finish_s = phase(finish)
                finally:
                    list(pool.map(release, cases))
                if elastic and {case.get("slot") for case in cases} != set(ids):
                    record(event="cohort_changed", iteration=iteration, tasks=cases, stats=manager.stats())
                    raise RuntimeError("elastic devices changed during soak; see report")
                after = list(pool.map(resources, ids))
                samples = [ms for case in cases for ms in case.get("steps_ms", [])]
                errors = [c for c in cases if "error" in c or "cleanup_error" in c]
                cpu_per_step = None
                if samples and None not in cpu_start + cpu_end and pids == [i["pid"] for i in after]:
                    cpu_per_step = round((sum(cpu_end) - sum(cpu_start)) / len(samples), 3)
                before = after
                record(event="round", iteration=iteration, tasks=cases, resources=after, errors=errors,
                       container_cpu_s_per_step=cpu_per_step,
                       prepare_s=setup_s, interact_s=step_s, finish_s=finish_s,
                       steps=summary(samples) if samples else None,
                       steps_per_second=round(len(samples) / step_s, 2) if samples else None)
                # Never queue more work on a degraded pool or silently replace missing samples.
                if errors:
                    raise RuntimeError(f"{len(errors)} failed episodes at concurrency {count}; see report")
    finally:
        for cid in cids.values():
            builder.docker("rm", "-f", cid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--prefetch", action="store_true")
    parser.add_argument("--elastic", action="store_true", help="use the Worker pool manager with a COW template")
    args = parser.parse_args()
    if min(args.levels) < 1 or max(args.levels) > len(TASKS) or min(args.steps, args.rounds) < 1:
        parser.error("use 1–16 slots and positive steps/rounds")
    target = args.target.resolve()
    task_registry()
    with args.report.open("x") as report:
        if args.prefetch:
            start = time.monotonic()
            size = prefetch(target)
            print(json.dumps({"event": "prefetch", "bytes": size, "seconds": time.monotonic() - start}),
                  file=report, flush=True)
        for count in args.levels:
            run_level(target, count, args.rounds, args.steps, report, elastic=args.elastic)


if __name__ == "__main__":
    main()
