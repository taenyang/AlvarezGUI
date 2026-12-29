"""Worker-owned Golden AVDs. Docker operations never hold the admission lock."""
from __future__ import annotations

import hashlib
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING
from uuid import uuid4

from alvarezgui.node_agent.emulator_template import COW_FORMAT, container_args, golden_args, metadata
from alvarezgui.node_agent.runtime import RuntimeOperationError

if TYPE_CHECKING:
    from alvarezgui.node_agent.emulator import EmulatorRuntime

log = logging.getLogger(__name__)
OWNER = "alvarez.emulator.worker"


@dataclass(frozen=True, slots=True)
class EmulatorSlot:
    container_name: str
    base_url: str


class EmulatorPool:
    def __init__(self, runtime: EmulatorRuntime):
        self.runtime = runtime
        cfg = runtime.config
        if not cfg.golden_reset or cfg.template_dir is None or cfg.slots:
            raise ValueError("elastic Emulator requires Golden reset, a COW template and no static slots")
        if not (0 <= cfg.min_warm <= cfg.max_instances and 1 <= cfg.capacity <= cfg.max_instances
                and cfg.start_limit >= 1 and cfg.idle_seconds >= 0):
            raise ValueError("invalid elastic Emulator capacity, warm reserve, startup limit or timeout")
        self.template = cfg.template_dir.resolve()
        self.manifest = metadata(self.template)
        if self.manifest.get("format") != COW_FORMAT:
            raise ValueError("elastic Emulator requires a COW template")
        self.capacity = cfg.capacity
        self.condition = threading.Condition()
        self.idle: dict[EmulatorSlot, float] = {}
        self.active: set[EmulatorSlot] = set()
        self.retiring: dict[str, float] = {}
        self.waiting = self.starting = 0
        self.teacher_waiting = 0
        self.retry_at = 0.0
        self.error = ""
        self.stopping = False
        self.thread: threading.Thread | None = None
        self.boot_limit = threading.BoundedSemaphore(cfg.start_limit)

    def start(self, node_id: str) -> None:
        import fcntl

        if self.thread is not None or self.stopping:
            raise RuntimeOperationError("elastic Emulator pool cannot be started twice")
        state = self.runtime.config.state_dir.resolve()
        self.owner = hashlib.sha256(f"{state}\0{node_id}".encode()).hexdigest()[:24]
        self.prefix = f"alvarez-avd-{self.owner}-"
        guard = (state / f"emulator-{self.owner}.lock").open("a")
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for cid in self._owned():
                log.warning("Removing stale Emulator %s", cid)
                self.runtime._docker("rm", "-f", cid)
            self.thread = threading.Thread(target=self._manage, daemon=True, name="emulator-pool")
            self.thread.start()
        except BaseException:
            guard.close()
            raise
        self.guard = guard

    def _owned(self, exact: str | None = None) -> list[str]:
        result = self.runtime._docker("ps", "-a", "--no-trunc", "--filter", f"label={OWNER}={self.owner}",
                                      "--format", "{{.ID}} {{.Names}}")
        ids = []
        for line in result.stdout.decode().splitlines():
            cid, name = line.split()
            if (re.fullmatch(r"[0-9a-f]{64}", cid) and re.fullmatch(self.prefix + r"[0-9a-f]{32}", name)
                    and (exact is None or exact == name)):
                ids.append(cid)
        return ids

    def resize(self, capacity: int) -> None:
        if not 1 <= capacity <= self.runtime.config.max_instances:
            raise ValueError("invalid elastic Emulator capacity")
        with self.condition:
            self.capacity = capacity
            self.condition.notify_all()

    def stats(self) -> dict[str, int]:
        with self.condition:
            used = len(self.active) + len(self.idle) + self.starting + len(self.retiring)
            return dict(capacity=self.capacity, active=len(self.active), warm=len(self.idle), starting=self.starting,
                        retiring=len(self.retiring), cold=max(0, self.capacity - used), waiting=self.waiting,
                        teacher_waiting=self.teacher_waiting)

    def acquire(self, *, teacher: bool = False, interactive: bool = False) -> EmulatorSlot:
        # Evaluation consumers go first. A recorder must fail within its startup
        # timeout rather than hold an abandoned worker thread waiting for a slot.
        deadline = time.monotonic() + 45
        with self.condition:
            self.waiting += 1
            self.teacher_waiting += int(teacher)
            self.condition.notify_all()
            try:
                while True:
                    if self.stopping or self.thread is None or not self.thread.is_alive():
                        raise RuntimeOperationError("elastic Emulator worker is not running")
                    if interactive and len(self.active) >= self.capacity:
                        raise RuntimeOperationError("Emulator 实测名额已满，请先销毁空闲手机")
                    if teacher and time.monotonic() >= deadline:
                        raise RuntimeOperationError('teacher slot admission timeout')
                    if len(self.active) < self.capacity and (not teacher or self.waiting == self.teacher_waiting):
                        if self.idle:
                            slot, _ = self.idle.popitem()
                            self.active.add(slot)
                            return slot
                        if not self.starting and self.error and time.monotonic() < self.retry_at:
                            # A single transient port allocation failure used to fail every
                            # queued trial during cooldown. Wait for a fresh container instead.
                            if ('driver failed programming external connectivity' not in self.error
                                    or time.monotonic() >= deadline):
                                raise RuntimeOperationError(self.error)
                    self.condition.wait(timeout=5)
            finally:
                self.waiting -= 1
                self.teacher_waiting -= int(teacher)
                self.condition.notify_all()
                self.condition.notify_all()

    def release(self, slot: EmulatorSlot, *, bad: bool) -> None:
        with self.condition:
            self.active.remove(slot)
            if bad or self.stopping:
                self.retiring[slot.container_name] = 0
            else:
                self.idle[slot] = time.monotonic()
            self.condition.notify_all()

    def endpoint(self, cid: str) -> EmulatorSlot:
        host = self.runtime._docker("port", cid, "5000/tcp").stdout.decode().strip()
        if not re.fullmatch(r"127\.0\.0\.1:[0-9]+", host):
            raise RuntimeOperationError("expected a single loopback Emulator endpoint")
        return EmulatorSlot(cid, f"http://{host}")

    def refresh_endpoint(self, slot: EmulatorSlot) -> EmulatorSlot:
        # Docker assigns another ephemeral loopback port on restart. The immutable
        # container ID stays the same; never send a health/task request to the old port.
        replacement = self.endpoint(slot.container_name)
        with self.condition:
            self.active.remove(slot)
            self.active.add(replacement)
        return replacement

    def _launch(self) -> None:
        name = self.prefix + uuid4().hex
        cid = None
        slot = None
        failure = ""
        docker = self.runtime._docker
        try:
            with self.boot_limit:
                if self.stopping:
                    return
                result = docker("create", *container_args(name, 0), "--label", f"{OWNER}={self.owner}",
                                *golden_args(self.template, self.manifest))
                raw = result.stdout.decode().strip()
                if not re.fullmatch(r"[0-9a-f]{64}", raw):
                    raise RuntimeOperationError("invalid Docker container ID")
                cid = raw
                docker("start", cid)
                candidate = self.endpoint(cid)
                self.runtime._wait_ready(candidate.base_url)
                docker("pause", cid)
                slot = candidate
        except Exception as exc:
            failure = f"elastic Emulator startup failed: {exc}"
            log.warning("%s: %s", name, failure)
            if cid is None:  # A lost create response is not proof that Docker created nothing.
                try:
                    cid = next(iter(self._owned(name)), None)
                except Exception:
                    log.exception("Could not reconcile %s", name)
        finally:
            with self.condition:
                self.starting -= 1
                if slot is not None:
                    self.idle[slot] = time.monotonic()
                elif cid is not None:
                    self.retiring[cid] = 0
                if failure:
                    self.error, self.retry_at = failure, time.monotonic() + 5
                self.condition.notify_all()

    def _manage(self) -> None:
        cfg = self.runtime.config
        check_at = time.monotonic() + 10
        with ThreadPoolExecutor(max_workers=cfg.start_limit, thread_name_prefix="avd-boot") as launches:
            while True:
                with self.condition:
                    now = time.monotonic()
                    target = 0 if self.stopping else self.capacity
                    space = max(0, target - len(self.active))
                    reserve = min(space, cfg.min_warm + self.waiting) if target else 0
                    while self.idle:
                        oldest = next(iter(self.idle))
                        if len(self.idle) <= space and (len(self.idle) <= reserve or
                                                       now - self.idle[oldest] < cfg.idle_seconds):
                            break
                        del self.idle[oldest]
                        self.retiring[oldest.container_name] = 0
                    # Count even a failed removal against the hard cap until Docker confirms it is gone.
                    needed = min(reserve, space - len(self.retiring)) - len(self.idle) - self.starting
                    if now >= self.retry_at:
                        for _ in range(min(needed, cfg.start_limit - self.starting)):
                            self.starting += 1
                            launches.submit(self._launch)
                    cid = next((key for key, retry in self.retiring.items() if retry <= now), None)
                    if cid is None:
                        if self.stopping and not self.starting:
                            return
                        if now < check_at or not self.idle:
                            self.condition.wait(timeout=1)
                            continue
                        check_at = now + 10
                        candidates = dict(self.idle)
                if cid is None:
                    self._check_idle(candidates)
                    continue
                try:
                    result = self.runtime._docker("rm", "-f", cid, check=False)
                    if result.returncode and cid in self._owned():
                        raise RuntimeOperationError(f"could not remove {cid}")
                except Exception as exc:
                    log.warning("Emulator removal failed: %s", exc)
                    with self.condition:
                        self.error = str(exc)
                        self.retry_at = self.retiring[cid] = time.monotonic() + 5
                        self.condition.notify_all()
                else:
                    with self.condition:
                        del self.retiring[cid]
                        self.condition.notify_all()

    def _check_idle(self, candidates: dict[EmulatorSlot, float]) -> None:
        # A stopped or externally removed warm container must not occupy the reserve forever.
        try:
            result = self.runtime._docker("ps", "--no-trunc", "--filter", f"label={OWNER}={self.owner}",
                                          "--filter", "status=paused", "--format", "{{.ID}}")
        except RuntimeOperationError as exc:
            log.warning("Emulator idle check failed: %s", exc)
            return
        paused = set(result.stdout.decode().splitlines())
        with self.condition:
            for slot, since in candidates.items():
                if slot.container_name not in paused and self.idle.get(slot) == since:
                    del self.idle[slot]
                    self.retiring[slot.container_name] = 0
            self.condition.notify_all()

    def close(self) -> None:
        if self.thread is None:
            return
        with self.condition:
            self.stopping = True
            self.condition.notify_all()
        self.thread.join()
        try:
            # Also cover interrupted launches and sandboxes missing from the DB on shutdown.
            for cid in self._owned():
                self.runtime._docker("rm", "-f", cid)
        finally:
            self.guard.close()
            self.thread = None
