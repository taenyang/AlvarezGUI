"""Pool of official Android Emulators in Docker for camera/SMS AndroidWorld tasks."""
from __future__ import annotations

import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import requests

from alvarezgui.node_agent.android import AndroidRuntime, _now, _validate_id
from alvarezgui.node_agent.runtime import (
    Capabilities,
    Health,
    InvalidStateError,
    RuntimeOperationError,
    Sandbox,
    SandboxState,
)


@dataclass(frozen=True, slots=True)
class DockerEmulatorSlot:
    container_name: str
    base_url: str


@dataclass(frozen=True, slots=True)
class DockerEmulatorConfig:
    binary: str
    state_dir: Path
    container_name: str = "androidworld-official"
    base_url: str = "http://127.0.0.1:5000"
    api_timeout: float = 60.0
    guest_ready_timeout: float = 180.0
    network_enabled: bool = False
    android_world_screen: str = "1080x2400@420"
    android_world_emulator: bool = True
    slots: tuple[DockerEmulatorSlot, ...] = ()
    # A slot that failed to start or tear down sits out this long, so the next episode gets a healthy one.
    slot_quarantine_seconds: float = 300.0


APP_PACKAGES = {
    "camera": "com.android.camera2",
    "markor": "net.gsantner.markor",
    "simple sms messenger": "com.simplemobiletools.smsmessenger",
}


class _RemoteTask:
    def __init__(self, runtime: DockerEmulatorRuntime, name: str, base_url: str):
        self.runtime = runtime
        self.name = name
        self.base_url = base_url

    def is_successful(self, env: Any) -> float:
        del env
        return float(self.runtime._request(
            "GET", "/task/score", params={"task_type": self.name, "task_idx": 0},
            base_url=self.base_url,
        )["score"])

    def tear_down(self) -> None:
        self.runtime._request(
            "POST", "/task/tear_down", params={"task_type": self.name, "task_idx": 0},
            base_url=self.base_url,
        )


class DockerEmulatorRuntime(AndroidRuntime):
    """Assign each episode an exclusive Emulator slot from a host-local pool."""

    def __init__(self, config: DockerEmulatorConfig) -> None:
        super().__init__(config)
        self._session = requests.Session()
        self._slots = config.slots or (
            DockerEmulatorSlot(config.container_name, config.base_url),
        )
        self._free_slots = list(self._slots)
        self._slot_for: dict[str, DockerEmulatorSlot] = {}
        self._bad_until: dict[DockerEmulatorSlot, float] = {}
        self._slot_condition = threading.Condition()

    def _request(self, method: str, path: str, *, base_url: str | None = None, **kwargs: Any) -> Any:
        kwargs.setdefault("timeout", self.config.api_timeout)
        url = (base_url or self.config.base_url).rstrip("/") + path
        try:
            response = self._session.request(method, url, **kwargs)
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as exc:
            raise RuntimeOperationError(f"official Emulator {method} {path} failed: {exc}") from exc

    def _docker(self, *args: str, output: Path | None = None, input: bytes | None = None,
                timeout: float | None = None, check: bool = True) -> subprocess.CompletedProcess[bytes]:
        try:
            if output is None:
                completed = subprocess.run(
                    [self.config.binary, *args], check=False, capture_output=True,
                    timeout=timeout or self.config.api_timeout, input=input,
                    stdin=subprocess.DEVNULL if input is None else None,
                )
            else:
                with output.open("wb") as stream:
                    completed = subprocess.run(
                        [self.config.binary, *args], check=False, stdout=stream, stderr=subprocess.PIPE,
                        timeout=timeout or self.config.api_timeout, input=input,
                        stdin=subprocess.DEVNULL if input is None else None,
                    )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeOperationError(f"Docker command failed: {args[0]}") from exc
        if check and completed.returncode:
            detail = (completed.stderr or b"").decode(errors="replace").strip()
            raise RuntimeOperationError(f"Docker command failed: {args[0]}: {detail[:240]}")
        return completed

    def _wait_ready(self, base_url: str) -> None:
        deadline = time.monotonic() + self.config.guest_ready_timeout
        error: Exception | None = None
        while time.monotonic() < deadline:
            try:
                self._request("GET", "/health", base_url=base_url)
                return
            except RuntimeOperationError as exc:
                error = exc
            time.sleep(1)
        raise RuntimeOperationError(f"official Emulator did not become ready: {error}")

    def _freeze(self, slot: DockerEmulatorSlot) -> None:
        # Idle Emulators are not idle: SystemUI re-measures its hidden shade forever (0.2-0.9 core each).
        # Frozen, a slot costs only memory; create() thaws it. Best effort: an unfrozen slot still works.
        try:
            self._docker("pause", slot.container_name, check=False)
        except RuntimeOperationError:
            pass

    def _release_slot(self, sandbox_id: str, *, bad: bool = False) -> None:
        slot = self._slot_for.get(sandbox_id)
        if slot is not None:
            self._freeze(slot)  # still owned by sandbox_id here, so no create() can be thawing it
        with self._slot_condition:
            slot = self._slot_for.pop(sandbox_id, None)
            if slot is not None:
                if bad:
                    self._bad_until[slot] = time.monotonic() + self.config.slot_quarantine_seconds
                self._free_slots.append(slot)
                self._slot_condition.notify()

    def _take_slot(self) -> DockerEmulatorSlot:
        """Caller holds _slot_condition. Waits for a free, non-quarantined slot."""
        while True:
            now = time.monotonic()
            ready = [slot for slot in self._free_slots if self._bad_until.get(slot, 0.0) <= now]
            if ready:
                self._free_slots.remove(ready[0])
                return ready[0]
            if not self._slot_for and self._free_slots:
                # Nothing busy will come back: every slot is quarantined, fail fast instead of hanging.
                raise RuntimeOperationError("all official Emulator slots are quarantined after failures")
            cooldowns = [self._bad_until[slot] - now for slot in self._free_slots]
            self._slot_condition.wait(min(cooldowns) if cooldowns else None)

    def create(self, sandbox_id: str) -> Sandbox:
        _validate_id(sandbox_id)
        with self._slot_condition:
            existing = self._sandboxes.get(sandbox_id)
            if existing is not None and existing.state is not SandboxState.STOPPED:
                raise InvalidStateError(f"sandbox already exists: {sandbox_id}")
            slot = self._take_slot()
            self._slot_for[sandbox_id] = slot
        sandbox = Sandbox(sandbox_id, SandboxState.BOOTING, _now())
        self._sandboxes[sandbox_id] = sandbox
        try:
            self._docker("unpause", slot.container_name, check=False)  # fails harmlessly if not paused
            self._docker("start", slot.container_name)  # `docker start` refuses a paused container
            self._wait_ready(slot.base_url)
            self._bad_until.pop(slot, None)
            return self._set_state(sandbox, SandboxState.READY)
        except Exception:
            self._sandboxes.pop(sandbox_id, None)
            self._release_slot(sandbox_id, bad=True)
            raise

    def _initialize_android_world(self, sandbox_id: str, task: Any) -> dict[str, Any]:
        from alvarezgui.node_agent import android_world_tasks

        name, seed = task.android_world
        if name not in android_world_tasks.DOCKER_TASKS:
            raise InvalidStateError(f"task requires a non-Emulator runtime: {name}")
        base_url = self._slot_for[sandbox_id].base_url
        self._tasks.pop(sandbox_id, None)
        self._android_world.pop(sandbox_id, None)
        params = {"n_task_combinations": 1, "seed": seed, "task_family": "android_world"}
        self._request("GET", "/suite/reinitialize", params=params, base_url=base_url)
        self._request("POST", "/task/initialize", params={"task_type": name, "task_idx": 0}, base_url=base_url)
        goal = self._request(
            "GET", "/task/goal", params={"task_type": name, "task_idx": 0}, base_url=base_url
        )["goal"]
        # OpenApp lists every candidate app; launching the first (camera) would pre-satisfy the goal.
        app_names = () if name == "OpenAppTaskEval" else android_world_tasks.task_registry()[name].app_names
        remote = _RemoteTask(self, name, base_url)
        self._android_world[sandbox_id] = (SimpleNamespace(interaction_cache=""), remote)
        self._tasks[sandbox_id] = task
        if app_names:
            self._adb(sandbox_id, "shell", "monkey", "-p", APP_PACKAGES[app_names[0]],
                      "-c", "android.intent.category.LAUNCHER", "1")
            time.sleep(2)
        return {
            "task_kind": task.task_kind,
            "instruction": android_world_tasks.format_instruction(goal),
            "target_package": task.target_package,
            "foreground_package": self._foreground_package(sandbox_id),
        }

    def _adb_once(self, sandbox_id: str, args: tuple[str, ...] | list[str],
                  output: Path | None, timeout: float | None) -> bytes:
        call_timeout = self.config.api_timeout if timeout is None else min(self.config.api_timeout, timeout)
        completed = self._docker(
            "exec", self._slot_for[sandbox_id].container_name, "adb", "-s", "emulator-5554", *args,
            output=output, timeout=call_timeout, check=False,
        )
        if completed.returncode:
            detail = (completed.stderr or b"").decode(errors="replace").strip()
            raise RuntimeOperationError(f"Emulator ADB action failed: {detail[:240]}")
        return b"" if output is not None else completed.stdout

    def _adb_run(self, sandbox_id: str, args: list[str], timeout: float | None,
                 input: bytes | None = None) -> subprocess.CompletedProcess[bytes]:
        return self._docker(
            "exec", self._slot_for[sandbox_id].container_name, "adb", "-s", "emulator-5554", *args,
            input=input, timeout=timeout, check=False,
        )

    def destroy(self, sandbox_id: str) -> Sandbox:
        sandbox = self._get(sandbox_id)
        if sandbox.state is SandboxState.STOPPED:
            return sandbox
        error: Exception | None = None
        remote = self._android_world.get(sandbox_id)
        if remote is not None:
            try:
                remote[1].tear_down()
            except Exception as exc:
                error = exc
        self._tasks.pop(sandbox_id, None)
        result = self._set_state(sandbox, SandboxState.STOPPED)
        # A failed teardown leaves the app state dirty; let the slot sit out instead of reusing it at once.
        self._release_slot(sandbox_id, bad=error is not None)
        if error is not None:
            raise RuntimeOperationError(f"official Emulator teardown failed: {error}") from error
        return result

    def pause(self, sandbox_id: str) -> Sandbox:
        sandbox = self._get(sandbox_id)
        if sandbox.state is SandboxState.PAUSED:
            return sandbox
        if sandbox.state not in {SandboxState.READY, SandboxState.RUNNING}:
            raise InvalidStateError(f"cannot pause Emulator sandbox in {sandbox.state}")
        self._docker("pause", self._slot_for[sandbox_id].container_name)
        return self._set_state(sandbox, SandboxState.PAUSED)

    def resume(self, sandbox_id: str) -> Sandbox:
        sandbox = self._get(sandbox_id)
        if sandbox.state is SandboxState.RUNNING:
            return sandbox
        if sandbox.state is not SandboxState.PAUSED:
            raise InvalidStateError(f"cannot resume Emulator sandbox in {sandbox.state}")
        self._docker("unpause", self._slot_for[sandbox_id].container_name)
        self._set_state(sandbox, SandboxState.RESUMING)
        try:
            self._wait_ready(self._slot_for[sandbox_id].base_url)
        except RuntimeOperationError:
            self._set_state(sandbox, SandboxState.ERROR)
            raise
        return self._set_state(sandbox, SandboxState.RUNNING)

    def health(self, sandbox_id: str) -> Health:
        sandbox = self._get(sandbox_id)
        healthy = False
        if sandbox.state in {SandboxState.READY, SandboxState.RUNNING}:
            try:
                self._request("GET", "/health", base_url=self._slot_for[sandbox_id].base_url)
                healthy = True
            except RuntimeOperationError:
                pass
        return Health(sandbox_id, sandbox.state, healthy)

    def capabilities(self) -> Capabilities:
        return Capabilities(pause=True, resume=True, snapshot=False, restore=False)
