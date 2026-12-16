"""osworld runtime: one Docker desktop container per episode, driven over its in-guest HTTP server.

The guest server is whatever the pinned image ships; its API moves with the image, not with the
upstream checkout on the host. This client speaks only the stable surface: /screenshot, /execute
and the /setup/* setup steps. Everything else the task definition needs is refused early.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from alvarezgui.action import scale_action_to_screen, validate_action
from alvarezgui.node_agent import osworld_tasks
from alvarezgui.node_agent.android import _now, _png_dimensions, _validate_id
from alvarezgui.node_agent.runtime import (
    Capabilities,
    Health,
    InvalidStateError,
    RuntimeOperationError,
    Sandbox,
    SandboxNotFoundError,
    SandboxState,
)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
GUEST_PORT = 5000
# A click returns before the UI repaints; without this the next /screenshot shows the old frame.
SETTLE_SECONDS = 0.3
# Upstream PythonController's prefix: disable the corner failsafe and fix Linux shift detection,
# so pyautogui.write() types symbols like "|" and "?" correctly.
PYAUTOGUI_PREFIX = (
    "import pyautogui; import time; import platform; "
    "pyautogui.FAILSAFE = False; "
    "_osworld_linux_shift_chars = '~!@#$%^&*()_+' + chr(123) + chr(125) + '|:\">?'; "
    "pyautogui.isShiftCharacter = lambda character: character.isupper() or "
    "character in _osworld_linux_shift_chars; "
)


@dataclass(frozen=True, slots=True)
class OsworldConfig:
    binary: str
    state_dir: Path
    tasks_dir: Path
    image: str = ""
    port_base: int = 15000
    capacity: int = 1
    api_timeout: float = 180.0
    ready_timeout: float = 300.0
    screen: tuple[int, int] = (1920, 1080)
    kvm: bool = True
    cpus: int = 4
    memory: str = "4g"
    shm_size: str = "2g"
    # The image boots the desktop as a QEMU guest; without this disk it has nothing to boot.
    vm_image: Path | None = None
    disk_size: str = "32G"
    download_proxy: str = ""


class OsworldRuntime:
    """Per-episode container; the image's desktop boots once and is thrown away with the episode."""

    def __init__(self, config: OsworldConfig) -> None:
        self.config = config
        self._session = requests.Session()
        self._sandboxes: dict[str, Sandbox] = {}
        self._tasks: dict[str, dict[str, Any]] = {}
        self._screen_sizes: dict[str, tuple[int, int]] = {}
        self._free_ports = [config.port_base + index for index in range(max(1, config.capacity))]
        self._port_for: dict[str, int] = {}
        self._condition = threading.Condition()

    # -- lifecycle ---------------------------------------------------------------------------

    def create(self, sandbox_id: str) -> Sandbox:
        _validate_id(sandbox_id)
        with self._condition:
            existing = self._sandboxes.get(sandbox_id)
            if existing is not None and existing.state is not SandboxState.STOPPED:
                raise InvalidStateError(f"sandbox already exists: {sandbox_id}")
            while not self._free_ports:
                self._condition.wait()
            self._port_for[sandbox_id] = self._free_ports.pop(0)
        sandbox = Sandbox(sandbox_id, SandboxState.BOOTING, _now())
        self._sandboxes[sandbox_id] = sandbox
        try:
            self._docker_run(sandbox_id, self._port_for[sandbox_id])
            self._wait_ready(sandbox_id)
            return self._set_state(sandbox, SandboxState.READY)
        except Exception:
            self._docker("rm", "-f", self._container_name(sandbox_id), check=False)
            self._sandboxes.pop(sandbox_id, None)
            self._release_port(sandbox_id)
            raise

    def destroy(self, sandbox_id: str) -> Sandbox:
        sandbox = self._get(sandbox_id)
        if sandbox.state is SandboxState.STOPPED:
            return sandbox
        self._docker("rm", "-f", self._container_name(sandbox_id), check=False)
        self._tasks.pop(sandbox_id, None)
        self._screen_sizes.pop(sandbox_id, None)
        result = self._set_state(sandbox, SandboxState.STOPPED)
        self._release_port(sandbox_id)
        return result

    def pause(self, sandbox_id: str) -> Sandbox:
        sandbox = self._get(sandbox_id)
        if sandbox.state is SandboxState.PAUSED:
            return sandbox
        if sandbox.state not in {SandboxState.READY, SandboxState.RUNNING}:
            raise InvalidStateError(f"cannot pause sandbox in {sandbox.state}")
        self._docker("pause", self._container_name(sandbox_id))
        return self._set_state(sandbox, SandboxState.PAUSED)

    def resume(self, sandbox_id: str) -> Sandbox:
        sandbox = self._get(sandbox_id)
        if sandbox.state is SandboxState.RUNNING:
            return sandbox
        if sandbox.state is not SandboxState.PAUSED:
            raise InvalidStateError(f"cannot resume sandbox in {sandbox.state}")
        self._docker("unpause", self._container_name(sandbox_id))
        self._set_state(sandbox, SandboxState.RESUMING)
        self._wait_ready(sandbox_id)
        return self._set_state(sandbox, SandboxState.RUNNING)

    def health(self, sandbox_id: str) -> Health:
        sandbox = self._get(sandbox_id)
        healthy = False
        if sandbox.state in {SandboxState.READY, SandboxState.RUNNING}:
            try:
                self._screenshot(sandbox_id, timeout=5.0)
                healthy = True
            except RuntimeOperationError:
                pass
        return Health(sandbox_id, sandbox.state, healthy)

    def capabilities(self) -> Capabilities:
        return Capabilities(pause=True, resume=True, snapshot=False, restore=False)

    def snapshot(self, sandbox_id: str):  # pragma: no cover - capability is False
        raise InvalidStateError("osworld runtime has no snapshot support")

    def restore(self, sandbox_id: str, snapshot_id: str):  # pragma: no cover - capability is False
        raise InvalidStateError("osworld runtime has no snapshot support")

    # -- task ---------------------------------------------------------------------------------

    def initialize_task(
        self, sandbox_id: str, task_type: str, app_image: str, instruction: str
    ) -> dict[str, Any]:
        sandbox = self._get(sandbox_id)
        if sandbox.state not in {SandboxState.READY, SandboxState.RUNNING}:
            raise InvalidStateError(f"cannot initialize task in {sandbox.state}")
        parsed = osworld_tasks.parse_app_image(app_image)
        if parsed is None:
            raise InvalidStateError(f"not an osworld task: {app_image!r}")
        task = osworld_tasks.load_task(str(self.config.tasks_dir), *parsed)
        if not osworld_tasks.evaluator_supported(task["evaluator"]):
            raise osworld_tasks.UnsupportedOsworldTask(
                f"unsupported evaluator for {app_image}: {task['evaluator'].get('func')!r}"
            )
        if not osworld_tasks.steps_supported(task.get("config")):
            raise osworld_tasks.UnsupportedOsworldTask(f"unsupported setup steps in {app_image}")
        self._apply_setup(sandbox_id, task.get("config") or [])
        self._tasks[sandbox_id] = task
        return {
            "task_kind": "osworld",
            "instruction": osworld_tasks.format_instruction(task["instruction"]),
        }

    def _apply_setup(self, sandbox_id: str, steps: list[dict[str, Any]]) -> None:
        # Same dispatch as the pinned checkout's setup controller: step types map to /setup/<type>,
        # except sleep and command, which it also resolves client-side.
        for step in steps:
            kind = step.get("type")
            params = step.get("parameters") or {}
            if kind == "sleep":
                time.sleep(min(float(params.get("seconds", 0)), 300.0))
            elif kind == "command":
                self._post(sandbox_id, "/setup/execute",
                           {"command": self._substitute(params["command"]), "shell": True})
            elif kind in {"execute", "execute_with_verification", "launch"}:
                self._post(sandbox_id, f"/setup/{kind}",
                           {"command": self._substitute(params["command"]),
                            "shell": bool(params.get("shell", False))})
            elif kind == "open":
                self._post(sandbox_id, "/setup/open_file", {"path": params["path"]})
            elif kind in {"activate_window", "close_window"}:
                self._post(sandbox_id, f"/setup/{kind}",
                           {"window_name": params["window_name"],
                            "strict": bool(params.get("strict", False)),
                            "by_class": bool(params.get("by_class", False))})
            elif kind == "change_wallpaper":
                self._post(sandbox_id, "/setup/change_wallpaper", {"path": params["path"]})
            elif kind == "download":
                self._download_setup(sandbox_id, params["files"])
            else:
                raise osworld_tasks.UnsupportedOsworldTask(f"unsupported setup step: {kind!r}")

    # -- episode ------------------------------------------------------------------------------

    def observe(self, sandbox_id: str) -> dict[str, Any]:
        sandbox = self._get(sandbox_id)
        if sandbox.state not in {SandboxState.READY, SandboxState.RUNNING}:
            raise InvalidStateError(f"cannot observe sandbox in {sandbox.state}")
        payload = self._screenshot(sandbox_id)
        width, height = _png_dimensions(payload)
        self._screen_sizes[sandbox_id] = (width, height)
        output_dir = self.config.state_dir / "runs" / sandbox_id
        output_dir.mkdir(parents=True, exist_ok=True)
        screenshot = (output_dir / f"screen-{time.time_ns()}.png").resolve()
        screenshot.write_bytes(payload)
        return {
            "sandbox_id": sandbox_id,
            "state": sandbox.state,
            "image_uri": screenshot.as_uri(),
            "screen_hash": hashlib.sha256(payload).hexdigest(),
            "screen_width": width,
            "screen_height": height,
        }

    def execute(self, sandbox_id: str, action: dict[str, Any]) -> dict[str, Any]:
        sandbox = self._get(sandbox_id)
        if sandbox.state not in {SandboxState.READY, SandboxState.RUNNING}:
            raise InvalidStateError(f"cannot execute action in {sandbox.state}")
        try:
            action = validate_action(
                {key: value for key, value in action.items() if key != "thought"}
                if isinstance(action, dict) else action,
                "desktop",
            )
        except ValueError:
            # A phone-only action (back, home): outside the task's controls, so an invalid step.
            return {"done": False, "reward": {**_reward(0.0), "invalid_action": True}}
        if action["type"] == "terminate":
            return {"done": True, "reward": _reward(self._evaluate(sandbox_id))}
        if action["type"] == "wait":
            time.sleep(min(action["duration_ms"], 30_000) / 1000)
            return {"done": False, "reward": _reward(0.0)}
        if sandbox_id not in self._screen_sizes:
            self.observe(sandbox_id)  # Normalized coordinates need the real screen size.
        commands = _guest_commands(scale_action_to_screen(action, *self._screen_sizes[sandbox_id]))
        if commands is None:
            return {"done": False, "reward": {**_reward(0.0), "invalid_action": True}}
        try:
            for command in commands:
                self._pyautogui(sandbox_id, command)
        except RuntimeOperationError:
            # The guest refused the command (bad key name, pyautogui error): same outcome as an
            # action the task's controls do not offer.
            return {"done": False, "reward": {**_reward(0.0), "invalid_action": True}}
        time.sleep(SETTLE_SECONDS)
        return {"done": False, "reward": _reward(0.0)}

    def _evaluate(self, sandbox_id: str) -> float:
        task = self._tasks.get(sandbox_id)
        if task is None:
            return 0.0
        evaluator = task["evaluator"]
        # Grading steps may mutate the guest (close tabs, inject JS); upstream runs them first.
        self._apply_setup(sandbox_id, evaluator.get("postconfig") or [])
        return osworld_tasks.score(evaluator, lambda spec: self._getter(sandbox_id, spec))

    def _getter(self, sandbox_id: str, spec: dict[str, Any]) -> Any:
        kind = spec["type"]
        if kind == "literal":
            return spec.get("value")
        if kind == "rule":
            return spec.get("rules") or {}
        if kind == "vm_command_line":
            return self._command(sandbox_id, spec["command"], shell=bool(spec.get("shell", False)))
        if kind == "vm_file":
            return self._download(sandbox_id, spec["path"], spec.get("dest") or Path(spec["path"]).name)
        if kind == "cloud_file":
            return self._cloud_file(sandbox_id, spec)
        if kind == "cache_file":
            cached = self._cached(sandbox_id, spec["path"])
            if not cached.is_file():
                raise FileNotFoundError(str(cached))  # upstream grades a missing file as a miss
            return str(cached)
        raise osworld_tasks.UnsupportedOsworldTask(f"unsupported getter: {kind!r}")

    def _cache_dir(self, sandbox_id: str) -> Path:
        return self.config.state_dir / "runs" / sandbox_id / "cache"

    def _cached(self, sandbox_id: str, name: str) -> Path:
        path = (self._cache_dir(sandbox_id) / name).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _fetch(self, url: str, target: Path) -> Path:
        """Fetch on the host: the guest desktop needs no internet access of its own."""
        partial = target.with_name(target.name + ".part")
        proxy = self.config.download_proxy
        try:
            with self._session.get(url, stream=True, timeout=self.config.api_timeout,
                                   proxies={"http": proxy, "https": proxy} if proxy else None) as response:
                response.raise_for_status()
                with partial.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=1 << 16):
                        handle.write(chunk)
            partial.replace(target)
        except (requests.RequestException, OSError) as exc:
            raise RuntimeOperationError(f"cannot download {url}: {exc}") from exc
        return target

    def _upload(self, sandbox_id: str, guest_path: str, local: Path) -> None:
        try:
            with local.open("rb") as handle:
                response = self._session.post(
                    f"{self._base_url(sandbox_id)}/setup/upload",
                    data={"file_path": guest_path},
                    files={"file_data": (local.name, handle)},
                    timeout=self.config.api_timeout)
        except (requests.RequestException, OSError) as exc:
            raise RuntimeOperationError(f"guest upload failed: {exc}") from exc
        if response.status_code != 200:
            raise RuntimeOperationError(f"guest /setup/upload returned HTTP {response.status_code}")

    def _download_setup(self, sandbox_id: str, files: list[dict[str, str]]) -> None:
        for entry in files:
            url, guest_path = entry["url"], entry["path"]
            # Same cache key as upstream, so a re-run reuses the bytes already on disk.
            cached = self._cached(sandbox_id,
                                  f"{uuid.uuid5(uuid.NAMESPACE_URL, url)}_{Path(guest_path).name}")
            if not cached.is_file():
                self._fetch(url, cached)
            self._upload(sandbox_id, guest_path, cached)

    def _cloud_file(self, sandbox_id: str, spec: dict[str, Any]) -> str | list[str]:
        """The expected side of an evaluation: a file the metric compares the guest's result with."""
        paths = list(spec["path"]) if spec.get("multi") else [spec["path"]]
        dests = list(spec["dest"]) if spec.get("multi") else [spec["dest"]]
        sums = spec.get("sha256")
        sums = [sums] * len(paths) if isinstance(sums, str) else (sums or [None] * len(paths))
        gives = set(spec.get("gives", [0]))
        chosen: list[str] = []
        for index, (url, dest) in enumerate(zip(paths, dests)):
            target = self._cached(sandbox_id, dest)
            if index in gives:
                chosen.append(str(target))
            if target.is_file():
                if sums[index] is None or hashlib.sha256(target.read_bytes()).hexdigest() == sums[index].lower():
                    continue
            self._fetch(url, target)
        return chosen[0] if len(chosen) == 1 else chosen

    def _download(self, sandbox_id: str, path: str, dest: str) -> str | None:
        """Fetch a guest file into the episode's cache; metrics take paths, like upstream."""
        payload = self._post_bytes(sandbox_id, "/file", {"path": path})
        if payload is None:
            return None
        cache = self.config.state_dir / "runs" / sandbox_id / "cache"
        cache.mkdir(parents=True, exist_ok=True)
        target = (cache / Path(dest).name).resolve()
        target.write_bytes(payload)
        return str(target)

    # -- transport ----------------------------------------------------------------------------

    def _docker_run(self, sandbox_id: str, port: int) -> None:
        if self.config.vm_image is None or not Path(self.config.vm_image).is_file():
            raise RuntimeOperationError(f"osworld vm image not found: {self.config.vm_image}")
        args = ["run", "-d", "--rm", "--name", self._container_name(sandbox_id),
                "--shm-size", self.config.shm_size,
                "--cpus", str(self.config.cpus),
                # The desktop is a QEMU guest inside the container: RAM_SIZE sizes the guest,
                # a --memory cap here would double-book the same RAM against qemu's overhead.
                "-e", "DHCP=N",  # user-mode networking also works without NET_ADMIN
                "-e", f"KVM={'Y' if self.config.kvm else 'N'}",
                "-e", f"USER_PORTS={GUEST_PORT}",
                "-e", f"CPU_CORES={self.config.cpus}",
                "-e", f"RAM_SIZE={self.config.memory.upper()}",
                "-e", f"DISK_SIZE={self.config.disk_size}",
                # Read-only mount: the entrypoint boots a sparse overlay, leaving the template clean.
                "-v", f"{self.config.vm_image}:/System.qcow2:ro",
                "-p", f"127.0.0.1:{port}:{GUEST_PORT}"]
        if self.config.kvm:
            args += ["--device", "/dev/kvm"]
        self._docker(*args, self.config.image)

    def _docker(
        self, *args: str, check: bool = True, timeout: float | None = None
    ) -> subprocess.CompletedProcess[bytes]:
        try:
            completed = subprocess.run(
                [self.config.binary, *args], check=False, capture_output=True,
                timeout=timeout or self.config.api_timeout, stdin=subprocess.DEVNULL,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeOperationError(f"Docker command failed: {args[0]}") from exc
        if check and completed.returncode:
            detail = (completed.stderr or b"").decode(errors="replace").strip()
            raise RuntimeOperationError(f"Docker command failed: {args[0]}: {detail[:240]}")
        return completed

    def _wait_ready(self, sandbox_id: str) -> None:
        deadline = time.monotonic() + self.config.ready_timeout
        error: Exception | None = None
        while time.monotonic() < deadline:
            try:
                # /screenshot is the only endpoint that proves the desktop (X + apps) is usable;
                # a bare /health would stay green with a wedged display.
                self._screenshot(sandbox_id, timeout=5.0)
                return
            except RuntimeOperationError as exc:
                error = exc
            time.sleep(2)
        raise RuntimeOperationError(f"osworld container did not become ready: {error}")

    def _screenshot(self, sandbox_id: str, timeout: float | None = None) -> bytes:
        url = f"{self._base_url(sandbox_id)}/screenshot"
        try:
            response = self._session.get(url, timeout=timeout or self.config.api_timeout)
        except requests.RequestException as exc:
            raise RuntimeOperationError(f"guest screenshot failed: {exc}") from exc
        if response.status_code != 200 or not response.content.startswith(PNG_SIGNATURE):
            raise RuntimeOperationError(f"guest screenshot returned HTTP {response.status_code}")
        return response.content

    def _post(self, sandbox_id: str, path: str, payload: dict[str, Any]) -> Any:
        url = f"{self._base_url(sandbox_id)}{path}"
        try:
            response = self._session.post(url, json=payload, timeout=self.config.api_timeout)
        except requests.RequestException as exc:
            raise RuntimeOperationError(f"guest {path} failed: {exc}") from exc
        if response.status_code != 200:
            raise RuntimeOperationError(f"guest {path} returned HTTP {response.status_code}")
        try:
            return response.json()
        except ValueError:
            return None

    def _post_bytes(self, sandbox_id: str, path: str, payload: dict[str, Any]) -> bytes | None:
        url = f"{self._base_url(sandbox_id)}{path}"
        try:
            response = self._session.post(url, json=payload, timeout=self.config.api_timeout)
        except requests.RequestException as exc:
            raise RuntimeOperationError(f"guest {path} failed: {exc}") from exc
        # A missing guest file scores 0 through the metric; it is not an environment failure.
        return response.content if response.status_code == 200 else None

    def _pyautogui(self, sandbox_id: str, code: str) -> None:
        """/execute runs a process, not Python: wrap the snippet the way upstream's controller does.
        A bare string with shell=False is shlex-split into argv and fails to exec."""
        result = self._post(sandbox_id, "/execute",
                            {"command": ["python", "-c", PYAUTOGUI_PREFIX + code], "shell": False}) or {}
        if isinstance(result, dict) and result.get("returncode", 0) != 0:
            raise RuntimeOperationError(f"guest pyautogui failed: {str(result.get('error'))[-240:]}")

    def _command(self, sandbox_id: str, code: str, *, shell: bool = False) -> str:
        result = self._post(sandbox_id, "/execute", {"command": code, "shell": shell}) or {}
        for key in ("output", "stdout", "result"):
            if isinstance(result, dict) and result.get(key) is not None:
                return str(result[key])
        if isinstance(result, dict) and result.get("error"):
            raise RuntimeOperationError(f"guest command failed: {result['error']}")
        return ""

    # -- helpers ------------------------------------------------------------------------------

    def _substitute(self, command: str | list[str]) -> str | list[str]:
        """Fill the screen placeholders the setup controller resolves before sending a command."""
        width, height = self.config.screen
        pairs = (("{CLIENT_PASSWORD}", ""), ("{SCREEN_WIDTH_HALF}", str(width // 2)),
                 ("{SCREEN_HEIGHT_HALF}", str(height // 2)),
                 ("{SCREEN_WIDTH}", str(width)), ("{SCREEN_HEIGHT}", str(height)))

        def fill(text: str) -> str:
            for old, new in pairs:
                text = text.replace(old, new)
            return text

        return fill(command) if isinstance(command, str) else [fill(item) for item in command]

    def _container_name(self, sandbox_id: str) -> str:
        return f"alvarez-osworld-{sandbox_id}"

    def _base_url(self, sandbox_id: str) -> str:
        return f"http://127.0.0.1:{self._port_for[sandbox_id]}"

    def _release_port(self, sandbox_id: str) -> None:
        with self._condition:
            port = self._port_for.pop(sandbox_id, None)
            if port is not None:
                self._free_ports.append(port)
                self._condition.notify()

    def _get(self, sandbox_id: str) -> Sandbox:
        _validate_id(sandbox_id)
        try:
            return self._sandboxes[sandbox_id]
        except KeyError as exc:
            # The consumer turns this into create(); any other error fails the allocation.
            raise SandboxNotFoundError(sandbox_id) from exc

    def _set_state(self, sandbox: Sandbox, state: SandboxState) -> Sandbox:
        updated = Sandbox(sandbox.sandbox_id, state, sandbox.created_at)
        self._sandboxes[sandbox.sandbox_id] = updated
        return updated


def _guest_commands(action: dict[str, Any]) -> list[str] | None:
    """Translate one normalized action into pyautogui source for the guest server."""
    kind = action["type"]
    if kind == "tap":
        return [f"pyautogui.click({action['x']}, {action['y']})"]
    if kind == "double_click":
        return [f"pyautogui.doubleClick({action['x']}, {action['y']})"]
    if kind == "right_click":
        return [f"pyautogui.rightClick({action['x']}, {action['y']})"]
    if kind == "swipe":
        return [f"pyautogui.moveTo({action['x1']}, {action['y1']})",
                f"pyautogui.dragTo({action['x2']}, {action['y2']}, "
                f"{action['duration_ms'] / 1000:.2f}, button='left')"]
    if kind == "text":
        return [f"pyautogui.write({json.dumps(action['text'])})"]
    if kind == "hotkey":
        return [f"pyautogui.hotkey({', '.join(json.dumps(key) for key in action['keys'])})"]
    if kind == "scroll":
        return [f"pyautogui.scroll({-action['dy']}, x={action['x']}, y={action['y']})"]
    if kind == "enter":
        return ['pyautogui.press("enter")']
    return None


def _reward(score: float) -> dict[str, Any]:
    return {
        "total": score,
        "progress": score,
        "success": score >= 1.0,
        "invalid_action": False,
        "safety_penalty": 0.0,
        "reward_version": "osworld-v1",
    }
