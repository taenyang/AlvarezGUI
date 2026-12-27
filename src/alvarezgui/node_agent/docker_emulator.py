"""Pool of official Android Emulators in Docker for camera/SMS AndroidWorld tasks."""
from __future__ import annotations

import io
import logging
import re
import subprocess
import threading
import time
import xml.etree.ElementTree as ET
from contextlib import nullcontext
from dataclasses import dataclass
from ipaddress import IPv4Address
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import requests

from alvarezgui.node_agent.android import AndroidRuntime, _now, _png_dimensions, _validate_id
from alvarezgui.node_agent.emulator_pool import DockerEmulatorSlot, EmulatorPool
from alvarezgui.node_agent.emulator_template import GOLDEN_LABEL, GOLDEN_NAME, prefetch
from alvarezgui.node_agent.runtime import (
    Capabilities,
    Health,
    InvalidStateError,
    RuntimeOperationError,
    Sandbox,
    SandboxState,
)


_LOG = logging.getLogger(__name__)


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
    grpc_screenshot: bool = False
    golden_reset: bool = False
    template_dir: Path | None = None
    elastic: bool = False
    capacity: int = 8
    min_warm: int = 2
    max_instances: int = 16
    idle_seconds: float = 300
    start_limit: int = 4


APP_PACKAGES = {
    "camera": "com.android.camera2",
    "markor": "net.gsantner.markor",
    "settings": "com.android.settings",
    "simple sms messenger": "com.simplemobiletools.smsmessenger",
}


@dataclass(slots=True)
class _Feedback:
    """Per-episode deadlines measured in time the guest can actually run."""

    foreground: str | None = None
    frame_at: float = 0.0
    save_at: float = 0.0
    paused_at: float | None = None
    first_shutter: tuple[int, int, int, int] | None = None

    def after_input(self, kind: str) -> None:
        # A caller may act without observing the launch frame first.
        self.first_shutter = None
        now = time.monotonic()
        delay = 0.30
        if kind in ("home", "back"):
            delay = 1.25
        elif kind == "swipe":
            delay = 0.45
        elif kind in ("tap", "long_press"):
            # The notification shade can have no resumed activity. Radio tiles
            # can still show the old state a second after a successful tap.
            if self.foreground in (None, "com.android.systemui", APP_PACKAGES["settings"]):
                delay = 2.0
            elif self.foreground == APP_PACKAGES["camera"]:
                # Camera2 saves were still pending at 6s but finished by 9s in
                # the paired audit. Never inspect the gallery or poll the score.
                self.save_at = now + 9.0
        self.frame_at = max(self.frame_at, now + delay)

    def resume(self) -> None:
        if self.paused_at is not None:
            elapsed = time.monotonic() - self.paused_at
            if self.frame_at > self.paused_at:
                self.frame_at += elapsed
            if self.save_at > self.paused_at:
                self.save_at += elapsed
            self.paused_at = None

    def wait(self, *, final: bool = False) -> None:
        # Credit time already spent on uploads, explicit waits and DB writes.
        deadline = max(self.frame_at, self.save_at) if final else self.frame_at
        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)


class _EmulatorScreen:
    """One channel per episode, never publish the unauthenticated Emulator port."""

    def __init__(self, address: str):
        import grpc
        from android_env.proto import emulator_controller_pb2 as pb, emulator_controller_pb2_grpc as rpc

        self.channel = grpc.insecure_channel(
            f"{IPv4Address(address)}:8554",
            options=[("grpc.enable_http_proxy", 0), ("grpc.max_receive_message_length", 16 * 1024**2)],
        )
        self.stub = rpc.EmulatorControllerStub(self.channel)
        self.format = pb.ImageFormat(format=pb.ImageFormat.PNG)
        self.capture_after = 0.0
        self.transition = False

    def capture(self) -> bytes:
        import grpc

        # The compositor can still expose the preceding frame when input returns.
        # Credit time already spent persisting the previous step against the wait.
        remaining = self.capture_after - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)
        try:
            frame = self.stub.getScreenshot(self.format, timeout=2)
        except grpc.RpcError as exc:
            raise RuntimeOperationError(f"Emulator screenshot: {exc.code()}") from exc
        payload = frame.image
        if _png_dimensions(payload) != (frame.format.width, frame.format.height) or not payload.endswith(
            b"IEND\xaeB`\x82"
        ):
            raise RuntimeOperationError("incomplete Emulator gRPC frame")
        return payload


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
        result = self.runtime._request(
            "POST", "/task/tear_down", params={"task_type": self.name, "task_idx": 0},
            base_url=self.base_url,
        )
        if not isinstance(result, dict) or result.get("status") != "success":
            raise RuntimeOperationError("official Emulator did not confirm task cleanup")


class DockerEmulatorRuntime(AndroidRuntime):
    """Assign each episode an exclusive Emulator slot from a host-local pool."""

    def __init__(self, config: DockerEmulatorConfig) -> None:
        super().__init__(config)
        self.pool = EmulatorPool(self) if config.elastic else None
        self._slots = () if self.pool else config.slots or (
            DockerEmulatorSlot(config.container_name, config.base_url),
        )
        self._free_slots = list(self._slots)
        self._slot_for: dict[str, DockerEmulatorSlot] = {}
        self._bad_until: dict[DockerEmulatorSlot, float] = {}
        # The server holds one suite per slot. Never replace it until the previous task
        # has been cleaned up, including when the initialize response was lost.
        self._pending_cleanup: dict[DockerEmulatorSlot, _RemoteTask] = {}
        self._screens: dict[str, _EmulatorScreen] = {}
        self._feedback: dict[str, _Feedback] = {}
        self._slot_condition = threading.Condition()

    def prefetch_template(self) -> threading.Thread | None:
        directory = self.config.template_dir
        if not self.config.golden_reset or directory is None:
            return None

        def warm() -> None:
            start = time.monotonic()
            log = logging.getLogger(__name__)
            try:
                size = prefetch(directory)
                log.info("Golden AVD %s prefetched %d MiB in %.2fs", directory, size >> 20, time.monotonic() - start)
            except (OSError, ValueError) as exc:
                log.warning("Golden AVD prefetch skipped: %s", exc)

        thread = threading.Thread(target=warm, name="emulator-prefetch", daemon=True)
        thread.start()
        return thread

    def _request(self, method: str, path: str, *, base_url: str | None = None, **kwargs: Any) -> Any:
        kwargs.setdefault("timeout", self.config.api_timeout)
        url = (base_url or self.config.base_url).rstrip("/") + path
        try:
            # A frozen slot can resume with an expired server keep-alive timer.
            # Use a fresh connection rather than replay a possibly applied request
            # (even GET /suite/reinitialize changes state).
            response = requests.request(method, url, **kwargs)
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

    def _open_screen(self, sandbox_id: str, slot: DockerEmulatorSlot) -> None:
        # Discover the slot's bridge address on every allocation: a container can be
        # replaced under the same name. Never share channels across assignments.
        try:
            address = self._docker(
                "inspect", "-f", "{{range .NetworkSettings.Networks}}{{.IPAddress}} {{end}}",
                slot.container_name, timeout=5,
            ).stdout.decode().strip()
            self._screens[sandbox_id] = _EmulatorScreen(address)
        except (RuntimeOperationError, ValueError, ImportError) as exc:
            logging.warning("%s: gRPC unavailable, using ADB: %s", slot.container_name, exc)

    def _close_screen(self, sandbox_id: str) -> None:
        screen = self._screens.pop(sandbox_id, None)
        if screen is not None:
            screen.channel.close()

    @staticmethod
    def _shutter_drawn(payload: bytes, bounds: tuple[int, int, int, int]) -> bool:
        from PIL import Image

        # On the API 33 Camera2 image the enabled button spans the whole dark
        # bar. The white glyph in its centre can paint *after* the UI dump.
        left, top, right, bottom = bounds
        with Image.open(io.BytesIO(payload)) as image:
            if not (0 <= left < right <= image.width and 0 <= top < bottom <= image.height):
                return False
            side = min(right - left, bottom - top)
            x, y = (left + right - side) // 2, (top + bottom - side) // 2
            hist = image.crop((x, y, x + side, y + side)).convert("L").histogram()
            return sum(hist[230:]) >= side * side * 0.02 and sum(hist[:100]) >= side * side * 0.1

    def _capture_png(self, sandbox_id: str, screenshot: Path) -> bytes:
        feedback = self._feedback.get(sandbox_id)
        if feedback is None or feedback.first_shutter is None:
            return self._capture_frame(sandbox_id, screenshot)
        # Only gate the first frame. Overwrite rejected samples at the same
        # path so the observation hash and the PNG always refer to one frame.
        started = time.monotonic()
        for attempt in range(3):
            if attempt:
                time.sleep(0.3)
            payload = self._capture_frame(sandbox_id, screenshot)
            try:
                if self._shutter_drawn(payload, feedback.first_shutter):
                    _LOG.info("%s: Camera2 first paint captures=%d elapsed_s=%.3f",
                              sandbox_id, attempt + 1, time.monotonic() - started)
                    feedback.first_shutter = None
                    return payload
            except OSError as exc:
                raise RuntimeOperationError("invalid Camera2 launch frame") from exc
        elapsed = time.monotonic() - started
        _LOG.warning("%s: Camera2 shutter not painted after 3 captures in %.3fs", sandbox_id, elapsed)
        raise RuntimeOperationError(f"Camera2 shutter was enabled but not visible in launch frames after {elapsed:.2f}s")

    def _capture_frame(self, sandbox_id: str, screenshot: Path) -> bytes:
        screen = self._screens.get(sandbox_id)
        if screen is not None and screen.transition:
            # Full activity changes may leave the old surface visible to either API.
            # Drain one ADB frame before sampling the compositor, not after every tap.
            screen.transition = False
            self._adb(sandbox_id, "exec-out", "screencap", "-p")
        feedback = self._feedback.get(sandbox_id)
        if feedback is not None:
            feedback.wait()
        if screen is not None:
            try:
                payload = screen.capture()
            except RuntimeOperationError as exc:
                # A screenshot is safe to retry; never replay an action on transport failure.
                logging.warning("%s: falling back to ADB for this episode: %s", sandbox_id, exc)
                self._close_screen(sandbox_id)
            else:
                screenshot.write_bytes(payload)
                return payload
        return super()._capture_png(sandbox_id, screenshot)

    def _golden_identity(self, slot: DockerEmulatorSlot) -> tuple[str, str]:
        # Only the purpose-built entrypoint reconstructs a private writable AVD on
        # restart. Never try a reset/restart against a regular or mismatched slot.
        fmt = ('{{.Id}} {{index .Config.Labels "' + GOLDEN_LABEL + '"}} '
               '{{if .State.Running}}{{range (index .NetworkSettings.Ports "5000/tcp")}}'
               '{{.HostIp}}:{{.HostPort}} {{end}}{{else}}{{range (index .HostConfig.PortBindings "5000/tcp")}}'
               '{{.HostIp}}:{{.HostPort}} {{end}}{{end}}')
        fields = self._docker("inspect", "--type", "container", "-f", fmt, slot.container_name).stdout.split()
        try:
            cid, boot_id, host = (field.decode() for field in fields)
            if (str(UUID(boot_id)) != boot_id or not host.startswith("127.0.0.1:")
                    or slot.base_url.rstrip("/") != f"http://{host}"):
                raise ValueError
        except ValueError as exc:
            raise RuntimeOperationError(f"not a matching Golden AVD slot: {slot.container_name}") from exc
        return cid, boot_id

    def _verify_golden(self, sandbox_id: str, boot_id: str) -> None:
        # `emu` can report KO in stdout. A silent cold boot also keeps /data but
        # changes the kernel boot ID. The dirty marker catches a no-op load.
        current = self._adb(sandbox_id, "emu", "avd", "snapshot", "get", timeout=5)
        if current.splitlines() != [GOLDEN_NAME.encode(), b"OK"]:
            raise RuntimeOperationError("Emulator did not load the requested snapshot")
        state = self._adb(sandbox_id, "wait-for-device", "shell",
                          "cat /proc/sys/kernel/random/boot_id; cat /data/local/tmp/alvarez_golden_id; "
                          "getprop sys.boot_completed; settings get secure sms_default_application",
                          timeout=15)
        if state.decode(errors="replace").splitlines() != [boot_id, "golden-v1", "1", APP_PACKAGES["simple sms messenger"]]:
            raise RuntimeOperationError("Golden AVD boot, disk or SMS role mismatch")

    def _reset_golden(self, sandbox_id: str, slot: DockerEmulatorSlot, cid: str, boot_id: str) -> None:
        try:
            if slot in self._pending_cleanup:
                # A timed-out task handler can still be modifying the guest. AVD
                # restore alone would not reset the external Python server.
                raise RuntimeOperationError("uncertain AndroidWorld server state")
            self._request("GET", "/health", base_url=slot.base_url, timeout=5)
            dirty = self._adb(sandbox_id, "shell", "echo dirty >/data/local/tmp/alvarez_golden_id && sync && echo marked",
                              timeout=5)
            if dirty.strip() != b"marked":
                raise RuntimeOperationError("could not mark AVD before rollback")
            result = self._adb(sandbox_id, "emu", "avd", "snapshot", "load", GOLDEN_NAME, timeout=30)
            if result.strip() != b"OK":
                raise RuntimeOperationError("Emulator rejected Golden AVD restore")
            self._verify_golden(sandbox_id, boot_id)
        except RuntimeOperationError as exc:
            logging.warning("%s: rebuilding Golden AVD and task server once: %s", slot.container_name, exc)
            with self.pool.boot_limit if self.pool else nullcontext():
                self._docker("restart", "-t", "3", cid, timeout=self.config.guest_ready_timeout)
                if self.pool:
                    slot = self.pool.refresh_endpoint(slot)
                    self._slot_for[sandbox_id] = slot
                    if self._golden_identity(slot) != (cid, boot_id):
                        raise RuntimeOperationError("Golden AVD identity changed on restart")
                self._wait_ready(slot.base_url)
                self._verify_golden(sandbox_id, boot_id)
            self._pending_cleanup.pop(slot, None)

    def _check_device(self, sandbox_id: str) -> None:
        # /health only checks the Python AsyncEnv object; it survives an offline AVD.
        boot = self._adb(sandbox_id, "shell", "getprop", "sys.boot_completed", timeout=5)
        if boot.strip() != b"1":
            raise RuntimeOperationError("official Emulator Android boot incomplete")

    def _set_screen(self, sandbox_id: str, screen: tuple[int, int, int]) -> None:
        # The base implementation waits for a valid, correctly sized screenshot before
        # any task mutates the device. A booted but blank/offline slot must sit out.
        try:
            super()._set_screen(sandbox_id, screen)
        except RuntimeOperationError:
            self._set_state(self._get(sandbox_id), SandboxState.ERROR)
            raise

    def _clean_slot(self, slot: DockerEmulatorSlot) -> None:
        remote = self._pending_cleanup.get(slot)
        if remote is not None:
            remote.tear_down()
            del self._pending_cleanup[slot]

    def _freeze(self, slot: DockerEmulatorSlot) -> None:
        # Idle Emulators are not idle: SystemUI re-measures its hidden shade forever (0.2-0.9 core each).
        # Frozen, a slot costs only memory; create() thaws it. Best effort: an unfrozen slot still works.
        try:
            self._docker("pause", slot.container_name, check=False)
        except RuntimeOperationError:
            pass

    def _release_slot(self, sandbox_id: str, *, bad: bool = False, freeze: bool = True) -> None:
        self._feedback.pop(sandbox_id, None)
        self._close_screen(sandbox_id)
        slot = self._slot_for.get(sandbox_id)
        if slot is not None and self.pool:
            try:
                if not bad and freeze:
                    self._docker("pause", slot.container_name)
            except RuntimeOperationError:
                bad = True
            with self._slot_condition:
                self._slot_for.pop(sandbox_id)
                self._pending_cleanup.pop(slot, None)
            self.pool.release(slot, bad=bad)
            return
        if slot is not None and freeze:
            self._freeze(slot)  # still owned by sandbox_id here, so no create() can be thawing it
        with self._slot_condition:
            slot = self._slot_for.pop(sandbox_id, None)
            if slot is not None:
                if bad:
                    self._bad_until[slot] = time.monotonic() + self.config.slot_quarantine_seconds
                self._free_slots.append(slot)
                # The final release may leave the entire pool quarantined.
                self._slot_condition.notify_all()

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

    def create(self, sandbox_id: str, *, teacher: bool = False) -> Sandbox:
        if teacher and not self.pool:
            raise RuntimeOperationError('teacher sessions require the shared elastic pool')
        _validate_id(sandbox_id)
        with self._slot_condition:
            existing = self._sandboxes.get(sandbox_id)
            if sandbox_id in self._slot_for or (existing is not None and existing.state is not SandboxState.STOPPED):
                raise InvalidStateError(f"sandbox already exists: {sandbox_id}")
            sandbox = Sandbox(sandbox_id, SandboxState.BOOTING, _now())
            self._sandboxes[sandbox_id] = sandbox
        verified = False
        try:
            if self.pool:
                # An idle container can disappear between the background check and admission.
                # Replace it once, before the task has made any changes. Never replay actions.
                for attempt in range(2):
                    slot = self.pool.acquire(teacher=True) if teacher else self.pool.acquire()
                    self._slot_for[sandbox_id] = slot
                    try:
                        identity = self._golden_identity(slot)
                        self._docker("unpause", slot.container_name)
                        break
                    except RuntimeOperationError:
                        if attempt:
                            raise
                        logging.warning("Replacing unavailable warm Emulator %s", slot.container_name)
                        self._release_slot(sandbox_id, bad=True)
            else:
                with self._slot_condition:
                    slot = self._take_slot()
                    self._slot_for[sandbox_id] = slot
                identity = self._golden_identity(slot) if self.config.golden_reset else None
                verified = True
                if self._docker("unpause", slot.container_name, check=False).returncode:
                    self._docker("start", slot.container_name)
                    if identity:
                        self._wait_ready(slot.base_url)
            if identity:
                self._reset_golden(sandbox_id, slot, *identity)
                slot = self._slot_for[sandbox_id]  # Restart can remap an elastic port.
            else:
                self._wait_ready(slot.base_url)
                self._check_device(sandbox_id)
                self._clean_slot(slot)
            if self.config.grpc_screenshot:
                self._open_screen(sandbox_id, slot)
            self._bad_until.pop(slot, None)
            return self._set_state(sandbox, SandboxState.READY)
        except Exception:
            self._release_slot(sandbox_id, bad=True, freeze=verified)
            self._sandboxes.pop(sandbox_id, None)
            raise

    def _wait_camera_ready(self, sandbox_id: str) -> tuple[int, int, int, int]:
        # A resumed Camera2 activity can still be showing a blank shutter bar.
        # Wait only on initial launch; never retry a tap or inspect saved media.
        # A single UI dump on a cold worker can take 6–11s and return a null
        # root. Leave room for a second full read, without extending the normal
        # path or letting one stalled adb command consume the entire budget.
        started = time.monotonic()
        deadline = started + min(self.config.api_timeout, 30.0)
        reason = "no shutter"
        for attempt in range(3):
            begin = time.monotonic()
            remaining = deadline - begin
            if remaining <= 0:
                break
            path = f"/data/local/tmp/alvarez-camera-{attempt}.xml"
            try:
                xml = self._adb(sandbox_id, "shell", f"rm -f {path} && uiautomator dump {path} >/dev/null && cat {path}",
                                timeout=min(remaining, 15.0))
                reason = "no enabled shutter with valid bounds"
                for node in ET.fromstring(xml).iter("node"):
                    if (node.get("resource-id") == "com.android.camera2:id/shutter_button"
                            and node.get("enabled") == "true" and node.get("clickable") == "true"):
                        bounds = re.fullmatch(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]", node.get("bounds", ""))
                        if bounds:
                            left, top, right, bottom = map(int, bounds.groups())
                            if left < right and top < bottom:
                                _LOG.info("%s: Camera2 shutter ready attempt=%d elapsed_s=%.3f",
                                          sandbox_id, attempt + 1, time.monotonic() - started)
                                return left, top, right, bottom
            except ET.ParseError:
                reason = "invalid UI XML"
            except RuntimeOperationError as exc:
                if isinstance(exc.__cause__, subprocess.TimeoutExpired):
                    reason = "UI dump timeout"
                elif "null root node" in str(exc):
                    reason = "null UI root"
                else:
                    reason = "ADB error"
            _LOG.warning("%s: Camera2 shutter attempt=%d duration_s=%.3f reason=%s",
                         sandbox_id, attempt + 1, time.monotonic() - begin, reason)
            if attempt < 2:
                time.sleep(min(0.3, max(0.0, deadline - time.monotonic())))
        raise RuntimeOperationError(f"Camera2 shutter did not become ready before first observation: {reason} "
                                    f"after {time.monotonic() - started:.2f}s")

    def _initialize_android_world(self, sandbox_id: str, task: Any) -> dict[str, Any]:
        from alvarezgui.node_agent import android_world_tasks

        name, seed = task.android_world
        if name not in android_world_tasks.DOCKER_TASKS:
            raise InvalidStateError(f"task requires a non-Emulator runtime: {name}")
        slot = self._slot_for[sandbox_id]
        if slot in self._pending_cleanup:
            raise InvalidStateError("previous Emulator task still requires teardown")
        base_url = slot.base_url
        params = {"n_task_combinations": 1, "seed": seed, "task_family": "android_world"}
        self._request("GET", "/suite/reinitialize", params=params, base_url=base_url)
        remote = _RemoteTask(self, name, base_url)
        self._pending_cleanup[slot] = remote
        self._request("POST", "/task/initialize", params={"task_type": name, "task_idx": 0}, base_url=base_url)
        goal = self._request(
            "GET", "/task/goal", params={"task_type": name, "task_idx": 0}, base_url=base_url
        )["goal"]
        # OpenApp lists every candidate app; launching the first (camera) would pre-satisfy the goal.
        if task.home_open_app:
            self._request("POST", "/reset", params={"go_home": True}, base_url=base_url)
            self._wait_for_home(sandbox_id)
        app_names = (() if task.home_open_app or name == "OpenAppTaskEval"
                     else android_world_tasks.task_registry()[name].app_names)
        self._android_world[sandbox_id] = (SimpleNamespace(interaction_cache=""), remote)
        self._tasks[sandbox_id] = task
        shutter = None
        if app_names:
            package = APP_PACKAGES[app_names[0]]
            self._adb(sandbox_id, "shell", "monkey", "-p", package,
                      "-c", "android.intent.category.LAUNCHER", "1")
            # App splash/preview can outlive the first foreground activity. Keep
            # the original settling time, plus a bounded check for slow launches.
            time.sleep(2)
            deadline = time.monotonic() + 6
            while self._foreground_package(sandbox_id) != package:
                if time.monotonic() >= deadline:
                    raise RuntimeOperationError(f"Emulator failed to launch {package}")
                time.sleep(0.2)
            if package == APP_PACKAGES["camera"]:
                shutter = self._wait_camera_ready(sandbox_id)
            foreground = package
        else:
            foreground = self._foreground_package(sandbox_id)
        self._feedback[sandbox_id] = _Feedback(foreground, first_shutter=shutter)
        if sandbox_id in self._screens:
            screen = self._screens[sandbox_id]
            screen.transition = True
            screen.capture_after = time.monotonic() + 1.25
        return {
            "task_kind": task.task_kind,
            "instruction": android_world_tasks.format_instruction(goal),
            "target_package": task.target_package,
            "foreground_package": foreground,
        }

    def _open_app(self, sandbox_id: str, name: str) -> None:
        self._request("POST", "/execute_action", base_url=self._slot_for[sandbox_id].base_url,
                      json={"action_type": "open_app", "app_name": name})
        time.sleep(2)

    def observe(self, sandbox_id: str) -> dict[str, Any]:
        observation = super().observe(sandbox_id)
        feedback = self._feedback.get(sandbox_id)
        if feedback is not None:
            feedback.foreground = observation.get("foreground_package")
        return observation

    def _android_world_reward(self, sandbox_id: str, action: dict[str, Any]) -> dict[str, Any]:
        feedback = self._feedback.get(sandbox_id)
        if feedback is not None:
            feedback.wait(final=True)
        return super()._android_world_reward(sandbox_id, action)

    def execute(self, sandbox_id: str, action: dict[str, Any]) -> dict[str, Any]:
        result = super().execute(sandbox_id, action)
        if action.get("type") not in ("wait", "terminate"):
            feedback = self._feedback.get(sandbox_id)
            if feedback is not None:
                feedback.after_input(action["type"])
            screen = self._screens.get(sandbox_id)
            if screen is not None:
                screen.transition = action["type"] in ("home", "back", "open_app")
        return result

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
        slot = self._slot_for[sandbox_id]
        error: Exception | None = None
        try:
            # An idle elastic slot keeps only Docker paused. Undo the VM stop even
            # when cancellation preceded task initialization, or the next reset hangs.
            if sandbox.state is SandboxState.PAUSED and (self.pool or slot in self._pending_cleanup):
                self._thaw_episode(sandbox_id, slot)
            if not self.pool or sandbox.state is not SandboxState.ERROR:
                self._clean_slot(slot)
        except Exception as exc:
            error = exc
        self._tasks.pop(sandbox_id, None)
        result = self._set_state(sandbox, SandboxState.STOPPED)
        self._release_slot(sandbox_id, bad=error is not None or sandbox.state is SandboxState.ERROR)
        if error is not None:
            raise RuntimeOperationError(f"official Emulator teardown failed: {error}") from error
        return result

    def pause(self, sandbox_id: str) -> Sandbox:
        sandbox = self._get(sandbox_id)
        if sandbox.state is SandboxState.PAUSED:
            return sandbox
        if sandbox.state not in {SandboxState.READY, SandboxState.RUNNING}:
            raise InvalidStateError(f"cannot pause Emulator sandbox in {sandbox.state}")
        paused_at = time.monotonic()
        try:
            if self.pool:
                # Stop the VM clock before Docker freezes the host processes. Otherwise
                # long model waits can trigger a burst of expired guest timers on thaw.
                self._avd_control(sandbox_id, "stop")
            self._docker("pause", self._slot_for[sandbox_id].container_name)
        except RuntimeOperationError:
            if self.pool:
                self._set_state(sandbox, SandboxState.ERROR)
            raise
        if sandbox_id in self._feedback:
            self._feedback[sandbox_id].paused_at = paused_at
        return self._set_state(sandbox, SandboxState.PAUSED)

    def _avd_control(self, sandbox_id: str, command: str) -> None:
        result = self._adb(sandbox_id, "emu", "avd", command, timeout=10)
        if result.strip() != b"OK":
            raise RuntimeOperationError(f"Emulator rejected avd {command}")

    def _thaw_episode(self, sandbox_id: str, slot: DockerEmulatorSlot) -> None:
        self._docker("unpause", slot.container_name)
        if self.pool:
            self._avd_control(sandbox_id, "start")

    def resume(self, sandbox_id: str) -> Sandbox:
        sandbox = self._get(sandbox_id)
        if sandbox.state is SandboxState.RUNNING:
            return sandbox
        if sandbox.state is not SandboxState.PAUSED:
            raise InvalidStateError(f"cannot resume Emulator sandbox in {sandbox.state}")
        slot = self._slot_for[sandbox_id]
        self._set_state(sandbox, SandboxState.RESUMING)
        try:
            self._thaw_episode(sandbox_id, slot)
            if sandbox_id in self._feedback:
                self._feedback[sandbox_id].resume()
            self._wait_ready(slot.base_url)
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
                self._check_device(sandbox_id)
                healthy = True
            except RuntimeOperationError:
                pass
        return Health(sandbox_id, sandbox.state, healthy)

    def capabilities(self) -> Capabilities:
        return Capabilities(pause=True, resume=True, snapshot=False, restore=False)
