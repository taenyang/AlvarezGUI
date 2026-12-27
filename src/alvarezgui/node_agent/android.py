from __future__ import annotations

import base64
import hashlib
import re
import shlex
import sqlite3
import struct
import subprocess
import time
import unicodedata
import xml.etree.ElementTree as ET
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Any

from alvarezgui.action import scale_action_to_screen, validate_action
from alvarezgui.node_agent.android_tasks import AndroidTask, resolve_android_task
from alvarezgui.node_agent.runtime import (
    Capabilities,
    InvalidStateError,
    RejectedActionError,
    RuntimeOperationError,
    Sandbox,
    SandboxNotFoundError,
    SandboxState,
    Snapshot,
)


# After launching an AndroidWorld task app, wait (at most APP_CONTENT_SECONDS) for this many meaningful UI
# elements before the first screenshot. ponytail: element-count heuristic; tune if an app's real screen is sparser.
APP_CONTENT_SECONDS = 20.0
APP_CONTENT_ELEMENTS = 4


class AndroidRuntime:
    """Shared task/oracle and ADB behavior; subclasses provide lifecycle and transport."""

    def __init__(self, config: Any) -> None:
        self.config = config
        self._sandboxes: dict[str, Sandbox] = {}
        self._tasks: dict[str, AndroidTask] = {}
        self._screen_sizes: dict[str, tuple[int, int]] = {}
        # The last UI dump since the last input. A dump takes about 2 s (uiautomator waits for an
        # idle UI), so observe() reuses the one that ended execute() or initialize_task().
        # ponytail: assumes the fixtures change only on input; drop the reuse if one animates.
        self._ui_texts: dict[str, set[str]] = {}
        # sandbox_id -> (android_world AsyncEnv, initialized TaskEval).
        self._android_world: dict[str, tuple[Any, Any]] = {}

    def initialize_task(
        self, sandbox_id: str, task_type: str, app_image: str, instruction: str, *, home_open_app: bool = False
    ) -> dict[str, Any]:
        sandbox = self._get(sandbox_id)
        if sandbox.state not in {SandboxState.READY, SandboxState.RUNNING}:
            raise InvalidStateError(f"cannot initialize task in {sandbox.state}")
        task = resolve_android_task(task_type, app_image)
        if task.task_kind == "android_world":
            task = replace(task, home_open_app=home_open_app, screen=parse_screen(getattr(self.config, "android_world_screen", "1080x2400@420")))
        self._ui_texts.pop(sandbox_id, None)
        self._set_screen(sandbox_id, task.screen)
        if task.task_kind == "android_world":
            return self._initialize_android_world(sandbox_id, task)
        try:
            self._adb(sandbox_id, "shell", "am", "force-stop", task.target_package)
            if task.task_kind == "shopping_fixture":
                self._prepare_fixture_network(sandbox_id)
                fixture_url = self._fixture_url(sandbox_id, self.config.shopping_fixture_url)
                self._adb(
                    sandbox_id,
                    "shell",
                    "am",
                    "start",
                    "-n",
                    "org.chromium.webview_shell/.WebViewBrowserActivity",
                    "-d",
                    fixture_url,
                )
                self._wait_for_ui_text(sandbox_id, "Alvarez Test Shop")
            else:
                self._adb(
                    sandbox_id,
                    "shell",
                    "am",
                    "start",
                    "-a",
                    "android.intent.action.MAIN",
                    "-c",
                    "android.intent.category.HOME",
                )
                if task.open_app_drawer:
                    # The same swipe that opened the drawer in var/runs/android-settings-success-20261113.json.
                    self._adb(sandbox_id, "shell", "input", "swipe", "360", "1180", "360", "300", "500")
                    self._wait_for_ui_text(sandbox_id, "Settings")
            self._tasks[sandbox_id] = task
            foreground_package = self._foreground_package(sandbox_id)
        except Exception:
            self._tasks.pop(sandbox_id, None)
            raise
        return {
            "task_kind": task.task_kind,
            "target_package": task.target_package,
            "foreground_package": foreground_package,
        }

    def _set_screen(self, sandbox_id: str, screen: tuple[int, int, int]) -> None:
        """Size the display per task; a sandbox clone keeps the template's, so always set it."""
        width, height, density = screen
        self._adb(sandbox_id, "shell", "wm", "size", f"{width}x{height}")
        self._adb(sandbox_id, "shell", "wm", "density", str(density))
        # screencap keeps the old size for a moment after `wm size`; acting before it settles
        # would map coordinates onto the wrong frame.
        deadline = time.monotonic() + max(self.config.api_timeout, 5.0)
        while self.observe(sandbox_id)["screen_width"] != width or self._screen_sizes[sandbox_id][1] != height:
            if time.monotonic() > deadline:
                raise RuntimeOperationError(f"display did not change to {width}x{height}")
            time.sleep(0.2)

    def _initialize_android_world(self, sandbox_id: str, task: AndroidTask) -> dict[str, Any]:
        from android_world.env import adb_utils

        from alvarezgui.node_agent import android_world_env, android_world_tasks

        self._tasks.pop(sandbox_id, None)
        self._android_world.pop(sandbox_id, None)
        if (task.android_world[0] in android_world_tasks.DOCKER_TASKS
                and not getattr(self.config, "android_world_emulator", False)):
            raise InvalidStateError(f"task requires Docker/Emulator: {task.android_world[0]}")
        env = android_world_env.make_env(
            lambda args, timeout=None, input=None: self._adb_run(sandbox_id, args, timeout, input),
            self.config.api_timeout,
            reconnect=lambda: self._adb_reconnect(sandbox_id),
        )
        env.reset(go_home=True)
        with android_world_env.fixture_directory(home_open_app=task.home_open_app):
            task_eval = android_world_tasks.instantiate(*task.android_world, env=env)
        if task.home_open_app:
            # Like episode_runner, reset *after* the fixtures have been prepared.
            env.reset(go_home=True)
            self._wait_for_home(sandbox_id)
        elif task_eval.app_names:
            adb_utils.launch_app(task_eval.app_names[0], env.controller)
            # launch_app returns as soon as the activity starts; the first screenshot was then often the
            # splash (35/86 blank in eval_6b16d60d), and capable models rightly terminated "app not loaded".
            self._wait_for_app_content(env)
        self._tasks[sandbox_id] = task
        self._android_world[sandbox_id] = (env, task_eval)
        return {
            "task_kind": task.task_kind,
            # Some tasks (calendar/tasks queries) only finalize their goal in initialize_task, so a caller
            # that could not know it in advance reads the one actually in effect back from here.
            "instruction": android_world_tasks.format_instruction(task_eval.goal),
            "target_package": task.target_package,
            "foreground_package": self._foreground_package(sandbox_id),
        }

    def _wait_for_home(self, sandbox_id: str) -> None:
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            if self._foreground_package(sandbox_id) in {"com.android.launcher3", "com.google.android.apps.nexuslauncher"}:
                time.sleep(0.6)  # Allow the transition to finish before capturing step zero.
                return
            time.sleep(0.2)
        raise RuntimeOperationError("AndroidWorld home screen not ready")

    def _open_app(self, sandbox_id: str, name: str) -> None:
        from android_world.env import adb_utils
        from alvarezgui.node_agent import android_world_env

        env, _ = self._android_world[sandbox_id]
        if name.lower() in ("webview shell", "webview", "org.chromium.webview_shell"):
            name = "chrome"
        if (adb_utils.get_adb_activity(name) == android_world_env.BROWSER_ACTIVITY
                and self._tasks[sandbox_id].android_world[0].startswith("Browser")):
            android_world_env.open_browser_page(env)
        else:
            adb_utils.launch_app(name, env.controller)
        self._wait_for_app_content(env)

    @staticmethod
    def _wait_for_app_content(env: Any, deadline_seconds: float = APP_CONTENT_SECONDS) -> None:
        """Until the foreground app shows more than a splash: APP_CONTENT_ELEMENTS visible elements with
        text, a description or a click target (a splash has only its own root and a logo), then one more
        quiet second so a list that is still loading lands too. Times out silently: some screens are sparse."""
        deadline = time.monotonic() + deadline_seconds
        while time.monotonic() < deadline:
            try:
                elements = env.controller.get_ui_elements()
            except Exception:  # A dump fails while the app is still drawing its first frame.
                elements = []
            meaningful = [e for e in elements if e.is_visible and (e.text or e.content_description or e.is_clickable)]
            if len(meaningful) >= APP_CONTENT_ELEMENTS:
                time.sleep(1.0)
                return
            time.sleep(0.5)

    def _android_world_reward(self, sandbox_id: str, action: dict[str, Any]) -> dict[str, Any]:
        env, task_eval = self._android_world[sandbox_id]
        env.interaction_cache = action.get("answer") or ""
        try:
            score = float(task_eval.is_successful(env))
        except sqlite3.OperationalError as exc:
            # Apps create some tables lazily (Retro's playing_queue appears on first playback);
            # a missing table means the agent never produced that state.
            if "no such table" not in str(exc):
                raise
            score = 0.0
        return {
            "total": score,
            "progress": score,
            "success": score >= 1.0,
            "invalid_action": False,
            "safety_penalty": 0.0,
            "reward_version": "android-world-v1",
            "task_kind": "android_world",
            "android_world_task": task_eval.name,
            "termination_requested": True,
        }

    def _adb_run(
        self, sandbox_id: str, args: list[str], timeout: float | None, input: bytes | None = None
    ) -> subprocess.CompletedProcess[bytes]:
        """Raw adb for android_world: the caller reads the exit code and output itself."""
        return subprocess.run(
            [self.config.adb_binary, "-s", self._adb_target(sandbox_id), *args],
            check=False,
            capture_output=True,
            timeout=self.config.api_timeout if timeout is None else timeout,
            input=input,
            stdin=subprocess.DEVNULL if input is None else None,
        )

    def _prepare_fixture_network(self, sandbox_id: str) -> None:
        return None

    def _capture_png(self, sandbox_id: str, screenshot: Path) -> bytes:
        if self.config.network_enabled:
            image = self._screen_bridge_request("GET", "/screen", sandbox_id=sandbox_id)
            if not image.startswith(b"\x89PNG\r\n\x1a\n"):
                raise RuntimeOperationError("screen bridge returned a non-PNG screenshot")
            screenshot.write_bytes(image)
            return image
        self._adb(sandbox_id, "exec-out", "screencap", "-p", output=screenshot)
        return screenshot.read_bytes()

    def observe(self, sandbox_id: str) -> dict[str, Any]:
        sandbox = self._get(sandbox_id)
        if sandbox.state not in {SandboxState.READY, SandboxState.RUNNING}:
            raise InvalidStateError(f"cannot observe sandbox in {sandbox.state}")
        output_dir = self.config.state_dir / "runs" / sandbox_id
        output_dir.mkdir(parents=True, exist_ok=True)
        screenshot = (output_dir / f"screen-{time.time_ns()}.png").resolve()
        payload = self._capture_png(sandbox_id, screenshot)
        width, height = _png_dimensions(payload)
        self._screen_sizes[sandbox_id] = (width, height)
        observation = {
            "sandbox_id": sandbox_id,
            "state": sandbox.state,
            "image_uri": screenshot.as_uri(),
            "screen_hash": hashlib.sha256(payload).hexdigest(),
            "screen_width": width,
            "screen_height": height,
        }
        if sandbox_id in self._tasks:
            observation["foreground_package"] = self._foreground_package(sandbox_id)
            if self._tasks[sandbox_id].target_text is not None:
                ui_text = self._ui_texts.get(sandbox_id)
                observation["ui_text"] = sorted(self._ui_text(sandbox_id) if ui_text is None else ui_text)
        return observation

    def execute(self, sandbox_id: str, action: dict[str, Any]) -> dict[str, Any]:
        sandbox = self._get(sandbox_id)
        if sandbox.state not in {SandboxState.READY, SandboxState.RUNNING}:
            raise InvalidStateError(f"cannot execute action in {sandbox.state}")
        # A thought-action-v1 policy records its reasoning on the action; nothing is executed from it.
        task = self._tasks.get(sandbox_id)
        action = validate_action({key: value for key, value in action.items() if key != "thought"}
                                 if isinstance(action, dict) else action,
                                 allow_open_app=bool(task and task.home_open_app))
        action_type = action["type"]
        self._ui_texts.pop(sandbox_id, None)
        if any(key in action for key in ("x", "x1")):
            if sandbox_id not in self._screen_sizes:
                self.observe(sandbox_id)  # Normalized coordinates need the real screen size.
            action = scale_action_to_screen(action, *self._screen_sizes[sandbox_id])
        # The guest's screen bridge only accepts 720x1280 coordinates (baked into the rootfs image);
        # any other display goes through adb, which the network path also has. _set_screen has
        # already recorded the size of every resized display.
        use_bridge = (self.config.network_enabled
                      and self._screen_sizes.get(sandbox_id, BRIDGE_SCREEN) == BRIDGE_SCREEN)
        if action_type in {"tap", "swipe", "text", "back"} and use_bridge:
            bridge_action: dict[str, Any]
            if action_type == "tap":
                bridge_action = {
                    "action": "swipe", "x1": action["x"], "y1": action["y"],
                    "x2": action["x"], "y2": action["y"], "duration": 100,
                }
            elif action_type == "swipe":
                bridge_action = {
                    "action": "swipe",
                    "x1": action["x1"],
                    "y1": action["y1"],
                    "x2": action["x2"],
                    "y2": action["y2"],
                    "duration": action["duration_ms"],
                }
            elif action_type == "text":
                bridge_action = {"action": "text", "text": action["text"]}
            else:
                bridge_action = {"action": "key", "key": "BACK"}
            try:
                self._screen_bridge_request("POST", "/input", bridge_action, sandbox_id=sandbox_id)
            except RejectedActionError:
                # Same outcome as unparseable output: the model asked for something the device
                # cannot do (off-screen coordinates, empty or non-ASCII text).
                reward = _reward(0.0, False) | {"invalid_action": True}
                if task is not None and task.task_kind == "android_world":
                    reward["reward_version"] = "android-world-v1"
                return {"done": False, "reward": reward}
        elif action_type == "tap":
            # Redroid can drop zero-duration `input tap`; a 100 ms stationary swipe is a reliable tap.
            x, y = str(action["x"]), str(action["y"])
            self._adb(sandbox_id, "shell", "input", "swipe", x, y, x, y, "100")
        elif action_type == "swipe":
            self._adb(
                sandbox_id,
                "shell",
                "input",
                "swipe",
                str(action["x1"]),
                str(action["y1"]),
                str(action["x2"]),
                str(action["y2"]),
                str(action["duration_ms"]),
            )
        elif action_type == "text":
            self._type_text(sandbox_id, action['text'])
        elif action_type == "back":
            self._adb(sandbox_id, "shell", "input", "keyevent", "4")
        elif action_type == "open_app":
            self._open_app(sandbox_id, action["app_name"].strip())
        elif action_type == "home":
            self._adb(sandbox_id, "shell", "input", "keyevent", "3")
        elif action_type == "enter":
            self._adb(sandbox_id, "shell", "input", "keyevent", "66")
        elif action_type == "long_press":
            x, y = str(action["x"]), str(action["y"])
            self._adb(sandbox_id, "shell", "input", "swipe", x, y, x, y, str(action["duration_ms"]))
        elif action_type == "wait":
            time.sleep(action["duration_ms"] / 1000)
        if task is not None and task.task_kind == "android_world":
            # Graded once, when the model finishes: is_successful may pull app databases.
            if action_type != "terminate":
                return {"done": False, "reward": _reward(0.0, False) | {"reward_version": "android-world-v1"}}
            return {"done": True, "reward": self._android_world_reward(sandbox_id, action)}
        if task is not None:
            # The success window starts at the action. A text-checked task's UI dump (about 2 s,
            # after the UI goes idle) usually fills it, so it is not dumped a second time.
            deadline = time.monotonic() + min(self.config.api_timeout, 2.0)
            foreground_package, ui_text = self._task_state(sandbox_id, task)
            while (action_type != "terminate" and not task.succeeded(foreground_package, ui_text)
                   and time.monotonic() < deadline):
                time.sleep(0.05)
                foreground_package, ui_text = self._task_state(sandbox_id, task)
            succeeded = task.succeeded(foreground_package, ui_text)
            if succeeded or action_type == "terminate":
                return {
                    "done": True,
                    "reward": task.reward(
                        foreground_package,
                        terminated=action_type == "terminate",
                        ui_text=ui_text,
                    ),
                }
            return {
                "done": False,
                "reward": task.reward(
                    foreground_package,
                    terminated=False,
                    ui_text=ui_text,
                ),
            }
        if action_type == "terminate":
            raise RuntimeOperationError("Android task was not initialized")
        return {"done": False, "reward": _reward(0.0, False)}

    def phone_agent_host(self, sandbox_id: str) -> str:
        """Host name the guest can use for the control plane."""
        del sandbox_id
        return self.config.network_host_ip

    def shell(self, sandbox_id: str, *args: str, timeout: float | None = None) -> bytes:
        """Run a trusted control-plane ADB command (Device Lab APK provisioning)."""
        return self._adb(sandbox_id, "shell", *args, timeout=timeout)

    def install_apk(self, sandbox_id: str, payload: bytes, package_name: str | None = None) -> None:
        """Stream an APK to pm; the adb client container cannot see host-local files."""
        if not payload:
            raise ValueError("APK payload must not be empty")
        remote = "/data/local/tmp/alvarez-phone-agent.apk"

        def run(args: list[str], data: bytes | None = None) -> subprocess.CompletedProcess[bytes]:
            return self._adb_run(sandbox_id, args, timeout=120, input=data)

        try:
            written = run(["shell", f"cat > {remote}"], payload)
            size = run(["shell", f"wc -c < {remote}"])
            if written.returncode or size.returncode or size.stdout.strip() != str(len(payload)).encode():
                # The Firecracker adb wrapper uses docker exec without -i; stream small chunks instead.
                encoded = base64.b64encode(payload).decode()
                staging = remote + ".b64"
                if run(["shell", f"rm -f {staging}"]).returncode:
                    raise RuntimeOperationError("APK upload failed")
                for start in range(0, len(encoded), 30000):
                    chunk = encoded[start:start + 30000]
                    if run(["shell", f"echo -n {chunk} >> {staging}"]).returncode:
                        raise RuntimeOperationError("APK upload failed")
                if run(["shell", f"base64 -d {staging} > {remote} && rm {staging}"]).returncode:
                    raise RuntimeOperationError("APK upload failed")
                size = run(["shell", f"wc -c < {remote}"])
                if size.returncode:
                    raise RuntimeOperationError("APK upload failed")
            if size.stdout.strip() != str(len(payload)).encode():
                raise RuntimeOperationError("APK upload size mismatch")
            installed = run(["shell", "pm", "install", "-r", remote])
            output = installed.stdout + installed.stderr
            if b"INSTALL_FAILED_UPDATE_INCOMPATIBLE" in output and package_name is not None:
                # Rebuilt debug APKs can have a new key; Device Lab injects all required state again.
                uninstalled = run(["shell", "pm", "uninstall", package_name])
                if uninstalled.returncode:
                    raise RuntimeOperationError("APK signature changed and old package could not be removed")
                installed = run(["shell", "pm", "install", "-r", remote])
                output = installed.stdout + installed.stderr
            if installed.returncode or b"Success" not in output:
                detail = output.decode(errors="replace").strip()[:300]
                raise RuntimeOperationError(f"APK install failed: {detail}")
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeOperationError("APK install command failed") from exc
        finally:
            run(["shell", "rm", "-f", remote])

    def _task_state(
        self, sandbox_id: str, task: AndroidTask
    ) -> tuple[str | None, set[str] | None]:
        return self._foreground_package(sandbox_id), (
            self._ui_text(sandbox_id) if task.target_text is not None else None
        )

    def _ui_text(self, sandbox_id: str) -> set[str]:
        self._adb(sandbox_id, "shell", "uiautomator", "dump", "/sdcard/window.xml")
        payload = self._adb(sandbox_id, "shell", "cat", "/sdcard/window.xml")
        root = ET.fromstring(payload)
        text = {
            value
            for node in root.iter("node")
            for attribute in ("text", "content-desc")
            if (value := node.attrib.get(attribute))
        }
        self._ui_texts[sandbox_id] = text
        return text

    def _wait_for_ui_text(self, sandbox_id: str, target: str) -> None:
        # Right after a boot the first WebView load can pass 5 s, and a dump can fail (time out,
        # or write no file); both cleared on retry, so keep polling until the deadline.
        deadline = time.monotonic() + min(self.config.api_timeout, 15.0)
        error: Exception | None = None
        while time.monotonic() < deadline:
            try:
                if target in self._ui_text(sandbox_id):
                    return
            except (RuntimeOperationError, ET.ParseError) as exc:
                error = exc
            time.sleep(0.1)
        raise RuntimeOperationError(f"Android fixture did not load: {target}") from error

    def _foreground_package(self, sandbox_id: str) -> str | None:
        output = self._adb(sandbox_id, "shell", "dumpsys", "activity", "activities")
        text = output.decode(errors="replace")
        for pattern in (
            r"mResumedActivity:.*?\b([A-Za-z_][\w.]*)/",
            r"mCurrentFocus=.*?\b([A-Za-z_][\w.]*)/",
        ):
            match = re.search(pattern, text)
            if match:
                return match.group(1)
        return None

    def snapshot(self, sandbox_id: str) -> Snapshot:
        self._get(sandbox_id)
        raise InvalidStateError("Android runtime does not support snapshots")

    def restore(self, sandbox_id: str, snapshot_id: str) -> Sandbox:
        self._get(sandbox_id)
        raise InvalidStateError("Android runtime does not support snapshot restore")

    def capabilities(self) -> Capabilities:
        return Capabilities(snapshot=False, restore=False)

    def _adb_timeout(self, deadline: float | None) -> float:
        if deadline is None:
            return self.config.api_timeout
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeOperationError("ADB call exceeded readiness timeout")
        return min(self.config.api_timeout, remaining)

    def _type_text(self, sandbox_id: str, text: str) -> None:
        # Android's virtual keyboard cannot map e.g. é via `input text` (exit 255).
        # Use its native dead keys instead; never substitute text or change the clipboard.
        accents = {0x301: 'E', 0x300: 'GRAVE', 0x302: 'I', 0x303: 'N', 0x308: 'U'}
        text = unicodedata.normalize('NFC', text)
        for chunk in re.findall(r'[\x00-\x7f]{1,50}|[^\x00-\x7f]', text):
            if not chunk.isascii():
                parts = unicodedata.normalize('NFD', chunk)
                if len(parts) == 2 and parts[0].isascii() and parts[0].isalpha() and ord(parts[1]) in accents:
                    self._adb(sandbox_id, 'shell', 'input', 'keycombination', 'KEYCODE_ALT_LEFT',
                              'KEYCODE_' + accents[ord(parts[1])])
                    key = 'KEYCODE_' + parts[0].upper()
                    if parts[0].isupper():
                        self._adb(sandbox_id, 'shell', 'input', 'keycombination', 'KEYCODE_SHIFT_LEFT', key)
                    else:
                        self._adb(sandbox_id, 'shell', 'input', 'keyevent', key)
                    continue
            # adb re-joins argv into a shell command. The IME loses long strings.
            self._adb(sandbox_id, 'shell', 'input', 'text', shlex.quote(chunk.replace(' ', '%s')))

    def _adb(
        self,
        sandbox_id: str,
        *args: str,
        output: Path | None = None,
        timeout: float | None = None,
    ) -> bytes:
        try:
            return self._adb_once(sandbox_id, args, output, timeout)
        except RuntimeOperationError as exc:
            # `adb kill-server` is the only way to clear ghost offline entries, and it drops every
            # other connection with it; a shared host runs the worker and hand-driven sessions.
            if "not found" not in str(exc) or not self._adb_connect(sandbox_id):
                raise
        return self._adb_once(sandbox_id, args, output, timeout)

    def _adb_connect(self, sandbox_id: str) -> bool:
        """Re-establish the transport; subclasses whose adbd can vanish override this."""
        return False

    def _adb_reconnect(self, sandbox_id: str) -> bool:
        """Drop and re-open the transport: a TCP device left offline by an adbd restart needs both."""
        try:
            subprocess.run([self.config.adb_binary, "disconnect", self._adb_target(sandbox_id)],
                           check=False, capture_output=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            pass
        return self._adb_connect(sandbox_id)

    def _adb_once(
        self,
        sandbox_id: str,
        args: tuple[str, ...] | list[str],
        output: Path | None,
        timeout: float | None,
    ) -> bytes:
        command = [self.config.adb_binary, "-s", self._adb_target(sandbox_id), *args]
        call_timeout = self.config.api_timeout if timeout is None else min(self.config.api_timeout, timeout)
        if call_timeout <= 0:
            raise RuntimeOperationError("ADB call exceeded readiness timeout")
        try:
            if output is None:
                completed = subprocess.run(
                    command,
                    check=False,
                    capture_output=True,
                    timeout=call_timeout,
                )
            else:
                with output.open("wb") as stream:
                    completed = subprocess.run(
                        command,
                        check=False,
                        stdout=stream,
                        stderr=subprocess.PIPE,
                        timeout=call_timeout,
                    )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeOperationError("ADB action timed out") from exc
        except OSError as exc:
            raise RuntimeOperationError("ADB executable is unavailable") from exc
        if completed.returncode != 0:
            operation = " ".join(args[:3])
            detail = (completed.stderr or completed.stdout or b"").decode(errors="replace").strip()
            if args[:3] == ("shell", "input", "text"):
                detail = "text input omitted"
            raise RuntimeOperationError(
                f"ADB action failed: {operation} (exit {completed.returncode}): {detail[:240]}"
            )
        return b"" if output is not None else completed.stdout

    def _get(self, sandbox_id: str) -> Sandbox:
        _validate_id(sandbox_id)
        try:
            return self._sandboxes[sandbox_id]
        except KeyError as exc:
            raise SandboxNotFoundError(sandbox_id) from exc

    def _set_state(self, sandbox: Sandbox, state: SandboxState) -> Sandbox:
        updated = replace(sandbox, state=state)
        self._sandboxes[sandbox.sandbox_id] = updated
        if state is SandboxState.STOPPED:
            self._screen_sizes.pop(sandbox.sandbox_id, None)
            self._ui_texts.pop(sandbox.sandbox_id, None)
            self._android_world.pop(sandbox.sandbox_id, None)
        return updated


BRIDGE_SCREEN = (720, 1280)


def parse_screen(value: str) -> tuple[int, int, int]:
    match = re.fullmatch(r"(\d{3,4})x(\d{3,4})@(\d{2,3})", value)
    if match is None:
        raise ValueError(f"screen must look like 1080x2400@420, got {value!r}")
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def _png_dimensions(payload: bytes) -> tuple[int, int]:
    if len(payload) >= 24 and payload[:8] == b"\x89PNG\r\n\x1a\n" and payload[12:16] == b"IHDR":
        width, height = struct.unpack(">II", payload[16:24])
        if width and height:
            return width, height
    raise RuntimeOperationError("screenshot is not a PNG with a valid IHDR header")


def _validate_id(value: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,254}", value):
        raise ValueError("ID must be a non-empty path-safe string")
    if value.endswith(".") or PureWindowsPath(value).is_reserved():
        raise ValueError("ID must be a non-empty path-safe string")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _reward(total: float, success: bool) -> dict[str, Any]:
    return {
        "total": total,
        "progress": total,
        "success": success,
        "invalid_action": False,
        "safety_penalty": 0.0,
        "reward_version": "android-v1",
    }
