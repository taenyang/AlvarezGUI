"""Run android_world task code against an AlvarezGUI sandbox over plain adb.

android_world drives a device through AsyncEnv -> AndroidWorldController -> AndroidEnv. The real
AndroidEnv needs the emulator console and gRPC ports, which our sandboxes do not have. Its
AdbCallParser only needs an object with `execute_command(args, timeout)`, so we hand it one that
shells out to our adb and keep every AdbRequest translation from upstream.
"""

from __future__ import annotations

import base64
import dataclasses
import logging
import os
import subprocess
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar
import time
import xml.etree.ElementTree as ET
from typing import Any, Callable

import numpy as np
from android_env.components import adb_call_parser
from android_env.proto import adb_pb2
from android_world.env import actuation, adb_utils, android_world_controller, device_constants, interface, representation_utils
from android_world.env.setup_device import apps
from android_world.task_evals.single import browser as browser_tasks
from android_world.task_evals.single import clock as clock_tasks
from android_world.task_evals.single import contacts as contacts_tasks
from android_world.task_evals.single import system as system_tasks
from android_world.task_evals.utils import user_data_generation
import imageio_ffmpeg
import pydub

# Retro Music tasks write MP3s through pydub; worker hosts have no system ffmpeg, so use the static one.
pydub.AudioSegment.converter = imageio_ffmpeg.get_ffmpeg_exe()

# Upstream joins _TMP with a deterministic filename, then deletes it. Concurrent
# initializations of the same task must not overwrite or unlink each other's files.
_fixture_root = ContextVar('android_world_fixture_root', default=tempfile.gettempdir())


class _FixtureRoot(os.PathLike):
    def __fspath__(self) -> str:
        return _fixture_root.get()


user_data_generation._TMP = _FixtureRoot()


_home_open_app = ContextVar("android_world_home_open_app", default=False)


@contextmanager
def fixture_directory(*, home_open_app: bool = False):
    with tempfile.TemporaryDirectory(prefix='aw-fixtures-') as directory:
        token = _fixture_root.set(directory)
        mode = _home_open_app.set(home_open_app)
        try:
            yield
        finally:
            _home_open_app.reset(mode)
            _fixture_root.reset(token)


# Markor keeps its notebook in Documents/markor, while upstream seeds and grades Documents/Markor.
# On an emulator /sdcard is case-insensitive, so those are one directory; our sandbox storage is
# case-sensitive, so they were two: tasks seeded notes the app never showed, and work the app saved
# never graded. Point the constant at the name the app itself uses, before any task setup runs.
device_constants.MARKOR_DATA = "/storage/emulated/0/Documents/markor"

# The image ships AOSP apps, not the Google packages hard-coded upstream. Change both launch and
# oracle mappings; OpenApp's parameter generator uses the latter, so dropping the absent dialer
# also keeps every generated goal solvable on this image.
adb_utils._PATTERN_TO_ACTIVITY = {
    **adb_utils._PATTERN_TO_ACTIVITY,
    "clock": "com.android.deskclock/.DeskClock",
    "contacts": "com.android.contacts/.activities.PeopleActivity",
    "files": "com.android.documentsui/.LauncherActivity",
}
system_tasks._APP_NAME_TO_PACKAGE_NAME = {
    "camera": "com.android.camera2",
    "clock": "com.android.deskclock",
    "contacts": "com.android.contacts",
    "settings": "com.android.settings",
}
_original_bluetooth_off_success = system_tasks.SystemBluetoothTurnOff.is_successful


def _bluetooth_off_success(self, env):
    result = adb_utils.issue_generic_request(
        ["shell", "settings", "get", "global", "bluetooth_on"], env.controller)
    logging.warning("bluetooth_off debug: bluetooth_on=%s", result.generic.output.decode().strip())
    return _original_bluetooth_off_success(self, env)


system_tasks.SystemBluetoothTurnOff.is_successful = _bluetooth_off_success
# AndroidRuntime normally opens app_names[0]. OpenApp must instead begin on the current screen;
# auto-opening the first candidate would satisfy camera goals before the policy acts.
system_tasks.OpenAppTaskEval.app_names = ()

# AOSP Clock opens Alarm after data is cleared, while this official no-op task expects an already
# paused stopwatch on screen. Select that tab during setup rather than making the policy do it.
clock_tasks.ClockStopWatchPausedVerify.app_names = ()
_original_clock_paused_initialize = clock_tasks.ClockStopWatchPausedVerify.initialize_task


def _clock_paused_initialize(self, env):
    _original_clock_paused_initialize(self, env)
    if _home_open_app.get():
        return
    adb_utils.launch_app("clock", env.controller)
    actuation.find_and_click_element("Stopwatch", env.controller)
    time.sleep(1)


clock_tasks.ClockStopWatchPausedVerify.initialize_task = _clock_paused_initialize

# AOSP exposes the tab as description "Stopwatch" plus text "STOPWATCH"; upstream counts two
# case-sensitive matches. Normalize only the text case and retain its Start + Stopwatch oracle.
_original_stopwatch_paused = clock_tasks._is_stopwatch_paused


def _stopwatch_paused(ui_elements, current_activity):
    normalized = [dataclasses.replace(element, text="Stopwatch")
                  if (element.text or "").upper() == "STOPWATCH" else element
                  for element in ui_elements]
    return _original_stopwatch_paused(normalized, current_activity)


clock_tasks._is_stopwatch_paused = _stopwatch_paused

# AOSP also exposes Pause/Lap as visible text, sometimes uppercase, instead of the exact
# content descriptions expected upstream. Normalize labels without changing the running oracle.
_original_stopwatch_running = clock_tasks._is_stopwatch_running


def _stopwatch_running(ui_elements, current_activity):
    normalized = []
    for element in ui_elements:
        label = element.content_description or element.text or ""
        if label.upper() in {"PAUSE", "LAP"}:
            element = dataclasses.replace(element, content_description=label.title())
        normalized.append(element)
    return _original_stopwatch_running(normalized, current_activity)


clock_tasks._is_stopwatch_running = _stopwatch_running

# uiautomator cannot dump AOSP's continuously updating stopwatch and may return the previous page.
# The fragment schedules this runnable only while its stopwatch is running; use that live state first.
_original_clock_running_success = clock_tasks.ClockStopWatchRunning.is_successful


def _clock_running_success(self, env):
    super(clock_tasks.ClockStopWatchRunning, self).is_successful(env)
    current_activity = adb_utils.get_current_activity(env.controller)[0]
    if "DeskClock" in current_activity:
        output = adb_utils.issue_generic_request(
            "shell dumpsys activity com.android.deskclock", env.controller._env).generic.output
        if b"StopwatchFragment$TimeUpdateRunnable" in output:
            return 1.0
    return _original_clock_running_success(self, env)


clock_tasks.ClockStopWatchRunning.is_successful = _clock_running_success

# Chromium's snapshot APK is ARM-only; the x86_64 image already has WebView Shell. Preserve the
# HTML puzzle and its Success! oracle, changing only the browser used to render it. WebView Shell
# has no file:// intent filter, so open the seeded file explicitly instead of going through Files.
BROWSER_ACTIVITY = "org.chromium.webview_shell/.WebViewBrowserActivity"
_BROWSER_PACKAGE = adb_utils.extract_package_name(BROWSER_ACTIVITY)
adb_utils._PATTERN_TO_ACTIVITY["google chrome|chrome"] = BROWSER_ACTIVITY
browser_tasks.BrowserTask.app_names = ()
browser_tasks.BrowserTask.preamble = "task.html is open in WebView Shell."
_original_browser_initialize = browser_tasks.BrowserTask.initialize_task


def _browser_initialize(self, env):
    _original_browser_initialize(self, env)
    for permission in ("READ_EXTERNAL_STORAGE", "READ_MEDIA_IMAGES", "READ_MEDIA_VIDEO", "READ_MEDIA_AUDIO"):
        adb_utils.grant_permissions(_BROWSER_PACKAGE, f"android.permission.{permission}", env.controller)
    source = f"{device_constants.DOWNLOAD_DATA}/task.html"
    target = f"/data/data/{_BROWSER_PACKAGE}/files/task.html"
    # Media permissions do not let this UID read the shared Download HTML. Keep the seeded bytes
    # unchanged but open an app-owned copy; clear_app_data during teardown removes it automatically.
    adb_utils.issue_generic_request(["shell",
        f"mkdir -p /data/data/{_BROWSER_PACKAGE}/files && cp {source} {target} && "
        f"chown -R $(stat -c %u:%g /data/data/{_BROWSER_PACKAGE}) /data/data/{_BROWSER_PACKAGE}/files && "
        f"chmod 700 /data/data/{_BROWSER_PACKAGE}/files && chmod 600 {target}"], env.controller)
    if _home_open_app.get():
        # The same seeded page is available, but not launched until the agent requests it.
        self.preamble = "Open WebView Shell to access task.html."
        return
    open_browser_page(env)


def open_browser_page(env):
    target = f"/data/data/{_BROWSER_PACKAGE}/files/task.html"
    adb_utils.issue_generic_request([
        "shell", "am", "start", "-W", "-n", BROWSER_ACTIVITY, "-d", f"file://{target}",
    ], env.controller)


browser_tasks.BrowserTask.initialize_task = _browser_initialize


def _browser_is_successful(self, env):
    super(browser_tasks.BrowserTask, self).is_successful(env)
    current_package = adb_utils.extract_package_name(adb_utils.get_current_activity(env.controller)[0])
    expected_package = adb_utils.extract_package_name(BROWSER_ACTIVITY)
    if current_package != expected_package:
        return 0.0
    # Submission changes only the DOM. A failed dump can leave the pre-submit page in window_dump.xml,
    # so force a fresh dump instead of grading that stale page; the static puzzle dumps normally.
    adb_utils.issue_generic_request("shell rm -f /sdcard/window_dump.xml", env.controller._env)
    deadline = time.monotonic() + 5
    while True:
        elements = env.get_state().ui_elements
        if any(element.text == "Success!" for element in elements):
            return 1.0
        if time.monotonic() >= deadline:
            return 0.0
        time.sleep(0.5)


browser_tasks.BrowserTask.is_successful = _browser_is_successful

# On this image Clipper's legacy-target warning only has Continue; upstream then insists on an OK
# button that does not exist. The app is nevertheless initialized and clipboard set/get works.
_original_clipper_setup = apps.ClipperApp.setup


def _clipper_setup(cls, env):
    try:
        _original_clipper_setup(env)
    except ValueError as exc:
        if str(exc) != 'Target text "OK" not found.':
            raise


apps.ClipperApp.setup = classmethod(_clipper_setup)

# UIAutomator includes EditText hints but upstream's XML conversion drops them, and this task's
# upstream oracle requires an accessibility forest that our ADB-only environment does not have.
# Feed the same UI elements through the unchanged field-matching validator instead.
_original_xml_to_elements = representation_utils.xml_dump_to_ui_elements


def _xml_to_elements(xml):
    elements = _original_xml_to_elements(xml)
    for element, node in zip(elements, ET.fromstring(xml).iter("node")):
        element.hint_text = node.get("hint") or None
    return elements


representation_utils.xml_dump_to_ui_elements = _xml_to_elements


def _contact_draft_is_successful(self, env):
    super(contacts_tasks.ContactsNewContactDraft, self).is_successful(env)
    return float(contacts_tasks._contact_info_is_entered(
        ui_elements=env.get_state().ui_elements,
        first=self.params["first"], last=self.params["last"],
        phone=self.params["phone"], phone_label=self.params["phone_label"],
    ))


contacts_tasks.ContactsNewContactDraft.is_successful = _contact_draft_is_successful

# Shell arguments over adb's shell channel close at 64 KB; stay well under it.
_SHELL_CHUNK = 30 * 1024


ROOT_RECONNECT_SECONDS = 60.0
UI_DUMP_SECONDS = 60.0


class AdbCommand:
    """The slice of android_env's AdbController that AdbCallParser uses."""

    def __init__(self, run: Callable[..., subprocess.CompletedProcess[bytes]], default_timeout: float,
                 reconnect: Callable[[], object] | None = None) -> None:
        self._run = run
        self._default_timeout = default_timeout
        self._reconnect = reconnect  # Full disconnect + connect of this sandbox's TCP transport.

    def execute_command(self, args: list[str], timeout: float | None = None, device_specific: bool = True) -> bytes:
        del device_specific  # Always our sandbox.
        timeout = self._default_timeout if timeout is None else timeout
        if args[:1] == ["emu"]:
            # AdbCallParser turns this into an ADB_ERROR response, as for any failed adb command.
            raise subprocess.CalledProcessError(1, args, b"adb emu needs the emulator console; sandboxes have none")
        if args[:1] == ["push"]:
            return self._push_file(args[1], args[2], timeout)
        if args[:1] == ["install"]:
            return self._install(args[1:], timeout)
        if args[:2] == ["shell", "monkey"]:
            # The sandbox has no physical keys; monkey then aborts (exit 251) unless system-key
            # events are off, so upstream's monkey app launches would silently do nothing.
            args = ["shell", "monkey", "--pct-syskeys", "0", *args[2:]]
        if args == ["root"]:
            return self._root(timeout)
        completed = self._run(args, timeout=timeout)
        if completed.returncode != 0:
            raise subprocess.CalledProcessError(completed.returncode, args, completed.stdout + completed.stderr)
        return completed.stdout + completed.stderr if args[:1] != ["exec-out"] else completed.stdout

    def _root(self, timeout: float) -> bytes:
        # adb root restarts adbd, which drops the TCP transport; the host adb client can leave it
        # offline for good, so kick a reconnect until the shell answers as root again.
        # `adb reconnect` alone sometimes never revives a dropped TCP device, and with ~30 VMs booting
        # adbd can take well over the old 20 x 0.5 s; both left the sandbox offline for the whole task.
        output = self._run(["root"], timeout=timeout).stdout
        deadline = time.monotonic() + ROOT_RECONNECT_SECONDS
        while True:
            if self._run(["shell", "whoami"], timeout=10).stdout.strip() == b"root":
                return output
            if time.monotonic() > deadline:
                raise subprocess.CalledProcessError(1, ["root"], b"adbd did not come back as root")
            self._run(["reconnect"], timeout=10)
            if self._reconnect is not None:
                self._reconnect()
            time.sleep(1)

    def _push_file(self, local: str, remote: str, timeout: float) -> bytes:
        # The adb client runs in a container that cannot see this host's files, so stream the bytes.
        with open(local, "rb") as stream:
            self.write(remote, stream.read(), timeout)
        return b"1 file pushed.\n"

    def write(self, remote: str, data: bytes, timeout: float) -> None:
        # `adb push` creates missing parent directories; a shell redirect does not. Task setup
        # clears a directory and then pushes into it, so without this the seed files vanish.
        self._run(["shell", f"mkdir -p {_quote(os.path.dirname(remote))}"], timeout=timeout)
        completed = self._run(["shell", f"cat > {_quote(remote)}"], timeout=timeout, input=data)
        if completed.returncode == 0 and self._remote_size(remote, timeout) == len(data):
            return
        # ponytail: stdin forwarding needs `docker exec -i`; base64 chunks are the slow fallback.
        encoded = base64.b64encode(data).decode()
        staging = f"{remote}.b64"
        self._check(["shell", f"rm -f {_quote(staging)}"], timeout)
        for start in range(0, len(encoded), _SHELL_CHUNK):
            self._check(["shell", f"echo -n {encoded[start:start + _SHELL_CHUNK]} >> {_quote(staging)}"], timeout)
        self._check(["shell", f"base64 -d {_quote(staging)} > {_quote(remote)} && rm {_quote(staging)}"], timeout)
        if self._remote_size(remote, timeout) != len(data):
            raise subprocess.CalledProcessError(1, ["push", remote], b"size mismatch after push")

    def _install(self, args: list[str], timeout: float) -> bytes:
        *flags, local = args
        remote = f"/data/local/tmp/aw-{os.getpid()}-{os.path.basename(local)}"
        with open(local, "rb") as stream:
            self.write(remote, stream.read(), timeout)
        try:
            # --bypass-low-target-sdk-block: clipper targets SDK 0, which Android 14+ refuses.
            output = self._check(["shell", "pm", "install", *flags, "--bypass-low-target-sdk-block", remote], timeout)
        finally:
            self._run(["shell", "rm", "-f", remote], timeout=timeout)
        if b"Success" not in output:
            raise subprocess.CalledProcessError(1, ["install", local], output)
        return output

    def _remote_size(self, remote: str, timeout: float) -> int:
        output = self._run(["shell", f"wc -c < {_quote(remote)}"], timeout=timeout).stdout.strip()
        return int(output) if output.isdigit() else -1

    def _check(self, args: list[str], timeout: float) -> bytes:
        completed = self._run(args, timeout=timeout)
        if completed.returncode != 0:
            raise subprocess.CalledProcessError(completed.returncode, args, completed.stdout + completed.stderr)
        return completed.stdout + completed.stderr


def _quote(path: str) -> str:
    return "'" + path.replace("'", "'\\''") + "'"


class AdbAndroidEnv:
    """The AndroidEnvInterface surface android_world uses: execute_adb_call plus screen steps."""

    def __init__(self, adb: AdbCommand) -> None:
        self._adb = adb
        self._parser = adb_call_parser.AdbCallParser(adb)

    def execute_adb_call(self, call: adb_pb2.AdbRequest) -> adb_pb2.AdbResponse:
        if call.WhichOneof("command") == "pull":
            return self._pull(call)
        return self._parser.parse(call)

    def _pull(self, call: adb_pb2.AdbRequest) -> adb_pb2.AdbResponse:
        # `adb pull` would write inside the adb container; exec-out streams the bytes back instead.
        timeout = call.timeout_sec or None
        try:
            content = self._adb.execute_command(["exec-out", f"cat {_quote(call.pull.path)}"], timeout)
        except subprocess.CalledProcessError as exc:
            return adb_pb2.AdbResponse(status=adb_pb2.AdbResponse.Status.ADB_ERROR, error_message=str(exc.output))
        except subprocess.TimeoutExpired:
            return adb_pb2.AdbResponse(status=adb_pb2.AdbResponse.Status.TIMEOUT, error_message="Timeout")
        response = adb_pb2.AdbResponse(status=adb_pb2.AdbResponse.Status.OK)
        response.pull.content = content
        return response

    def step(self, action: Any) -> Any:
        del action
        return _TimeStep()

    def reset(self) -> Any:
        return _TimeStep()

    def close(self) -> None:
        return None


class _TimeStep:
    def __init__(self) -> None:
        # Validators read ui_elements / forest only; pixels are never used for grading.
        self.observation: dict[str, Any] = {"pixels": np.zeros((1, 1, 3), dtype=np.uint8)}


class AdbController(android_world_controller.AndroidWorldController):
    """AndroidWorldController over AdbAndroidEnv, reading UI through uiautomator."""

    def __init__(self, env: AdbAndroidEnv) -> None:
        self._original_env = env
        self._env = env
        self._a11y_method = android_world_controller.A11yMethod.UIAUTOMATOR

    def refresh_env(self) -> None:
        return None

    def get_ui_elements(self) -> list[representation_utils.UIElement]:
        # uiautomator writes an empty file while the UI is still animating, and the dump fails outright
        # while adbd restarts after `adb root`; both clear with time. Retry until a deadline (the old
        # 5 tries, ~15 s, ran out on busy hosts and failed the task with "no element found").
        deadline = time.monotonic() + UI_DUMP_SECONDS
        delay = 1.0
        while True:
            xml = adb_utils.uiautomator_dump(self._env)
            if xml.strip() or time.monotonic() > deadline:
                break
            time.sleep(delay)
            delay = min(delay * 1.5, 5.0)
        if not xml.strip():
            raise RuntimeError(f"uiautomator returned no UI hierarchy for {UI_DUMP_SECONDS:.0f} s")
        return representation_utils.xml_dump_to_ui_elements(xml)


class AdbAsyncEnv(interface.AsyncAndroidEnv):
    """android_world's AsyncAndroidEnv with no overlay app; answers go in interaction_cache."""

    def display_message(self, message: str, header: str = "") -> None:
        return None


def make_env(run: Callable[..., subprocess.CompletedProcess[bytes]], timeout: float,
             reconnect: Callable[[], object] | None = None) -> AdbAsyncEnv:
    def run_with_reconnect(args, timeout=None, input=None):
        completed = run(args, timeout=timeout, input=input)
        if reconnect is not None and completed.returncode != 0:
            output = completed.stdout + completed.stderr
            if b"offline" in output or b"not found" in output:
                reconnect()
                completed = run(args, timeout=timeout, input=input)
        return completed

    env = AdbAsyncEnv(AdbController(AdbAndroidEnv(AdbCommand(run_with_reconnect, timeout, reconnect))))
    adb_utils.set_root_if_needed(env.controller)
    return env
