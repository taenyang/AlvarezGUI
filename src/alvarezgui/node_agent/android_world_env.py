"""Run android_world task code against an AlvarezGUI sandbox over plain adb.

android_world drives a device through AsyncEnv -> AndroidWorldController -> AndroidEnv. The real
AndroidEnv needs the emulator console and gRPC ports, which our sandboxes do not have. Its
AdbCallParser only needs an object with `execute_command(args, timeout)`, so we hand it one that
shells out to our adb and keep every AdbRequest translation from upstream.
"""

from __future__ import annotations

import base64
import os
import subprocess
import time
from typing import Any, Callable

import numpy as np
from android_env.components import adb_call_parser
from android_env.proto import adb_pb2
from android_world.env import adb_utils, android_world_controller, device_constants, interface, representation_utils
import imageio_ffmpeg
import pydub

# Retro Music tasks write MP3s through pydub; worker hosts have no system ffmpeg, so use the static one.
pydub.AudioSegment.converter = imageio_ffmpeg.get_ffmpeg_exe()

# Markor keeps its notebook in Documents/markor, while upstream seeds and grades Documents/Markor.
# On an emulator /sdcard is case-insensitive, so those are one directory; our sandbox storage is
# case-sensitive, so they were two: tasks seeded notes the app never showed, and work the app saved
# never graded. Point the constant at the name the app itself uses, before any task setup runs.
device_constants.MARKOR_DATA = "/storage/emulated/0/Documents/markor"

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
    env = AdbAsyncEnv(AdbController(AdbAndroidEnv(AdbCommand(run, timeout, reconnect))))
    adb_utils.set_root_if_needed(env.controller)
    return env
