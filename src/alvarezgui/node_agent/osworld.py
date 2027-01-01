"""osworld runtime: one Docker desktop container per episode, driven over its in-guest HTTP server.

The pinned checkout supplies app-specific getters and setup controllers. The runtime owns the
container, per-episode cache, file transfer and action protocol.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

import requests

from alvarezgui.action import scale_action_to_screen, validate_action
from alvarezgui.node_agent import osworld_desktop, osworld_proxy, osworld_ready, osworld_tasks, osworld_template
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
CHROME_PORT = 9222
VLC_PORT = 8080
# A click returns before the UI repaints; without this the next /screenshot shows the old frame.
SETTLE_SECONDS = 0.3
# multi_apps/2373b66a: the pinned Jammy guest's signed APT index selects this
# exact build. Do not install a host-supplied package against another index.
_SYSSTAT_APT = 'echo {CLIENT_PASSWORD} | sudo -S apt-get install -y sysstat && command -v sar'
_SYSSTAT_DEB = 'sysstat_12.5.2-2ubuntu0.2_amd64.deb'
_SYSSTAT_URL = 'https://security.ubuntu.com/ubuntu/pool/main/s/sysstat/' + _SYSSTAT_DEB
_SYSSTAT_SHA256 = '92ccc9017f896e6f24f2377a1fbd7bc3de02d85b08e1a94c067ceb71109235dc'
# Upstream PythonController's prefix: disable the corner failsafe and fix Linux shift detection,
# so pyautogui.write() types symbols like "|" and "?" correctly.
PYAUTOGUI_PREFIX = (
    "import pyautogui; import time; import platform; "
    "pyautogui.FAILSAFE = False; "
    "_osworld_linux_shift_chars = '~!@#$%^&*()_+' + chr(123) + chr(125) + '|:\">?'; "
    "pyautogui.isShiftCharacter = lambda character: character.isupper() or "
    "character in _osworld_linux_shift_chars; "
)


def _first_window(domain: str, steps: list[dict]) -> tuple[str, bool] | None:
    # Only single-application tasks whose setup ends by opening a window.
    # Some tasks intentionally start on the desktop or run additional UI actions.
    if not steps:
        return None
    last = steps[-1]
    if domain == 'vs_code' and last['type'] == 'activate_window':
        if any(s['type'] == 'launch' and s['parameters']['command'][:1] == ['code'] for s in steps):
            return 'code.Code', False
    if domain == 'gimp' and last['type'] == 'launch':
        cmd = last['parameters']['command']
        if cmd[:1] == ['gimp']:
            return 'gimp.Gimp', len(cmd) > 1
    if (domain == 'libreoffice_impress' and last['type'] == 'launch'
            and last['parameters']['command'] == ['libreoffice', '--impress']):
        return 'libreoffice.libreoffice-impress', False
    if domain in ('libreoffice_calc', 'libreoffice_writer', 'libreoffice_impress') and last['type'] == 'open':
        return 'libreoffice.' + domain.replace('_', '-'), False
    return None


def _guest_setup_command(command: str | list[str]) -> str | list[str] | None:
    """Adapt the pinned setup to the Ubuntu template without changing task goals or scoring."""
    if command == ["update-desktop-database"]:
        # The task edits only this user's launcher. System application directories are read-only.
        return ["update-desktop-database", "/home/user/.local/share/applications"]
    if not isinstance(command, str):
        return command
    sudo = "echo {CLIENT_PASSWORD} | sudo -S "
    if command == "mkdir /home/test1":
        # /home is root-owned in the guest. Prepare only the directory, not the requested user.
        return f"{sudo}mkdir -p /home/test1 && test -d /home/test1"
    if command == f"{sudo}su - charles":
        # This infeasible task needs a missing account. Verify that precondition instead of
        # attempting an interactive switch, which fails on precisely the desired image.
        return "getent passwd charles >/dev/null; test $? -eq 2"
    if command == f"{sudo}apt-get update && {sudo}apt-get install sysstat":
        # PackageKit holds the lists lock during boot. Use the template's signed package index.
        return _SYSSTAT_APT
    if (command.startswith('SETTINGS_PATH="$HOME/.config/Code/User/settings.json"; ')
            and '''jq '. + {"workbench.colorTheme": "Red"}' ''' in command):
        # jq is absent and the upstream shell expression can mv a nonexistent temp file.
        script = ("from pathlib import Path; import json; p = Path.home()/'.config/Code/User/settings.json'; "
                  "p.parent.mkdir(parents=True, exist_ok=True); "
                  "data = json.loads(p.read_text()) if p.exists() else {}; "
                  "data['workbench.colorTheme'] = 'Red'; p.write_text(json.dumps(data))")
        return "python3 -c " + shlex.quote(script)
    if command == f"{sudo}apt update -y && {sudo}apt install jq -y":
        return None  # The following jq command is implemented below with guest Python.
    unzip = f"{sudo}apt-get update -y && {sudo}apt-get install unzip -y && unzip "
    if command.startswith(unzip):
        return "unzip " + command.removeprefix(unzip)
    match = re.fullmatch(r"(.*cd /home/user/\.config/google-chrome/Default && )jq '\. \+ (\{.*\})' "
                         r"Preferences > temp && mv temp Preferences", command)
    if not match:
        return command
    patch = json.loads(match[2])
    script = ("import json, pathlib; p = pathlib.Path('Preferences'); "
              f"d = json.loads(p.read_text()); d.update({patch!r}); "
              "p.with_name('temp').write_text(json.dumps(d)); p.with_name('temp').replace(p)")
    return match[1] + "python3 -c " + shlex.quote(script)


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
    download_proxy: str = field(default='', repr=False)
    guest_proxy: str = field(default='', repr=False)
    template_dir: Path | None = None
    disable_thp: bool = False
    keep_base_cache: bool = False
    desktop_agent: bool = False
    desktop_agent_slots: int | None = None
    adaptive_settle: bool = False
    fixture_dir: Path | None = None
    qmp_pause: bool = False
    tmpfs_overlay: bool = False
    fixture_cache_dir: Path | None = None
    grading_proxy: str = field(default='', repr=False)
    offline_vscode: bool = False
    desktop_proxy: bool = False

    def __post_init__(self) -> None:
        # GNOME expects an HTTP endpoint. Authenticated upstreams always use a
        # loopback HTTP adapter, including when the upstream itself uses TLS.
        if self.desktop_proxy and (self.fixture_dir is not None or not (
                self.guest_proxy.startswith('http://') or '@' in self.guest_proxy)):
            raise ValueError('desktop proxy requires an HTTP or authenticated guest proxy on a general worker')
        if self.offline_vscode and (self.fixture_dir is None or self.guest_proxy):
            raise ValueError('offline VS Code requires an offline fixture directory and no guest proxy')
        userinfo = r"(?:[a-zA-Z0-9._~!$&'()*+,;=-]|%[0-9a-fA-F]{2})+"
        for proxy in (self.guest_proxy, self.grading_proxy):
            if not proxy:
                continue
            match = re.fullmatch(rf'https?://(?:({userinfo}):{userinfo}@)?[a-zA-Z0-9.-]+:([0-9]{{1,5}})', proxy)
            if not match or not 0 < int(match[2]) <= 65535 or '%3a' in (match[1] or '').lower():
                raise ValueError('expected HTTP(S) proxy host:port with optional URL-encoded username:password')


def _guest_install_command(command: str | list[str], endpoint: Callable[[], str]) -> str | list[str]:
    """Resolve the proxy only for actual installs, never for unrelated postconfig commands."""
    if isinstance(command, list):
        if command[:2] in (["pip", "install"], ["pip3", "install"]):
            return [*command[:2], "--proxy", endpoint(), *command[2:]]
        if command[:2] == ["code", "--install-extension"]:
            proxy = endpoint()
            return ["env", f"http_proxy={proxy}", f"https_proxy={proxy}", f"HTTP_PROXY={proxy}",
                    f"HTTPS_PROXY={proxy}", "NO_PROXY=localhost,127.0.0.1,::1", *command]
        return command
    # sudo strips environment variables; pass apt/pip options to the installer itself.
    def apt_options(m: re.Match) -> str:
        proxy = endpoint()
        apt = f"-o Acquire::http::Proxy={proxy} -o Acquire::https::Proxy={proxy}"
        return f"{m[1]}{m[2]} {apt} {m[3]}" + (" -y" if m[3] == "install" else "")

    command = re.sub(r"(^|sudo -S )(apt(?:-get)?) (update|install)\b( -y\b)?", apt_options, command)
    return re.sub(r"(^|sudo -S )(pip3? install)\b", lambda m: f"{m[0]} --proxy {endpoint()}", command)


class _DesktopClient:
    """Per-clone connection. No proxies, redirects or automatic retries of POSTs."""

    def __init__(self, port: int, token: str):
        self.url = f"http://127.0.0.1:{port}"
        self.session = requests.Session()
        self.session.trust_env = False
        self.session.headers['Authorization'] = 'Bearer ' + token

    def request(self, path: str, timeout: float, action: dict | None = None) -> bytes:
        try:
            response = self.session.post(self.url + path, json=action, timeout=timeout, allow_redirects=False)
        except requests.RequestException as exc:
            raise RuntimeOperationError(f"desktop agent {path} failed: {exc}") from exc
        if response.status_code != 200:
            raise RuntimeOperationError(f"desktop agent {path} returned HTTP {response.status_code}")
        return response.content

    def wait_ready(self) -> None:
        deadline = time.monotonic() + 5
        while True:
            try:
                if self.request('/ready', 0.5) == b'desktop-v1':
                    return
            except RuntimeOperationError:
                pass  # QEMU forwards the port before the Python listener is ready.
            if time.monotonic() >= deadline:
                raise RuntimeOperationError('desktop agent startup timed out')
            time.sleep(0.05)


class OsworldRuntime:
    """Per-episode container; the image's desktop boots once and is thrown away with the episode."""

    def __init__(self, config: OsworldConfig) -> None:
        self.config = config
        self._fixture_hashes: dict[str, str] = {}
        if config.fixture_dir is not None and config.fixture_cache_dir is not None:
            raise ValueError('choose either an offline fixture directory or a general worker cache')
        self._fixture_root = config.fixture_dir or config.fixture_cache_dir
        if self._fixture_root is not None:
            # Same URL digest -> byte digest manifest as check_osworld_trajectories.
            manifest = self._fixture_root / 'manifest.json'
            try:
                hashes = json.loads(manifest.read_text(encoding='utf-8'))
            except (OSError, ValueError) as exc:
                raise RuntimeOperationError(f'cannot read fixture manifest: {manifest}') from exc
            if not isinstance(hashes, dict) or not hashes or not all(
                isinstance(h, str) and re.fullmatch(r'[0-9a-f]{64}', h)
                for pair in hashes.items() for h in pair
            ):
                raise RuntimeOperationError(f'invalid fixture manifest: {manifest}')
            self._fixture_hashes = hashes
        self._session = requests.Session()
        self._sandboxes: dict[str, Sandbox] = {}
        self._tasks: dict[str, dict[str, Any]] = {}
        # Evaluations and fast rollouts can share a worker. Never change the
        # timing of other sandboxes (including Device Lab) via shared config.
        self._reference_timing: set[str] = set()
        # Pending first observation only. A bare `code` restores Settings on the pinned template.
        self._vscode_first_frame: dict[str, bool] = {}
        self._environments: dict[str, SimpleNamespace] = {}
        self._proxy_endpoints: dict[str, dict[str, str]] = {}
        self._screen_sizes: dict[str, tuple[int, int]] = {}
        self._desktops: dict[str, _DesktopClient] = {}
        self._port_for: dict[str, int] = {}
        self._condition = threading.Condition()
        self._capacity = 0
        self.set_capacity(config.capacity)
        self._retry_after = 0.0
        self._worker_lock = None
        self._owner = ""
        self.restored: set[str] = set()
        self._qmp_controls: dict[str, tempfile.TemporaryDirectory] = {}

    def set_capacity(self, capacity: int) -> None:
        """Resize without remapping active guests. A shrinking pool drains before admitting work."""
        if capacity < 1 or self.config.port_base + 3 * capacity > 65536:
            raise ValueError("invalid OSWorld port range")
        with self._condition:
            if capacity == self._capacity:
                return
            self._capacity = capacity
            used = set(self._port_for.values())
            self._free_ports = [p for p in range(self.config.port_base, self.config.port_base + 3 * capacity, 3)
                                if p not in used]
            self._condition.notify_all()

    def start_worker(self, node_id: str) -> None:
        """Only the long-lived worker owns this lock. Smoke checks/builders never reap containers."""
        import fcntl

        state = self.config.state_dir.resolve()
        owner = hashlib.sha256(f"{state}\0{node_id}".encode()).hexdigest()[:24]
        guard = (state / f"osworld-{owner}.lock").open("a")
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # Exclusive lock proves the previous local worker has exited. Match both the label
            # and worker-specific name, then remove by immutable ID, never by a reused name.
            result = self._docker("ps", "-a", "--no-trunc", "--filter", f"label=alvarez.osworld.worker={owner}",
                                  "--format", "{{.ID}} {{.Names}}")
            for line in result.stdout.decode().splitlines():
                cid, name = line.split()
                if name.startswith(f"alvarez-osworld-{owner}-") and re.fullmatch(r"[0-9a-f]{64}", cid):
                    logging.getLogger(__name__).warning("Removing stale OSWorld container %s", name)
                    self._remove_container(cid)
        except BaseException:
            guard.close()
            raise
        self._worker_lock = guard  # held until the worker process exits
        self._owner = owner

    def _template_inputs(self) -> dict:
        if not self.config.kvm or not self.config.vm_image:
            raise RuntimeOperationError("OSWorld templates require KVM and a VM image")
        disk = self.config.vm_image.resolve()
        stat = disk.stat()
        image = self._docker("image", "inspect", "--format", "{{.Id}}", self.config.image).stdout.decode().strip()
        return {"version": 1, "image": image, "disk": str(disk), "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns, "cpus": self.config.cpus, "memory": self.config.memory,
                "host": os.uname().nodename, "kernel": os.uname().release}

    def build_template(self, target: Path, settle_seconds: float = 10) -> None:
        """Build from a fresh, task-free guest on a dedicated runtime/port range."""
        target = target.resolve()
        if target.exists():
            raise FileExistsError(target)
        inputs = self._template_inputs()
        sid = "builder-" + uuid.uuid4().hex[:12]
        name = self._container_name(sid)
        with tempfile.TemporaryDirectory(dir=target.parent, prefix=".ow-") as tmp:
            directory = Path(tmp)
            self._port_for[sid] = self.config.port_base
            try:
                self._docker_run(sid, self.config.port_base, template=directory, image_id=inputs["image"])
                self._wait_ready(sid)
                time.sleep(settle_seconds)
                self._screenshot(sid)
                osworld_template.capture(directory, self.config.api_timeout)
                if self._docker("wait", name).stdout.strip() != b"0":
                    raise RuntimeOperationError("template QEMU did not exit cleanly")
            finally:
                self._port_for.pop(sid, None)
                self._remove_container(name, check=False)
            (directory / "qmp").unlink(missing_ok=True)
            sizes = {f: (directory / f).stat().st_size for f in osworld_template.FILES}
            if not all(sizes.values()):
                raise RuntimeOperationError("empty OSWorld template file")
            manifest = {"inputs": inputs, "sizes": sizes}
            (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            directory.rename(target)

    def _validated_template_image(self, directory: Path) -> str:
        inputs = self._template_inputs()
        manifest = json.loads((directory / "manifest.json").read_text())
        sizes = {f: (directory / f).stat().st_size for f in osworld_template.FILES}
        if not all(sizes.values()) or manifest != {"inputs": inputs, "sizes": sizes}:
            raise RuntimeOperationError("incompatible or incomplete OSWorld template")
        return inputs["image"]

    def prefetch_template(self) -> threading.Thread | None:
        """Warm the migration stream and overlays once, without blocking the heartbeat."""
        directory = self.config.template_dir
        if not directory or not self.config.kvm:
            return None

        def warm() -> None:
            start = time.monotonic()
            log = logging.getLogger(__name__)
            try:
                self._validated_template_image(directory)
                # Do not scan the 23 GiB base disk or keep a second copy of RAM in Python.
                buffer = bytearray(4 << 20)
                for filename in osworld_template.FILES:
                    with (directory / filename).open('rb', buffering=0) as stream:
                        while stream.readinto(buffer):
                            pass
                log.info("OSWorld template %s prefetched in %.2fs", directory, time.monotonic() - start)
            except (OSError, ValueError, RuntimeOperationError) as exc:
                log.warning("OSWorld template prefetch skipped: %s", exc)

        thread = threading.Thread(target=warm, name="osworld-prefetch", daemon=True)
        thread.start()
        return thread

    def _try_restore(self, sid: str) -> bool:
        directory = self.config.template_dir
        if directory is None or time.monotonic() < self._retry_after:
            return False
        try:
            image_id = self._validated_template_image(directory)
            for attempt in range(2):
                try:
                    control = tempfile.TemporaryDirectory(prefix='ow-qmp-')
                    try:
                        self._docker_run(sid, self._port_for[sid], template=directory, control=Path(control.name),
                                         image_id=image_id)
                        osworld_template.wait_running(Path(control.name), min(30, self.config.ready_timeout))
                        self._wait_ready(sid, restoring=True)
                        self._sync_clock(sid)
                        if self.config.qmp_pause and sid not in self._reference_timing:
                            self._qmp_controls[sid] = control
                    finally:
                        if sid not in self._qmp_controls:
                            control.cleanup()
                    self.restored.add(sid)
                    return True
                except (OSError, ValueError, RuntimeOperationError) as exc:
                    self._remove_container(self._container_name(sid), check=False)
                    if attempt or not isinstance(exc, TimeoutError):
                        raise
                    logging.getLogger(__name__).warning("OSWorld restore timed out for %s; retrying once", sid)
        except (OSError, ValueError, RuntimeOperationError) as exc:
            self._retry_after = time.monotonic() + 60
            logging.getLogger(__name__).warning("OSWorld template %s unavailable; cold boot for 60s: %s", directory, exc)
        return False

    def _sync_clock(self, sid: str) -> None:
        # KVM usually adjusts wall time on resume. Avoid running a privileged command unless needed.
        current = self._command(sid, ["date", "+%s"]).strip()
        if current.isdigit() and abs(int(current) - time.time()) < 2:
            return
        password = shlex.quote(os.environ.get("ALVAREZ_OSWORLD_GUEST_PASSWORD", "password"))
        command = f"printf '%s\\n' {password} | sudo -kS date -s @{time.time():.3f} +%s"
        result = self._post(sid, "/execute", {"command": command, "shell": True})
        if not isinstance(result, dict) or result.get("returncode") != 0:
            raise RuntimeOperationError("could not set restored guest clock")

    def _desktop_slot(self, port: int) -> bool:
        # Fixed slot index, independent of allocation order and live capacity changes.
        limit = self.config.desktop_agent_slots
        return self.config.desktop_agent and (limit is None or port < self.config.port_base + 3 * limit)

    def _start_desktop(self, sid: str) -> None:
        # Only template clones have the extra QEMU forward. Let Docker allocate a
        # loopback port so existing worker slot numbers and service ports stay valid.
        address = self._docker('port', self._container_name(sid), f'{osworld_desktop.PORT}/tcp').stdout.strip()
        match = re.fullmatch(rb'127\.0\.0\.1:(\d+)', address)
        if not match:
            raise RuntimeOperationError('missing desktop agent loopback port')
        token = uuid.uuid4().hex
        client = _DesktopClient(int(match[1]), token)
        path = f'/tmp/ow-desktop-{uuid.uuid4().hex}.py'
        try:
            self._upload(sid, path, Path(osworld_desktop.__file__))
            self._post(sid, '/setup/launch', {'command': ['python', path, token], 'shell': False})
            client.wait_ready()
        except Exception:
            client.session.close()
            raise
        self._desktops[sid] = client

    def _drop_desktop(self, sid: str) -> None:
        client = self._desktops.pop(sid, None)
        if client is not None:
            client.session.close()

    # -- lifecycle ---------------------------------------------------------------------------

    def create(self, sandbox_id: str, *, reference_timing: bool = False) -> Sandbox:
        _validate_id(sandbox_id)
        with self._condition:
            while True:
                existing = self._sandboxes.get(sandbox_id)
                if existing is not None and existing.state is not SandboxState.STOPPED:
                    raise InvalidStateError(f"sandbox already exists: {sandbox_id}")
                if self._free_ports and len(self._port_for) < self._capacity:
                    break
                self._condition.wait()
            self._port_for[sandbox_id] = self._free_ports.pop(0)
            sandbox = Sandbox(sandbox_id, SandboxState.BOOTING, _now())
            self._sandboxes[sandbox_id] = sandbox
            if reference_timing:
                self._reference_timing.add(sandbox_id)
        try:
            if not self._try_restore(sandbox_id):
                self._docker_run(sandbox_id, self._port_for[sandbox_id])
                self._wait_ready(sandbox_id)
            elif not reference_timing and self._desktop_slot(self._port_for[sandbox_id]):
                try:
                    self._start_desktop(sandbox_id)
                except RuntimeOperationError as exc:
                    logging.getLogger(__name__).warning('Desktop agent unavailable for %s: %s', sandbox_id, exc)
            return self._set_state(sandbox, SandboxState.READY)
        except Exception:
            self._remove_container(self._container_name(sandbox_id), check=False)
            self._release_clone(sandbox_id)
            self._sandboxes.pop(sandbox_id, None)
            self._release_port(sandbox_id)
            raise

    def destroy(self, sandbox_id: str) -> Sandbox:
        sandbox = self._get(sandbox_id)
        if sandbox.state is SandboxState.STOPPED:
            return sandbox
        self._remove_container(self._container_name(sandbox_id), check=False)
        self._release_clone(sandbox_id)
        self._tasks.pop(sandbox_id, None)
        self._environments.pop(sandbox_id, None)
        self._screen_sizes.pop(sandbox_id, None)
        result = self._set_state(sandbox, SandboxState.STOPPED)
        self._release_port(sandbox_id)
        return result

    def _release_clone(self, sid: str) -> None:
        self._proxy_endpoints.pop(sid, None)
        self.restored.discard(sid)
        self._reference_timing.discard(sid)
        self._vscode_first_frame.pop(sid, None)
        self._drop_desktop(sid)
        control = self._qmp_controls.pop(sid, None)
        if control is not None:
            control.cleanup()

    def _qmp_transition(self, sandbox: Sandbox, *, paused: bool) -> None:
        control = self._qmp_controls[sandbox.sandbox_id]
        try:
            osworld_template.set_paused(Path(control.name), paused, min(5.0, self.config.api_timeout))
        except RuntimeOperationError:
            # QEMU may have applied the command. Never stack a Docker freeze on top.
            self._set_state(sandbox, SandboxState.ERROR)
            raise

    def pause(self, sandbox_id: str) -> Sandbox:
        sandbox = self._get(sandbox_id)
        if sandbox.state is SandboxState.PAUSED:
            return sandbox
        if sandbox.state not in {SandboxState.READY, SandboxState.RUNNING}:
            raise InvalidStateError(f"cannot pause sandbox in {sandbox.state}")
        if sandbox_id in self._qmp_controls:
            self._qmp_transition(sandbox, paused=True)
            return self._set_state(sandbox, SandboxState.PAUSED)
        name = self._container_name(sandbox_id)
        # While desktop apps are starting, runc may time out freezing QEMU's busy I/O
        # threads. Only retry that specific failure, and never pause a frozen VM twice.
        for delay in (0.2, 0.5, 1.0, None):
            try:
                self._docker("pause", name)
                break
            except RuntimeOperationError as exc:
                if "unable to freeze" not in str(exc):
                    raise
                if self._docker("inspect", "-f", "{{.State.Paused}}", name).stdout.strip() == b"true":
                    break
                if delay is None:
                    raise
                time.sleep(delay)
        return self._set_state(sandbox, SandboxState.PAUSED)

    def resume(self, sandbox_id: str) -> Sandbox:
        sandbox = self._get(sandbox_id)
        if sandbox.state is SandboxState.RUNNING:
            return sandbox
        if sandbox.state is not SandboxState.PAUSED:
            raise InvalidStateError(f"cannot resume sandbox in {sandbox.state}")
        if sandbox_id in self._qmp_controls:
            self._qmp_transition(sandbox, paused=False)
        else:
            self._docker("unpause", self._container_name(sandbox_id))
        self._set_state(sandbox, SandboxState.RESUMING)
        # An inference pause freezes the existing desktop, not a boot. Probe the X server
        # without rendering a second full PNG which would be discarded before the action.
        if not self._same_display(sandbox_id):
            self._wait_ready(sandbox_id)
        return self._set_state(sandbox, SandboxState.RUNNING)

    def _same_display(self, sandbox_id: str) -> bool:
        observed = self._screen_sizes.get(sandbox_id)
        if observed is None:
            return False
        try:
            response = self._session.post(f"{self._base_url(sandbox_id)}/screen_size", timeout=2.0)
            if response.status_code != 200:
                return False
            size = response.json()
        except (requests.RequestException, ValueError):
            return False
        return isinstance(size, dict) and (size.get("width"), size.get("height")) == observed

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
        self, sandbox_id: str, task_type: str, app_image: str, instruction: str, *, reference_timing: bool | None = None
    ) -> dict[str, Any]:
        sandbox = self._get(sandbox_id)
        if reference_timing is None:
            reference_timing = sandbox_id in self._reference_timing
        elif not reference_timing and sandbox_id in self._reference_timing:
            raise InvalidStateError('recreate the reference sandbox before switching to fast timing')
        if sandbox.state not in {SandboxState.READY, SandboxState.RUNNING}:
            raise InvalidStateError(f"cannot initialize task in {sandbox.state}")
        parsed = osworld_tasks.parse_app_image(app_image)
        if parsed is None:
            raise InvalidStateError(f"not an osworld task: {app_image!r}")
        # Upstream relative-time getters mutate nested rules. Never modify load_task's shared cache.
        task = copy.deepcopy(osworld_tasks.load_task(str(self.config.tasks_dir), *parsed))
        if not osworld_tasks.evaluator_supported(task["evaluator"]):
            raise osworld_tasks.UnsupportedOsworldTask(
                f"unsupported evaluator for {app_image}: {task['evaluator'].get('func')!r}"
            )
        if not osworld_tasks.steps_supported(task.get("config")):
            raise osworld_tasks.UnsupportedOsworldTask(f"unsupported setup steps in {app_image}")
        if osworld_tasks.requires_drive(task):
            # Only the checked-in Drive subset can invoke account-mutating upstream setup.
            if not osworld_tasks.drive_settings_dir() or "/".join(parsed) not in osworld_tasks.DRIVE_TASKS:
                raise osworld_tasks.UnsupportedOsworldTask("requires an explicitly configured disposable Drive account")
        self._tasks.pop(sandbox_id, None)
        self._vscode_first_frame.pop(sandbox_id, None)
        self._environments.pop(sandbox_id, None)
        steps = task.get('config') or []
        if reference_timing:
            # Legacy callers may have created a fast sandbox before selecting
            # the timing. Never allow an agent client to serve reference I/O.
            self._drop_desktop(sandbox_id)
            self._reference_timing.add(sandbox_id)
            self._disable_key_autorepeat(sandbox_id)
        if self.config.desktop_proxy:
            self._configure_desktop_proxy(sandbox_id)
        self._apply_setup(sandbox_id, steps)
        window = _first_window(parsed[0], steps)
        if reference_timing:
            # OSWorld 824274da, lib_run_single.run_single_example. This is
            # part of allocation, before the episode's inference lease starts.
            time.sleep(60)
            if window and window[0] == 'code.Code':
                # A transitional title can precede Settings. Do not apply the dense
                # Settings check to small files opened explicitly by the fixture.
                self._vscode_first_frame[sandbox_id] = any(
                    step['type'] == 'launch' and step['parameters']['command'] == ['code'] for step in steps
                )
        elif window:
            # Launch/open returns before repaint. Wait while the guest is still
            # running, before the consumer observes and pauses it for inference.
            wm_class, opening_image = window
            probe = Path(osworld_ready.__file__).read_text(encoding='utf-8')
            command = ['python', '-c', probe, wm_class, '1' if opening_image else '0']
            result = self._post(sandbox_id, '/execute', {'command': command, 'shell': False}) or {}
            if result.get('returncode') != 0:
                raise RuntimeOperationError(f'OSWorld first paint probe failed: {wm_class} (exit {result.get("returncode")})')
            if result.get('output', '').strip() != 'ready':
                raise RuntimeOperationError(f'OSWorld first paint timed out: {wm_class}')
        self._tasks[sandbox_id] = task
        return {
            "task_kind": "osworld",
            "instruction": osworld_tasks.format_instruction(task["instruction"]),
        }

    def _proxy_endpoint(self, sid: str, proxy: str) -> str:
        # Chromium ignores credentials in --proxy-server. Give all guest clients
        # the same credential-free endpoint, scoped to this VM and upstream.
        if '@' not in proxy:
            return proxy
        endpoints = self._proxy_endpoints.setdefault(sid, {})
        if proxy in endpoints:
            return endpoints[proxy]
        directory = f'/dev/shm/osworld-proxy-{uuid.uuid4().hex}'
        path = directory + '/url'
        result = self._post(sid, '/execute', {'command': ['mkdir', '-m', '700', directory], 'shell': False})
        if not result or result.get('returncode') != 0:
            raise RuntimeOperationError('cannot prepare private guest proxy directory')
        try:
            # Never send the credential through a host environment proxy, a
            # redirect, or the upstream setup controller's command log.
            with requests.Session() as session:
                session.trust_env = False
                response = session.post(
                    self._base_url(sid) + '/setup/upload', data={'file_path': path},
                    files={'file_data': ('url', proxy.encode('ascii'))},
                    timeout=self.config.api_timeout, allow_redirects=False)
            if response.status_code != 200:
                raise RuntimeOperationError('cannot configure guest proxy')
            script = Path(osworld_proxy.__file__).read_text(encoding='utf-8')
            result = self._post(sid, '/execute', {'command': ['python3', '-I', '-c', script, path], 'shell': False})
            port = str((result or {}).get('output', '')).strip()
            if (not result or result.get('returncode') != 0 or not re.fullmatch(r'[0-9]{1,5}', port)
                    or not 0 < int(port) <= 65535):
                raise RuntimeOperationError('cannot start guest proxy')
        except (OSError, RuntimeOperationError) as exc:
            self._post(sid, '/execute', {'command': ['rm', '-f', path], 'shell': False})
            raise RuntimeOperationError('guest proxy initialization failed') from exc
        endpoints[proxy] = f'http://127.0.0.1:{port}'
        return endpoints[proxy]

    def _configure_desktop_proxy(self, sid: str) -> None:
        # GNOME Terminal derives new shells' proxy environment from the guest's
        # session settings, not from the process launching the terminal.
        proxy = urlsplit(self._proxy_endpoint(sid, self.config.guest_proxy))
        script = '''
        gsettings set org.gnome.system.proxy ignore-hosts "['localhost','127.0.0.0/8','::1','10.0.0.0/8','172.16.0.0/12','192.168.0.0/16']"
        for protocol in http https; do
            gsettings set org.gnome.system.proxy.$protocol host "$1"
            gsettings set org.gnome.system.proxy.$protocol port "$2"
        done
        gsettings set org.gnome.system.proxy mode manual
        test "$(gsettings get org.gnome.system.proxy mode)" = "'manual'"
        '''
        result = self._post(sid, '/execute', {
            'command': ['bash', '-ec', script, 'desktop-proxy', proxy.hostname, str(proxy.port)], 'shell': False,
        })
        if not isinstance(result, dict) or result.get('returncode') != 0:
            raise RuntimeOperationError('could not configure GNOME desktop proxy')

    def _disable_key_autorepeat(self, sid: str) -> None:
        # Match DesktopEnv._disable_key_autorepeat before setup, including
        # restored desktops. The pinned upstream treats this as best effort.
        script = """import json, os, re, subprocess

def run(*args):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=5,
                                env=dict(os.environ, LC_ALL='C'))
        return result.stdout if result.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None

schema = 'org.gnome.desktop.peripherals.keyboard'
persisted = run('gsettings', 'set', schema, 'repeat', 'false') is not None
persisted = persisted and (run('gsettings', 'get', schema, 'repeat') or '').strip() == 'false'
run('xset', 'r', 'off')
print(json.dumps([persisted, bool(re.search(r'auto repeat:\\s*off\\b', run('xset', 'q') or ''))]))"""
        try:
            status = json.loads(self._command(sid, ['python', '-c', script]))
            if status == [True, True]:
                return
        except (RuntimeOperationError, ValueError):
            pass
        logging.getLogger(__name__).warning('Could not verify keyboard auto-repeat disabled for %s', sid)

    def _environment(self, sandbox_id: str) -> SimpleNamespace:
        # Upstream getters expect a DesktopEnv. Construct only its controller interface, never
        # a second VM/provider. The setup controller retains trusted reference dates for grading.
        if sandbox_id not in self._environments:
            controller = osworld_tasks.upstream_module("desktop_env.controllers.python").PythonController
            setup = osworld_tasks.upstream_module("desktop_env.controllers.setup").SetupController
            cache = self._cache_dir(sandbox_id).resolve()
            cache.mkdir(parents=True, exist_ok=True)
            port = self._port_for[sandbox_id]
            ports = dict(vm_ip="127.0.0.1", server_port=port, chromium_port=port + 1,
                         vlc_port=port + 2, cache_dir=str(cache))
            self._environments[sandbox_id] = SimpleNamespace(
                **ports, vm_platform="Linux", vm_machine="x86_64", current_use_proxy=False,
                controller=controller("127.0.0.1", port),
                setup_controller=setup(**ports, screen_width=self.config.screen[0],
                                       screen_height=self.config.screen[1]),
            )
        return self._environments[sandbox_id]

    @staticmethod
    def _drive_params(kind: str, params: dict[str, Any]) -> dict[str, Any]:
        root = osworld_tasks.drive_settings_dir()
        if root is None:
            raise osworld_tasks.UnsupportedOsworldTask("Drive disabled")
        name = "google/settings.json" if kind == "login" else "googledrive/settings.yml"
        return {**params, "settings_file": str(root / name)}

    def _apply_setup(self, sandbox_id: str, steps: list[dict[str, Any]], *, initializing: bool = True) -> None:
        for step in steps:
            kind = step["type"]
            params = step.get("parameters") or {}
            if kind == "sleep":
                time.sleep(min(float(params.get("seconds", 0)), 300.0))
            elif kind == "download":
                self._download_setup(sandbox_id, params["files"])
            elif kind in {"execute", "command", "execute_with_verification"}:
                self._setup_command(sandbox_id, kind, params, initializing=initializing)
            elif kind == "open":
                self._post(sandbox_id, "/setup/open_file", {"path": params["path"]})
            elif kind in {"activate_window", "close_window", "change_wallpaper"}:
                self._post(sandbox_id, f"/setup/{kind}", params)
            elif kind == "chrome_open_tabs":
                self._open_tabs(sandbox_id, params["urls_to_open"])
            elif kind in osworld_tasks.SETUP_STEPS:
                if kind in osworld_tasks.DRIVE_STEPS:
                    params = self._drive_params(kind, params)
                if kind == "launch" and self.config.guest_proxy:
                    cmd = params["command"]
                    if isinstance(cmd, list) and cmd[:1] in (['google-chrome'], ['code']):
                        proxy = self._proxy_endpoint(sandbox_id, self.config.guest_proxy)
                        params = {**params, "command": [cmd[0], f"--proxy-server={proxy}",
                                  "--proxy-bypass-list=localhost;127.0.0.1;[::1];10.0.0.0/8;172.16.0.0/12;192.168.0.0/16",
                                  *cmd[1:]]}
                elif (kind == 'launch' and initializing and self.config.offline_vscode
                      and isinstance(params['command'], list) and params['command'][:1] == ['code']):
                    # The restored Settings pane waits for Marketplace even for local tasks.
                    # Fail that lookup immediately in this Electron process only.
                    params = {**params, 'command': [
                        'code', '--host-resolver-rules=MAP marketplace.visualstudio.com ~NOTFOUND',
                        *params['command'][1:],
                    ]}
                if kind == "update_browse_history":
                    # Prepopulate the upstream cache through the fixture-only proxy.
                    target = self._cached(sandbox_id, "history_new.sqlite")
                    if not target.exists():
                        self._fetch("https://huggingface.co/datasets/xlangai/ubuntu_osworld_file_cache/"
                                    "resolve/main/chrome/44ee5668-ecd5-4366-a6ce-c1c9b8d4e938/"
                                    "history_empty.sqlite?download=true", target)
                controller = self._environment(sandbox_id).setup_controller
                if getattr(controller, f"_{kind}_setup")(**params) is False:
                    raise RuntimeOperationError(f"OSWorld setup failed: {kind}")
            else:
                raise osworld_tasks.UnsupportedOsworldTask(f"unsupported setup step: {kind!r}")

    def _open_tabs(self, sandbox_id: str, urls: list[str]) -> None:
        # Upstream catches every goto failure and leaves an error page for the model. Fail
        # setup instead: a navigation timeout or HTTP error is not an agent mistake.
        from playwright.sync_api import sync_playwright

        env = self._environment(sandbox_id)
        setup = osworld_tasks.upstream_module("desktop_env.controllers.setup")
        endpoint = f"http://{env.vm_ip}:{env.chromium_port}"
        with sync_playwright() as playwright:
            browser = setup._connect_chrome_over_cdp(playwright, endpoint, self._base_url(sandbox_id))
            try:
                context = browser.contexts[0]
                default = context.pages[0] if context.pages else None
                for index, url in enumerate(urls):
                    page = context.new_page()
                    response = page.goto(url, timeout=60_000, wait_until="commit")
                    if response is not None and response.status >= 400:
                        raise RuntimeOperationError(f"Chrome navigation failed: HTTP {response.status} for {url}")
                    if url.startswith(("http://", "https://")):
                        # A committed response may still be an interstitial, not a usable page.
                        try:
                            page.locator("body").wait_for(state="visible", timeout=60_000)
                        except Exception as exc:
                            raise RuntimeOperationError(f"Chrome page body unavailable for {url}: {exc}") from exc
                        title = page.title().strip().casefold()
                        if (title in {"access denied", "just a moment...", "attention required! | cloudflare",
                                      "robot or human?", "are you a robot?", "403 forbidden", "404 not found"}
                                or page.url.startswith(("chrome-error://", "https://www.google.com/sorry/"))):
                            raise RuntimeOperationError(f"Chrome navigation blocked for {url}")
                    if index == 0 and default is not None:
                        default.close()
            finally:
                browser.close()  # disconnect CDP without closing guest Chrome

    def _install_extension(self, sandbox_id: str, command: list[str]) -> None:
        # /setup/execute kills processes after 120s. The official CLI can take longer while
        # downloading and verifying dependencies. Keep the install entirely in the guest.
        marker = f"/tmp/osworld-extension-{uuid.uuid4().hex}"
        proxy = self.config.guest_proxy
        installer = _guest_install_command(command, lambda: self._proxy_endpoint(sandbox_id, proxy)) if proxy else command
        script = (f"timeout -k 5s 400s {shlex.join(installer)} >/dev/null 2>&1; "
                  f"printf '%s' $? > {marker}.tmp && mv {marker}.tmp {marker}")
        self._post(sandbox_id, "/setup/launch", {"command": ["bash", "-c", script], "shell": False})
        deadline = time.monotonic() + 420
        while time.monotonic() < deadline:
            status = self._command(sandbox_id, f"if test -f {marker}; then cat {marker}; fi", shell=True).strip()
            if status:
                if status != "0":
                    raise RuntimeOperationError(f"VS Code extension install failed (exit {status[:8]})")
                installed = self._command(sandbox_id, ["code", "--list-extensions"]).splitlines()
                if command[2] not in installed:
                    raise RuntimeOperationError("VS Code extension missing after installation")
                return
            time.sleep(3)
        raise RuntimeOperationError("VS Code extension install timed out")

    def _stage_sysstat(self, sid: str) -> str:
        # The guest's HTTP mirror can exceed /setup/execute's 120s deadline.
        # Verify the candidate first; never replay a possibly partial install.
        metadata = self._command(sid, ['apt-cache', '--no-all-versions', 'show', 'sysstat'])
        if f'SHA256: {_SYSSTAT_SHA256}' not in metadata.splitlines():
            return _SYSSTAT_APT
        package = self._fetch(_SYSSTAT_URL, self._cached(sid, _SYSSTAT_DEB), checksum=_SYSSTAT_SHA256)
        target = f'/tmp/{uuid.uuid4().hex}-{_SYSSTAT_DEB}'
        self._upload(sid, target, package)
        return (f"printf '%s  %s\\n' {_SYSSTAT_SHA256} {target} | sha256sum -c - && "
                f'echo {{CLIENT_PASSWORD}} | sudo -S dpkg -i {target} '
                f'&& rm -f {target} && command -v sar')

    def _setup_command(self, sandbox_id: str, kind: str, params: dict[str, Any], *, initializing: bool) -> None:
        # The pinned guest predates /execute_with_verification. Both official uses verify a
        # command's exit code; run the setup once and only repeat the read-only condition.
        verify = params.get("verification") or {}
        if kind == "execute_with_verification" and set(verify) != {"command_success"}:
            raise osworld_tasks.UnsupportedOsworldTask("unsupported command verification")
        command = _guest_setup_command(params["command"]) if initializing else params["command"]
        if command is None:
            return
        if initializing and command == _SYSSTAT_APT:
            # A pinned package needs no egress, even on a worker with a guest proxy.
            if (hashlib.sha256(_SYSSTAT_URL.encode()).hexdigest() in self._fixture_hashes
                    or (self.config.download_proxy and not self.config.guest_proxy)):
                command = self._stage_sysstat(sandbox_id)
        if initializing and command == ["code", "--install-extension", "ms-python.python"]:
            self._install_extension(sandbox_id, command)
            return
        proxy = self.config.guest_proxy
        if not initializing and self.config.grading_proxy:
            proxy = self.config.grading_proxy
        if proxy:
            command = _guest_install_command(command, lambda: self._proxy_endpoint(sandbox_id, proxy))
        result = self._post(sandbox_id, "/setup/execute", {
            "command": self._substitute(command), "shell": bool(params.get("shell", False)),
        })
        if not isinstance(result, dict) or result.get("status") == "error":
            raise RuntimeOperationError("guest setup command failed")
        # Postconfig can legitimately find no submission; setup must not leave a solved default.
        if result.get("returncode", 0) != 0:
            if initializing:
                raise RuntimeOperationError(f"guest initialization command exited {result['returncode']}")
            if (params["command"] == "chmod +x check_password.sh"
                    or str(params["command"]).endswith("apt-get install -y expect")
                    or re.search(r'\bpip3? install\b', str(params["command"]))):
                raise RuntimeOperationError("guest evaluator dependency setup failed")
        for key, field in (("stdout", "output"), ("stderr", "error")):
            if params.get(key):
                self._cached(sandbox_id, params[key]).write_text(result[field], encoding="utf-8")
        if verify:
            deadline = time.monotonic() + params.get("max_wait_time", 10)
            while True:
                check = self._post(sandbox_id, "/execute", {"command": verify["command_success"], "shell": True})
                if check and check.get("returncode") == 0:
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeOperationError("OSWorld setup verification timed out")
                time.sleep(params.get("check_interval", 1))

    # -- episode ------------------------------------------------------------------------------

    def _vscode_observation(self, sid: str, controller: Any, *, timeout: float = 60.0) -> bytes:
        """Gate only the first Reference observation, returning the exact accepted PNG."""
        from PIL import Image

        require_body = self._vscode_first_frame[sid]
        started = time.monotonic()
        deadline = started + timeout
        previous = None
        stable = samples = 0
        reason = 'window'
        while (remaining := deadline - time.monotonic()) > 0:
            result = self._post(sid, '/execute', {'command': ['wmctrl', '-lx'], 'shell': False},
                                timeout=min(remaining, 5.0, self.config.api_timeout)) or {}
            listing = result.get('output', '') if result.get('returncode') == 0 else ''
            if not osworld_ready.window_ready(listing, 'code.Code', False):
                reason = 'window'
                previous, stable = None, 0
                time.sleep(.5)
                continue
            if time.monotonic() >= deadline:
                break
            require_body |= 'Settings - Visual Studio Code' in listing
            payload = controller.get_screenshot()
            samples += 1
            if not payload or _png_dimensions(payload) != self.config.screen:
                raise RuntimeOperationError('OSWorld VS Code first frame unavailable or wrong size')
            try:
                with Image.open(io.BytesIO(payload)) as image:
                    frame = image.resize((480, 270)).convert('L')
            except (OSError, ValueError) as exc:
                raise RuntimeOperationError('OSWorld invalid VS Code first frame') from exc
            if not osworld_ready.reference_code_painted(frame, require_body):
                reason = 'paint'
                previous, stable = None, 0
                time.sleep(.5)
                continue
            reason = 'stability'
            stable = stable + 1 if previous is not None and osworld_ready.stable_frames(previous, frame) else 0
            if stable >= 3 and time.monotonic() <= deadline:
                logging.getLogger(__name__).info(
                    'OSWorld VS Code first frame ready: %s samples=%d elapsed=%.2fs body=%s',
                    sid, samples, time.monotonic() - started, require_body,
                )
                return payload
            previous = frame
            time.sleep(.15)
        raise RuntimeOperationError(f'OSWorld VS Code first frame timed out: {reason}, samples={samples}')

    def observe(self, sandbox_id: str) -> dict[str, Any]:
        sandbox = self._get(sandbox_id)
        if sandbox.state not in {SandboxState.READY, SandboxState.RUNNING}:
            raise InvalidStateError(f"cannot observe sandbox in {sandbox.state}")
        reference = sandbox_id in self._reference_timing
        client = None if reference else self._desktops.get(sandbox_id)
        if client is not None:
            try:
                payload = client.request('/screen', min(5, self.config.api_timeout))
                width, height = _png_dimensions(payload)
                if not payload.endswith(b'\x00\x00\x00\x00IEND\xaeB`\x82'):
                    raise RuntimeOperationError('incomplete desktop PNG')
            except RuntimeOperationError as exc:
                logging.getLogger(__name__).warning('Desktop capture disabled for %s: %s', sandbox_id, exc)
                self._drop_desktop(sandbox_id)
                client = None
        if client is None:
            if reference:
                controller = self._environment(sandbox_id).controller
                if sandbox_id in self._vscode_first_frame:
                    payload = self._vscode_observation(sandbox_id, controller)
                else:
                    payload = controller.get_screenshot()
                if not payload:
                    raise RuntimeOperationError('OSWorld PythonController screenshot unavailable')
            else:
                payload = self._screenshot(sandbox_id)
            width, height = _png_dimensions(payload)
        return self._save_frame(sandbox, payload, width, height)

    def _save_frame(self, sandbox: Sandbox, payload: bytes, width: int, height: int) -> dict[str, Any]:
        sandbox_id = sandbox.sandbox_id
        self._screen_sizes[sandbox_id] = (width, height)
        output_dir = self.config.state_dir / "runs" / sandbox_id
        output_dir.mkdir(parents=True, exist_ok=True)
        screenshot = (output_dir / f"screen-{time.time_ns()}.png").resolve()
        screenshot.write_bytes(payload)
        self._vscode_first_frame.pop(sandbox_id, None)
        return {
            "sandbox_id": sandbox_id,
            "state": sandbox.state,
            "image_uri": screenshot.as_uri(),
            "screen_hash": hashlib.sha256(payload).hexdigest(),
            "screen_width": width,
            "screen_height": height,
        }

    def _desktop_action(self, sid: str, pixels: dict) -> bytes:
        # Never resend a side-effecting request, even on a timeout or malformed ack.
        adaptive = self.config.adaptive_settle
        path = '/action/settle' if adaptive else '/action'
        ack = self._desktops[sid].request(path, self.config.api_timeout, pixels)
        if adaptive and ack in (b'stable', b'unchanged', b'limit'):
            return ack
        if ack != (b'fixed' if adaptive else b'done'):
            raise RuntimeOperationError('desktop action outcome unknown')
        time.sleep(SETTLE_SECONDS)
        return b'fixed'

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
        if action["type"] in {"terminate", "infeasible"}:
            return self._finish(sandbox_id, action['type'])
        if action["type"] == "wait":
            time.sleep(min(action["duration_ms"], 30_000) / 1000)
            return {"done": False, "reward": _reward(0.0)}
        if sandbox_id not in self._screen_sizes:
            self.observe(sandbox_id)  # Normalized coordinates need the real screen size.
        pixels = scale_action_to_screen(action, *self._screen_sizes[sandbox_id])
        if sandbox_id in self._reference_timing:
            # The upstream controller executes one process per action. Only
            # translate validated actions, never pass through model source.
            commands = _guest_commands(pixels)
            if not commands:
                return {'done': False, 'reward': {**_reward(0.0), 'invalid_action': True}}
            reply = self._environment(sandbox_id).controller.execute_python_command('; '.join(commands))
            # A timeout may mean a partially applied action. Do not retry it
            # through the agent, or classify transport failure as model output.
            if (not isinstance(reply, dict) or reply.get('status') == 'error'
                    or reply.get('returncode') != 0):
                raise RuntimeOperationError('OSWorld PythonController action failed or outcome unknown')
        elif sandbox_id in self._desktops:
            self._desktop_action(sandbox_id, pixels)
        else:
            commands = _guest_commands(pixels)
            if commands is None:
                return {"done": False, "reward": {**_reward(0.0), "invalid_action": True}}
            try:
                for command in commands:
                    self._pyautogui(sandbox_id, command)
            except RuntimeOperationError:
                return {"done": False, "reward": {**_reward(0.0), "invalid_action": True}}
            time.sleep(SETTLE_SECONDS)
        return {"done": False, "reward": _reward(0.0)}

    def finish_at_step_limit(self, sandbox_id: str) -> dict[str, Any]:
        """Score the state left by the last real action, without synthesizing DONE or FAIL."""
        if sandbox_id not in self._tasks:
            raise InvalidStateError('cannot grade an uninitialized OSWorld task')
        return self._finish(sandbox_id, 'max_steps')

    def _finish(self, sandbox_id: str, reason: str) -> dict[str, Any]:
        reference = sandbox_id in self._reference_timing
        if reference:
            time.sleep(20)  # let writes finish before postconfig can close windows or read files
        elif self._tasks.get(sandbox_id, {}).get('snapshot') in ('libreoffice_impress', 'libreoffice_writer', 'libreoffice_calc'):
            # Fast Office export can create an empty archive before the final
            # rename. Give it runnable time before any destructive postconfig.
            time.sleep(1)
        score = self._evaluate(sandbox_id, infeasible=reason == 'infeasible')
        reward = _reward(score)
        reward.update(termination_reason=reason, osworld_timing='reference' if reference else 'fast')
        return {'done': True, 'reward': reward}

    def _evaluate(self, sandbox_id: str, *, infeasible: bool = False) -> float:
        task = self._tasks.get(sandbox_id)
        if task is None:
            return 0.0
        evaluator = task["evaluator"]
        # Grading steps may mutate the guest (close tabs, inject JS); upstream runs them first.
        self._apply_setup(sandbox_id, evaluator.get("postconfig") or [], initializing=False)
        if infeasible or evaluator["func"] == "infeasible":
            return float(infeasible and evaluator["func"] == "infeasible")
        # On slow disks, both the final action and postconfig can initiate an
        # asynchronous save. Wait once before reading, not once per file, and
        # never infer readiness from the size (an empty file can be correct).
        results = evaluator.get('result')
        specs = results if isinstance(results, list) else [results]
        if sandbox_id not in self._reference_timing and any(
                isinstance(spec, dict) and spec.get('type') == 'vm_file' for spec in specs):
            time.sleep(2)
        return osworld_tasks.score(evaluator, lambda spec: self._getter(sandbox_id, spec))

    def _getter(self, sandbox_id: str, spec: dict[str, Any]) -> Any:
        kind = spec["type"]
        if kind == "literal":
            return spec.get("value")
        if kind == "rule":
            return spec["rules"]
        if kind in ('vm_command_line', 'vm_command_error'):
            # A command's nonzero exit can be the evidence being scored. Do
            # not mistake a broken response for a legitimate empty stdout.
            field = 'output' if kind == 'vm_command_line' else 'error'
            reply = self._post(sandbox_id, '/execute', {
                'command': spec['command'], 'shell': bool(spec.get('shell', False)),
            })
            if not isinstance(reply, dict) or reply.get('status') == 'error' or not isinstance(reply.get(field), str):
                raise RuntimeOperationError(f'OSWorld {kind}: invalid guest response')
            return reply[field]
        if kind in ('vm_file', 'cloud_file') and osworld_tasks.local_getter(spec):
            return self._evaluation_files(sandbox_id, spec)
        if kind == "cache_file":
            cached = self._cached(sandbox_id, spec["path"])
            if not cached.is_file():
                # The upstream cache getter requires this setup/postconfig artifact.
                # It is not a missing submission in the guest; don't turn it into zero.
                raise RuntimeOperationError(f"OSWorld evaluator cache file missing: {spec['path']}")
            return str(cached)
        getter = osworld_tasks.upstream_getter(kind)
        if getter is None:
            raise osworld_tasks.UnsupportedOsworldTask(f"unsupported getter: {kind!r}")
        if kind == "local_file":
            root = self.config.tasks_dir.resolve().parent.parent
            path = (root / spec["path"]).resolve()
            if not path.is_relative_to(root / "evaluation_examples"):
                raise osworld_tasks.UnsupportedOsworldTask("invalid local fixture path")
            spec = {**spec, "path": str(path)}
        if kind == "googledrive_file":
            spec = self._drive_params(kind, spec)
        value = getter(self._environment(sandbox_id), spec)
        # The pinned page_info getter returns a placeholder after two timeouts. Do not let
        # the metric turn a failed download into a legitimate empty submission.
        if kind == "page_info" and (not isinstance(value, dict) or not value.get("content")
                                    or value.get("title") in {"Connection failed", "Unknown error",
                                                              "Load timeout", "Error encountered"}):
            raise RuntimeOperationError(f"OSWorld could not read evaluator page: {spec.get('url')}")
        return value

    def _cache_dir(self, sandbox_id: str) -> Path:
        return self.config.state_dir / "runs" / sandbox_id / "cache"

    def _cached(self, sandbox_id: str, name: str) -> Path:
        path = (self._cache_dir(sandbox_id) / name).resolve()
        if not path.is_relative_to(self._cache_dir(sandbox_id).resolve()):
            raise osworld_tasks.UnsupportedOsworldTask("invalid cache path")
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _fetch(self, url: str, target: Path, *, checksum: str | None = None) -> Path:
        """Publish a complete, validated fixture without replacing good data on failure."""
        proxy = self.config.download_proxy
        partial = target.with_name(f'{target.name}.part.{uuid.uuid4().hex}')
        try:
            ident = hashlib.sha256(url.encode()).hexdigest()
            if self.config.fixture_dir is not None or ident in self._fixture_hashes:
                # A pin is authoritative even on a general worker. Never substitute a
                # network response for a missing or damaged local copy.
                pinned = self._fixture_hashes.get(ident)
                if not pinned or self._fixture_root is None:
                    raise RuntimeOperationError(f'fixture not in offline manifest: {ident}')
                source = self._fixture_root / ident
                if source.is_symlink() or not source.is_file():
                    raise RuntimeOperationError(f'missing offline fixture: {ident}')
                # Never hardlink the shared source into a writable task cache.
                with source.open('rb') as src, partial.open('xb') as dest:
                    shutil.copyfileobj(src, dest)
                if checksum and checksum != pinned:
                    raise RuntimeOperationError(f'fixture checksum mismatch: {target.name}')
                checksum = pinned
            else:
                with self._session.get(url, stream=True, timeout=self.config.api_timeout,
                                       proxies={"http": proxy, "https": proxy} if proxy else None) as response:
                    response.raise_for_status()
                    if response.status_code != 200:
                        raise RuntimeOperationError(f'Unexpected fixture HTTP status {response.status_code}')
                    with partial.open('xb') as handle:
                        for chunk in response.iter_content(chunk_size=1 << 16):
                            handle.write(chunk)
            if checksum:
                with partial.open('rb') as handle:
                    if hashlib.file_digest(handle, 'sha256').hexdigest() != checksum:
                        raise RuntimeOperationError(f'fixture checksum mismatch: {target.name}')
            partial.replace(target)
        except (requests.RequestException, OSError) as exc:
            raise RuntimeOperationError(f"cannot download {url}: {exc}") from exc
        finally:
            partial.unlink(missing_ok=True)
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

    def _read_submission(self, sid: str, path: str, target: Path) -> str | None:
        # /file is a read-only POST. A save can replace the bytes between
        # sending Content-Length and streaming the file. Retry only that
        # incomplete read, never a setup action, postconfig or metric.
        reference = sid in self._reference_timing
        attempts = 3 if reference else 2
        incomplete = None
        for attempt in range(attempts):
            try:
                payload = self._guest_file(sid, path)
            except RuntimeOperationError as exc:
                if not isinstance(exc.__cause__, requests.exceptions.ChunkedEncodingError) or attempt + 1 == attempts:
                    raise
                incomplete = exc
                logging.getLogger(__name__).warning('Incomplete OSWorld file response for %s; retrying read', sid)
            else:
                if payload is not None:
                    break
                if not reference or attempt + 1 == attempts:
                    if incomplete is not None:
                        raise incomplete
                    return None
            time.sleep(5 if reference else 0.5)
        partial = target.with_name(f'{target.name}.part.{uuid.uuid4().hex}')
        try:
            partial.write_bytes(payload)
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)
        return str(target)

    def _evaluation_files(self, sandbox_id: str, spec: dict[str, Any]) -> str | None | list[str | None]:
        # Upstream fetches *all* files (other metrics may rely on siblings),
        # returning only `gives` in source order and unboxing a single result.
        multi = spec.get('multi', False)
        paths = spec['path'] if multi else [spec['path']]
        dests = spec['dest'] if multi else [spec.get('dest') or Path(spec['path']).name]
        if not isinstance(paths, list) or not isinstance(dests, list) or not paths or len(paths) != len(dests):
            raise osworld_tasks.UnsupportedOsworldTask('invalid evaluator file list')
        sums = spec.get('sha256')
        if sums is None:
            sums = [None] * len(paths)
        elif not multi:
            sums = [sums]
        if not isinstance(sums, list) or len(sums) != len(paths) or any(
            h is not None and (not isinstance(h, str) or not re.fullmatch(r'[0-9a-fA-F]{64}', h)) for h in sums
        ):
            raise osworld_tasks.UnsupportedOsworldTask('invalid evaluator checksum list')
        gives = set(spec.get('gives', [0]))
        chosen: list[str | None] = []
        for i, (path, dest, checksum) in enumerate(zip(paths, dests, sums, strict=True)):
            # A missing host directory is not a missing submission. Do not let
            # score() interpret local FileNotFoundError as a measured zero.
            try:
                target = self._cached(sandbox_id, dest)
                if spec['type'] == 'cloud_file':
                    expected = checksum.lower() if checksum else None
                    if not target.is_file() or (expected and hashlib.sha256(target.read_bytes()).hexdigest() != expected):
                        self._fetch(path, target, checksum=expected)
                    value = str(target)
                else:
                    value = self._read_submission(sandbox_id, path, target)
            except OSError as exc:
                raise RuntimeOperationError(f'cannot cache evaluator file: {dest}') from exc
            if i in gives:
                chosen.append(value)
        return chosen[0] if len(chosen) == 1 else chosen

    # -- transport ----------------------------------------------------------------------------

    def _cold_boot_args(self, sandbox_id: str) -> list[str]:
        # Read-only base: the container entrypoint creates its own writable overlay.
        return ['-v', f'{self.config.vm_image}:/System.qcow2:ro', self.config.image]

    def _docker_run(self, sandbox_id: str, port: int, *, template: Path | None = None,
                    control: Path | None = None, image_id: str = "") -> None:
        if self.config.vm_image is None or not Path(self.config.vm_image).is_file():
            raise RuntimeOperationError(f"osworld vm image not found: {self.config.vm_image}")
        args = ["run", "-d", "--name", self._container_name(sandbox_id),
                "--shm-size", self.config.shm_size,
                "--cpus", str(self.config.cpus),
                # The desktop is a QEMU guest inside the container: RAM_SIZE sizes the guest,
                # a --memory cap here would double-book the same RAM against qemu's overhead.
                "-e", "DHCP=N",  # user-mode networking also works without NET_ADMIN
                "-e", f"KVM={'Y' if self.config.kvm else 'N'}",
                "-e", f"USER_PORTS={GUEST_PORT},{CHROME_PORT},{VLC_PORT}",
                "-e", f"CPU_CORES={self.config.cpus}",
                "-e", f"RAM_SIZE={self.config.memory.upper()}",
                "-e", f"DISK_SIZE={self.config.disk_size}",
                "-p", f"127.0.0.1:{port}:{GUEST_PORT}",
                "-p", f"127.0.0.1:{port + 1}:{CHROME_PORT}",
                "-p", f"127.0.0.1:{port + 2}:{VLC_PORT}"]
        desktop_agent = control is not None and sandbox_id not in self._reference_timing and self._desktop_slot(port)
        if desktop_agent:
            args += ['-p', f'127.0.0.1::{osworld_desktop.PORT}']
        if self._owner:
            args += ["--label", f"alvarez.osworld.worker={self._owner}"]
        if template is None or control is not None:
            args.append("--rm")
        if self.config.kvm:
            args += ["--device", "/dev/kvm"]
        if template is None:
            self._docker(*args, *self._cold_boot_args(sandbox_id))
        else:
            args.extend(['-v', f'{self.config.vm_image}:/System.qcow2:ro'])
            self._docker(*args, *osworld_template.launch(template, image_id, control=control,
                                                        cpus=self.config.cpus, memory=self.config.memory,
                                                        disable_thp=self.config.disable_thp, desktop_agent=desktop_agent,
                                                        keep_base_cache=self.config.keep_base_cache,
                                                        tmpfs_overlay=self.config.tmpfs_overlay))

    def _remove_container(self, name_or_id: str, *, check: bool = True) -> None:
        # Explicit forced removal bypasses --rm's anonymous-volume cleanup.
        # -v does not remove named volumes or our bind-mounted base/template.
        self._docker("rm", "-f", "-v", name_or_id, check=check)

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

    def _wait_ready(self, sandbox_id: str, *, restoring: bool = False) -> None:
        timeout = self.config.ready_timeout
        deadline = time.monotonic() + (min(15, timeout) if restoring else timeout)
        error: Exception | None = None
        while time.monotonic() < deadline:
            try:
                # /screenshot is the only endpoint that proves the desktop (X + apps) is usable;
                # a bare /health would stay green with a wedged display.
                self._screenshot(sandbox_id, timeout=5.0)
                return
            except RuntimeOperationError as exc:
                error = exc
            time.sleep(0.1 if restoring else 2)
        if restoring:
            raise TimeoutError(f"restored OSWorld desktop did not become ready: {error}")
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

    def _post(self, sandbox_id: str, path: str, payload: dict[str, Any], *, timeout: float | None = None) -> Any:
        url = f"{self._base_url(sandbox_id)}{path}"
        try:
            response = self._session.post(url, json=payload, timeout=timeout or self.config.api_timeout)
        except requests.RequestException as exc:
            raise RuntimeOperationError(f"guest {path} failed: {exc}") from exc
        if response.status_code != 200:
            raise RuntimeOperationError(f"guest {path} returned HTTP {response.status_code}")
        try:
            return response.json()
        except ValueError:
            return None

    def _guest_file(self, sandbox_id: str, path: str) -> bytes | None:
        try:
            response = self._session.post(f"{self._base_url(sandbox_id)}/file", data={"file_path": path},
                                          timeout=self.config.api_timeout, allow_redirects=False)
            if response.status_code == 404:
                return None
            if response.status_code != 200:
                raise RuntimeOperationError(f'guest /file returned HTTP {response.status_code}')
            return response.content
        except requests.RequestException as exc:
            raise RuntimeOperationError(f"guest /file failed: {exc}") from exc

    def _pyautogui(self, sandbox_id: str, code: str) -> None:
        """/execute runs a process, not Python: wrap the snippet the way upstream's controller does.
        A bare string with shell=False is shlex-split into argv and fails to exec."""
        result = self._post(sandbox_id, "/execute",
                            {"command": ["python", "-c", PYAUTOGUI_PREFIX + code], "shell": False}) or {}
        if isinstance(result, dict) and result.get("returncode", 0) != 0:
            raise RuntimeOperationError(f"guest pyautogui failed: {str(result.get('error'))[-240:]}")

    def _command(self, sandbox_id: str, code: str | list[str], *, shell: bool = False) -> str:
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
        pairs = (("{CLIENT_PASSWORD}", os.environ.get("ALVAREZ_OSWORLD_GUEST_PASSWORD", "password")), ("{SCREEN_WIDTH_HALF}", str(width // 2)),
                 ("{SCREEN_HEIGHT_HALF}", str(height // 2)),
                 ("{SCREEN_WIDTH}", str(width)), ("{SCREEN_HEIGHT}", str(height)))

        def fill(text: str) -> str:
            for old, new in pairs:
                text = text.replace(old, new)
            return text

        return fill(command) if isinstance(command, str) else [fill(item) for item in command]

    def _container_name(self, sandbox_id: str) -> str:
        prefix = f"{self._owner}-" if self._owner else ""
        return f"alvarez-osworld-{prefix}{sandbox_id}"

    def _base_url(self, sandbox_id: str) -> str:
        return f"http://127.0.0.1:{self._port_for[sandbox_id]}"

    def _release_port(self, sandbox_id: str) -> None:
        with self._condition:
            port = self._port_for.pop(sandbox_id, None)
            if port is not None:
                if port < self.config.port_base + 3 * self._capacity:
                    self._free_ports.append(port)
                self._condition.notify_all()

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
