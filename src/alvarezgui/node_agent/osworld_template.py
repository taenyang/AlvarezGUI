"""Local, immutable OSWorld templates: QEMU migration stream + matching disk and flash."""

from __future__ import annotations

import json
import socket
import time
from contextlib import contextmanager
from pathlib import Path

from alvarezgui.node_agent.osworld_desktop import PORT as DESKTOP_PORT
from alvarezgui.node_agent.runtime import RuntimeOperationError

FILES = ("memory.bin", "disk.qcow2", "uefi.rom")
OVERLAY_TMPFS_MIB = 1024

# Match the pinned osworld-docker desktop, but without its non-migratable +invtsc,
# per-container MAC, or ancillary web/VNC services. Both ends use the same devices.
# Each VM has its own user-mode network, so the guest can keep its DHCP lease.
QEMU = (
    "-only-migratable", "-machine", "q35,accel=kvm,smm=off,graphics=off,vmport=off,hpet=off",
    "-cpu", "host,migratable=on", "-global", "kvm-pit.lost_tick_policy=discard",
    "-display", "none", "-vga", "virtio", "-device", "qemu-xhci,id=xhci", "-device", "usb-tablet",
    "-device", "vmgenid,guid=auto", "-device", "virtio-rng-pci", "-device", "virtio-balloon-pci",
    "-netdev", "user,id=net,host=20.20.20.1,net=20.20.20.0/24,dhcpstart=20.20.20.21,hostname=QEMU,"
    "hostfwd=tcp::5000-20.20.20.21:5000,hostfwd=tcp::9222-20.20.20.21:9222,hostfwd=tcp::8080-20.20.20.21:8080",
    "-device", "virtio-net-pci,romfile=,netdev=net,mac=02:00:00:00:00:21",
)


def launch(directory: Path, image: str, *, control: Path | None, cpus: int, memory: str,
           disable_thp: bool = False, desktop_agent: bool = False, keep_base_cache: bool = False,
           tmpfs_overlay: bool = False) -> list[str]:
    # The original disk stays mounted at /System.qcow2 on both sides. In the builder
    # only, /template is writable; every clone writes exclusively inside its container.
    build = control is None
    mounts = ["-v", f"{directory.resolve()}:/template:{'rw' if build else 'ro'}"]
    if control is None:
        disk, flash, backing = "/template/disk.qcow2", "/template/uefi.rom", "/System.qcow2"
        firmware = "/usr/share/OVMF/edk2-x86_64-code.fd"
        migration = ["-qmp", "unix:/template/qmp,server=on,wait=off"]
    else:
        # Keep normal QEMU flush semantics. Only the disposable clone's private
        # writes move to tmpfs; neither the template nor its base is copied.
        root = '/volatile' if tmpfs_overlay else ''
        if tmpfs_overlay:
            mounts += ['--tmpfs', f'{root}:rw,nosuid,nodev,noexec,size={OVERLAY_TMPFS_MIB}m,mode=0700']
        disk, flash, backing = f'{root}/boot.qcow2', f'{root}/uefi.rom', '/template/disk.qcow2'
        firmware = "/template/uefi.rom"
        mounts += ["-v", f"{control.resolve()}:/control:rw"]
        migration = ["-qmp", "unix:/control/qmp,server=on,wait=off", "-incoming", "file:/template/memory.bin"]
    script = (f"qemu-img create -f qcow2 -F qcow2 -b {backing} {disk}\n"
              f"cp {firmware} {flash}\n"
              'exec qemu-system-x86_64 "$@"')
    entrypoint = ["/bin/sh", image]
    if disable_thp and not build:
        # Pinned Linux x86_64 image: no setpriv --disable-thp. prctl(PR_SET_THP_DISABLE, 1)
        # is inherited across exec, so this affects only the clone, not the host or builder.
        # Some 4.14 hosts omit THP_enabled in procfs. Verify the flag in the
        # launcher before exec and leave the result in this clone's private
        # rootfs only. Never use absence of huge pages as proof of the flag.
        entrypoint = ["/usr/bin/perl", image, "-e",
                      'syscall(157,41,1,0,0,0)==0 or die $!; '
                      'syscall(157,42,0,0,0,0)==1 or die "THP still enabled"; '
                      'open(my $f, ">", "/run/ow-thp-disabled") or die $!; '
                      'print $f "1\\n"; close($f) or die $!; exec @ARGV or die $!', '/bin/sh']
    devices = list(QEMU)
    if desktop_agent and not build:
        devices[devices.index('-netdev') + 1] += f',hostfwd=tcp::{DESKTOP_PORT}-20.20.20.21:{DESKTOP_PORT}'
    drive = f'file={disk},format=qcow2,if=ide'
    if keep_base_cache and not build:
        # Incoming migration invalidates file caches. Only the immutable base
        # (/boot -> /template/disk -> /System) is known never to have changed.
        drive += ',backing.backing.file.drop-cache=off'
    return [*mounts, "--entrypoint", *entrypoint,
            "-ec", script, "qemu", *devices, "-smp", f"{cpus},sockets=1,cores={cpus},threads=1", "-m", memory.upper(),
            "-drive", drive, "-drive", f"file={flash},format=raw,if=pflash", *migration]


@contextmanager
def _qmp(directory: Path, deadline: float):
    with socket.socket(socket.AF_UNIX) as sock, sock.makefile("rb") as stream:
        while True:
            sock.settimeout(max(0.01, deadline - time.monotonic()))
            try:
                sock.connect(str(directory / "qmp"))
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if time.monotonic() >= deadline:
                    raise TimeoutError("QMP socket did not become ready")
                time.sleep(0.05)

        def command(name: str, **arguments: str) -> dict:
            sock.settimeout(max(0.01, deadline - time.monotonic()))
            sock.sendall(json.dumps({"execute": name, "arguments": arguments}).encode() + b"\n")
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"QMP timed out during {name}")
                sock.settimeout(remaining)
                line = stream.readline()
                if not line:
                    raise RuntimeOperationError(f"QMP disconnected during {name}")
                reply = json.loads(line)
                if "error" in reply:
                    raise RuntimeOperationError(f"QMP {name}: {reply['error']}")
                if "return" in reply:  # skip greeting and asynchronous events
                    return reply["return"]

        command("qmp_capabilities")
        yield command


def set_paused(control: Path, paused: bool, timeout: float) -> None:
    """Issue one transition to this clone only. A lost reply is not safe to replay."""
    operation = 'stop' if paused else 'cont'
    expected = 'paused' if paused else 'running'
    try:
        with _qmp(control, time.monotonic() + timeout) as command:
            command(operation)
            state = command('query-status')
            if (not isinstance(state, dict) or state.get('status') != expected
                    or state.get('running') is not (not paused)):
                raise RuntimeOperationError(f'QMP {operation} expected {expected}, got {state!r}')
    except (OSError, ValueError, TypeError) as exc:
        raise RuntimeOperationError(f'QMP {operation} failed: {exc}') from exc


def wait_running(control: Path, timeout: float) -> None:
    # Connecting through slirp before incoming migration finishes can strand the first HTTP request.
    deadline = time.monotonic() + timeout
    with _qmp(control, deadline) as command:
        while time.monotonic() < deadline:
            if command("query-status")["running"]:
                return
            time.sleep(0.05)
        raise TimeoutError("QEMU restore timed out")


def capture(directory: Path, timeout: float) -> None:
    """Migration stops the running source at cutover; a pre-paused VM would restore paused."""
    deadline = time.monotonic() + timeout
    with _qmp(directory, deadline) as command:
        command("migrate", uri="file:/template/memory.bin")
        while time.monotonic() < deadline:
            result = command("query-migrate")
            if result["status"] == "completed":
                command("quit")
                return
            if result["status"] in ("failed", "cancelled"):
                raise RuntimeOperationError(f"QEMU migration failed: {result}")
            time.sleep(0.1)
        raise RuntimeOperationError("QEMU migration timed out")
