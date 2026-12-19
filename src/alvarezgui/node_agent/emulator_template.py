"""Golden Android Emulator artifacts shared by the worker and provisioning CLI."""
from __future__ import annotations

import json
import re
import uuid
from pathlib import Path

AVD = "Pixel_6_API_33.avd"
GOLDEN_NAME = "alvarez_clean_v1"
GOLDEN_LABEL = "alvarez.golden.boot-id"
COW_FORMAT = "userdata-overlay-v1"
BASE = "userdata-base.qcow2"
RAM = f"snapshots/{GOLDEN_NAME}/ram.bin"


def metadata(target: Path) -> dict:
    manifest = json.loads((target / "manifest.json").read_text())
    if not isinstance(manifest, dict) or not all(isinstance(manifest.get(k), str) for k in ("snapshot", "boot_id", "image")):
        raise ValueError("invalid Golden AVD manifest")
    if manifest["snapshot"] != GOLDEN_NAME or str(uuid.UUID(manifest["boot_id"])) != manifest["boot_id"]:
        raise ValueError("wrong Golden AVD version or boot id")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", manifest["image"]):
        raise ValueError("expected a pinned Docker image id")
    if manifest.get("format", "full") not in ("full", COW_FORMAT):
        raise ValueError("unknown Golden AVD disk format")
    for path in template_files(target, manifest):
        if not path.is_file() or path.is_symlink() or not path.stat().st_size:
            raise ValueError(f"missing or empty Golden AVD file: {path.name}")
    return manifest


def template_files(target: Path, manifest: dict) -> tuple[Path, ...]:
    avd = target / AVD
    disk = target / BASE if manifest.get("format") == COW_FORMAT else avd / "userdata-qemu.img.qcow2"
    return disk, avd / "cache.img.qcow2", avd / RAM, avd / f"snapshots/{GOLDEN_NAME}/snapshot.pb"


def prefetch(target: Path) -> int:
    """Stream the working set into the host page cache with bounded memory."""
    manifest = metadata(target)
    buffer = bytearray(4 << 20)
    total = 0
    for path in template_files(target, manifest):
        with path.open("rb", buffering=0) as stream:
            while count := stream.readinto(buffer):
                total += count
    return total


NETWORK = "androidworld-ipv6"
AVD_PATH = f"/root/.android/avd/{AVD}"
# This runs only in a newly created, dedicated container. On docker restart replace
# its private writable copy too: a failed guest may have damaged any of the disks.
START = rf'''
set -eu
test "$EMULATOR_NAME.avd" = {AVD}
test -s /golden/{AVD}/snapshots/{GOLDEN_NAME}/ram.bin
rm -rf {AVD_PATH}
if test "${{AVD_DISK_FORMAT:-full}}" = {COW_FORMAT}; then
    set -o pipefail
    mkdir -p {AVD_PATH}
    (cd /golden/{AVD} && tar --exclude='./{RAM}' -cf - .) | tar -xf - -C {AVD_PATH}
    (
        cd {AVD_PATH}
        ln -s /golden/{AVD}/{RAM} {RAM}
        q=/opt/android/emulator/qemu-img
        "$q" create -f qcow2 -F qcow2 -b /golden/{BASE} userdata-qemu.img.qcow2
        "$q" snapshot -c {GOLDEN_NAME} userdata-qemu.img.qcow2
    )
else
    cp -a /golden/{AVD} {AVD_PATH}
fi
sed -i 's/ -no-snapshot / -snapshot {GOLDEN_NAME} -no-snapshot-save -force-snapshot-load /g' docker_setup/start_emu_headless.sh
sed -i 's/emulator_setup=True/emulator_setup=False/' server/android_server.py
grep -q ' -snapshot {GOLDEN_NAME} -no-snapshot-save ' docker_setup/start_emu_headless.sh
grep -q 'emulator_setup=False' server/android_server.py
./docker_setup/start_emu_headless.sh
adb root
adb -s emulator-5554 wait-for-device
test "$(adb -s emulator-5554 shell cat /proc/sys/kernel/random/boot_id)" = "$GOLDEN_BOOT_ID"
exec python3 -m server.android_server
'''


def container_args(name: str, port: int) -> list[str]:
    return ["--pull=never", "--name", name, "--device", "/dev/kvm", "--cpus", "4",
            "--network", NETWORK, "-p", f"127.0.0.1:{port or ''}:5000", "-e", "EMULATOR_TIMEOUT=600"]


def golden_args(template: Path, manifest: dict) -> list[str]:
    boot_id = manifest["boot_id"]
    return ["--label", f"{GOLDEN_LABEL}={boot_id}", "-e", f"GOLDEN_BOOT_ID={boot_id}",
            "-e", f"AVD_DISK_FORMAT={manifest.get('format', 'full')}",
            "--mount", f"type=bind,src={template},dst=/golden,readonly",
            "--entrypoint", "/bin/bash", manifest["image"], "-c", START]
