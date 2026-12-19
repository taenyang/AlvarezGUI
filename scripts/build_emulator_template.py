"""Build and verify a private AndroidWorld Golden AVD, or provision one new dedicated slot."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from alvarezgui.node_agent.docker_emulator import (
    DockerEmulatorConfig, DockerEmulatorRuntime, DockerEmulatorSlot,
)
from alvarezgui.node_agent.emulator_template import (
    AVD, AVD_PATH, BASE, COW_FORMAT, GOLDEN_NAME, START, container_args, golden_args, metadata,
)

if __package__:
    from .provision_android_world_emulator import configure_device, wait_health
else:
    from provision_android_world_emulator import configure_device, wait_health

# The builder stays alive after `emu kill` so we can copy a quiescent AVD. Only
# the AVD is exported, never the container, its environment or the host ADB keys.
BUILD = r'''
set -eu
grep -q ' -no-snapshot ' docker_setup/start_emu_headless.sh
sed -i 's/ -no-snapshot / -no-snapshot-load -no-snapshot-save /g' docker_setup/start_emu_headless.sh
./docker_setup/entrypoint.sh || exit 1
exec tail -f /dev/null
'''


def docker(*args: str, timeout: int = 120) -> str:
    return subprocess.check_output(["docker", *args], text=True, timeout=timeout).strip()


def adb(container: str, *args: str) -> str:
    return docker("exec", container, "adb", "-s", "emulator-5554", *args)


def start(image: str, name: str, port: int, *, template: Path | None = None, boot_id: str = "") -> str:
    args = ["run", "-d", *container_args(name, port)]
    if template is not None:
        manifest = metadata(template)
        if manifest["image"] != image or manifest["boot_id"] != boot_id:
            raise ValueError("Golden AVD manifest changed during launch")
        return docker(*args, *golden_args(template, manifest))
    return docker(*args, "--entrypoint", "/bin/bash", image, "-c", BUILD)


def build(target: Path, image: str) -> None:
    image_id = docker("image", "inspect", "-f", "{{.Id}}", image)
    name = "alv-avd-build-" + uuid.uuid4().hex[:12]
    cid = start(image_id, name, 0)
    try:
        url = "http://" + docker("port", cid, "5000/tcp")
        wait_health(cid, url, 900)
        configure_device(cid)
        boot_id = str(uuid.UUID(adb(cid, "shell", "cat /proc/sys/kernel/random/boot_id")))
        adb(cid, "shell", "input keyevent 3; echo golden-v1 >/data/local/tmp/alvarez_golden_id; sync")
        if adb(cid, "emu", "avd", "snapshot", "save", GOLDEN_NAME) != "OK":
            raise RuntimeError("AVD snapshot save failed")
        adb(cid, "emu", "kill")
        # Stopping the server/container too early can truncate the qcow2 snapshot.
        deadline = time.monotonic() + 60
        while any("qemu-system" in line for line in docker("top", cid, "-eo", "pid,comm").splitlines()):
            if time.monotonic() >= deadline:
                raise RuntimeError("Emulator failed to exit after saving snapshot")
            time.sleep(0.5)
        docker("cp", f"{cid}:{AVD_PATH}", str(target) + "/", timeout=300)
        manifest = {"image": image_id, "boot_id": boot_id, "snapshot": GOLDEN_NAME}
        (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    finally:
        docker("rm", "-f", cid)


def convert(source: Path, target: Path) -> None:
    """Preserve cache.img's internal VM state; export the matching userdata snapshot, not HEAD."""
    manifest = metadata(source)
    if manifest.get("format", "full") != "full":
        raise ValueError("conversion requires a full Golden AVD")
    shutil.copytree(source / AVD, target / AVD, ignore=shutil.ignore_patterns("userdata-qemu.img.qcow2"))
    docker("run", "--rm", "--pull=never", "--network", "none", "--entrypoint", "/opt/android/emulator/qemu-img",
           "--mount", f"type=bind,src={source},dst=/original,readonly",
           "--mount", f"type=bind,src={target},dst=/converted", manifest["image"],
           "convert", "-f", "qcow2", "-O", "qcow2", "-l", GOLDEN_NAME,
           f"/original/{AVD}/userdata-qemu.img.qcow2", f"/converted/{BASE}", timeout=300)
    manifest["format"] = COW_FORMAT
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def launch(target: Path, name: str, port: int, *, verify_only: bool = False) -> None:
    manifest = metadata(target)
    started = time.monotonic()
    cid = start(manifest["image"], name, port, template=target, boot_id=manifest["boot_id"])
    keep = False
    try:
        url = "http://" + docker("port", cid, "5000/tcp")
        wait_health(cid, url, 180)
        print(f"Fresh container ready in {time.monotonic() - started:.2f}s", flush=True)
        slot = DockerEmulatorSlot(name, url)
        with tempfile.TemporaryDirectory() as work:
            runtime = DockerEmulatorRuntime(DockerEmulatorConfig(
                "docker", Path(work), slots=(slot,), golden_reset=True,
            ))
            for i in range(2):
                sid = f"verify-{i}"
                started = time.monotonic()
                runtime.create(sid)
                try:
                    if adb(cid, "shell", "test ! -e /data/local/tmp/alvarez_probe_tmp && echo clean") != "clean":
                        raise RuntimeError("previous device state survived restore")
                    obs = runtime.observe(sid)
                    if (obs["screen_width"], obs["screen_height"]) != (1080, 2400):
                        raise RuntimeError("unexpected display dimensions")
                    print(f"Verified restore {i + 1} through first PNG: {time.monotonic() - started:.2f}s", flush=True)
                    if i == 0:
                        if adb(cid, "shell", "touch /data/local/tmp/alvarez_probe_tmp && sync && echo written") != "written":
                            raise RuntimeError("failed to write disk isolation probe")
                finally:
                    runtime.destroy(sid)
        if not verify_only:
            print(f"Paused slot: {name}={url}")
            keep = True
    finally:
        if not keep:
            docker("rm", "-f", cid)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path, help="private local template directory")
    parser.add_argument("--image", default="android_world:runtime", help="local image for template construction")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--from-full", type=Path, help="convert an existing full Golden AVD to a shared base")
    mode.add_argument("--create-slot", metavar="NAME", help="provision a new slot instead of building a template")
    parser.add_argument("--port", type=int, help="fixed loopback HTTP port for --create-slot")
    args = parser.parse_args()
    target = args.target.expanduser().resolve()
    if args.create_slot:
        if not args.port or not 1024 <= args.port <= 65535:
            parser.error("--create-slot requires a fixed --port (1024-65535)")
        launch(target, args.create_slot, args.port)
        return
    if args.port or target.exists():
        parser.error("build requires a new target directory and no --port")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".avd-") as tmp:
        staging = Path(tmp) / "golden"
        staging.mkdir(mode=0o700)
        if args.from_full:
            convert(args.from_full.expanduser().resolve(), staging)
        else:
            build(staging, args.image)
        launch(staging, "alv-avd-verify-" + uuid.uuid4().hex[:12], 0, verify_only=True)
        staging.rename(target)
    print(f"Verified template: {target}")


if __name__ == "__main__":
    main()
