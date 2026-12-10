"""Build a Firecracker rootfs with the android_world apps installed and set up.

Cold-boots a sandbox from the configured rootfs (no template), runs android_world's own
setup_apps for the apps the whitelisted tasks use, then copies the disk to a new image file.
The configured image is never modified, so a live worker is unaffected; point
MICROVM_ROOTFS_IMAGE at the output (and rebuild the template) to switch.

APKs and app data are read from android_world's cache, /tmp/android_world/app_data, and
downloaded there when missing.
"""
import argparse
import dataclasses
import json
import subprocess
import time
import warnings
from pathlib import Path

from alvarezgui.config import Settings
from alvarezgui.node_agent import android_world_env
from alvarezgui.node_agent.android_world_tasks import supported_tasks, task_registry
from alvarezgui.node_agent.factory import runtime_from_settings
from alvarezgui.node_agent.firecracker import FirecrackerAndroidRuntime

SANDBOX = "aw-rootfs-builder"
E2FSCK_IMAGE = "iregistry.baidu-int.com/hub-official/ubuntu:22.04"  # e2fsprogs 1.46


def required_apps() -> list:
    from android_world.env.setup_device import setup

    names = {app for task in supported_tasks() for app in getattr(task_registry()[task], "app_names", ()) or ()}
    # Information-retrieval tasks declare their apps on the proto, not the class.
    names |= {"joplin", "open tracks sports tracker", "tasks", "simple calendar pro"}
    # These AOSP apps are already in the base image and need no onboarding for their tasks; the
    # upstream setup clicks Google-only dialogs that AOSP does not show.
    names -= {"clock", "contacts", "files"}
    apps = [setup.get_app_mapping(name) for name in sorted(names)]
    missing = sorted(name for name, app in zip(sorted(names), apps) if app is None)
    if missing:
        raise SystemExit(f"no android_world setup for apps: {missing}")
    return apps


def main(args) -> None:
    warnings.filterwarnings("ignore")
    from android_world.env.setup_device import setup

    if args.output.exists():
        raise SystemExit(f"{args.output} exists; images must not change once used")
    env_files = (Path(__file__).resolve().parents[1] / ".env", args.env_file)
    runtime = runtime_from_settings(Settings(_env_file=env_files))
    if not isinstance(runtime, FirecrackerAndroidRuntime):
        raise SystemExit("RUNTIME_BACKEND is not firecracker")
    runtime.config = dataclasses.replace(runtime.config, template_enabled=False)  # cold boot the base image
    source = runtime.config.rootfs_image.resolve()
    apps = required_apps()
    print("apps:", [app.app_name for app in apps], flush=True)
    timings = {}
    start = time.monotonic()
    runtime.create(SANDBOX)
    try:
        timings["boot_seconds"] = round(time.monotonic() - start, 1)
        env = android_world_env.make_env(
            lambda a, timeout=None, input=None: runtime._adb_run(SANDBOX, a, timeout, input), 600,
            reconnect=lambda: runtime._adb_reconnect(SANDBOX),
        )
        start = time.monotonic()
        setup.setup_apps(env, tuple(apps))
        timings["setup_seconds"] = round(time.monotonic() - start, 1)
        packages = sorted(
            line.removeprefix("package:")
            for line in runtime._adb(SANDBOX, "shell", "pm", "list", "packages", "-3").decode().split()
        )
        # Flush the guest page cache, then copy the disk while the guest is paused.
        runtime._adb(SANDBOX, "shell", "sync")
        time.sleep(2)
        runtime._adb(SANDBOX, "shell", "sync")
        runtime.pause(SANDBOX)
        start = time.monotonic()
        device = str(runtime._rootfs_path(SANDBOX))
        partial = args.output.with_name(args.output.name + ".partial")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["dd", f"if={device}", f"of={partial}", "bs=4M", "conv=sparse", "status=none"], check=True)
        size = int(subprocess.run(["blockdev", "--getsize64", device], check=True, capture_output=True).stdout)
        timings["disk_copy_seconds"] = round(time.monotonic() - start, 1)
    finally:
        runtime.destroy(SANDBOX)
    import os

    os.truncate(partial, size)
    # A paused guest leaves a crash-consistent disk; replay the journal now, not on every boot.
    # Android's ext4 uses metadata_csum and inline_data, which this host's e2fsck 1.42 refuses.
    fsck = subprocess.run(
        ["docker", "run", "--rm", "-v", f"{partial.parent.resolve()}:/img", E2FSCK_IMAGE,
         "e2fsck", "-fy", f"/img/{partial.name}"],
        capture_output=True, text=True,
    )
    if fsck.returncode >= 4:
        raise SystemExit(f"e2fsck failed ({fsck.returncode}): {(fsck.stdout + fsck.stderr)[-2000:]}")
    partial.chmod(0o444)
    partial.rename(args.output)
    manifest = {
        "source_rootfs": str(source),
        "apps": [app.app_name for app in apps],
        "third_party_packages": packages,
        "e2fsck_exit": fsck.returncode,
        **timings,
    }
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
