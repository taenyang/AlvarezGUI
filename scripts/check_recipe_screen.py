"""Reproduce Broccoli screenshot stalls in a disposable Firecracker VM (no model or RSI writes).

    .venv/bin/python scripts/check_recipe_screen.py --baseline  # restore stock window animations
    .venv/bin/python scripts/check_recipe_screen.py             # use runtime defaults

This is a display stress test, NOT a demonstration: remove the first recipe repeatedly
regardless of the task goal. Verify the deletion count so missed taps cannot pass the test.
"""
import argparse
import fcntl
import time
import uuid

from alvarezgui.config import Settings
from alvarezgui.node_agent.factory import runtime_from_settings
from alvarezgui.node_agent.firecracker import FirecrackerAndroidRuntime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    runtime = runtime_from_settings(Settings(_env_file=(".env", "var/platform.env")))
    if not isinstance(runtime, FirecrackerAndroidRuntime) or not runtime.config.network_enabled:
        parser.error("requires a local Firecracker worker with screen bridge enabled")
    sandbox = f"check-recipe-{uuid.uuid4().hex[:12]}"

    def count():
        return int(runtime.shell(sandbox, "sqlite3 -readonly /data/data/com.flauschcode.broccoli/databases/broccoli "
                                 "'SELECT COUNT(*) FROM recipes'"))

    with (runtime.config.state_dir / "teacher-create.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        runtime.create(sandbox)
    try:
        runtime.initialize_task(sandbox, "android_world", "android_world:RecipeDeleteMultipleRecipesWithConstraint:974", "")
        if args.baseline:
            runtime.shell(sandbox, "settings", "put", "global", "window_animation_scale", "1.0")
        scale = runtime.shell(sandbox, "settings", "get", "global", "window_animation_scale").strip().decode()
        initial = count()
        print(f"{sandbox}: window_animation_scale={scale}, recipes={initial}", flush=True)
        runtime.observe(sandbox)
        for n in range(1, 9):
            print(f"delete {n}/8", flush=True)
            # First card, overflow, Delete, confirm (normalized 0..999, default portrait screen).
            for x, y in ((535, 213), (946, 57), (612, 224), (800, 514)):
                runtime.execute(sandbox, {"type": "tap", "x": x, "y": y})
                time.sleep(1.25)
                runtime.observe(sandbox)
            if count() != initial - n:
                raise RuntimeError(f"unexpected recipe count after deletion {n}; check the UI layout")
        print("PASS: 8 deletions, 32 post-action screenshots")
    finally:
        runtime.destroy(sandbox)


if __name__ == "__main__":
    main()
