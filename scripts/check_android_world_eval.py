"""Check AndroidWorld candidates on a staging image, without queuing jobs or using a model."""
import argparse
import dataclasses
import json
import time
import uuid
from pathlib import Path

from alvarezgui.config import Settings
from alvarezgui.node_agent.android_tasks import default_instruction
from alvarezgui.node_agent.android_world_tasks import SUPPORTED_TASKS, EVAL_SEEDS, is_formal_eval_image
from alvarezgui.node_agent.factory import runtime_from_settings
from alvarezgui.node_agent.firecracker import FirecrackerAndroidRuntime


def check(runtime, name, seed):
    sandbox = f"aw-check-{uuid.uuid4().hex[:16]}"
    image = f"android_world:{name}:{seed}"
    row = {"app_image": image, "stage": "create"}
    start = time.monotonic()
    runtime.create(sandbox)
    try:
        row["stage"] = "initialize"
        expected = default_instruction("android_world", image) if is_formal_eval_image(image) else ""
        runtime.initialize_task(sandbox, "android_world", image, expected)
        row["goal"] = runtime._android_world[sandbox][1].goal
        row["stage"] = "observe"
        observation = runtime.observe(sandbox)
        row["screen_size"] = [observation["screen_width"], observation["screen_height"]]
        row["stage"] = "grade"
        result = runtime.execute(sandbox, {"type": "terminate", "reason": "preflight"})
        row["reward"] = result["reward"]["total"]
        if not result["done"] or result["reward"]["reward_version"] != "android-world-v1":
            raise ValueError("unexpected terminal result")
        row["stage"] = "passed" if row["reward"] == 0 else "review_initial_reward"
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        runtime.destroy(sandbox)
    row["seconds"] = round(time.monotonic() - start, 1)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--rootfs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new JSONL file, one result per isolated sandbox")
    parser.add_argument("--task", action="append", choices=SUPPORTED_TASKS, help="repeatable; default: all candidates")
    args = parser.parse_args()
    rootfs = args.rootfs.resolve(strict=True)
    rt = runtime_from_settings(Settings(_env_file=(Path(__file__).resolve().parents[1] / '.env', args.env_file)))
    if not isinstance(rt, FirecrackerAndroidRuntime):
        parser.error("requires a Firecracker worker environment")
    rt.config = dataclasses.replace(rt.config, rootfs_image=rootfs, template_enabled=False)
    ok = True
    with args.output.open("x") as out:
        for name in args.task or SUPPORTED_TASKS:
            try:
                row = check(rt, name, EVAL_SEEDS.start)
            except Exception as exc:
                row = {"app_image": f"android_world:{name}:{EVAL_SEEDS.start}", "stage": "sandbox", "error": str(exc)}
            print(json.dumps({"rootfs": str(rootfs), **row}, ensure_ascii=False), file=out, flush=True)
            print(name, row["stage"], row.get("error", ""), flush=True)
            ok &= row["stage"] == "passed"
            if row["stage"] == "sandbox":  # Don't allocate another VM after a lifecycle failure.
                break
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
