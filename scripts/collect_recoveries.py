"""Find training-seed states where a student is failing, for a teacher to resume later.

The student drives scripts/teach_android_world.py through its FIFO. Three endings become recovery
candidates, marked in probe.json: a repeated action or a revisit to a screen it had left
(``stuck``), a terminate whose grade says the task is not done (``fake_done`` — the student claimed
completion; the teacher must resume from the screen behind that claim and fix the state), and
running out of steps (``max_steps``). All recorded student steps are then marked ``mistake`` so the
builder keeps them as history but not as targets. No teacher runs here. For each candidate entry in
manifest.jsonl, run teach_android_world.py with the same task/seed/out and ``--resume``. For
``fake_done`` the trailing terminate row is dropped from steps.jsonl first: replaying it would end
the resumed episode before the teacher can act, and the screenshot that row was taken with is
already the state the teacher inherits. The immutable student-steps.jsonl snapshot restores a clean
handoff if a teacher attempt needs a retry.

    .venv/bin/python scripts/collect_recoveries.py \
        --model-version run_sft_teacher-v2-thought_20261202-115825-final \
        --tasks MarkorCreateFolder SystemWifiTurnOn --seeds 200 201 --out var/recoveries

Without --tasks, all android_world-train tasks run. Existing probe.json files make reruns idempotent.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

from alvarezgui.config import Settings
from alvarezgui.model import InferenceRequest, InvalidActionOutputError
from alvarezgui.model_http import HttpModelService
from alvarezgui.node_agent.android_world_tasks import TASK_SETS
from alvarezgui.policy_output import retry_hint

ROOT = Path(__file__).resolve().parents[1]
PRINT_LOCK = threading.Lock()


def screen_digest(path: Path) -> str:
    """Ignore the status-bar clock and PNG encoding; retain exact changes in the app screen."""
    with Image.open(path) as image:
        image = image.convert("L")
        image = image.crop((0, image.height // 20, image.width, image.height)).resize((64, 128))
        return hashlib.sha256(image.tobytes()).hexdigest()


def stuck_reason(actions: list[dict], screens: list[str], repeats: int) -> str | None:
    """screens contains the initial observation and the observation after every executed action."""
    if len(actions) >= repeats:
        bare = [{k: v for k, v in action.items() if k != "thought"} for action in actions[-repeats:]]
        if all(json.dumps(action, sort_keys=True) == json.dumps(bare[0], sort_keys=True) for action in bare[1:]):
            return "repeated_action"
    if len(screens) >= 3 and screens[-1] != screens[-2] and screens[-1] in screens[:-2]:
        return "screen_revisit"
    return None


def mark_mistakes(path: Path) -> int:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("a stuck episode has no student steps")
    for row in rows:
        row["mistake"] = True
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return len(rows)


def deployment(env_file: Path, control_plane: str, version: str) -> tuple[str, str | None]:
    settings = Settings(_env_file=(ROOT / ".env", env_file))
    if settings.console_password is None:
        raise ValueError("CONSOLE_PASSWORD is required to discover the H800 deployment")
    request = urllib.request.Request(
        f"{control_plane.rstrip('/')}/internal/v1/deployments/h800",
        headers={"Authorization": f"Bearer {settings.console_password.get_secret_value()}"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        deployments = json.load(response)
    row = next((row for row in deployments if row["model_version"] == version and row.get('rsi_owner') is None), None)
    if row is None:
        raise ValueError(f"{version} has no H800 deployment; put it online first")
    if row.get("error"):
        raise RuntimeError(f"H800 deployment failed: {row['error']}")
    if not row.get("endpoint"):
        raise RuntimeError(f"{version} is not online yet")
    return row["endpoint"], row.get("token")


def drop_trailing_terminate(path: Path) -> tuple[list[dict], bool]:
    """Remove a student's final terminate row so --resume hands the screen to the teacher.

    Returns (remaining rows, whether a terminate was dropped). The screenshot the terminate row
    was taken with is the state the teacher inherits; the row itself would end the replay.
    """
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    dropped = bool(rows) and json.loads(rows[-1]["conversations"][1]["content"]).get("type") == "terminate"
    if dropped:
        rows.pop()
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return rows, dropped


def probe(args: argparse.Namespace, service: HttpModelService, task: str, seed: int) -> dict:
    work = args.out / f"{task}-{seed}"
    status_path = work / "probe.json"
    if status_path.exists():
        return json.loads(status_path.read_text(encoding="utf-8"))
    if (work / "steps.jsonl").exists():
        raise RuntimeError(f"{work} has steps but no probe.json; finish or move that partial episode first")
    work.mkdir(parents=True, exist_ok=True)
    result = {"task": task, "seed": seed, "status": "error", "steps": 0,
              "directory": str(work), "student": args.model_version}
    with tempfile.TemporaryDirectory(prefix="alvarez-recovery-") as temporary:
        fifo = Path(temporary) / "commands.in"
        os.mkfifo(fifo)
        command = [str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/teach_android_world.py"),
                   "--env-file", str(args.env_file), "--task", task, "--seed", str(seed),
                   "--out", str(args.out), "--commands", str(fifo)]
        if args.rootfs:
            command += ["--rootfs", str(args.rootfs)]
        with (work / "student.err").open("w", encoding="utf-8") as errors:
            proc = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=errors, text=True)
        assert proc.stdout is not None
        writer = os.fdopen(os.open(fifo, os.O_RDWR), "w", buffering=1)

        def event() -> dict:
            for line in proc.stdout:
                if not line.startswith("{"):
                    continue
                payload = json.loads(line)
                # The recorder retries observation internally; only its final failure needs our attention.
                if payload.get("event") == "observe_failed" and payload.get("attempt", 0) < 4:
                    continue
                return payload
            return {"event": "exited"}

        def send(line: str) -> dict:
            writer.write(line + "\n")
            writer.flush()
            return event()

        actions: list[dict] = []
        screens: list[str] = []
        try:
            ready = event()
            if ready.get("event") != "ready":
                raise RuntimeError(f"recorder did not start: {ready}")
            while len(actions) < args.max_steps:
                look = send("look")
                if look.get("event") != "look":
                    result.update(status="observe_failed", error=str(look)[:500])
                    break
                frame = Path(look["frame"])
                screens.append(screen_digest(frame))
                reason = stuck_reason(actions, screens, args.loop_repeats)
                if reason:
                    result.update(status="stuck", reason=reason, stuck_step=len(actions),
                                  stuck_frame=str(work / "look.png"))
                    break
                request = InferenceRequest(
                    request_id=f"recovery-{task}-{seed}-{len(actions)}", model_version=args.model_version,
                    instruction=ready["instruction"],
                    image_uri="data:image/png;base64," + base64.b64encode(frame.read_bytes()).decode(),
                    history=actions[-16:], temperature=0, seed=seed + len(actions), timeout_ms=180_000,
                )
                try:
                    for remaining in range(2, -1, -1):
                        try:
                            response = service.infer(request)
                            break
                        except InvalidActionOutputError as exc:
                            if remaining == 0:
                                raise
                            request = request.model_copy(update={"hint": retry_hint(
                                exc.raw_output or "", exc.output_format or "action-v1")})
                except Exception as exc:
                    result.update(status="model_error", error=f"{type(exc).__name__}: {exc}"[:1000])
                    break
                action = response.action
                thought = action.get("thought", "")
                executable = {key: value for key, value in action.items() if key != "thought"}
                step = send(json.dumps({"thought": thought, "action": executable}, ensure_ascii=False))
                if step.get("event") != "step":
                    result.update(status="action_failed", error=str(step)[:500])
                    break
                actions.append(action)
                result["steps"] = len(actions)
                if step.get("done"):
                    final = event()
                    while final.get("event") not in ("finished", "exited"):
                        final = event()
                    if final.get("solved"):
                        result["status"] = "student_solved"
                    else:
                        # The student claimed completion on a screen that grades as failure. Hand the
                        # teacher that exact screen: drop the trailing terminate row so --resume does
                        # not replay the ending; its screenshot stays as the state inherited.
                        kept, _ = drop_trailing_terminate(work / "steps.jsonl")
                        result["status"] = "fake_done"
                        result["steps"] = len(kept)
                        if not kept:
                            # A first-step terminate leaves the teacher nothing to resume from.
                            result["status"] = "instant_giveup"
                    break
                time.sleep(2)
            else:
                result["status"] = "max_steps"
        except Exception as exc:
            result.update(status="error", error=f"{type(exc).__name__}: {exc}"[:1000])
        finally:
            if result["status"] != "student_solved" and proc.poll() is None:
                try:
                    writer.write("quit\n")
                    writer.flush()
                except (BrokenPipeError, OSError):
                    pass
            writer.close()
            try:
                proc.wait(timeout=180)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    # Only teacher-recovered trajectories belong in this directory's future dataset.
    (work / "trajectory.jsonl").unlink(missing_ok=True)
    if result["status"] in ("stuck", "fake_done", "max_steps"):
        result["steps"] = mark_mistakes(work / "steps.jsonl")
        # --resume appends teacher actions to steps.jsonl; keep the original handoff for a clean retry.
        shutil.copyfile(work / "steps.jsonl", work / "student-steps.jsonl")
    status_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def write_manifest(out: Path) -> dict[str, int]:
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(out.glob("*/probe.json"))]
    temporary = out / "manifest.jsonl.tmp"
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    temporary.replace(out / "manifest.jsonl")
    summary: dict[str, int] = {}
    for row in rows:
        summary[row["status"]] = summary.get(row["status"], 0) + 1
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-version", required=True)
    parser.add_argument("--env-file", type=Path, default=ROOT / "var/platform.env")
    parser.add_argument("--control-plane", default="http://127.0.0.1:8600")
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int, default=[200])
    parser.add_argument("--out", type=Path, default=ROOT / "var/recoveries")
    parser.add_argument("--rootfs", type=Path)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--loop-repeats", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.max_steps < 1 or args.loop_repeats < 2 or args.workers < 1:
        parser.error("--max-steps and --workers must be positive; --loop-repeats must be at least 2")
    if any(seed < 104 for seed in args.seeds):
        parser.error("use seeds >= 104; seeds 1..103 occur in the existing teacher data (200+ recommended)")
    args.out.mkdir(parents=True, exist_ok=True)
    tasks = args.tasks or [row["app_image"].split(":")[1] for row in TASK_SETS["android_world-train"]["tasks"]]
    endpoint, token = deployment(args.env_file, args.control_plane, args.model_version)
    service = HttpModelService(endpoint, timeout=200, token=token)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(probe, args, service, task, seed): (task, seed)
                   for seed in args.seeds for task in tasks}
        for future in as_completed(futures):
            result = future.result()
            summary = write_manifest(args.out)
            with PRINT_LOCK:
                print(json.dumps({"task": result["task"], "seed": result["seed"], "status": result["status"],
                                  "steps": result["steps"], "reason": result.get("reason"),
                                  "summary": summary}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
