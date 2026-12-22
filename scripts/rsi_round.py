"""Run one RSI round end to end: record the diagnosed targets, gate them, build the continuation dataset,
train one epoch on the base model and queue the paired evaluation. The console creates the round
(POST /api/v1/rsi/rounds) and shows its progress; this script does the long-running work on this host.

    .venv/bin/python scripts/rsi_round.py rsi_<id>              # record -> build -> train -> follow
    .venv/bin/python scripts/rsi_round.py rsi_<id> --dry-run    # print the plan, change nothing
    .venv/bin/python scripts/rsi_round.py rsi_<id> --from build # resume at a step (record|build|train)

Recipe: original teacher targets, no post-hoc rewriting. Replay 20% of each historical task.
A comparison round reuses a prior round's recordings and replay draw, not its trained weights.
"""
import argparse
import base64
import io
import json
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from threading import Lock
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from dotenv import dotenv_values  # noqa: E402
from psycopg.rows import dict_row  # noqa: E402
import psycopg  # noqa: E402

from build_teacher_dataset import load  # noqa: E402
from alvarezgui import working_memory as wm
from alvarezgui.skill_buckets import annotate_round  # noqa: E402
from alvarezgui.trajectory import TrajectoryDataset, assemble  # noqa: E402
from alvarezgui.node_agent.android_world_tasks import TRAIN_SEEDS, NOOP_EVAL_TASKS, official_max_steps, runtime_for_task  # noqa: E402
from alvarezgui.policy_training import validate_rows  # noqa: E402
from rsi_guidance import (METHODS, check_guidance, failed_traces, guidance_prompt, reference,  # noqa: E402
                          seed_plan)
from rsi_quality import raw_examples  # noqa: E402
from alvarezgui.registry import ANDROID_SFT_SCHEMA, RegistryStore, SFTRecipeConfig  # noqa: E402
from alvarezgui.rsi import (EVAL_NAMES, GATE3, RECORD, STAGE_VERSIONS, RsiStore, check_round_contract, compatible_stage,  # noqa: E402
                            EVAL_TASKS, outdated_champion, validate_recording)
from alvarezgui.rsi_strategy import DEFAULT_TRAINING, Strategy
from alvarezgui.rsi_policy import ASSEMBLE, POLICY  # noqa: E402
from alvarezgui.rsi_replay import base_dataset, excluded_seed, load_pool  # noqa: E402
from alvarezgui.h800_launcher import CFS_ROOT, cfs_checkpoint  # noqa: E402
from alvarezgui.training_agent import ControlPlane  # noqa: E402

DATA = Path("/home/alvarez-datasets")
CFS = CFS_ROOT / "alvarez-data"
PRIMARY, FALLBACK = Strategy().primary, Strategy().fallback
MAX_BUDGET_RATIO = ASSEMBLE["max_budget_ratio"]
SOURCE_BY_TEACHER = {"claude": "opus-teacher", "gpt": "gpt-teacher"}  # policy: one source per teacher
SANDBOX_RETRIES = 2  # fresh VMs per teacher attempt, not new seeds or model failures
BENCH_TIMEOUT = 3 * 3600
MAX_STEPS = 40  # floor for the teacher's budget; long tasks get more (teacher_steps)
MAX_TEACHER_STEPS = 150
STEPS = ("diagnose", "record", "build", "train", "follow")
ENDED = {"PROMOTED", "ROLLED_BACK", "CANCELED"}
RECIPE = {
    **DEFAULT_TRAINING.model_dump(),
    "eval_set": "android_world-eval", "eval_trials": GATE3["eval_trials"], "temperature": 0.0, "seed": 0,
    "eval_step_budget": "official",  # AndroidWorld's per-task budget, int(10 * complexity)
}


def connect():
    cfg = {**dotenv_values(ROOT / ".env"), **dotenv_values(ROOT / "var/platform.env")}
    return psycopg.connect(host=cfg["POSTGRES_HOST"], port=cfg.get("POSTGRES_PORT", 15432),
                           user=cfg.get("POSTGRES_USER", "alvarez"), dbname=cfg.get("POSTGRES_DB", "alvarez"),
                           password=cfg["POSTGRES_PASSWORD"], row_factory=dict_row, autocommit=True), cfg


def frame(source: str | bytes) -> str:
    """Half-size JPEG: a 1080x2400 PNG per step would make a 70-step request tens of MB."""
    from PIL import Image
    image = Image.open(io.BytesIO(source) if isinstance(source, bytes) else source).convert("RGB")
    image.thumbnail((540, 1200))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=80)
    return base64.b64encode(buffer.getvalue()).decode()


def to_content(model: str, parts: list[tuple[str, str]]) -> list:
    """("text", str) / ("image", base64 jpeg) parts in the message shape the gateway expects for `model`."""
    if model.startswith("claude"):
        return [{"type": "text", "text": v} if k == "text" else
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": v}} for k, v in parts]
    return [{"type": "text", "text": v} if k == "text" else
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + v}} for k, v in parts]


def ask_models(models: tuple[str, ...], build, parse, *, optional: bool = False) -> tuple[str | None, dict | None, list[str]]:
    """First model that answers parseably: (model, parsed, errors). `build(model)` -> content, `parse(text)` -> dict.

    Measured 12-16 on RecipeDeleteMultipleRecipesWithConstraint:1141: Opus refused 3/3 however the request was laid
    out (refusal is decided on content, so it is not retried); GPT hit content_filter 1/3 (retried).
    """
    import teacher_bench  # reads the gateway from the environment at import (Round sets it)
    options = {"timeout": 45, "attempts": 1} if optional else {}
    errors = []
    for model in models:
        for _ in range(1 if optional else 3):
            try:
                content = build(model)
                if model.startswith("claude"):
                    d = teacher_bench._post("/v1/messages", {"model": model, "max_tokens": 8192,
                                            "messages": [{"role": "user", "content": content}]},
                                            {"anthropic-version": "2023-06-01"}, **options)
                    if d.get("stop_reason") == "refusal":
                        errors.append(f"{model}: refusal")
                        break
                    text = "".join(b.get("text", "") for b in d["content"] if b["type"] == "text")
                else:
                    d = teacher_bench._post("/v1/chat/completions", {"model": model, "max_tokens": 16384,
                                            "messages": [{"role": "user", "content": content}]}, **options)
                    if d["choices"][0].get("finish_reason") == "content_filter" or d["choices"][0]["message"].get("refusal"):
                        errors.append(f"{model}: content_filter")
                        continue
                    text = d["choices"][0]["message"]["content"] or ""
                if not text.strip():  # 200 with nothing in it: Opus does this instead of a refusal on some screens
                    errors.append(f"{model}: empty reply")
                    break
                return model, parse(text), errors
            except (ValueError, KeyError, TypeError, IndexError, AttributeError, RuntimeError) as exc:
                errors.append(f"{model}: {exc}"[:200])
    return None, None, errors


DIAGNOSE_FRAMES = 50  # Gateway image limit per segment.
DIAGNOSE_PROMPT = """Below are {n} recorded attempts by an Android operator at the task: "{instruction}"
None of them reached the goal ({states}). Each step shows the operator's note and action; screenshots are attached
for all steps of the supplied segment. The step limit for this task is {budget} steps.

Work out the specific skill or recovery the operator is missing, from what the screenshots and notes actually show
(for example: misreading a date picker, typing into an unfocused field, looping on the same control, inventing an
answer instead of reading it from the screen, stopping before verifying). Then describe the demonstration a skilled
operator should record so the next attempt succeeds within the step limit: the concrete path, what to check on
screen, and how to recover from the slip you saw. The demonstration is recorded on different data (other dates,
items, values), so describe the method and the checks, never this attempt's specific answer, values or counts.

Reply with exactly one JSON object and nothing else:
{{"gap":"<=250 Chinese characters: what went wrong (with step evidence) and what the demonstration must show","evidence":"<=120 Chinese characters: the step numbers and screens this is based on",
"recovery":false,"recovery_skill":""}}
If a concrete reversible operator slip warrants a demonstration, set recovery=true and name exactly what
went wrong, the observable symptom and corrective method in recovery_skill (Chinese, no task-specific values).
Do not request a slip for pure format errors, mere slowness or an operation that cannot be safely undone.
An invalid_output termination is a synthetic marker, not an action by the operator. For it, identify the
broken output contract and what a valid demonstration should do instead."""


def failed_trials(connection, eval_id: str, version: str, task: str, limit: int = 2) -> list[dict]:
    """The base model's failed (wrong answer / step limit) attempts at `task`, one per state when both exist."""
    from alvarezgui.rsi import classify
    rows = connection.execute(
        """SELECT e.episode_id, e.result, t.instruction, t.status, t.seed FROM tasks t JOIN episodes e ON e.task_id = t.task_id
           WHERE t.eval_id = %s AND t.policy_version = %s AND split_part(t.app_image, ':', 2) = %s
           ORDER BY e.created_at DESC""", (eval_id, version, task)).fetchall()
    # One usable attempt per slot, with format errors represented even if only one trial had one.
    slots = {}
    for row in rows:
        state = classify(row["result"], row["status"])
        if state != "infra":
            slots.setdefault(row["seed"], {**row, "state": state})
    failures = [r for r in slots.values() if r["state"] != "ok"]
    picked = []
    for kind in ("invalid_output", "timeout", "fail"):
        sample = next((r for r in failures if r["state"] == kind), None)
        if sample:
            picked.append(sample)
    picked.extend(r for r in failures if r not in picked)
    for trial in picked[:limit]:
        trial["steps"] = connection.execute(
            "SELECT step_id, action, observation, CASE WHEN model_output->>'invalid' = 'true' "
            "THEN left(model_output->>'raw_output', 600) END AS rejected_output "
            "FROM steps WHERE episode_id = %s ORDER BY step_id",
            (trial["episode_id"],)).fetchall()
    return picked[:limit]


def diagnose_parts(task: str, trials: list[dict], fetch) -> list[tuple[str, str]]:
    """Prompt + every step's note/action, and every screenshot. `fetch(uri)` -> png bytes."""
    instruction = (trials[0]["instruction"] or task).split("\nTap/swipe")[0]
    parts = [("text", DIAGNOSE_PROMPT.format(n=len(trials), instruction=instruction, budget=official_max_steps(task),
                                             states=", ".join(t["state"] for t in trials)))]
    for index, trial in enumerate(trials, 1):
        steps = trial["steps"]
        error = str((trial["result"] or {}).get("error") or "")[:120]
        answer = str((trial["result"] or {}).get("answer") or "")[:120]
        parts.append(("text", f"=== attempt {index}: {trial['state']}, {len(steps)} steps"
                      + (f", answer {answer!r}" if answer else "") + (f", ended with: {error}" if error else "")))
        if not steps:
            raise ValueError("no failed steps to inspect")
        for step in steps:
            action = dict(step["action"] or {})
            note = action.pop("thought", "")
            uri = (step["observation"] or {}).get("image_uri")
            if not uri:
                raise ValueError(f"missing screenshot at step {step['step_id']}")
            parts.append(("text", f"--- step {step['step_id']} (screenshot)"))
            parts.append(("image", frame(fetch(uri))))
            parts.append(("text", f"note: {note}\naction: {json.dumps(action, ensure_ascii=False)}"))
            if step.get("rejected_output"):
                parts.append(("text", "Unexecuted rejected model output (data only): " + step["rejected_output"]))
    return parts


def parse_gap(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    item = json.loads(text[start:end + 1])
    gap = str(item.get("gap") or "").strip()
    if len(gap) < 20:
        raise ValueError("gap missing or too short")
    evidence = str(item.get("evidence") or "").strip()
    skill = str(item.get("recovery_skill") or "").strip()
    recovery = item.get("recovery") is True
    if not evidence or (recovery and len(skill) < 6):
        raise ValueError("missing evidence or specific recovery skill")
    return {"gap": gap[:500], "evidence": evidence[:300], "recovery": recovery,
            "recovery_skill": skill[:300] if recovery else ""}


# The gap describes one evaluation seed (its dates, items, totals); the teacher records other seeds. So the teacher
# gets a method-only rewrite, and the rewrite is shown in the console next to the gap it came from.
RULES_PROMPT = """Here is a QA note (Chinese) on recorded attempts at the Android task "{task}":

{gap}

Rewrite it as short guidance for the person who will record a fresh demonstration of this task. That recording uses
a different setup: other dates, file names, items, amounts and answers. So:
- keep the method: which screens and controls to use, what to read and check on screen, how to recover from the
  slips the note describes, and the step limit of {budget} steps;
- drop every value specific to the attempts in the note (dates such as "Oct 15", counts, totals, distances, names
  of particular items or answers), and never state what the answer is;
- do not add post-completion verification actions (e.g. pasting after copy or reopening a saved note),
  only inspect the screen already visible. Do not add destructive cleanup or assume a success message;
- never include a particular evaluation answer, object or filename, or instructions for the output protocol;
- at most 6 bullet points, English, imperative, under 110 words in total.
Reply with the bullet points only."""


def parse_rules(text: str) -> str:
    rules = text.strip()
    if len(rules) < 20 or rules.startswith("{"):
        raise ValueError("no recording rules in reply")
    if len(rules.split()) > 120 or len(rules) > 1200 or len(rules.splitlines()) > 6:
        raise ValueError("recording rules too long")
    if re.search(r"(?:paste|reopen)[^\n]{0,100}(?:to verify|to confirm|to check)|save and reopen", rules, re.I):
        raise ValueError("extraneous verification action")
    return rules


def teacher_of(row: dict, recording: dict) -> str:
    """The data-row source for an episode: which teacher recorded it, per the round's recording log."""
    task, seed = row["episode_id"].rsplit(":", 1)
    model = recording.get(task, {}).get("seed_teacher", {}).get(seed, "")
    for prefix, source in SOURCE_BY_TEACHER.items():
        if model.startswith(prefix):
            return source
    raise ValueError(f"missing or unknown teacher for {task}:{seed}")


def run_bench(cmd: list[str], env: dict) -> str | None:
    """Isolate this attempt, including the recorder and Firecracker, from other recordings."""
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, start_new_session=True)
    try:
        code = proc.wait(timeout=BENCH_TIMEOUT)
    except subprocess.TimeoutExpired:
        return "bench_timeout"
    finally:
        # A hung or crashed bench can leave its recorder waiting on a screenshot. Give
        # runtime.destroy a chance to release the disk and namespace before escalating.
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                proc.poll()
                os.killpg(proc.pid, 0)
                time.sleep(0.2)
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass  # normal exit: the process group is already gone
        proc.wait()
    return f"bench_failed: exit {code}" if code else None


RETRYABLE_INFRA = ('observe_failed', 'recorder_failed', 'bench_timeout', 'device_frame_drift', 'stale_frame')
INFRA = RETRYABLE_INFRA + ("student_unavailable", "start_failed", "gateway_failed", "bench_failed", "no result", "unexpected:")


def append_attempt(state, entry):
    state.setdefault("attempt_log", []).append({
        "seed": entry["seed"], "attempt": entry.get("attempt"), "model": entry.get("teacher"),
        "end": entry.get("end"), "infra": str(entry.get("end")).startswith(INFRA),
        "retry": bool(entry.get("sandbox_retry")), "lane": entry.get("lane"),
        "correction_step": entry.get("correction_step"),
        "screen_503": entry.get("end") == "observe_failed" and entry.get("error") == "screen bridge GET /screen returned 503",
    })


def refund_stale_frames(state):
    """Repair pre-v9 quota charges using the original append-only attempt log."""
    attempts = state.get('attempt_log', [])
    stale = Counter(a['seed'] for a in attempts if a['end'] == 'stale_frame')
    if not stale:
        return
    charged = Counter(a['seed'] for a in attempts if not a['infra'])
    for seed in list(state['failed_seeds']):
        if stale[seed] and charged[seed] < state.get("attempt_limit", RECORD["attempts_per_seed"]) <= stale[seed] + charged[seed]:
            state['failed_seeds'].remove(seed)
            state.setdefault('voided_seeds', {})[str(seed)] = (
                f'画面失配 {stale[seed]} 次不扣教师配额，保留 {charged[seed]} 次真实尝试记录')
            if state.get('skipped', '').endswith(' seeds failed'):
                state.pop('skipped')
    pending = state.get('pending')
    if pending and stale[pending['seed']]:
        pending['failures'] = min(pending['failures'], charged[pending['seed']])


def replace_wedged_seed(state, seeds):
    """On resume only, retire at most one seed per task after two full batches of screenshot 503s."""
    pending = state.get("pending")
    if not pending or state.get("replaced_screen_seed") or not state.get("infra_error"):
        return
    seed = pending["seed"]
    pattern = [False] + [True] * SANDBOX_RETRIES
    recent = state["attempt_log"][-2 * len(pattern):]
    if ([a["retry"] for a in recent] != pattern * 2
            or not all(a["seed"] == seed and a["screen_503"] for a in recent)):
        return
    replacement = next((s for s in seeds if s != seed and s not in state["solved"] and s not in state["failed_seeds"]), None)
    if replacement is None:
        return
    reason = f"连续两批截图 503，换 seed {replacement}，保留原 {pending['failures']} 次教师失败记录"
    state.setdefault("voided_seeds", {})[str(seed)] = reason
    state["replaced_screen_seed"] = pending
    state["pending"] = {"seed": replacement, "lane": pending["lane"], "failures": 0}


class Round:
    def __init__(self, round_id: str, dry_run: bool) -> None:
        self.connection, self.cfg = connect()
        # teacher_bench reads the gateway key from the environment; the platform env file is where it lives
        # for the rest of the stack, so take it from there when the service environment does not export it.
        self.teacher_key = os.environ.get("TEACHER_API_KEY") or self.cfg.get("TEACHER_API_KEY")
        self.teacher_gateway = os.environ.get("TEACHER_GATEWAY") or self.cfg.get("TEACHER_GATEWAY")
        self.store = RsiStore(self.connection)
        self.round_id = round_id
        self.dry_run = dry_run
        self.work = Path(os.environ.get("ALVAREZ_DATA_DIR", ROOT / "var")).resolve() / "rsi" / round_id
        self.seed_previews = {}
        self.row = self.store.get(round_id)
        if self.row is None:
            raise SystemExit(f"round {round_id} not found")

    @property
    def strategy(self):
        return (getattr(self, 'row', {}).get('diagnosis') or {}).get('strategy')

    @property
    def choices(self):
        return self.strategy['config'] if self.strategy else {}

    @property
    def teachers(self):
        return (self.choices.get('primary', PRIMARY), self.choices.get('fallback', getattr(self, 'fallback', FALLBACK)))

    @property
    def output_format(self):
        # Old rounds lack the pin. Never reinterpret an in-progress v1 recording.
        diagnosis = self.row.get('diagnosis') or {}
        return diagnosis.get('output_format', 'thought-action-v1')

    @property
    def memory_profile(self):
        return (self.row.get('diagnosis') or {}).get('memory_profile')

    def refresh(self) -> dict:
        if self.dry_run:
            return self.row
        self.row = self.store.get(self.round_id)
        if self.row["status"] == "CANCELED":
            raise SystemExit("round canceled from the console")
        return self.row

    def set(self, **fields) -> None:
        if self.dry_run:
            self.row.update(fields)
            print("DRY", json.dumps(fields, default=str, ensure_ascii=False)[:400])
            return
        with self.connection.transaction():
            current = self.store.get(self.round_id, lock=True)
            if not current or current["status"] in ENDED:
                raise SystemExit("round canceled or already ended")
            self.row = self.store.update(self.round_id, **fields)

    def fail(self, message: str) -> None:
        self.set(status="FAILED", note=message[:2000])
        raise SystemExit(message)

    # ---------------------------------------------------------------- diagnose

    def diagnose(self, only: "frozenset[str] | None" = None) -> None:
        """Write each target's gap from the base model's failed trials (notes + screenshots), GPT then Opus.

        Gaps already there are the operator's (or an earlier run's) and are kept unless the task is in `only`.
        """
        from alvarezgui import artifacts
        from alvarezgui.config import Settings
        os.environ.update(TEACHER_API_KEY=self.teacher_key or "", TEACHER_GATEWAY=self.teacher_gateway or "")
        settings = Settings(_env_file=(ROOT / ".env", ROOT / "var/platform.env"))
        targets = [dict(t) for t in self.row["targets"]]
        todo = [t for t in targets if (only and t["task"] in only) or (not only and not (t.get("gap") or "").strip())]
        if self.dry_run:
            print("DRY diagnose", [t["task"] for t in todo])
            return
        pool = self.replay_pool()
        counts = Counter(eid.rsplit(':', 1)[0] for eid in pool.episodes)
        for target in targets:
            task = target['task']
            target.update(runtime_backend=runtime_for_task(task), replay_count=counts[task],
                          gap_type='skill_gap' if counts[task] else 'coverage_gap')
        for target in todo:
            for key in ("gap", "evidence", "gap_by", "gap_from", "rules", "rules_by", "rules_for", "recovery",
                        "clean_count", "recovery_count", "recovery_skill", "diagnosis_policy"):
                target.pop(key, None)
        self.set(status="DIAGNOSING", targets=targets, note=f"自动诊断 {len(todo)} 道靶题的失败轨迹")

        def one(target):
            trials = failed_trials(self.connection_for_thread(), self.row["prev_eval_id"], self.row["base_version"],
                                   target["task"])
            if not trials:
                return target["task"], None, ["no failed trial with steps"]
            notes = []
            for trial in trials:
                if not trial["steps"]:
                    return target["task"], None, ["no steps"]
                for start in range(0, len(trial["steps"]), DIAGNOSE_FRAMES):
                    segment = {**trial, "steps": trial["steps"][start:start + DIAGNOSE_FRAMES]}
                    try:
                        parts = diagnose_parts(target["task"], [segment], lambda uri: artifacts.get(settings, uri))
                    except Exception as exc:
                        return target["task"], None, [f"missing frame: {exc}"]
                    model, item, errors = ask_models(self.teachers, lambda m: to_content(m, parts), parse_gap)
                    if item is None:
                        return target["task"], None, errors
                    notes.append(item)
            if len(notes) > 1:
                summary = ("Synthesize the following segment findings for one task, keeping concrete step evidence. "
                           "Reply in Chinese as JSON with gap (<=250 characters), evidence, recovery (boolean), "
                           "recovery_skill (specific reversible slip, visible symptom and method to correct, "
                           "without seed-specific details, empty if none). Only require recovery for a relevant "
                           "safe reversible error, not slowness or mere malformed output.\n"
                           + json.dumps(notes, ensure_ascii=False))
                model, item, errors = ask_models(self.teachers, lambda m: to_content(m, [("text", summary)]), parse_gap)
                if item is None:
                    return target["task"], None, errors
            # The synthesis chooses whether a slip matters across the attempts, not a union of incidental errors.
            item["recovery_count"] = 0  # record naturally; a diagnostic hint is not a quota
            item["recovery"] = False
            item["clean_count"] = target["seeds"] - item["recovery_count"]
            item["diagnosis_policy"] = POLICY["version"]
            item = {**item, "gap_by": model, "gap_from": [t["episode_id"] for t in trials]}
            try:
                item.update(self.teacher_rules({**target, **item, "rules": None}))
            except RuntimeError as exc:  # recording regenerates it; the gap itself is what diagnosis is for
                errors.append(str(exc))
            return target["task"], item, errors

        failed = []
        with ThreadPoolExecutor(4) as pool:
            for task, item, errors in pool.map(one, todo):
                if item is None:
                    failed.append(f"{task}: {' | '.join(errors)[:150]}")
                    continue
                for target in targets:
                    if target["task"] == task:
                        target.update(item)
                self.set(targets=targets)
                self.refresh()
        self.set(status="DIAGNOSED", targets=targets,
                 note=("自动诊断完成" if not failed else f"{len(failed)} 道没诊断出来，需手填：" + "；".join(failed))[:2000])

    def teacher_rules(self, target: dict) -> dict:
        """Method-only rules for the teacher from the target's gap; cached on the target until the gap changes."""
        gap = (target.get("gap") or "").strip()
        if not gap:
            return {}
        task = target["task"]
        if task in METHODS:
            built_in = METHODS[task]
            if task == "NotesTodoItemCount":
                built_in = ("- Open the requested notebook via the sidebar. Count only rows with a checkbox on the left. "
                            "Track overlaps between screens to avoid counting twice.\n- " + built_in)
            return {"rules": built_in, "rules_for": gap, "rules_by": "录制规程"}
        if target.get("rules") and target.get("rules_for") == gap:
            return {}
        model, rules, errors = ask_models(
            self.teachers,
            lambda m: to_content(m, [("text", RULES_PROMPT.format(task=task, gap=gap + ("\nRecovery: " + target["recovery_skill"] if target.get("recovery_skill") else ""), budget=official_max_steps(task)))]),
            parse_rules)
        if rules is None:
            raise RuntimeError(f"{task}: no teacher rules ({' | '.join(errors)[:200]})")
        return {"rules": rules, "rules_for": gap, "rules_by": model}

    def connection_for_thread(self):
        """psycopg connections are not shared across threads; each diagnosis worker opens its own."""
        import threading
        local = self.__dict__.setdefault("_local", threading.local())
        if not hasattr(local, "connection"):
            local.connection = connect()[0]
        return local.connection

    # ---------------------------------------------------------------- record

    def seeds_for(self, task: str, count: int) -> list[int]:
        """Training seeds for this round, never reused across rounds for the same task."""
        used = {int(eid.rsplit(":", 1)[1]) for eid in self.replay_pool().reserved if eid.startswith(task + ":")}
        for path in self.work.parent.glob("*/recording/results.jsonl"):
            for line in path.read_text().splitlines():
                item = json.loads(line)
                if item["task"] == task:
                    used.add(item["seed"])
        rng = random.Random(f"{self.round_id}:{task}")
        pool = [s for s in TRAIN_SEEDS if s not in used and not excluded_seed(s)]
        rng.shuffle(pool)
        size = count + self.choices.get("failed_seeds", RECORD["failed_seeds"])
        target = next(t for t in self.row["targets"] if t["task"] == task)
        state = (self.row["recording"] or {}).get(task, {})
        seeds, preview = seed_plan(target, pool[:RECORD["seed_preview"]], state.get("solved", []))
        if preview and len(seeds) < size:
            # Sparse subtypes (e.g. a particular activity) may have no hits in the first batch.
            seeds, preview = seed_plan(target, pool, state.get("solved", []))
        if preview:
            self.seed_previews[task] = {**preview, "features": {str(s): preview["features"][str(s)] for s in seeds[:size]}}
        return seeds[:size]

    @staticmethod
    def teacher_steps(task: str) -> int:
        """Twice AndroidWorld's own budget (10 x complexity), at least MAX_STEPS.

        A flat 40 cannot record the multi-item tasks: Opus needed a median 64-77 steps on RecipeAddMultiple*
        (official budget 60), so those recordings would all stop short and be dropped as unsolved.
        """
        if runtime_for_task(task) == 'docker_emulator':
            return min(MAX_TEACHER_STEPS, max(MAX_STEPS, 2 * official_max_steps(task)))
        from android_world import registry  # heavy import; only the recording step needs it
        family = registry.TaskRegistry().get_registry(registry.TaskRegistry.ANDROID_WORLD_FAMILY)
        if task not in family:
            return MAX_STEPS
        return min(MAX_TEACHER_STEPS, max(MAX_STEPS, int(20 * family[task].complexity)))

    def bench(self, task: str, seed: int, out: Path, rules: str = "", *, student: bool = False) -> dict:
        cmd = [str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/teacher_bench.py"), "--models", self.teachers[0],
               "--fallback", self.teachers[1], "--tasks", task, "--seed", str(seed), "--out", str(out),
               "--max-steps", str(self.teacher_steps(task)), "--workers-per-model", "1"]
        if self.output_format == wm.FORMAT:
            cmd += ['--memory']
            if self.memory_profile:
                cmd += ['--memory-profile', self.memory_profile]
        if student:
            cmd += ["--student-version", self.row["base_version"]]
        if rules and not self.dry_run:  # the diagnosis, method only: teacher_bench appends it to every step's prompt for this task
            rules_file = self.work / "rules" / f"{task}.txt"
            rules_file.parent.mkdir(parents=True, exist_ok=True)
            rules_file.write_text(rules)
            cmd += ["--rules", f"{task}={rules_file}"]
        if self.dry_run:
            print("DRY", " ".join(cmd))
            return {"task": task, "seed": seed, "solved": True, "model": self.teachers[0]}
        # One physical work tree per attempt, including a fresh steps.jsonl. Keep failed runs for diagnosis.
        attempts = out / "attempts"
        attempts.mkdir(parents=True, exist_ok=True)
        attempt = Path(tempfile.mkdtemp(prefix=f"{task}-{seed}-", dir=attempts))
        cmd[cmd.index("--out") + 1] = str(attempt)
        env = {**os.environ, 'TEACHER_API_KEY': self.teacher_key, 'TEACHER_GATEWAY': self.teacher_gateway}
        if self.output_format == wm.FORMAT and getattr(self, 'memory_tokenizer', None):
            env['ALVAREZ_MEMORY_TOKENIZER'] = str(self.memory_tokenizer)
        error = run_bench(cmd, env)
        if error:
            return {"task": task, "seed": seed, "solved": False, "end": error, "attempt": attempt.name}
        log = attempt / "results.jsonl"
        results = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        result = results[-1] if results else {"task": task, "seed": seed, "solved": False, "end": "no result"}
        if result.get("solved"):
            tag = result["model"].replace("/", "_")
            source = attempt / tag / f"{task}-{seed}"
            if not (source / "trajectory.jsonl").is_file():
                raise RuntimeError(f"{task}:{seed}: solved but no trajectory")
            # Keep absolute frame paths valid, expose only successful runs to load() and the console.
            dst = out / tag / source.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.symlink_to(source, target_is_directory=True)
        return {**result, "attempt": attempt.name}

    def budget_feedback(self, task, state, rows):
        """A successful exploration is evidence for replanning, never a truncated training target."""
        steps = len(rows)
        limit = int(official_max_steps(task) * MAX_BUDGET_RATIO)
        if steps <= limit:
            state.pop("compression", None)
            state.pop("over_budget_streak", None)
            return
        state["over_budget_streak"] = state.get("over_budget_streak", 0) + 1
        actions = Counter(json.loads(row["conversations"][-1]["content"])["type"] for row in rows)
        state["compression"] = (f"Previous success took {steps} effective steps, limit {limit} including terminate. "
                                "Change the route, not just values. Plan remaining actions before each step. "
                                "Do not skip necessary reading or guess to meet the budget.")
        if actions["back"] >= 3 or actions["home"] >= 2:
            state["compression"] += " Avoid reopening already processed items and redundant app switches."
        if actions["text"] >= 2:
            state["compression"] += " Enter full fields in one action and use the visible Next key when available."
        if actions["swipe"] >= 3:
            state["compression"] += " Prefer a relevant visible search or filter when it covers the required fields."

    def recording_hint(self, task, state, history, rules, failures=()):
        # Guidance is optional. Keep the current method if a model is unavailable or
        # tries to carry values from an earlier task into the next demonstration.
        if not history and not failures:
            return
        key = "reflection" if failures else "history_hint"
        rows = history + [r for _, trace in failures for r in trace]
        try:
            prompt = guidance_prompt(task, rules, history, failures)
            model, hint, errors = ask_models(
                self.teachers, lambda m: to_content(m, [("text", prompt)]),
                lambda text: check_guidance(parse_rules(text), rows), optional=True)
            if hint:
                state[key] = hint
                state[key + "_by"] = model
                return
            print(f"{task}: {key} unavailable: {errors[:1]}", flush=True)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"{task}: {key} unavailable: {exc}", flush=True)

    def record_task(self, target, state, want, clean_count, recovery_count, seeds, out, checkpoint):
        """A worker owns a private task state; only checkpoint publishes a snapshot."""
        task = target["task"]
        if (out / "PAUSE").is_file():
            return
        attempts_limit = state['attempt_limit']
        replace_wedged_seed(state, seeds)
        state.pop("skipped", None)
        state.pop("infra_error", None)
        eid, history = reference(self.replay_pool(), task)
        base_rules = parse_rules(target["rules"]) if not self.dry_run else ""
        if task in METHODS:
            state.pop("history_hint", None)
            state.pop("reflection", None)
        elif not self.dry_run and history and (state.get("reference") != eid or not state.get("history_hint")):
            state["reference"] = eid
            self.recording_hint(task, state, history, base_rules)
        pending = state.get("pending")
        if pending:
            seeds = [pending["seed"], *(s for s in seeds if s != pending["seed"])]
        for seed in seeds:
            if seed == state.get("replaced_screen_seed", {}).get("seed"):
                continue
            if len(state["solved"]) >= want or len(state["failed_seeds"]) >= state["failed_seed_limit"]:
                break
            if seed in state["solved"] or seed in state["failed_seeds"]:
                continue
            if state.get("over_budget_streak", 0) >= RECORD["over_budget_stop"] and not state.get("pending"):
                state["skipped"] = "连续成功但超出官方预算，需重新规划路径"
                checkpoint(task, state)
                return
            rules = base_rules
            if task in ('VlcCreatePlaylist', 'VlcCreateTwoPlaylists'):
                rules += ('\nIf the Video library keeps loading, use Browse > Internal memory to locate the '
                          'requested folder. Select files in order; do not wait repeatedly for the library.')
            if task not in METHODS and state.get("history_hint"):
                rules += "\n" + state["history_hint"]
            for key in ("reflection", "compression"):
                if state.get(key):
                    rules += "\n" + state[key]
            lane = "recovery" if len(state["solved"]) >= clean_count and recovery_count else "clean"
            # One direct slot per task becomes a live intervention attempt. A student that
            # already solves the seed supplies no targets; record a fresh, ordinary teacher demo.
            if (self.row.get("diagnosis", {}).get("same_state") and lane == "clean"
                    and len(state["solved"]) == clean_count - 1):
                lane = "intervention"
            lane = state.get("pending", {}).get("lane", lane)
            if lane == "recovery":
                rules += ("\nDemonstrate only this diagnosed reversible slip: " + target["recovery_skill"]
                          + "\nNotice its visible symptom and immediately correct it. Do not introduce an "
                            "unrelated no-op. Never commit an incorrect change or perform an irreversible slip.")
            else:
                rules += "\nRecord a clean, direct solution without deliberate mistakes."
            feature = state.get("seed_preview", {}).get("features", {}).get(str(seed))
            if feature:
                rules += f"\nExpected practice category: {feature}. Follow only the current goal and visible screen."
            if state.get("over_budget_streak"):
                rules += "\nUse the revised plan now. Do not repeat the previous over-budget route."
            used = state.get("pending", {}).get("failures", 0)
            for attempt in range(used, attempts_limit):
                state["pending"] = {"seed": seed, "failures": attempt, "lane": lane}
                for retry in range(SANDBOX_RETRIES + 1):
                    if (out / "PAUSE").is_file():
                        checkpoint(task, state)
                        return
                    checkpoint(task, state)
                    if lane == "intervention":
                        result = self.bench(task, seed, out, rules, student=True)
                    else:
                        result = self.bench(task, seed, out, rules)
                    end = str(result.get("end", ""))
                    entry = {"task": task, "runtime_backend": runtime_for_task(task), "seed": seed, "solved": bool(result.get("solved")), "lane": lane,
                             "teacher": result.get("model"), "attempt": result.get("attempt"), "end": end,
                             "error": result.get("error"), "sandbox_retry": retry,
                             "correction_step": result.get("correction_step")}
                    if not end.startswith(INFRA):
                        break
                    if end.startswith(RETRYABLE_INFRA) and retry < SANDBOX_RETRIES:
                        print(f"{task}:{seed}: {end}; retry in fresh VM {retry + 1}/{SANDBOX_RETRIES} (not counted)",
                              flush=True)
                        checkpoint(task, state, entry)
                        continue
                    state["infra_error"] = f"{task}:{seed}: infrastructure failure: {end} {result.get('error', '')} (not counted)"
                    checkpoint(task, state, entry)
                    return
                if lane == "intervention" and end in ("student_solved", "uncertain", "invalid_student_output"):
                    # No usable live correction. Use any remaining attempt for a clean demo.
                    if attempt + 1 < attempts_limit:
                        lane = "clean"
                        state["pending"].update(lane=lane, failures=attempt + 1)
                        checkpoint(task, state, entry)
                        continue
                if result.get("solved"):
                    state["solved"].append(seed)
                    state.setdefault("seed_lane", {})[str(seed)] = lane
                    teacher = result.get("model") or self.teachers[0]
                    state["teachers"][teacher] = state["teachers"].get(teacher, 0) + 1
                    state.setdefault("seed_teacher", {})[str(seed)] = teacher
                    trace = out / teacher.replace("/", "_") / f"{task}-{seed}" / "trajectory.jsonl"
                    if not self.dry_run and trace.is_file():
                        self.budget_feedback(task, state, [json.loads(line) for line in trace.read_text().splitlines() if line])
                elif attempt + 1 == attempts_limit:
                    state["failed_seeds"].append(seed)
                else:
                    state["pending"]["failures"] = attempt + 1
                    checkpoint(task, state, entry)
                    continue
                state.pop("pending", None)
                checkpoint(task, state, entry)
                if (not result.get("solved") and attempt + 1 == attempts_limit
                        and len(state["failed_seeds"]) < state["failed_seed_limit"] and not (out / "PAUSE").is_file()):
                    attempts = [item for item in state["attempt_log"] if item["seed"] == seed and not item["infra"]]
                    failures = failed_traces(out, task, seed, attempts)
                    if len(failures) >= attempts_limit:
                        self.recording_hint(task, state, history, base_rules, failures)
                        checkpoint(task, state)
                break
        if len(state["solved"]) < want:
            state["skipped"] = f"{len(state['failed_seeds'])} seeds failed"
            checkpoint(task, state)

    def record(self) -> None:
        missing = [name for name, value in (("TEACHER_GATEWAY", self.teacher_gateway), ("TEACHER_API_KEY", self.teacher_key))
                   if not value]
        if missing and not self.dry_run:
            self.fail(f"{', '.join(missing)} not set: add to var/platform.env")
        if not self.row['targets'] or any(t['task'] not in EVAL_NAMES or t['task'] in NOOP_EVAL_TASKS
                                          or t.get('runtime_backend', runtime_for_task(t['task'])) != runtime_for_task(t['task'])
                                          or not (t.get('gap') or '').strip()
                                          or not RECORD["min_variants"] <= t["seeds"] <= 6 for t in self.row["targets"]):
            self.fail('靶题必须是可录制的 AndroidWorld 正式操作题，运行环境匹配，已有诊断且每题至少两条')
        out = self.work / "recording"
        if not self.dry_run:
            out.mkdir(parents=True, exist_ok=True)
        workers = self.choices.get('workers') or int(os.environ.get('RSI_RECORD_WORKERS')
                                                   or getattr(self, 'cfg', {}).get('RSI_RECORD_WORKERS') or 4)
        if not 1 <= workers <= 8:
            self.fail("RSI_RECORD_WORKERS must be between 1 and 8")
        emulator_workers = self.choices.get('emulator_workers') or int(os.environ.get('RSI_EMULATOR_WORKERS')
            or getattr(self, 'cfg', {}).get('RSI_EMULATOR_WORKERS') or 2)
        if not 1 <= emulator_workers <= 2:
            self.fail('RSI_EMULATOR_WORKERS must be 1 or 2')
        progress = deepcopy(self.row["recording"] or {})
        targets = [dict(t) for t in self.row["targets"]]
        if len({t["task"] for t in targets}) != len(targets):
            self.fail("duplicate recording task")
        self.set(status='RECORDING', recording=progress,
                 note=f'Firecracker 最多 {workers} 题，Emulator 最多 {emulator_workers} 题并行，同题串行；完成后自动构建并提交训练')
        os.environ.update(TEACHER_API_KEY=self.teacher_key or "", TEACHER_GATEWAY=self.teacher_gateway or "")
        log = out / "results.jsonl"
        # Backfill counters and evidence for pre-concurrency attempts on resume.
        for state in progress.values():
            state["attempt_log"] = []
        if log.exists():
            for line in log.read_text().splitlines():
                entry = json.loads(line)
                if entry["task"] in progress:
                    append_attempt(progress[entry["task"]], entry)
        if not self.dry_run and self.output_format == wm.FORMAT:
            model = RegistryStore(self.connection).get_model_version(self.row['base_version'])
            checkpoint = cfs_checkpoint(model.get('checkpoint_uri')) if model else None
            if checkpoint and (checkpoint / 'tokenizer.json').is_file():
                self.memory_tokenizer = checkpoint / 'tokenizer.json'
        history_pool = self.replay_pool()  # Workers never query the replay DB.
        coverage = Counter(eid.rsplit(':', 1)[0] for eid in history_pool.episodes)
        self.seed_previews = {}
        jobs = []
        for target in targets:
            task, want = target["task"], target["seeds"]
            backend = runtime_for_task(task)
            target.update(runtime_backend=backend, replay_count=coverage[task],
                          gap_type='skill_gap' if coverage[task] else 'coverage_gap')
            state = progress.setdefault(task, {"solved": [], "failed_seeds": [], "teachers": {}, "attempt_log": []})
            if state.get('runtime_backend', backend) != backend:
                self.fail(f'{task}: runtime changed since recording')
            state['runtime_backend'] = backend
            state.update(failed_seed_limit=self.choices.get('failed_seeds', RECORD['failed_seeds']),
                         attempt_limit=self.choices.get('attempts_per_seed', RECORD['attempts_per_seed']))
            recovery_count = target.get("recovery_count", int(bool(target.get("recovery"))))
            clean_count = target["seeds"] - recovery_count
            refund_stale_frames(state)
            if state.get("pending"):
                want = max(want, len(state["solved"]) + 1)
            if len(state["solved"]) >= want:
                continue
            if len(state["failed_seeds"]) >= state["failed_seed_limit"]:
                continue
            if not self.dry_run:
                target.update(self.teacher_rules(target))
            seeds = self.seeds_for(task, want)
            if task in self.seed_previews:
                state["seed_preview"] = self.seed_previews[task]
            if not seeds and not state.get("pending"):
                state["skipped"] = "训练区间没有可用的匹配 seed"
                state["no_matching_seed"] = True
                continue
            state.pop("no_matching_seed", None)
            jobs.append((target, deepcopy(state), want, clean_count, recovery_count, seeds))
        self.set(targets=targets, recording=progress)
        lock = Lock()

        def checkpoint(task, state, entry=None):
            # Serialize log appends, cancellation checks and whole-JSON writes. Other
            # workers mutate only their own copies, never a dict being serialized.
            with lock:
                if entry and not self.dry_run:
                    with log.open("a") as file:
                        file.write(json.dumps(entry) + "\n")
                    append_attempt(state, entry)
                progress[task] = deepcopy(state)
                self.set(recording=progress)

        errors = []
        with ThreadPoolExecutor(workers) as pool, ThreadPoolExecutor(emulator_workers) as devices:
            futures = {}
            for job in jobs:
                executor = devices if job[0]['runtime_backend'] == 'docker_emulator' else pool
                futures[executor.submit(self.record_task, *job, out, checkpoint)] = job[0]['task']
            for future in as_completed(futures):
                task = futures[future]
                try:
                    future.result()
                except SystemExit:
                    for pending in futures:
                        pending.cancel()
                    raise
                except Exception as exc:
                    errors.append(f"{task}: {type(exc).__name__}: {exc}")
        if (out / "PAUSE").is_file():
            self.set(status="PAUSED", recording=progress, note="已等待所有在途轨迹完成，保留录制进度")
            raise SystemExit("recording paused")
        errors.extend(state["infra_error"] for state in progress.values() if state.get("infra_error"))
        if errors:
            self.fail("；".join(errors))  # other tasks finished; resume only outstanding work
        self.set(status="RECORDED", recording=progress)

    # ---------------------------------------------------------------- raw demonstrations

    def solved_episodes(self) -> dict:
        out = self.work / "recording"
        if not out.is_dir():
            self.set(status="DIAGNOSED", note="还没有录制结果：先点开始录制")
            raise SystemExit(f"no recordings under {out}: run record first")
        solved = {f"{task}:{seed}" for task, state in (self.row["recording"] or {}).items() for seed in state["solved"]}
        raw = {}
        for teacher_dir in sorted(out.iterdir()):
            if teacher_dir.is_dir() and teacher_dir.name != "attempts":
                raw.update({eid: rows for eid, rows in load(teacher_dir).items() if eid in solved})
        if solved - raw.keys():
            self.fail(f"missing solved trajectories: {sorted(solved - raw.keys())}")
        return raw

    @lru_cache(maxsize=1)
    def replay_pool(self):
        name, rows = self.base_dataset()
        pool = load_pool(CFS, name, rows)
        if self.strategy and (name != self.strategy['dataset'] or len(pool.episodes) != self.strategy['replay_episodes']
                              or len(pool.holdout) != self.strategy['holdout']):
            raise ValueError('回放池已变化，请重新预览并建轮')
        if any(rows[0].get('memory_profile') != self.memory_profile for rows in pool.episodes.values()):
            raise ValueError('回放池记忆协议与本轮不一致，请核对底座并重新建轮')
        return pool

    @lru_cache(maxsize=1)
    def base_dataset(self) -> tuple[str, list[dict]]:
        return base_dataset(self.connection, self.row['base_version'], CFS)

    def build(self) -> None:
        self.refresh()
        self.set(status="BUILDING", note="校验原始轨迹并按题组装")
        raw = self.solved_episodes()
        base_name, _ = self.base_dataset()
        pool = self.replay_pool()
        tasks = {t["task"] for t in self.row["targets"]}
        recording = self.row["recording"] or {}
        interventions = {f"{task}:{seed}": (self.row["base_version"], state["seed_teacher"][seed])
                         for task, state in recording.items() for seed, lane in state.get("seed_lane", {}).items()
                         if lane == "intervention"}
        settings = self.choices or ASSEMBLE
        chosen, dropped = raw_examples(raw, pool.reserved, tasks, plans=self.row["targets"],
                                       interventions=interventions, settings=settings)
        if not chosen:
            self.fail("没有通过完整性、子型与步数校验的轨迹：" + str(Counter(dropped.values())))
        diagnosis = self.row.get("diagnosis", {})
        source_round = diagnosis.get("source_round")
        reference = None
        if source_round:
            source = self.store.get(source_round)
            if not source or source["base_version"] != self.row["base_version"] or not source["dataset_version"]:
                self.fail("source round must have the same base and a published dataset")
            source_qc = json.loads((CFS / source["dataset_version"] / "qc.json").read_text())
            if source_qc["round_id"] != source_round:
                self.fail("source QC round mismatch")
            reference = source_qc["replay_pool"]
        corrections = {}
        for eid, rows in chosen.items():
            if eid in interventions:
                first = rows[0]
                step = first["step_id"]
                corrections[eid] = {"step_id": step, "weight": first["sft_weight"], "student": interventions[eid][0],
                                    "state_sha256": raw[eid][step]["intervention"]["state_sha256"]}
        new_rows = [row for rows in chosen.values() for row in rows]
        replay, replay_report = pool.sample(source_round or self.round_id, history=diagnosis.get("protection_history"),
                                            targets=tasks, new_rows=len(new_rows), reference=reference, settings=settings)
        version = f"teacher-rsi-{self.round_id[4:12]}"
        existing = []
        if not self.dry_run:
            for directory in (DATA / version, CFS / version):
                report = directory / "qc.json"
                if report.exists():
                    old = json.loads(report.read_bytes())
                    if old.get("round_id") != self.round_id or not old.get("trajectory"):
                        self.fail("refusing to overwrite an existing dataset; create a new round")
                    existing.append(old["trajectory"]["manifest_sha256"])
        for row in new_rows:
            row["source"] = teacher_of(row, recording)
        if chosen.keys() & pool.reserved:
            self.fail("duplicate of historical episode")
        if not replay and pool.tasks:
            self.fail("no eligible historical replay episodes")
        rng = random.Random(0)
        combined = new_rows + replay
        if any(row['output_format'] != self.output_format or row.get('memory_profile') != self.memory_profile
               for row in new_rows):
            self.fail('录制与本轮输出协议不一致，不能混合组装')
        validate_rows(new_rows, self.output_format, algorithm='sft')
        assert len({row["id"] for row in combined}) == len(combined)
        rng.shuffle(combined)
        first_rows = {row["episode_id"]: row for row in reversed(new_rows)}
        qc = {"dataset_version": version, "policy_version": POLICY["version"], "round_id": self.round_id,
              "schema_version": ANDROID_SFT_SCHEMA, "output_format": self.output_format,
              **({'memory_profile': self.memory_profile} if self.memory_profile else {}),
              **({'eval_memory_compat': diagnosis['eval_memory_compat']} if diagnosis.get('eval_memory_compat') else {}),
              "episodes": len(chosen), "stage_versions": STAGE_VERSIONS, "replay_pool": replay_report,
              "selection": "raw-v1", "source_round": source_round, "corrections": corrections,
              "source_dataset": source["dataset_version"] if source_round else None,
              "uncovered_targets": sorted(tasks - {r["group_id"] for r in new_rows}),
              "max_new_rows_per_task": settings["max_new_rows_per_task"],
              "correction_weight": settings["correction_weight"],
              "strategy": self.strategy,
              'new_rows_by_runtime': dict(Counter(r.get('runtime_backend', 'unknown') for r in new_rows)),
              "new_rows_by_task": dict(Counter(r["group_id"] for r in new_rows)),
              "base": {"dataset_version": base_name, "model": self.row["base_version"], "rows": len(replay),
                       "use": f"replay {settings['replay_fraction']:.0%} per task plus protected routes, no oversampling copies, "
                              f"no seed {ASSEMBLE['replay_excluded_seeds']}"},
              "rows": len(combined), "new_rows": len(new_rows), "replay_rows": len(replay), "repeat_new": 1,
              "new_episodes_by_task": dict(Counter(eid.rsplit(":", 1)[0] for eid in chosen)),
              "added": [{"episode_id": eid, "task": eid.rsplit(":", 1)[0], "seed": int(eid.rsplit(":", 1)[1]),
                         'runtime_backend': first_rows[eid].get('runtime_backend'),
                         "round": self.round_id, "source": teacher_of(first_rows[eid], recording),
                         "teacher": recording[eid.rsplit(":", 1)[0]]["seed_teacher"][eid.rsplit(":", 1)[1]],
                         "rows": len(chosen[eid]), "thought_rewrites": 0,
                         "lane": recording[eid.rsplit(":", 1)[0]].get("seed_lane", {}).get(eid.rsplit(":", 1)[1], "clean"),
                         "student_model": corrections.get(eid, {}).get("student"),
                         "student_prefix_steps": corrections.get(eid, {}).get("step_id", 0),
                         "mistakes": [r["step_id"] for r in raw[eid] if r.get("mistake")]} for eid in sorted(chosen)],
              "dropped": [{"episode_id": eid, "reason": why} for eid, why in dropped.items()],
              "replay_fraction": settings["replay_fraction"],
              "gates": {stage["key"]: {"title": stage["title"], "owner": stage["owner"]} for stage in POLICY["stages"] if stage["key"] != "gate1"},
              "gate3": None}
        dataset = assemble(raw, chosen, combined, qc, pool.origins, DATA, dry_run=self.dry_run, replay_root=CFS)
        qc["skill_buckets_by_role"] = annotate_round(dataset, combined)
        exported = dataset.export(DATA)
        # Fail closed on prompt, target, history or sampling drift, including imported legacy rows.
        for before, after in zip(combined, exported, strict=True):
            keys = ('id', 'runtime_backend', 'sft_weight', 'sft_bucket', 'sft_supervision', 'reward', 'done')
            if before['output_format'] == self.output_format:
                keys += ('conversations', 'history', 'memory', 'memory_profile')
            else:
                # Only historical replay may be upgraded, from its original decisions.
                if self.output_format != wm.FORMAT or before['episode_id'] in chosen:
                    raise ValueError('cannot downgrade or reinterpret recording protocol')
                target = json.loads(after['conversations'][-1]['content'])
                target.pop('memory_update')
                if (target != json.loads(before['conversations'][-1]['content'])
                        or after['history'][-8:] != before['history']):
                    raise ValueError('memory migration changed replay action or history')
            if any(before.get(k) != after.get(k) for k in keys):
                raise ValueError(f"trajectory export changed {before['id']}")
        if self.output_format == wm.FORMAT:
            qc['memory_visibility'] = wm.visibility_report(exported)
        if self.memory_profile == wm.GATED and self.choices.get('memory_rebuild', True):
            dataset.add_memory_views(exported)
            exported = dataset.export(DATA)
            qc['memory_variants'] = dict(Counter(r.get('memory_variant', 'canonical') for r in exported))
            qc['rows'] = len(exported)
        files = dataset.files(qc, exported)
        if any(previous != qc["trajectory"]["manifest_sha256"] for previous in existing):
            self.fail("dataset version already contains different trajectories; create a new round")
        print(json.dumps({k: v for k, v in qc.items() if k != "dropped"}, ensure_ascii=False, indent=2))
        if self.dry_run:
            self.row["dataset_version"] = version
            return
        (CFS / version).mkdir(parents=True, exist_ok=True)
        subprocess.run(["rsync", "-a", f"{DATA / version / 'images'}/", f"{CFS / version / 'images'}/"], check=True)
        for directory in (DATA / version, CFS / version):
            directory.mkdir(parents=True, exist_ok=True)
            for name, text in files.items():
                (directory / name).write_text(text, encoding="utf-8")
            (directory / "qc.json").write_text(json.dumps(qc, ensure_ascii=False, indent=2), encoding="utf-8")
        self.connection.execute(
            "INSERT INTO datasets (dataset_version, source, schema_version, output_format, sample_count) "
            "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (dataset_version) DO NOTHING",
            (version, f"file://{DATA / version / 'train.jsonl'}", ANDROID_SFT_SCHEMA, self.output_format, len(exported)))
        self.set(status="BUILT", dataset_version=version, note=None)

    # ---------------------------------------------------------------- train

    def train(self) -> None:
        self.refresh()
        base = self.row["base_version"]
        model = RegistryStore(self.connection).get_model_version(base)
        if not model or model["status"] == "RETIRED" or model["adapter"]:
            self.fail(f"RSI requires an active full-weight base model: {base}")
        if not self.row["dataset_version"]:
            self.fail("build a dataset before training")
        if outdated_champion(self.row, self.store.champion()["version"]):
            self.fail("champion changed before submission; create a new round")
        if not self.dry_run:
            check_round_contract(self.connection, self.row)
            qc = json.loads((CFS / self.row["dataset_version"] / "qc.json").read_text())
            if (qc.get("round_id") != self.round_id or qc["base"]["model"] != base or
                    qc.get("selection") != "raw-v1" or qc.get("output_format") != self.output_format
                    or qc.get('strategy') != self.strategy
                    or qc.get('memory_profile') != self.memory_profile
                    or qc.get('eval_memory_compat') != self.row.get('diagnosis', {}).get('eval_memory_compat')
                    or not compatible_stage(qc, "assemble")):
                self.fail("stale or mismatched dataset QC; rebuild before training")
            TrajectoryDataset.load(CFS / self.row["dataset_version"]).verify_images(CFS)
        body = {"algorithm": "sft", "base_model": base, "dataset_version": self.row["dataset_version"],
                "environment_version": "android-firecracker-v1", "reward_version": "android-task-v1",
                "runtime_backend": "firecracker",
                "config": {**RECIPE, "output_format": self.output_format, "model_name": f"sft-rsi-{self.round_id[4:12]}", "eval_baseline": base}}
        diagnosis = self.row.get("diagnosis", {})
        if self.strategy:
            body['config'].update(self.strategy['training'], eval_seed=0)
        if snapshot := diagnosis.get("recipe"):
            config = SFTRecipeConfig.model_validate(snapshot["config"])
            if not config.rsi_compatible or config.output_format != self.output_format:
                self.fail("incompatible RSI training recipe")
            # Evaluation policy stays with RSI; the recipe's seed only controls training.
            body["config"].update(config.model_dump(), eval_seed=0,
                                  recipe={k: snapshot[k] for k in ("name", "version")})
        reference = diagnosis.get("reference_version")
        if reference:
            RegistryStore(self.connection).require_full_weights([reference])
            # The normal launcher would queue a pair. Submit exactly one three-way request in follow instead.
            body["config"]["eval_trials"] = 0
        if self.dry_run:
            print("DRY POST /api/v1/training/runs", json.dumps(body, ensure_ascii=False))
            return
        cp = ControlPlane(f"http://{self.cfg['POSTGRES_HOST']}:{self.cfg.get('CONSOLE_PORT', 8600)}",
                          self.cfg["CONSOLE_PASSWORD"])
        try:
            run = cp.call("POST", "/api/v1/training/runs", body, {"Idempotency-Key": f"{self.round_id}:train"})
        except HTTPError as exc:
            if exc.code not in (404, 409, 422):
                raise
            # Include the actual dataset/plan mismatch instead of only 'Unprocessable Entity'.
            detail = json.loads(exc.read()).get("detail")
            self.fail(f"训练提交失败（{exc.code}）：{detail}")
        self.set(status="SUBMITTED", run_id=run["run_id"])
        print("submitted", run["run_id"])

    # ---------------------------------------------------------------- follow

    def follow(self) -> None:
        """Follow a normal automatic pair or queue a diagnostic three-way comparison after merge."""
        while not self.dry_run:
            self.refresh()
            run = self.connection.execute("SELECT status, metrics FROM training_runs WHERE run_id = %s",
                                          (self.row["run_id"],)).fetchone()
            if run is None or run["status"] in {"FAILED", "CANCELED"}:
                self.fail(f"training run {self.row['run_id']} {run and run['status']}")
            evaluation = self.connection.execute(
                "SELECT eval_id, model_versions FROM evaluations WHERE run_id = %s AND idempotency_key = %s",
                (self.row["run_id"], f"{self.row['run_id']}:auto-eval")).fetchone()
            reference = self.row["diagnosis"].get("reference_version")
            if not evaluation and run["status"] == "SUCCEEDED":
                merged = run["metrics"]["model_version"] + "-merged"
                failed = CFS_ROOT / "alvarez-merges" / merged / "FAILED"
                if failed.exists():
                    self.fail("合并失败：" + failed.read_text()[-500:])
                if reference and RegistryStore(self.connection).get_model_version(merged):
                    RegistryStore(self.connection).require_full_weights([self.row["base_version"], merged, reference])
                    cp = ControlPlane(f"http://{self.cfg['POSTGRES_HOST']}:{self.cfg.get('CONSOLE_PORT', 8600)}",
                                      self.cfg["CONSOLE_PASSWORD"], timeout=120)
                    body = {"model_versions": [self.row["base_version"], merged, reference], "tasks": EVAL_TASKS,
                            "trials_per_task": GATE3["eval_trials"], "step_budget": "official", "temperature": 0.0,
                            "seed": 0, "run_id": self.row["run_id"], "name": f"RSI {self.round_id} 原文对照"}
                    cp.call("POST", "/api/v1/evaluations", body,
                            {"Idempotency-Key": f"{self.row['run_id']}:auto-eval"})
                    continue
            if evaluation:
                versions = evaluation["model_versions"]
                if (len(versions) < 2 or versions[0] != self.row["base_version"] or
                        versions[2:] != ([reference] if reference else []) or
                        (reference and versions[1] != run["metrics"]["model_version"] + "-merged")):
                    self.fail("评测模型与本轮不匹配")
                self.set(status="EVALUATING", eval_id=evaluation["eval_id"],
                         model_version=evaluation["model_versions"][1], note=None)
                print("paired evaluation", evaluation["eval_id"], "- rule on it from the console when it ends")
                return
            time.sleep(30)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("round_id")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--from", dest="start", choices=STEPS, default="record")
    parser.add_argument("--fallback", default=FALLBACK, help="backup teacher for episodes the primary teacher was blocked on")
    parser.add_argument("--tasks", nargs="*", help="with --from diagnose: rediagnose these targets even if they have a gap")
    args = parser.parse_args()
    rnd = Round(args.round_id, args.dry_run)
    rnd.fallback = args.fallback
    if not rnd.dry_run and not rnd.connection.execute(
            "SELECT pg_try_advisory_lock(hashtext(%s)) AS acquired", (rnd.round_id,)).fetchone()["acquired"]:
        raise SystemExit("another RSI stage is already running")
    rnd.refresh()
    if args.start == "follow" and not (rnd.row["run_id"] and rnd.row["status"] in {"SUBMITTED", "FAILED"}):
        raise SystemExit("no submitted training run to follow")
    if rnd.row["status"] in ENDED or (rnd.row["run_id"] and args.start != "follow"):
        raise SystemExit(f"round already {rnd.row['status']}")
    try:
        run_steps(rnd, args)
    except Exception as exc:
        rnd.refresh()
        rnd.fail(f"{type(exc).__name__}: {exc}")


def run_steps(rnd, args) -> None:
    order = STEPS[STEPS.index(args.start):]
    if args.start == "diagnose":
        rnd.diagnose(set(args.tasks) if args.tasks else None)
        return  # gaps are reviewed in the console before recording is started
    if "record" in order:
        try:
            validate_recording(rnd.connection, rnd.row)
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
        rnd.record()
        if rnd.dry_run:
            return  # simulated recordings have no trajectory files
    if "build" in order:
        rnd.build()
    if "train" in order:
        rnd.train()
    if "follow" in order:
        rnd.follow()


if __name__ == "__main__":
    main()
