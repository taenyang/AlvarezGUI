"""Run one RSI round end to end: record the diagnosed targets, gate them, build the continuation dataset,
train one epoch on the base model and queue the paired evaluation. The console creates the round
(POST /api/v1/rsi/rounds) and shows its progress; this script does the long-running work on this host.

    .venv/bin/python scripts/rsi_round.py rsi_<id>              # record -> review -> bounded refill -> spot check
    .venv/bin/python scripts/rsi_round.py rsi_<id> --dry-run    # print the plan, change nothing
    .venv/bin/python scripts/rsi_round.py rsi_<id> --from build # resume at a step (record|build|train)

Recipe: continue the champion's original LoRA + merger MLP, evaluate against its full weights, lr 2e-5,
1 epoch, accum 32, new rows x3, 20% per-task episode replay of the champion lineage without #rN copies or
seed 200 / 1500-1599 recovery windows. The base dataset is the one the base model was trained on.

Teacher: GPT-6.3 first (fastest and never filtered in the 12-16 bench); an episode it is blocked on is
re-recorded by the backup teacher (--fallback, default claude-opus-5-5). Seeds follow the teacher policy: a
seed that fails twice is replaced, a task is skipped only after three different seeds failed. Gate 1 (audit_teacher_episodes) runs on every episode; gate 2 (frame
review) follows recording automatically: each episode goes to the other vendor's model (Opus recordings to
GPT, GPT ones to Opus), which returns keep/fix/reject with thought rewrites and missed `mistakes`; the result is
var/rsi/<round>/gate2.json and the round stops at REVIEWED for the operator's spot check in the console.
"""
import argparse
import base64
import hashlib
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
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from dotenv import dotenv_values  # noqa: E402
from psycopg.rows import dict_row  # noqa: E402
import psycopg  # noqa: E402

from audit_teacher_episodes import POLICY, audit  # noqa: E402
from build_teacher_dataset import build, load, publish  # noqa: E402
from alvarezgui.node_agent.android_world_tasks import TRAIN_SEEDS, official_max_steps  # noqa: E402
from alvarezgui.policy_training import validate_rows  # noqa: E402
from alvarezgui.policy_output import THOUGHT_MAX_WORDS  # noqa: E402
from rsi_guidance import MARKOR_RULES, check_guidance, failed_traces, guidance_prompt, reference  # noqa: E402
from rsi_joint import joint_parts, parse_joint  # noqa: E402
from rsi_quality import eligible, post_audit, select_variants  # noqa: E402
from alvarezgui.registry import RegistryStore  # noqa: E402
from alvarezgui.rsi import (EVAL_NAMES, GATE3, RECORD, STAGE_VERSIONS, RsiStore, compatible_stage,  # noqa: E402
                            outdated_champion, spot_check_error, validate_recording)
from rsi_replay import budget_error as over_budget, excluded_seed, load_pool  # noqa: E402
from alvarezgui.h800_launcher import CFS_ROOT  # noqa: E402
from alvarezgui.training_agent import ControlPlane  # noqa: E402

DATA = Path("/home/alvarez-datasets")
CFS = CFS_ROOT / "alvarez-data"
PRIMARY = "gpt-6.3-astra"
FALLBACK = "claude-opus-5-5"
ASSEMBLE = next(stage["thresholds"] for stage in POLICY["stages"] if stage["key"] == "assemble")
REPEAT = ASSEMBLE["repeat_new"]
if not 1 <= REPEAT <= 3:
    raise ValueError("repeat_new must be between 1 and 3")
REPLAY_FRACTION = ASSEMBLE["replay_fraction"]
MAX_BUDGET_RATIO = ASSEMBLE["max_budget_ratio"]
MAX_MISTAKES = next(stage["thresholds"]["max_mistakes"] for stage in POLICY["stages"] if stage["key"] == "gate1")
SOURCE_BY_TEACHER = {"claude": "opus-teacher", "gpt": "gpt-teacher"}  # policy: one source per teacher
SEED_TRIES_PER_TASK = RECORD["failed_seeds"]  # distinct seeds before a task is skipped
ATTEMPTS_PER_SEED = RECORD["attempts_per_seed"]
SANDBOX_RETRIES = 2  # fresh VMs per teacher attempt, not new seeds or model failures
BENCH_TIMEOUT = 3 * 3600
MAX_STEPS = 40  # floor for the teacher's budget; long tasks get more (teacher_steps)
MAX_TEACHER_STEPS = 150
STEPS = ("diagnose", "record", "review", "build", "train")
ENDED = {"PROMOTED", "ROLLED_BACK", "CANCELED"}
RECIPE = {
    "finetuning_method": "lora", "train_merger_mlp": True, "output_format": "thought-action-v1",
    "learning_rate": ASSEMBLE["learning_rate"], "epochs": ASSEMBLE["epochs"], "gradient_accumulation": 32, "batch_size": 1,
    "cache_preprocessed": True, "gradient_checkpointing": True, "resume_every_updates": 10,
    "eval_set": "android_world-eval", "eval_trials": GATE3["eval_trials"], "temperature": 0.0, "seed": 0,
    "eval_step_budget": "official",  # AndroidWorld's per-task budget, int(10 * complexity)
}


def connect():
    cfg = {**dotenv_values(ROOT / ".env"), **dotenv_values(ROOT / "var/platform.env")}
    return psycopg.connect(host=cfg["POSTGRES_HOST"], port=cfg.get("POSTGRES_PORT", 15432),
                           user=cfg.get("POSTGRES_USER", "alvarez"), dbname=cfg.get("POSTGRES_DB", "alvarez"),
                           password=cfg["POSTGRES_PASSWORD"], row_factory=dict_row, autocommit=True), cfg


def raw_fingerprint(rows: list[dict]) -> str:
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode())
    for row in rows:
        digest.update(Path(row["image"]).read_bytes())
    return digest.hexdigest()


def apply_review(eid: str, rows: list[dict], review: dict) -> list[dict]:
    """Gate-2 edits: thought rewrites ({"step_id", "thought"}) and extra `mistakes` (step ids the recorder did not
    catch -- the API teacher only flags no-op steps). A marked step stays in history, the next step becomes its
    correction, exactly as a mistake sent while recording. Each edit must hit a real step (as v16)."""
    pending = {int(item["step_id"]): item["thought"] for item in review.get("rewrites", [])}
    if len(pending) != len(review.get("rewrites", [])) or any(not isinstance(v, str) or not v.strip() for v in pending.values()):
        raise SystemExit(f"{eid}: duplicate or empty rewrite")
    for step, thought in pending.items():  # the prompt promises <=N words; catch it here, not at training
        if len(thought.split()) > THOUGHT_MAX_WORDS:
            raise SystemExit(f"{eid}: rewrite on step {step} has {len(thought.split())} words > {THOUGHT_MAX_WORDS}")
    marks = {int(step) for step in review.get("mistakes", [])}
    ids = [row["step_id"] for row in rows]
    if marks - set(ids[:-1]):  # the last step has nothing after it to correct it
        raise SystemExit(f"{eid}: mistake mark hits no correctable step {sorted(marks - set(ids[:-1]))}")
    if marks & set(pending):
        raise SystemExit(f"{eid}: step both rewritten and marked mistake {sorted(marks & set(pending))}")
    out = []
    for row in rows:
        if row["step_id"] in pending:
            if row.get("mistake"):
                raise SystemExit(f"{eid}: rewrite on mistake step {row['step_id']}")
            row = {**row, "thought": pending.pop(row["step_id"])}
        if row["step_id"] in marks:
            row = {**row, "mistake": True}
        if out and out[-1]["step_id"] in marks:
            row = {**row, "corrects_step": out[-1]["step_id"]}
        out.append(row)
    if pending:
        raise SystemExit(f"{eid}: rewrite hits no step {sorted(pending)}")
    return out


# Never let a teacher grade its own recording: the other vendor reviews first. Opus blocks on some frames (refusal
# or a 200 with empty content), so the chain falls back to the other model from the recorder's vendor and only
# then to the recorder itself; every fallback is marked self_review in the console.
REVIEW_CHAIN = {
    "gpt-teacher": ("claude-opus-5-5", "gpt-6-astra", "gpt-6.3-astra"),
    "opus-teacher": ("gpt-6.3-astra", "gpt-6-astra", "claude-opus-5-5"),
}
MAX_REVIEW_FRAMES = 90  # one request; the gateway caps images per message near 100
GATE2_RULES = "\n".join(f"- {rule}" for stage in POLICY["stages"] if stage["key"] == "gate2" for rule in stage["rules"])
# Neutral QA wording on purpose: Opus refuses (stop_reason "refusal") when the same checks are framed as grading
# training data for a GUI agent, but answers this framing (checked 12-16 on a 9-step recording).
REVIEW_PROMPT = """Below is a recorded Android app session for the task: "{instruction}"
Each step shows the screenshot the operator saw, followed by the operator's note and the action taken on that screen.
The session reached the task's goal. Please QA it step by step.

House rules for these recordings (Chinese):
{rules}
{gate1}
For each step check:
1. The note describes only what that step's screenshot shows (not the previous screen; no values, dates or hints
   that are not on screen).
2. Slips the operator did not flag (opened the wrong page then went back, picked the wrong item then cancelled,
   typed wrongly then deleted, tapped something that did nothing): list their step_id in "mistakes"; the following
   step is then read as the correction. Never list the last step. At most {max_mistakes} slip per session in total,
   already-flagged ones included ({marked} flagged); more than that means reject.
3. Require the shortest direct solution except for the single marked recovery. Reject unnecessary verification
   actions such as pasting after a copy or reopening after saving just to check; checking the visible screen is OK.
Verdict: keep (all fine), fix (give "rewrites" with a corrected note for each bad step, and/or "mistakes"),
reject (cannot be repaired by rewriting notes or flagging a slip). Corrected notes: <=30 words, English, only what
the screenshot shows. A step cannot be both rewritten and flagged.
Reply with exactly one JSON object and nothing else:
{{"verdict":"keep|fix|reject","notes":"<=150 Chinese characters: why","rewrites":[{{"step_id":0,"thought":"..."}}],"mistakes":[0]}}"""


def frame(source: str | bytes) -> str:
    """Half-size JPEG: a 1080x2400 PNG per step would make a 70-step request tens of MB."""
    from PIL import Image
    image = Image.open(io.BytesIO(source) if isinstance(source, bytes) else source).convert("RGB")
    image.thumbnail((540, 1200))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=80)
    return base64.b64encode(buffer.getvalue()).decode()


def review_request(model: str, eid: str, rows: list[dict], gate1: dict) -> list:
    """The message content for one episode, in the shape the gateway expects for `model`."""
    instruction = rows[0].get("instruction") or eid
    if not rows[0].get("instruction"):
        convo = rows[0]["conversations"]
        convo = json.loads(convo) if isinstance(convo, str) and convo.startswith("[{\"") else convo
        if isinstance(convo, list):
            instruction = convo[-2]["content"].split("\n")[0]
    issues = [i for i in gate1.get("issues", []) if not i.startswith("reject")]
    head = REVIEW_PROMPT.format(instruction=instruction, rules=GATE2_RULES, max_mistakes=MAX_MISTAKES,
                                marked=sum(1 for row in rows if row.get("mistake")),
                                gate1=("An automatic check flagged: " + "; ".join(issues) + "\n") if issues else "")
    if eid.startswith("BrowserDraw:"):
        head += "\nSelecting a palette swatch does not repaint the screen. Judge its effect on the next stroke."
    parts = [("text", head)]
    for row in rows:
        act = row["conversations"][-1]["content"] if isinstance(row["conversations"], list) else ""
        parts.append(("text", f"--- step {row['step_id']}" + (" [flagged slip]" if row.get("mistake") else "")))
        parts.append(("image", frame(row["image"])))
        parts.append(("text", f"note: {row.get('thought', '')}\naction: {act}"))
    return to_content(model, parts)


def to_content(model: str, parts: list[tuple[str, str]]) -> list:
    """("text", str) / ("image", base64 jpeg) parts in the message shape the gateway expects for `model`."""
    if model.startswith("claude"):
        return [{"type": "text", "text": v} if k == "text" else
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": v}} for k, v in parts]
    return [{"type": "text", "text": v} if k == "text" else
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + v}} for k, v in parts]


def ask_models(models: tuple[str, ...], build, parse, *, blocked_only: bool = False, optional: bool = False) -> tuple[str | None, dict | None, list[str]]:
    """First model that answers parseably: (model, parsed, errors). `build(model)` -> content, `parse(text)` -> dict.

    Measured 12-16 on RecipeDeleteMultipleRecipesWithConstraint:1141: Opus refused 3/3 however the request was laid
    out (refusal is decided on content, so it is not retried); GPT hit content_filter 1/3 (retried).
    """
    import teacher_bench  # reads the gateway from the environment at import (Round sets it)
    options = {"timeout": 45, "attempts": 1} if optional else {}
    errors = []
    for model in models:
        blocked = False
        for _ in range(1 if optional else 3):
            try:
                content = build(model)
                if model.startswith("claude"):
                    d = teacher_bench._post("/v1/messages", {"model": model, "max_tokens": 8192,
                                            "messages": [{"role": "user", "content": content}]},
                                            {"anthropic-version": "2023-06-01"}, **options)
                    if d.get("stop_reason") == "refusal":
                        blocked = True
                        errors.append(f"{model}: refusal")
                        break
                    text = "".join(b.get("text", "") for b in d["content"] if b["type"] == "text")
                else:
                    d = teacher_bench._post("/v1/chat/completions", {"model": model, "max_tokens": 16384,
                                            "messages": [{"role": "user", "content": content}]}, **options)
                    if d["choices"][0].get("finish_reason") == "content_filter" or d["choices"][0]["message"].get("refusal"):
                        blocked = True
                        errors.append(f"{model}: content_filter")
                        continue
                    text = d["choices"][0]["message"]["content"] or ""
                if not text.strip():  # 200 with nothing in it: Opus does this instead of a refusal on some screens
                    blocked = True
                    errors.append(f"{model}: empty reply")
                    break
                return model, parse(text), errors
            except (ValueError, KeyError, TypeError, IndexError, AttributeError, RuntimeError) as exc:
                errors.append(f"{model}: {exc}"[:200])
                blocked = str(exc).startswith(("401", "403"))
        if blocked_only and not blocked:
            break
    return None, None, errors


def parse_review(eid: str, rows: list[dict], text: str) -> dict:
    """The reviewer's JSON, checked the way assembly will apply it; raises ValueError when it would not apply."""
    start, end = text.find("{"), text.rfind("}")
    item = json.loads(text[start:end + 1])
    verdict = item.get("verdict")
    if verdict not in ("keep", "fix", "reject"):
        raise ValueError(f"verdict {verdict!r}")
    if verdict == "reject":
        return {"verdict": verdict, "notes": str(item.get("notes", ""))[:300], "rewrites": [], "mistakes": []}
    item = {"verdict": verdict, "notes": str(item.get("notes", ""))[:300],
            "rewrites": [{"step_id": int(r["step_id"]), "thought": r["thought"]} for r in item.get("rewrites") or []],
            "mistakes": sorted({int(m) for m in item.get("mistakes") or []})}
    if verdict == "fix" and not (item["rewrites"] or item["mistakes"]):
        raise ValueError("fix without rewrites or mistakes")
    if verdict != "fix" and (item["rewrites"] or item["mistakes"]):
        item["verdict"] = "fix"  # edits were given: they are what the verdict means
    if item["verdict"] == "fix":
        try:
            apply_review(eid, rows, item)
        except SystemExit as exc:
            raise ValueError(str(exc)) from None
    return item


DIAGNOSE_FRAMES = 60  # split long attempts into contiguous requests, never sample away a screen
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


RETRYABLE_INFRA = ("observe_failed", "recorder_failed", "bench_timeout")
INFRA = RETRYABLE_INFRA + ("start_failed", "gateway_failed", "bench_failed", "no result", "unexpected:")


def append_attempt(state, entry):
    state.setdefault("attempt_log", []).append({
        "seed": entry["seed"], "attempt": entry.get("attempt"), "model": entry.get("teacher"),
        "end": entry.get("end"), "infra": str(entry.get("end")).startswith(INFRA),
        "retry": bool(entry.get("sandbox_retry")),
    })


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
        self.joint = {}
        self.row = self.store.get(round_id)
        if self.row is None:
            raise SystemExit(f"round {round_id} not found")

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
                    model, item, errors = ask_models((PRIMARY, FALLBACK), lambda m: to_content(m, parts), parse_gap)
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
                model, item, errors = ask_models((PRIMARY, FALLBACK), lambda m: to_content(m, [("text", summary)]), parse_gap)
                if item is None:
                    return target["task"], None, errors
            # The synthesis chooses whether a slip matters across the attempts, not a union of incidental errors.
            item["recovery_count"] = int(item["recovery"])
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
        if task == "MarkorMergeNotes":
            return {"rules": MARKOR_RULES, "rules_for": gap, "rules_by": "Markor 文件名与空行规程"}
        if target.get("rules") and target.get("rules_for") == gap:
            return {}
        model, rules, errors = ask_models(
            (PRIMARY, FALLBACK),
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
        used = {int(eid.rsplit(":", 1)[1]) for eid in self.replay_pool().sources if eid.startswith(task + ":")}
        for path in self.work.parent.glob("*/recording/results.jsonl"):
            for line in path.read_text().splitlines():
                item = json.loads(line)
                if item["task"] == task:
                    used.add(item["seed"])
        rng = random.Random(f"{self.round_id}:{task}")
        pool = [s for s in TRAIN_SEEDS if s not in used and not excluded_seed(s)]
        return rng.sample(pool, min(len(pool), count + SEED_TRIES_PER_TASK))

    @staticmethod
    def teacher_steps(task: str) -> int:
        """Twice AndroidWorld's own budget (10 x complexity), at least MAX_STEPS.

        A flat 40 cannot record the multi-item tasks: Opus needed a median 64-77 steps on RecipeAddMultiple*
        (official budget 60), so those recordings would all stop short and be dropped as unsolved.
        """
        from android_world import registry  # heavy import; only the recording step needs it
        family = registry.TaskRegistry().get_registry(registry.TaskRegistry.ANDROID_WORLD_FAMILY)
        if task not in family:
            return MAX_STEPS
        return min(MAX_TEACHER_STEPS, max(MAX_STEPS, int(20 * family[task].complexity)))

    def bench(self, task: str, seed: int, out: Path, rules: str = "") -> dict:
        cmd = [str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/teacher_bench.py"), "--models", PRIMARY,
               "--fallback", self.fallback, "--tasks", task, "--seed", str(seed), "--out", str(out),
               "--max-steps", str(self.teacher_steps(task)), "--workers-per-model", "1"]
        if rules and not self.dry_run:  # the diagnosis, method only: teacher_bench appends it to every step's prompt for this task
            rules_file = self.work / "rules" / f"{task}.txt"
            rules_file.parent.mkdir(parents=True, exist_ok=True)
            rules_file.write_text(rules)
            cmd += ["--rules", f"{task}={rules_file}"]
        if self.dry_run:
            print("DRY", " ".join(cmd))
            return {"task": task, "seed": seed, "solved": True, "model": PRIMARY}
        # One physical work tree per attempt, including a fresh steps.jsonl. Keep failed runs for diagnosis.
        attempts = out / "attempts"
        attempts.mkdir(parents=True, exist_ok=True)
        attempt = Path(tempfile.mkdtemp(prefix=f"{task}-{seed}-", dir=attempts))
        cmd[cmd.index("--out") + 1] = str(attempt)
        error = run_bench(cmd, {**os.environ, "TEACHER_API_KEY": self.teacher_key, "TEACHER_GATEWAY": self.teacher_gateway})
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
                (PRIMARY, FALLBACK), lambda m: to_content(m, [("text", prompt)]),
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
        state.pop("skipped", None)
        state.pop("infra_error", None)
        if (out / "PAUSE").is_file():
            return
        eid, history = reference(self.replay_pool(), task)
        base_rules = parse_rules(target["rules"]) if not self.dry_run else ""
        if not self.dry_run and history and (state.get("reference") != eid or not state.get("history_hint")):
            state["reference"] = eid
            if task == "MarkorMergeNotes":
                state["history_hint"] = "Use two Enter presses between notes and remove any automatically added extension."
            else:
                self.recording_hint(task, state, history, base_rules)
        pending = state.get("pending")
        if pending:
            seeds = [pending["seed"], *(s for s in seeds if s != pending["seed"])]
        for seed in seeds:
            if len(state["solved"]) >= want or len(state["failed_seeds"]) >= SEED_TRIES_PER_TASK:
                break
            if seed in state["solved"] or seed in state["failed_seeds"]:
                continue
            rules = base_rules
            for key in ("history_hint", "reflection"):
                if state.get(key):
                    rules += "\n" + state[key]
            shortest = self.replay_pool().shortest.get(task)
            if shortest:
                rules += (f"\nAim for a short path: historical minimum {shortest} actions. "
                          "Never guess, skip necessary steps or invent evidence to meet a length target.")
            if state["solved"]:
                rules += "\nUse a different starting layout, item position or entry path; changing values alone is not new coverage."
            lane = "recovery" if len(state["solved"]) >= clean_count and recovery_count else "clean"
            lane = state.get("pending", {}).get("lane", lane)
            if lane == "recovery":
                rules += ("\nDemonstrate only this diagnosed reversible slip: " + target["recovery_skill"]
                          + "\nNotice its visible symptom and immediately correct it. Do not introduce an "
                            "unrelated no-op. Never commit an incorrect change or perform an irreversible slip.")
            else:
                rules += "\nRecord a clean, direct solution without deliberate mistakes."
            if state.get("entries"):
                rules += "\nSeek a different meaningful entry/layout from these: " + "; ".join(state["entries"])[:650]
            used = state.get("pending", {}).get("failures", 0)
            for attempt in range(used, ATTEMPTS_PER_SEED):
                state["pending"] = {"seed": seed, "failures": attempt, "lane": lane}
                for retry in range(SANDBOX_RETRIES + 1):
                    if (out / "PAUSE").is_file():
                        checkpoint(task, state)
                        return
                    checkpoint(task, state)
                    result = self.bench(task, seed, out, rules)
                    end = str(result.get("end", ""))
                    entry = {"task": task, "seed": seed, "solved": bool(result.get("solved")), "lane": lane,
                             "teacher": result.get("model"), "attempt": result.get("attempt"), "end": end,
                             "error": result.get("error"), "sandbox_retry": retry}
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
                if result.get("solved"):
                    state["solved"].append(seed)
                    state.setdefault("seed_lane", {})[str(seed)] = lane
                    teacher = result.get("model") or PRIMARY
                    state["teachers"][teacher] = state["teachers"].get(teacher, 0) + 1
                    state.setdefault("seed_teacher", {})[str(seed)] = teacher
                elif end == "too_many_mistakes" or attempt + 1 == ATTEMPTS_PER_SEED:
                    state["failed_seeds"].append(seed)
                else:
                    state["pending"]["failures"] = attempt + 1
                    checkpoint(task, state, entry)
                    continue
                state.pop("pending", None)
                checkpoint(task, state, entry)
                if (not result.get("solved") and attempt + 1 == ATTEMPTS_PER_SEED
                        and len(state["failed_seeds"]) < SEED_TRIES_PER_TASK and not (out / "PAUSE").is_file()):
                    attempts = [item for item in state["attempt_log"] if item["seed"] == seed and not item["infra"]]
                    failures = failed_traces(out, task, seed, attempts)
                    if len(failures) >= ATTEMPTS_PER_SEED:
                        self.recording_hint(task, state, history, base_rules, failures)
                        checkpoint(task, state)
                break
        if len(state["solved"]) < want:
            state["skipped"] = f"{len(state['failed_seeds'])} seeds failed"
            checkpoint(task, state)

    def record(self, replacements: dict | None = None) -> None:
        missing = [name for name, value in (("TEACHER_GATEWAY", self.teacher_gateway), ("TEACHER_API_KEY", self.teacher_key))
                   if not value]
        if missing and not self.dry_run:
            self.fail(f"{', '.join(missing)} not set: add to var/platform.env")
        if not self.row["targets"] or any(t["task"] not in EVAL_NAMES or not (t.get("gap") or "").strip()
                                          or not RECORD["min_variants"] <= t["seeds"] <= 6 for t in self.row["targets"]):
            self.fail("靶题必须来自正式 Firecracker 题集，已有诊断，且每题至少录制两条")
        out = self.work / "recording"
        if not self.dry_run:
            out.mkdir(parents=True, exist_ok=True)
        workers = int(os.environ.get("RSI_RECORD_WORKERS") or getattr(self, "cfg", {}).get("RSI_RECORD_WORKERS") or 4)
        if not 1 <= workers <= 8:
            self.fail("RSI_RECORD_WORKERS must be between 1 and 8")
        progress = deepcopy(self.row["recording"] or {})
        targets = [dict(t) for t in self.row["targets"]]
        if len({t["task"] for t in targets}) != len(targets):
            self.fail("duplicate recording task")
        self.set(status="RECORDING", recording=progress, note=f"最多 {workers} 题并发录制，同题串行，完成后自动复核")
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
        self.replay_pool()  # Load once on the coordinator; workers never query the replay DB.
        jobs = []
        for target in targets:
            task, want = target["task"], target["seeds"]
            state = progress.setdefault(task, {"solved": [], "failed_seeds": [], "teachers": {}, "attempt_log": []})
            state.update(failed_seed_limit=SEED_TRIES_PER_TASK, attempt_limit=ATTEMPTS_PER_SEED)
            initial_solved = len(state["solved"])
            recovery_count = target.get("recovery_count", int(bool(target.get("recovery"))))
            clean_count = target["seeds"] - recovery_count
            if replacements is not None:
                want = initial_solved + replacements.get(task, 0)
                recovery_count = state.get("coverage", {}).get("missing", {}).get("recovery", 0)
                clean_count = initial_solved + max(0, want - initial_solved - recovery_count)
            if state.get("pending") and replacements is None:
                want = max(want, len(state["solved"]) + 1)
            if len(state["solved"]) >= want:
                continue
            if len(state["failed_seeds"]) >= SEED_TRIES_PER_TASK:
                continue
            if not self.dry_run:
                target.update(self.teacher_rules(target))
            jobs.append((target, deepcopy(state), want, clean_count, recovery_count, self.seeds_for(task, want)))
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
        with ThreadPoolExecutor(workers) as pool:
            futures = {pool.submit(self.record_task, *job, out, checkpoint): job[0]["task"] for job in jobs}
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

    # ---------------------------------------------------------------- review (gate 2)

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

    def review_one(self, eid: str, rows: list[dict], gate1: dict) -> dict:
        if len(rows) > MAX_REVIEW_FRAMES:
            # Overlap one frame so the previous segment's last action can be checked against its result.
            split = len(rows) // 2
            left, right = (self.review_one(eid, segment, gate1) for segment in (rows[:split + 1], rows[split:]))
            for part in (left, right):
                if part["verdict"] in ("reject", "unreviewed"):
                    return part
            merged = {**left, "notes": left["notes"] + "; " + right["notes"],
                      "reviewer": ", ".join(dict.fromkeys((left["reviewer"], right["reviewer"]))),
                      "self_review": bool(left.get("self_review") or right.get("self_review"))}
            for key in ("rewrites", "mistakes"):
                merged[key] = left[key] + [v for v in right[key] if v not in left[key]]
            merged["verdict"] = "fix" if merged["rewrites"] or merged["mistakes"] else "keep"
            return merged
        teacher = teacher_of(rows[0], self.row["recording"] or {})
        chain = REVIEW_CHAIN[teacher]
        cross = chain[0]
        # Cross-vendor first; a blocked reviewer hands the episode to the next model in the chain.
        model, item, errors = ask_models(chain,
                                         lambda m: review_request(m, eid, rows, gate1),
                                         lambda text: parse_review(eid, rows, text), blocked_only=True)
        if item is None:
            return {"verdict": "unreviewed", "notes": "复核失败：" + " | ".join(errors)[:280], "teacher": teacher}
        return {**item, "reviewer": model, "teacher": teacher,
                **({"self_review": True, "fallback_from": cross} if model != cross else {})}

    def joint_review(self, target: dict, old: dict, new: dict) -> dict:
        teachers = Counter(teacher_of(rows[0], self.row["recording"]) for rows in new.values())
        chain = REVIEW_CHAIN[teachers.most_common(1)[0][0]]
        self.refresh()
        try:
            parts = joint_parts(target, old, new, frame)
        except (ValueError, OSError) as exc:
            return {"verdict": "unreviewed", "notes": str(exc)[:200]}
        model, items, errors = ask_models(chain, lambda m: to_content(m, parts),
                                          lambda text: parse_joint(text, target, old, new), blocked_only=True)
        if items is None:
            return {"verdict": "unreviewed", "notes": " | ".join(errors)[:350]}
        return {"verdict": "reviewed", "reviewer": model, "episodes": items,
                "self_review": model != chain[0] or len(teachers) > 1}

    def review(self, *, refill: bool = False) -> None:
        """Keep human decisions, only review new/unreviewed episodes, bound automatic replacements."""
        if self.dry_run:
            print("DRY review", sum(len(t["solved"]) for t in self.row["recording"].values()), "existing episodes")
            return
        os.environ.update(TEACHER_API_KEY=self.teacher_key or "", TEACHER_GATEWAY=self.teacher_gateway or "")
        path = self.work / "gate2.json"
        prior = json.loads(path.read_text()) if path.exists() else {}
        if not all(compatible_stage(prior, key) for key in ("gate1", "gate2")):
            # Never reuse model verdicts across policy versions. Retain explicit operator decisions.
            prior = {"episodes": {eid: {"human": entry["human"], "verdict": "unreviewed"}
                                  for eid, entry in prior.get("episodes", {}).items() if entry.get("human")}}
        result = prior.get("episodes", {})
        self.joint = prior.get("joint", {}) if compatible_stage(prior, "joint") else {}
        for cycle in range(RECORD["max_replacements"] + 1):
            self.refresh()
            raw = self.solved_episodes()
            gate1 = audit(raw)
            todo = {}
            raw_keys = {eid: raw_fingerprint(rows) for eid, rows in raw.items()}
            for eid, rows in raw.items():
                previous = result.get(eid, {})
                if previous.get("raw_key") not in (None, raw_keys[eid]):
                    result.pop(eid, None)
                    previous = {}
                if previous.get("human") or previous.get("verdict") in ("keep", "fix", "reject"):
                    continue
                limit = int(official_max_steps(eid.rsplit(":", 1)[0]) * MAX_BUDGET_RATIO)
                if gate1[eid]["verdict"] == "reject":
                    result[eid] = {"verdict": "reject", "notes": "gate1: " + "; ".join(gate1[eid]["issues"])[:250]}
                elif len(rows) > limit + MAX_MISTAKES:
                    result[eid] = {"verdict": "reject", "notes": f"超出官方预算 {limit} 步，补标 mistake 也无法进集"}
                else:
                    todo[eid] = rows
            self.set(status="REVIEWING", note=f"第二关复核 {len(todo)} 条")
            with ThreadPoolExecutor(4) as pool:
                for eid, item in zip(todo, pool.map(lambda e: self.review_one(e, todo[e], gate1[e]), todo)):
                    result[eid] = item
                    self.refresh()
            for eid, key in raw_keys.items():
                result[eid] = {**result[eid], "raw_key": key}
            kept, dropped, coverage = self.select(raw, gate1, result, enforce=False)
            proposed = {eid: {"recovery": any(r.get("mistake") for r in rows),
                              "fallback": bool(result[eid].get("self_review") or
                                               self.joint[eid.rsplit(":", 1)[0]].get("self_review"))}
                        for eid, rows in kept.items() if not coverage[eid.rsplit(":", 1)[0]]["need"]}
            report = {"reviewed_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "policy": POLICY["version"],
                      "stage_versions": STAGE_VERSIONS, "proposed": proposed,
                      "spot_checks": {eid: check for eid, check in prior.get("spot_checks", {}).items()
                                      if eid in proposed and check == self.joint[eid.rsplit(":", 1)[0]].get("fingerprint")},
                      "episodes": dict(sorted(result.items())), "coverage": coverage, "dropped": dropped, "joint": self.joint,
                      "drop_template": [eid for eid, why in dropped.items() if why.startswith("template duplicate")]}
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(report, ensure_ascii=False, indent=1))
            tmp.replace(path)
            progress = self.row["recording"]
            replacements = {}
            for target in self.row["targets"]:
                task = target["task"]
                state = progress[task]
                state["coverage"] = coverage[task]
                state["entries"] = sorted({e["entry"] for e in self.joint.get(task, {}).get("episodes", {}).values()})
                remaining = target["seeds"] + RECORD["max_replacements"] - len(state["solved"])
                need = coverage[task]["need"]
                pending = any(e.startswith(task + ":") and v["verdict"] == "unreviewed" and not v.get("human")
                              for e, v in result.items())
                if not need:
                    state.pop("skipped", None)
                elif pending or coverage[task]["pending_joint"]:
                    state["skipped"] = "有轨迹未完成复核，请重试复核"
                elif remaining <= 0 or len(state["failed_seeds"]) >= SEED_TRIES_PER_TASK:
                    state["skipped"] = f"达到补录上限，仍缺 {need} 条有效示范"
                elif refill:
                    replacements[task] = min(remaining, need)
            self.set(recording=progress)
            if not replacements or cycle == RECORD["max_replacements"]:
                break
            self.record(replacements)
        counts = Counter(item["verdict"] for item in result.values())
        self.set(status="REVIEWED", note="第二关：" + "，".join(f"{k} {v}" for k, v in sorted(counts.items()))
                 + "。抽查后点构建；覆盖不足的题不会入集")

    # ---------------------------------------------------------------- build

    def select(self, raw: dict, gate1: dict, gate2: dict, *, enforce: bool) -> tuple[dict, dict, dict]:
        chosen, dropped = {}, {}
        self.gate1, self.gate2, self.after = gate1, gate2, {}
        for eid, rows in sorted(raw.items()):
            review = gate2.get(eid, {})
            verdict = review.get("human") or review.get("verdict")
            if not eligible(eid, rows):
                dropped[eid] = "ineligible task or seed"
            elif gate1[eid]["verdict"] == "reject":
                dropped[eid] = f"gate1: {gate1[eid]['issues']}"
            elif verdict not in ("keep", "fix"):
                who = "operator" if review.get("human") else "gate2"
                dropped[eid] = f"{who}: " + str(review.get("notes", "not reviewed"))[:200]
            else:
                try:
                    edited = apply_review(eid, rows, review if verdict == "fix" else {})
                except (SystemExit, ValueError, TypeError, KeyError) as exc:
                    dropped[eid] = f"invalid review: {exc}"
                    continue
                check = self.after[eid] = post_audit(eid, edited)
                if check["verdict"] in ("reject", "fix"):
                    dropped[eid] = f"post-review: {check['issues']}"
                elif reason := over_budget(eid, edited):
                    dropped[eid] = reason
                else:
                    chosen[eid] = edited
        pool = self.replay_pool()
        for eid in chosen.keys() & pool.sources.keys():
            dropped[eid] = "duplicate of historical episode"
            del chosen[eid]
        history = [row for rows in pool.episodes.values() for row in rows]
        kept, excluded, coverage = select_variants(chosen, history, self.row["targets"], enforce=enforce,
                                                   joint=self.joint, reviewer=None if enforce else self.joint_review)
        return kept, {**dropped, **excluded}, coverage

    def episodes(self) -> tuple[dict, dict]:
        raw = self.solved_episodes()
        path = self.work / "gate2.json"
        if not path.exists():
            self.set(status="RECORDED", note="还没有第二关复核结果：先点复核")
            raise SystemExit("gate 2 review missing")
        review = json.loads(path.read_text())
        if not all(compatible_stage(review, key) for key in ("gate1", "gate2", "joint")):
            self.set(status="REVIEWED", note="策略已更新，先重新复核")
            raise SystemExit("stale gate 2")
        if any(review["episodes"].get(eid, {}).get("raw_key") != raw_fingerprint(rows) for eid, rows in raw.items()):
            self.set(status="REVIEWED", note="原始轨迹已变化，请重新复核")
            raise SystemExit("stale raw review")
        self.joint = review.get("joint", {})
        chosen, dropped, self.coverage = self.select(raw, audit(raw), review["episodes"], enforce=True)
        if any(c["pending_joint"] for c in self.coverage.values()):
            self.set(status="REVIEWED", note="联合复核缺失或内容变更，请重新复核后再构建")
            raise SystemExit("missing or stale joint review")
        if set(chosen) != set(review.get("proposed", {})):
            self.set(status="REVIEWED", note="入集清单已变化，先重新联合复核")
            raise SystemExit("stale selection")
        self.review_report = review
        return chosen, dropped

    @lru_cache(maxsize=1)
    def replay_pool(self):
        return load_pool(CFS, *self.base_dataset())

    @lru_cache(maxsize=1)
    def base_dataset(self) -> tuple[str, list[dict]]:
        """The dataset the base model was trained on: its replay is this round's old-task share.

        A merged version may have a custom name. This lookup finds replay data only; the registry
        resolves the original trainable adapter independently when the launcher claims the run.
        """
        version = self.row["base_version"]
        source = self.connection.execute(
            "SELECT metrics->>'merged_from' AS merged_from FROM model_versions WHERE version = %s",
            (version,),
        ).fetchone()
        origin = (source and source["merged_from"]) or version.removesuffix("-merged")
        for candidate in dict.fromkeys((version, origin, origin.removesuffix("-final"))):
            run = self.connection.execute(
                """SELECT dataset_version FROM training_runs WHERE run_id = COALESCE(
                       (SELECT run_id FROM model_versions WHERE version = %s), %s)""", (candidate, candidate),
            ).fetchone()
            if run and run["dataset_version"]:
                name = run["dataset_version"]
                rows = [json.loads(line) for line in (CFS / name / "train.jsonl").read_text().splitlines() if line.strip()]
                return name, rows
        self.fail(f"no training dataset found behind {self.row['base_version']}")

    def build(self) -> None:
        self.refresh()
        self.set(status="BUILDING")
        chosen, dropped = self.episodes()
        if not chosen:
            self.set(status="REVIEWED", note="没有满足审核和覆盖要求的靶题，请复核或补录")
            raise SystemExit("no eligible variants")
        if error := spot_check_error(self.review_report):
            self.set(status="REVIEWED", note=error)
            raise SystemExit(error)
        base_name, _ = self.base_dataset()
        pool = self.replay_pool()
        replay, replay_report = pool.sample(self.round_id)
        _, new_rows, report = build(chosen, 8, False)
        if report["episodes"] != len(chosen) or report["target_rows"] != len(new_rows):
            self.fail("build unexpectedly dropped reviewed targets")
        version = f"teacher-rsi-{self.round_id[4:12]}"
        recording = self.row["recording"] or {}
        for source in sorted(set(SOURCE_BY_TEACHER.values())):
            publish([row for row in new_rows if teacher_of(row, recording) == source],
                    None if self.dry_run else DATA / version / "images", source)
        if chosen.keys() & pool.sources.keys():
            self.fail("duplicate of historical episode")
        if not replay and pool.tasks:
            self.fail("no eligible historical replay episodes")
        rng = random.Random(0)
        copies = [row if k == 0 else {**row, "id": f"{row['id']}#r{k}", "episode_id": f"{row['episode_id']}#r{k}"}
                  for k in range(REPEAT) for row in new_rows]
        combined = copies + replay
        validate_rows(combined, "thought-action-v1", algorithm="sft")
        assert len({row["id"] for row in combined}) == len(combined)
        rng.shuffle(combined)
        first_rows = {row["episode_id"]: row for row in reversed(new_rows)}
        qc = {"dataset_version": version, "policy_version": POLICY["version"], "round_id": self.round_id,
              "episodes": len(chosen), "stage_versions": STAGE_VERSIONS, "replay_pool": replay_report,
              "spot_checks": self.review_report.get("spot_checks", {}),
              "base": {"dataset_version": base_name, "model": self.row["base_version"], "rows": len(replay),
                       "use": f"replay {REPLAY_FRACTION:.0%} of eligible historical episodes per task, no oversampling copies, "
                              f"no seed {ASSEMBLE['replay_excluded_seeds']}"},
              "rows": len(combined), "new_rows": len(new_rows), "replay_rows": len(replay), "repeat_new": REPEAT,
              "new_episodes_by_task": dict(Counter(eid.rsplit(":", 1)[0] for eid in chosen)),
              "added": [{"episode_id": eid, "task": eid.rsplit(":", 1)[0], "seed": int(eid.rsplit(":", 1)[1]),
                         "round": self.round_id, "source": teacher_of(first_rows[eid], recording),
                         "teacher": recording[eid.rsplit(":", 1)[0]]["seed_teacher"][eid.rsplit(":", 1)[1]],
                         "rows": sum(not r.get("mistake") for r in chosen[eid]),
                         "gate1": self.gate1[eid]["verdict"], "gate2": self.gate2[eid]["verdict"],
                         "human": self.gate2[eid].get("human"), "post_audit": self.after[eid],
                         "joint": self.joint[eid.rsplit(":", 1)[0]]["episodes"][eid],
                         "lane": "recovery" if any(r.get("mistake") for r in chosen[eid]) else "clean",
                         "reviewer": self.gate2[eid].get("reviewer"),
                         "self_review": self.gate2[eid].get("self_review", False),
                         "mistakes": [r["step_id"] for r in chosen[eid] if r.get("mistake")],
                         "thought_rewrites": 0 if self.gate2[eid].get("human") else len(self.gate2[eid].get("rewrites", []))} for eid in sorted(chosen)],
              "dropped": [{"episode_id": eid, "reason": why, "gate1": self.gate1[eid]["verdict"],
                           "gate2": self.gate2.get(eid, {}).get("verdict"), "human": self.gate2.get(eid, {}).get("human")}
                          for eid, why in dropped.items()],
              "coverage": self.coverage, "replay_fraction": REPLAY_FRACTION,
              "joint_reviewers": {k: {f: v.get(f) for f in ("reviewer", "self_review", "fingerprint")}
                                  for k, v in self.joint.items()},
              "gates": {stage["key"]: {"title": stage["title"], "owner": stage["owner"]} for stage in POLICY["stages"]},
              "gate3": None}
        print(json.dumps({k: v for k, v in qc.items() if k != "dropped"}, ensure_ascii=False, indent=2))
        if self.dry_run:
            self.row["dataset_version"] = version
            return
        text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in combined)
        for directory in (DATA / version, CFS / version):
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "train.jsonl").write_text(text)
            (directory / "qc.json").write_text(json.dumps(qc, ensure_ascii=False, indent=2))
        subprocess.run(["rsync", "-a", f"{DATA / version / 'images'}/", f"{CFS / version / 'images'}/"], check=True)
        self.connection.execute(
            "INSERT INTO datasets (dataset_version, source, schema_version, sample_count) VALUES (%s, %s, %s, %s)"
            " ON CONFLICT (dataset_version) DO NOTHING",
            (version, f"file://{DATA / version / 'train.jsonl'}", "thought-action-v1", len(combined)))
        self.set(status="BUILT", dataset_version=version, note=None)

    # ---------------------------------------------------------------- train

    def train(self) -> None:
        self.refresh()
        base = self.row["base_version"]
        model = RegistryStore(self.connection).get_model_version(base)
        if not model or model["status"] == "RETIRED" or model["adapter"]:
            self.fail(f"RSI requires an active full-weight base model: {base}")
        if not self.row["dataset_version"]:
            self.fail("build a reviewed dataset before training")
        if outdated_champion(self.row, self.store.champion()["version"]):
            self.fail("champion changed before submission; create a new round")
        if not self.dry_run:
            qc = json.loads((CFS / self.row["dataset_version"] / "qc.json").read_text())
            if (qc.get("round_id") != self.round_id or qc["base"]["model"] != base or
                    not all(compatible_stage(qc, key) for key in ("gate1", "gate2", "joint", "assemble"))):
                self.fail("stale or mismatched dataset QC; rebuild before training")
        body = {"algorithm": "sft", "base_model": base, "dataset_version": self.row["dataset_version"],
                "environment_version": "android-firecracker-v1", "reward_version": "android-task-v1",
                "runtime_backend": "firecracker",
                "config": {**RECIPE, "model_name": f"sft-rsi-{self.round_id[4:12]}", "eval_baseline": base}}
        if self.dry_run:
            print("DRY POST /api/v1/training/runs", json.dumps(body, ensure_ascii=False))
            return
        cp = ControlPlane(f"http://{self.cfg['POSTGRES_HOST']}:{self.cfg.get('CONSOLE_PORT', 8600)}",
                          self.cfg["CONSOLE_PASSWORD"])
        run = cp.call("POST", "/api/v1/training/runs", body, {"Idempotency-Key": f"{self.round_id}:train"})
        self.set(status="SUBMITTED", run_id=run["run_id"])
        print("submitted", run["run_id"])

    # ---------------------------------------------------------------- follow

    def follow(self) -> None:
        """Wait for the auto-evaluation the trained model's merge queues, then record its id."""
        while not self.dry_run:
            self.refresh()
            run = self.connection.execute("SELECT status FROM training_runs WHERE run_id = %s",
                                          (self.row["run_id"],)).fetchone()
            if run is None or run["status"] in {"FAILED", "CANCELED"}:
                self.fail(f"training run {self.row['run_id']} {run and run['status']}")
            evaluation = self.connection.execute(
                "SELECT eval_id, model_versions FROM evaluations WHERE run_id = %s AND idempotency_key = %s",
                (self.row["run_id"], f"{self.row['run_id']}:auto-eval")).fetchone()
            if evaluation and len(evaluation["model_versions"]) == 2 and evaluation["model_versions"][0] == self.row["base_version"]:
                self.set(status="EVALUATING", eval_id=evaluation["eval_id"],
                         model_version=evaluation["model_versions"][1])
                print("paired evaluation", evaluation["eval_id"], "- rule on it from the console when it ends")
                return
            time.sleep(300)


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
    if rnd.row["status"] in ENDED or rnd.row["run_id"]:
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
    if "review" in order:
        rnd.review(refill=args.start == "record")
        return  # gate 2 ends with the operator's spot check; build is started from the console
    if "build" in order:
        rnd.build()
    if "train" in order:
        rnd.train()
        rnd.follow()


if __name__ == "__main__":
    main()
