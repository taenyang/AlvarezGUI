"""Let API models act as the AndroidWorld teacher on identical tasks/seeds and compare them.

Each episode runs scripts/teach_android_world.py unchanged (same sandbox, recording and is_successful
grading); this script only replaces the in-the-loop operator with an API call per step. It also gives the API teacher the recovery the policy asks
for: a step whose next screenshot is unchanged is flagged `mistake` and the following step becomes its correction.

    .venv/bin/python scripts/teacher_bench.py --models gpt-6.3-astra claude-opus-5-5 \
        --tasks ExpenseDeleteSingle MarkorCreateFolder --seed 7 --out var/teacher-bench
"""
import argparse
import base64
import hashlib
import json
import os
import select
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Gateway address and key live in var/platform.env (git-ignored) with the rest of the deployment config.
GATEWAY = os.environ["TEACHER_GATEWAY"]
KEY = os.environ["TEACHER_API_KEY"]
ROOT = Path(__file__).resolve().parents[1]

from alvarezgui import working_memory as wm
from alvarezgui.policy_output import THOUGHT_MAX_WORDS  # noqa: E402  (ROOT/src is on sys.path via the venv install)
from alvarezgui.model import InvalidActionOutputError, ModelError  # noqa: E402
from alvarezgui.node_agent.android_world_tasks import official_max_steps, runtime_for_task  # noqa: E402
from alvarezgui.rsi_correction import deployment, propose, require_training_seed, review, review_prompt, state_digest  # noqa: E402
from alvarezgui.rsi_policy import boundary_probe, palette_selection  # noqa: E402
from alvarezgui.teacher_capture import note_flags  # noqa: E402

PROMPT = """You are an expert Android operator recording a demonstration for training a GUI agent.
Goal: {goal}

Previous steps (thought -> action):
{history}

The image is the current screen. Prefer efficient actions. Recheck source information when necessary. Use tap for clicks; only try a short swipe if a tap did not work. Before terminating, re-read
the instruction against the current screenshot. Choose the single next action.
Coordinates are normalized to the screenshot: integers 0..999 on each axis, (0,0) top-left, (999,999) bottom-right.
Actions: {{"type":"tap","x":int,"y":int}}, {{"type":"long_press","x":int,"y":int}},
{{"type":"swipe","x1":int,"y1":int,"x2":int,"y2":int,"duration_ms":int}}, {{"type":"text","text":"..."}} (types into the focused field),
{{"type":"back"}}, {{"type":"home"}}, {{"type":"enter"}}, {{"type":"wait","duration_ms":int}},
{{"type":"terminate","reason":"done","answer":"..."}} (when the goal is complete; include "answer" only if the goal asks a question).
If a previous step is marked FAILED or NO CHANGE, the screen did not react: work out why and correct it
instead of repeating it. A correction step is the evidence the student needs for recovery.

If asked to demonstrate a recovery, set top-level "mistake":true ONLY on the one reversible wrong
operation itself (never on its correction or terminate). On the following screen notice the visible symptom
and correct it. Do not pretend an unexecuted action happened. Never commit a wrong write or deletion.
For wait, explicitly state why waiting is necessary now; do not describe a different intended action instead.
Thought: <=30 words. Ground observations in the screen; carry forward verified progress, counts and remaining
items from the goal and history. Distinguish prior results from visible facts. Never invent hidden state.
Reply with exactly one JSON object and nothing else: {{"thought":"<=30 words: what you see and intend","action":{{...}}}}"""


def _post(path, body, headers=None, *, timeout=600, attempts=6):
    req = urllib.request.Request(GATEWAY + path, json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {KEY}", **(headers or {})})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except (urllib.error.URLError, TimeoutError) as exc:
            code = getattr(exc, "code", None)
            if code is not None and code < 500 and code != 429:
                raise RuntimeError(f"{code}: {exc.read()[:300]!r}") from exc
            if attempt + 1 < attempts:
                time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"gateway kept failing for {path}")


def ask(model, prompt, png):
    img = base64.b64encode(png).decode()
    if model.startswith("claude"):
        d = _post("/v1/messages", {"model": model, "max_tokens": 4096, "messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img}},
            {"type": "text", "text": prompt}]}]}, {"anthropic-version": "2023-06-01"})
        if d.get("stop_reason") == "refusal":
            raise RuntimeError("refusal")
        return "".join(b.get("text", "") for b in d["content"] if b["type"] == "text"), d.get("usage", {})
    if model.startswith("gemini"):
        d = _post(f"/v1beta/models/{model}:generateContent", {"contents": [{"role": "user", "parts": [
            {"inline_data": {"mime_type": "image/png", "data": img}}, {"text": prompt}]}]})
        parts = d["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts if not p.get("thought")), d.get("usageMetadata", {})
    d = _post("/v1/chat/completions", {"model": model, "max_tokens": 16384, "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + img}}, {"type": "text", "text": prompt}]}]})
    if d["choices"][0].get("finish_reason") == "content_filter" or d["choices"][0]["message"].get("refusal"):
        raise RuntimeError("refusal")
    return d["choices"][0]["message"]["content"] or "", d.get("usage", {})


def no_effect(prev_png, png, last_type):
    """A step whose next frame is byte-identical did nothing; teach's `mistake` marks it so the next step is its
    correction. `wait` is meant to leave the screen alone, and without a previous executed step there is nothing to
    mark. Screens are PNG-encoded by the same capture path, so identical bytes mean an identical screen."""
    return prev_png is not None and png == prev_png and last_type != "wait"


def parse(text):
    s, e = text.find("{"), text.rfind("}")
    obj = json.loads(text[s:e + 1])
    if not isinstance(obj.get("action"), dict):
        raise ValueError("no action object")
    if type(obj.get("mistake", False)) is not bool or (obj.get("mistake") and obj["action"].get("type") == "terminate"):
        raise ValueError("invalid mistake flag")
    return obj


EVENT_TIMEOUT = 120  # seconds without a complete response; independent of teacher API latency


class ObservationFailed(Exception):
    pass


def recorder_events(stdout):
    """Read whole lines with a deadline, including partial lines and buffered step + finished pairs."""
    buf = bytearray()
    timeout = 360  # first event includes VM boot and AndroidWorld task setup
    while True:
        deadline = time.monotonic() + timeout
        while True:
            if b"\n" not in buf:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not select.select([stdout], [], [], remaining)[0]:
                    raise TimeoutError(f"recorder silent for {timeout}s")
                chunk = os.read(stdout.fileno(), 65536)
                if not chunk:
                    raise EOFError("recorder exited before replying")
                buf.extend(chunk)
                continue
            line, _, buf = buf.partition(b"\n")
            if line.startswith(b"{"):
                yield json.loads(line)
                timeout = EVENT_TIMEOUT
                break


def episode(model, task, seed, out, max_steps, log, *, student=None, memory_protocol=False):
    if student:
        require_training_seed(seed)
        max_steps = min(max_steps, official_max_steps(task))
    tokenizer = None
    if memory_protocol and os.environ.get('ALVAREZ_MEMORY_TOKENIZER'):
        try:
            from tokenizers import Tokenizer
        except ImportError:
            print('tokenizers unavailable; using conservative v2 byte limits', file=sys.stderr)
        else:
            tokenizer = Tokenizer.from_file(os.environ['ALVAREZ_MEMORY_TOKENIZER'])
    tag = model.replace("/", "_")
    work = out / tag
    work.mkdir(parents=True, exist_ok=True)
    with (work / f"{task}-{seed}.err").open("w") as errors:
        proc = subprocess.Popen(
            [str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/teach_android_world.py"), "--env-file", "var/platform.env",
             "--task", task, "--seed", str(seed), "--out", str(work), "--commands", "-", "--require-capture"],
            cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors, bufsize=0)
    events = recorder_events(proc.stdout)
    os.set_blocking(proc.stdin.fileno(), False)

    def send(line):
        command = (line + "\n").encode()
        if proc.stdin.write(command) != len(command):
            raise BrokenPipeError("recorder command pipe full")
        reply = next(events)
        if reply.get("event") == "observe_failed":
            raise ObservationFailed(reply.get("error"))
        return reply

    stats = {"model": model, "task": task, "runtime_backend": runtime_for_task(task), "seed": seed, "steps": 0, "format_errors": 0, "invalid_actions": 0,
             "action_failed": 0, "mistakes": 0, "thought_truncated": 0,
             "api_seconds": 0.0, "usage": [], "solved": False, "end": "max_steps"}
    history, prev_png, last_action, pending_step = [], None, None, False
    executed = []
    memory = {} if memory_protocol else None
    repair = ''
    template = PROMPT
    if memory_protocol:
        template = PROMPT.replace('30 words', '64 words').replace('"action":{{...}}', '"memory_update":{{}},"action":{{...}}')
        stats['output_format'] = wm.FORMAT
    takeover = None
    stale = 0
    if student:
        version, service = student
        stats["student"] = version
    advanced = None
    probed = False
    pending_probe = False
    try:
        ready = next(events)
        if ready.get("event") != "ready":
            stats["end"] = f"start_failed: {ready}"
            return stats
        if ready.get('runtime_backend', stats['runtime_backend']) != stats['runtime_backend']:
            stats['end'] = 'start_failed: runtime mismatch'
            return stats
        goal = ready["instruction"]
        while stats["steps"] < max_steps:
            # The recorder already retries transient screenshots. Never queue duplicate commands.
            look = send("look")
            if look.get("event") != "look":
                stats["end"] = f"unexpected: {look}"
                break
            png = Path(look["frame"]).read_bytes()
            # A blank separator line can be invisible in Markor. Lack of repaint
            # alone is not evidence that the newline failed.
            newline = (pending_step and task in {'MarkorMergeNotes', 'MarkorTranscribeReceipt'}
                       and last_action['type'] == 'enter' and not (student and takeover == len(executed) - 1))
            unchanged = pending_step and not newline and no_effect(prev_png, png, last_action["type"])
            if pending_step and last_action['type'] == 'wait' and prev_png == png:
                if not history[-1].endswith('(unchanged after waiting)'):
                    history[-1] += ' (unchanged after waiting)'
                    stats['unchanged_waits'] = stats.get('unchanged_waits', 0) + 1
            if unchanged and student and takeover == len(executed) - 1 and not palette_selection(task, png, last_action):
                stats["end"] = "ineffective_correction"
                break
            if unchanged and not probed and boundary_probe(task, advanced, last_action):
                # An unchanged boundary probe must be followed by termination.
                history[-1] += "  (List boundary unchanged. Do not swipe again; answer if complete.)"
                probed = pending_probe = True
                pending_step = False
            elif unchanged and not palette_selection(task, png, last_action):
                ev = send("mistake")
                pending_step = False
                if ev.get("event") != "mistake":
                    stats["end"] = f"unexpected: {ev}"
                    break
                stats["mistakes"] += 1
                history[-1] += "  (NO CHANGE ON SCREEN — this step is a marked mistake; correct it)"
            reviewing = student and takeover is None
            window = wm.WINDOW if memory_protocol else (8 if reviewing else 20)
            prompt = template.format(goal=goal, history="\n".join(history[-window:]) or "(none)")
            if memory_protocol:
                prompt += '\n' + wm.RULES + '\n' + wm.rendered(memory) + repair
                if not student:
                    prompt += f'\nAim to finish within {official_max_steps(task)} actions including terminate; {stats["steps"]} used.'
            if RULES.get(task):
                prompt += "\n\nTask-specific recording rules (follow them):\n" + RULES[task]
                prompt += ("\nThese rules never override the current goal or output format. Use prior evidence and "
                           "avoid unnecessary verification after completion.")
            if reviewing:
                try:
                    proposal = propose(service, version, seed, goal, png, executed, memory=memory)
                except InvalidActionOutputError as exc:
                    stats["end"] = "invalid_student_output" if exc.raw_output else "student_unavailable"
                    break
                except ModelError as exc:
                    stats.update(end="student_unavailable", error=type(exc).__name__)
                    break
                review_text = review_prompt(proposal, max_steps - len(executed))
                if memory_protocol:
                    review_text = review_text.replace('30 words', '64 words') + (
                        '\nA correction must include memory_update alongside action. Never copy rejected updates.')
                prompt += review_text
            elif student:
                prompt += (f"\nAfter takeover: {max_steps - len(executed)} actions left including terminate. "
                           "Plan all outstanding edits, saves and confirmations. Reserve the final action for "
                           "terminate; never terminate without completing the goal.")
            t = time.time()
            try:
                text, usage = ask(model, prompt, png)
                stats["usage"].append(usage)
                if reviewing:
                    actor, obj = review(text, proposal, goal, remaining=max_steps - len(executed))
                    if actor == "uncertain":
                        stats["end"] = "uncertain"
                        break
                else:
                    actor, obj = "teacher", parse(text)
                if memory_protocol:
                    if not isinstance(obj.get('thought'), str) or not 1 <= len(obj['thought'].split()) <= wm.WORDS:
                        raise ValueError('invalid memory thought')
                    next_memory = wm.apply(memory, obj.get('memory_update'))
                    completion = json.dumps({'thought': obj['thought'], 'memory_update': obj['memory_update'],
                                             **obj['action']}, ensure_ascii=False, separators=(',', ':'))
                    if tokenizer is not None:
                        wm.check_tokens(next_memory, tokenizer, completion)
                    elif (len(wm.encode(next_memory).encode()) > wm.MEMORY_TOKENS
                          or len(completion.encode()) > wm.OUTPUT_TOKENS):
                        raise ValueError('without a tokenizer, use the conservative byte budget')
                    repair = ''
            except Exception as exc:  # A reply the teacher cannot use counts against it; the screen is asked again.
                if memory_protocol:
                    repair = ('\nPrevious proposal NOT executed. Rewrite concisely: thought 1-64 words; '
                              'include a valid memory_update, using {} if nothing changed.')
                stats["format_errors"] += 1
                stats["api_seconds"] += time.time() - t
                if str(exc).startswith(("401", "403", "refusal")):  # the gateway refused to run this model on this frame
                    stats["blocked"] = True
                    stats["end"] = f"blocked: {exc}"
                    break
                if isinstance(exc, RuntimeError):
                    stats["end"] = "gateway_failed"
                    break
                if stats["format_errors"] > 5:
                    stats["end"] = f"format_errors: {exc}"
                    break
                continue
            stats["api_seconds"] += time.time() - t
            thought = obj["thought"] if actor == "student" else " ".join(str(obj.get("thought", "")).split())
            if not memory_protocol and actor != "student" and len(thought.split()) > THOUGHT_MAX_WORDS:
                thought = " ".join(thought.split()[:THOUGHT_MAX_WORDS])
                stats["thought_truncated"] += 1
            if pending_probe and obj["action"].get("type") != "terminate":
                pending_probe = False
                if send("mistake").get("event") != "mistake":
                    stats["end"] = "recorder_failed"
                    break
                stats["mistakes"] += 1
                history[-1] += " (Further actions needed: marked mistake. Correct rather than repeat.)"
                continue  # Decide again with the actual mistake included in history.
            if actor != 'student' and 'wait_action_conflict' in note_flags(thought, obj['action']):
                stats['note_conflicts'] = stats.get('note_conflicts', 0) + 1
                if stats['note_conflicts'] >= 3:
                    stats['end'] = 'note_action_conflict'
                    break
                continue  # Re-observe; do not execute or add this proposal to history.
            command = {"thought": thought, "action": obj["action"], "input_step": look.get('step'),
                       "input_sha256": hashlib.sha256(png).hexdigest()}
            if memory_protocol:
                command.update(memory=memory, memory_update=obj['memory_update'])
            if reviewing:
                command["intervention"] = {
                    "actor": actor, "version": version, "teacher": model, "proposal": proposal,
                    "steps_needed": obj["steps_needed"], "remaining": max_steps - len(executed),
                    **({"error_type": obj["error_type"]} if actor == "correction" else {}),
                    "evidence": obj.get("evidence"), "frame_sha256": hashlib.sha256(png).hexdigest(),
                    "state_sha256": state_digest(f"{task}:{seed}", len(executed), goal, executed, png, memory=memory)}
            ev = send(json.dumps(command))
            if ev["event"] == "stale_frame":
                stats['stale_frames'] = stats.get('stale_frames', 0) + 1
                stale += 1
                if stale >= 3:
                    stats['end'] = 'device_frame_drift' if stats['runtime_backend'] == 'docker_emulator' else 'stale_frame'
                    break
                continue  # re-observe and ask both models again; nothing was executed
            stale = 0
            stats["steps"] += 1
            if ev['event'] == 'runtime_failed':
                stats.update(end='recorder_failed', error=ev.get('error', 'Emulator runtime failure'))
                break
            if ev["event"] == "action_failed" or ev["event"] == "bad_json":
                stats["action_failed"] += 1
                if student or memory_protocol:
                    stats["end"] = "recorder_failed"
                    break
                history.append(f"{thought} -> {json.dumps(obj['action'])} (FAILED: {ev.get('error','')[:100]})")
                continue
            if ev["event"] != "step":
                stats["end"] = f"unexpected: {ev}"
                break
            if memory_protocol:
                if ev['invalid']:
                    stats['end'] = 'recorder_failed'
                    break
                memory = next_memory
            stats["invalid_actions"] += ev["invalid"]
            if student:
                if actor == "correction":
                    takeover = stats["correction_step"] = len(executed)
                executed.append({**ev["action"], "thought": thought})
            history.append(f"{thought} -> {json.dumps(ev.get('action', obj['action']))}")
            if ev["done"]:
                stats["end"] = "done"
                break
            if student and ev["invalid"]:
                stats["end"] = "invalid_intervention"
                break
            if actor == "student":
                # The prefix is real history, not a teacher target or a scripted slip.
                time.sleep(2)
                continue
            advanced = last_action if pending_step and prev_png != png else None
            prev_png, last_action, pending_step = png, obj["action"], True
            if obj.get("mistake"):
                mark = send("mistake")
                if mark.get("event") != "mistake":
                    stats["end"] = f"unexpected: {mark}"
                    break
                pending_step = False
                stats["mistakes"] += 1
                history[-1] += "  (MARKED SLIP — observe the result and correct it now)"
            # Camera2's mode selector auto-hides quickly; the Emulator worker
            # already waits for swipe feedback. Capture the selector before it closes.
            if task == 'MarkorTranscribeVideo' and last_action['type'] == 'wait':
                # The explicit wait already advanced playback. Do not spend an
                # additional two seconds of the next word before observing it.
                continue
            time.sleep(0.6 if task == 'CameraTakeVideo' and last_action['type'] == 'swipe' else 2)
        if stats["end"] == "done":
            fin = next(events)
            if fin.get("event") != "finished":
                stats["end"] = f"unexpected: {fin}"
            else:
                stats["solved"] = bool(fin.get("solved"))
                if student and stats["solved"] and takeover is None:
                    stats.update(solved=False, end="student_solved")
                if student and stats["invalid_actions"]:
                    stats.update(solved=False, end="invalid_intervention")
                stats["mistake_free_steps"] = fin.get("steps")
        else:
            send("quit")
    except ObservationFailed as exc:
        stats.update(end="observe_failed", error=str(exc))
    except (TimeoutError, EOFError, BrokenPipeError, json.JSONDecodeError) as exc:
        stats.update(end="recorder_failed", error=str(exc))
    finally:
        proc.stdin.close()  # EOF is also an unconditional quit on observation failure.
        proc.stdout.close()
        if stats["end"] == "recorder_failed" and proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=45)
            if stats['solved'] and proc.returncode not in (0, None) and isinstance(proc.returncode, int):
                stats.update(end='recorder_failed', solved=False, error='recorder teardown failed')
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            stats.update(end="recorder_failed", solved=False, error="recorder cleanup timeout")
        with log.open("a") as f, LOCK:
            f.write(json.dumps(stats) + "\n")
        print(json.dumps({k: stats[k] for k in ("model", "task", "solved", "steps", "format_errors", "end")}), flush=True)
    return stats


def usable(stats):
    """A blocked run is one the teacher never got to act on: no executed step and every turn refused/unusable."""
    if stats.get("end") == "gateway_failed":
        return True
    if stats.get("blocked"):
        return False
    return not (stats["steps"] == 0 and stats["format_errors"] >= 5)


def with_fallback(primary, fallback, task, seed, out, max_steps, log, *, student=None, memory_protocol=False):
    """Record with the primary teacher; on a refusal, redo the same task+seed with the backup teacher.

    The primary teacher is occasionally blocked on a screen (Opus answers with empty content). Falling back is a
    re-run of the same episode, not a repair: the backup's own trace has to pass the same gates.
    """
    options = {"student": student} if student else {}
    if memory_protocol:
        options['memory_protocol'] = True
    stats = episode(primary, task, seed, out, max_steps, log, **options)
    if fallback and not usable(stats):
        backup = episode(fallback, task, seed, out, max_steps, log, **options)
        backup["fallback_from"] = primary
        return backup
    return stats


LOCK = threading.Lock()
RULES = {}  # task -> extra prompt text from --rules

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--fallback", metavar="MODEL",
                   help="backup teacher for an episode the primary was blocked on (e.g. claude-opus-5-5)")
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--seed", type=int, nargs="+", default=[7])
    p.add_argument("--rules", nargs="*", default=[], metavar="TASK=FILE",
                   help="append FILE's text to the prompt for TASK (per-task recording rules)")
    p.add_argument("--out", type=Path, default=ROOT / "var/teacher-bench")
    p.add_argument("--max-steps", type=int, default=40)
    p.add_argument("--workers-per-model", type=int, default=2)
    p.add_argument("--memory", action="store_true", help="16-step thought-memory-action-v2")
    p.add_argument("--student-version", help="online base model for live same-state corrections on training seeds")
    a = p.parse_args()
    student = None
    if a.student_version:
        from alvarezgui.config import Settings
        from alvarezgui.db import connect
        for seed in a.seed:
            require_training_seed(seed)
        with connect(Settings(_env_file=(ROOT / '.env', ROOT / 'var/platform.env'))) as connection:
            student = (a.student_version, deployment(connection, a.student_version))
    a.out.mkdir(parents=True, exist_ok=True)
    for item in a.rules:
        task, _, file = item.partition("=")
        RULES[task] = Path(file).read_text()
    log = a.out / "results.jsonl"
    pools = {m: ThreadPoolExecutor(a.workers_per_model) for m in a.models}
    if a.fallback:
        pools.setdefault(a.fallback, ThreadPoolExecutor(a.workers_per_model))
        futures = [pools[m].submit(with_fallback, m, a.fallback, t, seed, a.out, a.max_steps, log, student=student, memory_protocol=a.memory)
                   for seed in a.seed for t in a.tasks for m in a.models]
    else:
        futures = [pools[m].submit(episode, m, t, seed, a.out, a.max_steps, log, student=student, memory_protocol=a.memory)
                   for seed in a.seed for t in a.tasks for m in a.models]
    for f in futures:
        f.result()
    sys.exit(0)
