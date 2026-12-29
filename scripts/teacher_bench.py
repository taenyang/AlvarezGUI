"""Let API models act as the AndroidWorld teacher on identical tasks/seeds and compare them.

Each episode runs scripts/teach_android_world.py unchanged (same sandbox, recording and is_successful
grading); this script only replaces the in-the-loop operator with an API call per step. It also gives the API teacher the recovery the policy asks
for: a step whose next screenshot is unchanged is flagged `mistake` and the following step becomes its correction.

    .venv/bin/python scripts/teacher_bench.py --models "$PRIMARY" "$FALLBACK" \
        --tasks ExpenseDeleteSingle MarkorCreateFolder --seed 7 --out var/teacher-bench
"""
import argparse
import base64
import hashlib
import http.client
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
from alvarezgui.config import canonical_backend
from alvarezgui.policy_output import THOUGHT_MAX_WORDS  # noqa: E402  (ROOT/src is on sys.path via the venv install)
from alvarezgui.model import InvalidActionOutputError, ModelError  # noqa: E402
from alvarezgui.node_agent.android_world_tasks import official_max_steps, runtime_for_task, validate_teacher_action  # noqa: E402
from alvarezgui.rsi_correction import deployment, propose, require_training_seed, review, review_prompt, state_digest  # noqa: E402
from alvarezgui.rsi_policy import boundary_probe, palette_selection  # noqa: E402
from alvarezgui.teacher_capture import audio_header_settling, note_flags  # noqa: E402
if __package__:
    from .rsi_guidance import RECORDING_HINTS
else:
    from rsi_guidance import RECORDING_HINTS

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


class GatewayError(RuntimeError):
    """Safe to persist: never include the request URL, prompt or raw response."""

    def __init__(self, status, reason, attempts, elapsed):
        self.status = status
        super().__init__(f'{status or "transport"}: {reason}; attempts={attempts} elapsed={elapsed:.2f}s')


def _post(path, body, headers=None, *, timeout=600, attempts=6):
    req = urllib.request.Request(GATEWAY + path, json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {KEY}", **(headers or {})})
    started = time.monotonic()
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except (OSError, http.client.HTTPException, json.JSONDecodeError, UnicodeDecodeError) as exc:
            status = None
            reason = type(exc).__name__
            if isinstance(exc, urllib.error.HTTPError):
                status = exc.code
                reason = http.client.responses.get(status, 'HTTP error')
                # Some gateways wrap an upstream timeout in a 400. Log only fixed labels.
                with exc:
                    try:
                        detail = exc.read(4096).lower()
                    except (OSError, http.client.HTTPException):
                        detail = b''
                for label in ('timeout', 'timed out', 'deadline exceeded', 'overloaded', 'rate_limit',
                              'context_length_exceeded', 'content_filter', 'invalid_request_error'):
                    if label.encode() in detail:
                        reason = label
                        break
            elif isinstance(exc, urllib.error.URLError):
                reason = type(exc.reason).__name__
            failure = GatewayError(status, reason, attempt, time.monotonic() - started)
            print(f'{body.get("model", "teacher")} gateway: {failure}', file=sys.stderr, flush=True)
            transient = (status is None or status in (408, 409, 425, 429) or status >= 500
                         or (status == 400 and reason in ('timeout', 'timed out', 'deadline exceeded', 'overloaded', 'rate_limit')))
            if not transient or attempt == attempts:
                raise failure from None
            time.sleep(10 * attempt)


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


REPAIR_EXAMPLE = (
    ' Return one JSON object, no markdown. Include thought, memory_update and action even on terminate.'
    ' Use {} if memory is unchanged; write changed slots directly. Example delta only:'
    ' {"memory_update":{"progress":"Form open."}}. Use {"delete":["blocker"]} to remove a resolved error.'
    ' Use only observed facts. Coordinates are integers 0..999, not image pixels.'
)
PATCH_REPAIR = (
    ' Return one JSON object, no markdown. Include thought, memory and action even on terminate.'
    ' Use {} if memory is unchanged; for structured-v4-patch return only changed slots, with null to remove a slot.'
    ' Example: {"memory":{"progress":"Form open."}} or {"memory":{"blocker":null}}.'
    ' Use only observed facts. Coordinates are integers 0..999, not image pixels.'
)
CONSECUTIVE_ERROR_LIMIT = 6
TOTAL_ERROR_LIMIT = 12


def proposal_diagnostic(exc, stage):
    """Only fixed messages may enter the next prompt or the attempt log."""
    if stage == 'action':
        if str(exc).startswith('this question requires'):
            return 'terminate needs a nonempty answer for this question'
        if str(exc).startswith('terminate requires'):
            return 'terminate requires reason="done"'
        if str(exc).startswith('unsupported android action'):
            return 'unsupported action.type; choose one of the listed Android actions'
        # validate_action chains the Pydantic error, whose raw input may contain task text.
        from pydantic import ValidationError
        if isinstance(exc.__cause__, ValidationError):
            item = exc.__cause__.errors(include_input=False)[0]
            field = item['loc'][0] if item['loc'] else None
            if field in ('x', 'y', 'x1', 'x2', 'y1', 'y2', 'duration_ms', 'text', 'answer', 'reason'):
                return f'action.{field}: {item["msg"]}'
        return 'invalid action fields; check required fields, no extra keys, and integer coordinates 0..999'
    if isinstance(exc, json.JSONDecodeError):
        return 'invalid JSON; return one complete JSON object'
    reason = str(exc)
    if reason in {
        'no action object', 'invalid mistake flag', 'invalid memory thought', 'missing memory_update',
        'expected v3 slots or explicit set/delete operations', 'unknown structured-v3 memory slot',
        'invalid or conflicting memory_update.delete keys', 'use {} for an empty update',
        'memory requires snake_case keys and nonempty strings', 'oversized memory update',
        'memory exceeds wire size; delete obsolete entries', f'memory exceeds {wm.MEMORY_TOKENS} tokens',
        f'completion exceeds {wm.OUTPUT_TOKENS} tokens', 'without a tokenizer, use the conservative byte budget',
    }:
        return reason
    return 'invalid proposal; check JSON fields and value types'


def recorder_error(event):
    # Execution may have started: never replay an input after a recorder error.
    detail = str(event.get('error', '')).lower()
    for label in ('timed out', 'timeout', 'adb', 'screen bridge', 'not initialized'):
        if label in detail:
            return f'{event["event"]}: {label}'
    return f'{event["event"]}: recorder rejected action or execution state unknown'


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


def episode(model, task, seed, out, max_steps, log, *, student=None, memory_protocol=False, memory_profile=None,
            repair_proposals=False):
    wm.validate_profile(wm.FORMAT if memory_protocol else 'thought-action-v1', memory_profile)
    patch = memory_profile == wm.PATCH
    if memory_profile in wm.V4 and (not patch or student):
        raise ValueError('V4 teacher recording supports direct patch demonstrations only')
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
    repair_proposals = patch or (repair_proposals and memory_protocol and memory_profile == wm.GATED and not student)
    consecutive_errors = 0
    repair = ''
    template = PROMPT
    if memory_protocol:
        output_key = wm.output_key(memory_profile)
        template = PROMPT.replace('30 words', '64 words').replace('"action":', '"' + output_key + '":{{}},"action":')
        stats['output_format'] = wm.FORMAT
        if memory_profile:
            stats['memory_profile'] = memory_profile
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
        if canonical_backend(ready.get('runtime_backend', stats['runtime_backend'])) != stats['runtime_backend']:
            stats['end'] = 'start_failed: runtime mismatch'
            return stats
        goal = ready["instruction"]
        while stats["steps"] < max_steps:
            # The recorder already retries transient screenshots. Never queue duplicate commands.
            look = send("look")
            if not student and task in ('AudioRecorderRecordAudio', 'AudioRecorderRecordAudioWithFileName'):
                # A transient banner at recording start disappears during inference.
                # Reobserve before asking; never mask the header or reuse a proposal.
                for _ in range(6):
                    if look.get('event') != 'look' or not audio_header_settling(Path(look['frame']).read_bytes()):
                        break
                    time.sleep(0.75)
                    look = send('look')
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
            visible = history[-window:]
            if memory_profile in wm.SLOTTED:
                # Retain action and recovery annotations, not the older reasoning.
                visible = [line.partition(' -> ')[2] if i < len(visible) - wm.GATED_THOUGHTS else line
                           for i, line in enumerate(visible)]
            prompt = template.format(goal=goal, history="\n".join(visible) or "(none)")
            if memory_protocol:
                rules = wm.V4_RULES[wm.PATCH] if patch else (wm.GATED_RULES if memory_profile == wm.GATED else wm.RULES)
                prompt += '\n' + rules + '\n' + wm.rendered(memory) + repair
                if not student:
                    prompt += f'\nAim to finish within {official_max_steps(task)} actions including terminate; {stats["steps"]} used.'
            rules = RULES.get(task, '')
            method = RECORDING_HINTS.get(task)
            if method and method not in rules:
                rules = (rules + '\n' + method).strip()
            if rules:
                prompt += "\n\nTask-specific recording rules (follow them):\n" + rules
                prompt += ("\nThese rules never override the current goal or output format. Use prior evidence and "
                           "avoid unnecessary verification after completion.")
            if reviewing:
                try:
                    proposal = propose(service, version, seed, goal, png, executed, memory=memory,
                                       memory_profile=memory_profile)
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
            stage = 'response'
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
                    if repair_proposals:
                        # Validate locally before handing the command to the recorder. Only
                        # pre-dispatch rejections are safe to correct in this sandbox.
                        stage = 'action'
                        validate_teacher_action(obj['action'], goal)
                        stage = 'memory'
                        if output_key not in obj:
                            raise ValueError('missing ' + output_key)
                    update = obj.get(output_key)
                    if patch:
                        if obj.keys() - {'thought', 'memory', 'action', 'mistake'}:
                            raise ValueError('unexpected patch fields')
                        update = wm.decode_update(memory, obj['memory'], memory_profile)
                        # No silent pruning of unchanged writes or deletions of absent slots.
                        if any(v == memory.get(k) for k, v in obj['memory'].items()):
                            raise ValueError('only include changed memory slots')
                    next_memory = wm.apply(memory, update, profile=memory_profile)
                    completion = json.dumps({'thought': obj['thought'], output_key: obj[output_key],
                                             **obj['action']}, ensure_ascii=False, separators=(',', ':'))
                    if tokenizer is not None:
                        wm.check_tokens(next_memory, tokenizer, completion)
                    elif (len(wm.encode(next_memory).encode()) > wm.MEMORY_TOKENS
                          or len(completion.encode()) > wm.OUTPUT_TOKENS):
                        raise ValueError('without a tokenizer, use the conservative byte budget')
                    repair = ''
            except GatewayError as exc:
                stats['api_seconds'] += time.time() - t
                stats.update(end='gateway_failed', error=str(exc))
                break
            except Exception as exc:  # A reply the teacher cannot use counts against it; the screen is asked again.
                if memory_protocol:
                    repair = ('\nPrevious proposal NOT executed. Rewrite concisely: thought 1-64 words; '
                              f'include a valid {output_key}, using {{}} if nothing changed.')
                stats["format_errors"] += 1
                stats["api_seconds"] += time.time() - t
                if str(exc).startswith(("401", "403", "refusal")):  # the gateway refused to run this model on this frame
                    stats["blocked"] = True
                    stats["end"] = f"blocked: {exc}"
                    break
                if isinstance(exc, RuntimeError):
                    raise  # Do not mislabel local processing errors as gateway failures.
                if repair_proposals:
                    consecutive_errors += 1
                    reason = proposal_diagnostic(exc, stage)
                    stats.setdefault('proposal_errors', []).append({
                        'step': stats['steps'], 'stage': stage, 'reason': reason, 'consecutive': consecutive_errors,
                    })
                    repair += f' Validation error: {reason}.' + (PATCH_REPAIR if patch else REPAIR_EXAMPLE)
                    if consecutive_errors >= CONSECUTIVE_ERROR_LIMIT or stats['format_errors'] >= TOTAL_ERROR_LIMIT:
                        stats.update(end=f'format_errors: {reason}', error=reason)
                        break
                elif stats["format_errors"] > 5:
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
                command.update(memory=memory, memory_update=update)
                if memory_profile:
                    command['memory_profile'] = memory_profile
            if reviewing:
                command["intervention"] = {
                    "actor": actor, "version": version, "teacher": model, "proposal": proposal,
                    "steps_needed": obj["steps_needed"], "remaining": max_steps - len(executed),
                    **({"error_type": obj["error_type"]} if actor == "correction" else {}),
                    "evidence": obj.get("evidence"), "frame_sha256": hashlib.sha256(png).hexdigest(),
                    "state_sha256": state_digest(f"{task}:{seed}", len(executed), goal, executed, png, memory=memory,
                                                 memory_profile=memory_profile)}
            ev = send(json.dumps(command))
            if ev["event"] == "stale_frame":
                stats['stale_frames'] = stats.get('stale_frames', 0) + 1
                stats['last_stale'] = {k: ev[k] for k in ('step', 'action_type', 'rechecks') if k in ev}
                stale += 1
                if stale >= 3:
                    stats['end'] = 'device_frame_drift' if stats['runtime_backend'] == 'emulator' else 'stale_frame'
                    break
                continue  # re-observe and ask both models again; nothing was executed
            stale = 0
            stats["steps"] += 1
            if ev['event'] == 'runtime_failed':
                error = recorder_error(ev) if repair_proposals else ev.get('error', 'Emulator runtime failure')
                stats.update(end='recorder_failed', error=error)
                break
            if ev["event"] == "action_failed" or ev["event"] == "bad_json":
                stats["action_failed"] += 1
                if repair_proposals:
                    stats['error'] = recorder_error(ev)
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
                    if repair_proposals:
                        stats['error'] = 'runtime marked executed action invalid'
                    break
                memory = next_memory
                if repair_proposals:
                    consecutive_errors = 0  # Only a confirmed step counts as progress.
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
    """Keep actual task outcomes; let the backup redo unavailable teacher runs."""
    if stats.get("end") == "gateway_failed" or stats.get("blocked"):
        return False
    return not (stats["steps"] == 0 and stats["format_errors"] >= 5)


def with_fallback(primary, fallback, task, seed, out, max_steps, log, *, student=None, memory_protocol=False, memory_profile=None):
    """On refusal or gateway failure, redo the same task+seed with the backup teacher.

    Re-record from scratch. The new trace has to pass the same gates; only proposals rejected
    before dispatch may be corrected in place.
    """
    options = {"student": student} if student else {}
    if memory_protocol:
        options['memory_protocol'] = True
    if memory_profile:
        options['memory_profile'] = memory_profile
    stats = episode(primary, task, seed, out, max_steps, log, **options)
    if fallback and fallback != primary and not usable(stats):
        print(f'{task}:{seed}: {primary} {stats.get("end", "blocked")}; retry with {fallback}', flush=True)
        if memory_profile == wm.GATED and not student:
            options['repair_proposals'] = True
        backup = episode(fallback, task, seed, out, max_steps, log, **options)
        backup["fallback_from"] = primary
        return backup
    return stats


def student_owner(out: Path, requested: str | None) -> str | None:
    if requested is not None:
        return None if requested == 'public' else requested
    # Old in-flight runners predate --student-owner. Only accept a direct child
    # of the recorded runner, inside its own attempt directory.
    attempt = out.resolve()
    work = attempt.parent.parent.parent
    root = Path(os.environ.get('ALVAREZ_DATA_DIR', ROOT / 'var')).resolve() / 'rsi'
    if (work.parent == root and work.name.startswith('rsi_')
            and attempt.parent == work / 'recording' / 'attempts'
            and (work / 'record.pid').is_file()
            and (work / 'record.pid').read_text().strip() == str(os.getppid())):
        return work.name
    return None


LOCK = threading.Lock()
RULES = {}  # task -> extra prompt text from --rules

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--fallback", metavar="MODEL",
                   help="backup teacher for a refusal or gateway failure")
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--seed", type=int, nargs="+", default=[7])
    p.add_argument("--rules", nargs="*", default=[], metavar="TASK=FILE",
                   help="append FILE's text to the prompt for TASK (per-task recording rules)")
    p.add_argument("--out", type=Path, default=ROOT / "var/teacher-bench")
    p.add_argument("--max-steps", type=int, default=40)
    p.add_argument("--workers-per-model", type=int, default=2)
    p.add_argument("--memory", action="store_true", help="16-step thought-memory-action-v2")
    p.add_argument("--memory-profile", choices=[wm.GATED, wm.PATCH], help="structured memory contract for --memory")
    p.add_argument("--student-version", help="online base model for live same-state corrections on training seeds")
    p.add_argument('--student-owner', help='RSI round ID for a temporary student, or public')
    a = p.parse_args()
    if a.student_owner and not a.student_version:
        p.error('--student-owner requires --student-version')
    if a.memory_profile and not a.memory:
        p.error('--memory-profile requires --memory')
    student = None
    if a.student_version:
        from alvarezgui.config import Settings
        from alvarezgui.db import connect
        for seed in a.seed:
            require_training_seed(seed)
        with connect(Settings(_env_file=(ROOT / '.env', ROOT / 'var/platform.env'))) as connection:
            try:
                student = (a.student_version, deployment(connection, a.student_version,
                                                         owner=student_owner(a.out, a.student_owner)))
            except ValueError:
                # Endpoint withdrawn between the scheduler check and starting this child.
                sys.exit(75)
    a.out.mkdir(parents=True, exist_ok=True)
    for item in a.rules:
        task, _, file = item.partition("=")
        RULES[task] = Path(file).read_text()
    log = a.out / "results.jsonl"
    pools = {m: ThreadPoolExecutor(a.workers_per_model) for m in a.models}
    if a.fallback:
        pools.setdefault(a.fallback, ThreadPoolExecutor(a.workers_per_model))
        futures = [pools[m].submit(with_fallback, m, a.fallback, t, seed, a.out, a.max_steps, log, student=student, memory_protocol=a.memory,
                                   memory_profile=a.memory_profile)
                   for seed in a.seed for t in a.tasks for m in a.models]
    else:
        futures = [pools[m].submit(episode, m, t, seed, a.out, a.max_steps, log, student=student, memory_protocol=a.memory,
                                   memory_profile=a.memory_profile)
                   for seed in a.seed for t in a.tasks for m in a.models]
    for f in futures:
        f.result()
    sys.exit(0)
