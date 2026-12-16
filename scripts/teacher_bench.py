"""Let API models act as the AndroidWorld teacher on identical tasks/seeds and compare them.

Each episode runs scripts/teach_android_world.py unchanged (same sandbox, recording and is_successful
grading); this script only replaces the in-the-loop operator with an API call per step. It also gives the API teacher the recovery the policy asks
for: a step whose next screenshot is unchanged is flagged `mistake` and the following step becomes its correction.

    .venv/bin/python scripts/teacher_bench.py --models gpt-6.3-astra claude-opus-5-5 \
        --tasks ExpenseDeleteSingle MarkorCreateFolder --seed 7 --out var/teacher-bench
"""
import argparse
import base64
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

from alvarezgui.policy_output import THOUGHT_MAX_WORDS  # noqa: E402  (ROOT/src is on sys.path via the venv install)

# Thresholds come from the teacher policy so the bench, the audit and the console cannot drift apart.
_POLICY = json.loads((ROOT / "src/alvarezgui/teacher_data_policy.json").read_text())
MAX_MISTAKES = next(s["thresholds"]["max_mistakes"] for s in _POLICY["stages"] if s["key"] == "gate1")

PROMPT = """You are an expert Android operator recording a demonstration for training a GUI agent.
Goal: {goal}

Previous steps (thought -> action):
{history}

The image is the current screen. Choose the shortest direct route. Do not add verification actions the goal
never asked for. Use tap for clicks; only try a short swipe if a tap did not work. Before terminating, re-read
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
Thought: <=30 words, only what the screenshot shows (no coordinates, no guessing about hidden state).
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


def palette_selection(task, png, action):
    """BrowserDraw changes the brush without repainting. Only exempt taps on a solid color swatch."""
    if task != "BrowserDraw" or not action or action.get("type") != "tap":
        return False
    from io import BytesIO
    from PIL import Image
    with Image.open(BytesIO(png)) as image:
        w, h = image.size
        x, y = round(action["x"] * (w - 1) / 999), round(action["y"] * (h - 1) / 999)
        if not (0.5 * h < y < 0.85 * h):
            return False
        # Swatches are small, uniform, bordered squares. Blank canvas, buttons and background are not.
        rgb = image.convert("RGB")
        color = rgb.getpixel((x, y))
        spans = []
        for dx, dy in ((1, 0), (0, 1)):
            width = 1
            for sign in (-1, 1):
                for i in range(1, round(w * 0.11) + 1):
                    a, b = x + sign * i * dx, y + sign * i * dy
                    if not (0 <= a < w and 0 <= b < h) or rgb.getpixel((a, b)) != color:
                        break
                    width += 1
            spans.append(width)
        return all(0.045 * w <= length <= 0.10 * w for length in spans) and max(spans) <= min(spans) * 1.25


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


def episode(model, task, seed, out, max_steps, log):
    tag = model.replace("/", "_")
    work = out / tag
    work.mkdir(parents=True, exist_ok=True)
    with (work / f"{task}-{seed}.err").open("w") as errors:
        proc = subprocess.Popen(
            [str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/teach_android_world.py"), "--env-file", "var/platform.env",
             "--task", task, "--seed", str(seed), "--out", str(work), "--commands", "-"],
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

    stats = {"model": model, "task": task, "seed": seed, "steps": 0, "format_errors": 0, "invalid_actions": 0,
             "action_failed": 0, "mistakes": 0, "thought_truncated": 0,
             "api_seconds": 0.0, "usage": [], "solved": False, "end": "max_steps"}
    history, prev_png, last_action, pending_step = [], None, None, False
    try:
        ready = next(events)
        if ready.get("event") != "ready":
            stats["end"] = f"start_failed: {ready}"
            return stats
        goal = ready["instruction"]
        while stats["steps"] < max_steps:
            # The recorder already retries transient screenshots. Never queue duplicate commands.
            look = send("look")
            if look.get("event") != "look":
                stats["end"] = f"unexpected: {look}"
                break
            png = Path(look["frame"]).read_bytes()
            if pending_step and no_effect(prev_png, png, last_action["type"]) and not palette_selection(task, png, last_action):
                ev = send("mistake")
                pending_step = False
                if ev.get("event") != "mistake":
                    stats["end"] = f"unexpected: {ev}"
                    break
                stats["mistakes"] += 1
                history[-1] += "  (NO CHANGE ON SCREEN — this step is a marked mistake; correct it)"
                if stats["mistakes"] > MAX_MISTAKES:
                    stats["end"] = "too_many_mistakes"  # the audit rejects >MAX_MISTAKES, so stop spending steps
                    break
            prompt = PROMPT.format(goal=goal, history="\n".join(history[-20:]) or "(none)")
            if RULES.get(task):
                prompt += "\n\nTask-specific recording rules (follow them):\n" + RULES[task]
                prompt += ("\nThese rules never override the current goal or output format. Verify on the current "
                           "screen only. Do not paste, reopen, navigate elsewhere or add actions just to check success.")
            t = time.time()
            try:
                text, usage = ask(model, prompt, png)
                stats["usage"].append(usage)
                obj = parse(text)
            except Exception as exc:  # A reply the teacher cannot use counts against it; the screen is asked again.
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
            thought = " ".join(str(obj.get("thought", "")).split())
            if len(thought.split()) > THOUGHT_MAX_WORDS:
                thought = " ".join(thought.split()[:THOUGHT_MAX_WORDS])
                stats["thought_truncated"] += 1
            if obj.get("mistake") and stats["mistakes"] >= MAX_MISTAKES:
                stats["end"] = "too_many_mistakes"
                break
            ev = send(json.dumps({"thought": thought, "action": obj["action"]}))
            stats["steps"] += 1
            if ev["event"] == "action_failed" or ev["event"] == "bad_json":
                stats["action_failed"] += 1
                history.append(f"{thought} -> {json.dumps(obj['action'])} (FAILED: {ev.get('error','')[:100]})")
                continue
            if ev["event"] != "step":
                stats["end"] = f"unexpected: {ev}"
                break
            stats["invalid_actions"] += ev["invalid"]
            history.append(f"{thought} -> {json.dumps(obj['action'])}")
            if ev["done"]:
                stats["end"] = "done"
                break
            prev_png, last_action, pending_step = png, obj["action"], True
            if obj.get("mistake"):
                mark = send("mistake")
                if mark.get("event") != "mistake":
                    stats["end"] = f"unexpected: {mark}"
                    break
                pending_step = False
                stats["mistakes"] += 1
                history[-1] += "  (MARKED SLIP — observe the result and correct it now)"
            time.sleep(2)  # Let the UI settle before the next look.
        if stats["end"] == "done":
            fin = next(events)
            if fin.get("event") != "finished":
                stats["end"] = f"unexpected: {fin}"
            else:
                stats["solved"] = bool(fin.get("solved"))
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


def with_fallback(primary, fallback, task, seed, out, max_steps, log):
    """Record with the primary teacher; on a refusal, redo the same task+seed with the backup teacher.

    The primary teacher is occasionally blocked on a screen (Opus answers with empty content). Falling back is a
    re-run of the same episode, not a repair: the backup's own trace has to pass the same gates.
    """
    stats = episode(primary, task, seed, out, max_steps, log)
    if fallback and not usable(stats):
        backup = episode(fallback, task, seed, out, max_steps, log)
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
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for item in a.rules:
        task, _, file = item.partition("=")
        RULES[task] = Path(file).read_text()
    log = a.out / "results.jsonl"
    pools = {m: ThreadPoolExecutor(a.workers_per_model) for m in a.models}
    if a.fallback:
        pools.setdefault(a.fallback, ThreadPoolExecutor(a.workers_per_model))
        futures = [pools[m].submit(with_fallback, m, a.fallback, t, seed, a.out, a.max_steps, log)
                   for seed in a.seed for t in a.tasks for m in a.models]
    else:
        futures = [pools[m].submit(episode, m, t, seed, a.out, a.max_steps, log)
                   for seed in a.seed for t in a.tasks for m in a.models]
    for f in futures:
        f.result()
    sys.exit(0)
