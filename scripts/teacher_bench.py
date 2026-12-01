"""Let API models act as the AndroidWorld teacher on identical tasks/seeds and compare them.

Each episode runs scripts/teach_android_world.py unchanged (same sandbox, recording and is_successful
grading); this script only replaces the human/Opus-in-the-loop with an API call per step.

    .venv/bin/python scripts/teacher_bench.py --models claude-opus-5-5 kimi-k3.1-pro gemini-4-argon \
        --tasks ExpenseDeleteSingle MarkorCreateFolder --seed 7 --out var/teacher-bench
"""
import argparse
import base64
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

GATEWAY = os.environ.get("TEACHER_GATEWAY", "http://ai-gateway.baidu-int.com")
KEY = os.environ["TEACHER_API_KEY"]
ROOT = Path(__file__).resolve().parents[1]

PROMPT = """You are an expert Android operator recording a demonstration for training a GUI agent.
Goal: {goal}

Previous steps (thought -> action):
{history}

The image is the current screen. Choose the single next action.
Coordinates are normalized to the screenshot: integers 0..999 on each axis, (0,0) top-left, (999,999) bottom-right.
Actions: {{"type":"tap","x":int,"y":int}}, {{"type":"long_press","x":int,"y":int}},
{{"type":"swipe","x1":int,"y1":int,"x2":int,"y2":int,"duration_ms":int}}, {{"type":"text","text":"..."}} (types into the focused field),
{{"type":"back"}}, {{"type":"home"}}, {{"type":"enter"}}, {{"type":"wait","duration_ms":int}},
{{"type":"terminate","reason":"done","answer":"..."}} (when the goal is complete; include "answer" only if the goal asks a question).
Reply with exactly one JSON object and nothing else: {{"thought":"<=30 words: what you see and intend","action":{{...}}}}"""


def _post(path, body, headers=None):
    req = urllib.request.Request(GATEWAY + path, json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {KEY}", **(headers or {})})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.load(r)
        except (urllib.error.URLError, TimeoutError) as exc:
            code = getattr(exc, "code", None)
            if code is not None and code < 500 and code != 429:
                raise RuntimeError(f"{code}: {exc.read()[:300]!r}") from exc
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"gateway kept failing for {path}")


def ask(model, prompt, png):
    img = base64.b64encode(png).decode()
    if model.startswith("claude"):
        d = _post("/v1/messages", {"model": model, "max_tokens": 4096, "messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img}},
            {"type": "text", "text": prompt}]}]}, {"anthropic-version": "2023-06-01"})
        return "".join(b.get("text", "") for b in d["content"] if b["type"] == "text"), d.get("usage", {})
    if model.startswith("gemini"):
        d = _post(f"/v1beta/models/{model}:generateContent", {"contents": [{"role": "user", "parts": [
            {"inline_data": {"mime_type": "image/png", "data": img}}, {"text": prompt}]}]})
        parts = d["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts if not p.get("thought")), d.get("usageMetadata", {})
    d = _post("/v1/chat/completions", {"model": model, "max_tokens": 16384, "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + img}}, {"type": "text", "text": prompt}]}]})
    return d["choices"][0]["message"]["content"] or "", d.get("usage", {})


def parse(text):
    s, e = text.find("{"), text.rfind("}")
    obj = json.loads(text[s:e + 1])
    if not isinstance(obj.get("action"), dict):
        raise ValueError("no action object")
    return obj


def episode(model, task, seed, out, max_steps, log):
    tag = model.replace("/", "_")
    work = out / tag
    work.mkdir(parents=True, exist_ok=True)
    fifo = Path(f"/tmp/tbench/{tag}-{task}-{seed}.in")
    fifo.parent.mkdir(exist_ok=True)
    fifo.unlink(missing_ok=True)
    os.mkfifo(fifo)
    proc = subprocess.Popen(
        [str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/teach_android_world.py"), "--env-file", "var/platform.env",
         "--task", task, "--seed", str(seed), "--out", str(work), "--commands", str(fifo)],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=open(work / f"{task}-{seed}.err", "w"), text=True)
    w = os.fdopen(os.open(fifo, os.O_RDWR), "w", buffering=1)  # O_RDWR: no block before teach opens it

    def event():
        for line in proc.stdout:
            if line.startswith("{"):
                return json.loads(line)
        return {"event": "exited"}

    def send(line):
        w.write(line + "\n")
        return event()

    stats = {"model": model, "task": task, "seed": seed, "steps": 0, "format_errors": 0, "invalid_actions": 0,
             "action_failed": 0, "api_seconds": 0.0, "usage": [], "solved": False, "end": "max_steps"}
    history = []
    try:
        ready = event()
        if ready.get("event") != "ready":
            stats["end"] = f"start_failed: {ready}"
            return stats
        goal = ready["instruction"]
        while stats["steps"] < max_steps:
            # A screenshot can fail transiently (adb hiccup); teach reports observe_failed and waits for
            # the next command, so ask again rather than letting the episode die on a missing frame.
            for _ in range(4):
                look = send("look")
                if "frame" in look:
                    break
                stats["observe_failed"] = stats.get("observe_failed", 0) + 1
            else:
                stats["end"] = "observe_failed"
                break
            png = Path(look["frame"]).read_bytes()
            prompt = PROMPT.format(goal=goal, history="\n".join(history[-20:]) or "(none)")
            t = time.time()
            try:
                text, usage = ask(model, prompt, png)
                stats["usage"].append(usage)
                obj = parse(text)
            except Exception as exc:  # A reply the teacher cannot use counts against it; the screen is asked again.
                stats["format_errors"] += 1
                stats["api_seconds"] += time.time() - t
                if stats["format_errors"] > 5:
                    stats["end"] = f"format_errors: {exc}"
                    break
                continue
            stats["api_seconds"] += time.time() - t
            ev = send(json.dumps({"thought": str(obj.get("thought", "")), "action": obj["action"]}))
            stats["steps"] += 1
            if ev["event"] == "action_failed" or ev["event"] == "bad_json":
                stats["action_failed"] += 1
                history.append(f"{obj.get('thought','')} -> {json.dumps(obj['action'])} (FAILED: {ev.get('error','')[:100]})")
                continue
            if ev["event"] != "step":
                stats["end"] = f"unexpected: {ev}"
                break
            stats["invalid_actions"] += ev["invalid"]
            history.append(f"{obj.get('thought','')} -> {json.dumps(obj['action'])}")
            if ev["done"]:
                stats["end"] = "done"
                break
            time.sleep(2)  # Let the UI settle before the next look.
        if stats["end"] != "done":
            w.write("quit\n")
        fin = event()
        while fin.get("event") not in ("finished", "quit", "exited"):
            fin = event()
        stats["solved"] = bool(fin.get("solved"))
        stats["mistake_free_steps"] = fin.get("steps")
    finally:
        w.close()
        try:
            proc.wait(timeout=180)
        except subprocess.TimeoutExpired:
            proc.kill()
        fifo.unlink(missing_ok=True)
        with log.open("a") as f, LOCK:
            f.write(json.dumps(stats) + "\n")
        print(json.dumps({k: stats[k] for k in ("model", "task", "solved", "steps", "format_errors", "end")}), flush=True)
    return stats


LOCK = threading.Lock()

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", type=Path, default=ROOT / "var/teacher-bench")
    p.add_argument("--max-steps", type=int, default=40)
    p.add_argument("--workers-per-model", type=int, default=2)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    log = a.out / "results.jsonl"
    pools = {m: ThreadPoolExecutor(a.workers_per_model) for m in a.models}
    futures = [pools[m].submit(episode, m, t, a.seed, a.out, a.max_steps, log) for t in a.tasks for m in a.models]
    for f in futures:
        f.result()
    sys.exit(0)
