"""One fresh desktop per no-Drive task. Smoke the environment, not model accuracy.

    .venv/bin/python scripts/check_osworld.py --task chrome/480bcfea --report var/ow.jsonl
    .venv/bin/python scripts/check_osworld.py --all --jobs 4 --report var/ow.jsonl

Loads the worker configuration but never connects to the queue or a model. The official
setup can download fixtures and visit websites. Reusing a report skips completed passes.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

from dotenv import dotenv_values

from alvarezgui.config import Settings
from alvarezgui.node_agent import osworld_tasks as ow
from alvarezgui.node_agent.factory import runtime_from_settings
from alvarezgui.node_agent.osworld import OsworldRuntime


def check(entry: str, env_file: Path, port: int) -> dict:
    settings = Settings(_env_file=(".env", env_file))
    os.environ["ALVAREZ_OSWORLD_TASKS_DIR"] = str(settings.osworld_tasks_dir)
    runtime = runtime_from_settings(settings)
    if not isinstance(runtime, OsworldRuntime):
        raise ValueError("expected an OSWorld worker env file")
    sid = "check-" + uuid.uuid4().hex[:16]
    started = time.monotonic()
    row = {"task": entry, "stage": "load", "ok": False, "guest_proxy": bool(runtime.config.guest_proxy)}
    with tempfile.TemporaryDirectory(prefix="osworld-", dir=Path("var")) as state:
        runtime = OsworldRuntime(replace(runtime.config, state_dir=Path(state), port_base=port, capacity=1))
        try:
            task = ow.load_task(str(settings.osworld_tasks_dir), *entry.split("/"))
            if ow.requires_drive(task):
                raise ValueError("Drive tasks are not allowed in smoke checks")
            row["stage"] = "boot"
            boot = time.monotonic()
            runtime.create(sid)
            try:
                row["boot_seconds"] = round(time.monotonic() - boot, 2)
                row["boot_mode"] = "template" if sid in runtime.restored else "cold"
                row["stage"] = "setup"
                runtime.initialize_task(sid, "osworld", f"osworld:{entry}", "")
                row["stage"] = "observe"
                observation = runtime.observe(sid)
                row["resolution"] = [observation["screen_width"], observation["screen_height"]]
                row["stage"] = "action"
                result = runtime.execute(sid, {"type": "hotkey", "keys": ["shift"]})
                if result["reward"]["invalid_action"]:
                    raise RuntimeError("guest rejected Shift")
                row["stage"] = "grade"
                impossible = task["evaluator"]["func"] == "infeasible"
                result = runtime.execute(sid, {"type": "infeasible" if impossible else "terminate"})
                row["score"] = result["reward"]["total"]
                if not result["done"] or not 0 <= row["score"] <= 1 or (impossible and row["score"] != 1):
                    raise RuntimeError("unexpected terminal result")
                if not impossible and row["score"] == 1:
                    row["stage"] = "review"
                    raise RuntimeError("full credit without solving; check initial state and evaluator")
                row["stage"] = "teardown"
            finally:
                runtime.destroy(sid)
            row.update(stage="complete", ok=True)
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"[:280]
    row["seconds"] = round(time.monotonic() - started, 1)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--failed-from", type=Path, help="retry only failures from a previous JSONL report")
    selection.add_argument("--all", action="store_true")
    selection.add_argument("--tabs-only", action="store_true", help="recheck tasks that navigate in Chrome")
    selection.add_argument("--task", action="append", help="unique domain/id prefix")
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--port-base", type=int, default=27200)
    parser.add_argument("--env-file", type=Path, default=Path("var/osworld.env"))
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    node = dotenv_values(args.env_file).get("PLAYWRIGHT_NODEJS_PATH")
    if node:
        os.environ.setdefault("PLAYWRIGHT_NODEJS_PATH", node)
    entries = ow.no_drive_tasks()
    if args.failed_from:
        if args.report.resolve() == args.failed_from.resolve():
            parser.error("write retries to a separate report")
        previous = {row["task"]: row for row in map(json.loads, args.failed_from.read_text().splitlines())}
        entries = [entry for entry in entries if entry in previous and not previous[entry]["ok"]]
    if args.tabs_only:
        directory = str(Settings(_env_file=(".env", args.env_file)).osworld_tasks_dir)
        def opens_tabs(entry: str) -> bool:
            task = ow.load_task(directory, *entry.split("/"))
            steps = (task.get("config") or []) + (task["evaluator"].get("postconfig") or [])
            return any(step["type"] == "chrome_open_tabs" for step in steps)

        entries = [entry for entry in entries if opens_tabs(entry)]
    selected = []
    for prefix in args.task or []:
        matches = [entry for entry in entries if entry.startswith(prefix)]
        if len(matches) != 1:
            parser.error(f"{prefix} matched {len(matches)} tasks")
        selected.extend(matches)
    done = set()
    if args.report.exists():
        for line in args.report.read_text().splitlines():
            row = json.loads(line)
            if row["ok"]:
                done.add(row["task"])
    pending = [entry for entry in dict.fromkeys(selected or entries) if entry not in done]
    if args.port_base < 1024 or args.port_base + len(pending) * 3 > 65536:
        parser.error("invalid port range")
    failures = 0
    with args.report.open("a", encoding="utf-8") as report, ProcessPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(check, entry, args.env_file, args.port_base + 3 * index)
                   for index, entry in enumerate(pending)]
        for future in as_completed(futures):
            row = future.result()
            print(json.dumps(row, ensure_ascii=False), file=report, flush=True)
            print(row["task"], row["stage"], row["seconds"], flush=True)
            failures += not row["ok"]
    print(f"{len(pending)} checked, {failures} failed")
    raise SystemExit(int(bool(failures)))


if __name__ == "__main__":
    main()
