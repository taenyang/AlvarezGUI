"""Build the desktop catalog from the pinned OSWorld official lists, not stray examples.

    .venv/bin/python scripts/build_osworld_task_set.py <checkout>/evaluation_examples/examples --official --write

The full list is checked even on a worker without Drive credentials. No task is executed here.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path

SETS_FILE = Path(__file__).resolve().parents[1] / "src/alvarezgui/node_agent/osworld_task_sets.json"


def select(tasks_dir: Path, domains: list[str] | None = None, limit: int | None = None) -> list[str]:
    entries = sorted(
        f"{path.parent.name}/{path.stem}"
        for path in tasks_dir.glob("*/*.json")
        if path.parent.name != "__pycache__" and (not domains or path.parent.name in domains)
    )
    return entries[:limit] if limit else entries


def supported(tasks_dir: Path, entries: list[str]) -> list[str]:
    from alvarezgui.node_agent import osworld_tasks as ow

    kept = []
    for entry in entries:
        try:
            task = ow.load_task(str(tasks_dir), *entry.split("/", 1))
            if (ow.evaluator_supported(task["evaluator"]) and ow.steps_supported(task.get("config"))
                    and not ow.requires_drive(task)):
                kept.append(entry)
        except ow.UnsupportedOsworldTask:
            continue
    return kept


def official_lists(tasks_dir: Path) -> tuple[list[str], list[str]]:
    def read(name: str) -> set[str]:
        data = json.loads((tasks_dir.parent / name).read_text(encoding="utf-8"))
        entries = [f"{domain}/{item}" for domain, ids in data.items() for item in ids]
        if not entries or len(entries) != len(set(entries)):
            raise ValueError(f"empty or duplicate entries in {name}")
        return set(entries)

    all_tasks = read("test_all.json")
    default = read("test_nogdrive.json")
    if not default <= all_tasks:
        raise ValueError("test_nogdrive is not a subset of test_all")
    return sorted(default), sorted(all_tasks - default)


def official(tasks_dir: Path) -> tuple[list[str], list[str]]:
    from alvarezgui.node_agent import osworld_tasks as ow

    default, drive = official_lists(tasks_dir)
    setup = ow.upstream_module("desktop_env.controllers.setup").SetupController
    for entry in default + drive:
        task = ow.load_task(str(tasks_dir), *entry.split("/", 1))
        evaluator = task["evaluator"]
        steps = (task.get("config") or []) + (evaluator.get("postconfig") or [])
        if not ow.steps_supported(steps) or not ow.evaluator_supported(evaluator):
            raise ValueError(f"unsupported setup or evaluator: {entry}")
        if ow.requires_drive(task) != (entry in drive):
            raise ValueError(f"Drive classification mismatch: {entry}")
        for step in steps:
            method = getattr(setup, f"_{step['type']}_setup")
            inspect.signature(method).bind(None, **step.get("parameters", {}))
        for key in ("result", "expected"):
            specs = evaluator.get(key)
            for spec in specs if isinstance(specs, list) else [specs]:
                if spec and spec["type"] == "local_file" and not (tasks_dir.parent.parent / spec["path"]).is_file():
                    raise FileNotFoundError(spec["path"])
    return default, drive


# A smoke run can reach the grader even when an input file is unusable. Remove this
# hold only after the upstream MP3 (currently a Google Drive HTML page) is repaired.
FIXTURE_HOLDS = frozenset({'multi_apps/3f05f3b9-29ba-4b6b-95aa-2204697ffc06'})


def pending_from_report(report: Path, entries: list[str]) -> list[str]:
    """Freeze the no-Drive failures. Never infer a pass from an absent or ambiguous row."""
    results: dict[str, bool] = {}
    for line in report.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        task = row["task"]
        if task in results:
            raise ValueError(f"duplicate smoke result: {task}")
        if not isinstance(row.get("ok"), bool) or row["ok"] != (row.get("stage") == "complete"):
            raise ValueError(f"inconsistent smoke result: {task}")
        results[task] = row["ok"]
    if set(results) != set(entries):
        raise ValueError("smoke report must cover exactly test_nogdrive.json")
    return [entry for entry in entries if not results[entry] or entry in FIXTURE_HOLDS]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("tasks_dir", type=Path)
    parser.add_argument("--purpose", choices=["eval", "train"], default="eval")
    parser.add_argument("--domain", action="append", help="restrict to a domain directory; repeatable")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--supported", action="store_true")
    parser.add_argument("--official", action="store_true", help="validate and split test_all and test_nogdrive")
    parser.add_argument("--report", type=Path, help="complete no-Drive smoke JSONL for the verified/pending split")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.report and not args.official:
        parser.error("--report requires --official")
    directory = args.tasks_dir.resolve()
    os.environ["ALVAREZ_OSWORLD_TASKS_DIR"] = str(directory)
    if args.official:
        if args.domain or args.limit or args.purpose != "eval" or args.supported:
            parser.error("--official validates the complete, unfiltered evaluation lists")
        entries, drive = official(directory)
        print(f"Static checks passed: {len(entries)} default + {len(drive)} Drive = {len(entries) + len(drive)}")
    else:
        entries = select(directory, args.domain, args.limit)
        if args.supported:
            entries = supported(directory, entries)
        drive = []
        print(json.dumps(entries, ensure_ascii=False, indent=2))
    if not entries:
        raise SystemExit(f"no task JSONs under {directory}")
    pending = pending_from_report(args.report, entries) if args.report else None
    if pending is not None:
        print(f"Verified: {len(entries) - len(pending)}; pending: {len(pending)} + {len(drive)} Drive")
    if args.write:
        if not args.official and not args.supported:
            parser.error("use --official or --supported to write a validated catalog")
        manifest = json.loads(SETS_FILE.read_text(encoding="utf-8"))
        if args.purpose == "eval":
            if pending is not None:
                manifest["pending"] = pending
            elif entries != manifest.get("eval") or drive != manifest.get("drive"):
                # A new task list cannot inherit verification from an older benchmark.
                manifest.pop("pending", None)
            manifest["drive"] = drive
        manifest[args.purpose] = entries
        SETS_FILE.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {len(entries)} tasks to {args.purpose} in {SETS_FILE}")


if __name__ == "__main__":
    main()
