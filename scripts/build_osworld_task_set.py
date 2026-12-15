"""List tasks from a pinned OSWorld checkout into osworld_task_sets.json.

    .venv/bin/python scripts/build_osworld_task_set.py <checkout>/evaluation_examples/examples \
        --purpose eval --limit 10 --write

The manifest is what the console and every worker agree on; the task JSONs themselves stay in the
checkout (ALVAREZ_OSWORLD_TASKS_DIR on both the control plane and the worker).
"""

from __future__ import annotations

import argparse
import json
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
    """Keep only tasks this runtime can set up and grade; the rest would fail at initialize."""
    from alvarezgui.node_agent import osworld_tasks

    kept = []
    for entry in entries:
        domain, example_id = entry.split("/", 1)
        try:
            task = osworld_tasks.load_task(str(tasks_dir), domain, example_id)
        except osworld_tasks.UnsupportedOsworldTask:
            continue
        if (osworld_tasks.evaluator_supported(task.get("evaluator"))
                and osworld_tasks.steps_supported(task.get("config"))):
            kept.append(entry)
    return kept


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("tasks_dir", type=Path)
    parser.add_argument("--purpose", choices=["eval", "train"], default="eval")
    parser.add_argument("--domain", action="append", help="restrict to a domain directory; repeatable")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--supported", action="store_true",
                        help="drop tasks whose setup steps or evaluator this runtime does not implement")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()

    entries = select(args.tasks_dir, args.domain, args.limit)
    if args.supported:
        entries = supported(args.tasks_dir, entries)
    if not entries:
        raise SystemExit(f"no task JSONs under {args.tasks_dir}")
    print(json.dumps(entries, ensure_ascii=False, indent=2))
    if args.write:
        manifest = json.loads(SETS_FILE.read_text(encoding="utf-8"))
        manifest[args.purpose] = entries
        SETS_FILE.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {len(entries)} tasks to {args.purpose} in {SETS_FILE}")


if __name__ == "__main__":
    main()
