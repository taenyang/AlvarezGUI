"""Gate 1 for teacher episodes: automatic checks before an episode may enter an SFT dataset.

    .venv/bin/python scripts/audit_teacher_episodes.py \
        --root var/teacher-opus --root var/teacher-v12-clean \
        --include /ainf-cfs/.../teacher-v9-thought/train.jsonl --include .../teacher-v12-thought/train.jsonl \
        --exclude /ainf-cfs/.../teacher-v8-thought/train.jsonl --output var/audit-new-episodes.json

Later --root wins for the same episode. Verdicts: reject (re-record), fix (rewrite thoughts),
review (needs a human look at the screenshots), keep. Gate 2 (semantic review) is manual.
"""
import argparse
import itertools
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_teacher_dataset import load

# Thresholds live in the policy the console shows, so the two cannot drift apart.
POLICY = json.loads((Path(__file__).resolve().parents[1] / "src/alvarezgui/teacher_data_policy.json").read_text())
_GATE1 = next(stage["thresholds"] for stage in POLICY["stages"] if stage["key"] == "gate1")
NON_VISUAL = re.compile(_GATE1["non_visual_pattern"], re.I)
MAX_MISTAKES = _GATE1["max_mistakes"]
MAX_REPEAT = _GATE1["max_repeat"]                # identical consecutive actions (thought ignored)
MAX_LENGTH_RATIO = _GATE1["max_length_ratio"]    # vs. the median successful episode of the same task
DUP_JACCARD = _GATE1["dup_jaccard"]              # thought-word overlap with another episode of the same task


def action(row):
    parsed = json.loads(row["conversations"][-1]["content"])
    return {k: v for k, v in parsed.items() if k != "thought"}


def words(rows):
    return {w for row in rows if not row.get("mistake") for w in re.findall(r"[a-z]+", row.get("thought", "").lower())}


def audit(episodes):
    """{episode_id: rows} -> {episode_id: {"verdict", "issues", ...}}."""
    by_task = defaultdict(dict)
    for eid, rows in episodes.items():
        by_task[eid.rsplit(":", 1)[0]][eid] = rows
    report = {}
    for task, members in by_task.items():
        ok = lambda rows: rows[-1]["done"] and rows[-1]["reward"].get("success")
        lengths = [len(r) for r in members.values() if ok(r)]
        typical = statistics.median(lengths) if lengths else None
        vocab = {eid: words(rows) for eid, rows in members.items()}
        for eid, rows in members.items():
            issues = []
            reject = lambda msg: issues.append(("reject", msg))
            if not ok(rows):
                reject("not an oracle success")
            if action(rows[-1])["type"] != "terminate":
                reject("does not end with terminate")
            if any(not row.get("thought", "").strip() for row in rows):
                reject("empty thought")
            mistakes = [row["step_id"] for row in rows if row.get("mistake")]
            if len(mistakes) > MAX_MISTAKES:
                reject(f"{len(mistakes)} mistakes {mistakes}")
            if typical and len(rows) > MAX_LENGTH_RATIO * typical:
                reject(f"{len(rows)} steps > {MAX_LENGTH_RATIO}x median {typical}")
            keys = [json.dumps(action(row), sort_keys=True) for row in rows]
            run = max(len(list(g)) for _, g in itertools.groupby(keys))
            if run >= MAX_REPEAT:
                issues.append(("review", f"same action {run}x in a row"))
            leaks = [row["step_id"] for row in rows if NON_VISUAL.search(row.get("thought", ""))]
            if leaks:
                issues.append(("fix", f"non-visual thought at steps {leaks}"))
            twins = [other for other, v in vocab.items() if other != eid and vocab[eid] | v
                     and len(vocab[eid] & v) / len(vocab[eid] | v) >= DUP_JACCARD]
            if twins:
                issues.append(("review", f"near-template of {sorted(twins)}"))
            severities = {s for s, _ in issues}
            verdict = next((s for s in ("reject", "fix", "review") if s in severities), "keep")
            report[eid] = {"verdict": verdict, "steps": len(rows), "mistakes": len(mistakes),
                           "issues": [f"{s}: {m}" for s, m in issues]}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, action="append", required=True, help="teacher dir; later wins")
    parser.add_argument("--include", type=Path, action="append", default=[], help="audit episodes in these datasets")
    parser.add_argument("--exclude", type=Path, action="append", default=[], help="skip episodes in these datasets")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    episodes = {}
    for root in args.root:
        episodes.update(load(root))
    ids = lambda paths: {json.loads(line)["episode_id"] for p in paths for line in p.open() if line.strip()}
    wanted = (ids(args.include) if args.include else set(episodes)) - ids(args.exclude)
    missing = sorted(wanted - set(episodes))
    report = audit({eid: episodes[eid] for eid in wanted & set(episodes)})
    for eid in sorted(report):
        r = report[eid]
        print(f"{r['verdict']:7s} {eid:50s} {r['steps']:3d} steps  " + "; ".join(r["issues"]))
    counts = {v: sum(r["verdict"] == v for r in report.values()) for v in ("keep", "review", "fix", "reject")}
    print(counts, f"missing raw trajectory: {missing}" if missing else "")
    if args.output:
        args.output.write_text(json.dumps({"counts": counts, "missing": missing, "episodes": report},
                                          ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
