"""Deterministic gates shared by the RSI replacement planner and final assembly."""
from __future__ import annotations

import hashlib
from collections import defaultdict
from itertools import combinations

from audit_teacher_episodes import MAX_LENGTH_RATIO, audit
from build_teacher_dataset import fold
from rsi_joint import fingerprint, image_path
from alvarezgui.node_agent.android_world_tasks import DOCKER_TASKS, EVAL_SEEDS, parse_app_image
from alvarezgui.policy_output import THOUGHT_MAX_WORDS
from alvarezgui.rsi import RECORD


def eligible(eid: str, rows: list[dict]) -> bool:
    task, seed = eid.rsplit(":", 1)
    return (task not in DOCKER_TASKS and int(seed) not in EVAL_SEEDS and
            all(not r.get("app_image") or parse_app_image(r["app_image"]) == (task, int(seed)) for r in rows))


def post_audit(eid: str, rows: list[dict]) -> dict:
    # Audit both the original spelling and the actual ASCII string used by the trainer.
    for row in rows:
        text = fold(row["thought"]).strip()
        if not text or len(text.split()) > THOUGHT_MAX_WORDS:
            return {"verdict": "reject", "issues": [f"invalid thought at step {row['step_id']}"]}
    report = audit({eid: rows})[eid]
    if report["verdict"] not in ("reject", "fix"):
        report = audit({eid: [{**r, "thought": fold(r["thought"])} for r in rows]})[eid]
    return report


def _frames(rows: list[dict]) -> tuple[bytes, ...]:
    return tuple(hashlib.sha256(image_path(r).read_bytes()).digest() for r in rows)


def has_recovery(rows: list[dict]) -> bool:
    return any(r.get("mistake") and rows[i + 1].get("corrects_step") == r["step_id"]
               for i, r in enumerate(rows[:-1]))


def _template(item: dict) -> tuple:
    recovery = item.get("recovery") or {}
    return (item["entry_variant"], item["skill_template"], recovery.get("recovery_template"))


def _choose(new, old, items, plans, dropped):
    """At most nine candidates per task. Optimize coverage before length, not first-come first-served."""
    frames = {eid: _frames(rows) for eid, rows in {**old, **new}.items()}
    templates = {eid: _template(item) for eid, item in items.items()}
    lanes, candidates = {}, []
    for eid, rows in sorted(new.items()):
        item = items[eid]
        marked = any(r.get("mistake") for r in rows)
        lanes[eid] = "recovery" if marked else "clean"
        twin = next((k for k in old if frames[k] == frames[eid] or templates[k] == templates[eid]), None)
        if not item["relevant"]:
            dropped[eid] = "does not demonstrate diagnosed skill"
        elif marked and not (has_recovery(rows) and item.get("recovery")):
            dropped[eid] = "slip does not address diagnosed recovery"
        elif twin:
            dropped[eid] = f"template duplicate of {twin}"
        else:
            candidates.append(eid)
    best, score = (), ()
    for n in range(1, min(sum(plans.values()), len(candidates)) + 1):
        for subset in combinations(candidates, n):
            recovery = sum(lanes[k] == "recovery" for k in subset)
            clean = n - recovery
            if clean > plans["clean"] or recovery > plans["recovery"]:
                continue
            if len({frames[k] for k in subset}) != n or len({templates[k] for k in subset}) != n:
                continue
            entries = len({items[k]["entry_variant"] for k in subset})
            qualifies = entries >= RECORD["min_variants"] and clean > 0 and recovery == plans["recovery"]
            rank = (qualifies, n, entries, recovery, -sum(len(new[k]) for k in subset))
            if rank > score:
                best, score = subset, rank
    for eid in candidates:
        if eid not in best:
            twin = next((k for k in best if frames[k] == frames[eid] or templates[k] == templates[eid]), None)
            dropped[eid] = f"template duplicate of {twin}" if twin else "quota filled by better coverage"
    return {k: new[k] for k in best}


def select_variants(candidates: dict, base_rows: list[dict], targets: list[dict], *, enforce: bool,
                    joint: dict, reviewer=None) -> tuple[dict, dict, dict]:
    """Select complete, diverse task plans. In preview, also report partial coverage for refill."""
    base = defaultdict(list)
    tasks = {t["task"] for t in targets}
    for row in base_rows:
        eid = row["episode_id"]
        if "#r" not in eid and eid.rsplit(":", 1)[0] in tasks:
            base[eid].append(row)
    for rows in base.values():
        rows.sort(key=lambda r: r["step_id"])
    selected, dropped, coverage = {}, {}, {}
    for target in targets:
        task = target["task"]
        new = {eid: rows for eid, rows in candidates.items() if eid.rsplit(":", 1)[0] == task}
        old = {eid: rows for eid, rows in base.items() if eid.rsplit(":", 1)[0] == task and eligible(eid, rows)}
        shortest = min((len(r) for r in [*old.values(), *new.values()]), default=0)
        for eid in list(new):
            if eid in old:
                dropped[eid] = "duplicate base episode"
            elif len(new[eid]) > shortest * MAX_LENGTH_RATIO:
                dropped[eid] = f"longer than {MAX_LENGTH_RATIO} × shortest {shortest}"
            else:
                continue
            del new[eid]
        plans = {"recovery": target.get("recovery_count", int(bool(target.get("recovery"))))}
        plans["clean"] = target["seeds"] - plans["recovery"]
        if not (0 <= plans["recovery"] <= 2 and plans["clean"] >= 1):
            raise ValueError(f"{task}: invalid clean/recovery counts")
        counts = {"clean": 0, "recovery": 0}
        kept, entries = {}, set()
        report = joint.get(task, {})
        pending = False
        if new:
            key = fingerprint(target, old, new)
            if report.get("fingerprint") != key or not report.get("episodes"):
                report = reviewer(target, old, new) if reviewer else {}
                joint[task] = {**report, "fingerprint": key}
            items = report.get("episodes", {})
            pending = items.keys() != old.keys() | new.keys()
            if pending:
                dropped.update(dict.fromkeys(new, "joint review missing or stale"))
            else:
                kept = _choose(new, old, items, plans, dropped)
                entries = {items[eid]["entry_variant"] for eid in kept}
                for rows in kept.values():
                    counts["recovery" if has_recovery(rows) else "clean"] += 1
        need = {k: plans[k] - counts[k] for k in plans}
        if len(entries) < RECORD["min_variants"] and not sum(need.values()):
            need["clean"] = RECORD["min_variants"] - len(entries)
        coverage[task] = {"variants": len(entries), "episodes": len(kept), "recoveries": counts["recovery"], "clean": counts["clean"],
                          "need": sum(need.values()), "missing": need, "shortest": shortest, "pending_joint": pending}
        if enforce and sum(need.values()):
            dropped.update(dict.fromkeys(kept, "insufficient variants or missing recovery"))
        else:
            selected.update(kept)
    return selected, dropped, coverage
