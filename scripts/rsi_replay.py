"""Replay only original, complete episodes from the champion's published dataset ancestry."""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from audit_teacher_episodes import MAX_LENGTH_RATIO, MAX_MISTAKES, NON_VISUAL, action
from rsi_joint import image_path
from rsi_quality import eligible
from alvarezgui.node_agent.android_world_tasks import official_max_steps, parse_app_image
from alvarezgui.policy_training import validate_rows
from alvarezgui.rsi import POLICY


CONFIG = next(s["thresholds"] for s in POLICY["stages"] if s["key"] == "assemble")


def excluded_seed(seed: int) -> bool:
    for item in CONFIG["replay_excluded_seeds"].split(","):
        bounds = item.strip().split("-")
        if int(bounds[0]) <= seed <= int(bounds[-1]):
            return True
    return False


def budget_error(eid: str, rows: list[dict]) -> str | None:
    ratio = CONFIG["max_budget_ratio"]
    limit = int(official_max_steps(eid.rsplit(":", 1)[0]) * ratio)
    steps = sum(not r.get("mistake") for r in rows)
    return f"assemble: {steps} steps > budget {limit} ({ratio:g} x official)" if steps > limit else None


def _originals(rows: list[dict]) -> list[dict]:
    # v8 oversampled individual steps as ~dup1, whereas v15+ repeated whole episodes as #r1.
    steps = {}
    for row in rows:
        sid = row["step_id"]
        prev = steps.get(sid)
        if prev and {**prev, "id": row["id"]} != row:
            raise ValueError("conflicting steps")
        if not prev or row["id"] < prev["id"]:
            steps[sid] = row
    return [steps[sid] for sid in sorted(steps)]


def _check(eid: str, rows: list[dict]) -> str | None:
    task, seed = eid.rsplit(":", 1)
    if not eligible(eid, rows) or excluded_seed(int(seed)):
        return "excluded task/seed"
    if any(parse_app_image(r.get("app_image", "")) != (task, int(seed)) for r in rows):
        return "wrong task/seed"
    if budget_error(eid, rows):
        return "over budget"
    last = rows[-1]
    if (not last.get("done") or not last.get("reward", {}).get("success") or action(last).get("type") != "terminate"
            or any(r.get("done") or action(r).get("type") == "terminate" for r in rows[:-1])):
        return "unfinished or truncated"
    # The builder skips mistake targets, not their actions. A gap must be explained by real history.
    if last["step_id"] + 1 - len(rows) > MAX_MISTAKES or rows[0]["step_id"] < 0:
        return "missing steps"
    seen = {}
    for row in rows:
        sid = row["step_id"]
        history = row.get("history", [])
        if row.get("history_steps") != 8 or len(history) != min(8, sid):
            return "incomplete history"
        for i, prior in enumerate(history, sid - len(history)):
            if i in seen and prior != seen[i]:
                return "inconsistent history"
        target = json.loads(row["conversations"][-1]["content"])
        seen[sid] = target
        if not row.get("source") or not target.get("thought") or NON_VISUAL.search(target["thought"]):
            return "missing source or non-visual thought"
    validate_rows(rows, "thought-action-v1", algorithm="sft")
    if any(not image_path(r).is_file() for r in rows):
        return "missing image"
    return None


@dataclass
class ReplayPool:
    lineage: list[str] = field(default_factory=list)
    episodes: dict[str, list[dict]] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)
    rejected: dict[str, str] = field(default_factory=dict)
    tasks: set[str] = field(default_factory=set)
    shortest: dict[str, int] = field(default_factory=dict)

    def add(self, name: str, rows: list[dict], qc: dict | None) -> None:
        self.lineage.append(name)
        accepted = None
        if qc is not None:
            accepted = {a["episode_id"] for a in qc["added"] if a.get("gate1") in ("keep", "review", "fix")
                        and (a.get("human") or a.get("gate2")) in ("keep", "fix")}
            if name == "teacher-v15-cont":
                accepted.update(qc.get("kept_r7", []))
        groups = defaultdict(list)
        for row in rows:
            eid = row["episode_id"]
            if "#r" not in eid and (accepted is None or eid in accepted):
                groups[eid].append(row)
        if accepted is not None and accepted - groups.keys():
            raise ValueError(f"{name}: missing original episodes {sorted(accepted - groups.keys())}")
        for eid, group in groups.items():
            task = eid.rsplit(":", 1)[0]
            if eid in self.sources:
                continue  # newest approved copy wins
            self.sources[eid] = name
            if eligible(eid, group):
                self.tasks.add(task)
            try:
                original = _originals(group)
                reason = _check(eid, original)
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                reason = f"invalid episode: {exc}"[:160]
            if reason:
                self.rejected[eid] = reason
                continue
            self.episodes[eid] = original
            self.shortest[task] = min(self.shortest.get(task, len(original)), len(original))

    def sample(self, round_id: str) -> tuple[list[dict], dict]:
        by_task = defaultdict(list)
        for eid in sorted(self.episodes):
            by_task[eid.rsplit(":", 1)[0]].append(eid)
        selected = []
        for task, ids in by_task.items():
            count = max(1, round(len(ids) * CONFIG["replay_fraction"]))
            selected.extend(random.Random(f"{round_id}:{task}").sample(ids, count))
        rows = [r for eid in selected for r in self.episodes[eid]]
        report = {"lineage": self.lineage, "eligible": len(self.episodes), "tasks": len(by_task),
                  "eligible_by_task": {k: len(v) for k, v in by_task.items()}, "shortest": self.shortest,
                  "selected": {eid: self.sources[eid] for eid in selected},
                  "missing_tasks": sorted(self.tasks - by_task.keys()),
                  "excluded": dict(Counter(self.rejected.values())), "rejected": self.rejected}
        return rows, report


def load_pool(root: Path, base_name: str, base_rows: list[dict]) -> ReplayPool:
    """Only follow QC parent links. Never scan arbitrary runs, rolled-back branches or unrelated directories."""
    pool = ReplayPool()
    name = base_name
    while True:
        if not name or Path(name).name != name or name in (".", "..") or name in pool.lineage:
            raise ValueError(f"invalid/cyclic replay ancestry: {name}")
        directory = root / name
        if name == base_name:
            rows = base_rows
        else:
            with (directory / "train.jsonl").open() as file:
                rows = [json.loads(line) for line in file if line.strip()]
        if name in CONFIG["trusted_replay_roots"]:
            pool.add(name, rows, None)
            break
        qc = json.loads((directory / "qc.json").read_text())
        if qc["dataset_version"] != name or (qc.get("gate3") or {}).get("promote") is False:
            raise ValueError(f"untrusted replay ancestry: {name}")
        pool.add(name, rows, qc)
        name = qc["base"]["dataset_version"]
    for eid, original in list(pool.episodes.items()):
        if len(original) > MAX_LENGTH_RATIO * pool.shortest[eid.rsplit(":", 1)[0]]:
            pool.rejected[eid] = "exceeds historical length ratio"
            del pool.episodes[eid]
    return pool
