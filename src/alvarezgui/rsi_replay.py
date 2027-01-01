"""Replay only original, complete episodes from the champion's published dataset ancestry."""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from alvarezgui.config import canonical_backend
from alvarezgui.h800_launcher import to_cfs
from alvarezgui.node_agent.android_world_tasks import DOCKER_TASKS, EVAL_SEEDS, NOOP_EVAL_TASKS
from alvarezgui.node_agent.android_world_tasks import official_max_steps, parse_app_image, runtime_for_task, TRAIN_SEEDS
from alvarezgui import working_memory as wm
from alvarezgui.policy_training import validate_rows
from alvarezgui.rsi_policy import ASSEMBLE as CONFIG, GATE1, excluded_seed

MAX_MISTAKES = GATE1['max_mistakes']
NON_VISUAL = re.compile(GATE1['non_visual_pattern'], re.I)


def base_training_run(connection, version: str) -> dict | None:
    """Use the same model lineage for replay and recipe selection, including merged aliases."""
    source = connection.execute(
        "SELECT metrics->>'merged_from' AS merged_from FROM model_versions WHERE version = %s", (version,),
    ).fetchone()
    origin = (source and source['merged_from']) or version.removesuffix('-merged')
    for candidate in dict.fromkeys((version, origin, origin.removesuffix('-final'))):
        run = connection.execute(
            """SELECT dataset_version, run_id, algorithm, status, config FROM training_runs WHERE run_id = COALESCE(
                   (SELECT run_id FROM model_versions WHERE version = %s), %s)""", (candidate, candidate),
        ).fetchone()
        if run and run['dataset_version']:
            return run
    return None


def base_dataset(connection, version: str, root: Path) -> tuple[str, list[dict]]:
    run = base_training_run(connection, version)
    if not run:
        raise ValueError(f'找不到底座 {version} 的训练数据集')
    name = run['dataset_version']
    if Path(name).name != name or name in ('.', '..'):
        raise ValueError('invalid training dataset version')
    with (root / name / 'train.jsonl').open() as stream:
        return name, [json.loads(line) for line in stream if line.strip()]


def action(row: dict) -> dict:
    return json.loads(row['conversations'][-1]['content'])


def image_path(row: dict) -> Path:
    image = Path(row["image"])
    return image if image.is_file() else to_cfs(str(image))


def eligible(eid: str, rows: list[dict]) -> bool:
    task, seed = eid.rsplit(":", 1)
    backend = runtime_for_task(task)
    if task in DOCKER_TASKS and (int(seed) not in TRAIN_SEEDS or any(not r.get('runtime_backend') for r in rows)):
        return False  # Do not manufacture Emulator provenance for legacy data.
    return (task not in NOOP_EVAL_TASKS and int(seed) not in EVAL_SEEDS and
            all(canonical_backend(r.get('runtime_backend', backend)) == backend and
                parse_app_image(r.get('app_image', '')) == (task, int(seed)) for r in rows))


def budget_error(eid: str, rows: list[dict]) -> str | None:
    ratio = CONFIG["max_budget_ratio"]
    limit = int(official_max_steps(eid.rsplit(":", 1)[0]) * ratio)
    # IDs are zero-based execution indices. Prefixes and skipped mistakes cost
    # real actions; training copies do not. The final terminate also costs one.
    steps = max(r["step_id"] for r in rows) + 1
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


def _check(eid: str, rows: list[dict], mistakes: list[int] | None = None) -> str | None:
    task, seed = eid.rsplit(":", 1)
    if not eligible(eid, rows) or excluded_seed(int(seed)):
        return "excluded task/seed"
    if budget_error(eid, rows):
        return "over budget"
    last = rows[-1]
    if (not last.get("done") or not last.get("reward", {}).get("success") or action(last).get("type") != "terminate"
            or any(r.get("done") or action(r).get("type") == "terminate" for r in rows[:-1])):
        return "unfinished or truncated"
    # The builder skips mistake targets, not their actions. A gap must be explained by real history.
    if mistakes is not None:
        if (last["step_id"] >= official_max_steps(task) or
                set(range(last["step_id"] + 1)) - {r["step_id"] for r in rows} != set(mistakes)):
            return "invalid raw history"
    elif last["step_id"] + 1 - len(rows) > MAX_MISTAKES or rows[0]["step_id"] < 0:
        return "missing steps"
    fmt = rows[0].get('output_format')
    if fmt not in ('thought-action-v1', wm.FORMAT):
        return 'unsupported replay protocol'
    window = wm.WINDOW if fmt == wm.FORMAT else 8
    seen = {}
    for row in rows:
        sid = row["step_id"]
        history = row.get("history", [])
        if row.get("history_steps") != window or len(history) != min(window, sid):
            return "incomplete history"
        for i, prior in enumerate(history, sid - len(history)):
            if i in seen and prior != seen[i]:
                return "inconsistent history"
        target = json.loads(row["conversations"][-1]["content"])
        memory_key = wm.output_key(row.get('memory_profile'))
        seen[sid] = {k:v for k,v in target.items() if k != memory_key}
        if not row.get("source") or not target.get("thought") or (mistakes is None and NON_VISUAL.search(target["thought"])):
            return "missing source or non-visual thought"
    validate_rows(rows, fmt, algorithm="sft")
    if any(not image_path(r).is_file() for r in rows):
        return "missing image"
    return None


@dataclass
class ReplayPool:
    lineage: list[str] = field(default_factory=list)
    episodes: dict[str, list[dict]] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)
    origins: dict[str, dict] = field(default_factory=dict)
    rejected: dict[str, str] = field(default_factory=dict)
    tasks: set[str] = field(default_factory=set)
    shortest: dict[str, int] = field(default_factory=dict)
    holdout: set[str] = field(default_factory=set)

    @property
    def reserved(self) -> set[str]:
        # A held-out seed cannot be re-recorded as a new demonstration either.
        return self.sources.keys() | self.holdout

    def add(self, name: str, rows: list[dict], qc: dict | None) -> None:
        self.lineage.append(name)
        accepted = None
        raw = {}
        if qc is not None:
            if qc.get("selection") == "raw-v1":
                for item in qc["added"]:
                    eid = item["episode_id"]
                    prefix = item.get("student_prefix_steps", 0)
                    correction = qc.get("corrections", {}).get(eid)
                    if (type(prefix) is not int or not 0 <= prefix < official_max_steps(eid.rsplit(":", 1)[0])
                            or (prefix and not correction) or (correction and correction["step_id"] != prefix)):
                        raise ValueError(f"{name}: inconsistent student prefix for {eid}")
                    raw[eid] = [*range(prefix), *item["mistakes"]]
                accepted = set(raw)
            else:
                accepted = {a["episode_id"] for a in qc["added"] if a.get("gate1") in ("keep", "review", "fix")
                            and (a.get("human") or a.get("gate2")) in ("keep", "fix")}
            if name == "teacher-v15-cont":
                accepted.update(qc.get("kept_r7", []))
        metadata = {a["episode_id"]: a for a in qc["added"]} if qc else {}
        groups = defaultdict(list)
        for row in rows:
            eid = row["episode_id"]
            # Reconstruction views are not executed steps. Rebuild them after sampling.
            if 'memory_variant' in row:
                if row.get('memory_profile') != wm.GATED:
                    raise ValueError(f"{name}: unexpected memory variant")
                continue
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
                reason = _check(eid, original, raw.get(eid))
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                reason = f"invalid episode: {exc}"[:160]
            if reason:
                self.rejected[eid] = reason
                continue
            self.episodes[eid] = original
            if eid in metadata:
                self.origins[eid] = {**metadata[eid], "policy_version": qc.get("policy_version"),
                                     "trajectory_schema": qc.get("trajectory", {}).get("schema_version")}
            executed = original[-1]["step_id"] + 1
            self.shortest[task] = min(self.shortest.get(task, executed), executed)

    def sample(self, round_id: str, *, history: dict | None = None, targets: set[str] | None = None,
               new_rows: int = 0, reference: dict | None = None,
               settings: dict = CONFIG) -> tuple[list[dict], dict]:
        by_task = defaultdict(list)
        for eid in sorted(self.episodes):
            by_task[eid.rsplit(":", 1)[0]].append(eid)
        selected = []
        for task, ids in by_task.items():
            count = max(1, round(len(ids) * settings["replay_fraction"]))
            selected.extend(random.Random(f"{round_id}:{task}").sample(ids, count))
        # A single one-trial wobble is not a protection signal. Give each at-risk task
        # one additional route before giving any task a second; keep normal coverage intact.
        losses = Counter()
        for moves in (history or {}).values():
            for task, delta in moves.items():
                if task not in (targets or set()) and delta < 0:
                    losses[task] -= delta
        protected = sorted((t for t in losses if losses[t] >= 2), key=lambda t: (-losses[t], t))
        budget = round(new_rows * settings["protected_rows_per_new_row"])
        extra = []
        if reference is not None:
            # Copy the exact source manifest, not just the RNG seed: new row counts can differ.
            manifest = reference["selected"]
            if not manifest or any(e not in self.episodes or self.sources[e] != src for e, src in manifest.items()):
                raise ValueError("source replay does not match base ancestry")
            selected = list(manifest)
            protection = reference.get("protection", {})
        else:
            available = set(self.episodes) - set(selected)
            candidates = {t: sorted(available.intersection(by_task.get(t, [])), key=lambda e: (self.episodes[e][-1]["step_id"], e))
                          for t in protected}
            remaining = budget
            extra_rows = Counter()
            for i in range(max(map(len, candidates.values()), default=0)):
                if not remaining:
                    break
                for task in protected:
                    if i < len(candidates[task]):
                        eid = candidates[task][i]
                        size = len(self.episodes[eid])
                        if size <= remaining and extra_rows[task] + size <= CONFIG["max_extra_rows_per_task"]:
                            extra.append(eid)
                            extra_rows[task] += size
                            remaining -= size
            selected.extend(extra)
            protection = {"tasks": protected, "missing": [t for t in protected if t not in by_task],
                          "budget": budget, "rows": budget - remaining, "extra": extra, "by_task": dict(extra_rows)}
        # Never inherit an ancestor's branch emphasis in a new round.
        rows = [dict(r) for eid in selected for r in self.episodes[eid]]
        for row in rows:
            row.pop("sft_weight", None)
            if row.get('sft_bucket') == 'correction':
                row.pop('sft_bucket')
        report = {"lineage": self.lineage, "eligible": len(self.episodes), "tasks": len(by_task),
                  "protection": protection,
                  "eligible_by_task": {k: len(v) for k, v in by_task.items()}, "shortest": self.shortest,
                  "selected": {eid: self.sources[eid] for eid in selected},
                  "missing_tasks": sorted(self.tasks - by_task.keys()),
                  "excluded": dict(Counter(self.rejected.values())), "rejected": self.rejected}
        return rows, report


# Each release is a complete projection, not a delta against its source lineage.
PATCH_ROOT = 'teacher-clean-skills-memory-v4-patch-native'
# This is an SFT projection, not a recording. Only its verified native parent may enter replay.
HOME_PATCH_VIEW = 'v4-patch-home-open-app-full'
HOME_PATCH_MANIFEST = 'fb0e148be5908659bd8412a3b90f446a947e72307b4a102394eb4aff8a475c13'
# Native recordings store the reserved episode IDs in QC, outside the trajectory manifest.
PATCH_HOLDOUT_SHA256 = '82f7865d71946a37251d704d1b6b6f854c7b2e1559227f68317542053c754848'
GATED_ROOT = 'teacher-clean-skills-memory-v3'
# The original v3 release committed the train files but not holdout.jsonl in its manifest.
GATED_HOLDOUT_SHA256 = '9cbb97aa032d347c790f9182c02917e7ae7436269a13fb042346f2bf37755b3d'
CLEAN_ROOTS = {
    PATCH_ROOT: '8466de7248d84046fe73f2a8c68e859b1da56b43fb33ecd7a5306605b5de497f',
    GATED_ROOT: 'caf8f2a0df297b72dc0330ba0a5d9834532ee3dbf144eaee8112b1d30e5e5698',
    'teacher-clean-skills-v1': '7313d7bf0f62cc53509285728936d818cb59dc53473e82322b71456119bd8854',
    'teacher-clean-skills-v2': '3c89e80a94021820a8a802a10f5f696882708a81477840f46d0a841d99a09fb9',
    'teacher-clean-skills-memory-v1': '3b537609ec3b53c1f610c233ff1e5312743c7c0acb70f7115eb26de7e759159c',
}


def _clean_root(pool, directory, rows, qc):
    from alvarezgui.trajectory import TrajectoryDataset
    dataset = TrajectoryDataset.load(directory)
    if hashlib.sha256((directory / 'manifest.json').read_bytes()).hexdigest() != CLEAN_ROOTS[directory.name]:
        raise ValueError('unrecognized clean replay manifest')
    if rows != list(map(json.loads, (directory / 'train.jsonl').read_bytes().splitlines())):
        raise ValueError('clean replay source mismatch')
    if directory.name == PATCH_ROOT:
        held = qc.get('reserved_holdout', [])
        if hashlib.sha256(json.dumps(sorted(held)).encode()).hexdigest() != PATCH_HOLDOUT_SHA256:
            raise ValueError('unrecognized native patch holdout')
        if dataset.memory_profile != wm.PATCH:
            raise ValueError('native patch replay requires structured-v4-patch')
        pool.holdout = set(held)
    elif directory.name == GATED_ROOT:
        holdout = (directory / 'holdout.jsonl').read_bytes()
        if hashlib.sha256(holdout).hexdigest() != GATED_HOLDOUT_SHA256:
            raise ValueError('unrecognized v3 holdout')
        pool.holdout = {json.loads(line)['episode_id'] for line in holdout.splitlines()}
        if dataset.memory_profile != wm.GATED:
            raise ValueError('v3 replay requires structured-v3')
    skipped = defaultdict(list)
    for step in dataset.steps:
        if not step['supervision']['eligible']:
            skipped[step['episode_uid']].append(step['step_id'])
    added = [dict(episode_id=ep['legacy_episode_id'], episode_uid=ep['episode_uid'],
                  mistakes=skipped[ep['episode_uid']]) for ep in dataset.episodes]
    pool.add(directory.name, rows, {**qc, 'selection': 'raw-v1', 'added': added})


def load_pool(root: Path, base_name: str, base_rows: list[dict]) -> ReplayPool:
    """Only follow QC parent links. Never scan arbitrary runs, rolled-back branches or unrelated directories."""
    from alvarezgui import rsi_native
    if base_name == rsi_native.ROOT:
        return rsi_native.load_native_pool(root, base_name, base_rows, rsi_native.ROOT_MANIFEST)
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
        if name == HOME_PATCH_VIEW:
            manifest = (directory / 'manifest.json').read_bytes()
            if hashlib.sha256(manifest).hexdigest() != HOME_PATCH_MANIFEST:
                raise ValueError('unrecognized home Patch manifest')
            meta = json.loads(manifest)
            train = (directory / 'train.jsonl').read_bytes()
            if (meta['source'] != PATCH_ROOT or meta['parent_sha256'] != CLEAN_ROOTS[PATCH_ROOT]
                    or hashlib.sha256(train).hexdigest() != meta['sha256']['train.jsonl']
                    or rows != list(map(json.loads, train.splitlines()))):
                raise ValueError('home Patch source mismatch')
            pool.lineage.append(name)
            name = PATCH_ROOT
            continue
        if name in CONFIG["trusted_replay_roots"]:
            pool.add(name, rows, None)
            break
        qc = json.loads((directory / "qc.json").read_text())
        if qc["dataset_version"] != name or (qc.get("gate3") or {}).get("promote") is False:
            raise ValueError(f"untrusted replay ancestry: {name}")
        if name in CLEAN_ROOTS:
            _clean_root(pool, directory, rows, qc)
            break
        pool.add(name, rows, qc)
        name = qc["base"]["dataset_version"]
    if overlap := pool.holdout.intersection(pool.sources):
        raise ValueError(f'held-out episode in replay ancestry: {sorted(overlap)}')
    return pool
