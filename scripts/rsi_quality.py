"""Validate complete raw demonstrations without a model, human overrides or semantic edits."""
from __future__ import annotations

import hashlib
import io
import json
from collections import Counter
from pathlib import Path

from PIL import Image

from alvarezgui.node_agent.android_world_tasks import DOCKER_TASKS, TRAIN_SEEDS, official_max_steps, validate_teacher_action
from alvarezgui import working_memory as wm
from alvarezgui.policy_training import validate_rows
from alvarezgui.rsi import EVAL_NAMES
from alvarezgui.rsi_correction import check_replacement, correction_type, state_digest
from rsi_guidance import seed_plan
from alvarezgui.rsi_policy import ASSEMBLE
from build_teacher_dataset import build
from rsi_replay import eligible, excluded_seed


def _validate(eid: str, rows: list[dict], expected: tuple[str, str] | None = None, *,
              correction_weight: float = ASSEMBLE['correction_weight']) -> tuple[list[dict], bytes]:
    task, seed = eid.rsplit(":", 1)
    if task not in EVAL_NAMES or int(seed) not in TRAIN_SEEDS or excluded_seed(int(seed)) or not eligible(eid, rows):
        raise ValueError("excluded task/seed or inconsistent app_image")
    if not rows or rows[-1].get("mistake") or rows[-1]["reward"].get("success") is not True:
        raise ValueError("missing official success")
    if task in DOCKER_TASKS:
        reward = rows[-1]['reward']
        if (reward.get('android_world_task') != task or reward.get('reward_version') != 'android-world-v1'
                or reward.get('termination_requested') is not True or any(not r.get('capture') for r in rows)
                or any(r['reward'].get('invalid_action') for r in rows)):
            raise ValueError('missing Emulator capture or official device grade')
    if len(rows) > official_max_steps(task):
        raise ValueError(f"over budget: {len(rows)} > {official_max_steps(task)}")
    memory_protocol = 'memory_update' in rows[0]
    window = wm.WINDOW if memory_protocol else 8
    digest = hashlib.sha256()
    history = []
    correction = None
    for i, row in enumerate(rows):
        if (row.get("episode_uid") != rows[0].get("episode_uid") or
                row["episode_id"] != eid or row["step_id"] != i or row["id"] != f"{eid}:{i}"
                or row["group_id"] != task):
            raise ValueError("inconsistent identity or missing step")
        goal = row.get("instruction") or row["conversations"][-2]["content"]
        act = validate_teacher_action(json.loads(row["conversations"][-1]["content"]), goal)
        last = i == len(rows) - 1
        if row["done"] is not last or (act["type"] == "terminate") != last:
            raise ValueError("unfinished or truncated trajectory")
        if not row["thought"].strip():
            raise ValueError("empty teacher note")
        data = Path(row["image"]).read_bytes()
        with Image.open(io.BytesIO(data), formats=["PNG"]) as image:
            image.verify()
        frame_hash = hashlib.sha256(data)
        digest.update(frame_hash.digest())
        meta = row.get("intervention")
        if goal != (rows[0].get("instruction") or rows[0]["conversations"][-2]["content"]):
            raise ValueError("inconsistent episode instruction")
        if expected and row["reward"].get("invalid_action"):
            raise ValueError("invalid intervention action")
        if expected and correction is None:
            if (not isinstance(meta, dict) or (meta.get("version"), meta.get("teacher")) != expected or
                    meta.get("frame_sha256") != frame_hash.hexdigest() or
                    meta.get("state_sha256") != state_digest(eid, i, goal, history, data, memory=row.get("memory"),
                                                           memory_profile=row.get("memory_profile")) or
                    row.get("mistake")):
                raise ValueError("missing or inconsistent same-state intervention")
            proposal = meta["proposal"]
            if meta["actor"] == "student":
                if proposal != {**act, "thought": row["thought"], **({"memory_update": row["memory_update"]} if memory_protocol else {})}:
                    raise ValueError("student prefix does not match executed action")
            elif meta["actor"] == "correction" and isinstance(meta.get("evidence"), str) and meta["evidence"].strip():
                check_replacement(proposal, act)
                correction_type(meta)
                correction = i
            else:
                raise ValueError("missing teacher correction evidence")
        elif meta is not None:
            raise ValueError("unexpected intervention outside student prefix")
        history.append({**act, "thought": row["thought"]})
        digest.update(json.dumps([goal, act, row["thought"], bool(row.get("mistake"))], sort_keys=True).encode())
        if memory_protocol:
            digest.update(wm.encode(row['memory_update']).encode())
    if expected and correction is None:
        raise ValueError("no teacher intervention")
    _, targets, _ = build({eid: rows}, window, False, preserve_thought=True, memory_protocol=memory_protocol)
    for target in targets:
        target.pop('sft_bucket', None)
        if rows[target['step_id']].get('corrects_step') is not None:
            target['sft_bucket'] = 'recovery'
    if correction is not None:
        if not targets or targets[0]["step_id"] != correction or targets[0]["history"] != history[max(0, correction-window):correction]:
            raise ValueError("correction state not preserved in training input")
        targets[0]['sft_bucket'] = 'correction'
        targets[0]["sft_weight"] = correction_weight
    validate_rows(targets, wm.FORMAT if memory_protocol else "thought-action-v1", algorithm="sft")
    return targets, digest.digest()


def raw_examples(raw: dict, historical: dict | set[str], tasks: set[str], *, plans: list[dict] | None = None,
                 interventions: dict[str, tuple[str, str]] | None = None, settings: dict = ASSEMBLE,
                 review=None) -> tuple[dict, dict]:
    """Reserve space for a verified intervention first, then pack complete short demonstrations."""
    kept, dropped, seen = {}, {}, {}
    # The recording may predate seed preview or come from a different source round.
    for plan in plans or []:
        task = plan["task"]
        seeds = [int(eid.rsplit(":", 1)[1]) for eid in raw if eid.startswith(task + ":") and eid not in historical]
        if seeds:
            allowed, preview = seed_plan(plan, seeds)
            if preview.get("required"):
                for seed in set(seeds) - set(allowed):
                    dropped[f"{task}:{seed}"] = f"training subtype mismatch: require {preview['required']}"
    counts = Counter()
    interventions = interventions or {}
    for eid in sorted(raw, key=lambda k: (k not in interventions, len(raw[k]), k)):
        if eid in dropped:
            continue
        task = eid.rsplit(":", 1)[0]
        if task not in tasks or eid in historical:
            dropped[eid] = "not a target or duplicate of historical episode"
            continue
        try:
            targets, digest = _validate(eid, raw[eid], interventions.get(eid), correction_weight=settings['correction_weight'])
        except (ValueError, OSError, SyntaxError, KeyError, AttributeError, IndexError, TypeError) as exc:
            dropped[eid] = str(exc)[:200]
            continue
        if digest in seen:
            dropped[eid] = f"exact duplicate of {seen[digest]}"
            continue
        if counts[task] + len(targets) > settings["max_new_rows_per_task"]:
            dropped[eid] = "per-task row cap"
            continue
        # A quarantined example must not consume capacity needed by the next candidate.
        if review is not None and (reason := review(eid, raw[eid], targets, processed=len(kept) + len(dropped))):
            dropped[eid] = reason
            continue
        counts[task] += len(targets)
        kept[eid] = targets
        seen[digest] = eid
    return kept, dropped
