"""Canonical AndroidWorld trajectory storage and deterministic android-sft-v1 projection.

The sampling table, not a step's position or its actor, controls export order and weight.
Only the projection crosses the trainer boundary. Review evidence never enters a prompt.
"""
from __future__ import annotations

import hashlib
import io
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from alvarezgui.action import COORDINATE_SPACE
from alvarezgui.h800_launcher import serving_file
from alvarezgui.node_agent.android_world_tasks import DOCKER_TASKS, EVAL_SEEDS, format_instruction, official_max_steps, runtime_for_task
from alvarezgui import working_memory as wm
from alvarezgui.policy_output import policy_instruction
from alvarezgui.policy_training import memory_rebuild, validate_rows
from alvarezgui.registry import ANDROID_SFT_SCHEMA
from alvarezgui.rsi_correction import check_replacement, correction_type
from alvarezgui.rsi_policy import ASSEMBLE

SCHEMA = "gui-trajectory-v2"
FORMAT = "thought-action-v1"
WINDOW = 8
TABLES = ("episodes", "steps", "corrections", "sampling")
CONTRACT = {"schema_version": SCHEMA, "environment": "android_world", "action_space": "android",
            "coordinate_space": COORDINATE_SPACE, "output_format": FORMAT, "history_steps": WINDOW,
            "prompt_version": "android-prompt-v1", "observation_version": "single-screen-v1",
            "export_schema": ANDROID_SFT_SCHEMA}


def contract(fmt: str, memory_profile: str | None = None, *, legacy_v3: bool = False) -> dict:
    wm.validate_profile(fmt, memory_profile)
    if fmt == FORMAT:
        return CONTRACT
    if fmt != wm.FORMAT:
        raise ValueError('unsupported trajectory protocol')
    version = f'android-{memory_profile}' if memory_profile else 'android-memory-v2'
    if memory_profile == wm.GATED and not legacy_v3:
        version += '-flat'
    return {**CONTRACT, 'output_format': fmt, 'history_steps': wm.WINDOW, 'prompt_version': version,
            **({'memory_profile': memory_profile} if memory_profile else {}),
            'memory_tokens': wm.MEMORY_TOKENS, 'thought_max_words': wm.WORDS, 'max_tokens': wm.OUTPUT_TOKENS}


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def jsonl(rows: list[dict]) -> str:
    return ''.join(json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n' for row in rows)


def _decision(action: dict) -> dict:
    return {"thought": action["thought"],
            **({'memory_update': action['memory_update']} if 'memory_update' in action else {}),
            "action": {k: v for k, v in action.items() if k not in ("thought", "memory_update")}}


def _executed(decision: dict) -> dict:
    return {"thought": decision["thought"], **decision["action"]}


def _observation(path: str, root: Path, version: str, *, new: bool, dry_run: bool) -> dict:
    data = serving_file(path)
    digest = _hash(data)
    with Image.open(io.BytesIO(data), formats=["PNG"]) as image:
        width, height = image.size
        image.verify()
    if new:
        # The same frame in two steps (including a mistake) needs just one physical copy.
        relative = Path(version) / "images" / f"{digest}.png"
        target = root / relative
        if not dry_run:
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if _hash(target.read_bytes()) != digest:
                    raise ValueError(f"conflicting image: {target}")
            else:
                target.write_bytes(data)
    else:
        relative = Path(path).relative_to(root)
    return {"image_id": f"sha256:{digest}", "path": relative.as_posix(), "width": width, "height": height}


@dataclass
class TrajectoryDataset:
    episodes: list[dict] = field(default_factory=list)
    steps: list[dict] = field(default_factory=list)
    corrections: list[dict] = field(default_factory=list)
    sampling: list[dict] = field(default_factory=list)
    correction_weight: float = field(default_factory=lambda: ASSEMBLE["correction_weight"])
    output_format: str = FORMAT
    legacy_archive: bool = False  # Only for verified, immutable pre-v17 exports.
    memory_profile: str | None = None
    legacy_v3: bool = False  # Reproduce frozen exports with the original nested prompt and targets.

    @classmethod
    def load(cls, directory: Path, *, check_export: bool = True) -> TrajectoryDataset:
        """Load structured sources after checking their integrity, optionally without a cached export."""
        sidecar = directory / "migration.json"
        qc = json.loads((sidecar if sidecar.is_file() else directory / "qc.json").read_bytes())
        manifest = verify_files(directory, qc, check_export=check_export)
        if sidecar.is_file():
            original = directory / "qc.json"
            digest = _hash(original.read_bytes()) if original.exists() else None
            if manifest.get("legacy_archive") is not True or manifest["original_qc_sha256"] != digest:
                raise ValueError("inconsistent legacy archive or original QC")
            if _hash((directory / "audit-v2.json").read_bytes()) != qc["audit_sha256"]:
                raise ValueError("inconsistent legacy audit")
        dataset = cls(**{name: [json.loads(line) for line in (directory / f"{name}.jsonl").read_bytes().splitlines()]
                         for name in TABLES})
        dataset.output_format = manifest['output_format']
        dataset.memory_profile = manifest.get('memory_profile')
        dataset.legacy_v3 = manifest['prompt_version'] == 'android-structured-v3'
        dataset.legacy_archive = sidecar.is_file()
        dataset.correction_weight = manifest["correction_weight"]
        if len(dataset.sampling) != manifest["sample_count"]:
            raise ValueError("trajectory sampling count mismatch")
        return dataset

    def inherit(self, source: TrajectoryDataset, episode_ids: set[str]) -> dict[str, dict]:
        """Copy canonical episodes, not the parent's sampling weights or training order."""
        if source.legacy_archive:
            raise ValueError("legacy archives must pass the existing replay gates before use")
        if source.output_format == wm.FORMAT and source.memory_profile != self.memory_profile:
            raise ValueError('cannot silently change the replay memory profile')
        selected = {e["episode_uid"]: e for e in source.episodes if e["legacy_episode_id"] in episode_ids}
        if len(selected) != len(episode_ids):
            raise ValueError("missing or ambiguous V2 replay episodes")
        self.episodes.extend(selected.values())
        steps = [dict(s, decision=dict(s['decision']) if s['decision'] else None)
                 for s in source.steps if s['episode_uid'] in selected]
        self.steps.extend(steps)
        keys = {s["step_uid"] for s in steps}
        self.corrections.extend(c for c in source.corrections if c["step_uid"] in keys)
        return {s["legacy_id"]: s for s in steps if s["supervision"]["eligible"]}

    def enable_memory(self, *, profile: str | None = None) -> None:
        """Upgrade complete episodes from their actual chronological decisions, never from training order."""
        wm.validate_profile(wm.FORMAT, profile)
        if self.output_format == wm.FORMAT and profile is not None and self.memory_profile != profile:
            raise ValueError('rebuild memory from the original actions, not a different memory profile')
        if profile is not None:
            self.memory_profile = profile
        if self.legacy_archive:
            raise ValueError('legacy archive requires a complete trajectory before migration')
        action_only = {s['step_uid'] for s in self.sampling if s.get('sft_supervision') == 'action_only'}
        states = {}
        for step in sorted(self.steps, key=lambda s: (s['episode_uid'], s['step_id'])):
            uid = step['episode_uid']
            memory = states.get(uid, {})
            decision = step['decision']
            if not decision:
                raise ValueError('cannot reconstruct missing v2 history')
            if 'memory_update' not in decision:
                if self.output_format == wm.FORMAT:
                    raise ValueError('missing v2 memory_update')
                eligible = (step['supervision']['eligible'] and step['step_uid'] not in action_only
                            and decision['action']['type'] != 'terminate')
                if self.memory_profile in wm.PROFILES:
                    decision['memory_update'] = wm.structured_update(decision['thought'], memory) if eligible else {}
                    decision['memory_source'] = ('structured-bootstrap-v3' if self.memory_profile == wm.GATED
                                                 else 'structured-bootstrap-v2')
                else:
                    decision['memory_update'] = (wm.migrated_update(decision['thought'], step['step_id'], memory)
                                                 if eligible else {})
                    decision['memory_source'] = 'extractive-v1'
            states[uid] = wm.apply(memory, decision['memory_update'], profile=self.memory_profile)
        self.output_format = wm.FORMAT

    def add_memory_views(self, rows: list[dict]) -> None:
        """Derive isolated v3 views only from the final, weighted canonical selection."""
        views = []
        for sample, row in zip(self.sampling, rows, strict=True):
            if self.memory_profile != wm.GATED or sample['sample_id'] != row['id'] or 'memory_variant' in row:
                raise ValueError('expected canonical structured-v3 samples')
            for variant in ('reset', 'partial'):
                view = memory_rebuild(row, variant)
                if view:
                    views.append(dict(sample_id=view['id'], step_uid=sample['step_uid'], memory_variant=variant,
                                      role='memory_rebuild', weight=1, weight_reason='default'))
        self.sampling.extend(views)

    def verify_images(self, root: Path) -> None:
        """Check local or CFS assets without trusting a digest in a filename."""
        seen = {}
        for step in self.steps:
            obs = step["observation"]
            if obs is None:
                continue
            relative = Path(obs["path"])
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError("image outside dataset root")
            if relative not in seen:
                seen[relative] = "sha256:" + _hash((root / relative).read_bytes())
            if seen[relative] != obs["image_id"]:
                raise ValueError(f"trajectory image mismatch: {relative}")

    def export(self, root: Path, *, restore_legacy_metadata: bool = False) -> list[dict]:
        """Recreate both sides of every training example from structured decisions only."""
        if not self.episodes or not self.sampling:
            raise ValueError("empty trajectory dataset")
        episodes = {e["episode_uid"]: e for e in self.episodes}
        corrections = {c["step_uid"]: c for c in self.corrections}
        if self.legacy_archive and (corrections or any(s.get("weight") != 1 for s in self.sampling)):
            raise ValueError("legacy archives cannot add intervention weights")
        if len(episodes) != len(self.episodes) or len(corrections) != len(self.corrections):
            raise ValueError("duplicate episode or correction")
        grouped = defaultdict(dict)
        for step in self.steps:
            uid, sid = step["episode_uid"], step["step_id"]
            if type(sid) is not int or uid not in episodes or step["step_uid"] != f"{uid}:{sid}" or sid in grouped[uid]:
                raise ValueError("bad trajectory step identity")
            grouped[uid][sid] = step
        targets = {}
        fmt = self.output_format
        width = contract(fmt, self.memory_profile)['history_steps']
        for uid, ep in episodes.items():
            task, seed = ep["task_name"], ep["task_seed"]
            runtime = ep.get('runtime_backend')
            if (runtime is not None and runtime != runtime_for_task(task)) or (task in DOCKER_TASKS and not runtime and not self.legacy_archive):
                raise ValueError('missing or inconsistent trajectory runtime')
            window = self.legacy_archive and ep["outcome"].get("termination_reason") == "recovery_window"
            allowed_ids = {f"{task}:{seed}"}
            if self.legacy_archive and seed in (401, 402, 501, 502):
                allowed_ids.add(f"{task}:{seed + 1100}")  # legacy recovery ID, not the runtime seed
            if (type(seed) is not int or seed < 0 or seed in EVAL_SEEDS or ep["split"] != "train" or
                    ep["legacy_episode_id"] not in allowed_ids or
                    (window and (seed != 200 or ep["provenance"]["source"] != "agent-teacher")) or
                    (not window and ep["outcome"]["success"] is not True)):
                raise ValueError("not a successful training trajectory")
            instruction = format_instruction(ep["goal"]) if ep["formatted_goal"] else ep["goal"]
            history = []
            memory = {}
            if ep["step_count"] < 1 or len(grouped[uid]) != ep["step_count"] or set(grouped[uid]) != set(range(ep["step_count"])):
                raise ValueError("incomplete trajectory")
            for sid in range(ep["step_count"]):
                step = grouped[uid][sid]
                supervision = step["supervision"]
                decision = step["decision"]
                last = sid == ep["step_count"] - 1 and not window
                if last and (not supervision["eligible"] or not step["outcome"]["done"] or
                             step["outcome"]["reward"].get("success") is not True):
                    raise ValueError("missing official success")
                historical_claim = (window and not supervision["eligible"] and supervision["kind"] == "mistake"
                                    and step["outcome"]["done"] is False)
                if decision and not historical_claim and (decision["action"]["type"] == "terminate") != last:
                    raise ValueError("inconsistent terminal action")
                key = step["step_uid"]
                if (key in corrections) != (supervision["kind"] == "correction"):
                    raise ValueError("correction evidence mismatch")
                if key in corrections:
                    correction_type(corrections[key])
                    check_replacement(_executed(corrections[key]["student_proposal"]), decision["action"])
                if supervision["eligible"]:
                    if step["actor"] != "teacher" or supervision["kind"] not in ("demonstration", "recovery", "correction"):
                        raise ValueError("only verified teacher steps may be targets")
                    if decision is None or any(h is None for h in history[-width:]):
                        raise ValueError("missing decision or history")
                    obs = step["observation"]
                    path = Path(obs["path"])
                    if path.is_absolute() or '..' in path.parts:
                        raise ValueError("image outside dataset root")
                    target = _executed(decision)
                    previous = history[-width:]
                    if fmt == wm.FORMAT:
                        target = {'thought': decision['thought'], 'memory_update': decision['memory_update'],
                                  **decision['action']}
                    prompt = policy_instruction(instruction, fmt, previous, memory=memory, memory_profile=self.memory_profile)
                    if self.legacy_v3:
                        prompt = prompt.removesuffix(wm.GATED_RULES) + wm.LEGACY_GATED_RULES
                    elif self.memory_profile == wm.GATED:
                        target['memory_update'] = wm.target_update(target['memory_update'], self.memory_profile)
                    elif self.memory_profile in wm.V4:
                        target = wm.v4_target(memory, target, self.memory_profile)
                    targets[step["step_uid"]] = {
                        "id": step["legacy_id"], "episode_id": ep["legacy_episode_id"], "group_id": task,
                        **({'runtime_backend': runtime} if runtime else {}),
                        "step_id": sid, "image": str(root / path), "screen": f"{obs['width']}x{obs['height']}",
                        "source": ep["provenance"]["source"], "app_image": f"android_world:{task}:{seed}",
                        "reward": step["outcome"]["reward"], "done": step["outcome"]["done"],
                        "instruction": instruction, "thought": decision["thought"], "output_format": fmt,
                        "history": previous, "history_steps": width,
                        **({'memory': memory} if fmt == wm.FORMAT else {}),
                        **({'memory_profile': self.memory_profile} if self.memory_profile else {}),
                        "conversations": [{"role": "user", "content": prompt},
                                          {"role": "assistant", "content": json.dumps(target, ensure_ascii=False,
                                                                                     separators=(',', ':'))}]}
                if fmt == wm.FORMAT:
                    if not decision or 'memory_update' not in decision:
                        raise ValueError('incomplete memory trajectory')
                    memory = wm.apply(memory, decision['memory_update'], profile=self.memory_profile)
                elif decision and 'memory_update' in decision:
                    raise ValueError('memory decision in v1 trajectory')
                history.append(_executed(decision) if decision is not None else None)
        result = []
        originals = set(targets)
        for sample in self.sampling:
            key = sample["step_uid"]
            if 'memory_variant' in sample:
                if (self.memory_profile not in wm.SLOTTED or key in originals or key not in targets
                        or sample.get('role') != 'memory_rebuild' or sample.get('weight') != 1):
                    raise ValueError('memory rebuild must follow a canonical v3 sample')
                view = memory_rebuild(targets[key], sample['memory_variant'])
                if view is None or view['id'] != sample['sample_id']:
                    raise ValueError('invalid memory rebuild')
                result.append(view)
                continue
            duplicate = self.legacy_archive and sample.get("copy_kind") in ("step", "episode")
            row = targets.get(key)
            if row is None:
                raise ValueError("dangling sample")
            if duplicate:
                suffix = sample["sample_id"].removeprefix(row["id"])
                tag = "#r" if sample["copy_kind"] == "episode" else "~dup"
                if not sample["sample_id"].startswith(row["id"]) or not suffix.startswith(tag) or not suffix[len(tag):].isdigit():
                    raise ValueError("malformed legacy copy")
                row = {**row, "id": sample["sample_id"]}
                if tag == "#r":
                    row["episode_id"] += suffix
            elif key not in originals or sample["sample_id"] != row["id"]:
                raise ValueError("duplicate or dangling sample")
            else:
                originals.remove(key)
            correction = corrections.pop(key, None)
            weighted = sample["role"] == "new_correction"
            expected = self.correction_weight if weighted else 1
            if (sample["role"] not in ("new_demo", "new_correction", "replay", "protected_replay") or
                    (sample["role"] == "new_correction" and not correction) or
                    (sample["role"] == "new_demo" and correction) or
                    type(sample["weight"]) not in (int, float) or sample["weight"] != expected):
                raise ValueError("unverified correction weight")
            if 'sft_supervision' in sample:
                if self.legacy_archive or sample['sft_supervision'] not in ('full', 'action_only'):
                    raise ValueError('invalid sampling supervision')
                row['sft_supervision'] = sample['sft_supervision']
            if 'sft_bucket' in sample:
                if self.legacy_archive or sample['sft_bucket'] not in ('basic', 'standard', 'hard', 'recovery', 'correction'):
                    raise ValueError('invalid sampling bucket')
                if (sample['sft_bucket'] == 'correction') != weighted:
                    raise ValueError('correction bucket requires verified new intervention')
                row['sft_bucket'] = sample['sft_bucket']
            if weighted:
                row["sft_weight"] = sample["weight"]
            if self.legacy_archive and restore_legacy_metadata and "original_thought" in sample:
                row = {**row, "thought": sample["original_thought"]}
            result.append(row)
        if originals or corrections or len({r["id"] for r in result}) != len(result):
            raise ValueError("inconsistent sample coverage")
        validate_rows(result, fmt, algorithm="sft")
        return result

    def files(self, qc: dict, exported: list[dict], *, original_export: bytes | None = None) -> dict[str, str]:
        if self.legacy_archive != (original_export is not None):
            raise ValueError("legacy archive requires the original export")
        files = {f"{name}.jsonl": jsonl(getattr(self, name)) for name in TABLES}
        if original_export is None:
            from alvarezgui.rsi_signals import coverage
            qc["history_coverage"] = coverage(exported)
            files["train.jsonl"] = jsonl(exported)
        summary = {"schema_version": SCHEMA, "episodes": len(self.episodes), "steps": len(self.steps),
                   "roles": dict(Counter(s["role"] for s in self.sampling)),
                   "error_types": dict(Counter(c["error_type"] for c in self.corrections)),
                   "history_only": sum(not s["supervision"]["eligible"] for s in self.steps)}
        if self.memory_profile != qc.get('memory_profile'):
            raise ValueError('inconsistent memory profile')
        manifest = {**contract(self.output_format, self.memory_profile, legacy_v3=self.legacy_v3),
                    "dataset_version": qc["dataset_version"], "policy_version": qc["policy_version"],
                    "round_id": qc["round_id"], "base_model": qc["base"]["model"],
                    "parent_dataset": qc["base"]["dataset_version"], "sample_count": len(exported),
                    "correction_weight": self.correction_weight, "source_dataset": qc.get("source_dataset"),
                    "summary": summary, "sha256": {name: _hash(text.encode()) for name, text in files.items()}}
        if original_export is not None:
            manifest.update(legacy_archive=True, original_qc_sha256=qc["original_qc_sha256"])
            manifest["sha256"]["train.jsonl"] = _hash(original_export)
            summary["legacy_copies"] = sum(bool(s.get("copy_kind")) for s in self.sampling)
        files["manifest.json"] = json.dumps(manifest, ensure_ascii=False, indent=2)
        qc["trajectory"] = {**summary, "manifest_sha256": _hash(files["manifest.json"].encode())}
        return files


def verify_files(directory: Path, qc: dict, *, check_export: bool = True) -> dict:
    """Check the version and all structured tables against the committed manifest before training."""
    data = (directory / 'manifest.json').read_bytes()
    manifest = json.loads(data)
    expected = contract(qc.get('output_format', FORMAT), qc.get('memory_profile'),
                        legacy_v3=manifest.get('prompt_version') == 'android-structured-v3')
    if (_hash(data) != qc["trajectory"]["manifest_sha256"] or
            manifest.get('memory_profile') != qc.get('memory_profile') or
            any(manifest.get(k) != v for k, v in expected.items()) or
            manifest["dataset_version"] != directory.name or manifest["dataset_version"] != qc["dataset_version"] or
            manifest["policy_version"] != qc["policy_version"] or manifest["base_model"] != qc["base"]["model"] or
            manifest["parent_dataset"] != qc["base"]["dataset_version"] or
            manifest["round_id"] != qc["round_id"] or manifest["sample_count"] != qc["rows"]):
        raise ValueError("inconsistent trajectory manifest")
    for name in TABLES + (("train",) if check_export else ()):
        filename = f"{name}.jsonl"
        if _hash((directory / filename).read_bytes()) != manifest["sha256"][filename]:
            raise ValueError(f"trajectory checksum mismatch: {filename}")
    return manifest


def _recorded_steps(raw: list[dict]) -> dict:
    steps = {}
    for row in raw:
        meta = row.get("intervention") or {}
        student = meta.get("actor") == "student"
        kind = ("student_prefix" if student else "mistake" if row.get("mistake") else
                "correction" if meta.get("actor") == "correction" else
                "recovery" if row.get("corrects_step") is not None else "demonstration")
        steps[row["step_id"]] = {"actor": "student" if student else "teacher", "kind": kind,
                                 "decision": {"thought": row["thought"].strip(),
                                              **({'memory_update': row['memory_update'], 'memory_source': 'recorded'}
                                                 if 'memory_update' in row else {}),
                                              "action": json.loads(row["conversations"][-1]["content"])},
                                 "foreground": row.get("foreground_package"),
                                 "image": row["image"], "reward": row["reward"], "done": row["done"]}
    return steps


def _legacy_steps(rows: list[dict], prefix: int) -> dict:
    # Historical exports may omit mistakes or an entire student prefix. Recover only
    # actions actually present in a history window. Never invent a screenshot or reward.
    steps = {}
    for row in rows:
        sid = row["step_id"]
        for i, prior in enumerate(row["history"], sid - len(row["history"])):
            decision = _decision(prior)
            if i in steps and _executed(steps[i]["decision"]) != _executed(decision):
                raise ValueError(f"conflicting replay history: {row['id']}")
            steps.setdefault(i, {"actor": "student" if i < prefix else "unknown", "kind": "history_only",
                                 "decision": decision})
        # The actual supervised answer wins over a stale, redundant top-level thought.
        steps[sid] = {"actor": "teacher", "kind": "demonstration", "image": row["image"],
                      "decision": _decision(json.loads(row["conversations"][-1]["content"])),
                      "reward": row["reward"], "done": row["done"]}
    return steps


def assemble(raw: dict, chosen: dict, combined: list[dict], qc: dict, origins: dict, root: Path,
             *, dry_run: bool = False, replay_root: Path | None = None) -> TrajectoryDataset:
    """Ingest selected recordings and trusted replay; preserve sampling order independently."""
    dataset = TrajectoryDataset(memory_profile=qc.get('memory_profile'),
                                correction_weight=qc.get('correction_weight', ASSEMBLE['correction_weight']))
    added = {a["episode_id"]: a for a in qc["added"]}
    replay = qc["replay_pool"]
    protected = set(replay.get("protection", {}).get("extra", []))
    grouped = defaultdict(list)
    for row in combined:
        grouped[row["episode_id"]].append(row)
    samples = {}
    by_origin = defaultdict(set)
    for eid, origin in replay["selected"].items():
        if origins.get(eid, {}).get("trajectory_schema") == SCHEMA:
            by_origin[origin].add(eid)
    for origin, ids in by_origin.items():
        source = TrajectoryDataset.load((replay_root or root) / origin)
        inherited = dataset.inherit(source, ids)
        for eid in ids:
            for row in grouped.pop(eid):
                step = inherited.pop(row["id"])
                samples[row["id"]] = {"sample_id": row["id"], "step_uid": step["step_uid"],
                                      "role": "protected_replay" if eid in protected else "replay",
                                      "weight": 1, "weight_reason": "default"}
        if inherited:
            raise ValueError("incomplete V2 replay selection")
    for eid, rows in sorted(grouped.items()):
        rows.sort(key=lambda row: row["step_id"])
        first, last = rows[0], rows[-1]
        task, seed = eid.rsplit(':', 1)
        new = eid in chosen
        if not new:
            # Older collections used synthetic recovery IDs; the runtime seed lives in app_image.
            seed = first["app_image"].rsplit(':', 1)[1]
        origin = qc["dataset_version"] if new else replay["selected"][eid]
        info = added[eid] if new else origins.get(eid, {})
        instruction = first["instruction"]
        if any(r["instruction"] != instruction or r["source"] != first["source"] for r in rows):
            raise ValueError(f"inconsistent episode metadata: {eid}")
        suffix = format_instruction("")
        correction = qc["corrections"].get(eid)
        provenance = {"origin_dataset": origin, "source": first["source"], "teacher_model": info.get("teacher"),
                      "recording_round": (info.get("reused_from") or qc.get("source_round") or qc["round_id"]) if new else info.get("round"),
                      "round_id": info.get("round"), "policy_version": qc["policy_version"] if new else info.get("policy_version"),
                      "collection_mode": info.get("lane"), "student_model": info.get("student_model")}
        # Replay keeps the original identity across child datasets; two distinct recording
        # runs on the same task seed need not denote the same episode.
        uid = (raw[eid][0].get("episode_uid") if new else info.get("episode_uid"))
        identity = provenance["recording_round"] if new else origin
        uid = uid or "ep_" + _hash(json.dumps([identity, eid]).encode())[:32]
        if not isinstance(uid, str) or not uid or ":" in uid:
            raise ValueError(f"invalid episode UID: {eid}")
        if new:
            info["episode_uid"] = uid
        count = last["step_id"] + 1
        runtime = first.get('runtime_backend')
        if any(r.get('runtime_backend') != runtime for r in (raw[eid] if new else rows)):
            raise ValueError(f'inconsistent recorded runtime: {eid}')
        dataset.episodes.append({"episode_uid": uid, "legacy_episode_id": eid, "task_name": task,
                                 **({'runtime_backend': runtime} if runtime else {}),
                                 "task_seed": int(seed), "split": "train", "goal": instruction.removesuffix(suffix),
                                 "formatted_goal": instruction.endswith(suffix), "provenance": provenance,
                                 "step_count": count, "step_budget": official_max_steps(task),
                                 "outcome": {"success": last["reward"]["success"], "total_reward": last["reward"].get("total"),
                                             "termination_reason": "done" if last["done"] else "recovery_window"}})
        records = _recorded_steps(raw[eid]) if new else _legacy_steps(rows, info.get("student_prefix_steps", 0))
        selected = {r["step_id"]: r for r in rows}
        previous = None
        for sid in range(count):
            entry = records.get(sid, {"actor": "unknown", "kind": "history_only", "decision": None})
            obs = (_observation(entry["image"], root, qc["dataset_version"], new=new, dry_run=dry_run)
                   if entry.get("image") else None)
            if obs:
                obs["foreground"] = entry.get("foreground")
            if previous and previous["observation"] and obs:
                before = previous["observation"]
                previous["outcome"]["screen_changed"] = before["image_id"] != obs["image_id"]
                if before["foreground"] and obs["foreground"]:
                    previous["outcome"]["foreground_changed"] = before["foreground"] != obs["foreground"]
            key = f"{uid}:{sid}"
            row = selected.get(sid)
            kind = entry["kind"]
            if (row is not None) != (kind in ("demonstration", "correction", "recovery")):
                raise ValueError(f"selected steps disagree with supervision: {key}")
            supervision = {"kind": kind, "eligible": row is not None}
            outcome = {"done": entry.get("done"), "reward": entry.get("reward"),
                       "screen_changed": None, "foreground_changed": None}
            step = {"episode_uid": uid, "step_uid": key, "step_id": sid, "actor": entry["actor"],
                    "observation": obs, "decision": entry["decision"], "outcome": outcome, "supervision": supervision}
            dataset.steps.append(step)
            previous = step
            if not row:
                continue
            step["legacy_id"] = row["id"]
            role = "new_demo" if new else "protected_replay" if eid in protected else "replay"
            if kind == "correction":
                meta = raw[eid][sid]["intervention"]
                if not correction or sid != correction["step_id"] or meta["frame_sha256"] != obs["image_id"][7:]:
                    raise ValueError("unverified correction frame")
                role = "new_correction"
                dataset.corrections.append({"step_uid": key, "student_proposal": _decision(meta["proposal"]),
                                            "error_type": correction_type(meta), "evidence": meta["evidence"],
                                            "state_sha256": meta["state_sha256"], "verification": "same_state_episode_success"})
            samples[row["id"]] = {"sample_id": row["id"], "step_uid": key, "role": role,
                                   "weight": row.get("sft_weight", 1),
                                   "weight_reason": "verified_intervention" if role == "new_correction" else "default"}
    for row in combined:
        if 'sft_bucket' in row:
            samples[row['id']]['sft_bucket'] = row['sft_bucket']
        if 'sft_supervision' in row:
            samples[row['id']]['sft_supervision'] = row['sft_supervision']
    dataset.sampling = [samples[r["id"]] for r in combined]
    if qc.get('output_format') == wm.FORMAT:
        dataset.enable_memory()
    return dataset
