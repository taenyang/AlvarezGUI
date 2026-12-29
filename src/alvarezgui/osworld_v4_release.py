"""Offline verified union of V3 replay and the OSWorld V4 office pilot, including its bounded refill.

The source envelopes in plan.json let staging recheck all original manifests
without depending on a live recorder, a local preview directory, or a V3 mount.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path

from alvarezgui import osworld_quality as qc
from alvarezgui import working_memory as wm
from alvarezgui.policy_training import validate_rows
from alvarezgui.rsi_review import _source_digest

VERSION = "osworld-teacher-v4-office-100"
BASE = Path("/home/alvarez-datasets") / qc.MERGED
OFFICE = "osworld-teacher-v4-office-01"
LONG = "osworld-teacher-v4-long-02"
REFILL = "osworld-teacher-v4-refill-03"
OUTLINE = "osworld-teacher-v4-outline-04"
OUTLINE_BINDING = "76fa372181511ab50f3fed3a159270f8c822284b9d2cfc6e9865ec64dbe0c778"
REFILL_MANIFEST = "cd363f6c593ed1bc1570dff230bca8697ea8f39a52b5e1f4c9869ed9bfac374c"
REFILL_BINDING = "a731dd6b666bc7233e08b8dc35cb7a041dd158474133d846627ea37a5352fa2f"
PARENT_MANIFESTS = {
    OFFICE: "512894b3e8502de0c90e121f59e33c9d96dde6acabd2f04a1c9859352d20d5dd",
    LONG: "1efb233ffec7a738ba95178ec52c957eab7260255790094ef1fc1aa0d2c53755",
}
PLANS = {
    OUTLINE: "00b5f30627f3b51c982fae848c46764b16b6e6d09d1f41f30cd3a5f923638e12",
    REFILL: "f9608319be853f5b997d630c87aacae0edfc38f5e5ea36cf10fa16083fb118e6",
    OFFICE: "f5bc303bb17e6762c114c8e5f39ea35b7383ce954570f32349a3b1783e12aed5",
    LONG: "7b50916a7d4c711ca0b0926dd56cfaf8379564c40825dc1dc995262550b4b7fc",
}
SCHEMA = "desktop-sft-v1"
require = qc.require


def _encode(name, value, *, pretty=False):
    def line(obj):
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"

    if name.endswith(".jsonl"):
        return "".join(map(line, value)).encode()
    if pretty:  # Native collector JSON (V3 and V4 unions use compact JSON instead).
        return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode()
    return line(value).encode()


def _read(directory):
    raw_manifest = (directory / "manifest.json").read_bytes()
    if directory == BASE:
        require(qc.sha(raw_manifest) == qc.MERGED_MANIFEST, "V3 replay changed")
    manifest = json.loads(raw_manifest)
    require(
        manifest["schema_version"] == SCHEMA
        and manifest["output_format"] == qc.FORMAT
        and set(manifest["sha256"]) == qc.FILES,
        "unexpected release schema",
    )
    data = {"manifest.json": manifest}
    for name in qc.FILES:
        raw = (directory / name).read_bytes()
        require(qc.sha(raw) == manifest["sha256"][name], "checksum: " + name)
        data[name] = list(map(json.loads, raw.splitlines())) if name.endswith(".jsonl") else json.loads(raw)
    require(not data["corrections.jsonl"], "unexpected correction rows")
    return data


def _validate_episode(ep, steps, audit, plan, cases):
    """V4 uses each frozen case's budget (not V2's skill-specific short-path limits)."""
    domain, skill, seed = ep["domain"], ep["skill"], ep["seed"]
    case = cases.get((domain, skill, seed))
    eid = ep["episode_id"]
    require(
        case
        and type(seed) is int
        and seed in plan["train_seeds"]
        and seed != plan["holdout_seed"]
        and eid == f"owtrain:{domain}-{skill}:{seed}"
        and ep["goal"] == case["goal"]
        and ep["budget"] == case["limit"]
        and 2 <= len(steps) == ep["steps"] <= case["limit"]
        and ep["teacher"] in (plan["primary"], plan["fallback"])
        and re.fullmatch("attempt-[0-9a-f]{32}", ep["recording"]),
        "V4 task, split or length",
    )
    first, last = ep["initial"], ep["final"]
    require(
        first["success"] is False
        and first["total"] == 0
        and last["success"] is True
        and last["total"] == 1
        and first["metric"] == last["metric"] == "OSWorld exact_match"
        and first["actual_sha256"]
        != first["expected_sha256"]
        == last["expected_sha256"]
        == last["actual_sha256"],
        "terminal result",
    )
    review, source = audit["audit"], audit["source"]
    raw = [{k: v for k, v in s.items() if k not in ("episode_id", "id", "execution_image")} for s in steps]
    require(
        review["reviewer"] == plan["reviewer"]
        and review["prompt_sha256"] == plan["review_prompt"]
        and review["evidence"] == ep["evidence"] == qc.sha(json.dumps(source, ensure_ascii=False).encode())
        and review["steps"] == source["steps"]
        and len(review["steps"]) == len(steps)
        and source["source"] == _source_digest(raw, [s["input_sha256"] for s in steps])
        and ep["fingerprint"] == qc.digest([[s["instruction"], s["input_sha256"], s["action"]] for s in steps]),
        "V4 visual evidence",
    )
    memory = {}
    for i, (step, verdict) in enumerate(zip(steps, review["steps"], strict=True)):
        final = i == len(steps) - 1
        require(
            type(verdict["id"]) is int
            and verdict["id"] == i
            and verdict["label"] in ("keep", "recovery")
            and isinstance(verdict["evidence"], str)
            and 4 <= len(verdict["evidence"].strip()) <= 400,
            "missing or rejected visual verdict",
        )
        require(
            step["id"] == f"{eid}:{i}"
            and step["episode_id"] == eid
            and step["step_id"] == i
            and step["instruction"] == ep["goal"]
            and step["teacher"] == ep["teacher"]
            and step["done"] is final
            and (
                step["action"] == {"type": "terminate", "reason": "done"}
                if final
                else step["action"]["type"] not in ("terminate", "infeasible")
            )
            and step["reward"] == (last if final else {"total": 0.0, "success": False}),
            "V4 step binding",
        )
        patch = step["memory_update"]
        require(
            step["memory"] == memory
            and json.loads(step["raw"]) == {"thought": step["thought"], "memory": patch, **step["action"]},
            "teacher output changed",
        )
        memory = wm.apply(memory, wm.decode_update(memory, patch, wm.PATCH), profile=wm.PATCH)
    return review["steps"]


def _check_source(version, data):
    """Check original serialized data, including replay order and every held-out specification."""
    meta, plan, report = data["manifest.json"], data["plan.json"], data["qc.json"]
    require(
        set(meta["sha256"]) == qc.FILES
        and meta["output_format"] == qc.FORMAT
        and meta["schema_version"] == SCHEMA,
        "source manifest",
    )
    for name in qc.FILES:
        require(
            qc.sha(_encode(name, data[name], pretty=version != qc.MERGED)) == meta["sha256"][name],
            "source checksum: " + name,
        )
    if version == qc.MERGED:
        require(qc.sha(_encode("manifest.json", meta)) == qc.MERGED_MANIFEST, "V3 replay changed")
        return {}
    require(qc.digest(plan) == PLANS[version] and plan["version"] == version, "unapproved V4 plan")
    cases = {(c["domain"], c["skill"], c["seed"]): c for c in plan["cases"]}
    holdout = [c for c in plan["cases"] if c["seed"] == plan["holdout_seed"]]
    require(data["holdout.jsonl"] == holdout, "V4 holdout")
    variants = {c["domain"] + "-" + c["skill"]: [] for c in holdout}
    eps, rows, samples = data["episodes.jsonl"], data["train.jsonl"], data["sampling.jsonl"]
    coverage = {ep["episode_id"]: ep["evidence"] for ep in eps}
    require(
        len(eps) == len(coverage) == report["episodes"] == meta["episodes"]
        and eps
        and 0 < len(rows) == len(samples) == len(data["steps.jsonl"]) == meta["sample_count"] == report["rows"]
        and set(data["evidence.json"]) == set(coverage)
        and meta["dataset_version"] == report["dataset_version"]
        and report["visual_review"] == {"teacher": plan["reviewer"], "episodes": coverage}
        and report["review_prompt"] == plan["review_prompt"]
        and report["reviewer"] == plan["reviewer"]
        and report["labels"] == Counter(s["review"] for s in samples)
        and report["official_test_rows"] == report["derived_pilot_rows"] == report["replay_rows"] == 0,
        "V4 source coverage",
    )
    require(not any(d["reason"] == "review unavailable" for d in report["dropped"]), "pending review")
    for ep in eps:
        group = ep["domain"] + "-" + ep["skill"]
        require(group in variants and ep["seed"] not in variants[group], "duplicate or unexpected variant")
        variants[group].append(ep["seed"])
    missing = {k: plan["quota"] - len(seeds) for k, seeds in variants.items() if len(seeds) != plan["quota"]}
    require(
        all(n > 0 for n in missing.values())
        and report["complete"] is (not missing)
        and report["task_variants"] == {k: sorted(v) for k, v in variants.items() if v}
        and report["added"]
        == [
            {
                "episode_id": e["episode_id"],
                "rows": e["steps"],
                "teacher": e["teacher"],
                "gate1": "keep",
                "gate2": "keep",
                "round": version,
            }
            for e in eps
        ]
        and meta["domains"] == Counter(e["domain"] for e in eps)
        and meta["skills"] == len(report["task_variants"]),
        "V4 source quota",
    )
    return cases


def _assemble(sources, image_root, preview):
    """Derive the only allowed union. Do not rewrite prompts, history, teacher notes or evidence."""
    data = {k: [] if k.endswith(".jsonl") else {} for k in qc.FILES}
    eps, samples, rows = data["episodes.jsonl"], data["sampling.jsonl"], data["train.jsonl"]
    missing, counts = {}, {}
    for version, (source, origin) in sources.items():
        cases = _check_source(version, source)
        replay = version == qc.MERGED
        meta, plan = source["manifest.json"], source["plan.json"]
        data["plan.json"][version] = {
            "manifest": meta,
            "plan": plan,
            "qc": source["qc.json"],
            "image_root": str(origin),
        }
        if version in (REFILL, OUTLINE):
            # Original waves have fixed membership. A new attempt may fill a gap, never displace a pass.
            parents = PARENT_MANIFESTS if version == REFILL else {REFILL: REFILL_MANIFEST}
            for key, expected in parents.items():
                parent = data["plan.json"][key]["manifest"]
                require(
                    qc.sha(_encode("manifest.json", parent, pretty=True)) == expected, "refill parent changed"
                )
            groups = {h["domain"] + "-" + h["skill"] for h in source["holdout.jsonl"]}
            require(groups == set(missing), "unexpected refill skills")
            for group, seeds in source["qc.json"]["task_variants"].items():
                require(group in missing and len(seeds) <= missing[group], "refill exceeds gap")
                missing[group] -= len(seeds)
                if not missing[group]:
                    del missing[group]
        elif not replay:
            for hold in source["holdout.jsonl"]:
                group = hold["domain"] + "-" + hold["skill"]
                need = plan["quota"] - len(source["qc.json"]["task_variants"].get(group, []))
                if need:
                    missing[group] = need
        counts[version] = {"rows": meta["sample_count"], "episodes": meta["episodes"]}
        data["holdout.jsonl"].extend(
            h if replay else dict(h, source_version=version) for h in source["holdout.jsonl"]
        )
        offset = 0
        for ep in source["episodes.jsonl"]:
            eid = ep["episode_id"]
            require(eid not in data["evidence.json"], "duplicate episode")
            evidence = source["evidence.json"][eid]
            seq = source["steps.jsonl"][offset : offset + ep["steps"]]
            labels = evidence["audit"]["steps"] if replay else _validate_episode(ep, seq, evidence, plan, cases)
            history = []
            for step, verdict in zip(seq, labels, strict=True):
                original = source["train.jsonl"][offset]
                sample = source["sampling.jsonl"][offset]
                if replay:
                    row = dict(original, image=str(image_root / step["image"]))
                    sample = dict(sample, role="replay")
                else:
                    row, expected, history = qc.supervised(ep, step, verdict["label"], history, image_root)
                    require(
                        original
                        == {
                            **{k: v for k, v in row.items() if k != "sft_bucket"},
                            "image": str(origin / step["image"]),
                        }
                        and sample == {k: v for k, v in expected.items() if k not in ("sft_bucket", "skills")},
                        "V4 target, history or sampling changed",
                    )
                    row = dict(original, image=row["image"], sft_bucket=row["sft_bucket"])
                    sample = dict(
                        sample,
                        sft_bucket=expected["sft_bucket"],
                        skills=expected["skills"],
                        source_version=version,
                    )
                rows.append(row)
                samples.append(sample)
                offset += 1
            data["steps.jsonl"].extend(seq)
            eps.append(ep if replay else dict(ep, source_version=version))
            data["evidence.json"][eid] = evidence
        require(offset == len(source["train.jsonl"]), "unexpected trailing rows")
    require(preview or not missing, f"incomplete V4 office pilot: {missing}")
    goals = {ep["goal"].strip().casefold() for ep in eps}
    require(
        len({r["id"] for r in rows}) == len(rows)
        and len(goals) == len(eps)
        and len({e["recording"] for e in eps}) == len({e["fingerprint"] for e in eps}) == len(eps)
        and not goals.intersection(h["goal"].strip().casefold() for h in data["holdout.jsonl"]),
        "union overlap",
    )
    validate_rows(rows, qc.FORMAT, "sft")
    replay = counts[qc.MERGED]
    new_eps = eps[replay["episodes"] :]

    def full_history(seq):
        return sum(len(row["history"]) == 16 for row in seq)

    data["qc.json"] = {
        "dataset_version": VERSION,
        "policy_version": "desktop-office-pilot-1",
        "preview": preview,
        "complete": not preview and not missing,
        "missing_variants": missing,
        "parents": counts,
        "base": {"dataset_version": qc.MERGED, "rows": replay["rows"]},
        "replay_rows": replay["rows"],
        "rows": len(rows),
        "episodes": len(eps),
        "new_rows": len(rows) - replay["rows"],
        "new_episodes": len(new_eps),
        "long_episodes": sum(e["steps"] > 16 for e in eps),
        "new_long_episodes": sum(e["steps"] > 16 for e in new_eps),
        "full_history_rows": full_history(rows),
        "new_full_history_rows": full_history(rows[replay["rows"] :]),
        "labels": Counter(s["review"] for s in samples),
        "new_labels": Counter(s["review"] for s in samples[replay["rows"] :]),
        "skill_buckets_by_role": {
            role: Counter(s["sft_bucket"] for s in samples if s["role"] == role)
            for role in ("new_demo", "replay")
        },
        "official_test_rows": 0,
        "new_rows_by_task": Counter(r["group_id"] for r in rows[replay["rows"] :]),
        "visual_review": {
            "teacher": data["plan.json"][OFFICE]["plan"]["reviewer"],
            "episodes": {e["episode_id"]: e["evidence"] for e in eps},
        },
        "added": [
            {
                "episode_id": e["episode_id"],
                "teacher": e["teacher"],
                "rows": e["steps"],
                "round": e["source_version"],
                "thought_rewrites": 0,
            }
            for e in new_eps
        ],
    }
    data["manifest.json"] = {
        "dataset_version": VERSION,
        "output_format": qc.FORMAT,
        "schema_version": SCHEMA,
        "sample_count": len(rows),
        "episodes": len(eps),
        "skills": len({r["group_id"] for r in rows}),
        "domains": Counter(e["domain"] for e in eps),
        "sha256": {k: qc.sha(_encode(k, data[k])) for k in sorted(qc.FILES)},
    }
    return data


def _restore(data):
    """Invert relocation, replay role and added V4 provenance to verify the original bytes."""
    sources = {}
    pos = start = held = 0
    versions = [qc.MERGED, OFFICE, LONG]
    for revision in (REFILL, OUTLINE):
        if revision in data["plan.json"]:
            require(revision != OUTLINE or REFILL in versions, "missing parent revision")
            versions.append(revision)
    for version in versions:
        env = data["plan.json"][version]
        meta, origin = env["manifest"], Path(env["image_root"])
        replay = version == qc.MERGED
        require(origin.is_absolute() and (not replay or origin == BASE), "source root")
        stop, end = pos + meta["sample_count"], start + meta["episodes"]
        n_hold = (
            sum(h.get("source_version") not in PLANS for h in data["holdout.jsonl"])
            if replay
            else sum(c["seed"] == env["plan"]["holdout_seed"] for c in env["plan"]["cases"])
        )
        eps = [e.copy() for e in data["episodes.jsonl"][start:end]]
        hold = [h.copy() for h in data["holdout.jsonl"][held : held + n_hold]]
        steps = data["steps.jsonl"][pos:stop]
        rows = [
            dict(row, image=str(origin / step["image"]))
            for row, step in zip(data["train.jsonl"][pos:stop], steps, strict=True)
        ]
        samples = [dict(s, role="new_demo") for s in data["sampling.jsonl"][pos:stop]]
        if not replay:
            for item in (*eps, *hold, *samples):
                require(item.pop("source_version") == version, "wave attribution")
            for row, sample in zip(rows, samples, strict=True):
                row.pop("sft_bucket")
                sample.pop("sft_bucket")
                sample.pop("skills")
        src = {
            "manifest.json": meta,
            "plan.json": env["plan"],
            "qc.json": env["qc"],
            "corrections.jsonl": [],
            "episodes.jsonl": eps,
            "train.jsonl": rows,
            "steps.jsonl": steps,
            "sampling.jsonl": samples,
            "holdout.jsonl": hold,
            "evidence.json": {e["episode_id"]: data["evidence.json"][e["episode_id"]] for e in eps},
        }
        sources[version] = src, origin
        pos, start, held = stop, end, held + n_hold
    return sources


def _frames(directory, steps, dest=None):
    seen = set()
    for step in steps:
        for field, key in [("image", "input_sha256"), ("execution_image", "execution_sha256")]:
            rel, digest = step[field], step[key]
            require(re.fullmatch("[0-9a-f]{64}", digest) and rel == f"images/{digest}.png", "frame path")
            if rel not in seen:
                blob = (directory / rel).read_bytes()
                require(qc.sha(blob) == digest, "frame checksum")
                if dest is not None and not (dest / rel).exists():
                    (dest / rel).write_bytes(blob)
                seen.add(rel)


def verify(directory: Path, *, image_root=None, complete=True) -> list[dict]:
    directory = Path(directory).absolute()
    data = _read(directory)
    preview = data["qc.json"]["preview"]
    require(complete is False or complete is True, "invalid verification mode")
    require(type(preview) is bool and not (complete and preview), "preview not eligible for release")
    expected = _assemble(_restore(data), Path(image_root or directory).absolute(), preview)
    require(expected == data, "merged metadata or supervision differs from source")
    _frames(directory, data["steps.jsonl"])
    return data["train.jsonl"]


def build(
    office: Path,
    long: Path,
    dest: Path,
    *,
    image_root=None,
    preview=False,
    refill: Path | None = None,
    outline: Path | None = None,
):
    """Atomically create a new candidate. Never overwrite, register or upload a release."""
    dest = Path(dest).absolute()
    if os.path.lexists(dest):
        raise FileExistsError(dest)
    serving = Path(image_root or dest).absolute()
    sources = {
        version: (_read(path), path)
        for version, path in ((qc.MERGED, BASE), (OFFICE, Path(office).resolve()), (LONG, Path(long).resolve()))
    }
    require(outline is None or refill is not None, "missing parent revision")
    for revision, folder, pin in [(REFILL, refill, REFILL_BINDING), (OUTLINE, outline, OUTLINE_BINDING)]:
        if folder is not None:
            path = Path(folder).resolve()
            binding = json.loads((path.parent.parent / "binding.json").read_bytes())
            require(qc.digest(binding) == pin and binding["plan"] == PLANS[revision], "refill binding")
            sources[revision] = _read(path), path
    data = _assemble(sources, serving, preview)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp) / "candidate"
        (out / "images").mkdir(parents=True)
        for src, folder in sources.values():
            _frames(folder, src["steps.jsonl"], out)
        for name, value in data.items():
            (out / name).write_bytes(_encode(name, value))
        verify(out, image_root=serving, complete=not preview)
        if os.path.lexists(dest):
            raise FileExistsError(dest)
        out.rename(dest)
    return data["qc.json"]
