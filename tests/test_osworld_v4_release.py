"""Offline V4 release tests. Source pins are replaced only for tiny synthetic fixtures."""

import json
from pathlib import Path

import pytest
from PIL import Image

from alvarezgui import osworld_quality as qc
from alvarezgui import osworld_v4_release as v4
from alvarezgui.rsi_review import _source_digest
from alvarezgui.sft_monitor import sample_origins


def _save(folder, data, pretty):
    meta = data["manifest.json"]
    for k in sorted(qc.FILES):
        raw = v4._encode(k, data[k], pretty=pretty)
        meta["sha256"][k] = qc.sha(raw)
        (folder / k).write_bytes(raw)
    (folder / "manifest.json").write_bytes(v4._encode("manifest.json", meta, pretty=pretty))


def _fixture(folder, version, skill, n):
    (folder / "images").mkdir(parents=True)
    image = folder / "input.png"
    Image.new("RGB", (12, 8), "black").save(image)
    digest = qc.sha(image.read_bytes())
    rel = "images/" + digest + ".png"
    image.rename(folder / rel)
    group = "chrome-" + skill
    eid = f"owtrain:{group}:0"
    task = {"domain": "chrome", "skill": skill, "seed": 0, "goal": "Complete " + skill, "limit": 50}
    hold = dict(task, seed=10, goal="Held out " + skill)
    plan = {
        "version": version,
        "quota": 1,
        "cases": [task, hold],
        "holdout_seed": 10,
        "train_seeds": [0],
        "primary": "teacher",
        "fallback": "backup",
        "reviewer": "reviewer",
        "review_prompt": "prompt",
    }
    final = {
        "success": True,
        "total": 1,
        "metric": "OSWorld exact_match",
        "actual_sha256": "a" * 64,
        "expected_sha256": "a" * 64,
    }
    ep = {
        "domain": "chrome",
        "skill": skill,
        "seed": 0,
        "goal": task["goal"],
        "budget": 50,
        "steps": n,
        "episode_id": eid,
        "teacher": "teacher",
        "recording": "attempt-" + qc.sha(skill.encode())[:32],
        "final": final,
        "initial": dict(final, success=False, total=0, actual_sha256="b" * 64),
    }
    raw, steps, labels, history, rows, samples = [], [], [], [], [], []
    for i in range(n):
        last = i == n - 1
        action = {"type": "terminate", "reason": "done"} if last else {"type": "tap", "x": i, "y": 12}
        label = "recovery" if i == 0 else "keep"
        step = {
            "step_id": i,
            "image": rel,
            "input_sha256": digest,
            "execution_sha256": digest,
            "teacher": "teacher",
            "instruction": ep["goal"],
            "action": action,
            "thought": "Observed.",
            "memory": {},
            "memory_update": {},
            "done": last,
            "reward": final if last else {"success": False, "total": 0},
            "raw": json.dumps(dict(thought="Observed.", memory={}, **action)),
        }
        raw.append(step)
        steps.append(dict(step, episode_id=eid, id=f"{eid}:{i}", execution_image=rel))
        labels.append({"id": i, "label": label, "evidence": "Action supported by frame."})
        row, sample, history = qc.supervised(ep, step, label, history, folder)
        if version == qc.MERGED:
            sample["source_version"] = "prior"
        else:
            del row["sft_bucket"], sample["sft_bucket"], sample["skills"]
        rows.append(row)
        samples.append(sample)
    source = {"source": _source_digest(raw, [digest] * n), "steps": labels}
    ep["evidence"] = qc.sha(json.dumps(source, ensure_ascii=False).encode())
    ep["fingerprint"] = qc.digest([[s["instruction"], s["input_sha256"], s["action"]] for s in steps])
    audit = {"reviewer": "reviewer", "prompt_sha256": "prompt", "steps": labels, "evidence": ep["evidence"]}
    if version == qc.MERGED:
        ep["source_version"] = "prior"
        hold = dict(hold, source_version="prior")
    report = {
        "episodes": 1,
        "rows": n,
        "dataset_version": version,
        "reviewer": "reviewer",
        "review_prompt": "prompt",
        "complete": True,
        "task_variants": {group: [0]},
        "labels": {"recovery": 1, "keep": n - 1},
        "dropped": [],
        "official_test_rows": 0,
        "derived_pilot_rows": 0,
        "replay_rows": 0,
        "visual_review": {"teacher": "reviewer", "episodes": {eid: ep["evidence"]}},
        "added": [
            {
                "episode_id": eid,
                "teacher": "teacher",
                "rows": n,
                "gate1": "keep",
                "gate2": "keep",
                "round": version,
            }
        ],
    }
    meta = {
        "dataset_version": version,
        "schema_version": v4.SCHEMA,
        "output_format": qc.FORMAT,
        "episodes": 1,
        "domains": {"chrome": 1},
        "skills": 1,
        "sample_count": n,
        "sha256": {},
    }
    data = {
        "manifest.json": meta,
        "plan.json": plan,
        "qc.json": report,
        "episodes.jsonl": [ep],
        "steps.jsonl": steps,
        "train.jsonl": rows,
        "sampling.jsonl": samples,
        "corrections.jsonl": [],
        "evidence.json": {eid: {"audit": audit, "source": source}},
        "holdout.jsonl": [hold],
    }
    _save(folder, data, version != qc.MERGED)
    return data


@pytest.fixture
def snapshots(tmp_path, monkeypatch):
    base, office, long = [tmp_path / k for k in ("base", "office", "long")]
    _fixture(base, qc.MERGED, "replayed", 2)
    monkeypatch.setattr(qc, "MERGED_MANIFEST", qc.sha((base / "manifest.json").read_bytes()))
    monkeypatch.setattr(v4, "BASE", base)
    for path, version, n in [(office, v4.OFFICE, 4), (long, v4.LONG, 19)]:
        data = _fixture(path, version, path.name, n)
        monkeypatch.setitem(v4.PLANS, version, qc.digest(data["plan.json"]))
    return office, long, tmp_path / "out"


def test_complete_union_and_relocation(snapshots):
    office, long, dest = snapshots
    serving = dest.parent / "serving"
    report = v4.build(office, long, dest, image_root=serving)
    assert report["complete"] and not report["preview"] and report["missing_variants"] == {}
    assert report["rows"] == 25 and report["episodes"] == 3 and report["new_episodes"] == 2
    assert report["new_full_history_rows"] == 3 and report["new_long_episodes"] == 1
    assert report["new_labels"] == {"recovery": 2, "keep": 21}
    rows = v4.verify(dest, image_root=serving)
    assert all(Path(r["image"]).parent == serving / "images" for r in rows)
    assert len(rows[-1]["history"]) == 16 and rows[-1]["history"][0]["x"] == 2
    assert sample_origins(dest, rows) == ["replay"] * 2 + ["new"] * 23
    with pytest.raises(ValueError):
        v4.verify(dest)
    with pytest.raises(FileExistsError):
        v4.build(office, long, dest)


def test_preview_always_rejected_and_quota_is_per_source(snapshots, monkeypatch):
    office, long, dest = snapshots
    data = v4._read(office)
    data["plan.json"]["quota"] = 2
    data["qc.json"]["complete"] = False
    monkeypatch.setitem(v4.PLANS, v4.OFFICE, qc.digest(data["plan.json"]))
    _save(office, data, True)
    with pytest.raises(ValueError, match="incomplete"):
        v4.build(office, long, dest)
    assert not dest.exists()
    report = v4.build(office, long, dest, preview=True)
    assert report["missing_variants"] == {"chrome-office": 1} and not report["complete"]
    assert len(v4.verify(dest, complete=False)) == 25
    with pytest.raises(ValueError, match="preview"):
        v4.verify(dest)


@pytest.mark.parametrize(
    "what",
    ["plan", "history", "sample", "image", "label", "holdout", "replay", "pending", "terminal", "memory"],
)
def test_source_checks_even_when_rehashed(snapshots, what):
    office, long, dest = snapshots
    folder = v4.BASE if what == "replay" else office
    data = v4._read(folder)
    if what == "plan":
        data["plan.json"]["quota"] = 0
    if what == "history":
        data["train.jsonl"][-1]["history"] = []
    if what == "sample":
        data["sampling.jsonl"][1]["weight"] = 2
    if what == "image":
        next((folder / "images").glob("*.png")).write_bytes(b"bad")
    if what == "label":
        next(iter(data["evidence.json"].values()))["audit"]["steps"][0]["label"] = "wrong"
    if what == "holdout":
        data["holdout.jsonl"] = []
    if what == "replay":
        data["train.jsonl"][0]["thought"] = "rewritten"
    if what == "pending":
        data["qc.json"]["dropped"] = [{"reason": "review unavailable"}]
    if what == "terminal":
        data["episodes.jsonl"][0]["final"]["success"] = False
    if what == "memory":
        data["steps.jsonl"][0]["memory"] = {"progress": "fabricated"}
    _save(folder, data, what != "replay")
    with pytest.raises(ValueError):
        v4.build(office, long, dest, preview=True)
    assert not dest.exists()


@pytest.mark.parametrize("what", ["history", "role", "counts", "frame", "manifest", "source"])
def test_staging_verifies_union_again(snapshots, what):
    office, long, dest = snapshots
    v4.build(office, long, dest)
    data = v4._read(dest)
    if what == "history":
        data["train.jsonl"][-1]["history"] = []
    if what == "role":
        data["sampling.jsonl"][0]["role"] = "new_demo"
    if what == "counts":
        data["qc.json"]["new_full_history_rows"] = 20
    if what == "frame":
        next((dest / "images").glob("*.png")).write_bytes(b"bad")
    if what == "manifest":
        data["manifest.json"]["sample_count"] = 10
    if what == "source":
        data["episodes.jsonl"][-1]["source_version"] = v4.OFFICE
    _save(dest, data, False)
    with pytest.raises(ValueError):
        v4.verify(dest)


def test_refill_pinned_parents_and_combined_gap(snapshots, monkeypatch):
    office, long, dest = snapshots
    source = v4._read(office)
    source["plan.json"]["quota"] = 2
    source["qc.json"]["complete"] = False
    monkeypatch.setitem(v4.PLANS, v4.OFFICE, qc.digest(source["plan.json"]))
    _save(office, source, True)
    for name, path in [(v4.OFFICE, office), (v4.LONG, long)]:
        monkeypatch.setitem(v4.PARENT_MANIFESTS, name, qc.sha((path / "manifest.json").read_bytes()))
    # New split with the same skill, a fresh seed, and an independent holdout.
    folder = dest.parent / "refill" / "checks" / "batch"
    extra = _fixture(folder, v4.REFILL, "office", 5)
    raw = (
        json.dumps(extra, ensure_ascii=False)
        .replace("chrome-office:0", "chrome-office:11")
        .replace("Complete office", "Complete new office")
        .replace("Held out office", "New holdout")
    )
    extra = json.loads(raw)
    plan = extra["plan.json"]
    plan.update(train_seeds=[11], holdout_seed=31, quota=5)
    plan["cases"][0]["seed"] = 11
    plan["cases"][1]["seed"] = extra["holdout.jsonl"][0]["seed"] = 31
    monkeypatch.setitem(v4.PLANS, v4.REFILL, qc.digest(plan))
    ep = extra["episodes.jsonl"][0]
    ep["seed"] = 11
    ep["recording"] = "attempt-" + "c" * 32
    eid = ep["episode_id"]
    steps = extra["steps.jsonl"]
    evidence = extra["evidence.json"][eid]
    frames = [s["input_sha256"] for s in steps]
    raw = [{k: v for k, v in s.items() if k not in ("id", "episode_id", "execution_image")} for s in steps]
    evidence["source"]["source"] = _source_digest(raw, frames)
    ep["fingerprint"] = qc.digest([[s["instruction"], s["input_sha256"], s["action"]] for s in steps])
    ep["evidence"] = evidence["audit"]["evidence"] = qc.sha(
        json.dumps(evidence["source"], ensure_ascii=False).encode()
    )
    report = extra["qc.json"]
    report["complete"] = False
    report["visual_review"]["episodes"][eid] = ep["evidence"]
    report["task_variants"]["chrome-office"] = [11]
    history = []
    for i, st in enumerate(steps):
        row, sample, history = qc.supervised(ep, st, evidence["audit"]["steps"][i]["label"], history, folder)
        del row["sft_bucket"], sample["sft_bucket"], sample["skills"]
        extra["train.jsonl"][i] = row
        extra["sampling.jsonl"][i] = sample
    _save(folder, extra, True)
    binding = {"plan": qc.digest(plan)}
    (folder.parent.parent / "binding.json").write_text(json.dumps(binding))
    monkeypatch.setattr(v4, "REFILL_BINDING", qc.digest(binding))
    report = v4.build(office, long, dest, refill=folder)
    assert report["complete"] and report["new_episodes"] == 3
    assert len(v4.verify(dest)) == 30
    monkeypatch.setitem(v4.PARENT_MANIFESTS, v4.OFFICE, "unapproved")
    with pytest.raises(ValueError, match="refill parent changed"):
        v4.verify(dest)
