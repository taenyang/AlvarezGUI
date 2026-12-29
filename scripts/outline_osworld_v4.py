"""Final V4 office revision: resample the observed title selection outline, never accept it as equal."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
import io
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from PIL import Image, ImageChops
from alvarezgui import osworld_quality as qc

if __package__:
    from . import refill_osworld_v4 as prior
else:
    import refill_osworld_v4 as prior

ot, batch = prior.ot, prior.batch
PARENT = "ow-teacher-v4-refill-1228"
PARENT_SHA = "cd363f6c593ed1bc1570dff230bca8697ea8f39a52b5e1f4c9869ed9bfac374c"
PARENT_BINDING = "a731dd6b666bc7233e08b8dc35cb7a041dd158474133d846627ea37a5352fa2f"
OUTLINE = "35908a02f94d62453eb2fde84e67c05dff40d2146dea7b96fe2b61e4977fbd77"
SKILLS = {
    "libreoffice_impress": ("trim-briefing", "repair-deck", "insert-copy"),
    "multi_apps": ("shift-roster",),
}
QUOTAS = {"repair-deck": 2, "insert-copy": 2, "trim-briefing": 5, "shift-roster": 1}
WAVE = batch.Batch("osworld-teacher-v4-outline-04", sys.modules[__name__], tuple(range(14, 30)), 30, 5)


def Case(domain, skill, seed):
    if skill not in SKILLS.get(domain, ()) or seed not in (*WAVE.seeds, WAVE.holdout):
        raise ValueError("unplanned outline revision")
    return prior.tasks.Case(domain, skill, seed)


def title_flicker(before, now):
    if prior_caret(before, now):
        return True
    with Image.open(io.BytesIO(before)) as a, Image.open(io.BytesIO(now)) as b:
        if a.size != (1920, 1080) or a.size != b.size:
            return False
        delta = ImageChops.difference(a.convert("RGB"), b.convert("RGB"))
        delta.paste((0, 0, 0), (805, 0, 1115, 32))
        return delta.getbbox() == (415, 286, 1346, 422) and ot.sha(delta.tobytes()) == OUTLINE


prior_caret = prior.tasks.caret_only


def freeze(root, config):
    parent = root.parent / PARENT
    binding = ot.read(parent / "binding.json")
    qc.require(ot.digest(binding) == PARENT_BINDING and (parent / "STOP").exists(), "refill not frozen")
    qc.require(ot.digest(ot.read(parent / "plan.json")) == binding["plan"], "parent plan changed")
    previous = ot.read(parent / "progress.json")
    qc.require(
        not previous["pending_reviews"] and not previous["unfinished"] and previous["missing"] == QUOTAS,
        "unexpected gaps",
    )
    snap = Path(ot.read(parent / "latest-preview.json")["path"])
    qc.require(ot.sha((snap / "manifest.json").read_bytes()) == PARENT_SHA, "refill manifest changed")
    for name, h in ot.read(snap / "manifest.json")["sha256"].items():
        qc.require(ot.sha((snap / name).read_bytes()) == h, "refill snapshot changed")
    plan = batch.plan(config, WAVE)
    original = ot.read(parent / "plan.json")
    qc.require(
        all(c in original["cases"] and c["seed"] in original["train_seeds"] for c in plan["cases"]),
        "new or held-out task",
    )
    used = {(e["skill"], e["seed"]) for e in batch.state(parent)[0]}
    qc.require(not any((c["skill"], c["seed"]) in used for c in plan["cases"]), "previously attempted seed")
    for name, h in {**original["sources"], **binding["sources"]}.items():
        qc.require(ot.sha(Path(__file__).with_name(name).read_bytes()) == h, "changed source: " + name)
    for name in prior.PARENTS:
        for file, h in ot.read(root.parent / name / "binding.json")["sources"].items():
            qc.require(ot.sha(Path(__file__).with_name(file).read_bytes()) == h, "changed source: " + file)
    spec = dict(plan=ot.digest(plan), parent=PARENT_SHA, quota=QUOTAS, outline=OUTLINE)
    for name, obj in [("plan.json", plan), ("binding.json", spec)]:
        if (root / name).exists():
            qc.require(ot.read(root / name) == obj, "changed revision")
        else:
            qc.require(not (root / "recording").exists(), "unbound evidence")
            ot.save(root / name, obj)
    return spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--jobs", type=int, choices=range(1, 7), default=6)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan-only", action="store_true")
    mode.add_argument("--max-attempts", type=int, choices=range(1, 81))
    args = parser.parse_args()
    root = args.root.resolve()
    os.umask(0o077)
    root.mkdir(parents=True, exist_ok=True)
    # Process-local revision; reuse the original teacher, retry budget, validation, and evidence writer.
    prior.WAVE = WAVE
    prior.QUOTAS = QUOTAS
    prior.tasks.caret_only = title_flicker
    prior.runner.tasks = sys.modules[__name__]
    ot.TEACH += prior.runner.GUIDANCE + prior.tasks.GUIDANCE
    ot.REVIEW += prior.runner.REVIEW_GUIDANCE
    with ExitStack() as stack:
        for f in [
            root.parent / next(iter(prior.PARENTS)) / "expansion.lock",
            *(root.parent / k / "lock" for k in (*prior.PARENTS, PARENT)),
            root / "lock",
        ]:
            lock = stack.enter_context(f.open("a" if f.parent == root else "r"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings = batch.Settings(_env_file=(".env", "var/osworld.env"))
        print(freeze(root, SimpleNamespace(tasks_dir=settings.osworld_tasks_dir)), flush=True)
        report, _ = prior.progress(root)
        if not args.plan_only and not (root / "STOP").exists():
            config, tok = ot.setup()
            prior.tasks.install_capture(ot)
            if report["pending_reviews"]:
                prior.runner.retry_reviews(root, tok)
            prior.collect(root, config, tok, args.jobs, args.max_attempts)
        print(json.dumps(prior.progress(root)[0]), flush=True)


if __name__ == "__main__":
    main()
