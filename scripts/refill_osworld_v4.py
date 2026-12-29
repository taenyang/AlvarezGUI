"""Bounded V4 refill with fresh seeds, unchanged terminal checks, independent visual audit."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import queue
import shutil
from types import SimpleNamespace

from alvarezgui import osworld_quality as qc

if __package__:
    from . import collect_osworld_v4 as runner, osworld_v4_refill_tasks as tasks
else:
    import collect_osworld_v4 as runner
    import osworld_v4_refill_tasks as tasks

batch, ot = runner.batch, runner.ot
WAVE = batch.Batch(
    "osworld-teacher-v4-refill-03", tasks, tuple(range(tasks.FIRST, tasks.HOLDOUT)), tasks.HOLDOUT, 5
)
QUOTAS = {**dict.fromkeys(tasks.SKILLS["libreoffice_impress"], 5), "shift-roster": 4, "dispatch-register": 1}
PARENTS = {
    "ow-teacher-v4-1228": "512894b3e8502de0c90e121f59e33c9d96dde6acabd2f04a1c9859352d20d5dd",
    "ow-teacher-v4-long-1228": "1efb233ffec7a738ba95178ec52c957eab7260255790094ef1fc1aa0d2c53755",
}


def freeze(root, config):
    plan = batch.plan(config, WAVE)
    previous, missing = set(), {}
    for folder, digest in PARENTS.items():
        parent = root.parent / folder
        report = ot.read(parent / "progress.json")
        qc.require(not report["pending_reviews"] and not report["unfinished"], "parent not drained")
        missing.update(report["missing"])
        snapshot = Path(ot.read(parent / "latest-preview.json")["path"]).resolve()
        qc.require(
            snapshot.parent == (parent / "checks").resolve()
            and ot.sha((snapshot / "manifest.json").read_bytes()) == digest,
            "parent preview changed",
        )
        for name, expected in ot.read(snapshot / "manifest.json")["sha256"].items():
            qc.require(ot.sha((snapshot / name).read_bytes()) == expected, "parent checksum: " + name)
        qc.require(
            {e["folder"] for e in batch.state(parent)[1]}
            == {e["recording"] for e in map(json.loads, (snapshot / "episodes.jsonl").open())},
            "parent acceptance changed",
        )
        previous.update(c["goal"].strip().casefold() for c in ot.read(snapshot / "plan.json")["cases"])
        for name, h in ot.read(parent / "binding.json")["sources"].items():
            qc.require(
                ot.sha(Path(__file__).with_name(name).read_bytes()) == h, "parent source changed: " + name
            )
    qc.require(missing == QUOTAS, "unexpected gap")
    qc.require(ot.sha((runner.BASE / "manifest.json").read_bytes()) == qc.MERGED_MANIFEST, "unexpected V3")
    for name in ("episodes.jsonl", "holdout.jsonl"):
        raw = (runner.BASE / name).read_bytes()
        qc.require(ot.sha(raw) == ot.read(runner.BASE / "manifest.json")["sha256"][name], "V3 changed")
        previous.update(json.loads(line)["goal"].strip().casefold() for line in raw.splitlines())
    qc.require(not previous.intersection(c["goal"].strip().casefold() for c in plan["cases"]), "duplicate goal")
    sources = [Path(__file__), Path(tasks.office.__file__), Path(tasks.long.__file__), Path(runner.__file__)]
    binding = dict(
        plan=ot.digest(plan),
        parents=PARENTS,
        quota=QUOTAS,
        sources={p.name: ot.sha(p.read_bytes()) for p in sources},
    )
    for name, obj in [("plan.json", plan), ("binding.json", binding)]:
        if (root / name).exists():
            qc.require(ot.read(root / name) == obj, "changed refill: " + name)
        else:
            qc.require(not (root / "recording").exists(), "orphaned evidence")
            ot.save(root / name, obj)
    return binding


def choices(events):
    counts = Counter((e["skill"], e["seed"]) for e in events)
    solved = {(e["skill"], e["seed"]) for e in events if e["status"] == "accepted"}
    by_skill = Counter(k for k, _ in solved)
    pending = []
    for d, k in batch.tasks(WAVE):
        need = QUOTAS[k] - by_skill[k]
        qc.require(need >= 0, "refill quota exceeded")
        for seed in WAVE.seeds:
            if not need:
                break
            tried = counts[k, seed]
            if (k, seed) not in solved and tried < 2:
                pending.append(
                    (QUOTAS[k] - by_skill[k] - need, tasks.Case(d, k, seed), ot.BACKUP if tried else ot.PRIMARY)
                )
                need -= 1
    return [(c, m) for _, c, m in sorted(pending, key=lambda p: p[0])]


def progress(root):
    events, passed = batch.state(root)
    todo = choices(events)
    by_skill = Counter(e["skill"] for e in passed)
    keys = {(e["skill"], e["seed"]) for e in passed}
    qc.require(
        len(keys) == len(passed) and all(e["skill"] in QUOTAS and e["seed"] in WAVE.seeds for e in events),
        "refill split",
    )
    missing = {k: v - by_skill[k] for k, v in QUOTAS.items() if v > by_skill[k]}
    labels = Counter(
        v["label"] for e in passed for v in ot.read(root / "recording" / e["folder"] / "review.json")["steps"]
    )
    pending = [e["folder"] for e in events if e.get("reason") == "review unavailable"]
    unfinished = [p.name for p in (root / "recording").glob("attempt-*") if not (p / "event.json").is_file()]
    report = dict(
        target=sum(QUOTAS.values()),
        attempts=len(events),
        accepted=len(passed),
        by_skill=by_skill,
        rows=sum(e["steps"] for e in passed),
        labels=labels,
        missing=missing,
        exhausted=sorted(set(missing) - {c.skill for c, _ in todo}),
        full_history_rows=sum(max(0, e["steps"] - 16) for e in passed),
        long_episodes=sum(e["steps"] > 16 for e in passed),
        failures=Counter(qc.classify_failure(e) for e in events if e["status"] != "accepted"),
        pending_reviews=pending,
        unfinished=unfinished,
        complete=not (missing or pending or unfinished),
    )
    ot.save(root / "progress.json", report)
    return report, todo


def collect(root, config, tok, jobs, budget):
    runner.preflight(9520, jobs, config.memory)
    slots = queue.Queue()
    for i in range(jobs):
        slots.put(i)
    with ThreadPoolExecutor(jobs) as pool:
        while budget > 0 and not (root / "STOP").exists():
            q, todo = progress(root)
            qc.require(
                not q["unfinished"] and not q["pending_reviews"], "unfinished attempts or pending review"
            )
            if not todo or not batch.allowed():
                break
            qc.require(shutil.disk_usage(root).free > 40 * 1024**3, "insufficient storage")
            futures = [
                pool.submit(batch.attempt, root, config, tok, case, model, slots)
                for case, model in todo[: min(jobs, budget)]
            ]
            results = []
            for future in as_completed(futures):
                event = future.result()
                if event:
                    results.append(event)
                    budget -= 1
                progress(root)
            if not (root / "STOP").exists():
                runner.retry_reviews(root, tok)
            q, _ = progress(root)
            if q["accepted"] and not q["pending_reviews"] and not q["unfinished"]:
                dest = root / "checks" / f"verified-{q['attempts']:04d}"
                if not dest.exists():
                    meta = batch.export(root, dest, config, tok, WAVE)
                    qc.require(
                        (meta["episodes"], meta["sample_count"]) == (q["accepted"], q["rows"]), "preview count"
                    )
                    ot.save(
                        root / "latest-preview.json",
                        dict(path=str(dest), attempts=q["attempts"], accepted=q["accepted"], rows=q["rows"]),
                    )
            print(json.dumps(q), flush=True)
            if (
                not results
                or any(e["status"] == "error" for e in results)
                or all(e["status"] == "unavailable" for e in results)
            ):
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=6)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan-only", action="store_true")
    mode.add_argument("--max-attempts", type=int, choices=range(1, 161))
    args = parser.parse_args()
    os.umask(0o077)
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    runner.tasks = tasks
    ot.TEACH += runner.GUIDANCE + tasks.GUIDANCE
    ot.REVIEW += runner.REVIEW_GUIDANCE
    with ExitStack() as stack:
        for f in [
            root.parent / next(iter(PARENTS)) / "expansion.lock",
            *(root.parent / k / "lock" for k in PARENTS),
            root / "lock",
        ]:
            lock = stack.enter_context(f.open("a" if f.parent == root else "r"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings = batch.Settings(_env_file=(".env", "var/osworld.env"))
        print(freeze(root, SimpleNamespace(tasks_dir=settings.osworld_tasks_dir)), flush=True)
        report, _ = progress(root)
        if not args.plan_only and not (root / "STOP").exists():
            config, tok = ot.setup()
            tasks.install_capture(ot)
            if report["pending_reviews"]:
                runner.retry_reviews(root, tok)
            collect(root, config, tok, args.jobs, args.max_attempts)
        print(json.dumps(progress(root)[0]), flush=True)


if __name__ == "__main__":
    main()
