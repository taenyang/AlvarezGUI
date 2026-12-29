"""OSWorld pilot controller. No Android round mutation and no implicit GPU submission."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from alvarezgui import osworld_quality as qc, osworld_rsi as ow, osworld_v5_rsi as v5, working_memory as wm
from alvarezgui.config import Settings
from alvarezgui.db import connect
from alvarezgui.h800_launcher import to_cfs
from alvarezgui.registry import RegistryStore, TrainingRunRequest
from alvarezgui.rsi_replay import base_training_run
from alvarezgui.training_agent import ControlPlane

ROOT = Path(__file__).resolve().parents[1]
LOCAL = Path("/home/alvarez-datasets") / ow.RELEASE
CFS = to_cfs(str(LOCAL))
require = qc.require


def request(stage, state):
    if stage == "train":
        return dict(
            algorithm="sft",
            base_model=state["base"],
            dataset_version=ow.RELEASE,
            environment_version="osworld-ubuntu-824274da",
            reward_version="osworld-teacher-v4",
            runtime_backend="osworld",
            config=dict(
                model_name="sft-osworld-v4-office-100",
                finetuning_method="lora",
                train_merger_mlp=True,
                output_format=qc.FORMAT,
                accelerator="h800",
                batch_size=1,
                gradient_accumulation=16,
                epochs=1,
                learning_rate=1e-5,
                seed=42,
                shuffle=True,
                gradient_checkpointing=True,
                cache_preprocessed=True,
                resume_every_updates=10,
                eval_trials=0,
                sft_plan=dict(
                    schedule="cosine", warmup_ratio=0.05, min_lr_ratio=0.1, sampling="original", cover_all=True
                ),
            ),
        )
    return dict(
        model_versions=[state["base"], state["candidate"]],
        name="RSI · OSWorld V4 · Reference 50",
        tasks=ow.task_set(),
        run_id=state["run_id"],
        trials_per_task=1,
        step_budget="fixed",
        max_steps=ow.BUDGET,
        temperature=0,
        seed=0,
        accelerator="h800",
        runtime_backend="osworld",
        output_format=qc.FORMAT,
    )


def preflight(work, stage, body):
    # A local operator supplies fresh node-by-node attestations after the live protocol probes.
    path = work / (stage + "-preflight.json")
    require(path.is_file(), f"missing live preflight: {path}")
    report = ow.read(path)
    require(
        report["request"] == qc.digest(body) and 0 <= time.time() - report["at"] < 300,
        "expired or mismatched preflight",
    )
    for name in ("alvarez-platform", "alvarez-h800-launcher"):
        pid = int(
            subprocess.check_output(["systemctl", "show", name, "-p", "MainPID"], text=True).split("=")[1]
        )
        require(
            pid > 0 and report["pids"][name] == pid and (Path("/proc") / str(pid) / "cwd").resolve() == ROOT,
            "service changed after probe",
        )
    memory = (body.get("config", {}) if stage == "train" else body).get("output_format") == wm.DESKTOP_FORMAT
    files = [
        "registry",
        "app",
        "osworld_quality",
        "osworld_v4_release",
        "h800_launcher",
        "model_service",
        "policy_training",
        "policy_output",
        "sglang_adapter",
        "training_agent",
        "sft_plan",
    ]
    if memory:
        files += ["working_memory", "consumer", "model", "osworld_v5_rsi", "osworld_rsi", "console_store"]
        require(report.get("migration_032") is True, "desktop memory migration not confirmed")
    require(
        all(report["sources"][n] == qc.sha((ROOT / "src/alvarezgui" / f"{n}.py").read_bytes()) for n in files),
        "source drift",
    )
    require(
        len(report["gpu"]) >= (2 if stage == "evaluate" else 1)
        and all(
            g["uid"]
            and g["worker_verified"] is True
            and g["protocol"] == (wm.DESKTOP_FORMAT if memory else qc.FORMAT)
            and g["history"] == 16
            and g["tokens"] == (wm.OUTPUT_TOKENS if memory else 256)
            and (not memory or (g.get("profile") == wm.PATCH and g.get("memory_tokens") == wm.MEMORY_TOKENS))
            and g["probe_ok"] is True
            for g in report["gpu"]
        ),
        "GPU protocol",
    )
    require(len(set(g["uid"] for g in report["gpu"])) == len(report["gpu"]), "duplicate GPU evidence")
    if stage == "evaluate":
        require(
            set(report["workers"]) == {"209", "212", "213", "215"}
            and all(
                w["pid"] > 0
                and w["code_verified"] is True
                and w["timing"] == "reference"
                and w["route_verified"] is True
                and (not memory or w.get("memory_verified") is True)
                for w in report["workers"].values()
            ),
            "worker parity",
        )


def export(root, script, dest):
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script), str(root), "--preview", str(dest)],
        cwd=ROOT,
        check=True,
    )


def assemble(data, work, preview):
    from alvarezgui import osworld_v4_release as release

    candidate = work / ("preview-" + str(time.time_ns()) if preview else "verified")
    if not preview:
        require(ow.status(data)["ready"], "incomplete: both waves need 5 verified variants per skill")
    if candidate.exists():
        release.verify(candidate, image_root=LOCAL)
        return candidate
    inputs = []
    waves = ow.active_waves(data)
    with ExitStack() as stack:
        if not preview:
            for key, (name, _, target) in waves.items():
                folder = data / name
                lock = stack.enter_context((folder / "lock").open("r"))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                # A full collector snapshot must be the last completed (not merely recorded) batch.
                info = ow.read(folder / "latest-preview.json")
                current = ow.read(folder / "progress.json")
                require(
                    current["accepted"] == info["accepted"] == target
                    and not current["pending_reviews"]
                    and not current["unfinished"]
                    and (
                        ("refill" in waves and key != next(reversed(waves)))
                        or (current["complete"] and current["attempts"] == info["attempts"])
                    ),
                    "stale preview",
                )
        for name, _, _ in waves.values():
            folder = data / name
            if preview and name in (ow.REFILL, ow.OUTLINE) and not (folder / "latest-preview.json").exists():
                continue
            path = (ROOT / ow.read(folder / "latest-preview.json")["path"]).resolve()
            require(path.parent == (folder / "checks").resolve(), "unexpected preview directory")
            inputs.append(path)
        release.build(
            *inputs[:2],
            candidate,
            image_root=candidate if preview else LOCAL,
            preview=preview,
            refill=inputs[2] if len(inputs) >= 3 else None,
            outline=inputs[3] if len(inputs) == 4 else None,
        )
    return candidate


def publish(candidate, cp, db, *, version=ow.RELEASE):
    local = LOCAL.parent / version
    verify = v5.verify_release if version in (v5.CONTROL, v5.VERSION) else qc.verify_release
    require(Path("/ainf-cfs").is_mount(), "CFS not mounted")
    manifest = (candidate / "manifest.json").read_bytes()
    for dest in (to_cfs(str(local)), local):
        require(not dest.is_symlink(), "symlink destination")
        if not dest.exists():
            with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".ow-rsi-") as tmp:
                out = Path(tmp) / version
                subprocess.run(
                    ["rsync", "-a", "--chmod=D755,F644", str(candidate) + "/", str(out) + "/"], check=True
                )
                require((out / "manifest.json").read_bytes() == manifest, "copy mismatch")
                verify(version, out, image_root=local)
                require(not os.path.lexists(dest), "concurrent publication")
                out.rename(dest)
        require((dest / "manifest.json").read_bytes() == manifest, "different version already exists")
        verify(version, dest, image_root=local)
    body = {
        k: json.loads(manifest)[k]
        for k in ["dataset_version", "schema_version", "output_format", "sample_count"]
    }
    body["source"] = (local / "train.jsonl").as_uri()
    entry = next((r for r in RegistryStore(db).list_datasets() if r["dataset_version"] == version), None)
    if not entry:
        entry = cp.call("POST", "/internal/v1/datasets", body)
    require(all(entry[k] == v for k, v in body.items()), "registration mismatch")
    require(cp.call("GET", f"/api/v1/datasets/{version}/qc") == ow.read(local / "qc.json"), "QC readback")
    return qc.sha(manifest)


def record(data, jobs, attempts):
    # Share the original expansion lease, including when both collectors are between waves.
    waves = ow.active_waves(data)
    if "refill" in waves:
        name, script, _ = waves[next(reversed(waves))]
        if not (data / name / "STOP").exists():
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / script),
                    str(data / name),
                    "--jobs",
                    str(jobs),
                    "--max-attempts",
                    str(min(80 if name == ow.OUTLINE else 160, attempts)),
                ],
                cwd=ROOT,
                check=True,
            )
        return
    office = data / ow.WAVES["office"][0]
    with (office / "expansion.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        roots = [data / name for name, _, _ in ow.WAVES.values()]
        while attempts > 0 and not any((d / "STOP").exists() for d in roots):
            advanced = False
            for name, script, _ in ow.WAVES.values():
                root = data / name
                before = ow.read(root / "progress.json")
                if before["complete"] or not set(before["missing"]) - set(before["exhausted"]):
                    continue
                if any((d / "STOP").exists() for d in roots):
                    return
                with next(d / "lock" for d in roots if d != root).open("r") as other:
                    fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    subprocess.run(
                        [
                            sys.executable,
                            str(ROOT / "scripts" / script),
                            str(root),
                            "--jobs",
                            str(jobs),
                            "--max-attempts",
                            str(min(attempts, 12)),
                        ],
                        cwd=ROOT,
                        check=True,
                    )
                    q = ow.read(root / "progress.json")
                    require(
                        not (q["unfinished"] or q["pending_reviews"] or q["failures"].get("pipeline_error")),
                        "review/cleanup required",
                    )
                    used = q["attempts"] - before["attempts"]
                    if not used:
                        return
                    advanced = True
                    attempts -= used
                    if q["accepted"]:
                        dest = root / "checks" / f"rsi-{q['attempts']:04d}-{time.time_ns()}"
                        export(root, script, dest)
                        ow.save(
                            root / "latest-preview.json",
                            dict(
                                path=str(dest), attempts=q["attempts"], accepted=q["accepted"], rows=q["rows"]
                            ),
                        )
                if attempts <= 0:
                    break
            if not advanced:
                break


def next_stage(state, snapshot):
    # One transition at a time: idempotent restart after a stopped controller.
    if not state:
        raise ValueError("diagnose a completed V3 evaluation first")
    status = state["status"]
    if status == "DIAGNOSED":
        if snapshot["running"] or any(w["stopped"] for w in snapshot["waves"]):
            return None
        if snapshot["ready"]:
            return "publish"
        return "record" if any(set(w["missing"]) - set(w["exhausted"]) for w in snapshot["waves"]) else None
    return {"BUILT": "train", "SUBMITTED": "evaluate", "EVALUATING": "verdict"}.get(status)


def advance(args, settings, work):
    data = settings.data_dir.resolve()
    if args.stage == "advance":
        snapshot = ow.status(data)
        args.stage = next_stage(snapshot["round"], snapshot)
        if not args.stage:
            print("No transition: active, paused, blocked or reviewed")
            return
    if args.stage == "record":
        return record(data, args.jobs, args.attempts)
    if args.stage == "preview":
        candidate = assemble(data, work, True)
        report = ow.read(candidate / "qc.json")
        print(
            candidate,
            {k: report[k] for k in ("rows", "new_rows", "new_episodes", "new_full_history_rows", "complete")},
        )
        return
    file = work / "round.json"
    state = ow.read(file) if file.exists() else {}

    def update(stage, **kw):
        state.update(status=stage, **kw)
        ow.save(file, state)
        print(stage, flush=True)

    if args.stage == "diagnose":
        require(not state and args.eval_id and args.base, "new source eval and V3 base required")
        with connect(settings) as db:
            db.read_only = True
            run = base_training_run(db, args.base)
            require(
                run and run["dataset_version"] == qc.MERGED and run["status"] == "SUCCEEDED", "not V3 lineage"
            )
            rows = ow.trials(db, args.eval_id, settings.osworld_tasks_dir)
            diagnosis = ow.diagnose(rows, args.base)
        return update(
            "DIAGNOSED",
            policy=ow.POLICY,
            source=args.eval_id,
            base=args.base,
            diagnosis=diagnosis,
            task_digest=qc.digest(ow.task_set()),
        )
    require(
        state and state["policy"] == ow.POLICY and state["task_digest"] == qc.digest(ow.task_set()),
        "missing or stale round",
    )
    cp = ControlPlane(
        "http://127.0.0.1:" + str(settings.console_port),
        settings.console_password.get_secret_value(),
        timeout=180,
    )
    if args.stage == "publish":
        require(state["status"] == "DIAGNOSED", "already published")
        candidate = assemble(data, work, False)
        with connect(settings) as db:
            db.autocommit = True
            digest = publish(candidate, cp, db)
        return update("BUILT", dataset=ow.RELEASE, manifest=digest)
    if args.stage == "train":
        require(state["status"] == "BUILT", "not built or already submitted")
        for path in (LOCAL, CFS):
            require(
                qc.sha((path / "manifest.json").read_bytes()) == state["manifest"], "published inputs changed"
            )
            qc.verify_release(ow.RELEASE, path, image_root=LOCAL)
        with connect(settings) as db:
            store = RegistryStore(db)
            store.require_full_weights([state["base"]])
            require(store.continuation_adapter(state["base"]), "V3 continuation adapter required")
            require(
                any(
                    r["dataset_version"] == ow.RELEASE and r["source"] == (LOCAL / "train.jsonl").as_uri()
                    for r in store.list_datasets()
                ),
                "dataset not registered",
            )
        body = request("train", state)
        TrainingRunRequest.model_validate(body)
        ow.save(work / "train-request.json", body)
        preflight(work, "train", body)
        r = cp.call("POST", "/api/v1/training/runs", body, {"Idempotency-Key": ow.RELEASE + ":train"})
        return update("SUBMITTED", run_id=r["run_id"])
    if args.stage == "evaluate":
        require(state["status"] == "SUBMITTED", "no pending training run")
        with connect(settings) as db:
            store = RegistryStore(db)
            run = store.get_training_run(state["run_id"])
            require(
                run
                and run["status"] == "SUCCEEDED"
                and run["dataset_version"] == ow.RELEASE
                and run["base_model"] == state["base"],
                "training incomplete or wrong lineage",
            )
            adapter = run["metrics"]["model_version"]
            state["candidate"] = adapter + "-merged"
            store.require_full_weights([state["base"], state["candidate"]])
            require(
                store.get_model_version(state["candidate"])["metrics"]["merged_from"] == adapter, "wrong merge"
            )
        body = request("evaluate", state)
        ow.save(work / "evaluate-request.json", body)
        preflight(work, "evaluate", body)
        r = cp.call("POST", "/api/v1/evaluations", body, {"Idempotency-Key": state["run_id"] + ":auto-eval"})
        return update("EVALUATING", eval_id=r["eval_id"])
    if args.stage == "promote":
        require(
            state["status"] == "REVIEWED"
            and state["decision"]["eligible"]
            and args.confirm == state["candidate"],
            "only an explicitly confirmed eligible desktop candidate may advance",
        )
        with connect(settings) as db:
            store = RegistryStore(db)
            store.require_full_weights([state["base"], state["candidate"]])
            pair = state["base"], state["candidate"]
            rows = ow.trials(
                db, state["eval_id"], settings.osworld_tasks_dir, pair=pair, run_id=state["run_id"]
            )
            require(ow.verdict(rows, *pair) == state["decision"], "paired evidence has changed")
        return update("PROMOTED", champion=state["candidate"])
    require(args.stage == "verdict" and state["status"] == "EVALUATING", "no paired result")
    with connect(settings) as db:
        db.read_only = True
        pair = state["base"], state["candidate"]
        rows = ow.trials(db, state["eval_id"], settings.osworld_tasks_dir, pair=pair, run_id=state["run_id"])
        decision = ow.verdict(rows, *pair)
    update("EVALUATING" if decision["invalid"] else "REVIEWED", decision=decision)


def adaptive_command(adaptive, argv):
    # The adaptive runner binds the exact judge prompt into each batch's contract.
    # Keep the first batch reproducible without weakening source checks.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--batch', type=int, default=1)
    args, _ = parser.parse_known_args(argv)
    require(args.batch != 50, 'batch 0050 is reserved for correction50')
    if args.batch == 1:
        return adaptive.main(argv)
    original = adaptive.student.JUDGE
    adaptive.student.JUDGE = (
        'All student and history coordinates are NORMALIZED integers from 0 to 999, not pixels. '
        'The screenshot is 1920 by 1080. For a point (x,y), inspect pixel '
        '(round(x * 1.92), round(y * 1.08)). Apply this to both drag endpoints. '
        'Never compare normalized coordinates directly with screenshot pixels. '
        'Different points within the same control are valid. Only reject a coordinate if the '
        'converted point clearly misses the intended control. If unclear, use uncertain.\n'
        + original)
    try:
        return adaptive.main(argv)
    finally:
        adaptive.student.JUDGE = original


def main():
    if sys.argv[1:2] == ['correction50']:
        os.chdir(ROOT)
        if __package__:
            from .osworld_correction50 import main as cohort
        else:
            from osworld_correction50 import main as cohort
        return cohort(sys.argv[2:])
    if sys.argv[1:2] == ['adaptive']:
        # Separate evidence and lock: never claim or mutate a frozen V5 demonstration slot.
        os.chdir(ROOT)
        if __package__:
            from . import osworld_adaptive as adaptive
        else:
            import osworld_adaptive as adaptive
        # 0001 predates explicit coordinate calibration. Keep its frozen judge for replay only.
        return adaptive_command(adaptive, sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__, epilog='Independent skill discovery: adaptive --help')
    parser.add_argument(
        "stage",
        choices=(
            "diagnose",
            "pause",
            "resume",
            "build",
            "record",
            "preview",
            "publish",
            "train",
            "evaluate",
            "verdict",
            "advance",
            "promote",
        ),
    )
    parser.add_argument("--release", choices=("v4", "v5"), default="v4")
    parser.add_argument("--wave", choices=sorted(set(v5.QUOTAS) - {"pilot"}))
    parser.add_argument("--eval-id")
    parser.add_argument("--base")
    parser.add_argument("--confirm", help="exact merged version; required for manual promotion")
    parser.add_argument("--jobs", type=int, choices=range(1, 7), default=6)
    parser.add_argument("--attempts", type=int, default=12)
    args = parser.parse_args()
    require(1 <= args.attempts <= 210, "attempt limit")
    os.chdir(ROOT)
    os.umask(0o077)
    settings = Settings(_env_file=(".env", "var/platform.env"))
    require((settings.postgres_host, settings.postgres_port) == ("10.41.51.215", 15432), "unexpected DB")
    if args.release == 'v5':
        if __package__:
            from .osworld_v5_controller import dispatch
        else:
            from osworld_v5_controller import dispatch
        return dispatch(args, settings, sys.modules[__name__])
    require(args.stage not in ('pause', 'resume', 'build') and not args.wave, 'V5 only')
    work = settings.data_dir.resolve() / "rsi-osworld" / ow.RELEASE
    work.mkdir(parents=True, exist_ok=True)
    with (work / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        advance(args, settings, work)


if __name__ == "__main__":
    main()
