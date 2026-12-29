from types import SimpleNamespace
from unittest.mock import Mock
import fcntl
import json

import pytest
from alvarezgui import osworld_rsi as desktop, rsi_signals as signals, rsi, osworld_quality as qc
from alvarezgui.console_store import EvaluationRequest
from alvarezgui.registry import TrainingRunRequest
from scripts import osworld_rsi as controller, osworld_v5_plan as planner


def test_screen_aware_repeat_ignores_notes_not_ui_changes():
    steps = [
        dict(step_id=i, screen_hash="h", action=dict(type="tap", x=1, y=2, thought=str(i), memory={"i": i}))
        for i in range(6)
    ]
    assert signals.trace(steps) == dict(
        steps=6, max_stuck=6, first_loop=3, duplicates=5, final_action="tap", hashes=6
    )
    steps[2]["screen_hash"] = "different"
    steps[4]["action"]["x"] = 10
    assert signals.trace(steps)["max_stuck"] == 2
    for s in steps:
        s["screen_hash"] = None
    assert signals.trace(steps)["max_stuck"] == 0
    assert signals.trace(steps)["first_loop"] is None


def test_desktop_repeat_separates_alternating_screens_and_action_only():
    steps = [dict(step_id=i, screen_hash=str(i % 2), action=dict(type="tap", x=i % 2, thought=str(i)))
             for i in range(10)]
    stats = signals.trace(steps, desktop=True)
    assert stats["max_stuck"] == stats["max_action_run"] == 1 and stats["max_pair_visits"] == 5
    for step in steps:
        step["action"]["x"] = 1
        step["screen_hash"] = str(step["step_id"])
    assert signals.trace(steps, desktop=True)["max_action_run"] == 10
    steps[5]["screen_hash"] = None
    assert signals.trace(steps, desktop=True)["max_action_run"] == 5


def test_desktop_diagnosis_separates_recovery_and_feasibility():
    rows = [dict(version=v, task=f"secret-{i}", domain="calc", official_infeasible=i == 2,
                 state=state, max_pair_visits=6, max_action_run=10, evidence=True)
            for v, states in [("a", ["timeout", "failed_stop", "ok"]), ("b", ["ok", "timeout", "timeout"])]
            for i, state in enumerate(states)]
    d = desktop.diagnose(rows, "b")
    assert d["stuck"] == 0 and d["regular"]["revisited"] == d["regular"]["repeated_action"] == 1
    assert d["domains"][0]["needs"] == {"feasibility": 1, "recovery": 1}
    assert d["comparison"]["regular"]["net"] == 1 and d["comparison"]["infeasible"]["net"] == -1
    assert d["comparison"]["net"] == 0 and "secret" not in str(d)
    assert d["comparison"]["by_domain"]["calc"]["down"] == 1
    rows[-1]["state"] = "invalid_output"
    assert desktop.diagnose(rows, "b")["domains"][0]["needs"]["format"] == 1
    assert desktop.diagnose(rows[:3], "a")["comparison"] is None
    rows[-2]["evidence"] = False
    d = desktop.diagnose(rows, "b")
    assert not d["comparison"]["complete"] and d["domains"][0]["recovery_quota"] == 0
    assert d["incomplete_evidence"] == 1


def test_v5_brief_and_increment_coverage(tmp_path):
    plan = planner.brief()
    assert plan["status"] == "design_only" and (plan["target"], plan["skills"]) == (100, 46)
    assert {g["group"]: g["target"] for g in plan["groups"]}["recovery"] == 25
    steps = [dict(id=str(i), episode_id=str(i), step_id=0, action=dict(type="tap")) for i in range(2)]
    samples = [dict(step_uid=str(i), role=role, skills=["calc", "sort", "tap"], review="recovery")
               for i, role in enumerate(["replay", "new_demo"])]
    hashes = {}
    for name, rows in [("steps.jsonl", steps), ("sampling.jsonl", samples)]:
        raw = "\n".join(map(json.dumps, rows)).encode()
        hashes[name] = qc.sha(raw)
        (tmp_path / name).write_bytes(raw)
    desktop.save(tmp_path / "manifest.json", dict(dataset_version=qc.V4, sha256=hashes))
    mix = planner.training_mix(tmp_path)
    assert mix["episodes"] == mix["rows"] == 1 and mix["actions"] == {"tap": 1}
    assert mix["review_labels"] == {"recovery": 1} and "scroll" in mix["absent_actions"]
    (tmp_path / "sampling.jsonl").write_bytes(b"")
    with pytest.raises(ValueError, match="changed V4 metadata"):
        planner.training_mix(tmp_path)


def test_recovery_requires_evidence_and_reserves_clean():
    t = dict(
        seeds=3,
        base_invalid_output=0,
        base_n=4,
        failed_stops=0,
        stuck_trials=3,
        gap_from=["ep"],
        evidence="step 4",
        gap_by="reviewer",
        recovery_skill="在错误页签识别错误，切换回正确页签",
    )
    for bad in [dict(recovery_skill=""), dict(gap_from=[]), dict(base_invalid_output=4), dict(stuck_trials=0)]:
        assert "recovery_count" not in signals.recovery_plan(dict(t, **bad))
    assert signals.recovery_plan(t)["recovery_count"] == 2
    assert signals.recovery_plan(dict(t, seeds=2))["clean_count"] == 1
    assert signals.recovery_plan(dict(t, stuck_trials=0, failed_stops=1))["recovery_count"] == 1


def test_history_coverage_excludes_derived_views():
    row = dict(history=[{}] * 8, history_steps=8, episode_id="t", sft_bucket="recovery")
    report = signals.coverage(
        [row, dict(row, memory_variant="reset"), dict(row, history=[], done=True, sft_bucket="basic")]
    )
    assert report == dict(
        rows=2, episodes=1, full_history_rows=1, full_history_episodes=1, recovery_rows=1, terminal_rows=1
    )


def test_flaky_opt_in_and_stop_counts():
    rows = [
        dict(
            version="v",
            task="VlcCreatePlaylist",
            trial=i,
            state="ok" if i == 0 else "fail",
            final_action="terminate",
            max_stuck=3,
        )
        for i in range(4)
    ]
    assert not rsi.complete_diagnosis(rows, "v")[1]
    _, picks = rsi.complete_diagnosis(rows, "v", include_flaky=True)
    assert picks[0]["base_ok"] == 1 and picks[0]["stuck_trials"] == picks[0]["failed_stops"] == 3
    assert not rsi.complete_diagnosis(rows[:3], "v", include_flaky=True)[1]
    assert not rsi.complete_diagnosis(
        [dict(r, state="ok") if r["trial"] < 3 else r for r in rows], "v", include_flaky=True
    )[1]


def test_desktop_status_counts_only_real_inflight(tmp_path):
    s = desktop.status(tmp_path)
    assert not s["ready"] and not s["running"]
    for name, _, target in desktop.WAVES.values():
        d = tmp_path / name
        desktop.save(d / "progress.json", dict(complete=True, accepted=target))
    assert desktop.status(tmp_path)["ready"]
    desktop.save(d / "recording/attempt-x/case.json", {})
    with (d / "lock").open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        assert not desktop.status(tmp_path)["ready"] and desktop.status(tmp_path)["running"]
    assert not desktop.status(tmp_path)["running"]


def test_requests_separate_training_and_reference_pair(tmp_path):
    state = dict(base="base", candidate="candidate", run_id="run")
    train = controller.request("train", state)
    assert TrainingRunRequest.model_validate(train).config.eval_trials == 0
    request = EvaluationRequest.model_validate(controller.request("evaluate", state))
    assert request.model_versions == ["base", "candidate"] and request.max_steps == 50
    assert request.seed == 0 and request.trials_per_task == 1 and request.temperature == 0
    assert request.step_budget == "fixed" and request.output_format == qc.FORMAT and len(request.tasks) == 347
    with pytest.raises(ValueError, match="preflight"):
        controller.preflight(tmp_path, "train", train)


def test_paired_gate_rejects_missing_and_regressions(monkeypatch):
    monkeypatch.setattr(desktop, "task_set", lambda: [dict(app_image=str(i)) for i in range(10)])
    rows = [
        dict(task=str(i), version=v, state="ok" if v == "new" else "timeout", evidence=True)
        for i in range(10)
        for v in ("old", "new")
    ]
    assert desktop.verdict(rows, "old", "new")["eligible"]
    rows[1]["state"] = "failed_stop"
    assert not desktop.verdict(rows, "old", "new")["eligible"]
    rows[1]["state"] = "infra"
    assert desktop.verdict(rows, "old", "new")["invalid"]
    with pytest.raises(ValueError):
        desktop.verdict(rows[:-1], "old", "new")


def test_grading_uses_last_scored_slot_and_isolated_diagnostics(monkeypatch):
    image = "osworld:chrome/abc"
    tasks = [dict(app_image=image, task_type="osworld")]
    monkeypatch.setattr(desktop, "task_set", lambda: tasks)
    monkeypatch.setattr(desktop.ow, "instruction", lambda *a, **k: "example")
    monkeypatch.setattr(desktop.ow, "load_task", lambda *a: {"evaluator": {"func": "exact_match"}})
    spec = dict(
        model_versions=["v"],
        seeds=[0],
        trials_per_task=1,
        temperature=0,
        step_budget="fixed",
        output_format=qc.FORMAT,
        task_set=tasks,
        max_steps=50,
    )
    item = dict(
        version="v",
        status="FAILED",
        runtime_backend="osworld",
        actual_runtime_backend="osworld",
        max_steps=50,
        temperature=0,
        seed=0,
        app_image=image,
        instruction="example",
        task_type="osworld",
        cancel_reason=None,
        episode_id="e",
        result=dict(
            final_reward=dict(success=False, termination_reason="max_steps", osworld_timing="reference")
        ),
    )
    db = Mock()

    def query(sql, params):
        if "FROM evaluations" in sql:
            return SimpleNamespace(fetchone=lambda: spec)
        if "FROM tasks" in sql:
            return SimpleNamespace(
                fetchall=lambda: [item, dict(item, episode_id="retry", result={"error": "gateway"})]
            )
        return SimpleNamespace(
            fetchall=lambda: [
                dict(episode_id="e", step_id=i, action={"type": "enter"}, screen_hash="h") for i in range(50)
            ]
        )

    db.execute.side_effect = query
    result = desktop.diagnose(desktop.trials(db, "eval", None), "v")
    assert result["counts"] == {"timeout": 1} and result["stuck"] == 1
    assert "example" not in str(result) and image not in str(result)
    item["instruction"] = "different"
    with pytest.raises(ValueError, match="题面"):
        desktop.trials(db, "eval", None)
    spec["trials_per_task"] = 2
    with pytest.raises(ValueError, match="单次"):
        desktop.trials(db, "eval", None)


def test_resume_prevents_collision_and_never_promotes_automatically():
    wave = dict(stopped=False, missing={"office": 1}, exhausted=[])
    data = dict(running=True, ready=False, waves=[wave])
    state = dict(status="DIAGNOSED")
    assert controller.next_stage(state, data) is None
    data["running"] = False
    assert controller.next_stage(state, data) == "record"
    wave["exhausted"] = ["office"]
    assert controller.next_stage(state, data) is None
    data["ready"] = True
    assert controller.next_stage(state, data) == "publish"
    for stage, after in [
        ("BUILT", "train"),
        ("SUBMITTED", "evaluate"),
        ("EVALUATING", "verdict"),
        ("REVIEWED", None),
        ("PROMOTED", None),
    ]:
        assert controller.next_stage(dict(status=stage), data) == after


def test_desktop_stage_isolation(tmp_path):
    with pytest.raises(ValueError, match="incomplete"):
        controller.assemble(tmp_path, tmp_path / "work", False)
    with pytest.raises(ValueError, match="unknown desktop release"):
        qc.verify_release("osworld-teacher-v4-preview", tmp_path)
    assert qc.guarded(desktop.RELEASE)
    assert desktop.RELEASE in qc.RELEASES
