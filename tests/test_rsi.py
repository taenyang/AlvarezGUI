import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from alvarezgui.rsi import classify, compare, diagnose


def mk(version, task, trial, state):
    return {"version": version, "task": task, "trial": trial, "state": state}


def episode(success=None, error=None, task="MarkorCreateNote"):
    result = {}
    if success is not None:
        result["final_reward"] = {"success": success, "android_world_task": task}
    if error:
        result["error"] = error
    return result


class ClassifyTest(unittest.TestCase):
    def test_success_is_ok(self):
        self.assertEqual(classify(episode(success=True)), "ok")

    def test_scored_failure_is_fail(self):
        self.assertEqual(classify(episode(success=False)), "fail")

    def test_running_out_of_steps_is_a_policy_failure(self):
        self.assertEqual(classify({"error": "maximum task steps exceeded"}), "timeout")

    def test_ungraded_runner_error_is_not_a_policy_failure(self):
        self.assertEqual(classify({"error": "unexpected: {'event': 'exited'}"}), "infra")

    def test_infrastructure_is_excluded(self):
        for error in ("connection failed: too many clients", "screen bridge GET /screen returned 503",
                      "model service returned HTTP 422: validation error",
                      "/tmp/Forever Young.mp3 does not exist.", "ADB action failed: shell input text"):
            self.assertEqual(classify({"error": error}), "infra", error)

    def test_output_errors_are_scored_without_scoring_generic_422(self):
        from alvarezgui.rsi import complete_diagnosis
        from alvarezgui.console_store import trial_outcome
        for error in ("model service returned HTTP 422: invalid thought-action-v1 output; raw_output_preview=...",
                      "invalid action-v1 output: outside the task controls", "invalid action output"):
            self.assertEqual(classify(episode(error=error)), "invalid_output")
            self.assertEqual(trial_outcome("FAILED", episode(error=error)), "invalid_output")
        rows = [mk("v", "T", i, "invalid_output") for i in range(4)]
        self.assertEqual(complete_diagnosis(rows, "v")[1][0]["base_invalid_output"], 4)
        self.assertEqual(compare(rows, rows)["tasks"]["compared"], 1)
        for err in ("model service returned HTTP 422", "HTTP 422: missing field", "invalid action service"):
            self.assertEqual(classify(episode(error=err)), "infra")
            self.assertEqual(trial_outcome("FAILED", episode(error=err)), "error")

    def test_missing_result_is_unscored(self):
        self.assertEqual(classify(None), "infra")
        self.assertEqual(classify(episode(success=True), "CANCELED"), "infra")


class DiagnoseTest(unittest.TestCase):
    def test_legacy_round_displays_emulator_without_rewriting_free_text(self):
        from alvarezgui.rsi import _round_backends
        legacy = "docker_emulator"
        entry = {"runtime_backend": legacy, "gap": legacy}
        row = _round_backends(dict(targets=[entry.copy()], recording={"sms": entry.copy()},
            diagnosis={"buckets": {"never": [entry.copy()]}}, decision={"by_runtime": {legacy: {"tasks": 1}}}))
        for item in (row["targets"][0], row["recording"]["sms"], row["diagnosis"]["buckets"]["never"][0]):
            self.assertEqual(item, {"runtime_backend": "emulator", "gap": legacy})
        self.assertEqual(row["decision"]["by_runtime"], {"emulator": {"tasks": 1}})

    def test_buckets_and_target_priorities(self):
        data = [
            mk("v", "Never", 0, "fail"), mk("v", "Never", 1, "fail"),
            mk("v", "Slow", 0, "timeout"), mk("v", "Slow", 1, "timeout"),
            mk("v", "Flaky", 0, "ok"), mk("v", "Flaky", 1, "fail"),
            mk("v", "Solid", 0, "ok"), mk("v", "Solid", 1, "ok"),
            mk("other", "Never", 0, "ok"),  # another version's trials never enter the diagnosis
        ]
        buckets, picks = diagnose(data, "v")
        self.assertEqual([e["task"] for e in buckets["never"]], ["Never"])
        self.assertEqual([e["task"] for e in buckets["timeout"]], ["Slow"])
        self.assertEqual([e["task"] for e in buckets["flaky"]], ["Flaky"])
        self.assertEqual([e["task"] for e in buckets["solid"]], ["Solid"])
        self.assertEqual([p["task"] for p in picks], ["Never", "Slow"])  # flaky tasks already pass: not targeted
        self.assertEqual([p["seeds"] for p in picks], [2, 2])

    def test_device_and_firecracker_are_recorded_but_noop_is_only_scored(self):
        tasks = ["ExpenseDeleteSingle", "SimpleSmsSend", "SystemWifiTurnOnVerify"]
        buckets, picks = diagnose([mk("v", task, i, "fail") for task in tasks for i in range(4)], "v")
        self.assertEqual({row["task"] for row in buckets["never"]}, set(tasks))
        self.assertEqual({r['task']: r['runtime_backend'] for r in picks},
                         {'ExpenseDeleteSingle': 'firecracker', 'SimpleSmsSend': 'emulator'})

    def test_legacy_partial_target_is_blocked_before_recording(self):
        from alvarezgui.rsi import complete_diagnosis, validate_recording
        rows = [mk("v", "A", i, "fail") for i in range(4)] + [mk("v", "B", i, "timeout") for i in range(3)]
        _, picks = complete_diagnosis(rows, "v")
        self.assertEqual([t["task"] for t in picks], ["A"])
        row = {"prev_eval_id": "e", "base_version": "v", "targets": picks}
        with patch("alvarezgui.rsi.fetch_trials", return_value=rows):
            validate_recording(None, row)
            with self.assertRaisesRegex(ValueError, "B"):
                validate_recording(None, {**row, "targets": [{"task": "B"}]})

    def test_every_zero_pass_task_is_a_target(self):
        # v16's shape: 12 wrong-answer + 12 step-limit zero-pass tasks -> all 24, no cap.
        data = []
        for i in range(12):
            data += [mk("v", f"N{i:02d}", j, "fail") for j in range(4)]
            data += [mk("v", f"S{i:02d}", j, "timeout") for j in range(4)]
        _, picks = diagnose(data, "v")
        self.assertEqual(sum(p["bucket"] == "never" for p in picks), 12)
        self.assertEqual(sum(p["bucket"] == "timeout" for p in picks), 12)

    def test_infra_trials_do_not_make_a_solved_task_flaky(self):
        data = [mk("v", "T", 0, "ok"), mk("v", "T", 1, "infra")]
        buckets, picks = diagnose(data, "v")
        self.assertEqual(buckets["solid"][0]["n"], 1)
        self.assertEqual(picks, [])


def paired(scores_base, scores_new, trials=4, timeouts_new=None):
    """Per-task successes (0..trials) for both sides -> trial rows; failures are wrong answers unless listed."""
    base, new = [], []
    for task, ok in scores_base.items():
        base += [mk("base", task, i, "ok" if i < ok else "fail") for i in range(trials)]
    for task, ok in scores_new.items():
        slow = (timeouts_new or {}).get(task, 0)
        new += [mk("new", task, i, "ok" if i < ok else ("timeout" if i < ok + slow else "fail")) for i in range(trials)]
    return base, new


class CompareTest(unittest.TestCase):
    """RSI gate 3: tasks are the unit, thresholds come from the policy file."""

    def test_reads_thresholds_from_the_policy_file(self):
        from alvarezgui.rsi import GATE3
        self.assertEqual(GATE3["regression_task_margin"], 5)
        self.assertEqual(GATE3["max_dropped_task_rate"], 0)
        self.assertEqual(GATE3["max_timeout_growth"], 1.1)

    def test_five_more_tasks_up_than_down_promotes(self):
        base, new = paired({f"T{i}": 0 for i in range(20)}, {f"T{i}": 2 if i < 6 else 0 for i in range(20)})
        verdict = compare(base, new)
        self.assertEqual(verdict["verdict"], "有些许提升")
        self.assertTrue(verdict["promote"], verdict["reasons"])
        self.assertEqual((verdict["tasks"]["up"], verdict["tasks"]["down"]), (6, 0))

    def test_within_four_tasks_is_no_change(self):
        # v8 -> v15 style +3 net tasks: noise per the policy, base stays.
        base, new = paired({f"T{i}": 2 for i in range(20)},
                           {f"T{i}": 3 if i < 5 else (1 if i < 7 else 2) for i in range(20)})
        verdict = compare(base, new)
        self.assertEqual(verdict["verdict"], "无显著变化")
        self.assertFalse(verdict["promote"])

    def test_trial_counts_never_decide(self):
        # +12 trials concentrated on two tasks: a big trial-level gain, only 2 tasks up -> no change.
        base, new = paired({f"T{i}": 0 for i in range(10)}, {f"T{i}": 4 if i < 2 else 0 for i in range(10)})
        verdict = compare(base, new)
        self.assertGreater(verdict["delta"], 0.15)
        self.assertFalse(verdict["promote"])

    def test_five_more_tasks_down_than_up_is_a_regression(self):
        base, new = paired({f"T{i}": 2 for i in range(20)}, {f"T{i}": 1 if i < 5 else 2 for i in range(20)})
        self.assertEqual(compare(base, new)["verdict"], "退化")

    def test_more_timeouts_block_a_promote(self):
        # v17's shape: more tasks up, but the new model runs out of steps far more often.
        base, new = paired({f"T{i}": 0 for i in range(20)},
                           {f"T{i}": 1 if i < 8 else 0 for i in range(20)},
                           timeouts_new={f"T{i}": 3 for i in range(8, 20)})
        for trial in new:
            if trial['state'] == 'timeout':
                trial['max_repeat'] = 1
        verdict = compare(base, new)
        self.assertFalse(verdict['invalid'])
        self.assertEqual(verdict["verdict"], "有些许提升")
        self.assertFalse(verdict["promote"])
        self.assertTrue(any("超时" in r for r in verdict["reasons"]))

    def test_repeat_timeouts_gate_only_new_rounds_and_require_step_evidence(self):
        base, new = paired({str(i): 0 for i in range(6)}, {str(i): 1 for i in range(6)})
        for rows, longest in ((base, 5), (new, 10)):
            rows[-1].update(state='timeout', max_repeat=longest)
        d = compare(base, new)
        self.assertEqual(d['repeat_timeouts'], {'5': {'base': 1, 'new': 1}, '10': {'base': 0, 'new': 1}})
        self.assertFalse(d['promote'] or d['invalid'])
        self.assertTrue(compare(base, new, gate_version=11)['promote'])
        new[-1]['max_repeat'] = 9
        self.assertTrue(compare(base, new)['promote'])
        new[-1].pop('max_repeat')
        self.assertTrue(compare(base, new)['invalid'])
        self.assertTrue(compare(base, new, gate_version=11)['promote'])

    def test_single_missing_trial_blocks_formal_acceptance(self):
        base, new = paired({f'T{i}': 0 for i in range(116)}, {f'T{i}': 4 for i in range(116)})
        for incomplete in (new[:-1], [*new[:-1], dict(new[-1], state='infra')]):
            verdict = compare(base, incomplete)
            self.assertTrue(verdict['invalid'])
            self.assertFalse(verdict['promote'])
            self.assertEqual(verdict['tasks']['dropped'], ['T115'])
        self.assertTrue(compare(base, new)['promote'])

    def test_tasks_with_an_infra_trial_are_dropped_and_too_many_invalidate(self):
        base, new = paired({f"T{i}": 0 for i in range(10)}, {f"T{i}": 2 for i in range(10)})
        for i in range(3):  # 3/10 tasks lose a trial to infra on the new side: 30% > 20%
            new[i * 4] = mk("new", f"T{i}", 0, "infra")
        verdict = compare(base, new)
        self.assertTrue(verdict["invalid"])
        self.assertEqual(verdict["verdict"], "无效")
        self.assertEqual(verdict["tasks"]["compared"], 7)
        self.assertFalse(verdict["promote"])

    def test_target_tasks_report_their_direction(self):
        base, new = paired({"A": 0, "B": 1}, {"A": 2, "B": 1})
        verdict = compare(base, new, targets=["A", "B"])
        self.assertEqual([(t["task"], t["improved"]) for t in verdict["targets"]], [("A", True), ("B", False)])

    def test_positive_target_net_and_old_score_boundary(self):
        b = {**{f"t{i}": 0 for i in range(9)}, **{f"o{i}": 4 for i in range(25)}}
        n = {**b, **{f"t{i}": 1 for i in range(9)}, "o0": 2}
        targets = [k for k in b if k.startswith("t")]
        self.assertFalse(compare(*paired(b, n), [])["promote"])
        self.assertTrue(compare(*paired(b, n), targets)["promote"])  # exactly 2pp
        n["o0"] = 1
        d = compare(*paired(b, n), targets)
        self.assertEqual(d["target_net"], 9)
        self.assertTrue(d["old_recheck"])
        self.assertFalse(d["promote"] or d["invalid"])
        self.assertTrue(compare(*paired(b, n), targets, gate_version=9)["promote"])
        d = compare(*paired(b, n), ["o1"])
        self.assertFalse(d["promote"] or d["old_recheck"])
        self.assertIn("靶题净涨", d["reasons"][0])

    def test_collapse_rechecks_only_otherwise_passing_pair_once(self):
        from alvarezgui.rsi import apply_old_recheck
        b = {**{f"t{i}": 0 for i in range(10)}, "old": 4}
        n = {**{f"t{i}": 1 for i in range(10)}, "old": 0}
        d = compare(*paired(b, n), ["t0"])
        self.assertEqual(d["non_targets"]["collapses"], ["old"])
        self.assertTrue(d["old_recheck"])
        previous = {"old_losses": ["old"]}
        apply_old_recheck(d, previous)
        self.assertFalse(d["promote"] or d["old_recheck"])
        d = compare(*paired(b, dict(n, old=4)), ["t0"])
        apply_old_recheck(d, previous)
        self.assertTrue(d["promote"])
        b.pop("old")
        d = compare(*paired(b, n), ["t0"])
        apply_old_recheck(d, previous)
        self.assertFalse(d["promote"])
        self.assertIn("复验缺少", d["reasons"][-1])

    def test_missing_duplicate_or_misaligned_slots_never_promote(self):
        a, b = {f"T{i}": 0 for i in range(5)}, {f"T{i}": 1 for i in range(5)}
        self.assertTrue(compare(*paired(a, b, trials=1))["invalid"])
        base, new = paired(a, b)
        for trial in (0, 4):
            for row in new[3::4]:
                row["trial"] = trial
            self.assertTrue(compare(base, new)["invalid"])
        self.assertTrue(compare(*paired(a, b), expected_tasks=set(a) | {"X", "Y"})["invalid"])
        self.assertTrue(compare(*paired(a, b), errors=("wrong budget",))["invalid"])

    def test_repeated_pair_only_marks_direction_without_changing_decision(self):
        from alvarezgui.rsi import annotate_moves
        now = compare(*paired({"A": 0, "B": 1, "C": 2}, {"A": 1, "B": 0, "C": 3}))
        prior = compare(*paired({"A": 0, "B": 1, "C": 2}, {"A": 2, "B": 2, "C": 2}))
        annotate_moves(now, prior, "prior")
        self.assertEqual({m["task"]: m["signal"] for m in now["tasks"]["moves"]},
                         {"A": "同向", "B": "反向噪声", "C": "未确认"})
        self.assertFalse(now["promote"])

    def test_explicit_experiments_are_not_stale_champions(self):
        from alvarezgui.rsi import outdated_champion
        row = {"base_version": "v16", "diagnosis": {"champion": {"version": "v16"}}}
        self.assertTrue(outdated_champion(row, "v17"))
        self.assertFalse(outdated_champion(row, "v16"))
        self.assertFalse(outdated_champion({**row, "base_version": "experiment"}, "v16"))

    def test_daily_pair_is_read_only_and_never_passes_acceptance(self):
        pair = paired({str(i): 0 for i in range(10)}, {str(i): 2 for i in range(10)}, trials=2)
        daily = compare(*pair, daily=True)
        self.assertEqual((daily["mode"], daily["tasks"]["up"]), ("daily", 10))
        self.assertFalse(daily["promote"])
        self.assertTrue(compare(*pair)["invalid"])

    def test_legacy_operation_only_comparison_is_read_only(self):
        from unittest.mock import Mock
        from alvarezgui.rsi import EVAL_TASKS, LEGACY_EVAL_IMAGES, RsiStore
        db = Mock()
        tasks = [t for t in EVAL_TASKS if t["app_image"] in LEGACY_EVAL_IMAGES]
        self.assertEqual(len(tasks), 95)
        db.execute.return_value.fetchone.return_value = dict(model_versions=["b", "n"], trials_per_task=4,
            step_budget="official", temperature=0, seeds=list(range(4)), task_set=tasks)
        trials = [mk(v, t["app_image"].split(":")[1], i, state) for t in tasks for i in range(4)
                  for v, state in (("b", "fail"), ("n", "ok"))]
        with patch("alvarezgui.rsi.fetch_trials", return_value=trials):
            self.assertTrue(RsiStore(db).verdict("e", "b", "n")["invalid"])
            previous = RsiStore(db).verdict("e", "b", "n", history=False)
            self.assertFalse(previous["invalid"] or previous["promote"])
            self.assertEqual(previous["tasks"]["compared"], 95)

    def test_three_way_requires_explicit_reference_and_never_promotes(self):
        from unittest.mock import Mock
        from alvarezgui.rsi import EVAL_NAMES, EVAL_TASKS, RsiStore
        db = Mock()
        db.execute.return_value.fetchone.return_value = dict(model_versions=["b", "n", "ref"], trials_per_task=4,
            step_budget="official", temperature=0, seeds=list(range(4)), task_set=EVAL_TASKS)
        trials = [mk(v, t, i, "ok" if i < ok else "fail") for t in EVAL_NAMES for i in range(4)
                  for v, ok in (("b", 0), ("n", 4), ("ref", 2))]
        with patch("alvarezgui.rsi.fetch_trials", return_value=trials):
            self.assertTrue(RsiStore(db).verdict("e", "b", "n")["invalid"])
            verdict = RsiStore(db).verdict("e", "b", "n", reference="ref")
            self.assertFalse(verdict["invalid"])
            self.assertFalse(verdict["promote"])
            self.assertEqual(verdict["delta"], 1)
            self.assertEqual(verdict["reference_comparison"]["delta"], 0.5)
            trials[:] = [t for t in trials if t["version"] != "ref"]
            self.assertTrue(RsiStore(db).verdict("e", "b", "n", reference="ref")["invalid"])

    def test_unscored_sides_never_promote(self):
        verdict = compare([mk("base", "T", 0, "infra")], [mk("new", "T", 0, "ok")])
        self.assertFalse(verdict["promote"])


class TeacherFallbackTest(unittest.TestCase):
    """Opus is sometimes blocked by the gateway; the backup teacher re-records that same episode."""

    def setUp(self):
        import os, sys
        from pathlib import Path
        os.environ.setdefault("TEACHER_API_KEY", "test")
        os.environ.setdefault("TEACHER_GATEWAY", "http://gateway.test")
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        import teacher_bench
        self.tb = teacher_bench
        self.real_episode = teacher_bench.episode
        self.calls = []

    def tearDown(self):
        self.tb.episode = self.real_episode

    def fake(self, outcomes):
        def episode(model, *args):
            self.calls.append(model)
            return {"model": model, **outcomes[model]}
        self.tb.episode = episode

    def test_blocked_primary_hands_the_episode_to_the_backup(self):
        self.fake({"opus": {"steps": 0, "format_errors": 1, "blocked": True, "solved": False},
                   "gpt": {"steps": 5, "format_errors": 0, "solved": True}})
        result = self.tb.with_fallback("opus", "gpt", "T", 1, None, 40, None)
        self.assertEqual(self.calls, ["opus", "gpt"])
        self.assertTrue(result["solved"])
        self.assertEqual(result["fallback_from"], "opus")

    def test_gateway_failure_after_progress_restarts_same_seed_once(self):
        failed = {'end': 'gateway_failed', 'steps': 51, 'format_errors': 0, 'solved': False}
        for backup in ({'end': 'done', 'solved': True}, failed):
            with patch.object(self.tb, 'episode', side_effect=[failed, dict(backup)]) as run:
                result = self.tb.with_fallback('gpt', 'opus', 'T', 7, None, 70, None, memory_protocol=True)
            self.assertEqual([c.args[:3] for c in run.call_args_list], [('gpt', 'T', 7), ('opus', 'T', 7)])
            self.assertTrue(run.call_args.kwargs['memory_protocol'])
            self.assertEqual(result['end'], backup['end'])

    def test_repair_is_enabled_only_on_structured_rerecording(self):
        with patch.object(self.tb, 'episode', side_effect=[{'end': 'gateway_failed'}, {'solved': True}]) as run:
            self.tb.with_fallback('first', 'second', 'T', 7, None, 70, None, memory_protocol=True,
                                  memory_profile=self.tb.wm.GATED)
        self.assertNotIn('repair_proposals', run.call_args_list[0].kwargs)
        self.assertTrue(run.call_args_list[1].kwargs['repair_proposals'])

    def test_a_real_failure_is_not_a_block(self):
        # RSI retries an ordinary task failure with the same teacher.
        self.fake({"opus": {"steps": 7, "format_errors": 0, "solved": False}})
        self.tb.with_fallback("opus", "gpt", "T", 1, None, 40, None)
        self.assertEqual(self.calls, ["opus"])

    def test_every_turn_unusable_counts_as_blocked(self):
        self.assertFalse(self.tb.usable({"steps": 0, "format_errors": 6}))
        self.assertTrue(self.tb.usable({"steps": 3, "format_errors": 6}))


class OfficialStepBudgetTest(unittest.TestCase):
    def test_table_matches_upstream_complexity(self):
        from alvarezgui.node_agent.android_world_tasks import OFFICIAL_STEP_BUDGET, SUPPORTED_TASKS, task_registry
        registry = task_registry()
        self.assertEqual(set(OFFICIAL_STEP_BUDGET), set(SUPPORTED_TASKS))
        for task, steps in OFFICIAL_STEP_BUDGET.items():
            self.assertEqual(steps, int(10 * registry[task].complexity), task)

    def test_official_budget_is_per_task_and_fixed_is_unchanged(self):
        from alvarezgui.console_store import EvaluationRequest, task_max_steps
        from alvarezgui.registry import TaskSpec
        long_task = TaskSpec(task_type="android_world", app_image="android_world:OsmAndTrack:1000000")
        short_task = TaskSpec(task_type="android_world", app_image="android_world:SystemWifiTurnOn:1000000")
        official = EvaluationRequest(model_versions=["m"], tasks=[long_task, short_task], max_steps=50,
                                     step_budget="official")
        fixed = EvaluationRequest(model_versions=["m"], tasks=[long_task, short_task], max_steps=50)
        self.assertEqual(task_max_steps(official, long_task), 120)
        self.assertEqual(task_max_steps(official, short_task), 10)
        self.assertEqual(task_max_steps(fixed, long_task), 50)


class DiagnosisTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import os, sys
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(root / "scripts"))
        os.environ.setdefault("TEACHER_GATEWAY", "http://gateway.invalid")
        os.environ.setdefault("TEACHER_API_KEY", "test")
        import rsi_round
        cls.r = rsi_round

    def test_diagnosis_sends_every_note_and_every_frame(self):
        import io as _io
        from PIL import Image
        buf = _io.BytesIO(); Image.new("RGB", (1080, 2400)).save(buf, "PNG"); png = buf.getvalue()
        steps = [{"step_id": i, "action": {"type": "tap", "x": 1, "y": 2, "thought": f"see {i}"},
                  "observation": {"image_uri": f"s3://b/{i}.png"}} for i in range(50)]
        trial = {"episode_id": "e1", "state": "timeout", "instruction": "Do X\nTap/swipe coordinates ...",
                 "result": {"error": "maximum task steps"}, "steps": steps}
        fetched = []
        parts = self.r.diagnose_parts("VlcCreatePlaylist", [trial], lambda uri: fetched.append(uri) or png)
        text = "\n".join(v for k, v in parts if k == "text")
        self.assertEqual(sum(k == "image" for k, _ in parts), len(steps))
        self.assertIn("s3://b/49.png", fetched)  # the last screen is always shown
        self.assertTrue(all(f"note: see {i}" in text for i in range(50)))
        self.assertIn('"Do X"', parts[0][1])
        self.assertNotIn("Tap/swipe", parts[0][1])
        self.assertIn("never this attempt's specific answer", parts[0][1])

    def test_gap_reply_must_say_something(self):
        self.assertIn("日期", self.r.parse_gap('{"gap":"把下周的日期范围算错了，示范应先读今天日期再逐条核对 due date","evidence":"步骤 1"}')["gap"])
        with self.assertRaises(ValueError):
            self.r.parse_gap('{"gap":"不知道"}')

    def test_teacher_gets_rules_file_and_cache_follows_gap(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        rnd = self.r.Round.__new__(self.r.Round)
        rnd.row = {'diagnosis': {'output_format': 'thought-memory-action-v2'}}
        rnd.dry_run, rnd.fallback, rnd.teacher_key, rnd.teacher_gateway = False, "gpt", "k", "g"
        with tempfile.TemporaryDirectory() as tmp, patch.object(self.r, "run_bench", return_value=None) as run:
            rnd.work = Path(tmp)
            rnd.bench("TaskA", 3, Path(tmp) / "rec", "- read the date first")
            cmd = run.call_args[0][0]
            self.assertIn("--memory", cmd)
            self.assertEqual(cmd[cmd.index("--rules") + 1], f"TaskA={tmp}/rules/TaskA.txt")
            self.assertEqual(Path(tmp, "rules/TaskA.txt").read_text(), "- read the date first")
        self.assertEqual(rnd.teacher_rules({"task": "T", "gap": "g1", "rules": "r", "rules_for": "g1"}), {})
        with patch.object(self.r, "ask_models", return_value=("m", "- new rule text here, method only", [])) as ask:
            out = rnd.teacher_rules({"task": "VlcCreatePlaylist", "gap": "g2", "rules": "r", "rules_for": "g1"})
        self.assertEqual((out["rules_for"], out["rules_by"]), ("g2", "m"))
        ask.assert_called_once()
        with self.assertRaises(ValueError):
            self.r.parse_rules('{"gap": "x"}')
        with self.assertRaises(ValueError):
            self.r.parse_rules("Tap Copy then paste into the field to verify the result.")


class RoundQualityTest(unittest.TestCase):
    task = "VlcCreatePlaylist"

    def setUp(self):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        import rsi_round
        self.r = rsi_round
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        rnd = self.rnd = rsi_round.Round.__new__(rsi_round.Round)
        rnd.work = Path(tmp.name) / "rsi_case"
        rnd.work.mkdir()
        rnd.round_id = "rsi_case"
        rnd.student_owner = None
        rnd.dry_run = False
        rnd.fallback = rsi_round.FALLBACK
        rnd.teacher_key, rnd.teacher_gateway = "test", "http://gateway.invalid"
        self.env = patch.dict("os.environ", TEACHER_API_KEY="test", TEACHER_GATEWAY="http://gateway.invalid")
        self.env.start()
        self.addCleanup(self.env.stop)
        # No real gateway calls in build tests. Exercise the same coverage parser as production.
        def approve(models, build, parse):
            content = build(models[0])
            ids = json.loads(content[1]['text'])['review_ids']
            text = json.dumps({'steps': [dict(id=i, label='keep', evidence='visible progress') for i in ids]})
            return models[0], parse(text), []
        review = patch.object(self.r, 'ask_models', side_effect=approve)
        self.review = review.start()
        self.addCleanup(review.stop)
        rnd.row = {"recording": {}, "targets": [{"task": self.task, "seeds": 2, "gap": "gap", "rules": "Read the current screen carefully.",
                                                "rules_for": "gap"}]}
        rnd.refresh = lambda: rnd.row
        rnd.set = lambda **fields: rnd.row.update(fields)
        rnd.base_dataset = lambda: ("base", [])
        from rsi_replay import ReplayPool
        pool = ReplayPool()
        rnd.replay_pool = lambda: pool

    def test_custom_merge_uses_source_run_only_for_replay(self):
        from unittest.mock import Mock

        rnd = self.rnd
        rnd.row["base_version"] = "custom-name"
        rnd.connection = Mock()
        rnd.connection.execute.return_value.fetchone.side_effect = [
            {"merged_from": "trained-final"}, None, {"dataset_version": "replay"}]
        (rnd.work / "replay").mkdir()
        (rnd.work / "replay/train.jsonl").write_text('{"id": 1}\n')
        with patch.object(self.r, "CFS", rnd.work):
            self.assertEqual(self.r.Round.base_dataset(rnd), ("replay", [{"id": 1}]))
        self.assertEqual(rnd.connection.execute.call_args.args[1][0], "trained-final")
        self.assertEqual(rnd.row["base_version"], "custom-name")

    def test_train_submits_full_version_for_internal_lora_resolution_and_baseline(self):
        rnd = self.rnd
        rnd.connection = unittest.mock.MagicMock()
        rnd.store = unittest.mock.MagicMock()
        rnd.store.champion.return_value = {"version": "v16-final-merged"}
        rnd.cfg = {"POSTGRES_HOST": "test", "CONSOLE_PASSWORD": "test"}
        rnd.row.update(base_version="v16-final-merged")
        rnd.row["recording"][self.task] = {"seed_teacher": {"1": self.r.PRIMARY}}
        rnd.solved_episodes = lambda: {self.task + ":1": self.trajectory(1)}
        cfs = patch.object(self.r, "CFS", rnd.work / "cfs")
        cfs.start()
        self.addCleanup(cfs.stop)
        import shutil
        with patch.object(self.r, "DATA", rnd.work / "data"), patch.object(self.r.subprocess, "run"):
            rnd.build()
            folder = rnd.row["dataset_version"]
            shutil.copytree(self.r.DATA / folder / "images", self.r.CFS / folder / "images")
        with patch.object(self.r, "RegistryStore") as registry, patch.object(self.r, "ControlPlane") as cp:
            model = registry.return_value.get_model_version
            model.return_value = {"status": "REGISTERED", "adapter": False}
            cp.return_value.call.return_value = {"run_id": "trained"}
            rnd.train()
            model.assert_called_once_with("v16-final-merged")
            body = cp.return_value.call.call_args.args[2]
            self.assertEqual(body["base_model"], "v16-final-merged")
            self.assertEqual(body["config"]["eval_baseline"], body["base_model"])
            self.assertEqual(body["config"]["finetuning_method"], "lora")
            self.assertNotIn("recipe", body["config"])
            self.assertNotIn("eval_seed", body["config"])
            cp.return_value.call.reset_mock()
            config = dict(finetuning_method="lora", train_merger_mlp=True, output_format="thought-action-v1",
                          seed=42, epochs=3, learning_rate=5e-5, sft_plan=dict(schedule="cosine", warmup_ratio=.05,
                          sampling="curriculum", stages=[dict(percent=100, mix={"standard": 100})]))
            rnd.row["diagnosis"]["recipe"] = {"name": "增量", "version": 2, "config": config}
            rnd.train()
            submitted = cp.return_value.call.call_args.args[2]["config"]
            self.assertEqual(submitted["recipe"], {"name": "增量", "version": 2})
            self.assertEqual((submitted["seed"], submitted["eval_seed"], submitted["eval_trials"]), (42, 0, 4))
            self.assertEqual(submitted["eval_baseline"], body["base_model"])
            self.assertEqual(submitted["eval_step_budget"], "official")
            self.assertEqual(submitted["sft_plan"]["sampling"], "curriculum")
            self.assertEqual(submitted["sft_plan"]["warmup_ratio"], .05)
            self.assertEqual(submitted["learning_rate"], 5e-5)
            self.assertEqual(submitted["eval_trials"], self.r.GATE3["eval_trials"])
            rnd.row["diagnosis"]["reference_version"] = "comparison"
            rnd.train()
            self.assertEqual(cp.return_value.call.call_args.args[2]["config"]["eval_trials"], 0)
            cp.return_value.call.reset_mock()
            from io import BytesIO
            cp.return_value.call.side_effect = self.r.HTTPError("test", 422, "invalid plan", {},
                BytesIO(b'{"detail":"not enough recovery rows"}'))
            with self.assertRaisesRegex(SystemExit, "not enough recovery rows"):
                rnd.train()
            self.assertEqual(rnd.row["status"], "FAILED")
            model.return_value = {"status": "READY", "adapter": True}
            with self.assertRaisesRegex(SystemExit, "full-weight"):
                rnd.train()
            cp.return_value.call.assert_called_once()

    def test_auto_recipe_is_frozen_at_build_rechecked_and_submitted(self):
        import shutil
        from alvarezgui.rsi_recipe import recipe_inputs
        rnd = self.rnd
        rnd.connection = unittest.mock.MagicMock()
        rnd.store = unittest.mock.MagicMock()
        rnd.store.champion.return_value = {'version': 'parent'}
        rnd.cfg = {'POSTGRES_HOST': 'test', 'CONSOLE_PASSWORD': 'test'}
        db = unittest.mock.MagicMock()
        db.execute.return_value.fetchone.side_effect = [dict(merged_from='raw'), None,
            dict(status='SUCCEEDED', algorithm='sft', run_id='parent-run', dataset_version='prior',
                 config={'learning_rate': 9e-6, 'epochs': 2, 'seed': 77}), None]
        inputs = recipe_inputs(db, 'parent', {'never': [dict(ok=0, n=4)]}, {})
        inputs['template']['output_format'] = 'thought-action-v1'
        strategy = dict(config=self.r.ASSEMBLE, training=inputs['template'], recipe_inputs=inputs, gate=self.r.GATE3)
        rnd.row.update(base_version='parent', diagnosis=dict(recipe_inputs=inputs, strategy=strategy))
        rnd.row['recording'][self.task] = {'seed_teacher': {'1': self.r.PRIMARY}}
        rnd.solved_episodes = lambda: {self.task + ':1': self.trajectory(1)}
        with patch.object(self.r, 'DATA', rnd.work / 'data'), patch.object(self.r, 'CFS', rnd.work / 'cfs'), \
             patch.object(self.r.subprocess, 'run'), patch.object(self.r, 'RegistryStore') as registry, \
             patch.object(self.r, 'ControlPlane') as cp:
            rnd.build()
            folder = rnd.row['dataset_version']
            shutil.copytree(self.r.DATA / folder / 'images', self.r.CFS / folder / 'images')
            path = self.r.CFS / folder / 'qc.json'
            qc = json.loads(path.read_text())
            rnd.row = json.loads(json.dumps(rnd.row))
            self.assertEqual(qc['auto_recipe'], rnd.row['diagnosis']['auto_recipe'])
            self.assertEqual(qc['auto_recipe']['plan']['updates'], 1)
            registry.return_value.get_model_version.return_value = {'status': 'READY', 'adapter': False}
            path.write_text(json.dumps({**qc, 'visual_review': {}}))
            with self.assertRaisesRegex(SystemExit, '自动审核记录缺失'):
                rnd.train()
            cp.return_value.call.assert_not_called()
            path.write_text(json.dumps(qc))
            cp.return_value.call.return_value = {'run_id': 'trained'}
            rnd.train()
            cfg = cp.return_value.call.call_args.args[2]['config']
            self.assertEqual((cfg['learning_rate'], cfg['seed'], cfg['max_grad_norm']), (9e-6, 77, 1))
            self.assertEqual((cfg['eval_seed'], cfg['eval_trials'], cfg['eval_baseline']), (0, 4, 'parent'))
            self.assertEqual(cfg['sft_plan']['sampling'], 'adaptive')
            self.assertNotIn('recipe', cfg)
            qc['auto_recipe']['config']['learning_rate'] = .001
            path.write_text(json.dumps(qc))
            with self.assertRaisesRegex(SystemExit, 'QC 不一致'):
                rnd.train()
            cp.return_value.call.assert_called_once()

    def trajectory(self, seed, x=100, *, frame=None):
        from PIL import Image
        eid = f"{self.task}:{seed}"
        rows = []
        for i, act in enumerate(({"type": "tap", "x": x, "y": 200}, {"type": "terminate", "reason": "done"})):
            image = self.rnd.work / 'recording' / f"{seed}-{i}.png"
            image.parent.mkdir(exist_ok=True)
            Image.new("RGB", (10, 10), (frame if frame is not None else seed, i, 0)).save(image)
            rows.append({"episode_id": eid, "group_id": self.task, "id": f"{eid}:{i}", "step_id": i, "thought": "playlist visible",
                         "reward": {"success": bool(i)}, "done": bool(i), "image": str(image),
                         "app_image": f"android_world:{eid}", "conversations": [{"content": "Create playlist"},
                                                                                {"content": json.dumps(act)}]})
        return rows

    def test_native_patch_replay_preserves_history_and_reserves_qc_holdout(self):
        import hashlib
        from unittest.mock import MagicMock
        from alvarezgui import working_memory as wm, rsi_replay as replay

        rnd = self.rnd
        rnd.connection = MagicMock()
        rnd.row.update(base_version='native', diagnosis=dict(output_format=wm.FORMAT, memory_profile=wm.PATCH))
        eid, held = f'{self.task}:1', f'{self.task}:2'
        rows = self.trajectory(1)
        rows[0].update(memory_profile=wm.PATCH, memory={}, memory_update={'set': {'progress': 'Open'}})
        rows[1].update(memory_profile=wm.PATCH, memory={'progress': 'Open'}, memory_update={'delete': ['progress']})
        rnd.row['recording'][self.task] = {'seed_teacher': {'1': self.r.PRIMARY}}
        rnd.solved_episodes = lambda: {eid: rows}
        root = rnd.work / 'data'
        with patch.object(self.r, 'DATA', root), patch.object(self.r, 'CFS', root), patch.object(self.r.subprocess, 'run'):
            rnd.build()
        directory = root / rnd.row['dataset_version']
        exported = list(map(json.loads, (directory/'train.jsonl').read_text().splitlines()))
        self.assertEqual(json.loads(exported[1]['conversations'][-1]['content'])['memory'], {'progress': None})
        qc = directory / 'qc.json'
        report = json.loads(qc.read_text())
        digest = hashlib.sha256((directory / 'manifest.json').read_bytes()).hexdigest()
        reserved = hashlib.sha256(json.dumps([held]).encode()).hexdigest()
        with patch.object(replay, 'PATCH_ROOT', directory.name), patch.dict(replay.CLEAN_ROOTS, {directory.name: digest}), \
             patch.object(replay, 'PATCH_HOLDOUT_SHA256', reserved):
            with self.assertRaisesRegex(ValueError, 'holdout'):
                replay.load_pool(root, directory.name, exported)
            qc.write_text(json.dumps(dict(report, reserved_holdout=[held])))
            pool = replay.load_pool(root, directory.name, exported)
            self.assertEqual(pool.reserved, {eid, held})
            self.assertEqual(pool.episodes[eid], exported)
            # A derived home-start view must not supply synthetic teacher steps.
            view = root / replay.HOME_PATCH_VIEW
            view.mkdir()
            synthetic = [{'source': 'derived-open-app'}]
            data = json.dumps(synthetic[0]).encode()
            (view / 'train.jsonl').write_bytes(data)
            meta = json.dumps(dict(source=directory.name, parent_sha256=digest,
                                   sha256={'train.jsonl': hashlib.sha256(data).hexdigest()})).encode()
            (view / 'manifest.json').write_bytes(meta)
            with patch.object(replay, 'HOME_PATCH_MANIFEST', hashlib.sha256(meta).hexdigest()):
                pool = replay.load_pool(root, view.name, synthetic)
                self.assertEqual(pool.episodes[eid], exported)
                self.assertEqual(pool.sources[eid], directory.name)
                self.assertEqual(pool.holdout, {held})
                with self.assertRaisesRegex(ValueError, 'source mismatch'):
                    replay.load_pool(root, view.name, [])
            with self.assertRaisesRegex(ValueError, 'manifest'):
                replay.load_pool(root, view.name, synthetic)

    def test_v3_round_preserves_views_and_isolates_holdout_across_generations(self):
        import hashlib
        from unittest.mock import MagicMock
        from alvarezgui import working_memory as wm
        from alvarezgui.trajectory import TrajectoryDataset
        from alvarezgui import rsi_replay as replay

        rnd = self.rnd
        rnd.connection = MagicMock()
        rnd.row.update(base_version='compat', diagnosis=dict(output_format=wm.FORMAT, memory_profile=wm.GATED,
                                                           eval_memory_compat='flat-set-v1'))
        task = self.task
        eid = f'{task}:1'
        rows = self.trajectory(1)
        first, last = rows
        first.update(memory_profile=wm.GATED, memory={}, memory_update={'set': {'schedule': '14:00', 'progress': 'Old.'}})
        middle = dict(first, step_id=1, id=eid + ':1', memory=first['memory_update']['set'], thought='Name entered.',
                      memory_update={'set': {'progress': 'Name entered.'}})
        last.update(step_id=2, id=eid + ':2', memory_profile=wm.GATED, memory_update={},
                    memory={'schedule': '14:00', 'progress': 'Name entered.'})
        rows.insert(1, middle)
        rnd.row['recording'][task] = {'seed_teacher': {'1': self.r.PRIMARY}}
        rnd.solved_episodes = lambda: {eid: rows}
        root = rnd.work / 'data'
        with patch.object(self.r, 'DATA', root), patch.object(self.r, 'CFS', root), patch.object(self.r.subprocess, 'run'):
            rnd.build()
        directory = root / rnd.row['dataset_version']
        qc = json.loads((directory / 'qc.json').read_text())
        ds = TrajectoryDataset.load(directory)
        exported = ds.export(root)
        self.assertEqual(qc['memory_variants'], {'canonical': 3, 'reset': 1, 'partial': 1})
        self.assertEqual(qc['rows'], len(exported))
        self.assertEqual(rnd.connection.execute.call_args.args[1][-1], 5)
        self.assertTrue(all(r['memory_profile'] == wm.GATED for r in exported))
        self.assertEqual(qc['eval_memory_compat'], 'flat-set-v1')
        self.assertEqual([r['conversations'] for r in exported],
                         [json.loads(line)['conversations'] for line in (directory/'train.jsonl').read_text().splitlines()])
        held = f'{task}:2'
        holdout = json.dumps(dict(episode_id=held)).encode()
        (directory / 'holdout.jsonl').write_bytes(holdout)
        digest = hashlib.sha256((directory / 'manifest.json').read_bytes()).hexdigest()
        with patch.object(replay, 'GATED_ROOT', directory.name), patch.dict(replay.CLEAN_ROOTS, {directory.name: digest}), \
             patch.object(replay, 'GATED_HOLDOUT_SHA256', hashlib.sha256(holdout).hexdigest()):
            pool = replay.load_pool(root, directory.name, exported)
            self.assertEqual(pool.lineage, [directory.name])
            self.assertEqual(pool.reserved, {eid, held})
            self.assertEqual(len(pool.episodes[eid]), 3)
            self.assertFalse(self.r.raw_examples({held: self.trajectory(2)}, pool.reserved, {task})[0])
            rnd.replay_pool = lambda: pool
            with patch.object(self.r, 'TRAIN_SEEDS', [1, 2, 3]):
                self.assertEqual(rnd.seeds_for(task, 2), [3])
            child = root / 'child'
            child.mkdir()
            (child/'qc.json').write_text(json.dumps(dict(dataset_version='child', selection='raw-v1',
                added=[dict(episode_id=held, mistakes=[])], base=dict(dataset_version=directory.name))))
            with self.assertRaisesRegex(ValueError, 'held-out'):
                replay.load_pool(root, 'child', [dict(r, episode_id=held, app_image='android_world:' + held) for r in exported])
            (directory/'holdout.jsonl').write_text('')
            with self.assertRaisesRegex(ValueError, 'holdout'):
                replay.load_pool(root, directory.name, exported)
        middle['memory_profile'] = None
        self.assertFalse(self.r.raw_examples({eid: rows}, {}, {task})[0])

    def test_matching_seeds_are_training_only_and_prefer_unseen_types(self):
        from rsi_guidance import seed_plan
        from types import SimpleNamespace
        def setup(task, s):
            self.assertIn(s, [1, 2, 3, 4])
            return SimpleNamespace(params={"location": "47.2, 9.4" if s == 1 else "Town",
                                           "file_name": "a.md" if s < 3 else "b.txt"})
        with patch("alvarezgui.node_agent.android_world_tasks.instantiate", side_effect=setup):
            picks, info = seed_plan({"task": "OsmAndMarker", "gap": "区分同名道路与聚落"}, [1, 200, 2, 1000000])
            self.assertEqual(picks, [2])
            self.assertEqual(info["required"], "name")
            picks, _ = seed_plan({"task": "MarkorCreateNoteFromClipboard"}, [2, 3, 4], [1])
            self.assertEqual(picks, [3, 2, 4])
            self.assertFalse(seed_plan({"task": "OsmAndFavorite", "gap": "地名"}, [1])[0])

    def test_subtype_rechecked_before_packing_earlier_recordings(self):
        from types import SimpleNamespace
        task = "OsmAndMarker"
        with patch("alvarezgui.node_agent.android_world_tasks.instantiate", return_value=SimpleNamespace(
                params={"location": "47.2, 9.4"})) as instantiate:
            good, bad = self.r.raw_examples({task + ":1": []}, {}, {task}, plans=[{"task": task, "gap": "聚落"}])
        instantiate.assert_called_once_with(task, 1)
        self.assertFalse(good)
        self.assertIn("require name", bad[task + ":1"])

    def test_v23_interleaves_interventions_and_prioritizes_looping_tasks(self):
        from alvarezgui.rsi import STAGE_VERSIONS
        from alvarezgui.rsi_strategy import Strategy
        diagnosis = {'same_state': Strategy().same_state, 'stage_versions': STAGE_VERSIONS}
        self.assertTrue(diagnosis['same_state'])
        slots = self.r.intervention_slots
        self.assertEqual(slots(diagnosis, {}, 6), (1, 3, 5))
        self.assertEqual(slots(diagnosis, {}, 1), (0,))
        self.assertEqual(slots({'same_state': True}, {}, 6), (5,))
        self.assertEqual(slots(dict(diagnosis, same_state=False), {}, 4), ())
        rnd = self.rnd
        rnd.row.update(base_version='student', diagnosis=diagnosis)
        rnd.row['targets'][0].update(seeds=5, repeat_timeout=True, recovery_count=1, recovery_skill='wrong tab')
        rnd.seeds_for = lambda *args: [1,2,3,4,5]
        with patch.object(rnd, 'bench', return_value={'solved': True}) as bench:
            rnd.record()
        self.assertEqual([call.kwargs for call in bench.call_args_list],
                         [{'student': True}, {}, {'student': True}, {}, {'recovery': True}])
        self.assertEqual(rnd.row['recording'][self.task]['intervention_slots'], 2)
        report = self.r.correction_coverage({self.task, 'Other'}, rnd.row['recording'], {self.task + ':1': {}})
        self.assertEqual(report, dict(planned=2, recorded=2, accepted=1, tasks=2, covered=1, missing=['Other']))

    def test_reused_slots_preserve_all_interventions_and_recovery(self):
        diagnosis = dict(same_state=True, stage_versions={'record': 12})
        for direct in range(1, 7):
            for loop in (False, True):
                target = dict(repeat_timeout=loop)
                original = self.r.intervention_slots(diagnosis, target, direct)
                for n in range(direct - len(original) + 1):
                    actual = self.r.intervention_slots(diagnosis, target, direct, {'reused': dict.fromkeys(range(n))})
                    self.assertEqual(len(set(actual)), len(original))
                    self.assertTrue(all(n <= slot < direct for slot in actual))
        rnd = self.rnd
        rnd.row.update(diagnosis=diagnosis, base_version='student')
        rnd.row['targets'][0].update(seeds=5, recovery_count=1, recovery_skill='wrong tab')
        rnd.row['recording'][self.task] = dict(solved=[1, 2], reused={'1':'a','2':'b'}, teachers={}, failed_seeds=[])
        rnd.seeds_for = lambda *args: [3, 4, 5]
        with patch.object(rnd, 'bench', return_value={'solved': True}) as bench:
            rnd.record()
        self.assertEqual([c.kwargs for c in bench.call_args_list], [{'student': True}, {'student': True}, {'recovery': True}])

    def test_reuse_rechecks_v2_and_pins_original_round_without_importing_attempts(self):
        import hashlib
        from copy import deepcopy
        from unittest.mock import MagicMock
        import rsi_reuse
        from alvarezgui.trajectory import TrajectoryDataset, jsonl
        rnd = self.rnd
        root = rnd.work.parent
        source = 'rsi_' + 'a' * 16
        target = 'rsi_' + 'b' * 16
        rnd.round_id, rnd.work = source, root / source
        rnd.connection, rnd.store = MagicMock(), MagicMock()
        teacher = self.r.PRIMARY
        rnd.row.update(base_version='base', recording={self.task: dict(solved=[1],seed_teacher={'1':teacher},seed_lane={'1':'clean'})})
        path = rnd.work / 'recording' / teacher / (self.task + '-1')
        path.mkdir(parents=True)
        rows = self.trajectory(1)
        for step in rows:
            image = Path(step['image'])
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            step.update(image=str(image.rename(path / image.name)), episode_uid='ep_test',
                        capture=dict(step_id=step['step_id'],input_sha256=digest,execution_sha256=digest, match='exact',flags=[]))
        log = path / 'trajectory.jsonl'
        log.write_text(jsonl(rows))
        with patch.object(self.r, 'DATA', root), patch.object(self.r, 'CFS', root), patch.object(rsi_reuse, 'CFS', root), \
                patch.object(self.r.subprocess, 'run'), patch.object(rsi_reuse, 'validate_recording'):
            rnd.build()
            old = dict(deepcopy(rnd.row), status='ROLLED_BACK')
            rnd.round_id, rnd.work = target, root / target
            rnd.row.update(status='DIAGNOSED', run_id=None, dataset_version=None, recording={},
                           diagnosis=dict(same_state=True, stage_versions={'record': 12}))
            rnd.store.get.side_effect = lambda rid, **kw: old if rid == source else deepcopy(rnd.row)
            rnd.store.update.side_effect = lambda rid, **kw: rnd.row.update(kw)
            self.assertEqual(rsi_reuse.prepare(rnd, source)['episodes'], 1)
            self.assertFalse(rnd.work.exists())
            log.write_text(jsonl([dict(rows[0], thought='changed'), rows[1]]))
            with self.assertRaisesRegex(ValueError, 'V2'):
                rsi_reuse.prepare(rnd, source)
            log.write_text(jsonl(rows))
            rsi_reuse.prepare(rnd, source, apply=True)
            self.assertEqual(rnd.row['status'], 'PAUSED')
            self.assertEqual(rnd.row['recording'][self.task]['solved'], [1])
            self.assertFalse((rnd.work / 'recording/results.jsonl').exists())
            self.assertTrue(Path(rnd.solved_episodes()[self.task + ':1'][0]['image']).is_relative_to(rnd.work))
            rnd.build()
            ds = TrajectoryDataset.load(root / rnd.row['dataset_version'])
            self.assertEqual(ds.episodes[0]['provenance']['recording_round'], source)
            self.assertEqual(ds.episodes[0]['provenance']['round_id'], target)
            self.assertEqual(ds.sampling[0]['role'], 'new_demo')
            self.assertFalse(ds.corrections)

    def test_live_confirmation_and_resume_pending_fallback_without_gpu(self):
        from argparse import Namespace
        from unittest.mock import Mock
        rnd = self.rnd
        rnd.connection = Mock()
        rnd.row.update(base_version='student', diagnosis={'same_state': True, 'stage_versions': {'record': 12}})
        with self.assertRaisesRegex(SystemExit, 'student'):
            self.r.run_steps(rnd, Namespace(start='record', student=None))
        rnd.seeds_for = lambda *args: [1, 2]
        rnd.row['recording'][self.task] = dict(solved=[1], failed_seeds=[], teachers={},
                                               pending=dict(seed=2, lane='clean', failures=1))
        with patch.object(self.r, 'recording_student') as service, patch.object(
                rnd, 'bench', return_value={'solved': True}) as bench:
            rnd.record(student='auto')
        service.assert_not_called()
        self.assertEqual(bench.call_args.kwargs, {})
        self.assertEqual(rnd.row['recording'][self.task]['solved'], [1, 2])

    def test_same_state_record_uses_one_slot_and_preserves_recovery(self):
        rnd = self.rnd
        rnd.row.update(base_version="student", diagnosis={"same_state": True})
        rnd.row["targets"][0].update(seeds=3, recovery=True, recovery_count=1, recovery_skill="wrong tab then back")
        rnd.seeds_for = lambda *args: [1, 2, 3]
        with patch.object(rnd, "bench", return_value={"solved": True}) as bench:
            rnd.record()
        self.assertEqual([call.kwargs for call in bench.call_args_list], [{}, {"student": True}, {"recovery": True}])
        self.assertEqual(rnd.row["recording"][self.task]["seed_lane"],
                         {"1": "clean", "2": "intervention", "3": "recovery"})

    def test_student_success_falls_back_to_normal_teacher_without_student_targets(self):
        rnd = self.rnd
        rnd.row.update(base_version="student", diagnosis={"same_state": True})
        rnd.seeds_for = lambda *args: [1, 2]
        with patch.object(rnd, "bench", side_effect=[{"solved": True}, {"end": "student_solved"},
                                                     {"solved": True}]) as bench:
            rnd.record()
        self.assertEqual([(call.args[1], call.kwargs) for call in bench.call_args_list],
                         [(1, {}), (2, {"student": True}), (2, {})])
        state = rnd.row["recording"][self.task]
        self.assertEqual(state["seed_lane"], {"1": "clean", "2": "clean"})
        self.assertFalse(state["failed_seeds"])

    def test_student_bench_pins_public_or_round_owner(self):
        rnd = self.rnd
        rnd.row['base_version'] = 'student'
        for owner in (None, rnd.round_id):
            rnd.student_owner = owner
            with patch.object(self.r, 'run_bench', return_value='bench_failed: exit 75') as run:
                result = rnd._attempt(self.task, 1, rnd.work / 'recording', '', student=True, step_limit=3)
            cmd = run.call_args.args[0]
            self.assertEqual(cmd[cmd.index('--student-owner') + 1], owner or 'public')
            self.assertEqual(result['end'], 'student_unavailable')

    def test_reconnect_preserves_seed_and_teacher_failure_count(self):
        from unittest.mock import MagicMock
        rnd = self.rnd
        rnd.row.update(base_version='student', diagnosis={'same_state': True})
        rnd.seeds_for = lambda *args: [1,2,3]
        rnd.connection = MagicMock()
        rnd.connection_for_thread = MagicMock()
        with patch.object(self.r, 'recording_student'), patch.object(self.r, 'wait_student') as wait, \
                patch.object(rnd, 'bench', side_effect=[{'solved': True}, {'end':'student_unavailable'},
                                                       {'solved':True}]) as bench:
            rnd.record(student='auto')
        self.assertEqual([x.args[1] for x in bench.call_args_list], [1,2,2])
        self.assertTrue(any(x.kwargs.get('reconnect') for x in wait.call_args_list))
        state = rnd.row['recording'][self.task]
        self.assertEqual(state['solved'], [1,2])
        self.assertFalse(state['failed_seeds'])
        self.assertNotIn('infra_error', state)

    def test_loading_has_its_own_deadline_and_stale_endpoint_does_not_resume(self):
        from unittest.mock import Mock
        from alvarezgui import rsi_correction as rc
        db = Mock()
        work = self.rnd.work / 'alvarez-deployments' / 'model'
        work.mkdir(parents=True)
        starting = dict(endpoint=None, error=None, rsi_owner='round')
        ready = dict(starting, endpoint='http://student')
        db.execute.return_value.fetchone.side_effect = [starting, starting, ready, ready]
        with patch('alvarezgui.h800_launcher.CFS_ROOT', self.rnd.work), \
                patch.object(rc.time, 'sleep', side_effect=lambda _: (work/'run.log').touch()), \
                patch.object(rc.time, 'monotonic', side_effect=[0, 1190, 1198, 1199, 1250]), \
                patch.object(rc, 'student_healthy', side_effect=[False, True]) as health:
            rc.wait_student(db, 'model', 'round', reconnect=True, check_active=lambda: None)
        self.assertEqual(health.call_count, 2)

    def test_student_offline_preserves_attempt(self):
        rnd = self.rnd
        rnd.row.update(base_version="student", diagnosis={"same_state": True})
        rnd.seeds_for = lambda *args: [1, 2]
        with patch.object(rnd, "bench", side_effect=[{"solved": True}, {"end": "student_unavailable"}]):
            with self.assertRaisesRegex(SystemExit, "student_unavailable"):
                rnd.record()
        state = rnd.row["recording"][self.task]
        self.assertEqual(state["pending"], {"seed": 2, "lane": "intervention", "failures": 0})
        self.assertFalse(state["failed_seeds"])

    def test_same_state_rejects_forged_or_unverified_steps(self):
        import hashlib
        from copy import deepcopy
        from alvarezgui.rsi_correction import state_digest
        rows = self.trajectory(1)
        eid = rows[0]["episode_id"]
        goal = rows[0]["conversations"][0]["content"]
        history = []
        for i, row in enumerate(rows):
            data = Path(row["image"]).read_bytes()
            act = dict(json.loads(row["conversations"][-1]["content"]), thought=row["thought"])
            proposal = {"type": "back", "thought": "Go back"} if i else act
            row["intervention"] = dict(actor="correction" if i else "student", version="base", teacher="gpt",
                                       proposal=proposal, evidence="Success is already visible" if i else None,
                                       frame_sha256=hashlib.sha256(data).hexdigest(),
                                       state_sha256=state_digest(eid, i, goal, history, data))
            history.append(act)
        def assemble(trace):
            return self.r.raw_examples({eid: trace}, {}, {self.task}, interventions={eid: ("base", "gpt")})
        kept, _ = assemble(rows)
        self.assertEqual(len(kept[eid]), 1)
        self.assertEqual(kept[eid][0]["sft_weight"], 2)
        self.assertEqual(kept[eid][0]["history"], history[:1])
        self.assertNotIn("intervention", kept[eid][0])
        self.assertFalse(self.r.raw_examples({eid: rows}, {}, {self.task})[0])
        for mutate in (lambda r: r[1]["intervention"].update(state_sha256="wrong"),
                       lambda r: r[1]["intervention"].update(proposal=history[1]),
                       lambda r: r[1]["intervention"].update(evidence=""),
                       lambda r: r[0]["intervention"].update(version="other"),
                       lambda r: r[0]["intervention"].update(proposal=history[1]),
                       lambda r: r[1].update(image=r[0]["image"]),
                       lambda r: r[1].update(mistake=True),
                       lambda r: r[1]["reward"].update(success=False),
                       lambda r: r[1].pop("intervention")):
            trace = deepcopy(rows)
            mutate(trace)
            self.assertFalse(assemble(trace)[0])

    def test_corrected_first_step_and_teacher_suffix_are_published_without_proposal(self):
        import hashlib
        from unittest.mock import MagicMock
        from alvarezgui.rsi_correction import state_digest
        rnd = self.rnd
        rnd.connection = MagicMock()
        rnd.row.update(base_version="base", diagnosis={"same_state": True})
        rnd.row["recording"][self.task] = {"solved": [1, 2], "seed_lane": {"1": "clean", "2": "intervention"},
                                           "seed_teacher": {"1": self.r.PRIMARY, "2": self.r.PRIMARY}}
        raw = {f"{self.task}:{s}": self.trajectory(s) for s in (1, 2)}
        eid = self.task + ":2"
        first = raw[eid][0]
        data = Path(first["image"]).read_bytes()
        first["intervention"] = {"actor": "correction", "version": "base", "teacher": self.r.PRIMARY,
                                 "proposal": {"type": "back", "thought": "unexecuted proposal"},
                                 "evidence": "wrong page", "frame_sha256": hashlib.sha256(data).hexdigest(),
                                 "state_sha256": state_digest(eid, 0, "Create playlist", [], data)}
        raw[self.task + ":1"][0]["sft_weight"] = 10  # untrusted old metadata
        rnd.solved_episodes = lambda: raw
        with patch.object(self.r, "DATA", rnd.work / "data"), patch.object(self.r, "CFS", rnd.work / "cfs"), \
                patch.object(self.r.subprocess, "run"):
            rnd.build()
            folder = self.r.CFS / rnd.row["dataset_version"]
            qc = json.loads((folder / "qc.json").read_text())
            text = (folder / "train.jsonl").read_text()
        self.assertEqual(qc["corrections"][eid]["step_id"], 0)
        self.assertEqual(qc['correction_coverage']['accepted'], 1)
        self.assertEqual(qc['correction_coverage'], rnd.row['diagnosis']['correction_coverage'])
        self.assertEqual(qc["new_rows"], 4)
        from alvarezgui.trajectory import TrajectoryDataset, assemble
        from rsi_replay import ReplayPool
        source = TrajectoryDataset.load(folder)
        self.assertEqual(qc["trajectory"]["roles"], {"new_demo": 3, "new_correction": 1})
        self.assertEqual(source.corrections[0]["student_proposal"]["thought"], "unexecuted proposal")
        self.assertEqual(source.corrections[0]["evidence"], "wrong page")
        self.assertNotIn("unexecuted proposal", (folder / "steps.jsonl").read_text())
        root = rnd.work / "data"
        pool = ReplayPool()
        pool.add(folder.name, source.export(root), qc)
        replay, report = pool.sample("child")
        self.assertEqual(len(replay), 2)
        # Select the correction specifically, regardless of which seed the normal draw picked.
        report["selected"] = {eid: folder.name}
        report["protection"]["extra"] = [eid]
        replay, report = pool.sample("child", reference=report)
        child = assemble({}, {}, replay, {"added": [], "replay_pool": report}, pool.origins, root,
                         replay_root=folder.parent)
        from alvarezgui.skill_buckets import annotate_round
        counts = annotate_round(child, replay)
        self.assertNotIn('correction', counts['protected_replay'])
        self.assertTrue(all(r.get('sft_bucket') in ('hard', 'standard') for r in replay))
        self.assertEqual(qc['skill_buckets_by_role']['new_correction'], {'correction': 1})
        self.assertEqual(child.corrections, source.corrections)
        self.assertEqual(child.episodes[0]["provenance"]["origin_dataset"], folder.name)
        self.assertEqual({s["role"] for s in child.sampling}, {"protected_replay"})
        self.assertTrue(all("sft_weight" not in r for r in child.export(root)))
        self.assertNotIn("unexecuted proposal", text)
        self.assertNotIn("wrong page", text)
        self.assertNotIn("focus_steps", qc)
        rows = [json.loads(line) for line in text.splitlines()]
        self.assertEqual([(r["id"], r["sft_weight"]) for r in rows if "sft_weight" in r], [(eid + ":0", 2)])

    def test_trajectory_roundtrip_dedup_and_corruption(self):
        from alvarezgui.trajectory import TrajectoryDataset
        from alvarezgui.node_agent.android_world_tasks import format_instruction
        from unittest.mock import MagicMock
        from copy import deepcopy
        rnd = self.rnd
        rnd.connection = MagicMock()
        rnd.row["base_version"] = "base"
        rnd.row["recording"][self.task] = {"seed_teacher": {"1": self.r.PRIMARY}}
        eid = self.task + ":1"
        a, b = self.trajectory(1)
        a["mistake"] = True
        goal = "Create\na playlist."
        raw = [a, dict(a, id=eid + ":1", step_id=1, mistake=False, corrects_step=0),
               dict(b, id=eid + ":2", step_id=2)]
        for row in raw:
            row["episode_uid"] = "ep_test"
            row["conversations"][0]["content"] = format_instruction(goal)
        raw[0]["foreground_package"] = "app.one"
        raw[1]["foreground_package"] = "app.two"
        rnd.solved_episodes = lambda: {eid: raw}
        root = rnd.work / "data"
        with patch.object(self.r, "DATA", root), patch.object(self.r, "CFS", rnd.work / "cfs"), \
                patch.object(self.r.subprocess, "run"):
            rnd.build()
        directory = root / rnd.row["dataset_version"]
        ds = TrajectoryDataset.load(directory)
        ds.verify_images(root)
        self.assertEqual(len(list((directory / "images").glob("*.png"))), 2)
        self.assertEqual({s['sft_bucket'] for s in ds.sampling}, {'recovery', 'standard'})
        self.assertEqual(ds.episodes[0]["goal"], goal)
        self.assertEqual(ds.episodes[0]["episode_uid"], "ep_test")
        self.assertEqual([s["supervision"]["kind"] for s in ds.steps], ["mistake", "recovery", "demonstration"])
        self.assertEqual([s["outcome"]["screen_changed"] for s in ds.steps], [False, True, None])
        rows = [json.loads(line) for line in (directory / "train.jsonl").read_text().splitlines()]
        self.assertEqual(ds.export(root), rows)
        masked = deepcopy(ds)
        masked.sampling[0]['sft_supervision'] = 'action_only'
        self.assertEqual(masked.export(root), [dict(rows[0], sft_supervision='action_only'), *rows[1:]])
        masked.sampling[0]['sft_supervision'] = 'pending'
        with self.assertRaisesRegex(ValueError, 'sampling supervision'):
            masked.export(root)
        self.assertEqual([s["outcome"]["foreground_changed"] for s in ds.steps], [True, None, None])
        self.assertNotIn("app.one", json.dumps(rows))
        (directory / "train.jsonl").write_text("broken")
        with self.assertRaisesRegex(ValueError, "checksum mismatch: train.jsonl"):
            TrajectoryDataset.load(directory)
        self.assertEqual(TrajectoryDataset.load(directory, check_export=False).export(root), rows)
        self.assertEqual(len(next(r for r in rows if r["step_id"] == 1)["history"]), 1)
        for change in (lambda d: d.steps[0]["supervision"].update(eligible=True),
                       lambda d: d.steps[1].update(actor="student"),
                       lambda d: d.sampling[0].update(weight=2),
                       lambda d: d.sampling.append(d.sampling[0]),
                       lambda d: d.episodes[0].update(task_seed=1000000)):
            invalid = deepcopy(ds)
            change(invalid)
            with self.assertRaises(ValueError):
                invalid.export(root)
        (root / ds.steps[0]["observation"]["path"]).write_bytes(b"broken image")
        with self.assertRaisesRegex(ValueError, "image mismatch"):
            ds.verify_images(root)
        with (directory / "steps.jsonl").open("a") as f:
            f.write("{}\n")
        with self.assertRaisesRegex(ValueError, "checksum mismatch: steps.jsonl"):
            TrajectoryDataset.load(directory)

    def test_legacy_replay_uses_assistant_thought_and_keeps_missing_frame_unknown(self):
        from alvarezgui.trajectory import assemble
        a, b = self.trajectory(1)
        eid = a["episode_id"]
        a["mistake"] = True
        rows = self.r.raw_examples({eid: [a, b]}, {}, {self.task})[0][eid]
        rows[0].update(thought="stale duplicate", source="legacy-teacher", sft_supervision='action_only')
        qc = {"dataset_version": "test", "replay_pool": {"selected": {eid: "base"}}, "added": [], "corrections": {}}
        ds = assemble({}, {}, rows, qc, {}, self.rnd.work)
        self.assertEqual(ds.steps[0]["supervision"], {"eligible": False, "kind": "history_only"})
        self.assertIsNone(ds.steps[0]["observation"])
        self.assertIsNone(ds.steps[0]["outcome"]["screen_changed"])
        exported = ds.export(self.rnd.work)[0]
        self.assertEqual(exported["thought"], json.loads(rows[0]["conversations"][-1]["content"])["thought"])
        self.assertEqual(exported["conversations"], rows[0]["conversations"])
        self.assertEqual(exported['sft_supervision'], 'action_only')
        self.assertEqual(ds.sampling[0]["role"], "replay")

    def test_protection_replay_is_extra_bounded_unique_and_reproducible(self):
        from rsi_replay import ReplayPool
        pool = ReplayPool()
        for task in ("old", "weak", "target", "noisy"):
            for i in range(5):
                eid = f"{task}:{i}"
                pool.sources[eid] = "base"
                pool.episodes[eid] = [{"id": f"{eid}:{j}", "step_id": j, "sft_weight": 2} for j in range(2)]
        history = {"a": {"old": -4, "weak": -1, "target": -3, "noisy": -1}, "b": {"weak": -1, "absent": -2}}
        _, base = pool.sample("r")
        rows, report = pool.sample("r", history=history, targets={"target"}, new_rows=10)
        p = report["protection"]
        self.assertEqual(p["missing"], ["absent"])
        self.assertEqual((p["budget"], p["rows"]), (5, 4))
        self.assertEqual([i.split(":")[0] for i in p["extra"]], ["old", "weak"])
        self.assertTrue(set(base["selected"]) < set(report["selected"]))
        self.assertEqual(len({r["id"] for r in rows}), 12)
        self.assertTrue(all("sft_weight" not in r for r in rows))
        self.assertEqual(pool.sample("other", reference=report), (rows, report))
        with patch.dict(self.r.ASSEMBLE, max_extra_rows_per_task=2):
            _, capped = pool.sample("r", history=history, targets={"target"}, new_rows=100)
        self.assertEqual(capped["protection"]["by_task"], {"old": 2, "weak": 2})
        with self.assertRaises(ValueError):
            pool.sample("other", reference={"selected": {"old:1": "unrelated"}})

    def test_raw_checks_success_identity_budget_images_and_duplicates(self):
        raw = {f"{self.task}:{i}": self.trajectory(i) for i in range(1, 10)}
        raw[f"{self.task}:2"] = self.trajectory(2, frame=1)
        raw[f"{self.task}:3"][-1]["reward"]["success"] = False
        raw[f"{self.task}:4"][-1]["done"] = False
        raw[f"{self.task}:5"][0]["app_image"] = "android_world:VlcCreatePlaylist:1000000"
        raw[f"{self.task}:6"][0]["step_id"] = 1
        Path(raw[f"{self.task}:7"][0]["image"]).write_bytes(b"bad PNG")
        raw[f"{self.task}:8"] *= 16
        raw[f"{self.task}:9"][0]["conversations"][-1]["content"] = '{}'
        good, bad = self.r.raw_examples(raw, {}, {self.task})
        self.assertEqual(list(good), [self.task + ":1"])
        self.assertEqual(len(bad), 8)
        self.assertIn("exact duplicate", bad[self.task + ":2"])
        self.assertIn("over budget", bad[self.task + ":8"])
        self.assertFalse(self.r.raw_examples(raw, raw, {self.task})[0])

    def test_raw_whole_episode_cap_and_history_only_mistakes(self):
        rows = self.trajectory(1)
        a, b = rows
        a["mistake"] = True
        a["thought"] = "I’ve already deleted two; one remains."
        eid = a["episode_id"]
        rows = [a, dict(a, step_id=1, id=eid + ":1"), dict(b, step_id=2, id=eid + ":2")]
        other = self.trajectory(2)
        with patch.dict(self.r.ASSEMBLE, max_new_rows_per_task=2):
            good, dropped = self.r.raw_examples({eid: rows, self.task + ":2": other}, {}, {self.task})
            self.assertEqual(list(good), [self.task + ":2"])
            self.assertEqual(dropped[eid], "per-task row cap")
        good, _ = self.r.raw_examples({eid: rows}, {}, {self.task})
        self.assertEqual([r["step_id"] for r in good[eid]], [2])
        self.assertEqual(good[eid][0]["history"][0]["thought"], a["thought"])
        from rsi_replay import ReplayPool
        pool = ReplayPool()
        pool.add("raw", [dict(x, source="gpt-teacher") for x in good[eid]],
                 {"selection": "raw-v1", "added": [{"episode_id": eid, "mistakes": [0, 1]}]})
        self.assertIn(eid, pool.episodes)

    def test_record_to_follow_does_not_wait_for_approval(self):
        from unittest.mock import Mock, call
        rnd = Mock(dry_run=False, row={})
        with patch.object(self.r, "validate_recording"):
            self.r.run_steps(rnd, Mock(start="record", student=None))
        self.assertEqual(rnd.method_calls, [call.record(student=None), call.build(), call.train(), call.follow()])

    def test_shortening_hint_uses_only_action_patterns_not_answers_or_memory(self):
        from rsi_guidance import shorter_route_hint
        def step(kind, digest):
            return dict(capture={'input_sha256': digest}, thought='private thought',
                        conversations=[{'content': json.dumps({'type': kind, 'answer': 'private answer'})}])
        rows = [step('tap', 'a'), step('back', 'b'), step('wait', 'a'), step('terminate', 'c')]
        hint = shorter_route_hint(rows, 3)
        self.assertIn('tap → back', hint)
        self.assertIn('changing content', hint)
        self.assertNotIn('private', hint)
        rows[1]['memory_update'] = {'set': {'findings': 'private fact'}}
        hint = shorter_route_hint(rows, 3)
        self.assertNotIn('tap → back', hint)
        self.assertNotIn('private', hint)

    def test_short_route_is_a_new_official_attempt_and_only_qualified_success_is_linked(self):
        import hashlib
        rnd = self.rnd
        rnd.row['base_version'] = 'student'
        limit = self.r.official_max_steps(self.task)
        for mode in ('success', 'failed', 'over', 'bad_capture', 'wrong_goal', 'invalid_reward', 'pause',
                     'recovery', 'student', 'within'):
            with self.subTest(mode=mode):
                out = rnd.work / mode
                attempts = []
                def simulate(cmd, env):
                    folder = Path(cmd[cmd.index('--out') + 1])
                    short = bool(attempts)
                    attempts.append(folder)
                    self.assertEqual(cmd[cmd.index('--seed') + 1], '7')
                    if short:
                        self.assertEqual(int(cmd[cmd.index('--max-steps') + 1]), limit)
                        rules_file = Path(cmd[cmd.index('--rules') + 1].split('=', 1)[1])
                        self.assertIn('INCLUDING terminate', rules_file.read_text())
                    else:
                        self.assertGreater(int(cmd[cmd.index('--max-steps') + 1]), limit)
                    teacher = self.r.FALLBACK if short else self.r.PRIMARY
                    directory = folder / teacher / f'{self.task}-7'
                    directory.mkdir(parents=True)
                    start, end = self.trajectory(7)
                    count = 2 if mode == 'within' or (short and mode != 'over') else limit + 1
                    rows = []
                    for i in range(count):
                        row = dict(end if i == count - 1 else start, episode_uid=folder.name,
                                   step_id=i, id=f'{self.task}:7:{i}')
                        digest = hashlib.sha256(Path(row['image']).read_bytes()).hexdigest()
                        row['capture'] = dict(step_id=i, input_sha256=digest, execution_sha256=digest, match='exact')
                        rows.append(row)
                    if short and mode == 'bad_capture':
                        rows[0]['capture']['input_sha256'] = 'wrong'
                    if short and mode == 'wrong_goal':
                        for row in rows:
                            row['conversations'][0]['content'] = 'different goal'
                    if short and mode == 'invalid_reward':
                        rows[-1]['reward']['success'] = False
                    solved = not (short and mode == 'failed')
                    if solved:
                        (directory / 'trajectory.jsonl').write_text('\n'.join(map(json.dumps, rows)))
                    (folder / 'results.jsonl').write_text(json.dumps(dict(solved=solved, model=teacher, end='done')))
                    if mode == 'pause':
                        (out / 'PAUSE').touch()
                with patch.object(self.r, 'run_bench', side_effect=simulate), patch.object(rnd, 'teacher_steps', return_value=60):
                    result = rnd.bench(self.task, 7, out, 'Use only the current screen.',
                                       student=mode == 'student', recovery=mode == 'recovery')
                expect_retry = mode not in ('within', 'pause', 'recovery', 'student')
                self.assertEqual(len(set(attempts)), 2 if expect_retry else 1)
                self.assertTrue(result['solved'])
                self.assertEqual('shortening' in result, expect_retry)
                if expect_retry:
                    self.assertEqual(result['shortening']['accepted'], mode == 'success')
                self.assertEqual(result['model'], self.r.FALLBACK if mode == 'success' else self.r.PRIMARY)
                selected, = out.glob('*/*/trajectory.jsonl')
                self.assertEqual(selected.resolve().parents[2], attempts[int(mode == 'success')])
                self.assertTrue(next(attempts[0].glob('*/*/trajectory.jsonl')).is_file())

    def test_consecutive_over_budget_stop(self):
        rnd = self.rnd
        rnd.row["targets"][0]["seeds"] = 3
        rnd.seeds_for = lambda *args: [1, 2, 3]
        calls = []
        def bench(task, seed, out, rules):
            calls.append(rules)
            folder = out / self.r.PRIMARY / f"{task}-{seed}"
            folder.mkdir(parents=True)
            a, b = self.trajectory(seed)
            (folder / "trajectory.jsonl").write_text("\n".join(map(json.dumps, [a]*30 + [b])))
            return {"end": "done", "solved": True}
        with patch.object(rnd, "bench", side_effect=bench):
            rnd.record()
        self.assertEqual(len(calls), 2)
        self.assertIn("31 effective steps", calls[1])
        self.assertIn("超出官方预算", rnd.row["recording"][self.task]["skipped"])
        self.assertFalse(rnd.row["recording"][self.task]["failed_seeds"])

    def test_replay_keeps_whole_in_budget_routes_regardless_of_shortest(self):
        from build_teacher_dataset import build
        from rsi_replay import load_pool, CONFIG
        raw = {}
        for seed, n in enumerate((2, 28, 29), 1):
            start, end = self.trajectory(seed)
            eid = start["episode_id"]
            raw[eid] = [dict(start if i < n - 1 else end, step_id=i, id=f"{eid}:{i}") for i in range(n)]
        _, rows, _ = build(raw, 8, False)
        with patch.dict(CONFIG, trusted_replay_roots=["root"]):
            pool = load_pool(self.rnd.work, "root", [dict(row, source="gpt-teacher") for row in rows])
        self.assertEqual(sorted(map(len, pool.episodes.values())), [2, 28])
        self.assertEqual(pool.rejected, {f"{self.task}:3": "over budget"})

    def test_replay_budget_counts_skipped_actions_and_terminate_not_copies(self):
        from rsi_replay import budget_error
        eid = 'RecipeDeleteDuplicateRecipes3:2'
        rows = [{'step_id': i} for i in range(35) if i != 9]
        self.assertIn('35 steps > budget 34', budget_error(eid, rows))
        self.assertIsNone(budget_error(eid, rows[:-1] + rows[:5]))
        self.assertIsNotNone(budget_error(eid, rows[-2:]))

    def test_replay_ancestry_not_recursive_sample_and_budget_whole_episodes(self):
        from build_teacher_dataset import build
        from rsi_replay import load_pool, CONFIG
        root = self.rnd.work
        def episode(seed):
            raw = self.trajectory(seed)
            _, rows, _ = build({raw[0]["episode_id"]: raw}, 8, False)
            return [{**r, "source": "gpt-teacher"} for r in rows]
        def dataset(name, rows, parent=None, added=()):
            d = root / name
            d.mkdir()
            (d / "train.jsonl").write_text("\n".join(map(json.dumps, rows)))
            if parent:
                qc = {"dataset_version": name, "base": {"dataset_version": parent},
                      "added": [{"episode_id": f"{self.task}:{i}", "gate1": "keep", "gate2": "keep"} for i in added]}
                (d / "qc.json").write_text(json.dumps(qc))
        original = episode(1)
        more = [r for i in range(2, 12) for r in episode(i)]
        conflict = episode(12)
        long = [{**original[0], "episode_id": f"{self.task}:13", "app_image": f"android_world:{self.task}:13",
                 "step_id": i} for i in range(29)]
        dataset("root", original + more + [dict(original[0], id=original[0]["id"] + "~dup1")] + long
                + conflict + [dict(conflict[0], thought="inconsistent")])
        dataset("parent", original + episode(14), "root", [14])
        dataset("child", original + episode(15), "parent", [15])
        dataset("rolled-back", episode(16), "root", [16])
        with patch.dict(CONFIG, trusted_replay_roots=["root"]):
            pool = load_pool(root, "child", original + episode(15))
        self.assertEqual(len(pool.episodes), 13)
        self.assertEqual(len(pool.episodes[f"{self.task}:1"]), 2)
        self.assertEqual(pool.shortest[self.task], 2)
        self.assertNotIn(f"{self.task}:16", pool.sources)
        self.assertIn("conflicting steps", pool.rejected[f"{self.task}:12"])
        self.assertEqual(pool.rejected[f"{self.task}:13"], "over budget")
        rows, report = pool.sample("test")
        self.assertEqual(report["lineage"], ["child", "parent", "root"])
        self.assertEqual(len(rows), 6)
        self.assertEqual((rows, report), pool.sample("test"))
        dataset("cycle", [], "cycle")
        with self.assertRaisesRegex(ValueError, "cyclic"):
            load_pool(root, "cycle", [])

    def test_retry_on_same_seed_and_lane_is_explicit(self):
        self.rnd.row["targets"][0].update(recovery=True, recovery_count=1, recovery_skill="wrong tab then back")
        self.rnd.seeds_for = lambda *args: [1, 2, 3]
        with patch.object(self.rnd, "bench", side_effect=[{"end": "done"}, {"solved": True},
                                                         {"solved": True}]) as bench:
            self.rnd.record()
        self.assertEqual([c.args[1] for c in bench.call_args_list], [1, 1, 2])
        self.assertIn("clean", bench.call_args_list[1].args[-1])
        self.assertIn("wrong tab then back", bench.call_args_list[2].args[-1])
        self.assertEqual(self.rnd.row["recording"][self.task]["seed_lane"], {"1": "clean", "2": "recovery"})

    def test_independent_attempts_and_only_success_is_loaded(self):
        paths = []
        def simulate(cmd, env):
            out = Path(cmd[cmd.index("--out") + 1])
            paths.append(out)
            seed = int(cmd[cmd.index("--seed") + 1])
            run = out / self.r.PRIMARY / f"{self.task}-{seed}"
            run.mkdir(parents=True)
            (run / "steps.jsonl").write_text("failed step")
            ok = len(paths) > 1
            if ok:
                (run / "trajectory.jsonl").write_text("\n".join(map(json.dumps, self.trajectory(seed))))
            (out / "results.jsonl").write_text(json.dumps({"solved": ok, "model": self.r.PRIMARY, "end": "done"}))
        self.rnd.seeds_for = lambda *args: [1, 2]
        with patch.object(self.r, "run_bench", side_effect=simulate):
            self.rnd.record()
        self.assertEqual(len(set(paths)), 3)
        self.assertEqual(self.rnd.row["recording"][self.task]["solved"], [1, 2])
        self.assertEqual(len(self.rnd.solved_episodes()), 2)

    def test_recording_worker_defaults_and_frozen_strategy(self):
        rnd = self.rnd
        rnd.seeds_for = lambda *args: [11, 12]
        for settings, expected in [({}, [8, 2]), ({'workers': 4, 'emulator_workers': 1}, [4, 1])]:
            with self.subTest(settings=settings):
                rnd.row['recording'] = {}
                rnd.row['diagnosis'] = {'strategy': {'config': settings}} if settings else {}
                with patch.dict('os.environ', RSI_RECORD_WORKERS='', RSI_EMULATOR_WORKERS=''), \
                     patch.object(self.r, 'ThreadPoolExecutor', wraps=self.r.ThreadPoolExecutor) as pools, \
                     patch.object(rnd, 'bench', return_value={'solved': True, 'end': 'done'}):
                    rnd.record()
                self.assertEqual([call.args[0] for call in pools.call_args_list], expected)

    def test_mixed_runtime_recording_uses_independent_limits_and_preserves_device_attempt(self):
        import threading
        rnd = self.rnd
        device = 'SimpleSmsSend'
        rnd.row['targets'].append(dict(rnd.row['targets'][0], task=device))
        rnd.seeds_for = lambda *args: [11, 12, 13]
        barrier = threading.Barrier(2, timeout=4)
        def bench(task, seed, out, rules):
            if seed == 11:
                barrier.wait()
            return {'end': 'start_failed: pool offline'} if task == device else {'end': 'done', 'solved': True}
        with patch.dict('os.environ', RSI_RECORD_WORKERS='1', RSI_EMULATOR_WORKERS='1'), \
             patch.object(rnd, 'bench', side_effect=bench), self.assertRaisesRegex(SystemExit, 'pool offline'):
            rnd.record()
        fc, em = (rnd.row['recording'][name] for name in (self.task, device))
        self.assertEqual((fc['runtime_backend'], fc['solved']), ('firecracker', [11, 12]))
        self.assertEqual((em['runtime_backend'], em['failed_seeds'], em['pending']['failures']), ('emulator', [], 0))
        self.assertEqual(rnd.row['targets'][1]['gap_type'], 'coverage_gap')
        with patch.object(rnd, 'bench', return_value={'solved': True}) as again:
            rnd.record()
        self.assertEqual([(c.args[0], c.args[1]) for c in again.call_args_list], [(device, 11), (device, 12)])

    def test_parallel_tasks_isolate_infra_and_publish_both_snapshots(self):
        import threading
        other = "MarkorMergeNotes"
        rnd = self.rnd
        rnd.row["targets"].append(dict(rnd.row["targets"][0], task=other))
        rnd.seeds_for = lambda *args: [11, 12, 13]
        both_running = threading.Barrier(2, timeout=5)
        calls = []
        def bench(task, seed, out, rules):
            calls.append((task, seed))
            if seed == 11:
                both_running.wait()
            if task == self.task:
                return {"end": "gateway_failed"}
            self.assertIn(r"\n\n", rules)
            self.assertIn("Rename", rules)
            return {"end": "done", "solved": True}
        with patch.dict("os.environ", RSI_RECORD_WORKERS="2"), patch.object(rnd, "bench", side_effect=bench):
            with self.assertRaisesRegex(SystemExit, "gateway_failed"):
                rnd.record()
        self.assertEqual([seed for task, seed in calls if task == other], [11, 12])
        progress = rnd.row["recording"]
        self.assertEqual(progress[other]["solved"], [11, 12])
        self.assertEqual(progress[self.task]["pending"]["failures"], 0)
        self.assertTrue(progress[self.task]["attempt_log"][0]["infra"])
        with patch.object(rnd, "bench", return_value={"solved": True}) as rerun:
            rnd.record()
        self.assertEqual([(c.args[0], c.args[1]) for c in rerun.call_args_list], [(self.task, 11), (self.task, 12)])
        self.assertEqual(len(rnd.row["recording"][other]["attempt_log"]), 2)
        self.assertEqual(rnd.row["status"], "RECORDED")

    def test_parallel_pause_drains_inflight_and_never_starts_queued_task(self):
        import threading
        rnd = self.rnd
        for task in ("MarkorMergeNotes", "MarkorEditNote"):
            rnd.row["targets"].append(dict(rnd.row["targets"][0], task=task))
        rnd.seeds_for = lambda *args: [4, 5]
        both_running = threading.Barrier(2, timeout=5)
        def pause(task, seed, out, rules):
            both_running.wait()
            (out / "PAUSE").touch()
            return {"end": "done", "solved": True}
        with patch.dict("os.environ", RSI_RECORD_WORKERS="2"), patch.object(rnd, "bench", side_effect=pause) as run:
            with self.assertRaisesRegex(SystemExit, "paused"):
                rnd.record()
        self.assertEqual(run.call_count, 2)
        self.assertEqual(rnd.row["status"], "PAUSED")
        progress = rnd.row["recording"]
        self.assertEqual([progress[t]["solved"] for t in (self.task, "MarkorMergeNotes", "MarkorEditNote")], [[4], [4], []])

    def test_guidance_compares_real_failures_and_approved_success_before_switching(self):
        rnd = self.rnd
        rnd.seeds_for = lambda *args: [11, 12, 13]
        def step(seed, thought):
            return {"episode_id": f"{self.task}:{seed}", "step_id": 0, "conversations": [{"content": json.dumps({
                "type": "text", "text": "privateTitle", "thought": thought})}]}
        rnd.replay_pool().episodes.update({f"{self.task}:7": [dict(step(7, "longer path"), step_id=2)],
                                          f"{self.task}:8": [step(8, "success method")],
                                          "Other:1": [step(1, "other task")]})
        prompts, rules = [], []
        def ask(models, build, parse, **kwargs):
            prompts.append(build(models[0])[0]["text"])
            hint = "- Apply the approved method." if len(prompts) == 1 else "- Correct the missing selection."
            with self.assertRaises(ValueError):
                parse("- Type the name privateTitle into the new dialog.")
            return models[0], parse(hint), []
        def bench(task, seed, out, rule):
            rules.append(rule)
            name = f"{task}-{seed}-{len(rules)}"
            folder = out / "attempts" / name / "test" / f"{task}-{seed}"
            folder.mkdir(parents=True)
            (folder / "steps.jsonl").write_text(json.dumps(step(seed, f"failure {len(rules)}")))
            return {"end": "done", "model": "test", "solved": seed != 11, "attempt": name}
        with patch.object(self.r, "ask_models", side_effect=ask), patch.object(rnd, "bench", side_effect=bench):
            rnd.record()
        self.assertEqual(len(prompts), 2)
        self.assertNotIn("other task", prompts[0])
        self.assertNotIn("privateTitle", prompts[0])
        for evidence in ("success method", "failure 1", "failure 2"):
            self.assertIn(evidence, prompts[1])
        self.assertIn("approved method", rules[0])
        self.assertEqual(rules[0], rules[1])
        self.assertIn("missing selection", rules[2])
        self.assertEqual(rnd.row["recording"][self.task]["failed_seeds"], [11])

    def test_stale_frame_retries_without_spending_a_seed(self):
        rnd = self.rnd
        rnd.seeds_for = lambda *args: [11, 12]
        with patch.object(rnd, 'bench', return_value={'end': 'stale_frame'}) as bench:
            with self.assertRaisesRegex(SystemExit, '12: infrastructure'):
                rnd.record()
        state = rnd.row['recording'][self.task]
        self.assertEqual(bench.call_count, 12)  # two batches per seed; no third candidate
        self.assertEqual(state['pending']['seed'], 12)
        self.assertEqual(state['pending']['failures'], 0)
        self.assertEqual(state['failed_seeds'], [])
        self.assertTrue(all(a['infra'] for a in state['attempt_log']))

    def test_refund_old_frame_charges_only_where_log_proves_it(self):
        state = dict(failed_seeds=[1, 2, 3, 4], pending=dict(seed=5, failures=1, lane='recovery'),
                     solved=[6], skipped='3 seeds failed')
        for seed, ends in [(1, ['stale_frame']*2), (2, ['done', 'stale_frame']),
                           (3, ['done']*2), (5, ['stale_frame'])]:
            for end in ends:
                self.r.append_attempt(state, dict(seed=seed, end=end))
        for _ in range(2):
            self.r.refund_stale_frames(state)
            self.assertEqual(state['failed_seeds'], [3, 4])
            self.assertEqual(state['solved'], [6])
            self.assertEqual(set(state['voided_seeds']), {'1', '2'})
            self.assertNotIn('skipped', state)
            self.assertEqual(state['pending'], dict(seed=5, failures=0, lane='recovery'))

    def test_sandbox_retry_preserves_real_attempt_and_lane(self):
        self.rnd.seeds_for = lambda *args: [974, 975]
        results = [{"end": "done"}, {"end": "observe_failed"}, {"end": "recorder_failed"},
                   {"solved": True}, {"solved": True}]
        with patch.object(self.rnd, "bench", side_effect=results) as bench:
            self.rnd.record()
        self.assertEqual([c.args[1] for c in bench.call_args_list], [974, 974, 974, 974, 975])
        self.assertEqual(len({c.args[-1] for c in bench.call_args_list[:4]}), 1)
        self.assertEqual(self.rnd.row["recording"][self.task]["failed_seeds"], [])
        log = (self.rnd.work / "recording/results.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(line)["sandbox_retry"] for line in log], [0, 0, 1, 2, 0])

    def test_resume_replaces_repeated_screen_503_without_charging_teacher(self):
        rnd = self.rnd
        rnd.row['targets'][0].update(recovery_count=1, recovery_skill='correct the slip')
        error = {'end': 'observe_failed', 'error': 'screen bridge GET /screen returned 503'}
        rnd.seeds_for = lambda *args: [188, 974]
        with patch.object(rnd, 'bench', side_effect=[{'solved': True}, {'end': 'done'}] + [error] * 6):
            with self.assertRaisesRegex(SystemExit, '974: infrastructure'):
                rnd.record()
        rnd.seeds_for = lambda *args: [189, 976]
        with patch.object(rnd, 'bench', return_value={'solved': True}) as bench:
            rnd.record()
        self.assertEqual([c.args[1] for c in bench.call_args_list], [189])
        state = rnd.row['recording'][self.task]
        self.assertEqual(state['replaced_screen_seed'], {'seed': 974, 'lane': 'recovery', 'failures': 1})
        self.assertEqual(state['seed_lane']['189'], 'recovery')
        self.assertEqual(state['failed_seeds'], [])
        self.assertIn('503', state['voided_seeds']['974'])
        self.assertEqual(state['solved'], [188, 189])

    def test_local_faults_rotate_and_isolate_without_consuming_teacher_quota(self):
        rnd = self.rnd
        rnd.seeds_for = lambda *args: [11, 12, 13, 14]
        with patch.object(rnd, 'bench', return_value={'end': 'stale_frame'}) as bench:
            rnd.record()
            rnd.record()  # no repeated work on routine resumes
        self.assertEqual([c.args[1] for c in bench.call_args_list], [11]*6 + [12]*6 + [13]*6)
        state = rnd.row['recording'][self.task]
        self.assertTrue(state['infra_isolated'])
        self.assertEqual(set(state['infra_seeds']), {'11', '12', '13'})
        self.assertFalse(state['failed_seeds'])
        self.assertNotIn('pending', state)
        self.assertNotIn('infra_error', state)
        with self.assertRaisesRegex(SystemExit, '覆盖不足'):
            rnd.check_partial_coverage(set())
        rnd.seeds_for = lambda *args: [14, 15]
        with patch.object(rnd, 'bench', return_value={'solved': True}):
            rnd.record()
        state = rnd.row['recording'][self.task]
        self.assertEqual(state['solved'], [14, 15])
        self.assertNotIn('infra_isolated', state)
        self.assertEqual(len(state['past_isolations']), 1)
        with self.assertRaisesRegex(SystemExit, '覆盖不足'):
            rnd.check_partial_coverage(set())  # rejected new episodes cannot bypass the gate

    def test_recovered_seed_is_not_counted_against_isolation(self):
        rnd = self.rnd
        rnd.seeds_for = lambda *args: [11, 12, 13, 14]
        stale, ok = {'end': 'stale_frame'}, {'solved': True}
        with patch.object(rnd, 'bench', side_effect=[stale]*3 + [ok] + [stale]*12 + [ok]):
            rnd.record()
        state = rnd.row['recording'][self.task]
        self.assertEqual(state['solved'], [11, 14])
        self.assertEqual(set(state['infra_seeds']), {'12', '13'})
        self.assertNotIn('infra_isolated', state)

    def test_partial_coverage_counts_qualified_targets_only(self):
        recording = {'T': {'infra_isolated': True, 'infra_seeds': {'1': {}, '2': {}, '3': {}}}}
        tasks = set('TABCD')
        with self.assertRaisesRegex(ValueError, '3/5'):
            self.r.partial_coverage(recording, tasks, ['A', 'A', 'B', 'C', 'replay'])
        report = self.r.partial_coverage(recording, tasks, set('ABCD'))
        self.assertEqual((report['covered'], report['total'], report['minimum_percent']), (4, 5, 80))
        self.assertIsNone(self.r.partial_coverage({}, tasks, {'A'}))

    def test_mixed_observation_errors_do_not_replace_seed(self):
        rnd = self.rnd
        rnd.seeds_for = lambda *args: [974, 189]
        error = {"end": "observe_failed", "error": "screen bridge GET /screen returned 503"}
        with patch.object(rnd, 'bench', side_effect=[{'end': 'observe_failed'}] + [error] * 5 + [{'solved': True}] * 2) as bench:
            with self.assertRaisesRegex(SystemExit, '974: infrastructure'):
                rnd.record()
            rnd.record()
        # The mixed batch must not be combined with the next three matching errors.
        self.assertEqual([c.args[1] for c in bench.call_args_list], [974] * 7 + [189])

    def test_sandbox_exhaustion_keeps_checkpoint_and_pause_is_honored(self):
        self.rnd.seeds_for = lambda *args: [974, 975]
        with patch.object(self.rnd, "bench", return_value={"end": "bench_timeout"}) as bench:
            with self.assertRaisesRegex(SystemExit, "not counted"):
                self.rnd.record()
        self.assertEqual(bench.call_count, 3)
        state = self.rnd.row["recording"][self.task]
        self.assertEqual(state["pending"], {"seed": 974, "failures": 0, "lane": "clean"})
        self.assertEqual(state["failed_seeds"], [])
        def pause(*args):
            (self.rnd.work / "recording/PAUSE").touch()
            return {"end": "observe_failed"}
        with patch.object(self.rnd, "bench", side_effect=pause) as bench:
            with self.assertRaisesRegex(SystemExit, "paused"):
                self.rnd.record()
        self.assertEqual(bench.call_count, 1)
        self.assertEqual(self.rnd.row["status"], "PAUSED")

    def test_outer_timeout_reaps_bench_and_signals_its_group(self):
        import os
        import sys
        marker = self.rnd.work / "stopped"
        program = ("import signal,sys,pathlib\n"
                   "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
                   "try: signal.pause()\n"
                   "finally: pathlib.Path(sys.argv[1]).touch()")
        with patch.object(self.r, "BENCH_TIMEOUT", 1):
            result = self.r.run_bench([sys.executable, "-c", program, str(marker)], os.environ.copy())
        self.assertEqual(result, "bench_timeout")
        self.assertTrue(marker.is_file())

    def test_strategy_quota_and_replay_parameters_are_round_local(self):
        from alvarezgui.rsi_strategy import Strategy, grade
        from alvarezgui.rsi_replay import ReplayPool
        from collections import Counter
        cfg = Strategy(attempts_per_seed=3, failed_seeds=4, workers=1, primary=self.r.FALLBACK,
                       fallback=self.r.PRIMARY, replay_fraction=.6, protected_rows_per_new_row=.1,
                       max_new_rows_per_task=2).model_dump()
        graded = grade([dict(task=t) for t in ('C', 'B', 'A')], Strategy(), {'A','B'}, Counter(B=2))
        self.assertEqual([(t['priority'], t['seeds']) for t in graded], [('P0',6), ('P1',4), ('P2',2)])
        rnd = self.rnd
        rnd.row['diagnosis'] = {'strategy': {'config':cfg}}
        self.assertEqual(rnd.teachers, (self.r.FALLBACK, self.r.PRIMARY))
        rnd.seeds_for = lambda *args: [1, 2, 3, 4, 5]
        with patch.object(rnd, 'bench', return_value={'end':'done'}) as bench:
            rnd.record()
        self.assertEqual([c.args[1] for c in bench.call_args_list], [i for i in range(1,5) for _ in range(3)])
        pool = ReplayPool()
        for i in range(5):
            pool.episodes[f'T:{i}'] = [{'id': i, 'step_id': 0}]
            pool.sources[f'T:{i}'] = 'root'
        rows, report = pool.sample('strategy', new_rows=10, settings=cfg)
        self.assertEqual((len(rows), report['protection']['budget']), (3, 1))
        self.assertEqual(len(pool.sample('legacy')[0]), 1)
        raw = {f'{self.task}:{seed}': self.trajectory(seed) for seed in [1, 2]}
        self.assertEqual(len(self.r.raw_examples(raw, {}, {self.task}, settings=cfg)[0]), 1)

    def test_three_seeds_fail_twice_but_start_failure_is_not_scored(self):
        self.rnd.seeds_for = lambda *args: [1, 2, 3, 4]
        with patch.object(self.rnd, "bench", return_value={"end": "start_failed: exited"}):
            with self.assertRaises(SystemExit):
                self.rnd.record()
        self.assertFalse(self.rnd.row["recording"].get(self.task, {}).get("failed_seeds"))
        with patch.object(self.rnd, "bench", return_value={"end": "done", "solved": False}) as bench:
            self.rnd.record()
        self.assertEqual([c.args[1] for c in bench.call_args_list], [1, 1, 2, 2, 3, 3])
        self.assertEqual(self.rnd.row["recording"][self.task]["failed_seeds"], [1, 2, 3])

    def test_interrupted_second_attempt_resumes_same_seed(self):
        self.rnd.seeds_for = lambda *args: [1, 2, 3, 4]
        with patch.object(self.rnd, "bench", side_effect=[{"end": "done"}, {"end": "gateway_failed"}]):
            with self.assertRaises(SystemExit):
                self.rnd.record()
        self.rnd.seeds_for = lambda *args: [2, 3, 4]
        with patch.object(self.rnd, "bench", return_value={"end": "done"}) as bench:
            self.rnd.record()
        self.assertEqual([c.args[1] for c in bench.call_args_list], [1, 2, 2, 3, 3])

    def test_pause_before_retry_preserves_previous_failure(self):
        rnd = self.rnd
        rnd.seeds_for = lambda *args: [4, 5, 6]
        def pause(*args):
            (rnd.work / "recording/PAUSE").touch()
            return {"end": "done"}
        with patch.object(rnd, "bench", side_effect=pause):
            with self.assertRaisesRegex(SystemExit, "paused"):
                rnd.record()
        self.assertEqual(rnd.row["status"], "PAUSED")
        self.assertEqual(rnd.row["recording"][self.task]["pending"], {"seed": 4, "lane": "clean", "failures": 1})
        (rnd.work / "recording/PAUSE").unlink()
        with patch.object(rnd, "bench", return_value={"solved": True}) as bench:
            rnd.record()
        self.assertEqual([c.args[1] for c in bench.call_args_list], [4, 5])

    def test_automatic_visual_review_single_model_cache_and_quarantine(self):
        rnd = self.rnd
        rnd.connection = unittest.mock.MagicMock()
        rnd.row.update(base_version='base', recording={self.task: {'seed_teacher': {
            '1': self.r.PRIMARY, '2': self.r.FALLBACK}}})
        raw = {f'{self.task}:{s}': self.trajectory(s) for s in (1, 2)}
        rnd.solved_episodes = lambda: raw
        approved = self.review.side_effect

        def review(models, build, parse):
            self.assertEqual(models, ('gpt-6.3-astra',))
            model, decision, errors = approved(models, build, parse)
            if self.review.call_count == 1:
                decision['steps'][0]['label'] = 'redundant'
            return model, decision, errors

        self.review.side_effect = review
        root = rnd.work / 'data'
        with patch.object(self.r, 'DATA', root), patch.object(self.r, 'CFS', root), patch.object(self.r.subprocess, 'run'):
            rnd.build()
            qc = json.loads((root / rnd.row['dataset_version'] / 'qc.json').read_text())
            self.assertEqual([a['seed'] for a in qc['added']], [2])
            self.assertIn('redundant', qc['dropped'][0]['reason'])
            self.assertEqual(qc['visual_review']['teacher'], self.r.PRIMARY)
            progress = rnd.row['diagnosis']['visual_progress']
            self.assertTrue(progress['finished'])
            self.assertEqual((progress['processed'], progress['total']), (2, 2))
            self.assertEqual(progress['episodes'][self.task + ':1']['issues'], {'redundant': 1})
            self.assertEqual(progress['episodes'][self.task + ':2']['issues'], {})
            self.assertEqual(self.review.call_count, 2)
            self.review.side_effect = AssertionError('unchanged examples must use the cache')
            rnd.build()
            self.assertEqual(self.review.call_count, 2)

    def test_recipe_terminal_context_is_scoped_and_never_overrides_review(self):
        from rsi_self_review import VisualReview, terminal_context
        task = 'RecipeDeleteMultipleRecipesWithConstraint'
        eid = task + ':17'
        reward = dict(success=True, android_world_task=task, termination_requested=True,
                      invalid_action=False, reward_version='android-world-v1', total=1.0)
        row = dict(self.trajectory(1)[0], step_id=0, done=True, runtime_backend='firecracker',
                   episode_id=eid, reward=reward, conversations=[{'content': '{"type":"terminate","reason":"done"}'}])
        targets = [dict(step_id=0, instruction='Original goal')]
        prompts = []
        def answer(parts, parse):
            prompts.append(parts[0][1])
            return parse(json.dumps({'steps': [dict(id=0, label='wrong', evidence='Missing evidence')]}))
        for enable in (False, True):
            gate = VisualReview(self.rnd.work, answer, self.r.frame, self.rnd.refresh, terminal_evidence=enable)
            self.assertIn('wrong', gate(eid, [row], targets))
            self.assertEqual('terminal_prompt_sha256' in gate.report['episodes'][eid], enable)
        self.assertEqual(len(prompts), 2)
        self.assertNotIn('post-execution', prompts[0])
        self.assertIn('post-execution', prompts[1])
        for change in [dict(success=False), dict(total=0), dict(invalid_action=True),
                       dict(android_world_task='Other'), dict(termination_requested=False)]:
            with self.assertRaises(ValueError):
                terminal_context(eid, [dict(row, reward={**reward, **change})])
        with self.assertRaises(ValueError):
            terminal_context('Other:17', [row])
        bt = 'SystemBluetoothTurnOn:17'
        with self.assertRaises(ValueError):
            terminal_context(bt, [dict(row, episode_id=bt)])
        bt_row = dict(row, episode_id=bt, reward=dict(reward, android_world_task='SystemBluetoothTurnOn'))
        context = terminal_context(bt, [bt_row])
        self.assertIn('global Bluetooth preference', context)
        self.assertIn('Reject a visible reversion', context)
        with self.assertRaises(ValueError):
            terminal_context(bt, [dict(bt_row, runtime_backend='emulator')])

    def test_task_convention_binds_review_cache_without_rewriting_goal(self):
        from rsi_self_review import VisualReview, TASK_CONVENTIONS, digest
        task = 'SimpleCalendarFirstEventAfterStartTime'
        eid = task + ':17'
        rows = [dict(self.trajectory(1)[0], step_id=0)]
        targets = [dict(step_id=0, instruction='Original goal')]
        calls = []
        def answer(parts, parse):
            calls.append(parts[0][1])
            self.assertEqual(json.loads(parts[1][1])['goal'], 'Original goal')
            return parse(json.dumps({'steps': [dict(id=0, label='wrong', evidence='Wrong day')]}))
        gate = VisualReview(self.rnd.work, answer, self.r.frame, self.rnd.refresh)
        self.assertIn('wrong', gate(eid, rows, targets))
        self.assertIn('inclusive', calls[0])
        self.assertEqual(gate.report['episodes'][eid]['convention_sha256'], digest(TASK_CONVENTIONS[task]))
        gate(eid, rows, targets)
        self.assertEqual(len(calls), 1)
        with patch.dict(TASK_CONVENTIONS, {task: 'Other convention'}):
            gate(eid, rows, targets)
        gate('SimpleCalendarNextEvent:17', rows, targets)
        self.assertEqual(len(calls), 3)
        self.assertIn('Other convention', calls[1])
        self.assertNotIn('Task convention', calls[2])

    def test_visual_review_segments_history_and_memory_cache(self):
        from rsi_self_review import VisualReview, parse_verdict
        first = self.trajectory(1)[0]
        rows = [dict(first, step_id=i, memory={'progress': 'First'}, memory_update={}) for i in range(84)]
        ids = [i for i in range(84) if i not in (1, 40)]
        targets = [dict(step_id=i, instruction='Create playlist') for i in ids]
        segments = []

        def answer(parts, parse):
            self.assertLessEqual(sum(kind == 'image' for kind, _ in parts), 44)
            wanted = json.loads(parts[1][1])['review_ids']
            segments.append(wanted)
            return parse(json.dumps({'steps': [dict(id=i, label='recovery', evidence='observed fix') for i in wanted]}))

        from alvarezgui.rsi_review import episode_evidence
        snapshots = []
        review = VisualReview(self.rnd.work, answer, self.r.frame, self.rnd.refresh, total=2, publish=snapshots.append)
        self.assertIsNone(review('case', rows, targets, processed=1))
        self.assertEqual([s['current']['completed'] for s in snapshots if s['current']], [0, 39, 78])
        self.assertEqual(snapshots[-1]['processed'], 2)
        key = snapshots[-1]['episodes']['case']['evidence_sha256']
        self.assertEqual(list(episode_evidence(self.rnd.work, rows, key)), ids)
        self.assertEqual([i for segment in segments for i in segment], ids)
        self.assertEqual(len(segments), 3)
        rows[0]['memory_update'] = {'progress': 'Changed'}
        self.assertFalse(episode_evidence(self.rnd.work, rows, key))
        self.assertIsNone(review('case', rows, targets))
        self.assertEqual(len(segments), 6)
        for steps in ([], [dict(id=0, label='keep', evidence='seen')] * 2,
                      [dict(id=0, label='keep', evidence='seen'), dict(id=1, label='ok', evidence='seen')]):
            with self.assertRaises(ValueError):
                parse_verdict(json.dumps(dict(steps=steps)), [0, 1])

    def test_visual_review_failure_stops_publication_and_dry_run_never_sends(self):
        rnd = self.rnd
        rnd.connection = unittest.mock.MagicMock()
        rnd.row.update(base_version='base', recording={self.task: {'seed_teacher': {'1': self.r.PRIMARY}}})
        rnd.solved_episodes = lambda: {self.task + ':1': self.trajectory(1)}
        self.review.side_effect = lambda *args: (None, None, ['timeout'])
        with patch.object(self.r, 'DATA', rnd.work / 'data'), patch.object(self.r, 'CFS', rnd.work / 'cfs'):
            with self.assertRaisesRegex(RuntimeError, 'review unavailable'):
                rnd.build()
            self.assertFalse(self.r.CFS.exists())
            self.review.assert_called_once()
            rnd.dry_run = True
            rnd.build()
            self.review.assert_called_once()
            rnd.connection.execute.assert_not_called()

    def test_raw_build_ignores_legacy_review_and_writes_qc(self):
        from unittest.mock import MagicMock
        rnd = self.rnd
        rnd.connection = MagicMock()
        rnd.row["base_version"] = "base"
        rnd.row["recording"][self.task] = {"solved": [1, 2, 3], "failed_seeds": [],
                                           "seed_teacher": {"1": self.r.PRIMARY, "2": self.r.PRIMARY, "3": self.r.FALLBACK}}
        raw = {rows[0]["episode_id"]: rows for rows in (self.trajectory(1), self.trajectory(2), self.trajectory(3, 700))}
        rnd.solved_episodes = lambda: raw
        (rnd.work / "gate2.json").write_text("obsolete, not read")
        raw[self.task + ":2"][0]["thought"] = "I’ve already checked the prior page."
        with patch.object(self.r, "DATA", rnd.work / "data"), patch.object(self.r, "CFS", rnd.work / "cfs"), \
                patch.object(self.r.subprocess, "run"):
            rnd.build()
            folder = self.r.CFS / rnd.row["dataset_version"]
            qc = json.loads((folder / "qc.json").read_text())
            rows = [json.loads(line) for line in (folder / "train.jsonl").read_text().splitlines()]
        self.assertEqual((qc["schema_version"], qc["output_format"]), ("android-sft-v1", "thought-action-v1"))
        sql, params = rnd.connection.execute.call_args.args
        self.assertIn("schema_version, output_format", sql)
        self.assertEqual(params[2:], ("android-sft-v1", "thought-action-v1", len(rows)))
        self.assertEqual({row["output_format"] for row in rows}, {"thought-action-v1"})
        self.assertEqual(qc['skill_buckets_by_role'], {'new_demo': {'hard': 3, 'standard': 3}})
        self.assertTrue(all('curriculum' not in row for row in rows))
        self.assertEqual(qc["dropped"], [])
        self.assertEqual({e["seed"] for e in qc["added"]}, {1, 2, 3})
        self.assertEqual({r["source"] for r in rows}, {"gpt-teacher", "opus-teacher"})
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(not a["thought_rewrites"] for a in qc["added"]))
        row = next(x for x in rows if x["id"] == self.task + ":2:0")
        self.assertEqual(json.loads(row["conversations"][-1]["content"])["thought"], raw[self.task + ":2"][0]["thought"])

    def test_reference_queues_one_three_way_eval_and_follows_it(self):
        from unittest.mock import MagicMock
        rnd = self.rnd
        rnd.row.update(diagnosis={"reference_version": "reviewed"}, run_id="run", base_version="base")
        rnd.cfg = {"POSTGRES_HOST": "test", "CONSOLE_PASSWORD": "test"}
        rnd.connection = MagicMock()
        run = {"status": "SUCCEEDED", "metrics": {"model_version": "raw-final"}}
        versions = ["base", "raw-final-merged", "reviewed"]
        rnd.connection.execute.return_value.fetchone.side_effect = [run, None, run, {"eval_id": "e", "model_versions": versions}]
        with patch.object(self.r, "RegistryStore"), patch.object(self.r, "CFS_ROOT", rnd.work), patch.object(self.r, "ControlPlane") as cp:
            rnd.follow()
            cp.return_value.call.assert_called_once()
            body, key = cp.return_value.call.call_args.args[2:]
            self.assertEqual(body["model_versions"], versions)
            self.assertEqual((body["trials_per_task"], body["step_budget"]), (4, "official"))
            self.assertEqual(key["Idempotency-Key"], "run:auto-eval")
            self.assertEqual(rnd.row["model_version"], versions[1])
            self.assertEqual(rnd.row["status"], "EVALUATING")
