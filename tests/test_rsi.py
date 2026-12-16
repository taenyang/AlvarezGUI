import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from alvarezgui.rsi import classify, compare, diagnose, targets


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
    """Gate 3 of the teacher data policy: tasks are the unit, thresholds come from the policy file."""

    def test_reads_thresholds_from_the_policy_file(self):
        from alvarezgui.rsi import GATE3
        self.assertEqual(GATE3["regression_task_margin"], 5)
        self.assertEqual(GATE3["max_dropped_task_rate"], 0.2)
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
        verdict = compare(base, new)
        self.assertEqual(verdict["verdict"], "有些许提升")
        self.assertFalse(verdict["promote"])
        self.assertTrue(any("超时" in r for r in verdict["reasons"]))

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

    def test_a_real_failure_is_not_a_block(self):
        # The teacher policy retries a failed seed with the same teacher; only refusals switch teacher.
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


class Gate2ReviewTest(unittest.TestCase):
    """rsi_round's assembly: gate-2 mistake marks and the official-budget cap."""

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

    def rows(self, n):
        return [{"step_id": i, "thought": f"t{i}"} for i in range(n)]

    def test_mark_mistake_links_correction(self):
        out = self.r.apply_review("X:1", self.rows(4), {"mistakes": [1]})
        self.assertTrue(out[1]["mistake"])
        self.assertEqual(out[2]["corrects_step"], 1)
        self.assertNotIn("mistake", out[0])

    def test_mark_must_hit_correctable_step(self):
        with self.assertRaises(SystemExit):
            self.r.apply_review("X:1", self.rows(4), {"mistakes": [3]})  # last step: nothing corrects it
        with self.assertRaises(SystemExit):
            self.r.apply_review("X:1", self.rows(4), {"mistakes": [1], "rewrites": [{"step_id": 1, "thought": "x"}]})

    def test_budget_counts_non_mistake_steps(self):
        budget = self.r.official_max_steps("VlcCreatePlaylist")  # 28
        rows = self.rows(budget + 1)
        self.assertIsNotNone(self.r.over_budget("VlcCreatePlaylist:3", rows))
        rows[0]["mistake"] = True
        self.assertIsNone(self.r.over_budget("VlcCreatePlaylist:3", rows))

    def test_rewrite_over_the_thought_cap_is_refused(self):
        rows = self.rows(4)
        cap = self.r.THOUGHT_MAX_WORDS
        self.assertRaises(SystemExit, self.r.apply_review, "X:1", rows,
                          {"rewrites": [{"step_id": 1, "thought": " ".join(["w"] * (cap + 1))}]})
        with self.assertRaises(ValueError):
            self.r.parse_review("X:1", rows, json.dumps(
                {"verdict": "fix", "rewrites": [{"step_id": 1, "thought": " ".join(["w"] * (cap + 1))}]}))
        ok = self.r.apply_review("X:1", rows, {"rewrites": [{"step_id": 1, "thought": " ".join(["w"] * cap)}]})
        self.assertEqual(ok[1]["thought"], " ".join(["w"] * cap))

    def test_review_chain_starts_with_the_other_vendor(self):
        for teacher, chain in self.r.REVIEW_CHAIN.items():
            self.assertEqual(chain[0].startswith("claude"), teacher.startswith("gpt"))
            self.assertEqual(chain[-1].startswith("claude"), teacher.startswith("opus"))  # own vendor is last resort
        self.assertEqual(len(set(self.r.REVIEW_CHAIN["gpt-teacher"])), 3)

    def test_empty_reply_hands_the_review_to_the_next_model(self):
        import teacher_bench
        calls = []

        def post(path, body, headers=None):
            model = calls.append(body["model"]) or body["model"]
            if model.startswith("claude"):
                return {"content": [{"type": "text", "text": "   "}]}  # 200, nothing usable
            return {"choices": [{"message": {"content": '{"verdict":"keep","notes":"ok"}'}}]}

        with patch.object(teacher_bench, "_post", post):
            model, item, errors = self.r.ask_models(
                self.r.REVIEW_CHAIN["gpt-teacher"], lambda m: [{"type": "text", "text": "x"}],
                lambda text: self.r.parse_review("X:1", self.rows(3), text), blocked_only=True)
        self.assertEqual(model, "gpt-6-astra")
        self.assertEqual(item["verdict"], "keep")
        self.assertIn("empty reply", " | ".join(errors))
        self.assertEqual(calls, ["claude-opus-5-5", "gpt-6-astra"])

    def test_review_reply_is_checked_like_assembly(self):
        rows = self.rows(4)
        ok = self.r.parse_review("X:1", rows, 'note {"verdict":"fix","notes":"s2 进错页","mistakes":[2]} end')
        self.assertEqual((ok["verdict"], ok["mistakes"]), ("fix", [2]))
        self.assertEqual(self.r.parse_review("X:1", rows, '{"verdict":"keep","mistakes":[1]}')["verdict"], "fix")
        for bad in ('{"verdict":"maybe"}', '{"verdict":"fix"}', '{"verdict":"fix","mistakes":[3]}', "no json"):
            with self.assertRaises((ValueError, Exception)):
                self.r.parse_review("X:1", rows, bad)

    def test_review_request_interleaves_frames(self):
        import tempfile
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            rows = []
            for i in range(2):
                path = f"{tmp}/{i:03d}.png"
                Image.new("RGB", (1080, 2400)).save(path)
                rows.append({"step_id": i, "thought": f"t{i}", "image": path, "instruction": "Do it",
                             "conversations": [{"role": "user", "content": "Do it"},
                                               {"role": "assistant", "content": '{"type":"tap"}'}]})
            claude = self.r.review_request("claude-opus-5-5", "X:1", rows, {"issues": ["review: x"]})
            gpt = self.r.review_request("gpt-6-astra", "X:1", rows, {})
        self.assertEqual([c["type"] for c in claude].count("image"), 2)
        self.assertEqual([c["type"] for c in gpt].count("image_url"), 2)
        self.assertIn("automatic check", claude[0]["text"])
        self.assertIn("Do it", gpt[0]["text"])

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
        rnd.dry_run, rnd.fallback, rnd.teacher_key, rnd.teacher_gateway = False, "gpt", "k", "g"
        with tempfile.TemporaryDirectory() as tmp, patch.object(self.r, "run_bench", return_value=None) as run:
            rnd.work = Path(tmp)
            rnd.bench("TaskA", 3, Path(tmp) / "rec", "- read the date first")
            cmd = run.call_args[0][0]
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
        rnd.dry_run = False
        rnd.fallback = rsi_round.FALLBACK
        rnd.teacher_key, rnd.teacher_gateway = "test", "http://gateway.invalid"
        self.env = patch.dict("os.environ", TEACHER_API_KEY="test", TEACHER_GATEWAY="http://gateway.invalid")
        self.env.start()
        self.addCleanup(self.env.stop)
        rnd.row = {"recording": {}, "targets": [{"task": self.task, "seeds": 2, "gap": "gap", "rules": "Read the current screen carefully.",
                                                "rules_for": "gap"}]}
        rnd.refresh = lambda: rnd.row
        rnd.set = lambda **fields: rnd.row.update(fields)
        rnd.base_dataset = lambda: ("base", [])
        from rsi_replay import ReplayPool
        pool = ReplayPool()
        rnd.replay_pool = lambda: pool
        rnd.joint = {}
        rnd.joint_review = self.mock_joint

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
        rnd.connection = object()
        rnd.store = unittest.mock.MagicMock()
        rnd.store.champion.return_value = {"version": "v16-final-merged"}
        qc = rnd.work / "data/qc.json"
        qc.parent.mkdir()
        qc.write_text(json.dumps({"round_id": rnd.round_id, "base": {"model": "v16-final-merged"},
                                  "stage_versions": self.r.STAGE_VERSIONS}))
        cfs = patch.object(self.r, "CFS", rnd.work)
        cfs.start()
        self.addCleanup(cfs.stop)
        rnd.cfg = {"POSTGRES_HOST": "test", "CONSOLE_PASSWORD": "test"}
        rnd.row.update(base_version="v16-final-merged", dataset_version="data")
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
            model.return_value = {"status": "READY", "adapter": True}
            with self.assertRaisesRegex(SystemExit, "full-weight"):
                rnd.train()
            cp.return_value.call.assert_called_once()

    @staticmethod
    def mock_joint(target, old, new):
        from rsi_joint import _route
        return {"verdict": "reviewed", "episodes": {
            eid: {"entry": "list", "skill": "playlist", "entry_variant": str(_route(rows)), "skill_template": "playlist", "relevant": True,
                  "recovery": None, "evidence": "#0"} for eid, rows in {**old, **new}.items()}}

    def trajectory(self, seed, x=100, *, frame=None):
        from PIL import Image
        eid = f"{self.task}:{seed}"
        rows = []
        for i, act in enumerate(({"type": "tap", "x": x, "y": 200}, {"type": "terminate", "reason": "done"})):
            image = self.rnd.work / f"{seed}-{i}.png"
            Image.new("RGB", (10, 10), (frame if frame is not None else seed, i, 0)).save(image)
            rows.append({"episode_id": eid, "id": f"{eid}:{i}", "step_id": i, "thought": "playlist visible",
                         "reward": {"success": bool(i)}, "done": bool(i), "image": str(image),
                         "app_image": f"android_world:{eid}", "conversations": [{"content": "Create playlist"},
                                                                                {"content": json.dumps(act)}]})
        return rows

    def test_reject_stays_reject_and_unrelated_rewrite_does_not_pass(self):
        rows = self.trajectory(1)
        eid = rows[0]["episode_id"]
        rows[0]["thought"] = "known position"
        bad = {"verdict": "reject", "rewrites": [{"step_id": 1, "thought": "done"}]}
        self.assertEqual(self.r.parse_review(eid, rows, json.dumps(bad))["verdict"], "reject")
        raw = {eid: rows}
        for step, thought in ((1, "done"), (0, "adb output"), (0, "x " * 31), (0, "   ")):
            fix = {"verdict": "fix", "rewrites": [{"step_id": step, "thought": thought}]}
            kept, dropped, _ = self.rnd.select(raw, self.r.audit(raw), {eid: fix}, enforce=False)
            self.assertFalse(kept)
            self.assertIn(eid, dropped)
        fix = {"verdict": "fix", "rewrites": [{"step_id": 0, "thought": "list visible"}]}
        self.assertIn(eid, self.rnd.select(raw, self.r.audit(raw), {eid: fix}, enforce=False)[0])

    def test_review_never_self_grades_parse_failure(self):
        import teacher_bench
        with patch.object(teacher_bench, "_post", side_effect=ValueError("bad JSON")) as post:
            model, _, _ = self.r.ask_models(("claude", "gpt"), lambda _: [], json.loads, blocked_only=True)
            self.assertIsNone(model)
            self.assertEqual(post.call_count, 3)
        replies = [{"stop_reason": "refusal"}, {"choices": [{"message": {"content": "{}"}}]}]
        with patch.object(teacher_bench, "_post", side_effect=replies):
            model, _, _ = self.r.ask_models(("claude", "gpt"), lambda _: [], json.loads, blocked_only=True)
            self.assertEqual(model, "gpt")

    def test_route_frames_base_and_minimum_coverage(self):
        from rsi_quality import eligible, select_variants
        target = self.rnd.row["targets"]
        raw = {r[0]["episode_id"]: r for r in [self.trajectory(1), self.trajectory(2, 110),
                                                self.trajectory(3, 400, frame=1), self.trajectory(4, 700)]}
        kept, dropped, cov = select_variants(raw, [], target, enforce=True, joint={}, reviewer=self.mock_joint)
        self.assertEqual(set(kept), {f"{self.task}:1", f"{self.task}:4"})
        self.assertEqual(len(dropped), 2)
        self.assertEqual(cov[self.task]["need"], 0)
        base = self.trajectory(5, 700)
        # A greedy pass would pick 1, block 2 by template and 3 by frame. The valid subset is 2 + 3.
        best = select_variants(raw, base, target, enforce=True, joint={}, reviewer=self.mock_joint)[0]
        self.assertEqual(set(best), {f"{self.task}:2", f"{self.task}:3"})
        target[0]["recovery"] = True
        self.assertFalse(select_variants(raw, [], target, enforce=True, joint={}, reviewer=self.mock_joint)[0])
        self.assertFalse(eligible("CameraTakePhoto:1", []))
        self.assertFalse(eligible(f"{self.task}:1000000", []))

    def test_semantics_can_distinguish_identical_routes_but_not_identical_frames(self):
        from rsi_quality import select_variants
        from rsi_joint import joint_parts, parse_joint
        raw = {rows[0]["episode_id"]: rows for rows in (self.trajectory(1), self.trajectory(2), self.trajectory(3, 700, frame=1))}
        target = self.rnd.row["targets"][0]
        base = {f"{self.task}:4": self.trajectory(4, 800)}
        parts = joint_parts(target, base, raw, lambda p: p)
        self.assertEqual(sum(k == "image" for k, _ in parts), 8)
        self.assertTrue(any("BASE id=" in text for kind, text in parts if kind == "text"))
        evidence = [{"id": eid, "entry_variant": "entry-" + eid, "skill_template": "playlist", "entry": "grid", "skill": "playlist", "relevant": True,
                     "evidence": "step 0: different layout"} for eid in [*base, *raw]]
        with self.assertRaises(ValueError):
            parse_joint(json.dumps({"episodes": evidence[1:]}), target, base, raw)
        items = parse_joint(json.dumps({"episodes": evidence}), target, base, raw)
        cache = {}
        kept, dropped, _ = select_variants(raw, list(base.values())[0], [target], enforce=True, joint=cache,
                                           reviewer=lambda *args: {"episodes": items})
        self.assertEqual(len(kept), 2)
        self.assertIn("template duplicate", dropped[f"{self.task}:3"])
        raw[f"{self.task}:2"][0]["thought"] = "changed"
        kept, _, cov = select_variants(raw, list(base.values())[0], [target], enforce=True, joint=cache)
        self.assertFalse(kept)
        self.assertTrue(cov[self.task]["pending_joint"])

    def test_recovery_requires_specific_evidence_and_adjacent_pair(self):
        from rsi_joint import parse_joint
        from rsi_quality import select_variants
        target = dict(self.rnd.row["targets"][0], recovery=True, recovery_count=1, recovery_skill="wrong tab then back")
        clean, slip = self.trajectory(1), self.trajectory(2)
        eid = slip[0]["episode_id"]
        raw = {clean[0]["episode_id"]: clean, eid: self.r.apply_review(eid, slip, {"mistakes": [0]})}
        kept, dropped, cov = select_variants(raw, [], [target], enforce=True, joint={}, reviewer=self.mock_joint)
        self.assertFalse(kept)
        self.assertIn("does not address", dropped[eid])
        self.assertEqual(cov[self.task]["missing"], {"recovery": 1, "clean": 0})
        items = [{"id": k, **v} for k, v in self.mock_joint(target, {}, raw)["episodes"].items()]
        items[1]["recovery"] = {"mistake": 0, "correction": 2, "symptom": "wrong tab", "repair": "back", "recovery_template": "wrong-tab"}
        with self.assertRaises(ValueError):
            parse_joint(json.dumps({"episodes": items}), target, {}, raw)
        items[1]["recovery"]["correction"] = 1
        parsed = parse_joint(json.dumps({"episodes": items}), target, {}, raw)
        self.assertEqual(parsed[eid]["recovery"]["symptom"], "wrong tab")

    def test_recovery_can_share_the_skill_but_does_not_fake_a_new_entry(self):
        from rsi_quality import select_variants
        target = dict(self.rnd.row["targets"][0], recovery=True, recovery_count=1, recovery_skill="wrong tab then back")
        raw = {f"{self.task}:1": self.trajectory(1), f"{self.task}:2": self.trajectory(2)}
        slip = f"{self.task}:2"
        raw[slip] = self.r.apply_review(slip, raw[slip], {"mistakes": [0]})
        def reviewer(t, old, new):
            report = self.mock_joint(t, old, new)
            for eid, entry in report["episodes"].items():
                entry["entry_variant"] = "grid" if eid.endswith(":3") else "list"
            report["episodes"][slip]["recovery"] = {"recovery_template": "wrong-tab"}
            return report
        def choose(enforce):
            return select_variants(raw, [], [target], enforce=enforce, joint={}, reviewer=reviewer)
        kept, _, coverage = choose(False)
        self.assertEqual(len(kept), 2)
        self.assertEqual(coverage[self.task]["variants"], 1)
        self.assertEqual(coverage[self.task]["missing"], {"clean": 1, "recovery": 0})
        self.assertFalse(choose(True)[0])
        raw[f"{self.task}:3"] = self.trajectory(3, 650)
        self.assertEqual(set(choose(True)[0]), {slip, f"{self.task}:3"})

    def test_replay_ancestry_not_recursive_sample_and_budget_whole_episodes(self):
        from rsi_replay import load_pool, CONFIG
        root = self.rnd.work
        def episode(seed):
            raw = self.trajectory(seed)
            _, rows, _ = self.r.build({raw[0]["episode_id"]: raw}, 8, False)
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

    def test_stage_versions_and_spot_checks_are_bound_to_current_candidates(self):
        from alvarezgui.rsi import STAGE_VERSIONS, compatible_stage, spot_check_error
        self.assertTrue(compatible_stage({"policy": "teacher-data-policy-v7"}, "gate2"))
        self.assertFalse(compatible_stage({"policy": "teacher-data-policy-v7"}, "joint"))
        report = {"stage_versions": dict(STAGE_VERSIONS, assemble=-1),
                  "joint": {"T": {"fingerprint": "abc"}}, "proposed": {"T:1": {}, "T:2": {"recovery": True, "fallback": True}}}
        self.assertTrue(compatible_stage(report, "joint"))
        self.assertFalse(compatible_stage(report, "assemble"))
        self.assertIsNotNone(spot_check_error(report))
        report["spot_checks"] = {"T:1": "abc", "T:2": "stale"}
        self.assertIn("恢复", spot_check_error(report))
        report["spot_checks"]["T:2"] = "abc"
        self.assertIsNone(spot_check_error(report))

    def test_second_mistake_changes_seed_and_lane_is_explicit(self):
        self.rnd.row["targets"][0].update(recovery=True, recovery_count=1, recovery_skill="wrong tab then back")
        self.rnd.seeds_for = lambda *args: [1, 2, 3]
        with patch.object(self.rnd, "bench", side_effect=[{"end": "too_many_mistakes"}, {"solved": True},
                                                         {"solved": True}]) as bench:
            self.rnd.record()
        self.assertEqual([c.args[1] for c in bench.call_args_list], [1, 2, 3])
        self.assertIn("clean", bench.call_args_list[1].args[-1])
        self.assertIn("wrong tab then back", bench.call_args_list[2].args[-1])
        self.assertEqual(self.rnd.row["recording"][self.task]["seed_lane"], {"2": "clean", "3": "recovery"})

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
            return {"episode_id": f"{self.task}:{seed}", "conversations": [{"content": json.dumps({
                "type": "text", "text": "privateTitle", "thought": thought})}]}
        rnd.replay_pool().episodes.update({f"{self.task}:8": [step(8, "success method")],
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

    def test_automatic_replacement_stops_at_cap_or_new_route(self):
        state = {"solved": [1, 2], "failed_seeds": []}
        self.rnd.row["recording"][self.task] = state
        def solved():
            return {f"{self.task}:{i}": self.trajectory(i) for i in state["solved"]}
        def refill(counts):
            self.assertEqual(counts[self.task], 1)
            state["solved"].append(len(state["solved"]) + 1)
        self.rnd.solved_episodes, self.rnd.record = solved, refill
        with patch.object(self.rnd, "review_one", return_value={"verdict": "keep"}) as review:
            self.rnd.review(refill=True)
            self.assertEqual(review.call_count, 5)
            self.assertEqual(len(state["solved"]), 5)
            self.assertEqual(state["coverage"]["need"], 1)
            self.assertFalse(self.rnd.episodes()[0])
            self.rnd.review(refill=True)
            self.assertEqual(review.call_count, 5)

    def test_build_after_spot_check_recomputes_coverage_and_writes_qc(self):
        from unittest.mock import MagicMock
        rnd = self.rnd
        rnd.connection = MagicMock()
        rnd.row["base_version"] = "base"
        rnd.row["recording"][self.task] = {"solved": [1, 2, 3], "failed_seeds": [],
                                           "seed_teacher": {"1": self.r.PRIMARY, "2": self.r.PRIMARY, "3": self.r.FALLBACK}}
        raw = {rows[0]["episode_id"]: rows for rows in (self.trajectory(1), self.trajectory(2), self.trajectory(3, 700))}
        rnd.solved_episodes = lambda: raw
        with patch.object(rnd, "review_one", return_value={"verdict": "keep"}):
            rnd.review()
        path = rnd.work / "gate2.json"
        report = json.loads(path.read_text())
        report["episodes"][f"{self.task}:1"]["human"] = "reject"
        path.write_text(json.dumps(report))
        with self.assertRaisesRegex(SystemExit, "stale joint"):
            rnd.episodes()
        rnd.review()
        with self.assertRaisesRegex(SystemExit, "抽查"):
            rnd.build()
        report = json.loads(path.read_text())
        report["spot_checks"] = {f"{self.task}:2": report["joint"][self.task]["fingerprint"]}
        path.write_text(json.dumps(report))
        with patch.object(self.r, "DATA", rnd.work / "data"), patch.object(self.r, "CFS", rnd.work / "cfs"), \
                patch.object(self.r.subprocess, "run"):
            rnd.build()
            folder = self.r.CFS / rnd.row["dataset_version"]
            qc = json.loads((folder / "qc.json").read_text())
            rows = [json.loads(line) for line in (folder / "train.jsonl").read_text().splitlines()]
        self.assertEqual(qc["dropped"][0]["human"], "reject")
        self.assertEqual({e["seed"] for e in qc["added"]}, {2, 3})
        self.assertEqual({r["source"] for r in rows}, {"gpt-teacher", "opus-teacher"})
        self.assertEqual(len(rows), 4 * self.r.REPEAT)

    def test_cross_review_runs_through_parser_and_preserves_reject(self):
        import teacher_bench
        rows = self.trajectory(1)
        self.rnd.row["recording"][self.task] = {"seed_teacher": {"1": self.r.PRIMARY}}
        reply = {"content": [{"type": "text", "text": '{"verdict":"reject","mistakes":[0]}'}]}
        with patch.object(teacher_bench, "_post", return_value=reply) as post:
            review = self.rnd.review_one(rows[0]["episode_id"], rows, {})
        self.assertEqual(review["verdict"], "reject")
        self.assertEqual(post.call_count, 1)
        self.assertEqual(review["reviewer"], self.r.FALLBACK)

    def test_recovery_is_history_only(self):
        rows = self.trajectory(1)
        eid = rows[0]["episode_id"]
        edited = self.r.apply_review(eid, rows, {"mistakes": [0]})
        _, out, _ = self.r.build({eid: edited}, 8, False)
        self.assertEqual([r["step_id"] for r in out], [1])
        self.assertEqual(out[0]["history"][0]["type"], "tap")
