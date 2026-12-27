"""The automatic evaluation must not inherit SFT's unused rollout step cap.

v16's auto-eval ran every trial with max_steps=3 (the SFT config default) and reported 13/95 tasks
against a 50-step baseline, which read as a model regression. The eval cap is now explicit per algorithm.
"""
import unittest

from alvarezgui.training_agent import SFT_EVAL_MAX_STEPS, TrainingAgent


def request(algorithm: str, max_steps: int) -> dict:
    run = {
        "run_id": "run_test", "algorithm": algorithm, "runtime_backend": "firecracker",
        "config": {
            "eval_trials": 4, "max_steps": max_steps,
            "eval_tasks": [{"task_type": "android_world", "app_image": "android_world:ExpenseDeleteSingle:1000000"}],
        },
    }
    return TrainingAgent.evaluation_request(None, run, "run_test-final")


class EvaluationStepsTest(unittest.TestCase):
    def test_sft_uses_the_formal_eval_length_not_its_rollout_default(self) -> None:
        self.assertEqual(request("sft", 3)["max_steps"], SFT_EVAL_MAX_STEPS)

    def test_online_algorithms_keep_their_rollout_length(self) -> None:
        for algorithm in ("grpo", "dapo", "dr_grpo", "gigpo"):
            self.assertEqual(request(algorithm, 30)["max_steps"], 30, algorithm)

    def test_no_eval_tasks_means_no_request(self) -> None:
        run = {"run_id": "r", "algorithm": "sft", "config": {"eval_trials": 4, "max_steps": 3, "eval_tasks": []}}
        self.assertIsNone(TrainingAgent.evaluation_request(None, run, "v"))

    def test_eval_baseline_runs_both_models_in_one_request(self) -> None:
        run = {"run_id": "r", "algorithm": "sft", "config": {
            "eval_trials": 4, "max_steps": 3, "eval_tasks": [{"app_image": "android_world:AudioRecorderRecordAudio"}],
            "eval_baseline": "sft-v16-cont-final-merged"}}
        self.assertEqual(TrainingAgent.evaluation_request(None, run, "v")["model_versions"],
                         ["sft-v16-cont-final-merged", "v"])
        run["config"].update(seed=42, eval_seed=None)
        self.assertEqual(TrainingAgent.evaluation_request(None, run, "v")["seed"], 42)
        run["config"]["eval_seed"] = 0
        self.assertEqual(TrainingAgent.evaluation_request(None, run, "v")["seed"], 0)

    def test_official_step_budget_is_passed_to_the_evaluation(self) -> None:
        run = {"run_id": "r", "algorithm": "sft", "config": {
            "eval_trials": 4, "max_steps": 3, "eval_tasks": [{"app_image": "android_world:AudioRecorderRecordAudio"}],
            "eval_step_budget": "official"}}
        self.assertEqual(TrainingAgent.evaluation_request(None, run, "v")["step_budget"], "official")

    def test_home_open_app_applies_to_both_versions_and_only_android_world(self) -> None:
        from alvarezgui.console_store import EvaluationRequest
        from alvarezgui.registry import TrainingConfig

        self.assertNotIn('home_open_app_versions', request('sft', 3))
        cfg = TrainingConfig(eval_set='android_world-eval', eval_home_open_app=True, eval_baseline='v4')
        run = dict(run_id='test', algorithm='sft', config=cfg.model_dump(mode='json'))
        body = TrainingAgent.evaluation_request(None, run, 'v41')
        self.assertEqual(EvaluationRequest(**body).home_open_app_versions, ['v4', 'v41'])
        with self.assertRaisesRegex(ValueError, 'AndroidWorld'):
            TrainingConfig(eval_home_open_app=True, eval_tasks=[dict(task_type='shopping', app_image='android-shop-v1')])

    def test_fixed_step_budget_leaves_the_request_unchanged(self) -> None:
        # Older runs replay their auto-eval with the same fingerprint, so "fixed" adds no field.
        self.assertNotIn("step_budget", request("sft", 3))

    def test_without_a_baseline_only_the_trained_model_runs(self) -> None:
        run = {"run_id": "r", "algorithm": "sft", "config": {
            "eval_trials": 4, "max_steps": 3, "eval_tasks": [{"app_image": "android_world:AudioRecorderRecordAudio"}]}}
        self.assertEqual(TrainingAgent.evaluation_request(None, run, "v")["model_versions"], ["v"])


if __name__ == "__main__":
    unittest.main()
