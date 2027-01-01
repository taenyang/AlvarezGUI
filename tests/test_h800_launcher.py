import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock
from urllib.error import HTTPError

from alvarezgui.h800_launcher import (
    MAX_CONTAINER_RESTARTS,
    WORKER_PROBES,
    H800Launcher,
    _read_complete_lines,
    cfs_checkpoint,
    cfs_staged_copy,
    deployment_manifest,
    tensor_parallel_size,
    to_cfs,
)

# One card, as the real template asks for it; multi-card pods scale these three proportionally.
GPU_RESOURCES = {"baidu.com/gpu_core_best_effort": "100", "baidu.com/gpu_count_best_effort": "1",
                 "baidu.com/gpu_memory_best_effort": "812", "bars.baidu.com/fuse": "1"}
TEMPLATE = {
    "apiVersion": "apps/v1", "kind": "Deployment",
    "metadata": {"name": "template", "namespace": "ns", "uid": "x",
                 "labels": {"gpu-be-label": "template", "manager": "m", "volcano.sh/queue-name": "q"},
                 "annotations": {"volcano.sh/queue-name": "q", "kubectl.kubernetes.io/last-applied-configuration": "{}"}},
    "spec": {"replicas": 0, "selector": {"matchLabels": {"gpu-be-label": "template"}},
             "template": {"metadata": {"labels": {"gpu-be-label": "template"}},
                          "spec": {"containers": [{"name": "c", "command": ["sleep", "infinity"],
                                                   "resources": {"limits": dict(GPU_RESOURCES),
                                                                 "requests": dict(GPU_RESOURCES)}}]}}},
    "status": {"replicas": 0},
}


class FakeLauncher(H800Launcher):
    """Records kubectl calls; ``command`` (rsync) reads /home paths from a local stand-in directory."""

    def __init__(self, root: Path, serving: Path, cp: MagicMock) -> None:
        agent = MagicMock()
        agent.cp = cp
        agent.register.return_value = "run_abc-final"
        super().__init__(agent, kubectl=["kubectl"], template="template", root=root)
        self.serving, self.deployments = serving, {}
        self.deleted_pods: list[str] = []
        self.containers: dict[str, tuple[str, ...]] = {}

    def docker(self, *args: str) -> subprocess.CompletedProcess[str]:  # type: ignore[override]
        if args[0] == "run":
            self.containers[args[args.index("--name") + 1]] = args
            return subprocess.CompletedProcess(args, 0, "", "")
        if args[0] == "rm":
            self.containers.pop(args[-1], None)
            return subprocess.CompletedProcess(args, 0, "", "")
        running = args[-1] in self.containers
        return subprocess.CompletedProcess(args, 0 if running else 1, "true\n" if running else "", "")

    def kube(self, *args: str, stdin: str | None = None) -> str:
        if args[0] == "get" and args[1] == "deployment" and args[2] == "template":
            return json.dumps(TEMPLATE)
        if args[0] == "apply":
            manifest = json.loads(stdin)
            self.deployments[manifest["metadata"]["name"]] = manifest
            return ""
        if args[0] == "delete" and args[1] == "pods":
            self.deleted_pods.append(args[3])
            return ""
        if args[0] == "delete" and args[2] != "-l":  # By name.
            self.deployments.pop(args[2], None)
            return ""
        if args[0] == "delete":
            run_id = args[3].split("=", 1)[1]
            self.deployments = {name: m for name, m in self.deployments.items()
                                if m["metadata"]["labels"]["alvarez-run"] != run_id}
            return ""
        if args[0] == "get" and args[1] == "pods":
            key, value = args[3].split("=", 1)
            return json.dumps({"items": [
                {"metadata": {}, "status": {"phase": "Running", "podIP": "10.0.0.5"}}
                for m in self.deployments.values() if m["spec"]["template"]["metadata"]["labels"][key] == value]})
        if args[0] == "get" and args[2] != "-l":  # By name.
            return f"deployment/{args[2]}\n" if args[2] in self.deployments else ""
        if args[0] == "get":
            run_id = args[3].split("=", 1)[1]
            return "".join(f"deployment/{name}\n" for name, m in self.deployments.items()
                           if m["metadata"]["labels"]["alvarez-run"] == run_id)
        raise AssertionError(args)

    def local(self, path: str) -> Path:
        return self.serving / path.lstrip("/")

    def command(self, args: list[str], stdin: str | None = None) -> str:
        assert args[0] == "rsync", args
        source, target = args[-2], args[-1]
        if source.startswith("/home/"):
            source = str(self.local(source))
        names = stdin.split() if stdin else [str(p.relative_to(source)) for p in Path(source).rglob("*") if p.is_file()]
        for name in names:
            if name == ".alvarez-synced":
                continue
            Path(target, name).parent.mkdir(parents=True, exist_ok=True)
            Path(target, name).write_bytes(Path(source, name).read_bytes())
        return ""


class H800LauncherTest(unittest.TestCase):
    def test_path_mapping_round_trips(self) -> None:
        root = Path("/cfs")
        self.assertEqual(to_cfs("/home/alvarez-models/M", root), Path("/cfs/alvarez-models/M"))
        self.assertEqual(to_cfs("/home/alvarez-datasets/d/a.png", root), Path("/cfs/alvarez-data/d/a.png"))
        self.assertEqual(to_cfs("/cfs/alvarez-models/M", root), Path("/cfs/alvarez-models/M"))
        with self.assertRaises(ValueError):
            to_cfs("/etc/passwd", root)

    def test_deployment_names_are_valid_for_readable_run_ids(self) -> None:
        import re
        hex_id = "run_705cf1b36f1b46c1a54324a527a12415"
        self.assertEqual(H800Launcher.deployment_name(hex_id, "round-3"), "alvarez-train-705cf1b36f1b-3")
        readable = [H800Launcher.deployment_name(f"run_dr_grpo_android-world-train_20261126-16532{i}") for i in range(2)]
        self.assertNotEqual(*readable)
        for name in readable:
            self.assertRegex(name, r"^alvarez-train-[0-9a-f]{12}$")
        self.assertTrue(re.fullmatch(r"[a-z0-9]([-a-z0-9]*[a-z0-9])?", readable[0]))

    def test_manifest_copies_template_under_new_name(self) -> None:
        manifest = deployment_manifest(TEMPLATE, "alvarez-train-abc", "run_abc", Path("/cfs/pod.sh"))
        self.assertEqual(manifest["metadata"], {
            "name": "alvarez-train-abc", "namespace": "ns",
            "labels": {"volcano.sh/queue-name": "q", "gpu-be-label": "alvarez-train-abc", "alvarez-run": "run_abc"},
            "annotations": {"volcano.sh/queue-name": "q"},
        })
        self.assertEqual(manifest["spec"]["replicas"], 1)
        self.assertEqual(manifest["spec"]["selector"], {"matchLabels": {"gpu-be-label": "alvarez-train-abc"}})
        self.assertEqual(manifest["spec"]["template"]["spec"]["containers"][0]["command"], ["/bin/bash", "/cfs/pod.sh"])
        self.assertNotIn("status", manifest)
        self.assertEqual(TEMPLATE["spec"]["replicas"], 0)

    def test_merge_pod_keeps_the_card_request(self) -> None:
        # The Be namespace's volcano webhook rejects pods without a card, so a merge pod must ask for one.
        manifest = deployment_manifest(TEMPLATE, "alvarez-merge-x", "alvarez-merge-x", Path("/cfs/pod.sh"))
        resources = manifest["spec"]["template"]["spec"]["containers"][0]["resources"]
        self.assertIn("baidu.com/gpu_count_best_effort", resources["limits"])
        self.assertEqual(resources["limits"]["baidu.com/gpu_count_best_effort"], "1")

    def test_partial_lines_wait_for_newline(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "log")
            path.write_bytes(b"one\ntw")
            self.assertEqual(_read_complete_lines(path, 0), (["one"], 4))
            path.write_bytes(b"one\ntwo\n")
            self.assertEqual(_read_complete_lines(path, 4), (["two"], 8))

    def test_relay_round_k3_from_complete_parity_events(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cp = MagicMock()
            launcher = FakeLauncher(root, root / 'gpu', cp)
            work = root / 'run_abc' / 'round-2'
            work.mkdir(parents=True)
            log = work / 'run.log'
            event = dict(event='rollout_parity', parity_tokens=123, parity_k3=.00123456)
            log.write_text(json.dumps(event))
            launcher.relay('run_abc', work)
            cp.call.assert_not_called()
            with log.open('a') as stream:
                stream.write('\n')
            launcher.relay('run_abc', work)
            launcher.relay('run_abc', work)
            with log.open('a') as stream:
                stream.write('{"event":"rollout_parity",bad}\n')
                for changes in [dict(parity_k3=None), dict(parity_k3=float('inf')), dict(parity_k3=-1),
                                dict(parity_tokens=0), dict(event='other')]:
                    stream.write(json.dumps({**event, **changes}) + '\n')
            launcher.relay('run_abc', work)
            self.assertEqual([c.args[2]['points'] for c in cp.call.call_args_list if c.args[1].endswith('/metrics')],
                             [[dict(name='rollout/k3', step=2, value=.00123456)]])
            zero = work.parent / 'round-0'
            zero.mkdir()
            (zero / 'run.log').write_text(json.dumps(dict(event, parity_k3=0.0)) + '\n')
            launcher.relay('run_abc', zero)
            cp.call.assert_any_call('POST', '/internal/v1/training/runs/run_abc/metrics',
                                    {'points': [dict(name='rollout/k3', step=0, value=0.0)]})

    def test_auto_evaluation_waits_for_the_merged_version_then_submits_once(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pending = root / "alvarez-runs/run_x/auto-eval.json"
            pending.parent.mkdir(parents=True)
            pending.write_text(json.dumps({"body": {"model_versions": ["m-final-merged"]},
                                           "idempotency_key": "run_x:auto-eval"}))
            cp = MagicMock()
            cp.call.side_effect = [HTTPError("http://cp", 404, "not registered yet", None, None),
                                   {"eval_id": "e1"}]
            launcher = FakeLauncher(root, root / "gpu", cp)
            launcher.tick_auto_evaluations()
            self.assertTrue(pending.exists())  # not registered yet: try again next tick
            launcher.tick_auto_evaluations()
            self.assertFalse(pending.exists())
            self.assertEqual(cp.call.call_args_list[-1].args[1], "/api/v1/evaluations")
            self.assertEqual(cp.call.call_args_list[-1].args[2]["model_versions"], ["m-final-merged"])

    def test_run_lifecycle_stage_relay_publish(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root, serving = Path(directory, "cfs"), Path(directory, "gpu")
            image = serving / "home/alvarez-datasets/d/images/0.png"
            image.parent.mkdir(parents=True)
            image.write_bytes(b"png")
            # The dataset file is on CFS; its image only in this host's /home copy, synced on staging.
            (root / "alvarez-data/d").mkdir(parents=True)
            (root / "alvarez-data/d/train.jsonl").write_text(json.dumps({"image": "/home/alvarez-datasets/d/images/0.png"}) + "\n")
            model = root / "alvarez-models/M"
            model.mkdir(parents=True)
            (model / "config.json").write_text("{}")
            (model / "model.safetensors").write_bytes(b"")
            cp = MagicMock()
            claims = iter([{"run": {"run_id": "run_abc", "algorithm": "sft", "base_model": "base",
                                    "config": {"checkpoint_every": 2},
                                    "base_model_checkpoint_uri": "file:///home/alvarez-models/M",
                                    "dataset_source": "file:///home/alvarez-datasets/d/train.jsonl"}}])
            cp.call.side_effect = lambda method, path, *a, **k: (
                next(claims, {"run": None}) if path.startswith("/internal/v1/training/claim")
                else [] if path == "/internal/v1/evaluations/h800"
                else {"status": "RUNNING"} if method == "GET" else {})
            launcher = FakeLauncher(root, serving, cp)
            launcher.tick()

            run_dir = root / "alvarez-runs/run_abc"
            self.assertEqual(list(launcher.deployments), ["alvarez-train-abc"])
            spec = json.loads((run_dir / "spec.json").read_text())
            self.assertEqual(spec["base_model"], str(root / "alvarez-models/M"))
            self.assertEqual(spec["save_every"], 2)
            row = json.loads((run_dir / "train.jsonl").read_text())
            self.assertEqual(Path(row["image"]).read_bytes(), b"png")
            self.assertTrue((run_dir / "src/alvarezgui/h800_launcher.py").is_file())
            self.assertIn(str(run_dir), (run_dir / "pod.sh").read_text())

            # A lost deployment is recreated; training resumes from CFS state.
            launcher.deployments.clear()
            launcher.tick()
            self.assertEqual(list(launcher.deployments), ["alvarez-train-abc"])

            (run_dir / "metrics.jsonl").write_text(json.dumps([{"name": "train/loss", "step": 1, "value": 0.5}]) + "\n")
            (run_dir / "run.log").write_text("step 1\n[transformers] Kwargs passed to `processor.__call__`\n")
            output = Path(spec["output_dir"])
            output.mkdir(parents=True)
            (output / "adapter_model.safetensors").write_bytes(b"weights")
            (output / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": str(root / "alvarez-models/M")}))
            (output / "metrics.json").write_text(json.dumps({"loss": 0.1}))
            (run_dir / "resume").mkdir()
            (output.parent / "epoch-2").mkdir()
            (output.parent / "epoch-2/adapter_model.safetensors").write_bytes(b"epoch-2")
            (run_dir / "COMPLETE").write_text("{}")
            launcher.tick()
            launcher.agent.register_epochs.assert_called_once_with(json.loads((run_dir / "run.json").read_text()),
                                                                   output.parent)
            launcher.agent.publish.assert_called_once()

            self.assertEqual(launcher.deployments, {})
            # Registered where it was trained: the CFS path, with no copy anywhere else.
            self.assertEqual(launcher.agent.register.call_args.args[1:], (output, {"loss": 0.1}, "final"))
            uri = output.as_uri()
            launcher.agent.finish.assert_called_once()
            self.assertEqual(launcher.agent.finish.call_args.args[:2], ("run_abc", True))
            self.assertEqual(launcher.agent.finish.call_args.args[3], uri)
            self.assertFalse((serving / "home/alvarez-checkpoints").exists())
            self.assertTrue((run_dir / "DONE").exists())
            self.assertFalse((run_dir / "resume").exists())
            posted = {call.args[1]: call.args[2] for call in cp.call.call_args_list if len(call.args) > 2}
            self.assertEqual(posted["/internal/v1/training/runs/run_abc/metrics"]["points"][0]["value"], 0.5)
            self.assertEqual(posted["/internal/v1/training/runs/run_abc/logs"], {"lines": ["step 1"]})
            self.assertEqual(cfs_checkpoint(uri, root), root / "alvarez-checkpoints/run_abc/final")
            # Versions registered before CFS-only serving name the old 4090 path.
            self.assertEqual(cfs_checkpoint("file:///home/alvarez-checkpoints/run_abc/final", root),
                             root / "alvarez-checkpoints/run_abc/final")
            self.assertEqual(cfs_checkpoint((root / "alvarez-checkpoints/merged/m-merged").as_uri(), root),
                             root / "alvarez-checkpoints/merged/m-merged")
            self.assertEqual(cfs_checkpoint("file:///home/alvarez-checkpoints/run_abc/round-1", root),
                             root / "alvarez-checkpoints/run_abc/round-1")
            self.assertEqual(cfs_checkpoint("file:///home/alvarez-checkpoints/run_abc/epoch-2", root),
                             root / "alvarez-checkpoints/run_abc/epoch-2")
            self.assertIsNone(cfs_checkpoint("file:///home/alvarez-checkpoints/run_abc/epoch-x", root))
            self.assertIsNone(cfs_checkpoint("file:///home/alvarez-checkpoints/other/final", root))

    def test_online_grpo_trains_each_round_on_h800_and_samples_with_published_policy(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root, serving = Path(directory, "cfs"), Path(directory, "gpu")
            model = root / "alvarez-models/M"
            model.mkdir(parents=True)
            (model / "config.json").write_text("{}")
            (model / "model.safetensors").write_bytes(b"")
            run = {"run_id": "run_abc", "algorithm": "grpo", "base_model": "base", "dataset_version": None,
                   "base_model_checkpoint_uri": "file:///home/alvarez-models/M",
                   "config": {"rounds": 3, "temperature": 0.7, "tasks": [{"task_type": "shopping", "app_image": "android-shop-v1"}]}}
            claims, calls = iter([{"run": run}]), []

            def call(method, path, body=None, *args, **kwargs):
                calls.append((method, path, body))
                return (next(claims, {"run": None}) if path.startswith("/internal/v1/training/claim")
                        else [] if path == "/internal/v1/evaluations/h800"
                        else {"status": "RUNNING"} if method == "GET" else {})

            cp = MagicMock()
            cp.call.side_effect = call
            launcher = FakeLauncher(root, serving, cp)
            agent = launcher.agent
            agent.register.side_effect = lambda run, output, metrics, suffix: f"abc-{suffix}"
            variance = {0: True, 1: False, 2: True}  # Round 1 has no reward variance and is skipped.
            agent.finished_rollouts.side_effect = lambda run, number: [
                {"outcome": "success" if variance[number] else "max_steps", "group_id": "g", "reward_total": 1.0,
                 "steps": 1, "episode_id": "e"}]
            agent.rows.side_effect = lambda run, number, rollouts, **_: [{"id": number}] if variance[number] else []
            run_dir = root / "alvarez-runs/run_abc"

            def finish_pod(number: int) -> None:
                work = run_dir / f"round-{number}"
                spec = json.loads((work / "spec.json").read_text())
                output = Path(spec["output_dir"])
                output.mkdir(parents=True)
                (output / "model.safetensors").write_bytes(f"round-{number}".encode())
                (output / "metrics.json").write_text(json.dumps({"loss": 0.1, "step_count": 5}))
                (work / "COMPLETE").write_text("{}")

            launcher.healthy = MagicMock(return_value=True)
            endpoints = lambda: [body for method, path, body in calls if path == "/internal/v1/training/runs/run_abc/model-endpoint"]

            def serve_round(number: int, policy: str) -> None:
                """Start the round's H800 rollout service, let it answer, then sample with it."""
                launcher.tick()
                serve = run_dir / f"round-{number}/serve"
                self.assertEqual(json.loads((serve / "spec.json").read_text())["models"],
                                 {policy: str(launcher.root / ("alvarez-models/M" if number == 0 else "alvarez-checkpoints/run_abc/round-0"))})
                self.assertEqual(list(launcher.deployments), [f"alvarez-roll-abc-{number}"])
                self.assertIn("h800_launcher serve-pod", (serve / "pod.sh").read_text())
                agent.request_rollouts.reset_mock()
                launcher.tick()  # Pod not listening yet: nothing is sampled.
                agent.request_rollouts.assert_not_called()
                self.assertEqual(endpoints()[-1], {"endpoint": None, "token": None})
                (serve / "ready.json").write_text(json.dumps({"port": 4321}))
                launcher.tick()
                token = (serve / "token").read_text()
                self.assertEqual(endpoints()[-1], {"endpoint": "http://10.0.0.5:4321", "token": token})
                self.assertEqual(agent.request_rollouts.call_args.args[1:], (number, policy))

            launcher.tick()  # Claim and stage.
            # Runs staged before resident pods keep the per-round pods they were started with.
            state_path = run_dir / "online.json"
            state_path.write_text(json.dumps({**json.loads(state_path.read_text()), "resident": False}))
            serve_round(0, "base")
            launcher.tick()  # Rollouts done: stop the rollout service, stage round 0 training pod.
            self.assertEqual(endpoints()[-1], {"endpoint": None, "token": None})
            spec = json.loads((run_dir / "round-0/spec.json").read_text())
            self.assertEqual((spec["base_model"], spec["step_offset"]), (str(root / "alvarez-models/M"), 0))
            self.assertEqual(spec["policy_round"], 0)
            self.assertEqual(spec["sampling_temperature"], 0.7)
            self.assertEqual(spec["rollout_backend"], "hf")
            self.assertEqual(list(launcher.deployments), ["alvarez-train-abc-0"])
            self.assertIn(str(run_dir / "src"), (run_dir / "round-0/pod.sh").read_text())
            finish_pod(0)
            launcher.tick()  # Register round 0 and, in the same tick, start round 1's service.
            self.assertEqual(list(launcher.deployments), ["alvarez-roll-abc-1"])
            serve_round(1, "abc-r0")  # Round 1 sampled with the round-0 policy...
            launcher.tick()  # ...and skipped; round 2's service starts in the same tick.
            self.assertEqual(list(launcher.deployments), ["alvarez-roll-abc-2"])
            self.assertEqual(agent.metrics.call_args.args[:2], ('run_abc', 1))
            self.assertEqual(agent.metrics.call_args.args[2]['sampling/train_rows'], 0)
            self.assertEqual(agent.metrics.call_args.args[2]['sampling/slots'], 1)
            self.assertEqual(json.loads((run_dir / 'round-0/rollout-summary.json').read_text())['sampling/train_rows'], 1)
            serve_round(2, "abc-r0")
            (run_dir / "round-2/REQUESTED").write_text("abc-r0")  # Resume a pre-backend round.
            launcher.tick()
            spec = json.loads((run_dir / "round-2/spec.json").read_text())
            self.assertIsNone(spec["rollout_backend"])
            self.assertEqual(spec["policy_round"], 2)
            self.assertEqual((spec["base_model"], spec["step_offset"]),
                             (str(root / "alvarez-checkpoints/run_abc/round-0"), 5))
            self.assertEqual(list(launcher.deployments), ["alvarez-train-abc-2"])
            finish_pod(2)
            launcher.tick()  # Round 2 registered and, with all rounds done, the run succeeds in the same tick.
            self.assertEqual(agent.finish.call_args.args[:2], ("run_abc", True))
            self.assertEqual(agent.finish.call_args.args[2]["model_version"], "abc-r2")
            self.assertEqual(agent.finish.call_args.args[3], (root / "alvarez-checkpoints/run_abc/round-2").as_uri())
            agent.publish.assert_called_once_with(run | {"run_id": "run_abc"}, "abc-r2")
            self.assertTrue((run_dir / "DONE").exists())

    def test_online_retention_waits_for_policy_swap_and_runs_once(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            launcher = FakeLauncher(root, root, MagicMock())
            run = {'run_id': 'run_abc', 'algorithm': 'dr_grpo', 'base_model': 'base',
                   'config': {'rounds': 20, 'checkpoint_every': 5}}
            run_dir = root / 'alvarez-runs/run_abc'
            work = run_dir / 'round-17'
            output = root / 'alvarez-checkpoints/run_abc/round-17'
            work.mkdir(parents=True)
            output.mkdir(parents=True)
            (work / 'spec.json').write_text(json.dumps({'output_dir': str(output)}))
            (work / 'rollout-summary.json').write_text('{}')
            (output / 'metrics.json').write_text('{"step_count": 8}')
            launcher.save_online_state(run_dir, {'round': 17, 'step_offset': 10, 'resident': True})
            launcher.trained_resident = MagicMock(return_value=True)
            launcher.agent.register.return_value = 'run_abc-r17'
            launcher.rollout_service_ready = MagicMock(side_effect=[False, True, True])
            launcher.agent.finished_rollouts.return_value = None
            self.assertTrue(launcher.advance_online(run, run_dir))
            state = json.loads((run_dir / 'online.json').read_text())
            self.assertEqual((state['round'], state['policy_path'], state['step_offset']), (18, str(output), 18))
            self.assertFalse(launcher.advance_online(run, run_dir))  # Still serving r16.
            launcher.agent.prune_checkpoints.assert_not_called()
            self.assertFalse(launcher.advance_online(run, run_dir))  # Swapped, queue rollouts.
            self.assertFalse(launcher.advance_online(run, run_dir))  # Polling must not repeat cleanup.
            launcher.agent.prune_checkpoints.assert_called_once_with(run, 'run_abc-r17', online_uri=output.as_uri())

    def test_resident_online_run_keeps_one_worker_and_one_rollout_service(self) -> None:
        """One worker and one sglang service for the whole run, weights swapped
        per round, endpoint published only for the round's own policy."""
        with tempfile.TemporaryDirectory() as directory:
            root, serving = Path(directory, "cfs"), Path(directory, "gpu")
            model = root / "alvarez-models/M"
            model.mkdir(parents=True)
            (model / "config.json").write_text(json.dumps({"model_type": "minicpmv4_7"}))
            (model / "model.safetensors").write_bytes(b"")
            run = {"run_id": "run_abc", "algorithm": "grpo", "base_model": "base", "dataset_version": None,
                   "base_model_checkpoint_uri": "file:///home/alvarez-models/M",
                   "config": {"rounds": 2, "temperature": 1.0, "tasks": [{"task_type": "shopping", "app_image": "android-shop-v1"}]}}
            claims, calls = iter([{"run": run}]), []

            def call(method, path, body=None, *args, **kwargs):
                calls.append((method, path, body))
                return (next(claims, {"run": None}) if path.startswith("/internal/v1/training/claim")
                        else [] if path == "/internal/v1/evaluations/h800"
                        else {"status": "RUNNING"} if method == "GET" else {})

            cp = MagicMock()
            cp.call.side_effect = call
            launcher = FakeLauncher(root, serving, cp)
            launcher.healthy = MagicMock(return_value=True)
            agent = launcher.agent
            agent.register.side_effect = lambda run, output, metrics, suffix: f"run_abc-{suffix}"
            agent.finished_rollouts.side_effect = lambda run, number: [
                {"outcome": "success", "group_id": "g", "reward_total": 1.0, "steps": 1, "episode_id": "e"}]
            agent.rows.side_effect = lambda run, number, rollouts, **_: [{"id": number}]
            run_dir = root / "alvarez-runs/run_abc"
            serve = run_dir / "serve"
            endpoints = lambda: [body for method, path, body in calls
                                 if path == "/internal/v1/training/runs/run_abc/model-endpoint"]

            def swapped(version: str, path: Path) -> None:
                """What the adapter does on next.json: serve ``version`` and say so in current.json."""
                self.assertEqual(json.loads((serve / "next.json").read_text()), {"version": version, "path": str(path)})
                (serve / "current.json").write_text(json.dumps({"version": version, "path": str(path)}))

            def finish_round(number: int, merged: bool) -> Path:
                spec = json.loads((run_dir / f"round-{number}/spec.json").read_text())
                output = Path(spec["output_dir"])
                output.mkdir(parents=True)
                (output / "adapter_config.json").write_text("{}")
                (output / "metrics.json").write_text(json.dumps({"loss": 0.1, "step_count": 5}))
                if merged:  # The worker's merge for the next round's sglang rollouts.
                    copy = Path(str(output) + "-merged")
                    copy.mkdir()
                    (copy / "config.json").write_text(json.dumps({"model_type": "minicpmv4_7"}))
                    (copy / "model.safetensors").write_bytes(b"")
                (run_dir / f"round-{number}/COMPLETE").write_text("{}")
                return output

            launcher.tick()  # Claim and stage.
            self.assertTrue(json.loads((run_dir / "online.json").read_text())["resident"])
            launcher.tick()  # The resident rollout service for round 0, plus the worker loading in parallel.
            self.assertEqual(set(launcher.deployments), {"alvarez-roll-abc", "alvarez-train-abc-w"})
            container = launcher.deployments["alvarez-roll-abc"]["spec"]["template"]["spec"]["containers"][0]
            self.assertIn("livenessProbe", container)
            self.assertIn(str(serve / "ready.json"), container["livenessProbe"]["exec"]["command"][2])
            self.assertTrue(json.loads((serve / "spec.json").read_text())["resident"])
            # The pod reserves the same fraction the card count was sized against; a smaller default
            # here would hand a two-card pod 40 GB per card instead of the 44 it was planned for.
            self.assertEqual(json.loads((serve / "spec.json").read_text())["sglang_memory"], 0.8)
            self.assertIn("export TMPDIR=/tmp/sglang", (serve / "pod.sh").read_text())
            (serve / "FAILED").write_text("sglang exited with status -9; see sglang.log\n")
            launcher.tick()  # A dead rollout pod is replaced, not a terminal run failure.
            self.assertFalse((serve / "FAILED").exists())
            self.assertEqual(launcher.deleted_pods, ["gpu-be-label=alvarez-roll-abc"])
            agent.finish.assert_not_called()
            base = root / "alvarez-models/M"
            (serve / "ready.json").write_text(json.dumps({"port": 4321}))
            launcher.tick()  # Answering, but not yet on round 0's policy: nothing is published or sampled.
            agent.request_rollouts.assert_not_called()
            self.assertEqual(endpoints()[-1], {"endpoint": None, "token": None})
            swapped("base", base)
            launcher.tick()
            self.assertEqual(endpoints()[-1]["endpoint"], "http://10.0.0.5:4321")
            self.assertEqual(agent.request_rollouts.call_args.args[1:], (0, "base"))
            launcher.tick()  # Rollouts done: withdraw (the service stays), queue round 0 for the worker.
            self.assertEqual(endpoints()[-1], {"endpoint": None, "token": None})
            self.assertEqual(set(launcher.deployments), {"alvarez-roll-abc", "alvarez-train-abc-w"})
            launcher.tick()  # Still one worker and one rollout service.
            self.assertEqual(set(launcher.deployments), {"alvarez-roll-abc", "alvarez-train-abc-w"})
            worker = launcher.deployments["alvarez-train-abc-w"]["spec"]["template"]["spec"]["containers"][0]
            self.assertEqual(worker["livenessProbe"], WORKER_PROBES["livenessProbe"])
            self.assertIn("alvarezgui.train_worker", (run_dir / "worker.sh").read_text())
            del launcher.deployments["alvarez-train-abc-w"]
            launcher.tick()  # Lost worker: recreated.
            self.assertIn("alvarez-train-abc-w", launcher.deployments)
            output0 = finish_round(0, merged=True)
            launcher.tick()  # Round 0 done: registered at its CFS path, swap to its merge.
            self.assertEqual(agent.register.call_args.args[1:4:2], (output0, "r0"))
            launcher.tick()  # Not yet swapped: nothing published.
            merged0 = Path(str(output0) + "-merged")
            swapped("run_abc-r0", merged0)
            launcher.tick()
            self.assertEqual(agent.request_rollouts.call_args.args[1:], (1, "run_abc-r0"))
            self.assertEqual(set(launcher.deployments), {"alvarez-roll-abc", "alvarez-train-abc-w"})
            self.assertTrue(merged0.is_dir())  # In use by the service.
            launcher.tick()  # Round 1 rollouts done.
            for number in (0, 1):
                spec = json.loads((run_dir / f"round-{number}/spec.json").read_text())
                self.assertEqual(spec["rollout_backend"], "sglang")
            finish_round(1, merged=False)  # The last round is not merged.
            launcher.tick()  # Register round 1; all rounds done: succeed and delete both deployments.
            self.assertEqual(agent.finish.call_args.args[:2], ("run_abc", True))
            self.assertEqual(agent.finish.call_args.args[2]["model_version"], "run_abc-r1")
            self.assertEqual(launcher.deployments, {})
            self.assertFalse(merged0.exists())  # The service's merged copies go with it.
            self.assertTrue(output0.exists())  # The checkpoint itself stays.

    def test_resident_training_failures_restart_without_a_retry_cap(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            launcher = FakeLauncher(Path(directory, "cfs"), Path(directory, "gpu"), MagicMock())
            launcher.fail = MagicMock()
            work = Path(directory, "round-3")
            work.mkdir()
            for attempt in range(MAX_CONTAINER_RESTARTS + 3):
                (work / "FAILED").write_text(f"trainer killed, attempt {attempt}\n")
                self.assertFalse(launcher.trained_resident("run_abc", work.parent, work))
                self.assertFalse((work / "FAILED").exists())
            launcher.fail.assert_not_called()
            self.assertEqual(launcher.deleted_pods,
                             ["gpu-be-label=alvarez-train-abc-w"] * (MAX_CONTAINER_RESTARTS + 3))

    def test_external_sft_relays_and_publishes_without_touching_the_selected_cluster(self) -> None:
        for state in ('running', 'complete', 'failed', 'canceled', 'timeout'):
            with self.subTest(state=state), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                work = root / 'alvarez-runs/run_abc'
                work.mkdir(parents=True)
                run = dict(run_id=work.name, algorithm='sft', external_deployment=dict(cluster='other', uid='u'))
                (work / 'run.json').write_text(json.dumps(run))
                (work / 'metrics.jsonl').write_text('[{"step":1,"name":"train/loss","value":1}]\n')
                (work / 'run.log').write_text('first step\n')
                cp = MagicMock()
                cp.call.return_value = {'status': 'CANCELED' if state == 'canceled' else 'RUNNING'}
                launcher = FakeLauncher(root, root, cp)
                launcher.kube = MagicMock(side_effect=AssertionError('wrong cluster'))
                launcher.pool = MagicMock(spec=[])
                if state == 'complete':
                    (work / 'COMPLETE').touch()
                    (work / 'spec.json').write_text(json.dumps({'output_dir': str(root)}))
                    (root / 'metrics.json').write_text('{}')
                elif state == 'failed':
                    (work / 'FAILED').write_text('OOM')
                elif state == 'timeout':
                    (work / 'CANCEL').touch()
                launcher.advance(work)
                if state == 'running':
                    launcher.advance(work)
                    self.assertEqual([c.args[1].split('/')[-1] for c in cp.call.call_args_list if c.args[0] == 'POST'],
                                     ['metrics', 'logs'])
                self.assertEqual((work / 'DONE').exists(), state != 'running')
                self.assertEqual((work / 'CANCEL').exists(), state in ('timeout', 'canceled'))
                self.assertEqual(launcher.agent.publish.called, state == 'complete')
                self.assertEqual(launcher.agent.finish.called, state in ('complete', 'failed', 'timeout'))
                if launcher.agent.finish.called:
                    self.assertEqual(launcher.agent.finish.call_args.args[1], state == 'complete')

    def test_canceled_run_deletes_deployment(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir = root / "alvarez-runs/run_abc"
            run_dir.mkdir(parents=True)
            (run_dir / "run.json").write_text(json.dumps({"run_id": "run_abc"}))
            cp = MagicMock()
            cp.call.side_effect = lambda method, path, *a, **k: (
                {"run": None} if "claim" in path else [] if path == "/internal/v1/evaluations/h800"
                else {"status": "CANCELED"} if method == "GET" else {})
            launcher = FakeLauncher(root, root, cp)
            launcher.deployments["alvarez-train-abc"] = {"metadata": {"labels": {"alvarez-run": "run_abc"}}}
            launcher.tick()
            self.assertEqual(launcher.deployments, {})
            self.assertTrue((run_dir / "DONE").exists())
            launcher.agent.finish.assert_not_called()

    def test_deleted_run_deletes_deployment_without_retrying(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir = root / "alvarez-runs/run_abc"
            run_dir.mkdir(parents=True)
            (run_dir / "run.json").write_text(json.dumps({"run_id": "run_abc"}))
            cp = MagicMock()

            def call(method, path, *args, **kwargs):
                if method == "GET" and path == "/api/v1/training/runs/run_abc":
                    raise HTTPError(path, 404, "not found", {}, None)
                return {"run": None} if "claim" in path else [] if path == "/internal/v1/evaluations/h800" else {}

            cp.call.side_effect = call
            launcher = FakeLauncher(root, root, cp)
            launcher.deployments["alvarez-train-abc"] = {"metadata": {"labels": {"alvarez-run": "run_abc"}}}
            launcher.tick()
            self.assertEqual(launcher.deployments, {})
            self.assertEqual((run_dir / "DONE").read_text(), "control plane status DELETED\n")
            launcher.agent.finish.assert_not_called()

    def test_memory_sft_checks_all_rows_before_allocating_a_pod(self) -> None:
        from unittest.mock import patch
        from types import SimpleNamespace
        from alvarezgui import working_memory as wm

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            launcher = FakeLauncher(root, root / 'gpu', MagicMock())
            model = root / 'base'
            model.mkdir()
            (model / 'model.safetensors').touch()
            data = root / 'train.jsonl'
            image = root / 'img.png'
            image.touch()
            data.write_text(''.join(json.dumps(dict(id=str(n), memory={}, image=str(image), conversations=[
                dict(content='{"memory_update":{}}'.ljust(n))])) + '\n' for n in [384, 385]))
            run = dict(run_id='run_budget', algorithm='sft', base_model_checkpoint_uri=model.as_uri(),
                       dataset_source=data.as_uri(), config=dict(output_format=wm.FORMAT))
            tok = SimpleNamespace(encode=lambda text, **kw: list(text))
            with patch.dict('sys.modules', tokenizers=SimpleNamespace(Tokenizer=MagicMock())), \
                    patch('tokenizers.Tokenizer.from_file', return_value=tok):
                launcher.start(run)
            self.assertFalse(launcher.deployments)
            launcher.agent.finish.assert_called_once()
            self.assertIn("row '385': completion exceeds 384 tokens", launcher.agent.finish.call_args.args[2]['error'])

    def test_lora_sft_stages_original_adapter_but_keeps_full_base_and_eval_baseline(self) -> None:
        from unittest.mock import patch
        from alvarezgui.h800_launcher import run_pod

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            launcher = FakeLauncher(root, root / "gpu", MagicMock())
            backbone, source, merged = (root / name for name in ("Qwen", "original", "custom-merge"))
            for path in (backbone, source, merged):
                path.mkdir()
            (backbone / "model.safetensors").touch()
            (merged / "model.safetensors").touch()
            (merged / "policy_config.json").write_text(json.dumps({"merged_from": str(source)}))
            (source / "adapter_config.json").write_text(json.dumps({
                "peft_type": "LORA", "base_model_name_or_path": str(backbone)}))
            (source / "adapter_model.safetensors").touch()
            dataset = root / "data.jsonl"
            image = root / "frame.png"
            image.touch()
            dataset.write_text(json.dumps({"image": str(image)}) + "\n")
            run = {"run_id": "r", "algorithm": "sft", "base_model": "custom-merge",
                   "base_model_checkpoint_uri": merged.as_uri(), "dataset_source": dataset.as_uri(),
                   "continuation_adapter": {"version": "original", "checkpoint_uri": source.as_uri()},
                   "config": {"finetuning_method": "lora", "train_merger_mlp": True,
                              "eval_baseline": "custom-merge", "learning_rate": 2e-5, "epochs": 1,
                              "gradient_accumulation": 32, "clip_epsilon": .2, "group_size": 8}}
            work = root / "run"
            work.mkdir()
            launcher.stage(run, work)
            spec = json.loads((work / "spec.json").read_text())
            self.assertEqual(spec["run"]["config"]["eval_baseline"], "custom-merge")
            self.assertEqual(spec["run"]["base_model"], "custom-merge")
            with patch("alvarezgui.policy_training.load_dataset", return_value=[{}]), \
                    patch("alvarezgui.policy_training.train", return_value={}) as train:
                run_pod(work)
            self.assertEqual(train.call_args.args[1], str(merged))
            self.assertEqual(train.call_args.kwargs["continuation_adapter"], str(source))
            self.assertTrue(train.call_args.kwargs["train_merger_mlp"])
            with self.assertRaisesRegex(ValueError, "missing registered"):
                launcher.continuation_adapter({}, merged)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                launcher.continuation_adapter({"continuation_adapter": {"checkpoint_uri": backbone.as_uri()}}, merged)
            (source / "adapter_model.safetensors").unlink()
            with self.assertRaisesRegex(ValueError, "missing LoRA"):
                launcher.continuation_adapter(run, merged)

    def test_unmarked_adapter_files_cannot_be_staged_for_training_or_evaluation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory, "cfs")
            model = root / "alvarez-checkpoints/adapter"
            model.mkdir(parents=True)
            (model / "adapter_config.json").write_text("{}")
            launcher = FakeLauncher(root, Path(directory, "gpu"), MagicMock())
            with self.assertRaisesRegex(ValueError, "full weights"):
                launcher.training_base({"base_model_checkpoint_uri": model.as_uri()})
            launcher.serving_model = MagicMock(return_value=model)
            launcher.serving_failed = MagicMock()
            with self.assertLogs(level="ERROR"):
                launcher.start_serving({"eval_id": "eval_a", "model_versions": ["a"]})
            self.assertIn("full weights", launcher.serving_failed.call_args.args[2])
            self.assertFalse(launcher.deployments)

    def test_h800_evaluation_serving_publishes_endpoint_and_cleans_up(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root, serving = Path(directory, "cfs"), Path(directory, "gpu")
            # A checkpoint the launcher produced (CFS original) and a legacy 4090 path staged on CFS earlier.
            (root / "alvarez-runs/run_x").mkdir(parents=True)
            (root / "alvarez-runs/run_x/run.json").write_text("{}")
            (root / "alvarez-runs/run_x/DONE").write_text("succeeded\n")
            (root / "alvarez-checkpoints/run_x/final").mkdir(parents=True)
            candidate = root / "alvarez-checkpoints/cand"
            candidate.mkdir(parents=True)
            (candidate / ".alvarez-synced").write_text("/home/alvarez-checkpoints/cand")
            (candidate / "config.json").write_text("{}")
            (candidate / "model.safetensors").write_bytes(b"weights")
            uris = {"trained": "file:///home/alvarez-checkpoints/run_x/final",
                    "cand": "file:///home/alvarez-checkpoints/cand", "remote": "s3://bucket/model"}
            active, calls = [{"eval_id": "eval_1", "model_versions": ["trained", "cand"], "model_endpoint": None}], []

            def call(method, path, body=None, *args, **kwargs):
                calls.append((method, path, body))
                if path == "/internal/v1/evaluations/h800":
                    return active
                if path.startswith("/internal/v1/model-versions/"):
                    return {"checkpoint_uri": uris[path.rsplit("/", 1)[1]]}
                return {"run": None} if "claim" in path else {}

            cp = MagicMock()
            cp.call.side_effect = call
            launcher = FakeLauncher(root, serving, cp)
            launcher.healthy = MagicMock(return_value=True)
            published = lambda version: [body for method, path, body in calls
                                         if path.endswith("/version-endpoint") and body["model_version"] == version]
            launcher.tick()
            work = root / "alvarez-serving/eval_1"
            trained, cand = work / "models/0", work / "models/1"
            self.assertEqual([json.loads((d / "spec.json").read_text())["models"] for d in (trained, cand)], [
                {"trained": {"path": str(root / "alvarez-checkpoints/run_x/final"), "backend": "hf"}},
                {"cand": {"path": str(root / "alvarez-checkpoints/cand"), "backend": "hf"}}])
            self.assertEqual((trained / "token").stat().st_mode & 0o777, 0o600)
            self.assertEqual(sorted(launcher.deployments), ["alvarez-eval-1-m0", "alvarez-eval-1-m1"])
            self.assertEqual(launcher.deployments["alvarez-eval-1-m0"]["metadata"]["labels"]["alvarez-run"], "eval_1")
            # A hung start (e.g. sglang lost its port) is restarted by kubelet instead of holding the model's trials.
            container = launcher.deployments["alvarez-eval-1-m0"]["spec"]["template"]["spec"]["containers"][0]
            self.assertIn(str(trained / "ready.json"), container["livenessProbe"]["exec"]["command"][2])
            self.assertEqual(container["startupProbe"]["failureThreshold"], 60 + 30)  # One model per pod.
            self.assertIn("h800_launcher serve-pod", (trained / "pod.sh").read_text())
            self.assertEqual((published("trained"), published("cand")), ([], []))  # Not listening yet.

            # Each model publishes as soon as its own pod answers; the other keeps waiting.
            (trained / "ready.json").write_text(json.dumps({"port": 4321}))
            launcher.tick()
            token = (trained / "token").read_text()
            self.assertEqual(published("trained"),
                             [{"model_version": "trained", "endpoint": "http://10.0.0.5:4321", "token": token}])
            self.assertEqual(published("cand"), [])
            launcher.healthy.assert_called_with("http://10.0.0.5:4321", token)
            active[0]["model_endpoints"] = {"trained": "http://10.0.0.5:4321"}
            launcher.tick()
            self.assertEqual(len(published("trained")), 1)  # Unchanged endpoint is not republished.
            launcher.healthy.return_value = False
            launcher.tick()
            self.assertEqual(published("trained")[-1], {"model_version": "trained", "endpoint": None, "token": None})
            active[0]["model_endpoints"] = {}

            del launcher.deployments["alvarez-eval-1-m1"]  # One model's pod deleted externally: only it is recreated.
            launcher.tick()
            self.assertEqual(sorted(launcher.deployments), ["alvarez-eval-1-m0", "alvarez-eval-1-m1"])

            active.clear()  # Every trial finished or was canceled.
            launcher.tick()
            self.assertEqual(launcher.deployments, {})
            self.assertTrue((work / "DONE").exists())
            self.assertFalse((trained / "token").exists() or (cand / "token").exists())
            launcher.tick()
            self.assertEqual(launcher.deployments, {})
            # Retried trials reactivate the finished evaluation: its old directory is archived, pods start again.
            active.append({"eval_id": "eval_1", "model_versions": ["trained", "cand"], "model_endpoint": None,
                           "active_versions": ["cand"]})
            launcher.tick()
            self.assertEqual(sorted(launcher.deployments), ["alvarez-eval-1-m0"])  # Only the model with trials left.
            self.assertEqual(json.loads((work / "models/0/spec.json").read_text())["model_version"], "cand")
            self.assertFalse((work / "DONE").exists())
            self.assertEqual(len(list(work.parent.glob("eval_1.done-*"))), 1)
            active.clear()
            launcher.tick()
            self.assertEqual(launcher.deployments, {})

            # Pod failure and staging failure both cancel the evaluation's trials and remove the pod.
            active.append({"eval_id": "eval_2", "model_versions": ["trained"], "model_endpoint": None})
            launcher.tick()
            (root / "alvarez-serving/eval_2/models/0/FAILED").write_text("CUDA error")
            launcher.tick()
            failed = [body for method, path, body in calls if path == "/internal/v1/evaluations/eval_2/serving-failed"]
            self.assertIn("CUDA error", failed[0]["message"])
            self.assertEqual(launcher.deployments, {})
            active[:] = [{"eval_id": "eval_3", "model_versions": ["remote"], "model_endpoint": None}]
            launcher.tick()
            failed = [body for method, path, body in calls if path == "/internal/v1/evaluations/eval_3/serving-failed"]
            self.assertIn("staging failed", failed[0]["message"])
            self.assertEqual(launcher.deployments, {})
            self.assertTrue((root / "alvarez-serving/eval_3/DONE").exists())
            # Model deletion removes the staged copy (it carries the sync marker), not unrelated data.
            self.assertEqual(cfs_staged_copy(uris["cand"], root), root / "alvarez-checkpoints/cand")
            self.assertIsNone(cfs_staged_copy(uris["trained"], root))
            self.assertIsNone(cfs_staged_copy(uris["remote"], root))
            self.assertIsNone(cfs_staged_copy("file:///etc/passwd", root))

    def test_training_has_no_concurrency_limit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory, "cfs")
            runs = iter({"run_id": f"run_{index}"} for index in range(6))
            heartbeat = {}

            def call(method, path, body=None, *args, **kwargs):
                if path.endswith("/heartbeat"):
                    heartbeat.update(body)
                    return {"capacity": {"training_runs": 1, "evaluations": 1}}  # Stale limits are ignored.
                return {"run": next(runs, None)} if path.endswith("/training/claim") else []

            cp = MagicMock()
            cp.call.side_effect = call
            launcher = FakeLauncher(root, Path(directory, "gpu"), cp)
            launcher.start = MagicMock()
            launcher.tick()
            self.assertEqual(launcher.start.call_count, 6)
            self.assertNotIn('max_training_runs', heartbeat['capacity'])
            self.assertNotIn('max_evaluations', heartbeat['capacity'])
            self.assertEqual(heartbeat['capacity']['pool_2g'], 0)  # Pool size is not a concurrency limit.


    def test_cluster_switch_waits_for_runs_and_moves_resident_deployments(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory, "cfs")
            root.mkdir()
            clusters = [("h800", ["k1"], "t1"), ("h800-2", ["k2"], "t2")]
            launcher = H800Launcher(MagicMock(), kubectl=["k1"], template="t1", root=root, clusters=clusters)
            launcher.stop_deployment = MagicMock()
            run = root / "alvarez-runs/run_1"
            run.mkdir(parents=True)
            (run / "run.json").write_text("{}")
            (root / "alvarez-deployments/m1").mkdir(parents=True)
            launcher.switch_cluster(2)
            self.assertEqual((launcher.cluster, launcher.cluster_pending), ("h800", "h800-2"))
            (run / "DONE").write_text("")
            launcher.switch_cluster(2)
            self.assertEqual((launcher.cluster, launcher.kubectl, launcher.template_name), ("h800-2", ["k2"], "t2"))
            self.assertIsNone(launcher.cluster_pending)
            launcher.stop_deployment.assert_called_once_with("m1", root / "alvarez-deployments/m1")
            # A restarted launcher keeps watching the cluster its pods run on.
            again = H800Launcher(MagicMock(), kubectl=["k1"], template="t1", root=root, clusters=clusters)
            self.assertEqual(again.kubectl, ["k2"])

    def test_every_model_of_an_evaluation_gets_its_own_pod_with_no_card_cap(self) -> None:
        """All evaluations start at once, and a 6-model evaluation gets 6 pods for the cluster to schedule."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory, "cfs")
            versions = [f"m{index}" for index in range(6)]
            active = [{"eval_id": "eval_a", "model_versions": versions, "model_endpoints": {}, "model_endpoint": None},
                      {"eval_id": "eval_b", "model_versions": ["m0"], "model_endpoints": {}, "model_endpoint": None}]
            cp = MagicMock()
            cp.call.side_effect = lambda method, path, body=None, *a, **k: active if path.endswith("/evaluations/h800") else {}
            launcher = FakeLauncher(root, Path(directory, "gpu"), cp)
            launcher.serving_model = lambda version: Path(directory, version)
            launcher.tick_evaluations()
            self.assertEqual([path.name for path in launcher.serving_dirs()], ["eval_a", "eval_b"])
            self.assertEqual(sorted(launcher.deployments),
                             sorted([f"alvarez-eval-a-m{index}" for index in range(6)] + ["alvarez-eval-b-m0"]))

    def test_finished_model_pod_is_deleted_and_recreated_for_retry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory, "cfs")
            evaluation = {"eval_id": "eval_a", "model_versions": ["m0", "m1"], "model_endpoints": {},
                          "model_endpoint": None}
            cp = MagicMock()
            launcher = FakeLauncher(root, Path(directory, "gpu"), cp)
            launcher.serving_model = lambda version: Path(directory, version)
            launcher.start_serving(evaluation)
            self.assertEqual(len(launcher.deployments), 2)

            evaluation.update(active_versions=["m1"], model_endpoints={"m0": "http://10.0.0.1:20000"})
            launcher.advance_serving(evaluation, root / "alvarez-serving/eval_a")
            self.assertNotIn("alvarez-eval-a-m0", launcher.deployments)
            self.assertIn("alvarez-eval-a-m1", launcher.deployments)
            withdraw = next(call for call in cp.call.call_args_list
                            if call.args[0] == "PUT" and call.args[1].endswith("/version-endpoint"))
            self.assertEqual(withdraw.args[2], {"model_version": "m0", "endpoint": None, "token": None})

            evaluation.update(active_versions=["m0", "m1"], model_endpoints={})
            launcher.advance_serving(evaluation, root / "alvarez-serving/eval_a")
            self.assertIn("alvarez-eval-a-m0", launcher.deployments)  # An error retry reactivates the model.

    def test_staggered_retries_stage_missing_model_without_replacing_existing_slot(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory, "cfs")
            launcher = FakeLauncher(root, Path(directory, "gpu"), MagicMock())
            launcher.serving_model = lambda version: Path(directory, version)
            evaluation = {"eval_id": "eval_a", "model_versions": ["base", "sft"],
                          "active_versions": ["sft"], "output_format": "desktop-thought-action-v1"}
            launcher.start_serving(evaluation)
            work = root / "alvarez-serving/eval_a"
            first = work / "models/0"
            token = (first / "token").read_bytes()
            self.assertEqual(json.loads((first / "spec.json").read_text())["model_version"], "sft")
            # A different version becomes retryable after the serving directory was created.
            evaluation["active_versions"] = ["base", "sft"]
            launcher.advance_serving(evaluation, work)
            second = work / "models/1"
            self.assertEqual(sorted(launcher.deployments), ["alvarez-eval-a-m0", "alvarez-eval-a-m1"])
            spec = json.loads((second / "spec.json").read_text())
            self.assertEqual((spec["model_version"], spec["index"], spec["output_format"]),
                             ("base", 1, evaluation["output_format"]))
            self.assertEqual((first / "token").read_bytes(), token)
            second_token = (second / "token").read_bytes()
            self.assertNotEqual(second_token, token)
            evaluation["active_versions"] = ["base"]
            launcher.advance_serving(evaluation, work)
            self.assertEqual(list(launcher.deployments), ["alvarez-eval-a-m1"])
            self.assertEqual((second / "token").read_bytes(), second_token)
            self.assertEqual(launcher.model_dirs(work), [first, second])

    def test_base_retry_inherits_paired_protocol_even_when_trained_arm_is_finished(self):
        from alvarezgui import working_memory as wm

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            launcher = FakeLauncher(root / 'cfs', root / 'gpu', MagicMock())
            launcher.serving_model = lambda version: root / version
            for version in ('base', 'sft', 'other'):
                (root / version).mkdir()
            config = root / 'sft/policy_config.json'
            config.write_text(json.dumps({'output_format': wm.FORMAT, 'memory_profile': wm.PATCH}))
            evaluation = dict(eval_id='eval_pair', model_versions=['base', 'sft'], active_versions=['base'])
            work = launcher.stage_eval_model(evaluation, root, 0, 'base')
            spec = json.loads((work / 'spec.json').read_text())
            self.assertEqual((spec['output_format'], spec['base_memory_profile']), (wm.FORMAT, wm.PATCH))
            with self.assertRaisesRegex(ValueError, 'differs from trained'):
                launcher._evaluation_protocol(dict(evaluation, output_format='action-v1'), root / 'base')
            (root / 'other/policy_config.json').write_text(json.dumps({'output_format': 'desktop-thought-action-v1'}))
            self.assertEqual(launcher._evaluation_protocol(dict(model_versions=['base', 'other']), root / 'base'),
                             {'output_format': 'desktop-thought-action-v1'})
            with self.assertRaisesRegex(ValueError, 'ambiguous'):
                launcher._evaluation_protocol(dict(model_versions=['base', 'sft', 'other']), root / 'base')

    def test_only_late_retry_remains_after_interrupted_staging(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory, "cfs")
            launcher = FakeLauncher(root, Path(directory, "gpu"), MagicMock())
            launcher.serving_model = lambda version: Path(directory, version)
            evaluation = {"eval_id": "eval_a", "model_versions": ["base", "sft"], "active_versions": ["base"]}
            launcher.start_serving(evaluation)
            work = root / "alvarez-serving/eval_a"
            second = work / "models/1"
            second.mkdir()
            (second / "spec.json.tmp").write_text('{"index":')
            evaluation["active_versions"] = ["sft"]
            launcher.advance_serving(evaluation, work)
            self.assertEqual(list(launcher.deployments), ["alvarez-eval-a-m1"])
            self.assertEqual(json.loads((second / "spec.json").read_text())["model_version"], "sft")
            self.assertFalse((second / "spec.json.tmp").exists())
            launcher.stop_serving("eval_a", work, "no trial left")
            self.assertFalse(launcher.deployments)
            self.assertFalse(any((model / "token").exists() for model in launcher.model_dirs(work)))

    def test_model_pod_restart_cap_fails_the_evaluation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory, "cfs")
            evaluation = {"eval_id": "eval_a", "model_versions": ["m1"], "model_endpoints": {}, "model_endpoint": None}
            launcher = FakeLauncher(root, Path(directory, "gpu"), MagicMock())
            launcher.serving_model = lambda version: Path(directory, version)
            launcher.start_serving(evaluation)
            launcher.serving_failed = MagicMock()
            launcher.restarts = MagicMock(return_value=MAX_CONTAINER_RESTARTS + 1)
            launcher.advance_serving(evaluation, root / "alvarez-serving/eval_a")
            self.assertIn("m1", launcher.serving_failed.call_args.args[2])
            self.assertIn("restarted more than", launcher.serving_failed.call_args.args[2])

    def test_public_deployment_never_serves_evaluation_or_rollout(self) -> None:
        """Even identical weights require independent public, evaluation and rollout services."""
        with tempfile.TemporaryDirectory() as directory:
            root, serving = Path(directory, "cfs"), Path(directory, "gpu")
            model = root / "alvarez-models/M"
            model.mkdir(parents=True)
            (model / "config.json").write_text("{}")
            (model / "model.safetensors").write_bytes(b"")
            deployments, calls = [{"model_version": "M", "requested_epoch": 1.0, "endpoint": None,
                                   "token": None, "error": None}], []

            def call(method, path, body=None, *args, **kwargs):
                calls.append((method, path, body))
                if path == "/internal/v1/deployments/h800":
                    return deployments
                if path.startswith("/internal/v1/model-versions/"):
                    return {"checkpoint_uri": "file:///home/alvarez-models/M"}
                if path.endswith("/evaluations/h800"):
                    return []
                return {"run": None}

            cp = MagicMock()
            cp.call.side_effect = call
            launcher = FakeLauncher(root, serving, cp)
            launcher.healthy = MagicMock(return_value=True)
            launcher.tick()
            work = root / "alvarez-deployments/M"
            name = launcher.deployment_pod_name("M")
            self.assertEqual(sorted(launcher.deployments), [name])
            self.assertEqual([json.loads((work / "spec.json").read_text())["models"]],
                             [{"M": {"path": str(root / "alvarez-models/M"), "backend": "hf"}}])
            self.assertEqual((work / "token").stat().st_mode & 0o777, 0o600)
            reports = lambda: [(body["endpoint"], body["error"]) for method, path, body in calls
                               if path == "/internal/v1/deployments/M/endpoint"]
            self.assertEqual(reports(), [])  # This tick only staged and created the pod.
            launcher.tick()
            self.assertEqual(reports(), [])  # Pending pod: the console shows 部署中, nothing to report.

            (work / "ready.json").write_text(json.dumps({"port": 4321}))
            launcher.tick()
            self.assertEqual(reports(), [("http://10.0.0.5:4321", None)])
            deployments[0]["endpoint"] = "http://10.0.0.5:4321"  # What the control plane stored.
            launcher.tick()
            self.assertEqual(reports(), [("http://10.0.0.5:4321", None)])  # Unchanged: not republished.
            evaluation = {"eval_id": "eval_a", "model_versions": ["M", "other"], "model_endpoint": None}
            launcher.serving_model = lambda version: model
            launcher.start_serving(evaluation)
            pod = root / "alvarez-serving/eval_a/models/0/spec.json"
            self.assertEqual(set(launcher.deployments), {name, 'alvarez-eval-a-m0', 'alvarez-eval-a-m1'})
            self.assertEqual(json.loads(pod.read_text())['model_version'], 'M')
            rollout = root / 'alvarez-runs/run_abc/round-0'
            rollout.mkdir(parents=True)
            state = dict(policy_version='M', policy_path=str(model))
            self.assertFalse(launcher.rollout_service_ready({'run_id': 'run_abc'}, state, rollout))
            self.assertIn('alvarez-roll-abc-0', launcher.deployments)
            deployments.clear()
            launcher.tick_deployments()
            self.assertFalse(work.exists())
            self.assertEqual(set(launcher.deployments), {'alvarez-eval-a-m0', 'alvarez-eval-a-m1', 'alvarez-roll-abc-0'})

    def test_failed_deployment_is_reported_once_and_restarted_when_asked_again(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root, serving = Path(directory, "cfs"), Path(directory, "gpu")
            model = root / "alvarez-models/M"
            model.mkdir(parents=True)
            (model / "config.json").write_text("{}")
            (model / "model.safetensors").write_bytes(b"")
            row, calls = {"model_version": "M", "requested_epoch": 1.0, "endpoint": None,
                          "token": None, "error": None}, []

            def call(method, path, body=None, *args, **kwargs):
                calls.append((method, path, body))
                if path == "/internal/v1/deployments/h800":
                    return [row]
                if path.startswith("/internal/v1/model-versions/"):
                    return {"checkpoint_uri": "file:///home/alvarez-models/M"}
                if path.endswith("/evaluations/h800"):
                    return []
                return {"run": None}

            cp = MagicMock()
            cp.call.side_effect = call
            launcher = FakeLauncher(root, serving, cp)
            launcher.tick()
            work = root / "alvarez-deployments/M"
            (work / "FAILED").write_text("CUDA out of memory")
            launcher.tick()
            reports = [body for method, path, body in calls if path == "/internal/v1/deployments/M/endpoint"]
            self.assertEqual(reports[-1]["endpoint"], None)
            self.assertIn("CUDA out of memory", reports[-1]["error"])
            self.assertEqual(launcher.deployments, {})  # The failed pod is gone.
            row["error"] = reports[-1]["error"]
            launcher.tick()
            self.assertEqual(len([c for c in calls if c[1] == "/internal/v1/deployments/M/endpoint"]), len(reports))
            self.assertEqual(launcher.deployments, {})  # Reported once; nothing loops.

            row.update(error=None, requested_epoch=2.0)  # 上线到 H800 again: a fresh pod and a fresh start.
            launcher.tick()
            launcher.tick()
            self.assertEqual(sorted(launcher.deployments), [launcher.deployment_pod_name("M")])
            self.assertEqual(json.loads((work / "requested.json").read_text()), 2.0)

    def test_weights_too_large_for_one_card_are_split_over_two(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            def weights(name: str, gigabytes: float) -> Path:
                model = Path(directory, name)
                model.mkdir()
                (model / "config.json").write_text(json.dumps({"model_type": "minicpmv4_7"}))
                # Sparse: st_size is all tensor_parallel_size reads, so no bytes hit the disk.
                with (model / "model.safetensors").open("wb") as handle:
                    handle.truncate(int(gigabytes * 1000**3))
                return model

            # 0.8 of an 80 GB card minus 20 GB of KV cache leaves 44 GB per card.
            self.assertEqual(tensor_parallel_size(weights("small", 3)), 1)
            self.assertEqual(tensor_parallel_size(weights("edge", 44)), 1)
            self.assertEqual(tensor_parallel_size(weights("large", 70)), 2)
            self.assertEqual(tensor_parallel_size(weights("huge", 100)), 4)
            with self.assertRaises(ValueError):
                tensor_parallel_size(weights("absurd", 60), cap=1)
            # An adapter is small but loads its base alongside it: the pod is sized for the base.
            adapter = Path(directory, "adapter")
            adapter.mkdir()
            (adapter / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": str(Path(directory, "large"))}))
            self.assertEqual(tensor_parallel_size(adapter), 2)

    def test_multi_card_pod_scales_every_gpu_resource(self) -> None:
        single = deployment_manifest(TEMPLATE, "n", "run_a", Path("/pod.sh"))["spec"]["template"]["spec"]
        self.assertEqual(single["containers"][0]["resources"]["limits"], GPU_RESOURCES)
        double = deployment_manifest(TEMPLATE, "n", "run_a", Path("/pod.sh"), cards=2)["spec"]["template"]["spec"]
        for section in ("limits", "requests"):
            self.assertEqual(double["containers"][0]["resources"][section], {
                "baidu.com/gpu_core_best_effort": "200", "baidu.com/gpu_count_best_effort": "2",
                "baidu.com/gpu_memory_best_effort": "1624",
                "bars.baidu.com/fuse": "1",  # Not a gpu_ key: left alone.
            })
        self.assertEqual(TEMPLATE["spec"]["template"]["spec"]["containers"][0]["resources"]["limits"],
                         GPU_RESOURCES)  # The template itself is never mutated.

    def test_training_a_70gb_model_asks_for_two_cards(self) -> None:
        """SFT pods are sized like evaluation pods: by the base model's weights."""
        with tempfile.TemporaryDirectory() as directory:
            root, serving = Path(directory, "cfs"), Path(directory, "gpu")
            (root / "alvarez-data/d").mkdir(parents=True)
            (root / "alvarez-data/d/train.jsonl").write_text("")
            launcher = FakeLauncher(root, serving, MagicMock())
            staged = root / "alvarez-models/Big"
            staged.mkdir(parents=True)
            (staged / "config.json").write_text("{}")
            with (staged / "model.safetensors").open("wb") as handle:
                handle.truncate(70 * 1000**3)  # Sparse; only st_size matters.
            run = {"run_id": "run_big", "algorithm": "sft", "base_model": "big", "config": {},
                   "base_model_checkpoint_uri": "file:///home/alvarez-models/Big",
                   "dataset_source": "file:///home/alvarez-datasets/d/train.jsonl"}
            launcher.start(run)
            self.assertEqual(json.loads((root / "alvarez-runs/run_big/spec.json").read_text())["cards"], 2)
            container = next(iter(launcher.deployments.values()))["spec"]["template"]["spec"]["containers"][0]
            self.assertEqual(container["resources"]["limits"]["baidu.com/gpu_count_best_effort"], "2")

    def test_evaluation_of_a_70gb_model_asks_for_two_cards_and_tensor_parallel(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory, "cfs")
            model = Path(directory, "big")
            model.mkdir()
            (model / "config.json").write_text(json.dumps({"model_type": "minicpmv4_7"}))
            (model / "model.safetensors").write_bytes(b"")
            with (model / "model.safetensors").open("wb") as handle:
                handle.truncate(70 * 1000**3)  # Sparse; only st_size matters.
            evaluation = {"eval_id": "eval_a", "model_versions": ["big"], "model_endpoints": {}, "model_endpoint": None}
            launcher = FakeLauncher(root, Path(directory, "gpu"), MagicMock())
            launcher.serving_model = lambda version: model
            launcher.start_serving(evaluation)
            spec = json.loads((root / "alvarez-serving/eval_a/models/0/spec.json").read_text())
            self.assertEqual(spec["cards"], 2)
            self.assertEqual(spec["sglang_args"][-2:], ["--tp-size", "2"])
            container = launcher.deployments["alvarez-eval-a-m0"]["spec"]["template"]["spec"]["containers"][0]
            self.assertEqual(container["resources"]["limits"]["baidu.com/gpu_count_best_effort"], "2")

    def test_rollout_backend_follows_published_service_and_per_round_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            launcher = FakeLauncher(root, root / 'gpu', MagicMock())
            work = root / 'run/round-1'
            for folder, backend in [(work.parent, 'sglang'), (work, 'hf')]:
                (folder / 'serve').mkdir(parents=True)
                (folder / 'serve/spec.json').write_text(json.dumps({'backend': backend}))
            self.assertEqual(launcher.rollout_backend(work), 'hf')
            (work / 'serve/spec.json').unlink()
            self.assertEqual(launcher.rollout_backend(work), 'sglang')
            (work.parent / 'serve/spec.json').unlink()
            self.assertIsNone(launcher.rollout_backend(work))

    def test_rl_training_uses_rollout_output_format(self) -> None:
        from unittest.mock import patch

        from alvarezgui.h800_launcher import run_pod

        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory, "round-0")
            work.mkdir()
            config = {"learning_rate": 1e-6, "epochs": 1, "gradient_accumulation": 1,
                      "clip_epsilon": 0.2, "group_size": 2, "output_format": "action-v1"}
            (work / "spec.json").write_text(json.dumps({
                "run": {"run_id": "run_x", "algorithm": "grpo", "config": config},
                "rollout_backend": "sglang",
                "base_model": "/model", "dataset": str(work / "train.jsonl"),
                "output_dir": str(work / "output")}))
            with patch("alvarezgui.policy_training.load_dataset",
                       return_value=[{"output_format": "thought-action-v1"}]), \
                    patch("alvarezgui.policy_training.train", return_value={}) as train:
                run_pod(work)
            self.assertEqual(train.call_args.kwargs["output_format"], "thought-action-v1")
            self.assertEqual(train.call_args.kwargs["rollout_backend"], "sglang")


if __name__ == "__main__":
    unittest.main()


class MergeJobTest(unittest.TestCase):
    def test_merge_request_runs_one_pod_then_registers_the_merged_version(self) -> None:
        from unittest.mock import patch

        from alvarezgui.h800_launcher import run_pod

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory, "cfs")
            (root / "alvarez-runs/run_x").mkdir(parents=True)
            (root / "alvarez-runs/run_x/run.json").write_text("{}")
            adapter = root / "alvarez-checkpoints/run_x/final"
            adapter.mkdir(parents=True)
            work = root / "alvarez-merges/lora-merged"
            work.mkdir(parents=True)
            (work / "request.json").write_text(json.dumps(
                {"version": "lora", "target": "lora-merged", "metrics": {"merged_from": "lora"}}))
            cp = MagicMock()
            cp.call.side_effect = lambda method, path, body=None, *a, **k: (
                {"checkpoint_uri": "file:///home/alvarez-checkpoints/run_x/final"} if method == "GET" else {})
            launcher = FakeLauncher(root, Path(directory, "local"), cp)
            launcher.tick_merges()
            spec = json.loads((work / "spec.json").read_text())
            output = root / "alvarez-checkpoints/merged/lora-merged"
            self.assertEqual(spec["merge"], {"source": str(adapter), "output": str(output)})
            self.assertEqual(len(launcher.containers), 1)
            (name, args) = next(iter(launcher.containers.items()))
            self.assertTrue(any(arg.startswith(f"PYTHONPATH={work / 'src'}:") for arg in args))  # Own source.
            self.assertEqual(args[-5:-1], ("/opt/sglang/bin/python3", "-m", "alvarezgui.h800_launcher", "pod"))
            self.assertEqual(args[-1], str(work))
            self.assertNotIn("--gpus", args)  # CPU only: no card to queue behind an evaluation for.
            launcher.tick_merges()  # Still merging: no second container, nothing registered.
            self.assertEqual(len(launcher.containers), 1)

            def merge(source: Path, target: Path) -> None:
                target.mkdir()
            with patch("alvarezgui.model_service.merge_adapter", side_effect=merge):
                run_pod(work)
            self.assertTrue(output.is_dir() and (work / "COMPLETE").exists())
            launcher.tick_merges()
            self.assertEqual(launcher.containers, {})
            cp.call.assert_called_with("POST", "/internal/v1/model-versions", {
                "version": "lora-merged", "base_model": "lora", "checkpoint_uri": output.as_uri(),
                "metrics": {"merged_from": "lora"}})
            self.assertTrue((work / "DONE").exists())
            self.assertEqual(cfs_checkpoint(output.as_uri(), root), output)  # Deleting the version removes it.
