import base64
import functools
import importlib.metadata
import importlib.util
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from alvarezgui.h800_launcher import H800_IMAGE, deployment_manifest, sglang_servable
from alvarezgui.model import InferenceRequest, InvalidActionOutputError, ModelVersionNotFoundError
from alvarezgui.sglang_adapter import SglangService, topk_entropy



class FakeSglang(BaseHTTPRequestHandler):
    reply = ""
    bodies: list = []

    def log_message(self, *_):
        return

    def do_POST(self):
        FakeSglang.bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        top = [{"token": "a", "logprob": -0.6931471805599453}, {"token": "b", "logprob": -0.6931471805599453}]
        payload = json.dumps({"choices": [{"message": {"content": FakeSglang.reply},
                                           "logprobs": {"content": [{"top_logprobs": top}]}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class SglangAdapterTest(unittest.TestCase):
    def test_patch_installs_only_on_probed_version(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/alvarezgui/sglang_patch"))
        try:
            for version, installed in (("0.5.24", False), ("0.5.23", True)):
                sys.modules.pop("sitecustomize", None)
                before = len(sys.meta_path)
                with patch.object(importlib.metadata, "version", return_value=version):
                    import sitecustomize  # noqa: F401
                self.assertEqual(len(sys.meta_path) - before, int(installed))
                if installed:
                    sys.meta_path.pop(0)
        finally:
            sys.path.pop(0)
            sys.modules.pop("sitecustomize", None)

    def test_topk_entropy(self):
        half = {"logprob": -0.6931471805599453}
        self.assertAlmostEqual(topk_entropy([[half, half], [{"logprob": 0.0}]]), 0.6931471805599453 / 2)
        self.assertIsNone(topk_entropy([]))

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "needs Pillow (run on the 4090 model-env)")
    def test_infer_converts_request_and_rejects_invalid_output(self):
        from PIL import Image

        buffer = BytesIO()
        Image.new("RGB", (4, 4)).save(buffer, format="PNG")
        png = base64.b64encode(buffer.getvalue()).decode()
        server = ThreadingHTTPServer(("127.0.0.1", 0), FakeSglang)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as directory:
                Path(directory, "policy_config.json").write_text(json.dumps({"visual_views": "full+board-crop", "coordinate_space": "normalized-1000"}))
                Path(directory, "config.json").write_text(json.dumps({"model_type": "minicpmv4_7"}))
                service = SglangService("v", directory, f"http://127.0.0.1:{server.server_address[1]}")
                request = InferenceRequest(request_id="r", model_version="v", instruction="solve",
                                           image_uri="data:image/png;base64," + png, temperature=1.0, seed=7)
                FakeSglang.reply = '{"type": "swipe", "x1": 1, "y1": 2, "x2": 3, "y2": 4, "duration_ms": 200}'
                with patch("alvarezgui.minicpm_training._board_crop_image", side_effect=lambda image: image):
                    response = service.infer(request)
                body = FakeSglang.bodies[-1]
                self.assertEqual(response.action["type"], "swipe")
                self.assertAlmostEqual(response.entropy, 0.6931471805599453)
                self.assertEqual([part["type"] for part in body["messages"][0]["content"]],
                                 ["image_url", "image_url", "text"])
                self.assertEqual((body["temperature"], body["seed"], body["max_tokens"]), (1.0, 7, 128))
                self.assertFalse(body["chat_template_kwargs"]["enable_thinking"])
                FakeSglang.reply = "up"
                with patch("alvarezgui.minicpm_training._board_crop_image", side_effect=lambda image: image), \
                        self.assertRaises(InvalidActionOutputError) as error:
                    service.infer(request)
                self.assertEqual((error.exception.raw_output, error.exception.output_format), ("up", "action-v1"))
        finally:
            server.shutdown()

    def test_fallback_sends_other_versions_to_the_hf_service(self):
        """The 4090's sglang service holds only the base model; a fine-tuned version used to answer
        "model version not found", so every trained model scored 0 in 4090 evaluations."""
        from alvarezgui.model import InferenceResponse
        from alvarezgui.sglang_adapter import Fallback

        calls = []

        class FakeHf(BaseHTTPRequestHandler):
            def log_message(self, *_):
                return

            def _send(self, status, body):
                payload = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self):
                self._send(200, {"loaded_versions": ["ft"], "offline_versions": []})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
                calls.append((self.path, body.get("model_version")))
                if body.get("model_version") == "missing":
                    return self._send(404, {"detail": "model version not found"})
                if self.path.endswith("/infer"):
                    return self._send(200, InferenceResponse(
                        request_id=body["request_id"], action={"type": "back"}, raw_output='{"type":"back"}',
                        model_version=body["model_version"], latency_ms=1).model_dump(mode="json"))
                self._send(200, {"unloaded": [body.get("model_version")], "checkpoint": "/m/merged"})

        hf = ThreadingHTTPServer(("127.0.0.1", 0), FakeHf)
        threading.Thread(target=hf.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as directory:
                Path(directory, "config.json").write_text(json.dumps({"model_type": "minicpmv4_7"}))
                base = SglangService("base", directory, "http://127.0.0.1:1")
                fallback = Fallback(base, f"http://127.0.0.1:{hf.server_address[1]}")
                request = InferenceRequest(request_id="r", model_version="ft", instruction="x", image_uri="data:,")
                self.assertEqual(fallback.infer(request).action, {"type": "back"})
                with self.assertRaises(ModelVersionNotFoundError):
                    fallback.infer(request.model_copy(update={"model_version": "missing"}))
                with patch.object(base, "infer", return_value="sglang") as own:
                    self.assertEqual(fallback.infer(request.model_copy(update={"model_version": "base"})), "sglang")
                own.assert_called_once()
                self.assertEqual(fallback.health()["loaded_versions"], ["base", "ft"])
                self.assertEqual(fallback.merge("ft", "ft-merged"), "/m/merged")
                base.checkpoint_root = Path(directory)
                old = Path(directory, "run_x", "final")
                old.mkdir(parents=True)
                self.assertTrue(fallback.delete("ft", str(old)))  # unloaded on HF first, then removed here
                self.assertFalse(old.exists())
                self.assertIn(("/internal/v1/model/unload", "ft"), calls)
        finally:
            hf.shutdown()

    def test_full_resolution_screenshot_fits_one_infer_request(self):
        """AndroidWorld's 1080x2400 home screen is 1.8 MB as base64; a 1 MiB body cap broke every task's
        first step with a broken pipe that the platform reported as an unavailable model service."""
        import socket
        import time

        from alvarezgui.minicpm_service import serve
        from alvarezgui.model_http import HttpModelService

        fake = ThreadingHTTPServer(("127.0.0.1", 0), FakeSglang)
        threading.Thread(target=fake.serve_forever, daemon=True).start()
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        try:
            with tempfile.TemporaryDirectory() as directory:
                Path(directory, "config.json").write_text(json.dumps({"model_type": "minicpmv4_7"}))
                service = SglangService("v", directory, f"http://127.0.0.1:{fake.server_address[1]}")
                threading.Thread(target=serve, args=(service, "127.0.0.1", port), daemon=True).start()
                time.sleep(0.3)
                FakeSglang.reply = '{"type": "tap", "x": 1, "y": 2}'
                import os
                from PIL import Image

                buffer = BytesIO()  # Noise does not compress: about 1.47 MB of PNG, like the wallpaper.
                Image.frombytes("RGB", (700, 700), os.urandom(700 * 700 * 3)).save(buffer, format="PNG")
                self.assertGreater(len(buffer.getvalue()), 1_048_576)
                image = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
                response = HttpModelService(f"http://127.0.0.1:{port}", 30).infer(
                    InferenceRequest(request_id="big", model_version="v", instruction="solve", image_uri=image))
                self.assertEqual(response.action, {"type": "tap", "x": 1, "y": 2})
        finally:
            fake.shutdown()

    def test_sampling_params_come_from_the_checkpoints_generation_config(self):
        """transformers' generate() reads generation_config.json; sglang must send the same values or the
        two backends sample from different distributions (observed: 33.9% vs 12.5% invalid at temperature 1)."""
        from PIL import Image

        buffer = BytesIO()
        Image.new("RGB", (4, 4)).save(buffer, format="PNG")
        png = base64.b64encode(buffer.getvalue()).decode()
        server = ThreadingHTTPServer(("127.0.0.1", 0), FakeSglang)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as directory:
                Path(directory, "config.json").write_text(json.dumps({"model_type": "minicpmv4_7"}))
                Path(directory, "generation_config.json").write_text(
                    json.dumps({"temperature": 1.0, "top_k": 20, "top_p": 0.95}))
                service = SglangService("v", directory, f"http://127.0.0.1:{server.server_address[1]}")
                FakeSglang.reply = '{"type": "tap", "x": 1, "y": 2}'
                sampling = InferenceRequest(request_id="r", model_version="v", instruction="solve",
                                            image_uri="data:image/png;base64," + png, temperature=1.0)
                service.infer(sampling)
                body = FakeSglang.bodies[-1]
                self.assertEqual((body["temperature"], body["top_p"], body["top_k"]), (1.0, 0.95, 20))
                # Greedy must not carry them: they are sampling parameters.
                greedy = sampling.model_copy(update={"temperature": 0.0})
                service.infer(greedy)
                body = FakeSglang.bodies[-1]
                self.assertEqual(body["temperature"], 0.0)
                self.assertNotIn("top_p", body)
                self.assertNotIn("top_k", body)
        finally:
            server.shutdown()

    def test_admin_endpoints_match_the_hf_service_or_the_console_breaks(self):
        """The console's online/offline, merge and delete call /internal/v1/model/{load,unload,merge,delete}.
        The adapter reuses the HF handler, so a service object without these methods answers 503."""
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory, "ckpt")
            checkpoint.mkdir()
            (checkpoint / "config.json").write_text(json.dumps({"model_type": "minicpmv4_7"}))
            (checkpoint / "model.safetensors").write_bytes(b"")
            service = SglangService("v1", str(checkpoint), "http://127.0.0.1:1")
            for method in ("load", "unload", "delete", "merge", "unload_all"):
                self.assertTrue(callable(getattr(service, method, None)), f"SglangService has no {method}")

            service.unload("v1")  # Console "offline": inference must refuse until it is loaded again.
            with self.assertRaises(ModelVersionNotFoundError):
                service.infer(InferenceRequest(request_id="r", model_version="v1", instruction="x",
                                               image_uri="data:image/png;base64,AA=="))
            # Same split as the HF service: offline versions leave loaded_versions, which is what the
            # console checks before allowing a delete.
            self.assertEqual(service.health()["loaded_versions"], [])
            self.assertEqual(service.health()["offline_versions"], ["v1"])
            service.load("v1")
            self.assertEqual(service.health()["loaded_versions"], ["v1"])
            self.assertEqual(service.health()["offline_versions"], [])

            # merge() is the one console action that produces a new on-disk checkpoint.
            adapter = Path(directory, "adapter")
            adapter.mkdir()
            (adapter / "config.json").write_text(json.dumps({"model_type": "minicpmv4_7"}))
            (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": str(checkpoint)}))
            service2 = SglangService("a1", str(adapter), "http://127.0.0.1:1")
            service2.checkpoint_root = Path(directory)
            with patch("alvarezgui.sglang_adapter.merge_adapter",
                       side_effect=lambda source, output: (output.mkdir(parents=True), (output / "config.json")
                                                           .write_text("{}"))):
                merged = service2.merge("a1", "a1-merged")
            self.assertEqual(merged, str(Path(directory) / "merged" / "a1-merged"))

            # A version the adapter does not serve (an old fine-tune) is deleted by the path the console names,
            # under the same guard as the HF service; the served model stays online.
            old = Path(directory, "run_x", "round-4")
            old.mkdir(parents=True)
            self.assertTrue(service2.delete("old-r4", str(old)))
            self.assertFalse(old.exists())
            self.assertEqual(service2.health()["loaded_versions"], ["a1"])
            with self.assertRaises(ValueError):
                service2.delete("elsewhere", tempfile.gettempdir())
            with self.assertRaises(ModelVersionNotFoundError):
                service2.delete("old-r4")

    def test_servable_and_manifest_image(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            self.assertFalse(sglang_servable(path))
            for model_type, servable in (("minicpmv4_7", True), ("qwen3_vl", True), ("llava", False)):
                (path / "config.json").write_text(json.dumps({"model_type": model_type}))
                self.assertEqual(sglang_servable(path), servable, model_type)
            (path / "config.json").write_text(json.dumps({"model_type": "qwen3_vl"}))
            (path / "policy_config.json").write_text(json.dumps({"inference_mode": "perception_direction", "coordinate_space": "normalized-1000"}))
            self.assertFalse(sglang_servable(path))  # Custom inference heads stay on HF.
            (path / "policy_config.json").unlink()
            (path / "adapter_config.json").write_text("{}")
            self.assertFalse(sglang_servable(path))
        template = {"metadata": {"namespace": "ns"},
                    "spec": {"template": {"metadata": {}, "spec": {"containers": [{"image": "nemo"}]}}}}
        manifest = deployment_manifest(template, "n", "r", Path("/p"))
        self.assertEqual(manifest["spec"]["template"]["spec"]["containers"][0]["image"], H800_IMAGE)



class RolloutBackendTest(unittest.TestCase):
    def test_minicpm_policy_gets_sglang_pod_and_merged_weights(self):
        from unittest.mock import MagicMock

        from tests.test_h800_launcher import FakeLauncher

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory, "cfs")
            policy = root / "alvarez-checkpoints/run_abc/round-0"
            merged = Path(str(policy) + "-merged")
            for path in (policy, merged):
                path.mkdir(parents=True)
            (policy / "adapter_config.json").write_text("{}")
            (merged / "config.json").write_text(json.dumps({"model_type": "minicpmv4_7"}))
            (merged / "model.safetensors").write_bytes(b"")
            launcher = FakeLauncher(root, Path(directory, "gpu"), MagicMock())
            work = root / "alvarez-runs/run_abc/round-1"
            state = {"policy_version": "abc-r0", "policy_path": str(policy)}
            launcher.rollout_service_ready({"run_id": "run_abc"}, state, work)
            spec = json.loads((work / "serve/spec.json").read_text())
            self.assertEqual((spec["backend"], spec["models"]), ("sglang", {"abc-r0": str(merged)}))
            self.assertIn("sglang-adapter", (work / "serve/pod.sh").read_text())
            container = launcher.deployments["alvarez-roll-abc-1"]["spec"]["template"]["spec"]["containers"][0]
            self.assertEqual(container["image"], H800_IMAGE)
            launcher.stop_rollout_service("run_abc", work)
            self.assertFalse(merged.exists())  # Only rollout input; the adapter checkpoint stays.
            self.assertTrue((policy / "adapter_config.json").exists())


class MergeForRolloutTest(unittest.TestCase):
    def test_lora_round_is_merged_beside_its_checkpoint(self):
        import types

        from alvarezgui.h800_launcher import run_pod

        with tempfile.TemporaryDirectory() as directory:
            run_dir, output = Path(directory, "round-0"), Path(directory, "ckpt/round-0")
            run_dir.mkdir()
            spec = {"run": {"run_id": "r", "algorithm": "grpo", "config": {}}, "base_model": "b", "dataset": "d",
                    "output_dir": str(output), "merge_for_rollout": True}
            (run_dir / "spec.json").write_text(json.dumps(spec))

            def train(*_, **__):
                output.mkdir(parents=True)
                (output / "adapter_config.json").write_text("{}")
                return {"step_count": 1}

            merged = []
            training = types.SimpleNamespace(load_dataset=lambda _: [], train=train)
            with patch.dict(sys.modules, {"alvarezgui.minicpm_training": training}), \
                    patch("alvarezgui.minicpm_service.merge_adapter", lambda src, dst: merged.append((src, dst))), \
                    patch("alvarezgui.h800_launcher.train_options", lambda config, algorithm=None: {}):
                run_pod(run_dir)
            self.assertEqual(merged, [(output, Path(str(output) + "-merged"))])
            self.assertTrue((run_dir / "COMPLETE").exists())


class StartRetryTest(unittest.TestCase):
    def test_exit_before_ready_retries_on_a_new_port(self):
        from alvarezgui import sglang_adapter

        class Process:
            def __init__(self, returncode):
                self.returncode, self.pid = returncode, 0

            def poll(self):
                return self.returncode

        launched = []
        processes = iter([Process(1), Process(None)])

        def popen(args, **_):
            launched.append(args[args.index("--port") + 1])
            return next(processes)

        def wait_ready(url, process, **_):
            if process.poll() is not None:
                raise RuntimeError("exited")

        with tempfile.TemporaryDirectory() as directory, \
                patch.object(sglang_adapter.subprocess, "Popen", popen), \
                patch.object(sglang_adapter, "_wait_ready", wait_ready), \
                patch.object(sglang_adapter, "_free_port", side_effect=[1111, 2222]):
            current = []
            url = sglang_adapter._start("/model", Path(directory, "sglang.log"), current)
        self.assertEqual((launched, url, current[0].returncode), (["1111", "2222"], "http://127.0.0.1:2222", None))

    def test_live_server_that_lost_its_port_is_killed_and_retried(self):
        """eval_423508c1: uvicorn fails to bind but the scheduler keeps the process (and GPU memory) alive."""
        from alvarezgui import sglang_adapter

        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory, "sglang.log")
            log_path.write_bytes(b"earlier attempt: address already in use\n")  # Not this process's output.
            launched, killed = [], []

            class Process:
                def __init__(self, port):
                    self.port, self.pid, self.returncode = port, 4242, None

                def poll(self):
                    return self.returncode

                def wait(self, timeout=None):
                    self.returncode = -15
                    return self.returncode

            def popen(args, stdout, **_):
                port = args[args.index("--port") + 1]
                launched.append(port)
                if port == "1111":  # This attempt's server loses the race for its port.
                    stdout.write(b"ERROR: [Errno 98] error while attempting to bind on address "
                                 b"('127.0.0.1', 1111): address already in use\n")
                    stdout.flush()
                return Process(port)

            answered = []

            def urlopen(url, timeout):
                if ":2222/" not in url:
                    raise OSError("refused")
                answered.append(url)
                return type("R", (), {"status": 200, "__enter__": lambda self: self, "__exit__": lambda self, *a: None})()

            # A regression (bind failure not noticed) fails within 5 s instead of waiting out the 900 s default.
            wait_ready = functools.partial(sglang_adapter._wait_ready, timeout=5)
            with patch.object(sglang_adapter.subprocess, "Popen", popen), \
                    patch.object(sglang_adapter, "_wait_ready", wait_ready), \
                    patch.object(sglang_adapter, "urlopen", urlopen), \
                    patch.object(sglang_adapter, "_free_port", side_effect=[1111, 2222]), \
                    patch.object(sglang_adapter.os, "killpg", lambda pid, sig: killed.append((pid, sig))), \
                    patch.object(sglang_adapter.time, "sleep", lambda _: None):
                current = []
                url = sglang_adapter._start("/model", log_path, current)
            self.assertEqual((launched, url), (["1111", "2222"], "http://127.0.0.1:2222"))
            self.assertEqual(killed, [(4242, sglang_adapter.signal.SIGTERM)])  # Group killed, not left holding GPU memory.
            self.assertEqual([process.port for process in current], ["2222"])

    def test_run_serves_adapter_once_sglang_is_ready(self):
        from alvarezgui import sglang_adapter

        class Process:
            pid = 0

            def wait(self):
                threading.Event().wait()  # Never exits during the test.

        def start(path, log_path, current, memory, extra):
            current.append(Process())
            return "http://127.0.0.1:2222"

        served = []
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            (work / "spec.json").write_text(json.dumps({"models": {"v": str(work)}}))
            (work / "token").write_text("secret")
            (work / "config.json").write_text(json.dumps({"model_type": "minicpmv4_7"}))
            with patch.object(sglang_adapter, "_start", start), \
                    patch.object(sglang_adapter, "serve", lambda service, *args, **kwargs: served.append((service, kwargs))), \
                    patch.object(sglang_adapter.signal, "signal"):
                sglang_adapter.run(work)
        service, kwargs = served[0]
        self.assertEqual((service.url, service.version, kwargs["token"]), ("http://127.0.0.1:2222", "v", "secret"))

    def test_stopping_round_zero_keeps_a_base_model_named_merged(self):
        from unittest.mock import MagicMock

        from tests.test_h800_launcher import FakeLauncher

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory, "cfs")
            base = root / "alvarez-checkpoints/merged/sokoban-sd1-merged"  # Same shape as the real base model.
            base.mkdir(parents=True)
            (base / "config.json").write_text(json.dumps({"model_type": "minicpmv4_7"}))
            (base / "model.safetensors").write_bytes(b"")
            launcher = FakeLauncher(root, Path(directory, "gpu"), MagicMock())
            work = root / "alvarez-runs/run_abc/round-0"
            launcher.rollout_service_ready({"run_id": "run_abc"},
                                           {"policy_version": "sokoban-sd1-merged", "policy_path": str(base)}, work)
            self.assertEqual(json.loads((work / "serve/spec.json").read_text())["backend"], "sglang")
            launcher.stop_rollout_service("run_abc", work)
            self.assertTrue((base / "config.json").exists())


class EvaluationServingTest(unittest.TestCase):
    def test_backend_per_model_merged_copy_and_cleanup(self):
        from unittest.mock import MagicMock

        from tests.test_h800_launcher import FakeLauncher

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory, "cfs")
            full, lora, qwen, other = (root / "alvarez-checkpoints" / name for name in ("full", "lora", "qwen", "other"))
            for path in (full, lora, qwen, other):
                path.mkdir(parents=True)
            (full / "config.json").write_text(json.dumps({"model_type": "minicpmv4_7"}))
            (full / "model.safetensors").write_bytes(b"")
            (lora / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": str(full)}))
            (qwen / "config.json").write_text(json.dumps({"model_type": "qwen3_vl"}))
            (qwen / "model.safetensors").write_bytes(b"")
            (other / "config.json").write_text(json.dumps({"model_type": "qwen3_vl"}))
            (other / "model.safetensors").write_bytes(b"")
            (other / "perception_config.json").write_text("{}")  # Perception heads: HF only.
            launcher = FakeLauncher(root, Path(directory, "gpu"), MagicMock())
            launcher.serving_model = lambda version: root / "alvarez-checkpoints" / version
            launcher.start_serving({"eval_id": "eval_1", "model_versions": ["full", "lora", "qwen", "other"]})
            work = root / "alvarez-serving/eval_1"
            # One pod per model, each with its own spec, script, token and deployment.
            specs = [json.loads((work / f"models/{index}/spec.json").read_text()) for index in range(4)]
            self.assertEqual([spec["model_version"] for spec in specs], ["full", "lora", "qwen", "other"])
            self.assertTrue(all(spec["sglang_args"] == ["--enable-deterministic-inference"] for spec in specs))
            models = {spec["model_version"]: spec["models"][spec["model_version"]] for spec in specs}
            self.assertEqual({version: entry["backend"] for version, entry in models.items()},
                             {"full": "sglang", "lora": "sglang", "qwen": "sglang", "other": "hf"})
            self.assertEqual(models["lora"]["merged_copy"], str(work / "merged/lora"))
            self.assertIn("sglang-adapter", (work / "models/0/pod.sh").read_text())
            self.assertIn("sglang-adapter", (work / "models/2/pod.sh").read_text())  # Qwen3-VL on sglang too.
            self.assertIn("serve-pod", (work / "models/3/pod.sh").read_text())  # HF model, HF pod.
            self.assertEqual(sorted(launcher.deployments), [f"alvarez-eval-1-m{index}" for index in range(4)])
            tokens = {(work / f"models/{index}/token").read_text() for index in range(4)}
            self.assertEqual(len(tokens), 4)
            (work / "merged/lora").mkdir(parents=True)
            launcher.stop_serving("eval_1", work, "done")
            self.assertFalse((work / "merged/lora").exists())
            self.assertTrue((full / "config.json").exists() and (lora / "adapter_config.json").exists())

    def test_run_routes_by_version_and_checks_memory(self):
        from alvarezgui import sglang_adapter

        class Process:
            pid = 0

            def wait(self):
                threading.Event().wait()

        class FakeHF:
            def __init__(self, *_, **__):
                self.loaded = []

            def load(self, version):
                self.loaded.append(version)

        starts, served = [], []

        def start(path, log_path, current, memory, extra):
            starts.append((path, memory))
            current.append(Process())
            return f"http://127.0.0.1:{len(starts)}"

        def merge(src, dst):
            dst.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            (work / "token").write_text("secret")
            (work / "config.json").write_text(json.dumps({"model_type": "minicpmv4_7"}))
            (work / "merged/b").mkdir(parents=True)
            (work / "merged/b/config.json").write_text(json.dumps({"model_type": "minicpmv4_7"}))
            spec = {"models": {"a": {"path": str(work), "backend": "sglang"},
                               "b": {"path": "/adapter", "backend": "sglang", "merged_copy": str(work / "merged/b")},
                               "h": {"path": "/hf", "backend": "hf"}}, "sglang_memory": 0.8}
            (work / "spec.json").write_text(json.dumps(spec))
            with patch.object(sglang_adapter, "_start", start), \
                    patch.object(sglang_adapter, "MiniCPMService", FakeHF), \
                    patch("alvarezgui.minicpm_service.merge_adapter", merge), \
                    patch.object(sglang_adapter, "serve", lambda service, *a, **k: served.append(service)), \
                    patch.object(sglang_adapter.signal, "signal"):
                sglang_adapter.run(work)
                dispatcher = served[0]
                self.assertEqual([path for path, _ in starts], [str(work), str(work / "merged/b")])
                self.assertAlmostEqual(starts[0][1], (0.8 - sglang_adapter.HF_MEMORY) / 2)
                self.assertEqual(dispatcher.services["h"].loaded, ["h"])
                self.assertEqual(dispatcher.services["b"].url, "http://127.0.0.1:2")
                with self.assertRaises(sglang_adapter.ModelVersionNotFoundError):
                    dispatcher.infer(InferenceRequest(request_id="r", model_version="x", instruction="i",
                                                      image_uri="data:,"))

                # Too little memory per sglang server: FAILED, nothing started.
                spec["models"] = {str(i): {"path": "/m", "backend": "sglang"} for i in range(5)}
                spec["models"]["h"] = {"path": "/hf", "backend": "hf"}
                spec["sglang_memory"] = 0.5
                (work / "spec.json").write_text(json.dumps(spec))
                starts.clear()
                with self.assertRaises(SystemExit):
                    sglang_adapter.run(work)
                self.assertEqual(starts, [])
                self.assertIn("minimum", (work / "FAILED").read_text())


if __name__ == "__main__":
    unittest.main()


class FakeSwapSglang(BaseHTTPRequestHandler):
    loaded: list = []
    fail = False

    def log_message(self, *_):
        return

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        ok = not FakeSwapSglang.fail
        if ok:
            FakeSwapSglang.loaded.append(body["model_path"])
        payload = json.dumps({"success": ok, "message": "ok" if ok else "bad weights"}).encode()
        self.send_response(200 if ok else 400)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class ResidentSwapTest(unittest.TestCase):
    def test_swap_switches_version_only_after_sglang_loaded_it(self):
        from alvarezgui.sglang_adapter import ResidentService, SwapPaused

        server = ThreadingHTTPServer(("127.0.0.1", 0), FakeSwapSglang)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        FakeSwapSglang.loaded, FakeSwapSglang.fail = [], False
        try:
            with tempfile.TemporaryDirectory() as directory:
                url = f"http://127.0.0.1:{server.server_address[1]}"
                Path(directory, "config.json").write_text(json.dumps({"model_type": "minicpmv4_7"}))
                resident = ResidentService(SglangService("r0", directory, url))
                request = lambda version: InferenceRequest(
                    request_id="q", model_version=version, image_uri="file:///x.png", instruction="go")
                calls = []
                resident.service.infer = lambda r: calls.append(r.model_version)
                resident.infer(request("r0"))
                resident.swapping = True
                with self.assertRaises(SwapPaused):  # 503 to the consumer, which retries.
                    resident.infer(request("r0"))
                resident.swapping = False
                resident.swap("r1", directory)
                self.assertEqual((FakeSwapSglang.loaded, resident.service.version), ([directory], "r1"))
                self.assertFalse(resident.health()["swapping"])
                FakeSwapSglang.fail = True
                with self.assertRaisesRegex(RuntimeError, "bad weights"):
                    resident.swap("r2", directory)
                self.assertEqual(resident.service.version, "r1")  # Never claims weights it did not load.
                self.assertFalse(resident.swapping)
                self.assertEqual(calls, ["r0"])
        finally:
            server.shutdown()

    def test_watch_swaps_survives_next_json_briefly_missing(self):
        from alvarezgui import sglang_adapter

        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            service = lambda version, path: type("S", (), {"version": version, "path": path})()
            resident = sglang_adapter.ResidentService(service("r0", "/m/r0"))
            swapped = []
            resident.swap = lambda version, path: swapped.append(version) or setattr(
                resident, "service", service(version, path))
            # next.json exists but is unreadable, like mid-replace on NFS (the old exists() check passed).
            (work / "next.json").mkdir()
            polls = iter([None, "r1"])

            def sleep(_seconds):
                version = next(polls, StopIteration)
                if version is StopIteration:
                    raise StopIteration
                if version:
                    (work / "next.json").rmdir()
                    (work / "next.json").write_text(json.dumps({"version": version, "path": "/m/r1"}))

            with patch.object(sglang_adapter.time, "sleep", sleep):
                with self.assertRaises(StopIteration):
                    sglang_adapter.watch_swaps(work, resident)
            self.assertEqual(swapped, ["r1"])
            self.assertEqual(json.loads((work / "current.json").read_text())["version"], "r1")

    def test_restarted_resident_pod_resumes_the_served_round(self):
        from alvarezgui import sglang_adapter

        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            (work / "spec.json").write_text(json.dumps({"resident": True, "models": {"base": "/m/base"}}))
            (work / "current.json").write_text(json.dumps({"version": "r3", "path": "/m/r3-merged"}))
            (work / "token").write_text("t")
            started = []

            def start(path, *_args, **_kwargs):
                started.append(path)
                raise RuntimeError("stop here")

            with patch.object(sglang_adapter, "_start", start), \
                    patch.object(sglang_adapter.sys, "exit", side_effect=SystemExit):
                with self.assertRaises(SystemExit):
                    sglang_adapter.run(work)
            self.assertEqual(started, ["/m/r3-merged"])


class FreePortTest(unittest.TestCase):
    def test_random_port_outside_reserved_and_below_sglang_derived_range(self):
        """H800 nodes: bind(0) kept returning 18001-18015 (eval_423508c1); reserved ports must be skipped."""
        from alvarezgui import sglang_adapter

        reserved = "2375,6676-18000,21270-21271,23456,29500,30000-32768,34595,35000-61000"
        with patch.object(Path, "read_text", return_value=reserved):
            ports = {sglang_adapter._free_port() for _ in range(100)}
            self.assertTrue({21270, 23456, 29500}.issubset(sglang_adapter._reserved_ports()))
        self.assertGreater(len(ports), 50)  # Spread out, not the same few ports every time.
        self.assertTrue(all(20000 <= port <= 29000 and port not in (21270, 21271, 23456, 29500) for port in ports))
        self.assertTrue(all(port + 233 + 6 < 30000 for port in ports))
