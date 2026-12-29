import itertools
import json
import math
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from alvarezgui.consumer import _model_image_uri
from alvarezgui.console_store import trial_outcome
from alvarezgui.model_service import PolicyModelService, _parse_action
from alvarezgui.model import InvalidActionOutputError
from alvarezgui.node_agent.runtime import RuntimeOperationError


class PolicyModelServiceTest(unittest.TestCase):
    def test_adapter_merge_requires_explicit_validated_checkpoint_path(self) -> None:
        from alvarezgui.model_service import load_pretrained

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory)
            (checkpoint / "adapter_config.json").write_text("{}")
            for enabled in (False, True):
                with self.subTest(enabled=enabled):
                    adapter, merged, processor, torch = Mock(), Mock(), Mock(), Mock()
                    adapter.merge_and_unload.return_value = merged
                    peft = SimpleNamespace(
                        PeftConfig=Mock(), PeftModel=Mock(),
                    )
                    peft.PeftConfig.from_pretrained.return_value.base_model_name_or_path = directory
                    peft.PeftModel.from_pretrained.return_value = adapter
                    transformers = SimpleNamespace(AutoModelForImageTextToText=Mock(), AutoProcessor=Mock(),
                                                   AutoConfig=Mock())
                    transformers.AutoConfig.from_pretrained.return_value = SimpleNamespace(model_type="minicpmv4_7")
                    transformers.AutoProcessor.from_pretrained.return_value = processor
                    allowed = str(checkpoint.resolve()) if enabled else str(checkpoint / "other")
                    with patch.dict("sys.modules", {"torch": torch, "transformers": transformers, "peft": peft}), patch.dict(
                        "os.environ", {"ALVAREZ_MERGE_ADAPTER_PATHS": allowed}
                    ):
                        model, loaded_processor, loaded_torch = load_pretrained(directory)
                    self.assertIs(model, merged if enabled else adapter)
                    self.assertIs(loaded_processor, processor)
                    self.assertIs(loaded_torch, torch)
                    model.eval.assert_called_once_with()
                    if enabled:
                        adapter.merge_and_unload.assert_called_once_with(safe_merge=True)
                    else:
                        adapter.merge_and_unload.assert_not_called()
                    self.assertEqual((checkpoint / "adapter_config.json").read_text(), "{}")

    def test_merge_writes_full_checkpoint_with_adapter_metadata(self) -> None:
        from alvarezgui.model_service import merge_adapter

        with tempfile.TemporaryDirectory() as directory:
            root, base = Path(directory, "checkpoints"), Path(directory, "base")
            adapter = root / "run" / "final"
            for path in (adapter, base):
                path.mkdir(parents=True)
            for name in ("adapter_config.json", "adapter_model.safetensors", "README.md", "metrics.json",
                         "tokenizer.json", "chat_template.jinja"):
                (adapter / name).write_text(name)
            (adapter / "policy_config.json").write_text('{"visual_views": "full", "finetuning_method": "lora", "coordinate_space": "normalized-1000"}')
            merged = Mock()
            merged.save_pretrained.side_effect = lambda path, **_: Path(path, "model.safetensors").write_text("full")
            peft = SimpleNamespace(PeftConfig=Mock(), PeftModel=Mock())
            peft.PeftConfig.from_pretrained.return_value.base_model_name_or_path = str(base)
            peft.PeftModel.from_pretrained.return_value.merge_and_unload.return_value = merged
            transformers = SimpleNamespace(AutoModelForImageTextToText=Mock(), AutoConfig=Mock())
            transformers.AutoConfig.from_pretrained.return_value = SimpleNamespace(model_type="minicpmv4_7")
            with patch.dict("sys.modules", {"peft": peft, "transformers": transformers}):
                output = root / "merged" / "adapter-v1-merged"
                output.parent.mkdir()
                merge_adapter(adapter, output)
            peft.PeftModel.from_pretrained.return_value.merge_and_unload.assert_called_once_with(safe_merge=True)
            # Small shards: sglang loads them in parallel; 2 x 33 GB took 7-13 min to load from CFS.
            self.assertEqual(merged.save_pretrained.call_args.kwargs["max_shard_size"], "5GB")
            self.assertEqual(sorted(path.name for path in output.iterdir()),
                             ["chat_template.jinja", "model.safetensors", "policy_config.json", "tokenizer.json"])
            self.assertEqual(json.loads((output / "policy_config.json").read_text()),
                             {"visual_views": "full", "finetuning_method": "full", "coordinate_space": "normalized-1000",
                              "merged_from": str(adapter)})
            self.assertFalse(output.with_name(output.name + ".tmp").exists())
            self.assertEqual(json.loads((adapter / "policy_config.json").read_text())["finetuning_method"], "lora")

    def test_token_entropy_matches_distribution_and_sampling_filters(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("requires torch")
        from alvarezgui.model_service import token_entropies

        logits = torch.tensor([[0.0, 0.0, 0.0, 0.0], [10.0, -float("inf"), -float("inf"), 10.0],
                               [100.0, 0.0, 0.0, 0.0]])
        entropy = token_entropies(torch, logits)
        # Uniform over 4 -> ln 4; top-k/top-p filtered to 2 equal tokens -> ln 2; near-greedy -> ~0.
        torch.testing.assert_close(entropy[:2], torch.tensor([math.log(4), math.log(2)]))
        self.assertLess(entropy[2].item(), 1e-6)
        self.assertTrue(torch.isfinite(entropy).all())

        request_kwargs = {"request_id": "r", "model_version": "v", "instruction": "i", "image_uri": "data:,",
                          "max_tokens": 8, "temperature": 1.0}
        from alvarezgui.model import InferenceRequest

        service = PolicyModelService(lambda _: "unused")
        service.torch = torch

        class Inputs(dict):
            input_ids = [[1, 2]]

            def to(self, _device):
                return self

        processor = Mock()
        processor.apply_chat_template.return_value = Inputs()
        processor.batch_decode.return_value = ['{"type":"back"}']
        model = Mock(config=SimpleNamespace(model_type="qwen3_vl"))
        model.generate.return_value = SimpleNamespace(sequences=[[1, 2, 3, 4]], scores=(logits[:1], logits[1:2]))
        text, mean = service._generate(model, processor, [], InferenceRequest(**request_kwargs))
        self.assertEqual(text, '{"type":"back"}')
        self.assertAlmostEqual(mean, (math.log(4) + math.log(2)) / 2, places=5)

    def test_local_file_image_becomes_data_uri_for_remote_service(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "screen.png"
            image.write_bytes(b"png-bytes")
            uri = _model_image_uri(image.as_uri())
        self.assertEqual(uri, "data:image/png;base64,cG5nLWJ5dGVz")

    def test_parse_action_from_plain_or_explanatory_output(self) -> None:
        self.assertEqual(
            _parse_action('{"type":"tap","x":10,"y":20}'),
            {"type": "tap", "x": 10, "y": 20},
        )
        self.assertEqual(
            _parse_action('Next action: {"type":"back"}'),
            {"type": "back"},
        )

    def test_parse_action_rejects_non_action_json(self) -> None:
        with self.assertRaises(InvalidActionOutputError) as caught:
            _parse_action('{"command":"shell","value":"id"}')
        self.assertIn('raw_output_preview=\'{"command":"shell","value":"id"}\'', str(caught.exception))
        with self.assertRaises(InvalidActionOutputError):
            _parse_action('{"type":"back"} trailing output')

    def test_parse_action_rejects_concatenated_json_objects(self) -> None:
        # run_dr_grpo_…-160913 round 1 line 1139: four actions in one reply. Serving used to rescue the
        # last one and execute it; the trainer then rejected the raw text and the whole round failed.
        # It must be an invalid output here too, so the step trains as a penalized row instead.
        multi = ('{"thought":"a","type":"tap","x":500,"y":300},'
                 '{"thought":"b","type":"text","text":"hi"}')
        with self.assertRaises(InvalidActionOutputError):
            _parse_action(multi, "thought-action-v1")
        # Leading prose before a single action is still accepted.
        self.assertEqual(_parse_action('Next action: {"type":"back"}'), {"type": "back"})

    def test_parse_action_rejects_coordinates_outside_the_model_screen(self) -> None:
        for raw in ('{"type":"tap","x":1000,"y":360}', '{"type":"tap","x":10,"y":1280}',
                    '{"type":"swipe","x1":0,"y1":0,"x2":1000,"y2":0}'):
            with self.subTest(raw=raw), self.assertRaises(InvalidActionOutputError):
                _parse_action(raw)
        self.assertEqual(_parse_action('{"type":"tap","x":999,"y":999}'), {"type": "tap", "x": 999, "y": 999})

    def test_checkpoints_from_the_pixel_protocol_are_refused(self) -> None:
        # A checkpoint fine-tuned on 720x1280 pixels would tap the wrong place under normalized coordinates.
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "policy_config.json").write_text(json.dumps({"output_format": "action-v1"}))
            service = PolicyModelService(lambda _: directory, loader=lambda _: self.fail("must not load weights"))
            with self.assertRaisesRegex(ValueError, "pixel-720x1280.*normalized-1000"):
                service._model("old")
        with tempfile.TemporaryDirectory() as directory:  # A base model has no policy_config.json.
            service = PolicyModelService(lambda _: directory, loader=lambda _: (object(), object(), None))
            service._model("base")

    def test_parse_action_rejects_non_integer_coordinates_like_the_trainer(self) -> None:
        from alvarezgui.policy_output import parse_policy_output

        for raw in ('{"type":"tap","x":"100","y":"200"}', '{"type":"tap","x":100.0,"y":200}',
                    '{"type":"wait","duration_ms":"500"}', '{"type":"tap","x":true,"y":200}'):
            with self.subTest(raw=raw):
                with self.assertRaises(InvalidActionOutputError):
                    _parse_action(raw)
                with self.assertRaises(ValueError):
                    parse_policy_output(raw)

    def test_h800_trial_waits_for_a_replacement_model_service(self) -> None:
        from alvarezgui.consumer import Consumer
        from alvarezgui.model import ModelUnavailableError

        consumer = Consumer.__new__(Consumer)
        consumer.lease_ttl = None
        consumer.runtime = Mock()
        consumer.runtime.execute.return_value = {"reward": {}, "done": True}
        context = {"status": "RUNNING_ENV", "accelerator": "h800", "current_step": 0, "max_steps": 10}
        consumer._store_call = lambda method, *args: context if method == "get_execution_context" else True
        consumer._next_action = Mock(side_effect=[ModelUnavailableError("gone"), ModelUnavailableError("gone"),
                                                  ({"type": "terminate"}, None)])
        consumer._final_observation = consumer._upload_observation = consumer._destroy = Mock()
        with patch("alvarezgui.consumer.time.sleep") as sleep:
            consumer._run_episode("t", "e", "s", "l")
        self.assertEqual((sleep.call_count, consumer._next_action.call_count), (2, 3))

        consumer._next_action = Mock(side_effect=ModelUnavailableError("gone"))
        with patch("alvarezgui.consumer.time.sleep"), \
                patch("alvarezgui.consumer.time.monotonic", side_effect=itertools.count(0, 500)), \
                self.assertRaisesRegex(Exception, "unavailable for 2700s"):
            consumer._run_episode("t", "e", "s", "l")

    def test_invalid_output_and_off_control_tap_are_recorded_then_fail_the_trial(self) -> None:
        from alvarezgui.consumer import Consumer

        consumer = Consumer.__new__(Consumer)
        consumer.lease_ttl = None
        consumer.runtime = Mock()
        context = {"status": "RUNNING_ENV", "accelerator": "h800", "current_step": 3, "max_steps": 20,
                   "policy_version": "v"}
        recorded = []
        consumer._store_call = lambda method, *args: (
            context if method == "get_execution_context" else recorded.append(args) or True if method == "record_step"
            else True)
        consumer._final_observation = consumer._upload_observation = consumer._destroy = Mock()

        consumer._next_action = Mock(side_effect=InvalidActionOutputError(
            "model service returned HTTP 422: invalid action-v1 output", raw_output='{"type":"tap","x":400,800}',
            output_format="action-v1"))
        with self.assertRaisesRegex(InvalidActionOutputError, "HTTP 422"):
            consumer._run_episode("t", "e", "s", "l")
        consumer.runtime.execute.assert_not_called()  # Nothing ran on the screen.
        _, _, step_id, _, action, reward, done, _, output, _ = recorded[-1]
        self.assertEqual((step_id, action["type"], reward["invalid_action"], done), (3, "terminate", True, False))
        self.assertEqual((output["raw_output"], output["invalid"]), ('{"type":"tap","x":400,800}', True))

        tap = {"type": "tap", "x": 400, "y": 700}
        consumer._next_action = Mock(return_value=(tap, {"raw_output": json.dumps(tap)}))
        consumer.runtime.execute.return_value = {"done": False, "reward": {"total": 0.0, "invalid_action": True}}
        with self.assertRaisesRegex(InvalidActionOutputError, "outside the task controls") as error:
            consumer._run_episode("t", "e", "s", "l")
        self.assertEqual(trial_outcome("FAILED", {"error": str(error.exception)}), "invalid_output")
        self.assertEqual(recorded[-1][4], tap)  # The step keeps the action the model chose.

    def test_first_malformed_reply_fails_without_reasking_or_committing_memory(self):
        from alvarezgui.consumer import Consumer

        consumer = Consumer.__new__(Consumer)
        consumer.lease_ttl = consumer.wait_mode = None
        consumer.settings = SimpleNamespace(model_request_timeout_seconds=1, osworld_eval_timing='reference')
        consumer.runtime = Mock()
        memory = {'progress': 'unchanged'}
        context = dict(status='RUNNING_ENV', current_step=0, max_steps=20, policy_version='v', memory=memory,
                       task_id='t', episode_id='e', instruction='Do it.')
        for task_type, evaluation in [('android_world', True), ('osworld', True), ('android_world', False)]:
            with self.subTest(task_type=task_type, evaluation=evaluation):
                context.update(task_type=task_type, eval_id='eval_x' if evaluation else None,
                               run_id=None if evaluation else 'run_x')
                raw = '{"type":"tap","x":499,703}'
                bad = InvalidActionOutputError('invalid action-v1 output', raw_output=raw, output_format='action-v1')
                consumer.model_service = Mock(infer=Mock(side_effect=[bad]))
                consumer._store_call = lambda method, *args: [] if method == 'recent_actions' else True
                with self.assertRaises(InvalidActionOutputError) as caught:
                    consumer._next_action(context, {'image_uri': 'memory://s'}, 's', 'l')
                self.assertEqual(caught.exception.raw_output, raw)
                consumer.model_service.infer.assert_called_once()
                request = consumer.model_service.infer.call_args.args[0]
                self.assertIsNone(request.hint)
                self.assertEqual(request.trace_rollout, not evaluation)
                self.assertEqual(memory, {'progress': 'unchanged'})
                consumer.runtime.execute.assert_not_called()

    def test_osworld_budget_scores_last_real_action_once_without_an_extra_step(self):
        from alvarezgui.consumer import Consumer
        from alvarezgui.node_agent.osworld import OsworldRuntime

        consumer = Consumer.__new__(Consumer)
        consumer.runtime = Mock(spec=OsworldRuntime)
        consumer.lease_ttl = None
        context = dict(status='RUNNING_ENV', task_type='osworld', current_step=14, max_steps=15, policy_version='v')
        action = {'type': 'hotkey', 'keys': ['ctrl', 's']}
        consumer._next_action = Mock(return_value=(action, {'latency_ms': 23}))
        consumer.runtime.execute.return_value = {'done': False, 'reward': {'total': 0}}
        grade = {'done': True, 'reward': {'total': 0.75, 'success': False, 'termination_reason': 'max_steps'}}
        consumer.runtime.finish_at_step_limit.return_value = grade
        consumer._final_observation = Mock(return_value={'screen_hash': 'last'})
        consumer._upload_observation = lambda obs, sid: obs
        consumer._destroy = Mock()
        recorded = []
        def store(method, *args):
            if method == 'get_execution_context':
                return context
            if method == 'record_step':
                recorded.append(args)
            return True
        consumer._store_call = store
        consumer._run_episode('t', 'e', 's', 'l')
        consumer.runtime.execute.assert_called_once_with('s', action)
        consumer.runtime.finish_at_step_limit.assert_called_once_with('s')
        consumer._destroy.assert_called_once_with('s')
        self.assertEqual(len(recorded), 1)
        self.assertEqual(recorded[0][2], 14)
        self.assertEqual(recorded[0][4:7], (action, grade['reward'], True))
        self.assertEqual(recorded[0][8:], ({'latency_ms': 23}, {'screen_hash': 'last'}))
        # A real terminal action on the last step has already run postconfig.
        consumer._next_action.return_value = ({'type': 'terminate'}, None)
        consumer.runtime.execute.return_value = {'done': True, 'reward': {'total': 1}}
        consumer._run_episode('t', 'e', 's', 'l')
        consumer.runtime.finish_at_step_limit.assert_called_once()
        # An invalid reply is not a final action and must not trigger scoring.
        consumer._next_action.side_effect = InvalidActionOutputError('invalid desktop-action-v1 output')
        with self.assertRaises(InvalidActionOutputError):
            consumer._run_episode('t', 'e', 's', 'l')
        consumer.runtime.finish_at_step_limit.assert_called_once()
        self.assertFalse(recorded[-1][6])

    def test_osworld_dispatch_selects_controller_before_allocating_ports(self):
        from alvarezgui.consumer import Consumer
        from alvarezgui.node_agent.osworld import OsworldRuntime
        from alvarezgui.node_agent.runtime import SandboxNotFoundError, SandboxState

        for timing, evaluation, stopped in [('reference', 'eval_a', False), ('reference', 'eval_a', True),
                                             ('fast', 'eval_a', False), ('reference', None, False)]:
            with self.subTest(timing=timing, evaluation=evaluation, stopped=stopped):
                consumer = Consumer.__new__(Consumer)
                consumer.runtime_backend = 'osworld'
                consumer.settings = SimpleNamespace(osworld_eval_timing=timing)
                consumer.runtime = Mock(spec=OsworldRuntime)
                if stopped:
                    consumer.runtime.health.return_value.state = SandboxState.STOPPED
                else:
                    consumer.runtime.health.side_effect = SandboxNotFoundError('missing')
                consumer.runtime.initialize_task.return_value = {'instruction': 'edit'}
                consumer._destroy = Mock()
                context = dict(task_type='osworld', eval_id=evaluation, runtime_backend='osworld',
                               status='ALLOCATING', episode_status='ALLOCATING', sandbox_id=None,
                               app_image='osworld:domain/task', instruction='edit')
                # Stop after initialization (as if canceled before acquiring a lease).
                consumer._store_call = lambda method, *args: context if method in (
                    'get_dispatch', 'get_execution_context') else False
                consumer._process({'task_id': 't', 'episode_id': 'e'})
                kwargs = {'reference_timing': True} if timing == 'reference' and evaluation else {}
                consumer.runtime.create.assert_called_once_with('sandbox_t', **kwargs)
                consumer.runtime.initialize_task.assert_called_once_with(
                    'sandbox_t', 'osworld', 'osworld:domain/task', 'edit', **kwargs)

    def test_osworld_reference_keeps_guest_running_only_during_evaluation(self):
        from alvarezgui.consumer import Consumer
        from alvarezgui.model import InferenceResponse

        consumer = Consumer.__new__(Consumer)
        consumer.lease_ttl = None
        consumer.wait_mode = 'pause'
        consumer.settings = SimpleNamespace(model_request_timeout_seconds=1, osworld_eval_timing='reference')
        consumer.runtime = Mock()
        consumer._store_call = lambda method, *args: [] if method == 'recent_actions' else True
        consumer.model_service = Mock()
        consumer.model_service.infer.return_value = InferenceResponse(
            request_id='r', action={'type': 'enter'}, raw_output='{"type":"enter"}',
            model_version='v', latency_ms=1, output_format='desktop-action-v1')
        context = dict(task_type='osworld', task_id='t', episode_id='e', current_step=0,
                       instruction='Do it', policy_version='v', eval_id='eval_a')
        for timing, evaluation, paused in [('reference', 'eval_a', False), ('fast', 'eval_a', True),
                                           ('reference', None, True)]:
            consumer.settings.osworld_eval_timing = timing
            consumer.runtime.reset_mock()
            consumer._next_action({**context, 'eval_id': evaluation}, {'image_uri': 'memory://s'}, 's', 'l')
            self.assertEqual(consumer.runtime.pause.call_count, int(paused))
            self.assertEqual(consumer.runtime.resume.call_count, int(paused))

    def test_repeated_dead_actions_carry_no_prompt_hint(self) -> None:
        # A loop-break hint was tried and removed: it fired 359 times in one evaluation and changed the
        # next action twice, and any hinted completion is off-policy for training.
        from alvarezgui.consumer import Consumer

        consumer = Consumer.__new__(Consumer)
        consumer.lease_ttl = None
        tap = {"type": "tap", "x": 1, "y": 2}
        runtime = Mock()
        runtime.observe.side_effect = lambda _s: {"screen_hash": "h1"}
        runtime.execute.return_value = {"done": False, "reward": {"total": 0.0, "success": False}}
        consumer.runtime = runtime
        consumer._final_observation = Mock(return_value={"image_uri": "memory://x"})
        consumer._upload_observation = Mock(return_value=None)
        consumer._destroy = Mock()
        context = {"status": "RUNNING_ENV", "current_step": 0, "max_steps": 6, "policy_version": "v",
                   "task_id": "t", "episode_id": "e", "eval_id": "eval_x", "run_id": None}
        consumer._store_call = lambda method, *args: context if method == "get_execution_context" else True
        calls: list[tuple[Any, ...]] = []

        def next_action(*args, **kwargs):
            calls.append((args, kwargs))
            context["current_step"] += 1
            return tap, {}

        consumer._next_action = Mock(side_effect=next_action)
        with self.assertRaises(RuntimeOperationError):
            consumer._run_episode("t", "e", "s", "l")
        self.assertGreater(len(calls), 2)  # well past the third dead repeat
        self.assertEqual([kwargs for _, kwargs in calls], [{} for _ in calls])


    def test_finished_episode_destroys_sandbox_even_after_lease_expired(self) -> None:
        # An expired lease is deleted and its task requeued with sandbox_id cleared; skipping destroy then
        # leaked the VM and its /30 until the node hit "no network endpoint available".
        from alvarezgui.consumer import Consumer

        consumer = Consumer.__new__(Consumer)
        consumer.lease_ttl = None
        runtime = Mock()
        runtime.observe.return_value = {"screen_hash": "h1"}
        runtime.execute.return_value = {"done": True, "reward": {"total": 1.0, "success": True}}
        consumer.runtime = runtime
        consumer._final_observation = Mock(return_value={"image_uri": "memory://x"})
        consumer._upload_observation = Mock(return_value=None)
        consumer._next_action = Mock(return_value=({"type": "terminate", "reason": "done"}, {}))
        context = {"status": "RUNNING_ENV", "current_step": 0, "max_steps": 6, "policy_version": "v",
                   "task_id": "t", "episode_id": "e", "eval_id": "eval_x", "run_id": None}
        consumer._store_call = lambda method, *args: (
            context if method == "get_execution_context" else None if method == "validate_lease" else True)
        consumer._run_episode("t", "e", "s", "l")
        runtime.destroy.assert_called_once_with("s")

    def test_replayed_invalid_outputs_remain_rejected_with_evidence(self) -> None:
        for raw in (
            '{\n"type":"tap","x":400, "y":800}\n}',
            '{\n"type":"swipe","x1":100, "y1":800, "x2":400, "y2":800, "duration_ms":0}',
        ):
            with self.subTest(raw=raw), self.assertRaises(InvalidActionOutputError) as caught:
                _parse_action(raw)
            self.assertIn(repr(raw), str(caught.exception))

    def test_eval_serving_parity_for_base_and_trained_on_both_backends(self):
        from PIL import Image
        from alvarezgui.model import InferenceRequest
        from alvarezgui.policy_output import policy_instruction
        from alvarezgui.sglang_adapter import SglangService

        image = Image.new('RGB', (4, 4))
        history = [dict(type='tap', x=i, y=12, foreground='hidden.package') for i in range(16)]
        for space, fmt in [('desktop', 'desktop-thought-action-v1'), ('android', 'thought-action-v1')]:
            req = InferenceRequest(request_id='r', model_version='v', instruction='solve', history=history,
                                   action_space=space, image_uri='data:,', hint='not for eval', max_tokens=777)
            expected = policy_instruction('solve', fmt, history)
            self.assertNotIn('hidden.package', expected)
            self.assertNotIn('Example syntax only', expected)
            self.assertEqual(expected.count('"type":"tap","x":'), 17)
            for trained in (True, False):
                with self.subTest(space=space, trained=trained), tempfile.TemporaryDirectory() as directory:
                    Path(directory, 'config.json').write_text(json.dumps({'model_type': 'qwen3_5_moe'}))
                    if trained:
                        Path(directory, 'policy_config.json').write_text(json.dumps(dict(
                            output_format=fmt, coordinate_space='normalized-1000', history_steps=2,
                            history_outcomes=True, max_tokens=96)))
                    sg = SglangService('v', directory, 'http://unused', output_format=fmt, evaluation=True)
                    hf = PolicyModelService(lambda _: directory, loader=lambda _: (object(), object(), None),
                                            output_format=fmt, evaluation=True)
                    body = sg.body(req, image)
                    self.assertEqual(body['messages'][0]['content'][-1]['text'], expected)
                    self.assertEqual(body['max_tokens'], 256)
                    with patch('alvarezgui.model_service._read_image', return_value=image), patch.object(
                            hf, '_generate', return_value=('{"thought":"Go","type":"enter"}', 0.25)) as generate:
                        hf.infer(req)
                        self.assertEqual(generate.call_args.args[2][0]['content'][-1]['text'], expected)
                        self.assertEqual(generate.call_args.args[3].max_tokens, 256)
                        for raw in ('Next: {"thought":"Go","type":"enter"}',
                                    '{"thought":"Go","type":"enter","type":"enter"}'):
                            generate.return_value = raw, 0.25
                            with self.assertRaises(InvalidActionOutputError) as error:
                                hf.infer(req)
                            self.assertEqual(error.exception.raw_output, raw)

    def test_checkpoint_protocol_controls_prompt_budget_and_strict_parsing(self) -> None:
        from alvarezgui.model import InferenceRequest

        tap = {"type": "tap", "x": 300, "y": 600}
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "policy_config.json").write_text(json.dumps({
                "output_format": "action-v1", "max_tokens": 96, "coordinate_space": "normalized-1000",
            }))
            service = PolicyModelService(lambda _: directory, loader=lambda _: (object(), object(), None))
            request = InferenceRequest(request_id="r", model_version="v", instruction="solve", image_uri="data:,")
            with patch("alvarezgui.model_service._read_image", return_value=object()), patch.object(
                service, "_generate", return_value=(json.dumps(tap), 0.25)
            ) as generate:
                response = service.infer(request)
                self.assertEqual(response.action, tap)
                self.assertEqual(response.output_format, "action-v1")
                self.assertEqual(response.entropy, 0.25)
                self.assertEqual(generate.call_args.args[3].max_tokens, 96)
                self.assertIsNone(request.max_tokens)
                service.infer(request.model_copy(update={"max_tokens": 64}))
                self.assertEqual(generate.call_args.args[3].max_tokens, 64)
                # A valid nested action must not rescue an invalid response.
                generate.return_value = (json.dumps({"action": tap}), 0.25)
                with self.assertRaises(InvalidActionOutputError) as error:
                    service.infer(request)
                self.assertEqual(error.exception.raw_output, generate.return_value[0])
                self.assertEqual(error.exception.output_format, "action-v1")
            service.unload_all()
            self.assertNotIn("v", service.policy_configs)

    def test_unknown_output_format_checkpoint_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "policy_config.json").write_text(json.dumps({
                "output_format": "unsupported-v1", "coordinate_space": "normalized-1000",
            }))
            service = PolicyModelService(lambda _: directory, loader=lambda _: (object(), object(), None))
            with self.assertRaisesRegex(ValueError, "unsupported checkpoint output format"):
                service.load("v")

    def test_http_rejection_preserves_structured_output_evidence(self) -> None:
        from alvarezgui.model import InferenceRequest
        from alvarezgui.model_http import HttpModelService

        body = {"detail": "invalid action", "raw_output": '{"type":"tap","x":1', "output_format": "action-v1"}
        failure = HTTPError("http://model", 422, "invalid", {}, BytesIO(json.dumps(body).encode()))
        with patch("alvarezgui.model_http.urlopen", side_effect=failure):
            with self.assertRaises(InvalidActionOutputError) as error:
                HttpModelService("http://model").infer(InferenceRequest(
                    request_id="r", model_version="v", instruction="solve", image_uri="data:,"))
        self.assertEqual(error.exception.raw_output, body["raw_output"])
        self.assertEqual(error.exception.output_format, body["output_format"])

    def test_public_model_port_retries_only_conflicts_and_stays_in_range(self) -> None:
        import errno
        from alvarezgui.model_service import _bind_public_server

        with patch('alvarezgui.model_service._ModelServer') as bind:
            busy = OSError(errno.EADDRINUSE, 'busy')
            server = Mock()
            bind.side_effect = [busy, server]
            self.assertIs(_bind_public_server('0.0.0.0'), server)
            self.assertEqual([c.args[0][1] for c in bind.call_args_list], [8577, 8578])
            bind.reset_mock()
            bind.side_effect = PermissionError(errno.EACCES, 'denied')
            with self.assertRaises(PermissionError):
                _bind_public_server('0.0.0.0')
            bind.assert_called_once()
            bind.reset_mock()
            bind.side_effect = OSError(errno.EADDRINUSE, 'busy')
            with self.assertRaisesRegex(OSError, '8577-8999'):
                _bind_public_server('0.0.0.0')
            self.assertEqual([c.args[0][1] for c in bind.call_args_list], list(range(8577, 9000)))

    def test_token_guards_every_request_and_ready_file_reports_bound_port(self) -> None:
        import threading
        import time
        from urllib.request import Request, urlopen

        from alvarezgui.model_service import _ModelServer, serve

        service = Mock()
        service.health.return_value = {"loaded_versions": ["v"]}
        servers = []
        real_init = _ModelServer.__init__

        def remember(self, *args, **kwargs):
            real_init(self, *args, **kwargs)
            servers.append(self)

        with tempfile.TemporaryDirectory() as directory, patch.object(_ModelServer, "__init__", remember):
            ready = Path(directory, "ready.json")
            thread = threading.Thread(target=serve, args=(service, "127.0.0.1", 0),
                                      kwargs={"token": "secret-token", "ready_file": ready}, daemon=True)
            thread.start()
            for _ in range(100):
                if ready.exists():
                    break
                time.sleep(0.05)
            port = json.loads(ready.read_text())["port"]
            self.assertGreater(port, 0)
            base = f"http://127.0.0.1:{port}"
            try:
                for request in (Request(f"{base}/health"),
                                Request(f"{base}/health", headers={"Authorization": "Bearer wrong"}),
                                Request(f"{base}/internal/v1/model/infer", data=b"{}", method="POST")):
                    with self.subTest(url=request.full_url), self.assertRaises(HTTPError) as rejected:
                        urlopen(request, timeout=5)
                    self.assertEqual(rejected.exception.code, 401)
                service.infer.assert_not_called()
                with urlopen(Request(f"{base}/health", headers={"Authorization": "Bearer secret-token"}),
                             timeout=5) as response:
                    self.assertEqual(json.loads(response.read()), {"loaded_versions": ["v"]})
            finally:
                servers[0].shutdown()
                thread.join(timeout=5)

    def test_http_client_sends_bearer_token_only_when_configured(self) -> None:
        from alvarezgui.model import InferenceRequest
        from alvarezgui.model_http import HttpModelService

        reply = Mock()
        reply.__enter__ = Mock(return_value=reply)
        reply.__exit__ = Mock(return_value=False)
        reply.read.return_value = json.dumps({"request_id": "r", "action": {"type": "back"}, "raw_output": "x",
                                              "model_version": "v", "latency_ms": 1}).encode()
        request = InferenceRequest(request_id="r", model_version="v", instruction="i", image_uri="data:,")
        for token, expected in ((None, None), ("abc", "Bearer abc")):
            with self.subTest(token=token), patch("alvarezgui.model_http.urlopen", return_value=reply) as opened:
                HttpModelService("http://model", token=token).infer(request)
                self.assertEqual(opened.call_args.args[0].get_header("Authorization"), expected)

    def test_generation_uses_model_family_processor_options(self) -> None:
        from alvarezgui.model import InferenceRequest

        request = InferenceRequest(request_id="r", model_version="v", instruction="i", image_uri="data:,", max_tokens=8)
        service = PolicyModelService(lambda _: "unused")
        from contextlib import nullcontext

        service.torch = SimpleNamespace(inference_mode=nullcontext)
        for model_type, template, generate in (
            ("minicpmv4_7", {"downsample_mode": "16x", "max_slice_nums": 36, "enable_thinking": False},
             {"downsample_mode": "16x"}),
            ("qwen3_vl", {}, {}),
        ):
            with self.subTest(model_type=model_type):
                class Inputs(dict):
                    input_ids = [[1, 2]]

                    def to(self, _device):
                        return self

                inputs = Inputs(input_ids=[[1, 2]])
                processor = Mock()
                processor.apply_chat_template.return_value = inputs
                processor.batch_decode.return_value = ['{"type":"back"}']
                model = Mock(config=SimpleNamespace(model_type=model_type))
                model.generate.return_value = SimpleNamespace(sequences=[[1, 2, 3]], scores=())
                self.assertEqual(service._generate(model, processor, [], request), ('{"type":"back"}', None))
                kwargs = processor.apply_chat_template.call_args.kwargs
                self.assertEqual({k: v for k, v in kwargs.items()
                                  if k not in {"tokenize", "add_generation_prompt", "return_dict", "return_tensors"}},
                                 template)
                self.assertEqual(model.generate.call_args.kwargs,
                                 {"max_new_tokens": 8, "do_sample": False, **generate, **inputs,
                                  "output_scores": True, "return_dict_in_generate": True})
                self.assertEqual(processor.batch_decode.call_args.args[0], [[3]])
        with self.assertRaisesRegex(ValueError, "unsupported model architecture"):
            service._generate(Mock(config=SimpleNamespace(model_type="llava")), Mock(), [], request)

    def test_load_checkpoint_factory_and_instance_load_are_distinct(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory)
            with patch.object(PolicyModelService, "_model", return_value=(object(), object())) as load:
                service = PolicyModelService.load_checkpoint(checkpoint, "model-v1")
            load.assert_called_once_with("model-v1")
            self.assertEqual(service.max_loaded, 1)


if __name__ == "__main__":
    unittest.main()
