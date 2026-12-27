import base64
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from alvarezgui import route_replay as rr
from alvarezgui.h800_launcher import H800Launcher
from alvarezgui.model import InferenceRequest, InvalidActionOutputError, RolloutTrace
from alvarezgui.registry import TrainingRunRequest
from alvarezgui.sglang_adapter import ResidentService, SglangService

CONFIG = dict(model_type='qwen3_5_moe', text_config=dict(num_hidden_layers=40, num_experts=256,
                                                      num_experts_per_tok=8))


def encoded(first=0):
    np = pytest.importorskip('numpy')
    ids = np.tile(np.arange(8, dtype='<i4'), (3, 40, 1))
    ids[0, 0, 0] = first
    ids[-1, -1] += 200
    return base64.b64encode(ids.tobytes()).decode()


def sample(tmp_path):
    torch = pytest.importorskip('torch')
    trace = RolloutTrace(input_digest='a'*64, token_ids=[3, 4], logprobs=[-1., -2.])
    trace.route_key = rr.save_routes(tmp_path, trace, [1, 2], encoded(255))
    row = dict(rollout_trace=trace.model_dump(), _input_digest=trace.input_digest, _tokens_match=True)
    return row, torch.tensor([[1, 2, 3, 4, 5]]), torch.tensor([[-100, -100, 3, 4, 5]])


def test_flat_memory_rollout_preserves_trace_and_next_prompt(tmp_path):
    from alvarezgui import working_memory as wm
    from alvarezgui.model import rollout_input_digest
    from alvarezgui.policy_training import check_memory_target, validate_rows
    from alvarezgui.training_agent import TrainingAgent, rollout_metrics

    vocab = pytest.importorskip('tokenizers')
    tok = vocab.Tokenizer(vocab.models.WordLevel({'[UNK]': 0}, unk_token='[UNK]'))
    tok.save(str(tmp_path / 'tokenizer.json'))
    (tmp_path / 'config.json').write_text(json.dumps(CONFIG))
    policy = dict(output_format=wm.FORMAT, history_steps=16, memory_profile=wm.GATED,
                  coordinate_space='normalized-1000')
    (tmp_path / 'policy_config.json').write_text(json.dumps(policy))
    image = Image.new('RGB', (2, 2))
    service = SglangService('v', str(tmp_path), 'http://unused', route_dir=tmp_path / 'routes')
    req = InferenceRequest(request_id='e-0', model_version='v', image_uri='memory://screen',
                           instruction='A', temperature=1, trace_rollout=True)
    raw = '{"thought":"Saved.","memory_update":{"progress":"Saved."},"type":"back"}'
    choice = dict(message={'content': raw}, response_token_ids=[3, 4], prompt_token_ids=[1, 2],
                  logprobs=dict(content=[dict(logprob=-1), dict(logprob=-2)]))
    with patch('alvarezgui.sglang_adapter.urlopen') as http, patch('alvarezgui.sglang_adapter._read_image', return_value=image):
        http.return_value.__enter__.return_value.read.return_value = json.dumps(
            dict(choices=[choice], sglext=dict(routed_experts=encoded()))).encode()
        reply = service.infer(req)
    assert reply.raw_output == raw and reply.memory_normalized
    action = dict(reply.action)
    memory = wm.apply({}, action.pop('memory_update'))
    trace = reply.rollout_trace.model_dump()
    assert trace['token_ids'] == [3, 4] and trace['logprobs'] == [-1., -2.] and trace['route_key']
    steps = [dict(step_id=0, done=False, action=action, model_output=dict(output_format=wm.FORMAT,
             raw_output=raw, memory_after=memory, rollout_trace=trace, memory_normalized=True)),
             dict(step_id=1, done=True, action={'type': 'back'}, model_output=dict(output_format=wm.FORMAT,
             raw_output='{"thought":"Return.","memory_update":{},"type":"back"}'))]
    win = dict(episode_id='e', instruction='A', group_id='g', outcome='success', reward_total=1,
               step_records=steps, steps=2)
    rollouts = [win, dict(win, episode_id='f', outcome='unsuccessful', reward_total=0, step_records=[], steps=0)]
    assert rollout_metrics(rollouts)['rollout/flat_set_rate'] == .5
    run = dict(run_id='run_x', algorithm='dr_grpo', config={'max_steps': 50})
    rows = TrainingAgent(MagicMock(), work_root=tmp_path).rows(run, 0, rollouts, str(tmp_path))
    validate_rows(rows, wm.FORMAT, 'dr_grpo')
    check_memory_target(rows[0], tok)
    assert rows[0]['conversations'][-1]['content'] == raw and rows[0]['rollout_trace'] == trace
    assert rollout_input_digest(rows[0]['conversations'][0]['content'], image) == trace['input_digest']
    next_req = req.model_copy(update={'history': [action], 'memory': memory})
    assert rows[1]['conversations'][0]['content'] == service.body(next_req, image)['messages'][0]['content'][1]['text']


def test_route_capture_and_hot_swap(tmp_path):
    (tmp_path / 'config.json').write_text(json.dumps(CONFIG))
    (tmp_path / 'policy_config.json').write_text(json.dumps(dict(output_format='action-v1',
                                                                coordinate_space='normalized-1000')))
    image = tmp_path / 'screen.png'
    Image.new('RGB', (2, 2)).save(image)
    service = ResidentService(SglangService('v', str(tmp_path), 'http://unused', route_dir=tmp_path / 'routes'))
    req = InferenceRequest(request_id='r', model_version='next', image_uri=image.as_uri(),
                           instruction='A', temperature=1, trace_rollout=True)
    choice = dict(message={'content': '{"type":"home"}'}, response_token_ids=[3, 4], prompt_token_ids=[1, 2],
                  logprobs=dict(content=[dict(logprob=-1), dict(logprob=-2)]))
    result = dict(choices=[choice], sglext=dict(routed_experts=encoded()))
    with patch('alvarezgui.sglang_adapter.urlopen') as http:
        response = http.return_value.__enter__.return_value
        response.read.return_value = b'{"success":true}'
        service.swap('next', str(tmp_path))
        response.read.return_value = json.dumps(result).encode()
        reply = service.infer(req)
        assert json.loads(http.call_args.args[0].data)['return_routed_experts']
        assert (tmp_path / 'routes' / reply.rollout_trace.route_key).stat().st_size == 3 * 40 * 8
        assert service.infer(req.model_copy(update={'trace_rollout': False})).rollout_trace is None
        assert 'return_routed_experts' not in json.loads(http.call_args.args[0].data)
        choice['message']['content'] = 'invalid action'
        response.read.return_value = json.dumps(result).encode()
        with pytest.raises(InvalidActionOutputError) as error:
            service.infer(req)
        assert error.value.rollout_trace == reply.rollout_trace
        response.read.return_value = json.dumps({'choices': [choice]}).encode()
        with pytest.raises(RuntimeError, match='capture failed'):
            service.infer(req)


@pytest.mark.parametrize('replay', [False, True])
def test_legacy_consumer_sidecar(tmp_path, replay):
    (tmp_path / 'config.json').write_text(json.dumps(CONFIG))
    (tmp_path / 'policy_config.json').write_text(json.dumps(dict(output_format='action-v1',
                                                                coordinate_space='normalized-1000')))
    image = tmp_path / 'screen.png'
    Image.new('RGB', (2, 2)).save(image)
    traces = tmp_path / 'traces'
    service = ResidentService(SglangService('v', str(tmp_path), 'http://unused', trace_dir=traces,
                                            route_dir=tmp_path / 'routes' if replay else None))
    req = InferenceRequest(request_id='episode_a-0', model_version='next', image_uri=image.as_uri(),
                           instruction='A', temperature=1)
    answer = '{"type":"home"}'
    choice = dict(message={'content': answer}, response_token_ids=[3, 4], prompt_token_ids=[1, 2],
                  logprobs=dict(content=[dict(logprob=-1), dict(logprob=-2)]))
    row = dict(episode_id='episode_a', step_id=0, conversations=[dict(content=answer)])
    with patch('alvarezgui.sglang_adapter.urlopen') as http:
        response = http.return_value.__enter__.return_value
        response.read.return_value = b'{"success":true}'
        service.swap('next', str(tmp_path))
        response.read.return_value = json.dumps(dict(choices=[choice], sglext=dict(routed_experts=encoded()))).encode()
        reply = service.infer(req)
        body = json.loads(http.call_args.args[0].data)
        assert body['return_token_ids'] and bool(body.get('return_routed_experts')) == replay
        rr.attach_traces(traces, 'next', [row])
        assert row['rollout_trace'] == reply.rollout_trace.model_dump(exclude_none=True)
        assert bool(row['rollout_trace'].get('route_key')) == replay
        for version, raw in [('v', answer), ('next', 'wrong')]:
            with pytest.raises(rr.RouteReplayError, match='missing'):
                rr.attach_traces(traces, version, [dict(row, conversations=[dict(content=raw)])])
        choice['message']['content'] = 'invalid'
        response.read.return_value = json.dumps(dict(choices=[choice], sglext=dict(routed_experts=encoded()))).encode()
        with pytest.raises(InvalidActionOutputError):
            service.infer(req)
        rr.attach_traces(traces, 'next', [dict(row, conversations=[dict(content='invalid')])])


def test_route_shape_id_integrity_and_alignment(tmp_path):
    row, inputs, labels = sample(tmp_path)
    trace = RolloutTrace.model_validate(row['rollout_trace'])
    for bad in (encoded(1), encoded(256), encoded(-1), encoded()[:-4], None):
        with pytest.raises(ValueError):
            rr.save_routes(tmp_path, trace, [1, 2], bad)
    ids = rr.load_routes(tmp_path, row, inputs, labels)
    assert ids.shape == (3, 40, 8) and ids[0, 0, 0] == 255 and ids[2, 39, 7] == 207
    for k in (0, 2):
        changed = inputs.clone()
        changed[0, k] += 1
        with pytest.raises(ValueError):
            rr.load_routes(tmp_path, row, changed, labels)
    for bad in ({'_tokens_match': False}, {'_input_digest': '0'*64}, {'rollout_trace': {}},
                {'rollout_trace': dict(row['rollout_trace'], route_key='../unknown')}):
        with pytest.raises(ValueError):
            rr.load_routes(tmp_path, {**row, **bad}, inputs, labels)
    path = tmp_path / trace.route_key
    path.write_bytes(bytes(path.stat().st_size))
    with pytest.raises(ValueError, match='checksum'):
        rr.load_routes(tmp_path, row, inputs, labels)


def test_forced_router_and_expert_gradients_with_checkpointing(tmp_path):
    torch = pytest.importorskip('torch')
    from torch.utils.checkpoint import checkpoint
    row, inputs, labels = sample(tmp_path)

    class Gate(torch.nn.Module):
        def forward(self, x):
            logits = x.expand(5, 256)
            scores, indices = logits.softmax(-1).topk(8)
            return logits, scores / scores.sum(-1, keepdim=True), indices

    layers = [SimpleNamespace(mlp=SimpleNamespace(gate=Gate())) for _ in range(40)]
    model = SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace(layers=layers)))
    x = torch.linspace(-1., 1., 256, requires_grad=True)
    experts = torch.arange(256., requires_grad=True)
    calls = []

    def forward(x, experts):
        result = []
        for layer in layers:
            _, weights, ids = layer.mlp.gate(x)
            result.append((weights[:3] * experts[ids[:3]]).sum())
        calls.append(ids.detach().clone())
        return torch.stack(result).mean()

    with rr.replay(model, tmp_path, row, inputs, labels):
        reference = torch.autograd.grad(forward(x, experts), (x, experts))
        loss = checkpoint(forward, x, experts, use_reentrant=True)
        loss.backward()
    assert len(calls) == 3 and all(torch.equal(calls[0], ids) for ids in calls)
    assert calls[0][2].tolist() == list(range(200, 208))  # last predictor
    assert torch.equal(calls[0][3:], layers[-1].mlp.gate(x)[2][3:])  # EOS + template suffix
    for actual, expected in zip((x.grad, experts.grad), reference):
        torch.testing.assert_close(actual, expected)
        assert actual.isfinite().all() and actual.abs().sum() > 0
    assert experts.grad[200] > 0 and experts.grad[250] == 0
    assert not any(layer.mlp.gate._forward_hooks for layer in layers)
    with pytest.raises(rr.RouteReplayError, match='all MoE gates'):
        with rr.replay(model, tmp_path, row, inputs, labels):
            layers[0].mlp.gate(x)
    assert not any(layer.mlp.gate._forward_hooks for layer in layers)


def test_invalid_action_http_preserves_replay_key(tmp_path):
    from io import BytesIO
    from urllib.error import HTTPError
    from alvarezgui.model_http import HttpModelService

    row, _, _ = sample(tmp_path)
    body = dict(detail='invalid', raw_output='bad action', rollout_trace=row['rollout_trace'])
    req = InferenceRequest(request_id='r', model_version='v', image_uri='data:,', instruction='A',
                           temperature=1, trace_rollout=True)
    failure = HTTPError('http://unused', 422, 'invalid', {}, BytesIO(json.dumps(body).encode()))
    with patch('alvarezgui.model_http.urlopen', side_effect=failure), pytest.raises(InvalidActionOutputError) as err:
        HttpModelService('http://unused').infer(req)
    assert err.value.rollout_trace.model_dump() == row['rollout_trace']


def test_resident_invalid_routes_fail_instead_of_restarting(tmp_path):
    from alvarezgui.h800_launcher import run_pod
    work = tmp_path / 'round-0'
    work.mkdir()
    config = dict(route_replay=True, learning_rate=1e-6, epochs=1, gradient_accumulation=1,
                  clip_epsilon=.2, group_size=2)
    spec = dict(run=dict(run_id='run_test', algorithm='grpo', config=config), rollout_backend='sglang',
                sampling_temperature=1, base_model='/model', dataset='x', output_dir='unused')
    (work / 'spec.json').write_text(json.dumps(spec))
    with patch('alvarezgui.policy_training.load_dataset', return_value=[{}]), \
            patch('alvarezgui.policy_training.train', side_effect=rr.RouteReplayError('checksum')) as train, \
            pytest.raises(rr.RouteReplayError):
        run_pod(work)
    assert train.call_args.kwargs['route_dir'] == tmp_path / 'routes'
    launcher = MagicMock()
    assert not H800Launcher.trained_resident(launcher, 'run_test', tmp_path, work)
    launcher.fail.assert_called_once()
    launcher.restart_online_pod.assert_not_called()


def test_replay_opt_in_and_run_scope(tmp_path):
    args = dict(algorithm='grpo', base_model='base', environment_version='e', reward_version='r')
    for options in ({'batch_size': 2}, {'temperature': .5}, {}):
        with pytest.raises(ValueError, match='route_replay'):
            TrainingRunRequest(**args, dataset_version='offline' if not options else None,
                               config={'route_replay': True, **options})
    with pytest.raises(ValueError, match='route_replay'):
        TrainingRunRequest(**dict(args, algorithm='sft'), dataset_version='sft', config={'route_replay': True})
    with pytest.raises(ValueError, match='route_replay'):
        rr.check_config(dict(CONFIG, text_config={}))
    spec = {'sglang_args': ['--tp-size', '2']}
    H800Launcher._configure_replay({}, tmp_path / 'round-0', spec)
    assert spec == {'sglang_args': ['--tp-size', '2']}
    H800Launcher._configure_replay({'config': {'route_replay': True}}, tmp_path / 'round-1', spec)
    assert spec['route_dir'] == str(tmp_path / 'routes')
    assert spec['sglang_args'] == ['--tp-size', '2', '--enable-return-routed-experts']
