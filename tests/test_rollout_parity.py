import json
import math
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
from PIL import Image

from alvarezgui.consumer import Consumer
from alvarezgui.model_families import MINICPM_V_4_7, QWEN3_5_MOE, QWEN3_VL
from alvarezgui.policy_training import (_masked_batch, _rollout_image_device, _rollout_parity,
                                        _sample_token_logprobs)
from alvarezgui.sglang_adapter import SglangService
from alvarezgui.training_agent import TrainingAgent


def test_image_device_only_for_verified_sglang_policy():
    torch = pytest.importorskip('torch')
    cuda = torch.device('cuda:1')
    for algorithm in ('grpo', 'dr_grpo', 'dapo', 'gigpo'):
        assert _rollout_image_device(algorithm, 'sglang', QWEN3_5_MOE, cuda) == 'cuda:1'
    for family in (QWEN3_VL, MINICPM_V_4_7):
        assert _rollout_image_device('grpo', 'sglang', family, cuda) is None
    for backend in ('hf', None):
        assert _rollout_image_device('grpo', backend, QWEN3_5_MOE, cuda) is None
    assert _rollout_image_device('sft', 'sglang', QWEN3_5_MOE, cuda) is None
    assert _rollout_image_device('grpo', 'sglang', QWEN3_5_MOE, torch.device('cpu')) is None


def test_cuda_resize_applies_to_old_and_current_even_without_trace(tmp_path):
    torch = pytest.importorskip('torch')
    image = tmp_path / 'frame.png'
    Image.new('RGB', (5, 7)).save(image)
    row = dict(image=str(image), conversations=[dict(role='user', content='Next'),
                                               dict(role='assistant', content='Stop')])
    calls = []

    class Batch(dict):
        input_ids = property(lambda self: self['input_ids'])

    def template(messages, *, add_generation_prompt, enable_thinking, processor_kwargs=None, **kwargs):
        assert enable_thinking is False
        calls.append((add_generation_prompt, processor_kwargs))
        ids = [1] if add_generation_prompt else [1, 2]
        return Batch(input_ids=torch.tensor([ids]), pixel_values=SimpleNamespace(is_cuda=bool(processor_kwargs)))

    processor = SimpleNamespace(apply_chat_template=template)
    for old in (False, True):
        if old:
            row['old_token_logprobs'] = [-0.1]
        _, labels = _masked_batch(processor, row, torch, family=QWEN3_5_MOE, image_device='cuda:1')
        assert labels.tolist() == [[-100, 2]]
    _masked_batch(processor, row, torch, family=QWEN3_5_MOE)
    resize = {'images_kwargs': {'device': 'cuda:1'}}
    assert calls == [(False, resize), (True, resize)] * 2 + [(False, None), (True, None)]
    processor.apply_chat_template = Mock(return_value=Batch(pixel_values=torch.zeros(1)))
    with pytest.raises(RuntimeError, match='ignored the requested CUDA device'):
        _masked_batch(processor, row, torch, family=QWEN3_5_MOE, image_device='cuda:1')


@pytest.mark.parametrize('canonical,sampled', [([3], [1, 2]), ([1, 2], [3]), ([1, 2], [4, 5])])
@pytest.mark.parametrize('replay', [False, True])
def test_qwen_restores_exact_sampled_bpe_for_old_and_current(tmp_path, canonical, sampled, replay):
    torch = pytest.importorskip('torch')
    from alvarezgui.model import rollout_input_digest
    from alvarezgui.route_replay import load_routes, save_routes
    from alvarezgui.model import RolloutTrace
    import base64

    image = Image.new('RGB', (4, 5))
    path = tmp_path / 'frame.png'
    image.save(path)
    # 3 and 1,2 both decode to 'ab'; 4,5 are a different split with the same length.
    prefix, eos, suffix = [7, 6], 8, [9]
    sampled = sampled + [eos]
    trace = RolloutTrace(input_digest=rollout_input_digest('Next', image), token_ids=sampled,
                         logprobs=[-0.2] * len(sampled))
    if replay:
        np = pytest.importorskip('numpy')
        routes = np.tile(np.arange(8, dtype='<i4'), (len(prefix) + len(sampled) - 1, 40, 1))
        trace.route_key = save_routes(tmp_path, trace, prefix, base64.b64encode(routes.tobytes()).decode())
    row = dict(image=str(path), conversations=[dict(role='user', content='Next'),
                                              dict(role='assistant', content='ab')],
               rollout_trace=trace.model_dump())
    pixels = SimpleNamespace(is_cuda=True)

    class Batch(dict):
        input_ids = property(lambda self: self['input_ids'])

    def template(messages, add_generation_prompt, **kwargs):
        ids = prefix if add_generation_prompt else prefix + canonical + [eos] + suffix
        return Batch(input_ids=torch.tensor([ids]), attention_mask=torch.ones((1, len(ids)), dtype=torch.long),
                     mm_token_type_ids=torch.tensor([[1] + [0] * (len(ids) - 1)]), pixel_values=pixels)

    def decode(ids, **kwargs):
        return '\n' if ids == suffix else 'ab'

    processor = SimpleNamespace(apply_chat_template=template, tokenizer=SimpleNamespace(
        pad_token_id=10, eos_token_id=eos, all_special_ids=[7, 8, 10], vocab_size=10, decode=decode))
    changed = dict(row, rollout_trace=dict(row['rollout_trace'], input_digest='0' * 64))
    original, _ = _masked_batch(processor, changed, torch, family=QWEN3_5_MOE, image_device='cuda:0')
    assert original.input_ids.tolist() == [prefix + canonical + [eos] + suffix]
    assert not changed['_tokens_match']
    for _ in range(2):  # No preprocessing cache: the second call already has old_token_logprobs.
        batch, labels = _masked_batch(processor, row, torch, family=QWEN3_5_MOE, image_device='cuda:0')
        assert batch.input_ids.tolist() == [prefix + sampled + suffix]
        assert labels.tolist() == [[-100, -100] + sampled + suffix]
        assert batch['attention_mask'].tolist() == [[1] * labels.shape[1]]
        assert batch['mm_token_type_ids'].tolist() == [[1] + [0] * (labels.shape[1] - 1)]
        assert batch['pixel_values'] is pixels
        assert row['_tokens_match']
        if replay:
            assert load_routes(tmp_path, row, batch.input_ids, labels).shape == routes.shape
        row['old_token_logprobs'] = trace.logprobs + [-1.0]
    parity = _rollout_parity([row])
    assert parity['parity_tokens'] == len(sampled) and parity['parity_k3'] == 0
    assert parity['parity_restored_rows'] == 1


@pytest.mark.parametrize('sampled,answer,rendered', [
    ([1, 2, 8], 'ac', [3, 8, 9]),  # Neither decoding matches the stored answer.
    ([1, 2, 8], 'ab', [4, 8, 9]),  # Template rendered different text.
    ([4, 8], 'ab', [3, 8, 9]),     # Sample decoded different text.
    ([1, 2], 'ab', [3, 8, 9]),     # No sampled EOS.
    ([1, 2, 8], 'ab', [3, 9]),     # No template EOS.
    ([1, 2, 8], 'ab', [3, 8, 4]),  # Not just a template suffix.
    ([7, 1, 2, 8], 'ab', [3, 8, 9]),
    ([99, 1, 2, 8], 'ab', [3, 8, 9]),
])
def test_qwen_never_repairs_unverified_tokens(sampled, answer, rendered):
    torch = pytest.importorskip('torch')
    from alvarezgui.policy_training import _restore_sampled_ids

    def decode(ids, **kwargs):
        return ''.join({1: 'a', 2: 'b', 3: 'ab', 4: 'c', 9: '\n'}.get(i, '') for i in ids)

    tokenizer = SimpleNamespace(eos_token_id=8, pad_token_id=0, all_special_ids=[7, 8], vocab_size=10, decode=decode)
    batch = SimpleNamespace(input_ids=torch.tensor([[6] + rendered]))
    assert not _restore_sampled_ids(batch, 1, tokenizer, SimpleNamespace(token_ids=sampled), answer, torch)
    assert batch.input_ids.tolist() == [[6] + rendered]


def test_sglang_rollout_to_cpu_parity(tmp_path):
    torch = pytest.importorskip('torch')
    image = tmp_path / 'screen.png'
    Image.new('RGB', (3, 4)).save(image)
    (tmp_path / 'config.json').write_text(json.dumps({'model_type': 'minicpmv4_7'}))
    (tmp_path / 'policy_config.json').write_text(json.dumps({
        'output_format': 'action-v1', 'coordinate_space': 'normalized-1000',
    }))
    worker = Consumer.__new__(Consumer)
    worker.lease_ttl = worker.wait_mode = None
    worker.settings = SimpleNamespace(model_request_timeout_seconds=1)
    worker.runtime = Mock()
    worker._store_call = lambda method, *args: [] if method == 'recent_actions' else True
    worker.model_service = SglangService('v', str(tmp_path), 'http://unused')
    context = dict(current_step=0, max_steps=5, policy_version='v', task_id='t', episode_id='e',
                   instruction='Do it.', run_id='r', temperature=1)
    reply = {'message': {'content': '{"type":"home"}'}, 'response_token_ids': [1, 0],
             'logprobs': {'content': [{'logprob': -math.log(2)}, {'logprob': -math.log(2)}]}}
    with patch('alvarezgui.sglang_adapter.urlopen') as http:
        http.return_value.__enter__.return_value.read.return_value = json.dumps({'choices': [reply]}).encode()
        def step(**changes):
            return worker._next_action({**context, **changes}, {'image_uri': image.as_uri()}, 's', 'l')
        action, output = step()
        assert json.loads(http.call_args.args[0].data)['return_token_ids']
        assert 'rollout_trace' not in step(run_id=None, eval_id='eval')[1]
        assert 'return_token_ids' not in json.loads(http.call_args.args[0].data)
        assert 'rollout_trace' not in step(temperature=0.5)[1]
    cp = MagicMock()
    cp.download.side_effect = lambda uri, path: path.write_bytes(image.read_bytes())
    (tmp_path / 'r/round-0').mkdir(parents=True)
    run = dict(run_id='r', algorithm='grpo', base_model=str(tmp_path), config={'max_steps': 5})
    records = [dict(step_id=0, done=True, action=action, model_output=output)]
    rollouts = [dict(group_id='g', episode_id=str(i), instruction='Do it.', outcome=state,
                     reward_total=i, step_records=records) for i, state in enumerate(['unsuccessful', 'success'])]
    row = TrainingAgent(cp, work_root=tmp_path).rows(run, 0, rollouts)[0]

    class Batch(dict):
        input_ids = property(lambda self: self['input_ids'])

    def template(messages, add_generation_prompt, **kwargs):
        ids = [0] if add_generation_prompt else [0, 1, 0, 1]  # Extra training-only suffix
        return Batch(input_ids=torch.tensor([ids]))

    tokenizer = SimpleNamespace(pad_token_id=9, decode=lambda ids, **kw: '\n' if ids == [1] else 'text')
    processor = SimpleNamespace(apply_chat_template=template, tokenizer=tokenizer)

    def score(**changes):
        sample = dict(row, **changes)
        _, labels = _masked_batch(processor, sample, torch, family=worker.model_service.family)
        sample['old_token_logprobs'] = _sample_token_logprobs(torch, torch.zeros((1, 4, 2)), labels).tolist()
        return sample

    trace = output['rollout_trace']
    matched = score()
    assert matched['_input_digest'] == trace['input_digest']
    changed = score(conversations=[{'role': 'user', 'content': 'wrong'}, row['conversations'][1]])
    wrong = score(rollout_trace=dict(trace, token_ids=[0, 1]))
    short = score(rollout_trace=dict(trace, token_ids=[1], logprobs=[-1]))
    invalid = score(rollout_trace=dict(trace, logprobs=[-1, float('nan')]))
    huge = score(rollout_trace=dict(trace, logprobs=[-1000, -1]))
    Image.new('RGB', (3, 4), 'red').save(row['image'])
    result = _rollout_parity([matched, changed, score(), wrong, short, invalid, {}])
    assert result['parity_tokens'] == 2 and result['parity_k3'] < 1e-12
    assert result['parity_matched_rows'] == 1
    assert result['parity_missing_rows'] == result['parity_token_mismatches'] == 2
    assert result['parity_input_mismatches'] == 2
    assert 'parity_k3' not in _rollout_parity([{}])
    assert 'parity_k3' not in _rollout_parity([huge])
    assert _rollout_parity([huge])['parity_max_abs'] == pytest.approx(1000 - math.log(2))
