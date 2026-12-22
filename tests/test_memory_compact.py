"""Memory v2 changes prompt projection and SFT only; the action wire format is unchanged."""
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from PIL import Image

from alvarezgui import working_memory as wm
from alvarezgui.model import InferenceRequest
from alvarezgui.model_service import PolicyModelService
from alvarezgui.policy_output import history_steps, policy_instruction
from alvarezgui.policy_training import (DatasetValidationError, _action_start, _sft_sample_losses,
                                        _structured_loss_weights, train, validate_rows)
from alvarezgui.sglang_adapter import SglangService
from alvarezgui.trajectory import TrajectoryDataset, assemble
from scripts.build_teacher_dataset import build


def test_source_progress_and_resolution():
    first = 'expenses.jpg lists Lunch $20.50 Food; Shoes $14.20 Clothes.'
    state = wm.apply({}, wm.structured_update(first + ' Go home.', {}))
    assert state == {'source_1': first}
    assert wm.structured_update(first, state) == {}
    assert wm.structured_update('Tap Save to finish.', state) == {}
    state = wm.apply(state, wm.structured_update('Name entered. Type the amount.', state))
    state = wm.apply(state, wm.structured_update('Amount entered.', state))
    assert state == {'source_1': first, 'progress': 'Amount entered.'}
    state = wm.apply(state, wm.structured_update('The tap missed the field.', state))
    assert 'blocker' in state and not wm.structured_update('Tap the field.', state)
    assert wm.structured_update('Blank form with Name focused.', state) == {'delete': ['blocker']}
    assert wm.source_excerpt('First note content: Alpha012345XYZ. Go back.') == 'Alpha012345XYZ'
    assert wm.source_excerpt('Type Alpha012345XYZ into the editor.') is None


def test_compact_trajectory_roundtrip(tmp_path):
    pic = tmp_path / 'frame.png'
    Image.new('RGB', (8, 8)).save(pic)
    eid = 'VlcCreatePlaylist:7'
    raw = []
    for i in range(12):
        last = i == 11
        act = {'type': 'terminate', 'reason': 'done'} if last else {'type': 'tap', 'x': i, 'y': 42}
        raw.append(dict(id=f'{eid}:{i}', group_id='VlcCreatePlaylist', episode_id=eid, step_id=i,
                        image=str(pic), app_image='android_world:' + eid, source='gpt-teacher',
                        thought=f'Item {i} saved.', mistake=i == 4, done=last, reward=dict(success=last, total=float(last)),
                        conversations=[dict(role='user', content='Check.'), dict(role='assistant', content=json.dumps(act))]))
    _, original, _ = build({eid: raw}, 8, False, preserve_thought=True)
    qc = dict(dataset_version='compact', policy_version='test', round_id=None, added=[dict(episode_id=eid)],
              replay_pool={'selected': {}}, corrections={}, base=dict(model=None, dataset_version='source'))
    data = assemble({eid: raw}, {eid: original}, original, qc, {}, tmp_path)
    data.sampling[1]['sft_supervision'] = 'action_only'
    data.enable_memory(profile=wm.COMPACT)
    rows = data.export(tmp_path)
    assert len(rows) == 11 and rows[0]['memory'] == {} and rows[2]['memory']['progress'] == 'Item 0 saved.'
    assert rows[4]['memory']['progress'] == 'Item 3 saved.'  # skipped mistake at step 4
    assert json.loads(rows[-1]['conversations'][-1]['content'])['memory_update'] == {}
    assert len(rows[-1]['history']) == 11
    prompt = rows[-1]['conversations'][0]['content']
    assert 'Item 8 saved.' not in prompt and 'Item 9 saved.' in prompt
    assert '"x":2,' not in prompt and '"x":3,' in prompt
    assert validate_rows(rows, wm.FORMAT, 'sft') == (False, 16)
    with pytest.raises(DatasetValidationError, match='disagree'):
        validate_rows([rows[0], dict(rows[1], memory_profile=None)], wm.FORMAT, 'sft')
    with pytest.raises(DatasetValidationError, match='prompt'):
        validate_rows([dict(rows[0], memory_profile=None)], wm.FORMAT, 'sft')
    qc.update(rows=len(rows), output_format=wm.FORMAT, memory_profile=wm.COMPACT)
    for name, text in data.files(qc, rows).items():
        (tmp_path/'compact'/name).write_text(text)
    (tmp_path/'compact/qc.json').write_text(json.dumps(qc))
    restored = TrajectoryDataset.load(tmp_path/'compact')
    assert restored.export(tmp_path) == rows
    with pytest.raises(ValueError, match='replay memory profile'):
        TrajectoryDataset().inherit(restored, {eid})


def test_compact_online_rollout_uses_checkpoint_prompt(tmp_path):
    from alvarezgui.training_agent import TrainingAgent
    policy = dict(output_format=wm.FORMAT, memory_profile=wm.COMPACT, history_steps=16)
    (tmp_path/'policy_config.json').write_text(json.dumps(policy))
    steps = [dict(step_id=i, action=dict(type='back', thought=f'seen{i}'), done=False,
                  model_output=dict(memory_after={'progress': str(i)}, raw_output=json.dumps(
                      dict(thought=f'seen{i}', memory_update={}, type='back')))) for i in range(10)]
    rollout = dict(episode_id='e', group_id='g', reward_total=1, instruction='Check.', step_records=steps)
    agent = SimpleNamespace(work_root=tmp_path, cp=Mock(), log=Mock())
    run = dict(run_id='run', algorithm='grpo', config={'max_steps': 10})
    with patch('alvarezgui.training_agent.step_advantages', return_value={('e', 9): (1., 1.)}):
        row, = TrainingAgent.rows(agent, run, 1, [rollout], str(tmp_path))
    assert row['memory_profile'] == wm.COMPACT and row['memory'] == {'progress': '8'}
    assert validate_rows([row], wm.FORMAT, 'grpo') == (False, 16)
    assert 'seen6' not in row['conversations'][0]['content'] and 'seen7' in row['conversations'][0]['content']


def test_matching_hf_and_sglang_inputs(tmp_path):
    vocab = pytest.importorskip('tokenizers')
    config = dict(output_format=wm.FORMAT, memory_profile=wm.COMPACT, history_steps=16,
                  coordinate_space='normalized-1000', max_tokens=384)
    for bad in (dict(config, memory_profile='typo'), dict(config, output_format='thought-action-v1')):
        with pytest.raises(ValueError):
            history_steps(bad)
    (tmp_path/'policy_config.json').write_text(json.dumps(config))
    (tmp_path/'config.json').write_text(json.dumps({'model_type': 'minicpmv4_7'}))
    tok = vocab.Tokenizer(vocab.models.WordLevel({'[UNK]': 0}, unk_token='[UNK]'))
    tok.save(str(tmp_path/'tokenizer.json'))
    hf = PolicyModelService(lambda _: str(tmp_path), loader=lambda _: (Mock(), SimpleNamespace(tokenizer=tok), Mock()))
    hf._generate = Mock(return_value=(json.dumps(dict(thought='Go.', memory_update={}, type='back')), .1))
    sg = SglangService('v', str(tmp_path), 'http://unused')
    hist = [dict(type='tap', x=i, y=42, thought=f'checkpoint{i}.') for i in range(16)]
    req = InferenceRequest(request_id='r', model_version='v', instruction='Go.', history=hist,
                           memory={'source_1': 'ABC'}, image_uri='memory://img')
    expected = policy_instruction('Go.', wm.FORMAT, hist, memory=req.memory, memory_profile=wm.COMPACT)
    assert 'checkpoint13.' not in expected and 'checkpoint14.' in expected and 'ABC' in expected
    with patch('alvarezgui.sglang_adapter._read_image', return_value=Image.new('RGB', (4, 4))), \
         patch('alvarezgui.model_service._read_image'):
        hf.infer(req)
        assert hf._generate.call_args.args[-2][0]['content'][-1]['text'] == expected
        assert sg.body(req)['messages'][0]['content'][-1]['text'] == expected
    assert req.history == hist and 'checkpoint0.' in policy_instruction('Go.', wm.FORMAT, hist)


class CharTokenizer:
    def __call__(self, text, **kwargs):
        return dict(input_ids=[0] * len(text), offset_mapping=[(i, i+1) for i in range(len(text))])


@pytest.mark.parametrize('delta,share', [({}, .05), ({'set': {'source_1': 'value' * 12}}, .25)])
def test_balanced_loss(delta, share):
    torch = pytest.importorskip('torch')
    text = wm.encode({})  # an escaped field in the thought is not a delimiter
    text = json.dumps(dict(thought='Go, "type":' + text, memory_update=delta, type='back'), separators=(',', ':'))
    ids = [0]*len(text) + [1]
    weights = _structured_loss_weights(CharTokenizer(), text, ids)
    start = _action_start(CharTokenizer(), text, ids)
    assert sum(weights[start:]) == pytest.approx(.55)
    assert sum(weights[text.index(',"memory_update":'):start]) == pytest.approx(share)
    logits = torch.zeros(2, len(ids)+2, 2, requires_grad=True)
    labels = torch.tensor([[-100, *ids, -100], [-100, -100, *ids]])
    mass = torch.tensor([[0, *weights, 0], [0, 0, *weights]])
    losses = _sft_sample_losses(torch, logits, labels, [2., 1.], token_weights=mass)
    losses.sum().backward()
    assert losses[0].item() == pytest.approx(2*losses[1].item())
    assert logits.grad[0, start:len(ids), :].abs().sum().item() == pytest.approx(1.1)
    assert not logits.grad[1, 0].any() and not logits.grad[0, -2:].any()


def test_structured_cpu_training(tmp_path):
    torch = pytest.importorskip('torch')
    accelerator = pytest.importorskip('accelerate')
    text = json.dumps(dict(thought='Saved.', memory_update={'set': {'progress': 'Saved.'}}, type='back'),
                      separators=(',', ':'))
    row = dict(id='x', episode_id='ep', step_id=0, instruction='Save', history=[], history_steps=16, reward={'total': 0},
               memory_profile=wm.COMPACT, memory={}, output_format=wm.FORMAT,
               conversations=[dict(role='user', content=policy_instruction('Save', wm.FORMAT, memory_profile=wm.COMPACT)),
                              dict(role='assistant', content=text)])

    class Model(torch.nn.Module):
        config = SimpleNamespace(model_type='minicpmv4_7')

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(()))

        def forward(self, features, use_cache=False):
            v = self.weight * features
            return SimpleNamespace(logits=torch.stack((v, -v)).repeat(1, len(text)+2, 1))

    model = Model()
    processor = SimpleNamespace(tokenizer=CharTokenizer())
    batch = ({'features': torch.tensor(1.)}, torch.tensor([[-100]+[0]*len(text)+[1]]))
    with patch('alvarezgui.policy_training._imports', return_value=(torch,
               lambda **kwargs: accelerator.Accelerator(cpu=True, **kwargs),
               SimpleNamespace(from_pretrained=Mock(return_value=model)),
               SimpleNamespace(from_pretrained=Mock(return_value=processor)))), \
         patch('alvarezgui.policy_training._masked_batch', return_value=batch), \
         patch('alvarezgui.policy_training._checkpoint'):
        metrics = train('sft', 'unused', [row], tmp_path, output_format=wm.FORMAT, learning_rate=.001)
    assert metrics['update_count'] == 1 and model.weight.item() > 0
    assert json.loads((tmp_path/'policy_config.json').read_text())['memory_profile'] == wm.COMPACT
