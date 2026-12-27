"""Android memory protocol: same observation prefix in teacher, training and serving."""
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from PIL import Image

from alvarezgui import working_memory as wm
from alvarezgui.consumer import Consumer
from alvarezgui.model import InferenceRequest, InvalidActionOutputError
from alvarezgui.model_service import PolicyModelService, _parse_action
from alvarezgui.policy_output import history_steps, parse_policy_output, policy_instruction
from alvarezgui.policy_training import DatasetValidationError, _action_boundary, validate_rows
from alvarezgui.rsi_correction import review, state_digest
from alvarezgui.trajectory import TrajectoryDataset, assemble
from scripts.build_teacher_dataset import build


def test_schema_and_atomic_memory_limits():
    state = {'first': 'alpha', 'second': 'beta'}
    change = {'set': {'second': 'revised', 'amount': '15'}, 'delete': ['first']}
    assert wm.apply(state, change) == {'second': 'revised', 'amount': '15'}
    assert state == {'first': 'alpha', 'second': 'beta'}
    for delta in (None, [], {'replace': {}}, {'set': {'foo': 1}}, {'delete': 'foo'}, {'delete': ['a', 'a']},
                  {'set': {'key': 'fact'}, 'delete': ['key']}, {'set': {'key': 'x' * 9000}}):
        with pytest.raises(ValueError):
            wm.apply(state, delta)
    good = dict(thought='word ' * 64, memory_update=change, type='back')
    assert parse_policy_output(json.dumps(good), wm.FORMAT) == good
    for bad in (dict(good, thought='x ' * 65), dict(good, memory_update=None), dict(good, type='scroll')):
        with pytest.raises(ValueError):
            parse_policy_output(json.dumps(bad), wm.FORMAT)
    with pytest.raises(ValueError):
        parse_policy_output(json.dumps(good), 'thought-action-v1')
    with pytest.raises(InvalidActionOutputError):
        _parse_action('{"thought":"go","memory_update":{},"memory_update":{},"type":"back"}', wm.FORMAT)
    with pytest.raises(ValueError):
        history_steps(dict(output_format=wm.FORMAT, history_steps=8))
    tok = SimpleNamespace(encode=lambda text, **kwargs: list(text))
    wm.check_tokens({'a': 'x' * 504}, tok, 'x' * 384)
    with pytest.raises(ValueError, match='512 tokens'):
        wm.check_tokens({'a': 'x' * 505}, tok)
    with pytest.raises(ValueError, match='384 tokens'):
        wm.check_tokens({}, tok, 'x' * 385)


def test_memory_budget_excludes_template_suffix_but_supervises_it():
    import torch
    from alvarezgui.policy_training import _masked_batch

    tok = SimpleNamespace(encode=lambda text, **kwargs: list(text), pad_token_id=0)
    processor = SimpleNamespace(tokenizer=tok)
    content = json.dumps({'thought': 'go', 'memory_update': {}, 'type': 'back'}).ljust(384)
    row = dict(id='boundary', output_format=wm.FORMAT, memory={}, conversations=[dict(content=content)])

    class Batch(dict):
        input_ids = property(lambda self: self['input_ids'])

    def prepare(*args, prompt_only=False, **kwargs):
        ids = [1] if prompt_only else [1] + [2] * len(row['conversations'][0]['content']) + [3, 4]
        return Batch(input_ids=torch.tensor([ids])), len(ids)

    with patch('alvarezgui.policy_training._prepare', side_effect=prepare):
        _, labels = _masked_batch(processor, row, torch, family=None)
        assert labels.tolist() == [[-100] + [2] * 384 + [3, 4]]
        row['conversations'][0]['content'] += ' '
        with pytest.raises(DatasetValidationError, match='boundary.*completion exceeds 384 tokens'):
            _masked_batch(processor, row, torch, family=None)


def make_raw(tmp_path, count=19):
    pic = tmp_path / 'screen.png'
    Image.new('RGB', (30, 40)).save(pic)
    rows, state = [], {}
    for sid in range(count):
        last = sid == count - 1
        act = {'type': 'terminate', 'reason': 'done'} if last else {'type': 'back'}
        update = {'set': {'code': 'ALPHA'}} if sid == 0 else {}
        rows.append(dict(id=f'VlcCreatePlaylist:7:{sid}', group_id='VlcCreatePlaylist', episode_id='VlcCreatePlaylist:7',
                         step_id=sid, image=str(pic), thought='ALPHA is visible.' if not sid else 'Return.',
                         memory=state, memory_update=update, app_image='android_world:VlcCreatePlaylist:7',
                         reward=dict(success=last, total=float(last)), done=last, source='gpt-teacher',
                         conversations=[dict(role='user', content='Read the code.'),
                                        dict(role='assistant', content=json.dumps(act))]))
        state = wm.apply(state, update)
    return rows


def test_raw_history_only_and_roundtrip(tmp_path):
    raw = make_raw(tmp_path)
    raw[3]['mistake'] = True
    eid = raw[0]['episode_id']
    _, rows, report = build({eid: raw}, 16, False, memory_protocol=True)
    assert report['mistake_rows'] == 1 and len(rows) == 18
    assert rows[0]['memory'] == {} and 'ALPHA' not in rows[0]['conversations'][0]['content']
    assert len(rows[-1]['history']) == 16 and 'ALPHA' not in json.dumps(rows[-1]['history'])
    assert rows[-1]['memory'] == {'code': 'ALPHA'}
    assert validate_rows(rows[::-1], wm.FORMAT, 'sft') == (False, 16)
    assert not any('memory_update' in h for r in rows for h in r['history'])
    bad = dict(rows[1], memory={'wrong': 'beta'})
    bad['conversations'] = [dict(role='user', content=policy_instruction(bad['instruction'], wm.FORMAT,
                            bad['history'], memory=bad['memory'])), bad['conversations'][-1]]
    with pytest.raises(DatasetValidationError, match='transition'):
        validate_rows([rows[0], bad], wm.FORMAT, 'sft')
    target = rows[0]['conversations'][-1]['content']
    assert target[_action_boundary(target):].startswith(',"type":')
    qc = dict(dataset_version='new', output_format=wm.FORMAT, policy_version='v', round_id='round',
              base=dict(model='model', dataset_version='old'), rows=len(rows), added=[dict(episode_id=eid)],
              replay_pool={'selected': {}}, corrections={})
    dataset = assemble({eid: raw}, {eid: rows}, rows, qc, {}, tmp_path)
    exported = dataset.export(tmp_path)
    assert [x['conversations'] for x in exported] == [x['conversations'] for x in rows]
    for name, content in dataset.files(qc, exported).items():
        (tmp_path / 'new' / name).write_text(content)
    (tmp_path/'new/qc.json').write_text(json.dumps(qc))
    assert TrajectoryDataset.load(tmp_path/'new').export(tmp_path) == exported
    raw[1]['memory'] = {'leak': 'future'}
    with pytest.raises(ValueError, match='recorded memory'):
        build({eid: raw}, 16, False, memory_protocol=True)


def test_legacy_replay_rebuilds_full_history_without_mutating_parent(tmp_path):
    raw = make_raw(tmp_path)
    eid = raw[0]['episode_id']
    for x in raw:
        x.pop('memory'); x.pop('memory_update')
    _, rows, _ = build({eid: raw}, 8, False, preserve_thought=True)
    qc = dict(dataset_version='old', policy_version='test', round_id='round', added=[dict(episode_id=eid)],
              replay_pool={'selected': {}}, corrections={})
    source = assemble({eid: raw}, {eid: rows}, rows, qc, {}, tmp_path)
    upgraded = TrajectoryDataset()
    upgraded.inherit(source, {eid})
    upgraded.sampling = list(reversed(source.sampling))
    upgraded.enable_memory()
    result = upgraded.export(tmp_path)
    assert result[-1]['memory'] == {}
    assert result[0]['memory'] == {'obs_0': 'ALPHA is visible.'}
    assert len(result[0]['history']) == 16 and len(source.export(tmp_path)[-1]['history']) == 8
    assert 'memory_update' not in source.steps[0]['decision']


def test_student_prompt_and_consumer_snapshot(tmp_path):
    config = dict(output_format=wm.FORMAT, history_steps=16, max_tokens=384, coordinate_space='normalized-1000')
    (tmp_path/'policy_config.json').write_text(json.dumps(config))
    service = PolicyModelService(lambda _: str(tmp_path), loader=lambda _: (Mock(), Mock(), Mock()))
    action = dict(thought='Item confirmed.', memory_update={'set': {'items': '2'}}, type='back')
    service._generate = Mock(return_value=(json.dumps(action), 0.1))
    request = InferenceRequest(request_id='r', model_version='v', instruction='Go.', memory={'items': '1'},
                               image_uri='memory://img', max_tokens=600)
    with patch('alvarezgui.model_service._read_image'), patch('alvarezgui.working_memory.check_tokens'):
        response = service.infer(request)
    assert response.action == action
    args = service._generate.call_args.args
    assert args[-1].max_tokens == 384
    assert args[-2][0]['content'][-1]['text'] == policy_instruction('Go.', wm.FORMAT, memory=request.memory)
    worker = Consumer.__new__(Consumer)
    worker.lease_ttl = worker.wait_mode = None
    worker.runtime = Mock()
    worker.settings = SimpleNamespace(model_request_timeout_seconds=2, artifact_root=None)
    worker._store_call = lambda name, *args: [] if name == 'recent_actions' else True
    worker.model_service = Mock(infer=Mock(return_value=response))
    ctx = dict(task_id='t', episode_id='e', current_step=2, policy_version='v', instruction='Go.', memory=request.memory)
    act, metadata = worker._next_action(ctx, {'image_uri': 'memory://img'}, 's', 'l')
    assert act == {'thought': 'Item confirmed.', 'type': 'back'}
    assert metadata['memory_after'] == {'items': '2'} and ctx['memory'] == {'items': '1'}
    assert worker.model_service.infer.call_args.args[0].memory == ctx['memory']


def test_memory_review_binding():
    proposal = dict(thought='Back.', type='back', memory_update={'set': {'visible': 'yes'}})
    actor, obj = review('{"decision":"accept","steps_needed":2}', proposal, 'Goal', remaining=3)
    assert actor == 'student' and obj['action'] == {'type': 'back'} and obj['memory_update'] == proposal['memory_update']
    prefix = ('e', 1, 'Goal', [], b'png')
    assert state_digest(*prefix, memory={}, memory_profile=wm.GATED) != state_digest(*prefix, memory={})
    assert state_digest(*prefix, memory={'a': '1'}) != state_digest(*prefix, memory={}) != state_digest(*prefix)


@pytest.mark.parametrize('profile', [None, wm.GATED])
def test_teacher_reasks_without_committing_stale_or_long_update(tmp_path, monkeypatch, profile):
    monkeypatch.setenv('TEACHER_API_KEY', 'test')
    monkeypatch.setenv('TEACHER_GATEWAY', 'http://gateway.test')
    monkeypatch.delenv('ALVAREZ_MEMORY_TOKENIZER', raising=False)
    from scripts import teacher_bench as bench
    image = tmp_path/'look.png'
    image.write_bytes(b'png')
    look = dict(event='look', frame=str(image), step=0)
    wait = dict(type='wait', duration_ms=1)
    events = [dict(event='ready', instruction='goal'), look, look, dict(event='stale_frame'), look,
              dict(event='step', done=False, action=wait, invalid=False), dict(look, step=1),
              dict(event='step', done=True, invalid=False), dict(event='finished', solved=True)]
    replies = [dict(thought='word ' * 65, memory_update={}, action=wait),
               dict(thought='Wait.', memory_update={'set': {'bad': 'discard'}}, action=wait),
               dict(thought='Wait.', memory_update={'set': {'value': 'retained'}}, action=wait),
               dict(thought='Finished.', memory_update={}, action={'type': 'terminate', 'reason': 'done'})]
    if profile:
        replies[0]['thought'] = 'Bad slot.'
        replies[0]['memory_update'] = {'set': {'illegal': 'unknown'}}
        replies[1]['memory_update'] = {'set': {'findings': 'discard'}}
        replies[2]['memory_update'] = {'set': {'findings': 'retained'}}
    proc = Mock()
    proc.stdin.write.side_effect = len
    with patch.object(bench.subprocess, 'Popen', return_value=proc), patch.object(bench.os, 'set_blocking'), \
         patch.object(bench, 'recorder_events', return_value=iter(events)), patch.object(bench.time, 'sleep'), \
         patch.object(bench, 'ask', side_effect=[(json.dumps(x), {}) for x in replies]) as ask:
        result = bench.episode('test', 'VlcCreatePlaylist', 1, tmp_path, 4, tmp_path/'log', memory_protocol=True,
                               memory_profile=profile)
    assert result['solved'] and result['thought_truncated'] == 0 and result['format_errors'] == 1
    prompts = [c.args[1] for c in ask.call_args_list]
    assert '64 words' in prompts[0] and 'memory_update' in prompts[0] and 'Rewrite' in prompts[1]
    assert 'discard' not in prompts[2] and 'retained' in prompts[3]
    assert (wm.GATED_RULES in prompts[0]) == bool(profile)
    commands = [json.loads(c.args[0]) for c in proc.stdin.write.call_args_list if c.args[0].startswith(b'{')]
    assert commands and all(command.get('memory_profile') == profile for command in commands)


@pytest.mark.parametrize('compat', [False, True])
def test_v2_cpu_training_writes_reloadable_protocol(tmp_path, compat):
    torch = pytest.importorskip('torch')
    accelerator = pytest.importorskip('accelerate')
    from alvarezgui.policy_training import train
    raw = make_raw(tmp_path, 2)
    if compat:
        raw[0].update(memory_profile=wm.GATED, memory_update={'set': {'findings': 'ALPHA'}})
        raw[1].update(memory_profile=wm.GATED, memory={'findings': 'ALPHA'})
        (tmp_path/'policy_config.json').write_text(json.dumps(dict(output_format=wm.FORMAT, memory_profile=wm.GATED,
                                                                  history_steps=16, eval_memory_compat='flat-set-v1')))
    _, rows, _ = build({raw[0]['episode_id']: raw}, 16, False, memory_protocol=True)

    class Model(torch.nn.Module):
        config = SimpleNamespace(model_type='minicpmv4_7')

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(()))

        def forward(self, features, use_cache=False):
            value = self.weight * features
            return SimpleNamespace(logits=torch.stack((value, -value)).repeat(1, 2, 1))

    model = Model()
    output = tmp_path/'model'
    output.mkdir()
    with patch('alvarezgui.policy_training._imports', return_value=(torch,
            lambda **kwargs: accelerator.Accelerator(cpu=True, **kwargs),
            SimpleNamespace(from_pretrained=Mock(return_value=model)), SimpleNamespace(from_pretrained=Mock()))), \
         patch('alvarezgui.policy_training._masked_batch', return_value=(
             {'features': torch.tensor(1.)}, torch.tensor([[-100, 0]]))), patch('alvarezgui.policy_training._checkpoint'):
        with patch('alvarezgui.policy_training._gated_loss_weights', return_value=[1.]):
            metrics = train('sft', str(tmp_path), rows, output, output_format=wm.FORMAT, learning_rate=.001)
    assert metrics['update_count'] == 2 and model.weight.item() != 0
    policy = json.loads((output/'policy_config.json').read_text())
    assert history_steps(policy) == 16 and policy['max_tokens'] == 384
    assert policy['thought_max_words'] == 64 and policy['memory_tokens'] == 512
    assert policy['output_format'] == wm.FORMAT
    for snapshot in (metrics, policy):
        assert snapshot.get('memory_profile') == (wm.GATED if compat else None)
        assert snapshot.get('eval_memory_compat') == ('flat-set-v1' if compat else None)


def test_sglang_renders_the_same_memory_prompt_and_budget(tmp_path):
    from alvarezgui.sglang_adapter import SglangService
    vocab = pytest.importorskip('tokenizers')
    (tmp_path/'config.json').write_text(json.dumps({'model_type': 'minicpmv4_7'}))
    (tmp_path/'policy_config.json').write_text(json.dumps(dict(
        output_format=wm.FORMAT, coordinate_space='normalized-1000', history_steps=16, max_tokens=384)))
    tok = vocab.Tokenizer(vocab.models.WordLevel({'[UNK]': 0}, unk_token='[UNK]'))
    tok.save(str(tmp_path/'tokenizer.json'))
    service = SglangService('v', str(tmp_path), 'http://unused')
    request = InferenceRequest(request_id='r', image_uri='memory://img', model_version='v', instruction='Go.',
                               memory={'seen': 'yes'}, max_tokens=1000)
    with patch('alvarezgui.sglang_adapter._read_image', return_value=Image.new('RGB', (4, 4))):
        body = service.body(request)
    assert body['max_tokens'] == 384
    assert body['messages'][0]['content'][-1]['text'] == policy_instruction('Go.', wm.FORMAT, memory=request.memory)


def test_copy_visibility_is_a_warning_not_a_label():
    text = 'Alice7DDFF9000'
    row = dict(id='t', instruction='Copy', history=[], memory={},
               conversations=[{'content': json.dumps({'type': 'text', 'text': text})}])
    assert wm.visibility_report([row]) == {'checked': 1, 'missing': 1, 'review_rows': ['t']}
    assert wm.visibility_report([dict(row, memory={'note': text})])['missing'] == 0
    assert row['memory'] == {}
