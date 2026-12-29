import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from PIL import Image
from tokenizers import Tokenizer, models

from alvarezgui import working_memory as wm
from alvarezgui.consumer import Consumer
from alvarezgui.model import InferenceRequest
from alvarezgui.model_service import PolicyModelService
from alvarezgui.policy_output import parse_policy_output, policy_instruction, history_steps
from alvarezgui.sglang_adapter import SglangService
from scripts.preview_osworld_memory import derive


FMT = wm.DESKTOP_FORMAT


def test_patch_requires_desktop_actions_and_profile():
    data = dict(thought='Check.', type='right_click', x=1, y=2, memory={})
    raw = json.dumps(data)
    assert parse_policy_output(raw, FMT, memory_profile=wm.PATCH)['type'] == 'right_click'
    for profile in (None, wm.SNAPSHOT, wm.GATED):
        with pytest.raises(ValueError):
            parse_policy_output(raw, FMT, memory_profile=profile)
    for bad in [dict(data, memory={'unknown': 'x'}), dict(data, x='2'),
                dict(thought='Leave.', type='home', memory={})]:
        with pytest.raises(ValueError):
            parse_policy_output(json.dumps(bad), FMT, memory_profile=wm.PATCH)
    with pytest.raises(ValueError):
        history_steps(dict(output_format=FMT, memory_profile=wm.PATCH, history_steps=8))
    with pytest.raises(ValueError):
        parse_policy_output(raw, 'desktop-thought-action-v1')


def test_desktop_derived_rows_replay_pre_step_state():
    tokenizer = Tokenizer(models.WordLevel({'[UNK]': 0}, unk_token='[UNK]'))
    rows, steps, history = [], [], []
    for i, action in enumerate([dict(type='enter'), dict(type='terminate', reason='done')]):
        item = dict(id=str(i), step_id=i, episode_id='test', instruction='Save.')
        target = dict(thought='Observed.', **action)
        step = dict(item, memory={'progress': 'Saved'} if i else {}, memory_update={} if i else {'progress': 'Saved'},
                    thought='Observed.', action=action, input_sha256='hash')
        steps.append(step)
        rows.append(dict(item, history=history, done=bool(i), image_sha256='hash', history_steps=16,
                         output_format='desktop-thought-action-v1', conversations=[dict(content=json.dumps(target))]))
        history = history + [target]
    out = derive(rows, steps, tokenizer)
    assert out[0]['memory'] == {} and out[1]['memory'] == {'progress': 'Saved'}
    assert 'Saved' not in out[0]['conversations'][0]['content']
    assert 'Saved' in out[1]['conversations'][0]['content']
    steps[1]['memory'] = {}
    with pytest.raises(ValueError, match='misaligned'):
        derive(rows, steps, tokenizer)


@pytest.mark.parametrize('trained', [False, True])
def test_desktop_memory_backends_and_consumer(tmp_path, trained):
    (tmp_path/'config.json').write_text(json.dumps({'model_type': 'qwen3_5_moe'}))
    tok = Tokenizer(models.WordLevel({'[UNK]': 0}, unk_token='[UNK]'))
    tok.save(str(tmp_path/'tokenizer.json'))
    if trained:
        (tmp_path/'policy_config.json').write_text(json.dumps(dict(output_format=FMT, history_steps=16,
            coordinate_space='normalized-1000', max_tokens=384, memory_profile=wm.PATCH)))
    opts = dict(output_format=FMT, evaluation=True, base_memory_profile=None if trained else wm.PATCH)
    sg = SglangService('v', str(tmp_path), 'http://unused', **opts)
    hf = PolicyModelService(lambda _: str(tmp_path), loader=lambda _: (object(), SimpleNamespace(tokenizer=tok), None), **opts)
    raw = json.dumps(dict(thought='Select.', memory={'blocker': None, 'progress': 'Ready'}, type='hotkey', keys=['ctrl','s']))
    hf._generate = Mock(return_value=(raw, 0.1))
    req = InferenceRequest(request_id='r', model_version='v', instruction='Save.', memory={'blocker': 'Busy'},
                           action_space='desktop', image_uri='memory://s', history=[{'type':'enter'}]*16)
    image = Image.new('RGB', (4,4))
    body = sg.body(req, image)
    with patch('alvarezgui.model_service._read_image', return_value=image):
        response = hf.infer(req)
    args = hf._generate.call_args.args
    assert body['max_tokens'] == args[-1].max_tokens == 384
    assert body['messages'][0]['content'][-1]['text'] == args[-2][0]['content'][-1]['text'] == policy_instruction(
        req.instruction, FMT, req.history, memory=req.memory, memory_profile=wm.PATCH)
    worker = Consumer.__new__(Consumer)
    worker.lease_ttl = worker.wait_mode = None
    worker.runtime = Mock()
    worker.settings = SimpleNamespace(model_request_timeout_seconds=2, artifact_root=None)
    worker._store_call = lambda name, *args: [] if name == 'recent_actions' else True
    worker.model_service = Mock(infer=Mock(return_value=response))
    ctx = dict(task_id='t', episode_id='e', task_type='osworld', current_step=2, policy_version='v',
               instruction='Save.', memory=req.memory)
    action, meta = worker._next_action(ctx, {'image_uri': 'memory://s'}, 's', 'l')
    assert action == dict(type='hotkey', keys=['ctrl','s'], thought='Select.')
    assert meta['memory_after'] == {'progress': 'Ready'} and req.memory == {'blocker': 'Busy'}
