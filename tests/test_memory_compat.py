"""Structured-v3 accepts flat writes in all modes, never infers a missing action."""
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from PIL import Image

from alvarezgui import working_memory as wm
from alvarezgui.consumer import Consumer
from alvarezgui.model import InferenceRequest, InvalidActionOutputError
from alvarezgui.model_service import PolicyModelService, legacy_memory_marker, parse_served_action
from alvarezgui.policy_output import parse_policy_output, retry_hint
from alvarezgui.sglang_adapter import SglangService


POLICY = dict(output_format=wm.FORMAT, memory_profile=wm.GATED, history_steps=16,
              max_tokens=384, coordinate_space='normalized-1000', eval_memory_compat='flat-set-v1')
REQUEST = InferenceRequest(request_id='r', model_version='v', instruction='Go.', image_uri='memory://test',
                           memory={'schedule': '14:00'})
FLAT = '{"thought":"Saved.","memory_update":{"progress":"Saved."},"type":"tap","x":0,"y":999}'


class CharTokenizer:
    def encode(self, text, **kwargs):
        return list(text)


def parse(raw, request=REQUEST, profile=wm.GATED):
    return parse_served_action(raw, wm.FORMAT, request, profile, CharTokenizer())


def test_flat_writes_are_v3_only_and_legacy_metadata_is_validated():
    assert legacy_memory_marker(POLICY)
    assert not legacy_memory_marker({})
    for diff in [dict(memory_profile=wm.COMPACT), dict(output_format='action-v1'), dict(eval_memory_compat=True)]:
        with pytest.raises(ValueError):
            legacy_memory_marker({**POLICY, **diff})
    with pytest.raises(ValueError):
        parse_policy_output(FLAT, wm.FORMAT)
    for profile in (wm.COMPACT, None):
        with pytest.raises(InvalidActionOutputError):
            parse(FLAT, profile=profile)
    assert parse_policy_output(FLAT, wm.FORMAT, memory_profile=wm.GATED) == json.loads(FLAT)
    assert parse(FLAT, request=REQUEST.model_copy(update={'trace_rollout': True})) == parse(FLAT)
    action, fixed = parse(FLAT)
    assert fixed and action == dict(json.loads(FLAT), memory_update={'set': {'progress':'Saved.'}})
    assert 'invalid tap action' in retry_hint(FLAT.replace('999', '1000'), wm.FORMAT)
    assert REQUEST.memory == {'schedule': '14:00'}
    for delta in [{}, {'set': {'progress':'Saved.'}}, {'delete':['schedule']}]:
        raw = json.dumps(dict(json.loads(FLAT), memory_update=delta))
        assert parse(raw) == (parse_policy_output(raw, wm.FORMAT), False)


@pytest.mark.parametrize('bad', [
    FLAT.replace('"progress"', '"source_9"'), FLAT.replace('"progress"', '"progress":"first","progress"'),
    FLAT.replace('"progress"', '"delete":[],"progress"'), FLAT.replace('"progress"', '"set":{},"progress"'),
    FLAT.replace(':"Saved."}', ':" "}'), FLAT.replace(':"Saved."}', ':false}'),
    FLAT.replace(',"type":"tap","x":0,"y":999', ''), FLAT.replace(',"y":999',''),
    FLAT.replace('999','1000'), FLAT.replace('999','"999"'), FLAT.replace('999','NaN'),
    FLAT.replace('"x":0', '"x":1,"x":0'), FLAT+'{}', 'note: '+FLAT, FLAT+' '*385,
    FLAT.replace('"progress"', '"set":{"blocker":""},"progress"'),
])
def test_does_not_repair_ambiguous_or_invalid_output(bad):
    with pytest.raises((ValueError, InvalidActionOutputError)):
        parse(bad)


def test_post_update_limit_still_applies():
    with pytest.raises(ValueError, match='512 tokens'):
        parse(FLAT, request=REQUEST.model_copy(update={'memory':{'schedule':'x'*490}}))


def test_strict_v4_patch_base_and_checkpoint_reject_old_set_instead_of_repairing(tmp_path):
    vocab = pytest.importorskip('tokenizers')
    tok = vocab.Tokenizer(vocab.models.WordLevel({'[UNK]': 0}, unk_token='[UNK]'))
    tok.save(str(tmp_path / 'tokenizer.json'))
    (tmp_path / 'config.json').write_text(json.dumps({'model_type': 'qwen3_5_moe'}))
    image = Image.new('RGB', (4, 4))
    req = REQUEST.model_copy(update={'hint': 'extra help', 'allow_open_app': True,
                                     'history': [{'type': 'open_app', 'app_name': 'Clock'}]})
    expected = None
    for trained in (False, True):
        if trained:
            (tmp_path / 'policy_config.json').write_text(json.dumps(dict(
                output_format=wm.FORMAT, memory_profile=wm.PATCH, history_steps=16,
                coordinate_space='normalized-1000')))
        options = dict(evaluation=True, output_format=wm.FORMAT, base_memory_profile=None if trained else wm.PATCH)
        sg = SglangService('v', str(tmp_path), 'http://unused', **options)
        hf = PolicyModelService(lambda _: str(tmp_path), loader=lambda _: (Mock(), SimpleNamespace(tokenizer=tok), Mock()),
                                **options)
        body = sg.body(req, image)
        prompt = body['messages'][0]['content'][1]['text']
        assert 'memory_update' not in prompt and 'extra help' not in prompt and 'Clock' in prompt
        assert body['max_tokens'] == 384
        if expected is None:
            expected = prompt
        assert prompt == expected
        with patch('alvarezgui.model_service._read_image', return_value=image), \
             patch('alvarezgui.sglang_adapter._read_image', return_value=image), \
             patch('alvarezgui.sglang_adapter.urlopen') as http:
            for memory in ({'set': {'progress': 'Done'}}, {'schedule': None}):
                raw = json.dumps(dict(thought='Go.', memory=memory, type='back'))
                hf._generate = Mock(return_value=(raw, .1))
                http.return_value.__enter__.return_value.read.return_value = json.dumps(
                    {'choices': [{'message': {'content': raw}}]}).encode()
                for service in (sg, hf):
                    if 'set' in memory:
                        with pytest.raises(InvalidActionOutputError) as err:
                            service.infer(req)
                        assert err.value.raw_output == raw
                    else:
                        assert service.infer(req).action['memory_update'] == {'delete': ['schedule']}
                hf._generate.assert_called_once()
                assert hf._generate.call_args.args[2][0]['content'][-1]['text'] == expected
            assert http.call_count == 2


def test_backends_and_history_record_raw_and_effective_delta(tmp_path):
    vocab = pytest.importorskip('tokenizers')
    tok = vocab.Tokenizer(vocab.models.WordLevel({'[UNK]': 0}, unk_token='[UNK]'))
    tok.save(str(tmp_path/'tokenizer.json'))
    (tmp_path/'config.json').write_text(json.dumps({'model_type':'qwen3_5_moe'}))
    (tmp_path/'policy_config.json').write_text(json.dumps(POLICY))
    sg = SglangService('v', str(tmp_path), 'http://unused', evaluation=True)
    plain = SglangService('v', str(tmp_path), 'http://unused')
    img = Image.new('RGB', (4,4))
    assert sg.body(REQUEST, img) == plain.body(REQUEST, img)
    retry = REQUEST.model_copy(update={'hint': retry_hint(FLAT, wm.FORMAT)})
    assert sg.body(retry, img) == sg.body(REQUEST, img)
    assert retry.hint in plain.body(retry, img)['messages'][0]['content'][1]['text']
    assert 'flat top-level action' not in plain.body(retry, img)['messages'][0]['content'][1]['text']
    hf = PolicyModelService(lambda _: str(tmp_path), loader=lambda _: (Mock(), SimpleNamespace(tokenizer=tok), Mock()),
                            evaluation=True)
    hf._generate = Mock(return_value=(FLAT, .1))
    with patch('alvarezgui.model_service._read_image', return_value=img), \
         patch('alvarezgui.sglang_adapter._read_image', return_value=img), \
         patch('alvarezgui.sglang_adapter.urlopen') as http:
        http.return_value.__enter__.return_value.read.return_value = json.dumps({'choices':[{'message':{'content':FLAT}}]})
        sampled = plain.infer(REQUEST.model_copy(update={'trace_rollout': True}))
        assert sampled.memory_normalized and sampled.raw_output == FLAT
        a, b = sg.infer(retry), hf.infer(retry)
        assert hf._generate.call_args.args[2][0]['content'][-1]['text'] == sg.body(REQUEST, img)['messages'][0]['content'][1]['text']
    assert a.memory_normalized and b.memory_normalized and a.raw_output == b.raw_output == FLAT
    assert a.action == b.action == sampled.action and a.action['memory_update'] == {'set': {'progress':'Saved.'}}
    worker = Consumer.__new__(Consumer)
    worker.lease_ttl = worker.wait_mode = None
    worker.runtime = Mock()
    worker.settings = SimpleNamespace(model_request_timeout_seconds=2, artifact_root=None)
    worker._store_call = lambda name, *args: [] if name == 'recent_actions' else True
    worker.model_service = Mock(infer=Mock(return_value=a))
    ctx = dict(task_id='t', episode_id='e', current_step=2, policy_version='v', instruction='Go.',
               memory=REQUEST.memory, eval_id='eval_check')
    act, meta = worker._next_action(ctx, {'image_uri':'memory://test'}, 's', 'l')
    assert act == {'thought':'Saved.', 'type':'tap', 'x':0, 'y':999}
    assert meta['memory_normalized'] and meta['raw_output'] == FLAT
    assert meta['memory_after'] == {'progress':'Saved.', 'schedule':'14:00'}
