import json
from types import SimpleNamespace

import pytest

from alvarezgui import working_memory as wm
from alvarezgui.model_service import parse_served_action
from alvarezgui.policy_output import parse_policy_output, policy_instruction
from alvarezgui.policy_training import (DatasetValidationError, _action_start, _structured_loss_weights,
                                        memory_rebuild, validate_rows)


class CharTokenizer:
    def encode(self, text, **kwargs):
        return list(range(len(text)))

    def __call__(self, text, **kwargs):
        return {'input_ids': self.encode(text), 'offset_mapping': [(i, i + 1) for i in range(len(text))]}


def wire(value):
    return json.dumps(dict(thought='Name entered.', memory=value, type='back'), separators=(',', ':'))


@pytest.mark.parametrize('profile', wm.V4)
def test_v4_targets_are_equivalent_in_consumer_and_training(profile):
    before = {'progress': 'Open', 'blocker': 'Busy', 'source_1': '00123'}
    expected = {'progress': 'Saved', 'source_1': '00123'}
    decision = dict(thought='Name entered.', memory_update={'delete': ['blocker'], 'set': {'progress': 'Saved'}},
                    type='back')
    target = wm.v4_target(before, decision, profile)
    value = expected if profile == wm.SNAPSHOT else {'blocker': None, 'progress': 'Saved'}
    assert target['memory'] == value and 'memory_update' not in target
    raw = wire(value)
    action, flat = parse_served_action(raw, wm.FORMAT, SimpleNamespace(memory=before), profile, CharTokenizer())
    assert not flat and wm.apply(before, action['memory_update']) == expected
    assert action == decision and 'blocker' in before
    assert wm.apply(before, wm.decode_update(before, {}, profile)) == ({} if profile == wm.SNAPSHOT else before)
    prompt = policy_instruction('Go.', wm.FORMAT, memory=before, memory_profile=profile)
    assert 'memory_update' not in prompt and '"memory"' in prompt
    assert ('complete memory' in prompt) == (profile == wm.SNAPSHOT)


@pytest.mark.parametrize('profile', wm.V4)
@pytest.mark.parametrize('bad', [None, [], {'progress': ''}, {'progress': 0}, {'source_9': 'oops'},
                                 {'set': {'progress': 'a'}}, {'delete': ['blocker']}])
def test_v4_rejects_invalid_fields(profile, bad):
    with pytest.raises(ValueError):
        parse_policy_output(wire(bad), wm.FORMAT, memory_profile=profile)


def test_v4_no_protocol_fallback():
    with pytest.raises(ValueError):
        parse_policy_output(wire({'progress': None}), wm.FORMAT, memory_profile=wm.SNAPSHOT)
    with pytest.raises(ValueError):
        parse_policy_output(wire({}), wm.FORMAT, memory_profile=wm.GATED)
    with pytest.raises(ValueError):
        parse_policy_output(wire({}).replace('"memory"', '"memory_update"'), wm.FORMAT, memory_profile=wm.PATCH)


@pytest.mark.parametrize('profile', wm.V4)
def test_v4_transition_rebuild_action_only_and_field_weights(profile):
    def row(i, memory, value):
        history = [{'thought': 'Name entered.', 'type': 'back'}] * i
        prompt = policy_instruction('Go.', wm.FORMAT, history, memory=memory, memory_profile=profile)
        return dict(id=f'e:{i}', episode_id='e', step_id=i, history=history, memory=memory, instruction='Go.',
                    history_steps=wm.WINDOW, memory_profile=profile, output_format=wm.FORMAT,
                    conversations=[dict(role='user', content=prompt), dict(role='assistant', content=wire(value))])

    state = {'schedule': 'Tomorrow'}
    first = row(0, {}, state)
    second = row(1, state, state if profile == wm.SNAPSHOT else {})
    view = memory_rebuild(second, 'reset')
    assert view and view['memory'] == {} and json.loads(view['conversations'][1]['content'])['memory']
    validate_rows([first, second, view], wm.FORMAT, 'sft')
    validate_rows([first, dict(second, sft_supervision='action_only')], wm.FORMAT, 'sft')
    with pytest.raises(DatasetValidationError, match='memory transition'):
        validate_rows([first, row(1, {}, {})], wm.FORMAT, 'sft')
    tok = CharTokenizer()
    raw = second['conversations'][1]['content']
    ids = tok.encode(raw)
    start = _action_start(tok, raw, ids)
    weights = _structured_loss_weights(tok, raw, ids)
    assert sum(weights[start:]) == pytest.approx(.55)
    assert sum(weights[raw.index(',"memory"'):start]) == pytest.approx(.25)
