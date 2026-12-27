"""Regression tests for the v3 write gate, slot contract and isolated reconstruction views."""
import json
from types import SimpleNamespace

import pytest

from alvarezgui import working_memory as wm
from alvarezgui.policy_output import policy_instruction
from alvarezgui.policy_training import (
    DatasetValidationError, _action_start, _gate_scales, _gated_loss_weights,
    _sft_sample_losses, flat_sft_row, memory_rebuild, validate_rows,
)
from alvarezgui.trajectory import contract


def row(memory, thought='Name entered.', action='back'):
    hist = [dict(type='back', thought='Date is selected.')] if memory else []
    update = wm.structured_update(thought, memory)
    text = json.dumps(dict(thought=thought, memory_update=update, type=action), separators=(',', ':'))
    prompt = policy_instruction('Go.', wm.FORMAT, hist, memory=memory, memory_profile=wm.GATED)
    return dict(id='e:1', episode_id='e', memory=memory, instruction='Go.', history=hist, step_id=len(hist),
                history_steps=wm.WINDOW, output_format=wm.FORMAT, memory_profile=wm.GATED,
                conversations=[dict(role='user', content=prompt), dict(role='assistant', content=text)])


def test_v3_profile_and_fixed_slots():
    history = [dict(type='tap', x=i, y=23, thought=f'seen{i}.') for i in range(16)]
    prompt = policy_instruction('Go.', wm.FORMAT, history, memory_profile=wm.GATED)
    assert 'seen7.' not in prompt and 'seen8.' in prompt and '"x":0,' in prompt
    assert 'seen0.' in policy_instruction('Go.', wm.FORMAT, history)
    assert 'schedule' in prompt and 'obsolete_key' not in prompt
    assert contract(wm.FORMAT, wm.GATED)['prompt_version'] == 'android-structured-v3-flat'
    assert 'directly in memory_update' in prompt
    for delta in [{'set': {'hour': '4'}}, {'delete': ['source_9']}, {'set': {}}]:
        wm.apply({}, delta, profile=wm.COMPACT)
        with pytest.raises(ValueError):
            wm.apply({}, delta, profile=wm.GATED)
    with pytest.raises(ValueError, match='slot'):
        policy_instruction('Go.', wm.FORMAT, memory={'draft': 'x'}, memory_profile=wm.GATED)


def test_rebuild_requires_exact_canonical_view_and_preserves_state():
    r = row({'schedule': 'Date is selected.', 'progress': 'Other field filled.'})
    reset = memory_rebuild(r, 'reset')
    partial = memory_rebuild(r, 'partial')
    assert not reset['memory'] and partial['memory'] == {'schedule': 'Date is selected.'}
    assert len(r['memory']) == 2
    assert validate_rows([reset, r, partial], wm.FORMAT, 'sft') == (False, 16)
    for invalid in [[reset], [r, reset, reset], [r, dict(reset, image='wrong')]]:
        with pytest.raises(DatasetValidationError, match='variant'):
            validate_rows(invalid, wm.FORMAT, 'sft')
    for other in [dict(r, sft_supervision='action_only'), row(r['memory'], action='text'),
                  row(r['memory'], action='terminate'), row(r['memory'], thought='Tap save.')]:
        assert memory_rebuild(other, 'reset') is None
    # A repeated visible fact becomes positive after reset, without importing lost facts.
    repeated = row({'progress': 'Name entered.'})
    new = memory_rebuild(repeated, 'reset')
    assert json.loads(repeated['conversations'][-1]['content'])['memory_update'] == {}
    assert json.loads(new['conversations'][-1]['content'])['memory_update'] == {'progress': 'Name entered.'}


def test_legacy_v3_sft_conversion_is_isolated_and_rebuilds_exactly():
    old = row({'schedule': '14:00', 'progress': 'Old.'})
    user = old['conversations'][0]
    user['content'] = user['content'].removesuffix(wm.GATED_RULES) + wm.LEGACY_GATED_RULES
    reset = memory_rebuild(old, 'reset')
    assert validate_rows([old, reset], wm.FORMAT, 'sft') == (False, 16)
    new = flat_sft_row(old)
    assert memory_rebuild(new, 'reset') == flat_sft_row(reset)
    assert new == flat_sft_row(new)
    assert '"set":' in old['conversations'][-1]['content'] and '"set":' not in new['conversations'][-1]['content']
    assert user['content'].endswith(wm.LEGACY_GATED_RULES)
    assert validate_rows([new, flat_sft_row(reset)], wm.FORMAT, 'sft') == (False, 16)
    combined = {'set': {'progress': 'Saved.'}, 'delete': ['blocker']}
    assert wm.target_update(combined, wm.GATED) == combined
    assert wm.apply({'blocker': 'error'}, combined, profile=wm.GATED) == {'progress': 'Saved.'}


def test_balance_uses_weighted_exposure_and_ignores_action_only():
    rows = [row({}), row({}, 'Tap save.'), row({'progress': 'Name entered.'}),
            row({'progress': 'Other field filled.'}), dict(row({}), sft_supervision='action_only')]
    plan = SimpleNamespace(order=[0, 1, 1, 2, 3, 4], weights=[1, 1, 2, 2, 1, 10])
    assert _gate_scales(rows, plan) == pytest.approx([2, 2/3, .75, 1.5, 1])


class PieceTokenizer:
    """Merge closing quote/colon with the opening nonempty brace as Joint's BPE does."""
    def __call__(self, text, **kwargs):
        ids, spans = [], []
        i = 0
        while i < len(text):
            piece = next((p for p in ('":{"', '":') if text.startswith(p, i)), text[i])
            ids.append({'":{"': 1, '":': 2}.get(piece, 0))
            spans.append((i, i+len(piece)))
            i += len(piece)
        return dict(input_ids=ids, offset_mapping=spans)


@pytest.mark.parametrize('delta', [{}, {'progress': 'Saved.'}, {'source_8': 'abc'}, {'set': {'schedule': '14:00'}}, {'set': {'source_1': 'x'*70}},
                                   {'delete': ['blocker']}, {'set': {'progress': 'Saved.'}, 'delete': ['blocker']}])
def test_gate_mass_independent_of_length_and_action_gradient(delta):
    torch = pytest.importorskip('torch')
    tok = PieceTokenizer()
    s = json.dumps(dict(thought='"memory_update":{}', memory_update=delta, type='back'), separators=(',', ':'))
    parts = tok(s)
    ids = parts['input_ids'] + [1]
    action = _action_start(tok, s, ids)
    i = next(i for i, (left, _) in enumerate(parts['offset_mapping']) if left == s.index(',"memory_update"')+15)
    weights = _gated_loss_weights(tok, s, ids, 3.)
    assert weights[i] == pytest.approx(.45)
    assert sum(weights[action:]) == pytest.approx(.55)
    assert sum(weights) == pytest.approx(1.3)
    logits = torch.zeros(1, len(ids)+1, 3, requires_grad=True)
    loss = _sft_sample_losses(torch, logits, torch.tensor([[-100, *ids]]), [sum(weights)],
                              token_weights=torch.tensor([[0., *weights]]))
    loss.sum().backward()
    assert logits.grad[0, i, ids[i]].item() == pytest.approx(-.45 * 2/3)
    assert logits.grad[0, action:, :].abs().sum().item() == pytest.approx(.55 * 4/3)
