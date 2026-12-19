import sys
from pathlib import Path
from unittest.mock import patch

import pytest

with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1] / 'scripts'), *sys.path]):
    from scripts.supervision_plan import load_decisions, plan_steps


def sample():
    meta = dict(episode_id='toy:1', source='old')
    steps, audit = [], []
    for i, label in enumerate(('history', 'wrong', 'recovery', 'uncertain', 'keep')):
        action = 'wait' if i == 4 else 'tap'
        steps.append(dict(step_uid=str(i), step_id=i, observation={'image_id': str(i)},
                          supervision={'eligible': label != 'history'},
                          decision={'action': {'type': action}, 'thought': 'Tap Save.'}))
        audit.append(dict(**meta, step_uid=str(i), step_id=i, label=label, image_id=str(i), action_type=action))
    return [(meta, 'goal', steps)], audit


def test_advisory_defaults_and_action_only_adjudication():
    jobs, audit = sample()
    plan = plan_steps(jobs, audit, {})
    assert [r['mode'] for r in plan] == ['history_only', 'pending', 'full', 'pending', 'pending']
    assert all(r['history_visible'] for r in plan)
    assert plan[1]['action_supervision'] is None and plan[1]['thought_supervision'] is None
    override = dict(step_uid='1', binding=plan[1]['binding'], mode='action_only', reviewer='reviewer', reason='bad note')
    revised = plan_steps(jobs, audit, load_decisions([override]))
    assert revised[1]['action_supervision'] and not revised[1]['thought_supervision']
    assert revised[1]['initial_mode'] == 'pending' and revised[1]['adjudication']['reason'] == 'bad note'
    assert plan[1]['mode'] == 'pending'
    for bad in (dict(override, step_uid='0', binding=plan[0]['binding']), dict(override, binding='stale'),
                dict(override, step_uid='unknown'), dict(override, reason=''), dict(override, mode='pending')):
        with pytest.raises(ValueError):
            plan_steps(jobs, audit, load_decisions([bad]))
    with pytest.raises(ValueError):
        load_decisions([override, override])
    jobs[0][2][1]['decision']['thought'] = 'Changed note'
    with pytest.raises(ValueError, match='stale'):
        plan_steps(jobs, audit, load_decisions([override]))


def test_plan_fails_closed_on_missing_duplicate_or_unaligned_steps():
    jobs, audit = sample()
    for bad in (audit[:-1], audit + audit[:1], [dict(audit[0], label='keep'), *audit[1:]],
                [dict(audit[0], image_id='changed'), *audit[1:]]):
        with pytest.raises(ValueError):
            plan_steps(jobs, bad, {})
