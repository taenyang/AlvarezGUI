import json
from unittest.mock import MagicMock, Mock

import pytest

from alvarezgui.registry import TrainingRunRequest
from alvarezgui.console_store import ConsoleStore
from alvarezgui.training_agent import RunCanceled, TrainingAgent, sampling_metrics


def test_sampling_efficiency_includes_refills_but_not_retries_in_slots():
    rollouts = [dict(group_id=group, outcome=outcome, reward_total=reward, model_steps=steps, attempts=attempts)
                for group, outcome, reward, steps, attempts in [
                    ('a', 'success', 1, 3, 2), ('a', 'unsuccessful', 0, 2, 1),
                    ('a', 'unsuccessful', 0, 1, 1), ('a', 'success', 1, 1, 1),
                    ('b', 'invalid_output', -.2, 1, 1), ('b', 'unsuccessful', 0, 2, 1),
                    ('c', 'error', 0, 0, 1), ('c', 'error', 0, 0, 2)]]
    stats = sampling_metrics({'group_size': 4}, rollouts, [{}] * 5)
    assert stats == pytest.approx({'sampling/slots': 8, 'sampling/attempts': 10, 'sampling/fixed_budget': 12,
                                   'sampling/savings': 1/3, 'sampling/mean_group_size': 8/3,
                                   'sampling/mixed_group_rate': 1/3, 'sampling/train_rows': 5,
                                   'sampling/rows_per_attempt': .5, 'sampling/train_step_rate': .5})
    assert sampling_metrics({'group_size': 2}, rollouts, [])['sampling/savings'] == pytest.approx(-1/3)
    empty = sampling_metrics({'group_size': 2}, rollouts[-2:], [])
    assert empty['sampling/train_rows'] == empty['sampling/mixed_group_rate'] == 0
    assert 'sampling/train_step_rate' not in empty


def test_history_only_keeps_last_attempt_and_skips_steps():
    db = MagicMock()
    slot = dict(round=0, group_id='r0-t0', app_image='android_world:MarkorEditNote:42', seed=0)
    db.execute.return_value.fetchall.return_value = [dict(slot, status='FAILED', result={}),
                                                     dict(slot, status='SUCCEEDED', result={}),
                                                     dict(slot, seed=1, status='FAILED', result={'final_reward': {}})]
    rows = ConsoleStore(db).list_rollouts('r', 0, history_only=True)
    assert rows == [dict(slot, outcome='success', attempts=2),
                    dict(slot, seed=1, outcome='unsuccessful', attempts=1)]
    db.execute.assert_called_once()


def _round(number, outcomes):
    return [dict(group_id=f'r{number}-t0', round=number, seed=42+number*1000+i,
                 app_image='android_world:MarkorEditNote:5', outcome=outcome)
            for i, outcome in enumerate(outcomes)]


def _run():
    return dict(run_id='test', config=dict(adaptive_group_size=True, group_size=8, seed=42,
                mixed_group_resamples=1, tasks=[dict(app_image='android_world:MarkorEditNote:5')],
                temperature=1, max_steps=5))


@pytest.mark.parametrize('damage', [None, '{', '{}', '{"task": [3,2]}', '{"android_world:MarkorEditNote":[8,8]}'])
def test_recover_from_last_verified_round(tmp_path, damage):
    cp = Mock()
    run = _run()
    agent = TrainingAgent(cp, work_root=tmp_path)
    agent.log = Mock()
    # First round all errors: no scored history. Round 1 has a refill, then round 2 uses two slots.
    rounds = [_round(0, ['error'] * 8), _round(1, ['success'] * 15 + ['max_steps']),
              _round(2, ['invalid_output', 'unsuccessful'])]
    cp.call.side_effect = [dict(status='RUNNING', tasks=rows) for rows in rounds]
    expected = {'android_world:MarkorEditNote': [15, 18]}
    assert agent._sampling_history(run, 3) == expected
    assert [c.args[1].split('?')[-1] for c in cp.call.call_args_list] == [
        f'round={n}&history_only=true' for n in range(3)]
    path = tmp_path / 'test/round-2/sampling.json'
    if damage is None:
        path.unlink()
    else:
        path.write_text(damage)
    cp.reset_mock()
    cp.call.side_effect = [dict(status='RUNNING', tasks=rounds[-1]), {}]
    agent.request_rollouts(run, 3, 'v')
    assert cp.call.call_count == 2
    assert cp.call.call_args_list[0].args[1].endswith('round=2&history_only=true')
    assert cp.call.call_args.args[2]['group_size'] == 2
    assert json.loads(path.read_text()) == expected
    assert agent._sampling_history(run, 3) == expected  # verified file, no further requests
    assert cp.call.call_count == 2


@pytest.mark.parametrize('outcomes', [['running'] * 8, ['success'] * 7, ['success'] * 9, []])
def test_incomplete_history_never_changes_budget(tmp_path, outcomes):
    cp = Mock()
    agent = TrainingAgent(cp, work_root=tmp_path)
    cp.call.return_value = dict(status='RUNNING', tasks=_round(0, outcomes))
    with pytest.raises(ValueError, match='history'):
        agent.request_rollouts(_run(), 1, 'v')
    assert not (tmp_path / 'test/round-0/sampling.json').exists()
    assert [c.args[0] for c in cp.call.call_args_list] == ['GET']
    cp.call.return_value = dict(status='CANCELED', tasks=[])
    with pytest.raises(RunCanceled):
        agent._sampling_history(_run(), 1)


def test_adaptive_budgets_replay_and_refill(tmp_path):
    names = ['MarkorEditNote', 'MarkorCreateNote', 'MarkorDeleteNote', 'MarkorCreateFolder']
    config = dict(adaptive_group_size=True, group_size=8, temperature=1, max_steps=10,
                  tasks=[dict(task_type='android_world', app_image=f'android_world:{name}:42') for name in names])
    run = dict(run_id='test', config=config)
    cp = Mock()
    agent = TrainingAgent(cp, work_root=tmp_path)
    agent.log = Mock()
    prior = [dict(app_image=f'android_world:{name}:1', outcome='success' if i < wins else 'unsuccessful')
             for name, wins in zip(names, [0, 5, 4]) for i in range(5)]
    prior.append(dict(app_image=f'android_world:{names[3]}:1', outcome='error'))
    cp.call.side_effect = [{'status': 'RUNNING', 'tasks': prior}, {'tasks': []}] * 2
    for _ in range(2):
        agent.finished_rollouts(run, 0)
    saved = json.loads((tmp_path / 'test/round-0/sampling.json').read_text())
    assert sorted(saved.values()) == [[0, 5], [4, 5], [5, 5]]
    cp.call.side_effect = None
    cp.reset_mock()
    agent.request_rollouts(run, 1, 'v1')
    requests = [call.args[2] for call in cp.call.call_args_list]
    assert [r['group_size'] for r in requests] == [4, 2, 8]
    assert [g['group_id'] for r in requests for g in r['groups']] == [f'r1-t{i}' for i in range(4)]
    config['mixed_group_resamples'] = 1
    results = [dict(**g['task'], group_id=g['group_id'], instruction='x', policy_version='v1',
                    outcome='unsuccessful', reward_total=0)
               for r in requests for g in r['groups'] for _ in range(r['group_size'])]
    cp.reset_mock()
    assert agent.refill_zero_variance_groups(run, 1, results)
    assert [(c.args[2]['group_size'], c.args[2]['slot_offset']) for c in cp.call.call_args_list] == [(4, 4), (2, 2), (8, 8)]
    assert not agent.refill_zero_variance_groups(run, 1, results * 2)
    config['group_size'] = 2
    cp.reset_mock()
    agent.request_rollouts(run, 1, 'v1')
    assert cp.call.call_count == 1 and cp.call.call_args.args[2]['group_size'] == 2
    config.pop('adaptive_group_size')
    config['group_size'] = 8
    cp.reset_mock()
    agent.request_rollouts(run, 1, 'v1')
    assert cp.call.call_count == 1 and cp.call.call_args.args[2]['group_size'] == 8
    for algorithm in ('sft', 'grpo'):
        with pytest.raises(ValueError, match='requires online'):
            TrainingRunRequest(algorithm=algorithm, dataset_version='d', base_model='b', environment_version='v',
                               reward_version='r', config={'adaptive_group_size': True})
