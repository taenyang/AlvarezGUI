import json
from unittest.mock import Mock

import pytest

from alvarezgui.registry import TrainingRunRequest
from alvarezgui.training_agent import TrainingAgent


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
