import json
from unittest.mock import MagicMock

import pytest

from alvarezgui.registry import SFTRecipeConfig
from alvarezgui.rsi_recipe import generate_recipe, recipe_inputs
from alvarezgui.sft_plan import make_plan


def evidence(*, ok=2, history=None, parent=None, succeeded=True):
    db = MagicMock()
    db.execute.return_value.fetchone.side_effect = [
        {'merged_from': 'original-adapter'}, None,
        {'dataset_version': 'parent', 'run_id': 'run-original', 'algorithm': 'sft',
         'status': 'SUCCEEDED' if succeeded else 'FAILED',
         'config': dict(learning_rate=1.4e-5, epochs=2, seed=42, max_grad_norm=.8,
                        sft_plan={'schedule': 'cosine'}, model_name='not-portable')}, parent]
    inputs = recipe_inputs(db, 'custom-alias', {'flaky': [dict(task='T', ok=ok, n=4)]}, history or {})
    assert db.execute.call_args_list[2].args[1] == ('original-adapter', 'original-adapter')
    return inputs


def samples(n, hard=0):
    return [dict(id=f'T:1:{i}', group_id='T', episode_id='T:1', step_id=i,
                 sft_bucket='hard' if i < hard else 'basic') for i in range(n)]


def test_recipe_uses_lineage_scores_new_data_and_bucket_mix():
    inputs = evidence()
    assert inputs['previous']['run_id'] == 'run-original'
    assert 'model_name' not in inputs['previous']
    rows = samples(512, 320)
    generated = generate_recipe(inputs, rows, 300)
    cfg, plan = generated['config'], generated['plan']
    assert (cfg['learning_rate'], cfg['seed'], cfg['epochs'], cfg['max_grad_norm']) == (1.4e-5, 42, 2, .8)
    assert plan['unique'] == 512 and plan['max_exposure'] <= 3 and plan['updates'] == 32
    assert cfg['sft_plan']['sampling'] == 'adaptive' and cfg['sft_plan']['schedule'] == 'cosine'
    assert cfg['sft_plan']['correction_weight'] is None
    assert cfg['sft_plan']['stages'] != generate_recipe(inputs, samples(512, 100), 300)['config']['sft_plan']['stages']
    assert generate_recipe(inputs, rows, 128)['config']['epochs'] == 1
    assert generate_recipe(inputs, rows, 128)['config']['learning_rate'] == 1e-5
    assert generate_recipe(evidence(ok=4), rows, 300)['config']['learning_rate'] == 1.2e-5
    assert generate_recipe(evidence(ok=3), rows, 300)['config']['epochs'] == 1
    assert generate_recipe(json.loads(json.dumps(inputs)), rows, 300) == json.loads(json.dumps(generated))


def test_promotion_and_prior_old_task_regressions_reduce_peak_and_exposure():
    parent = dict(eval_id='promotion', targets=[{'task': 'trained'}], decision=dict(invalid=False,
        tasks={'moves': [dict(task='old', delta=-1), dict(task='trained', delta=-4), dict(task='better', delta=2)]}))
    inputs = evidence(history={'prior': {'old': -1}}, parent=parent)
    assert inputs['lost_trials'] == 2 and inputs['regressed_tasks'] == 1
    result = generate_recipe(inputs, samples(512), 300)
    assert (result['config']['learning_rate'], result['config']['epochs']) == (1e-5, 1)
    assert result['plan']['max_exposure'] == 1
    parent['decision']['invalid'] = True
    assert evidence(history={'prior': {'old': -1}}, parent=parent)['regressed_tasks'] == 0


@pytest.mark.parametrize('n', [1, 32, 33, 65, 97, 3003])
def test_small_or_sparse_budgets_use_real_planner(n):
    inputs = evidence(succeeded=False)
    assert inputs['previous'] is None
    rows = samples(n, n - 1)
    rows[-1]['sft_bucket'] = 'recovery'
    result = generate_recipe(inputs, rows, n)
    cfg = SFTRecipeConfig.model_validate(result['config'])
    check = make_plan(rows, cfg.sft_plan, epochs=cfg.epochs, batch_size=cfg.batch_size,
                      gradient_accumulation=cfg.gradient_accumulation, seed=cfg.seed,
                      shuffle=cfg.shuffle, learning_rate=cfg.learning_rate)
    assert check.summary['sha256'] == result['plan']['sha256']
    assert sorted(check.order) == list(range(n))
    assert len(cfg.sft_plan.stages) == (1 if n <= 64 else 3)
    assert check.summary['warmup_updates'] < check.summary['updates']


def test_missing_evidence_cannot_silently_change_policy():
    with pytest.raises(ValueError, match='版本'):
        generate_recipe(dict(evidence(), version='future'), samples(500), 400)
    with pytest.raises(ValueError, match='新增'):
        generate_recipe(evidence(), samples(500), 0)
