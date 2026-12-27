import json
import random
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from alvarezgui.registry import TrainingRunRequest
from alvarezgui.sft_plan import SFTPlanConfig, make_plan
from alvarezgui.training_agent import train_options


def rows():
    return [dict(id=str(i), group_id='short' if i < 2 else 'other', episode_id=str(i), step_id=i,
                 sft_bucket='basic' if i < 4 else 'hard') for i in range(10)]


def plan(config, data=None, **kwargs):
    settings = dict(epochs=3, seed=42, batch_size=2, gradient_accumulation=2, learning_rate=1e-4, shuffle=True)
    return make_plan(data or rows(), config, **{**settings, **kwargs})


def course():
    return dict(sampling='curriculum', schedule='cosine', warmup_ratio=.2, min_lr_ratio=.1, max_exposure=4,
                stages=[dict(percent=50, mix={'basic': 60, 'hard': 40}), dict(percent=50, mix={'basic': 20, 'hard': 80})])


def test_stages_follow_updates_including_epoch_tail():
    a = plan(course())
    assert a == plan(course())
    assert a == plan(json.loads(SFTPlanConfig(**course()).model_dump_json()))
    assert a.summary['updates'] == 9 and a.summary['warmup_updates'] == 2
    assert a.stages == [1]*5 + [2]*4
    assert [r['samples'] for r in a.summary['stages']] == [18, 12]
    assert a.summary['stages'][0]['counts'] == {'basic': 11, 'hard': 7}
    assert a.summary['stages'][1]['counts'] == {'basic': 2, 'hard': 10}
    assert set(a.order) == set(range(10)) and max(Counter(a.order).values()) <= 4
    assert a.rates[:2] == [5e-5, 1e-4] and a.rates[-1] == pytest.approx(1e-5)
    assert plan(course(), seed=43).summary['sha256'] != a.summary['sha256']
    assert plan(dict(course(), schedule='linear')).rates != a.rates
    staged = plan(dict(schedule='staged', stages=[dict(percent=50), dict(percent=50, lr_factor=.2)]))
    assert staged.rates == [1e-4]*5 + [2e-5]*4
    assert plan({}, shuffle=False).order == list(range(10))*3
    default = plan({})
    for epoch in range(3):
        order = list(range(10))
        random.Random(f'42:{epoch}').shuffle(order)
        assert default.order[epoch*10:epoch*10+10] == order


def test_task_balance_and_weight_normalization():
    tasks = plan(dict(sampling='task_balanced', cover_all=False, max_exposure=8))
    assert Counter(rows()[i]['group_id'] for i in tasks.order) == {'short': 15, 'other': 15}
    capped = plan(dict(sampling='task_balanced', max_exposure=3))
    assert Counter(capped.order) == {i: 3 for i in range(10)}
    data = rows()
    data[0].update(sft_bucket='correction', sft_weight=2)
    data[1].update(sft_supervision='action_only')
    config = dict(sampling='curriculum', correction_weight=3, stages=[
        dict(percent=50, mix={'correction': 25, 'basic': 25, 'hard': 50}),
        dict(percent=50, mix={'basic': 50, 'hard': 50})])
    a = plan(config, data)
    assert a.summary['explicit_buckets'] == 10
    assert a.summary['action_only'] == 1 and a.summary['weighted_rows'] == 1
    for stage, indices in zip(a.summary['stages'], (a.order[:18], a.order[18:]), strict=True):
        assert stage['unique'] == len(set(indices))
        assert stage['tasks'] == len({data[i]['group_id'] for i in indices})
        assert stage['action_only'] == indices.count(1)
    assert sum(a.weights[:18]) == pytest.approx(18) and sum(a.weights[18:]) == pytest.approx(12)
    assert a.weights[a.order.index(0)] == pytest.approx(3*a.weights[a.order.index(1)])
    assert data[0]['sft_weight'] == 2
    assert sum(a.summary['stages'][0]['contributions'].values()) == pytest.approx(1)


@pytest.mark.parametrize('config', [dict(sampling='curriculum'), dict(schedule='staged', stages=[dict(percent=99)]),
    dict(sampling='curriculum', stages=[dict(percent=100, mix={'hard': 100})]),
    dict(sampling='curriculum', stages=[dict(percent=100, mix={'unknown': 100})]),
    dict(sampling='curriculum', stages=[dict(percent=100, mix={'recovery': 100})]),
    dict(correction_weight=2), dict(max_exposure=2), dict(schedule='linear', warmup_ratio=.99),
    dict(course(), max_exposure=3), dict(schedule='cosine', min_lr_ratio=-1)])
def test_invalid_plans_rejected(config):
    with pytest.raises(ValueError):
        plan(config)


def test_registry_and_pod_options_are_sft_only():
    body = dict(algorithm='sft', base_model='base', dataset_version='data', environment_version='env',
                reward_version='reward', config={'sft_plan': course()})
    config = TrainingRunRequest(**body).config.model_dump()
    assert train_options(config, 'sft')['sft_plan'] == SFTPlanConfig(**course()).model_dump()
    with pytest.raises(ValueError, match='requires SFT'):
        TrainingRunRequest(**{**body, 'algorithm': 'grpo'})
    assert 'sft_plan' not in train_options({**config, 'sft_plan': None}, 'sft')


def adaptive():
    return dict(sampling='adaptive', stages=[
        dict(percent=50, multipliers={'basic': 4, 'hard': .5, 'recovery': 10}),
        dict(percent=50, multipliers={'hard': 4, 'correction': 2})])


def test_adaptive_single_pass_reorders_without_repeating_or_inventing_samples():
    cfg = adaptive()
    result = plan(cfg, epochs=1, batch_size=1, gradient_accumulation=1)
    assert sorted(result.order) == list(range(10))
    early, late = result.summary['stages']
    assert early['counts']['basic'] > late['counts'].get('basic', 0)
    assert early['counts']['hard'] < late['counts']['hard']
    assert not any(s['counts'].get('recovery') for s in (early, late))
    hard = [dict(r, sft_bucket='hard') for r in rows()]
    solo = plan(cfg, hard, epochs=1)
    assert [s['counts'] for s in solo.summary['stages']] == [{'hard': 8}, {'hard': 2}]
    assert sorted(solo.order) == list(range(10))
    with pytest.raises(ValueError, match='空类别'):
        plan(course(), hard)


def test_adaptive_multi_epoch_caps_and_recipe_roundtrip():
    data = rows()
    data[0].update(sft_bucket='recovery')
    data[1].update(sft_bucket='correction', sft_weight=2)
    cfg = dict(adaptive(), max_exposure=4, schedule='cosine', warmup_ratio=.1)
    request = TrainingRunRequest(algorithm='sft', base_model='base', dataset_version='data',
                                 environment_version='env', reward_version='reward',
                                 config=dict(sft_plan=cfg, epochs=3))
    pod = train_options(request.config.model_dump(), 'sft')['sft_plan']
    assert pod['stages'][0]['multipliers']['hard'] == .5
    result = plan(cfg, data)
    assert result == plan(json.loads(json.dumps(pod)), data)
    assert [s['samples'] for s in result.summary['stages']] == [18, 12]
    assert result.summary['missed'] == 0 and result.summary['weighted_rows'] == 1
    assert Counter(result.order)[0] == result.summary['max_exposure'] == 4
    exact = plan(dict(cfg, max_exposure=3), data)
    assert set(Counter(exact.order).values()) == {3}
    skew = dict(sampling='adaptive', cover_all=False, stages=[dict(percent=100, multipliers={'recovery': 100})])
    assert plan(skew, data, epochs=1).summary['missed'] > 0
    assert plan(dict(skew, cover_all=True), data, epochs=1).summary['missed'] == 0
    assert result.summary['sha256'] != plan(cfg, data, seed=0).summary['sha256']


@pytest.mark.parametrize('bad', [{}, {'hard': 0}, {'hard': -1}, {'hard': True}, {'hard': float('nan')},
                                  {'hard': float('inf')}, {'other': 1}, {'basic': 101}])
def test_invalid_adaptive_multipliers(bad):
    with pytest.raises(ValueError):
        plan(dict(sampling='adaptive', stages=[dict(percent=100, multipliers=bad)]))


def test_adaptive_keeps_fixed_plan_and_training_constraints_separate():
    with pytest.raises(ValueError):
        plan(dict(course(), sampling='adaptive'))
    with pytest.raises(ValueError):
        plan(dict(adaptive(), sampling='curriculum'))
    with pytest.raises(ValueError):
        plan(dict(sampling='adaptive', stages=[dict(percent=100, multipliers={'hard': 1}, mix={'hard': 100})]))
    with pytest.raises(ValueError, match='打乱'):
        plan(adaptive(), shuffle=False)
    with pytest.raises(ValueError, match='更新'):
        plan(adaptive(), epochs=1, gradient_accumulation=10)
    with pytest.raises(ValueError, match='correction'):
        plan(dict(adaptive(), correction_weight=2))


def test_actual_cpu_mid_epoch_resume(tmp_path):
    torch = pytest.importorskip('torch')
    accelerator = pytest.importorskip('accelerate')
    from alvarezgui.policy_training import train
    image = tmp_path / 'test.png'
    image.write_bytes(b'image')
    data = [dict(r, image=str(image), reward={'total': 1}, done=True,
                 conversations=[{'role':'user', 'content':'test'}, {'role':'assistant', 'content':'{"type":"back"}'}])
            for r in rows()]
    class Model(torch.nn.Module):
        config = SimpleNamespace(model_type='minicpmv4_7')
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(()))
        def forward(self, features, use_cache=False):
            y = self.weight * features
            return SimpleNamespace(logits=torch.stack((y, -y)).repeat(1, 2, 1))
    def run(root, config, log, stop=False):
        model = Model()
        output = tmp_path / 'out'
        output.mkdir(exist_ok=True)
        def callback(step, metrics):
            if stop and step == 7:
                raise RuntimeError('preempt')
            log.append((step, metrics))
        def batch(_, row, *args, **kw):
            return {'features':torch.tensor(float(row['id'])+1)}, torch.tensor([[-100, 0]])
        with patch('alvarezgui.policy_training._imports', return_value=(torch,
            lambda **kwargs: accelerator.Accelerator(cpu=True, **kwargs),
            SimpleNamespace(from_pretrained=Mock(return_value=model)), SimpleNamespace(from_pretrained=Mock()))), \
            patch('alvarezgui.policy_training._masked_batch', side_effect=batch), patch('alvarezgui.policy_training._checkpoint'):
            train('sft', 'unused-model', data, output, epochs=3, gradient_accumulation=2, learning_rate=.001,
                  sft_plan=config, max_grad_norm=.1, seed=42, shuffle=True, checkpoint_dir=root, resume_every_updates=1, on_step=callback)
        return model.weight.detach().clone()
    expected, resumed = [], []
    weight = run(None, course(), expected)
    checkpoint = tmp_path / 'resume'
    with pytest.raises(RuntimeError, match='preempt'):
        run(checkpoint, course(), resumed, True)
    with pytest.raises(ValueError, match='recipe'):
        run(checkpoint, dict(course(), schedule='linear'), [])
    final = run(checkpoint, course(), resumed)
    assert expected == resumed and torch.equal(weight, final)
    assert expected[-1][1]['train/learning_rate'] == pytest.approx(.0001)
    assert expected[-1][1]['train/optimizer_step'] == 15
