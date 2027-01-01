"""V7 RSI checks use no control plane, gateway or live devices."""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from alvarezgui import native_tools as nt, rsi, rsi_native as native, rsi_strategy, working_memory as wm
from alvarezgui.rsi_policy import POLICY
from alvarezgui.rsi_recipe import DEFAULT_TRAINING, compatible_training
from alvarezgui.rsi_replay import ReplayPool
from alvarezgui.task_store import AW_HOME_GROUP


CHAMPION = 'sft-qwen36-v7-android-1230-final-merged'


def pair():
    db = MagicMock()
    models = ['qwen3.6-35b-a3b', CHAMPION]
    db.execute.return_value.fetchone.return_value = dict(
        model_versions=models, step_budget='official', temperature=0, seeds=[0, 1, 2, 3],
        trials_per_task=4, output_format=None, task_set=rsi.EVAL_TASKS)
    db.execute.return_value.fetchall.return_value = [dict(policy_version=m, group_id=AW_HOME_GROUP,
        slots=4 * len(rsi.EVAL_IMAGES), finished=True) for m in models]
    def query(sql, params):
        if 'LEFT JOIN steps' in sql:
            return SimpleNamespace(fetchall=lambda: [dict(episode_id=m, current_step=1, version=m,
                policy_version=m, fmt=nt.ANDROID, step_id=0, action='tap', invalid=None,
                audit=dict(revision='audit-v2', checks=dict(tool=True, arguments=True, memory=True, decision=True),
                           warnings=[], rejection=None, truncated=False), failure=None, outcome='unknown',
                unfinished=False) for m in models])
        return db.execute.return_value
    db.execute.side_effect = query
    return db


def test_v7_default_champion_and_native_recipe():
    db = MagicMock()
    db.execute.return_value.fetchone.return_value = None
    assert rsi.RsiStore(db).champion()['version'] == CHAMPION
    assert DEFAULT_TRAINING.output_format == nt.ANDROID
    assert compatible_training(DEFAULT_TRAINING)
    assert not compatible_training(DEFAULT_TRAINING.model_copy(update={'train_merger_mlp': False}))
    assert native.source_binding(db, CHAMPION, native.ROOT) == native.ROOT_MANIFEST
    assert len(POLICY['reserved_holdout']) == 27
    with pytest.raises(ValueError):
        native.source_binding(db, CHAMPION, 'unrelated-release')


def test_v7_pair_rejects_missing_or_unfair_trial():
    db = pair()
    assert native.check_pair(db, 'eval', CHAMPION) == [POLICY['reference_model'], CHAMPION]
    for change in [dict(model_versions=[CHAMPION]), dict(model_versions=['other', CHAMPION]),
                   dict(step_budget='fixed'), dict(output_format=wm.FORMAT), dict(temperature=.2),
                   dict(trials_per_task=1), dict(task_set=rsi.EVAL_TASKS[:-1]), dict(seeds=[1, 2, 3, 4])]:
        db = pair()
        db.execute.return_value.fetchone.return_value.update(change)
        with pytest.raises(ValueError):
            native.check_pair(db, 'eval', CHAMPION)
    for change in [dict(finished=False), dict(slots=1), dict(group_id=None)]:
        db = pair()
        db.execute.return_value.fetchall.return_value[0].update(change)
        with pytest.raises(ValueError):
            native.check_pair(db, 'eval', CHAMPION)


def test_v7_policy_rejects_wrong_revision_and_memory(monkeypatch, tmp_path):
    from alvarezgui import h800_launcher
    monkeypatch.setattr(h800_launcher, 'cfs_checkpoint', lambda _: tmp_path)
    model = dict(checkpoint_uri=tmp_path.as_uri(), metrics={})
    policy = dict(native.CONTRACT, output_format=nt.ANDROID, history_steps=16, max_tokens=512)
    path = tmp_path/'policy_config.json'
    path.write_text(json.dumps(policy))
    assert rsi.memory_contract(model) == native.CONTRACT
    for key, value in [('tool_revision', 'preview'), ('output_format', nt.DESKTOP),
                       ('memory_profile', None), ('history_steps', 0), ('visual_views', 'full')]:
        path.write_text(json.dumps({**policy, key: value}))
        with pytest.raises(ValueError):
            rsi.memory_contract(model)


def test_v7_native_round_never_admits_synthetic_lane():
    diagnosis = dict(native.CONTRACT, output_format=nt.ANDROID, stage_versions=rsi.STAGE_VERSIONS,
                     eval_home_open_app=True, same_state=False)
    assert rsi.compatible_stage(diagnosis, 'record')
    assert not rsi.compatible_stage(dict(diagnosis, tool_revision='old'), 'record')
    for change in [dict(same_state=True), dict(reference_version='old'), dict(eval_home_open_app=False),
                   dict(tool_revision='old')]:
        with pytest.raises(ValueError, match='V7'):
            rsi.check_round_contract(None, dict(diagnosis={**diagnosis, **change}))


def test_v7_strategy_uses_only_this_pair_and_unprefixed_task_keys(monkeypatch):
    from alvarezgui.registry import RegistryStore
    db = pair()
    monkeypatch.setattr(RegistryStore, 'get_model_version', lambda *_: dict(status='REGISTERED', adapter=False))
    monkeypatch.setattr(rsi, 'memory_contract', lambda *_: dict(native.CONTRACT))
    monkeypatch.setattr(rsi, 'fetch_trials', lambda *a, **kw: [dict(task='MarkorCreateNote', version=CHAMPION,
                                                                state='fail', trial=i, audit=dict(steps=1, warnings=0, truncated=0, rejection=None, signals={})) for i in range(4)])
    monkeypatch.setattr(rsi.RsiStore, 'protection_history', lambda *_: {})
    monkeypatch.setattr(rsi_strategy, 'base_dataset', lambda *_: (native.ROOT, []))
    monkeypatch.setattr(rsi_strategy, 'recipe_inputs', lambda *a, **kw: {'format': kw['output_format']})
    pool = ReplayPool(episodes={'MarkorCreateNote:713': [dict(memory_profile=wm.PATCH)]})
    monkeypatch.setattr(native, 'load_native_pool', lambda *_: pool)
    req = rsi_strategy.StrategyPreview(base_version=CHAMPION, prev_eval_id='eval', config=rsi_strategy.Strategy())
    plan = rsi_strategy.preview(db, req)
    assert not plan['config']['same_state'] and not plan['config']['memory_rebuild']
    assert plan['training']['output_format'] == plan['recipe_inputs']['format'] == nt.ANDROID
    assert plan['sources'] == [dict(eval_id='eval', model_versions=[POLICY['reference_model'], CHAMPION])]
    assert plan['targets'][0]['replay_count'] == 1 and plan['replay_manifest_sha256'] == native.ROOT_MANIFEST


def test_native_attempt_refuses_holdout_and_reuse(tmp_path):
    from scripts.rsi_native import attempt
    rnd = SimpleNamespace(dry_run=True, teachers=['teacher'], replay_pool=lambda: ReplayPool(
        sources={'MarkorCreateNote:17': native.ROOT}, holdout=set(POLICY['reserved_holdout'])))
    for task, seed in [('MarkorCreateNote', 17), ('ExpenseAddSingle', 2), ('MarkorCreateNote', 1000000),
                       ('MarkorCreateNote', 200), ('SystemBluetoothTurnOnVerify', 5)]:
        with pytest.raises(ValueError):
            attempt(rnd, task, seed, tmp_path, '', 0, 0)
    assert attempt(rnd, 'MarkorCreateNote', 42, tmp_path, '', 0, 0)['end'] == 'dry_run'
    assert list(tmp_path.iterdir()) == []


def test_native_release_never_silently_falls_back_to_legacy(tmp_path):
    directory = tmp_path / native.ROOT
    directory.mkdir()
    (directory/'manifest.json').write_text('{}')
    with pytest.raises(ValueError, match='manifest'):
        native.load_native_pool(tmp_path, native.ROOT, [], native.ROOT_MANIFEST)
    with pytest.raises(ValueError, match='binding'):
        native.load_native_pool(tmp_path, 'new-round', [], None)
    with pytest.raises(ValueError, match='ancestry'):
        native.load_native_pool(tmp_path, '../elsewhere', [], 'anything')


def test_v7_train_follow_preserves_native_pair():
    from alvarezgui.registry import TrainingRunRequest
    from alvarezgui.training_agent import TrainingAgent
    from alvarezgui.console_store import EvaluationRequest
    from scripts.rsi_round import RECIPE
    request = TrainingRunRequest(algorithm='sft', base_model=CHAMPION, dataset_version='new',
        reward_version='android-task-v1', environment_version='android-firecracker-v1',
        config=dict(RECIPE, eval_seed=0, eval_baseline=CHAMPION, eval_home_open_app=True))
    assert request.config.output_format == nt.ANDROID
    body = TrainingAgent(MagicMock(), work_root=None).evaluation_request(
        dict(request.model_dump(), run_id='run'), 'candidate')
    pair = EvaluationRequest.model_validate(body)
    assert pair.model_versions == pair.home_open_app_versions == [CHAMPION, 'candidate']
    assert len(pair.tasks) == len(rsi.EVAL_IMAGES)
    assert (pair.trials_per_task, pair.step_budget, pair.temperature, pair.seed) == (4, 'official', 0, 0)
