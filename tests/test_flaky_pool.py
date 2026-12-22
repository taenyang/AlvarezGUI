import json
from unittest.mock import Mock

import pytest

from alvarezgui import rsi
from alvarezgui.node_agent.android_world_tasks import parse_app_image
from alvarezgui.registry import TrainingConfig
from scripts import build_flaky_pool as pool


def test_reject_active_source():
    db = Mock()
    db.execute.return_value.fetchone.return_value = {'model_versions': ['base'], 'active': True}
    with pytest.raises(ValueError, match='still active'):
        pool.source_trials(db, 'eval', 'base')


def test_flaky_only_separate_backends_and_reserved_seeds(tmp_path, monkeypatch):
    counts = {'SimpleSmsSend': 1, 'MarkorEditNote': 3, 'MarkorMergeNotes': 0,
              'SystemWifiTurnOffVerify': 2}
    trials = [dict(version='base', task=task, trial=i, state='ok' if i < counts.get(task, 4) else 'fail')
              for task in rsi.EVAL_NAMES for i in range(4)]
    (tmp_path / 'episodes.jsonl').write_text(json.dumps({'task_name': 'MarkorEditNote', 'task_seed': 3}))
    (tmp_path / 'holdout.jsonl').write_text(json.dumps({'app_image': 'android_world:MarkorEditNote:4'}))
    used = pool.reserved_seeds([tmp_path])
    monkeypatch.setattr(pool, 'TRAIN_SEEDS', [3, 4, 5, 6, 200])
    monkeypatch.setattr(pool, 'instruction', lambda name, seed: 'same' if name == 'SimpleSmsSend' else str(seed))
    result = pool.build_pool(trials, 'base', used, 5)
    assert result == pool.build_pool(trials, 'base', used, 5)
    assert result['selected'] == {'SimpleSmsSend': 1, 'MarkorEditNote': 2}
    pools = result['pools']
    assert {parse_app_image(t.app_image) for t in TrainingConfig(**pools['firecracker']).tasks} == {
        ('MarkorEditNote', 5), ('MarkorEditNote', 6)}
    assert pools['docker_emulator']['tasks'][0]['app_image'].startswith('android_world:SimpleSmsSend:')
    trials[0]['state'] = 'infra'
    with pytest.raises(ValueError, match='incomplete'):
        pool.build_pool(trials, 'base', used, 5)
