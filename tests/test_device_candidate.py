import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from alvarezgui.trajectory import TrajectoryDataset

with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1] / 'scripts'), *sys.path]):
    from scripts import build_device_candidate as build


def test_only_planned_device_attempts_are_eligible(tmp_path):
    plan = tmp_path / 'plan.json'
    plan.write_text(json.dumps({'MarkorMergeNotes': [1]}))
    with pytest.raises(ValueError, match='non-device'):
        build.read_ledgers([tmp_path], {})
    plan.write_text(json.dumps({'SimpleSmsReply': [1]}))
    task = tmp_path/'SimpleSmsReply'
    (task/'1-01').mkdir(parents=True)
    (task/'audit.jsonl').write_text(json.dumps(dict(task=task.name, seed=2, work='1-01')))
    with pytest.raises(ValueError, match='identity'):
        build.read_ledgers([tmp_path], {})


def test_device_skill_metadata_is_separate_from_loss_weight(tmp_path):
    eid = 'SimpleSmsResend:10'
    episode = dict(episode_uid='ep', legacy_episode_id=eid, task_name='SimpleSmsResend',
                   runtime_backend='docker_emulator', goal='<example>', outcome=dict(success=True))
    step = dict(episode_uid='ep', step_uid='ep:0', actor='teacher', step_id=0,
                decision=dict(action={'type':'text','text':'sample'}, thought='Type the message.'),
                observation={'path': 'sample.png'}, supervision={'kind':'demonstration','eligible':True},
                outcome={'screen_changed':True})
    sample = dict(step_uid='ep:0', role='new_demo', weight=1)
    ds = TrajectoryDataset(episodes=[episode], steps=[step], sampling=[sample])
    records = {eid:{}}
    build.label_device(ds, records, tmp_path)
    assert sample['sft_bucket'] == 'hard' and 'message_transfer' in sample['curriculum']['skills']
    assert sample['weight'] == 1 and not ds.corrections
    sample['weight'] = 2
    with pytest.raises(ValueError, match='weighting'):
        build.label_device(ds, records, tmp_path)
    sample['weight'] = 1
    episode['runtime_backend'] = 'firecracker'
    with pytest.raises(ValueError, match='device grade'):
        build.label_device(ds, records, tmp_path)
