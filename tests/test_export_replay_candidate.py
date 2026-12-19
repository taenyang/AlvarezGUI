import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

from alvarezgui.trajectory import TrajectoryDataset

with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1] / 'scripts'), *sys.path]):
    from scripts import export_replay_candidate as candidate


TASK = 'MarkorMergeNotes'


def example(tmp_path, monkeypatch):
    monkeypatch.setattr(candidate, 'DATA', tmp_path)
    source = TrajectoryDataset()
    plan = []
    for n, modes in enumerate([('full', 'history_only', 'pending', 'action_only'), ('full', 'pending')], 1):
        uid, eid = f'ep_{n}', f'{TASK}:{n}'
        source.episodes.append(dict(episode_uid=uid, legacy_episode_id=eid, task_name=TASK, task_seed=n,
                                    split='train', outcome={'success': True}, step_count=len(modes),
                                    goal='Merge notes.', formatted_goal=False, provenance={'source': 'archive'}))
        for i, mode in enumerate(modes):
            key = f'{uid}:{i}'
            image = tmp_path / f'{i}.png'
            Image.new('RGB', (10, 20), (i, 0, 0)).save(image)
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            done = i == len(modes)-1
            act = dict(type='terminate', reason='done') if done else dict(type='back')
            reward = dict(success=done, termination_requested=done, invalid_action=False, task_kind='android_world',
                          android_world_task=TASK, reward_version='android-world-v1', total=float(done), safety_penalty=0)
            source.steps.append(dict(step_uid=key, episode_uid=uid, legacy_id=f'{eid}:{i}', step_id=i,
                                     actor='teacher', decision=dict(action=act, thought=f'Note {i}'),
                                     observation=dict(image_id='sha256:'+digest, path=image.name, width=10, height=20),
                                     supervision=dict(eligible=True, kind='demonstration'),
                                     outcome=dict(done=done, reward=reward)))
            plan.append(dict(step_uid=key, episode_id=eid, action_type=act['type'], step_id=i, mode=mode,
                             original_target=True, task=TASK, label='wrong'))
    return source, plan


def test_local_export_round_trip_holds_terminal_and_preserves_real_history(tmp_path, monkeypatch):
    source, plan = example(tmp_path, monkeypatch)
    out = tmp_path / 'candidate'
    summary = candidate.write_candidate(out, source, plan, [], [])
    assert summary['held_episodes'] == [TASK+':2']
    assert summary['targets'] == 2 and summary['unique_images'] == 4
    ds = TrajectoryDataset.load(out)
    rows = ds.export(tmp_path)
    assert [r['step_id'] for r in rows] == [0, 3]
    assert rows[-1]['sft_supervision'] == 'action_only'
    assert [x['thought'] for x in rows[-1]['history']] == ['Note 0', 'Note 1', 'Note 2']
    assert all(Path(r['image']).parent == out / 'images' for r in rows)
    assert all(s['supervision']['eligible'] for s in source.steps)
    assert 'adjudication' not in json.dumps(rows)
    with pytest.raises(FileExistsError):
        candidate.write_candidate(out, source, plan, [], [])
    Path(rows[0]['image']).write_bytes(b'changed')
    with pytest.raises(ValueError, match='image mismatch'):
        ds.verify_images(tmp_path)


def test_disputed_terminal_requires_both_historical_success_and_support(tmp_path, monkeypatch):
    src, plan = example(tmp_path, monkeypatch)
    ss = src.steps[-2:]
    meta = dict(episode_id=TASK+':2', task=TASK)
    candidate.check_success(meta, 'Merge notes.', ss)
    second = dict(id=1, action='yes', necessary='yes', recovery='no')
    assert candidate.local_rule(plan[-1], second, ss)[0] == 'action_only'
    for key in ('action', 'necessary', 'recovery'):
        assert candidate.local_rule(plan[-1], {**second, key: 'unknown'}, ss)[0] == 'pending'
    for change in (dict(success=False), dict(total=0), dict(android_world_task='other'),
                   dict(invalid_action=True), dict(termination_requested=False)):
        with patch.dict(ss[-1]['outcome']['reward'], change), pytest.raises(ValueError, match='official'):
            candidate.check_success(meta, 'Merge notes.', ss)
    with pytest.raises(ValueError, match='incomplete'):
        candidate.check_success(meta, 'Merge notes.', ss[1:])


def test_wait_requires_matching_pixels_and_blind_judgment(tmp_path, monkeypatch):
    src, plan = example(tmp_path, monkeypatch)
    ss = src.steps[:4]
    ss[2]['decision']['action'] = dict(type='wait', duration_ms=1000)
    ss[3]['decision']['action'] = dict(type='tap', x=100, y=500)
    row = dict(plan[2], action_type='wait', wait_frame_change='clock_only')
    second = dict(id=2, necessary='no', recovery='no', action='yes', note='no')
    for i, pos in enumerate([(55, 18), (85, 20)], 2):
        image = Image.new('RGBA', (1080, 2400), 'white')
        image.putpixel(pos, (1, 2, 3, 255))
        image.save(tmp_path / f'{i}.png')
    assert candidate.local_rule(row, second, ss)[0] == 'history_only'
    assert candidate.local_rule(row, dict(second, necessary='yes'), ss)[0] == 'pending'
    assert candidate.local_rule(dict(row, label='uncertain'), second, ss)[0] == 'pending'
    assert candidate.local_rule(dict(row, wait_frame_change='clock_only'), dict(second, recovery='yes'), ss)[0] == 'pending'
    image.putpixel((123, 500), (1, 2, 3, 255))
    image.save(tmp_path/'3.png')
    with pytest.raises(ValueError, match='wait evidence changed'):
        candidate.local_rule(row, second, ss)


def test_reject_incomplete_plan_promoted_history_and_lost_coverage(tmp_path, monkeypatch):
    source, plan = example(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match='coverage'):
        candidate.project(source, plan[:-1])
    with pytest.raises(ValueError, match='supervision'):
        candidate.project(source, [dict(plan[0], original_target=False), *plan[1:]])
    plan[3]['mode'] = 'pending'
    with pytest.raises(ValueError, match='lose task'):
        candidate.write_candidate(tmp_path/'bad', source, plan, [], [])
    assert not (tmp_path/'bad').exists()
