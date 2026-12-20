import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

from alvarezgui.trajectory import TrajectoryDataset

with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1] / 'scripts'), *sys.path]):
    from scripts import skill_curriculum as skill


def test_skill_rules_use_operation_and_context_not_just_length():
    assert skill.family('ExpenseAddMultipleFromGallery') == 'cross_app'
    with pytest.raises(ValueError, match='unclassified'):
        skill.family('OtherTask')
    action = {'type': 'tap'}
    assert skill.bucket('SystemWifiTurnOn', action, {'device_control'}, False)[0] == 'basic'
    assert skill.bucket('MarkorEditNote', action, {'file_editing'}, False)[0] == 'standard'
    assert skill.bucket('VlcCreateTwoPlaylists', action, {'ordered_objects'}, False)[0] == 'hard'
    assert skill.bucket('BrowserMaze', action, {'spatial'}, True)[0] == 'recovery'
    assert skill.bucket('NotesIsTodo', {'type': 'terminate', 'answer': 'No'}, {'lookup'}, False)[0] == 'hard'


def test_all_recordable_tasks_have_skill_rules():
    from alvarezgui.rsi import EVAL_NAMES, NOOP_EVAL_TASKS
    for task in EVAL_NAMES - NOOP_EVAL_TASKS:
        assert skill.family(task)


def test_rsi_labels_steps_not_episode_length_and_preserves_replay():
    from alvarezgui.skill_buckets import annotate_round
    dataset = TrajectoryDataset()
    rows = []
    for i, action in enumerate(('back', 'tap', 'terminate', 'tap')):
        key = f'task:{i}'
        dataset.steps.append(dict(step_uid=key, step_id=i + 17, decision=dict(action={'type': action}),
                                  supervision={'kind': 'demonstration'}))
        dataset.sampling.append(dict(sample_id=key, step_uid=key, role='new_demo' if i < 3 else 'replay'))
        rows.append(dict(id=key, group_id='RecipeAddMultipleRecipesFromMarkor'))
    dataset.sampling[-1]['sft_bucket'] = rows[-1]['sft_bucket'] = 'basic'
    counts = annotate_round(dataset, rows)
    assert [r['sft_bucket'] for r in rows] == ['basic', 'hard', 'standard', 'basic']
    assert counts == {'new_demo': {'basic': 1, 'hard': 1, 'standard': 1}, 'replay': {'basic': 1}}
    assert 'cross_app' in dataset.sampling[1]['curriculum']['skills']
    assert dataset.sampling[1]['curriculum']['reason'] == 'composite_task'
    assert 'curriculum' not in rows[1]


def test_all_emulator_tasks_have_one_skill_family_but_never_invent_corrections():
    from alvarezgui.node_agent.android_world_tasks import DOCKER_TASKS
    for task in DOCKER_TASKS:
        assert sum(task in tasks for tasks in skill.FAMILIES.values()) == 1
        category, _ = skill.bucket(task, {'type': 'tap'}, {skill.family(task)}, False)
        assert category in {'basic', 'standard', 'hard'}
    assert skill.family('MarkorCreateNoteAndSms') == 'cross_app'
    assert skill.family('SimpleSmsSendReceivedAddress') == 'message_transfer'
    assert skill.bucket('SimpleSmsResend', {'type': 'text'}, {'message_transfer'}, False)[0] == 'hard'


def test_recovery_requires_an_unbroken_visible_history_chain():
    steps = [dict(step_uid=str(i), supervision=dict(eligible=i != 0, kind='mistake' if not i else 'demonstration'))
             for i in range(10)]
    plan = {str(i): dict(label='recovery', mode='full') for i in range(10)}
    plan['0'] = dict(label='history', mode='history_only')
    assert skill.recovery_anchor(steps, 8, plan) == '0'
    assert skill.recovery_anchor(steps, 9, plan) is None
    for label, mode in [('wrong', 'pending'), ('redundant', 'history_only'), ('wrong', 'action_only'), ('keep', 'full')]:
        plan['1'] = dict(label=label, mode=mode)
        assert skill.recovery_anchor(steps, 2, plan) is None
    plan['1'] = dict(label='wrong', mode='history_only', adjudication={'reviewer': 'claude-opus-5-5'})
    assert skill.recovery_anchor(steps, 2, plan) is None
    steps[1]['supervision']['eligible'] = False
    assert skill.recovery_anchor(steps, 2, plan) == '1'


def test_clock_change_is_not_visible_recovery_but_target_swatch_is(tmp_path):
    a = Image.new('RGB', (1080, 2400), 'white')
    a.paste('orange', (495, 1450, 585, 1540))
    a.paste('orange', (460, 280, 620, 350))
    a.save(tmp_path/'a.png')
    a.putpixel((95, 21), (0, 0, 0))
    a.save(tmp_path/'b.png')
    step = dict(decision=dict(action=dict(type='tap', x=500, y=623)), observation={'path':'a.png'})
    following = dict(observation={'path':'b.png'})
    assert skill.visible_effect(tmp_path, 'BrowserMaze', step, following) is None
    assert skill.visible_effect(tmp_path, 'BrowserDraw', step, following) == 'target_swatch'
    a.putpixel((800, 600), (0, 0, 0))
    a.save(tmp_path/'b.png')
    assert skill.visible_effect(tmp_path, 'BrowserMaze', step, following) == 'visual_change'


def test_historical_reviews_never_become_weighted_corrections(tmp_path):
    data = TrajectoryDataset(episodes=[dict(episode_uid='ep', legacy_episode_id='BrowserMaze:7', task_name='BrowserMaze')])
    hints, plan = {}, {}
    for i in range(3):
        key = f'ep:{i}'
        act = dict(type='tap' if i != 2 else 'terminate')
        data.steps.append(dict(step_uid=key, episode_uid='ep', step_id=i, decision=dict(action=act),
                               observation=dict(image_id=key), supervision=dict(eligible=i>0, kind='mistake' if not i else 'demonstration')))
        if i:
            data.sampling.append(dict(step_uid=key, role='replay', weight=1))
        hints[key] = dict(action=act, episode_id='BrowserMaze:7', skills=[act['type']])
        plan[key] = dict(step_id=i, episode_id='BrowserMaze:7', image_id=key, action_type=act['type'],
                         mode='full' if i else 'history_only', label=['history', 'recovery', 'keep'][i])
    plan['held'] = dict(episode_id='Other:8', step_id=1, label='recovery')
    with patch.object(skill, 'visible_effect', return_value='visual_change'):
        audit = skill.annotate(data, plan, hints, tmp_path)
    assert [s['sft_bucket'] for s in data.sampling] == ['recovery', 'standard']
    assert all(s['role'] == 'replay' and s['weight'] == 1 for s in data.sampling)
    assert [a['result'] for a in audit] == ['recovery', 'held_episode']
    assert not data.corrections
    hints['ep:1']['action'] = {'type': 'home'}
    with pytest.raises(ValueError, match='inconsistent step'):
        skill.annotate(data, plan, hints, tmp_path)
