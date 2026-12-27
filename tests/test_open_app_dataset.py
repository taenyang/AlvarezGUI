import json
from pathlib import Path

import pytest

from alvarezgui import working_memory as wm
from alvarezgui.policy_training import DatasetValidationError, validate_rows
from scripts.build_open_app_dataset import HOME, entry, plan, project


def step(sid, package, kind='tap', eligible=True):
    return dict(legacy_id=f'ClockTimerEntry:1:{sid}', step_uid=f's:{sid}',
                observation=dict(path=f'{sid}.png', foreground=package), supervision=dict(eligible=eligible),
                decision=dict(thought='Next.', memory_update={}, action={'type': kind}))


def test_replaces_only_the_actual_launcher_navigation():
    ep = dict(task_name='OpenAppTaskEval', goal='Open the dialer app.', runtime_backend='docker_emulator')
    home = HOME[ep['runtime_backend']]
    steps = [step(0, home, 'swipe'), step(1, home), step(2, 'com.google.android.dialer')]
    assert entry(ep, steps) == ('Dialer', 2)
    assert entry(ep, steps[1:]) == ('Dialer', 1)
    with pytest.raises(ValueError):
        entry(ep, [step(0, home, 'wait'), steps[2]])
    ep.update(task_name='SystemCopyToClipboard', runtime_backend='firecracker')
    assert entry(ep, [step(0, 'ca.zgrs.clipper', 'home'), step(1, HOME['firecracker'])]) == (None, 1)


def test_keeps_budget_and_does_not_invent_success():
    ep = dict(task_name='ClockTimerEntry', runtime_backend='firecracker')
    steps = [step(i, 'com.android.deskclock') for i in range(10)]
    home = step(0, HOME['firecracker'])
    items, mode = plan(ep, steps, home)
    assert mode == 'entry_only' and len(items) == 1 and items[0][0] is home
    assert items[0][1]['action'] == {'type': 'open_app', 'app_name': 'Clock'}
    assert plan(ep, steps[:-1], home)[1] == 'full'
    extended, mode = plan(ep, steps, home, keep_extra_step=True)
    assert mode == 'full' and len(extended) == 11
    assert extended[0] == items[0] and [s for s, _, _ in extended[1:]] == steps
    assert plan(ep, steps + [step(10, 'com.android.deskclock')], home, keep_extra_step=True)[1] == 'entry_only'


def test_training_flag_is_explicit_and_history_only_is_preserved():
    ep = dict(task_name='ClockTimerEntry', legacy_episode_id='ClockTimerEntry:1',
              runtime_backend='firecracker', goal='Set the timer.')
    home = step(0, HOME['firecracker'])
    steps = [step(0, 'com.android.deskclock', 'enter'), step(1, 'com.android.deskclock', 'back', False),
             step(2, 'com.android.deskclock', 'terminate')]
    steps[-1]['decision']['action']['reason'] = 'done'
    source = {}
    for s in (steps[0], steps[2]):
        target = dict(thought='Next.', memory={}, **s['decision']['action'])
        source[s['legacy_id']] = dict(memory_profile=wm.PATCH, output_format=wm.FORMAT, history_steps=wm.WINDOW,
                                      episode_id=ep['legacy_episode_id'], app_image='android_world:ClockTimerEntry:1',
                                      conversations=[{}, {'content': json.dumps(target)}], done=s is steps[2])
    items, _ = plan(ep, steps, home)
    rows = list(project(ep, items, source, Path('/train')))
    assert [r['step_id'] for r in rows] == [0, 1, 3]
    assert [h['type'] for h in rows[-1]['history']] == ['open_app', 'enter', 'back']
    assert not rows[0]['done'] and not rows[0]['reward']['success']
    validate_rows(rows, wm.FORMAT, 'sft')
    with pytest.raises(DatasetValidationError):
        validate_rows(rows, wm.FORMAT, 'grpo')
    for bad in (False, 'true', 1):
        with pytest.raises(DatasetValidationError):
            validate_rows([dict(rows[0], allow_open_app=bad)], wm.FORMAT, 'sft')
