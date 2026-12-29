import hashlib
import io
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from PIL import Image

from alvarezgui.node_agent.android_world_tasks import DOCKER_TASKS, NOOP_EVAL_TASKS, runtime_for_task
from alvarezgui.node_agent.runtime import RuntimeOperationError
from alvarezgui.node_agent.teacher_broker import TeacherBroker, TeacherLease
from alvarezgui.rsi import EVAL_NAMES, complete_diagnosis, compare, fetch_trials
from alvarezgui.trajectory import assemble
from scripts import teach_android_world as teach

with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1] / 'scripts'), *sys.path]):
    from build_teacher_dataset import load
    from rsi_quality import raw_examples
    from rsi_replay import ReplayPool, eligible


def test_full_suite_routes_and_separate_scores():
    base = [dict(version='v', task=t, trial=i, state='fail') for t in EVAL_NAMES for i in range(4)]
    _, picks = complete_diagnosis(base, 'v')
    assert len(picks) == 109
    assert {p['task'] for p in picks if p['runtime_backend'] == 'emulator'} == DOCKER_TASKS
    assert not {p['task'] for p in picks} & NOOP_EVAL_TASKS
    result = compare(base, [dict(x, version='new', state='ok') for x in base])
    assert {k: v['tasks'] for k, v in result['by_runtime'].items()} == {'noop': 7, 'firecracker': 95, 'emulator': 14}
    assert result['by_runtime']['emulator']['new_ok'] == 56
    for row in base:
        if row['task'] == 'SimpleSmsSend' and row['trial'] == 0:
            row['state'] = 'infra'
    assert 'SimpleSmsSend' not in {p['task'] for p in complete_diagnosis(base, 'v')[1]}


def test_actual_runtime_mismatch_is_not_a_student_failure():
    c = Mock()
    c.execute.return_value.fetchall.return_value = [dict(version='m', app_image='android_world:SimpleSmsSend:1000000',
        seed=0, status='FAILED', cancel_reason=None, result={'final_reward': {'success': False}},
        runtime_backend='emulator', actual_runtime_backend='firecracker')]
    assert fetch_trials(c, 'eval')[0]['state'] == 'infra'


@pytest.fixture
def broker(tmp_path):
    runtime = Mock()
    runtime.initialize_task.return_value = {'instruction': 'Send a test message'}
    runtime.observe.return_value = {'image_uri': (tmp_path / 'screen.png').as_uri()}
    runtime.execute.return_value = dict(done=False, reward={'success': False})
    broker = TeacherBroker(runtime, tmp_path, limit=2)
    try:
        yield broker
    finally:
        broker.close()


def test_two_exclusive_sessions_release_on_eof_and_failure(broker, tmp_path):
    runtime = broker.runtime
    released = threading.Event()
    runtime.destroy.side_effect = lambda sid: released.set()
    assert broker.path.stat().st_mode & 0o777 == 0o600
    a = TeacherLease(tmp_path, 'SimpleSmsSend', 7)
    b = TeacherLease(tmp_path, 'CameraTakePhoto', 9)
    assert a.sandbox != b.sandbox
    with pytest.raises(RuntimeOperationError):
        TeacherLease(tmp_path, 'SimpleSmsSend', 8)
    assert runtime.create.call_count == 2
    a.look()
    runtime.pause.assert_called_once_with(a.sandbox)
    a.observe(a.sandbox)
    runtime.resume.assert_called_once_with(a.sandbox)
    assert runtime.observe.call_count == 2
    a.close()
    assert released.wait(timeout=2)
    runtime.destroy.assert_called_once_with(a.sandbox)
    released.clear()
    runtime.execute.side_effect = RuntimeOperationError('lost device')
    with pytest.raises(RuntimeOperationError, match='lost device'):
        b.execute(b.sandbox, {'type': 'back'})
    assert released.wait(timeout=2)
    assert runtime.execute.call_count == 1 and runtime.destroy.call_count == 2


@pytest.mark.parametrize(('task', 'seed'), [('SimpleSmsSend', 1000000), ('SimpleSmsSend', 200),
                                            ('SimpleSmsSend', True), ('MarkorMergeNotes', 9), ('SystemWifiTurnOnVerify', 1)])
def test_training_lease_rejects_other_tasks_and_seeds(broker, tmp_path, task, seed):
    with pytest.raises(RuntimeOperationError):
        TeacherLease(tmp_path, task, seed)
    broker.runtime.create.assert_not_called()


def test_camera_preview_exception_requires_known_controls_and_never_applies_to_interventions():
    from alvarezgui import teacher_capture as capture
    def png(point):
        buf = io.BytesIO()
        image = Image.new('RGB', (1080, 2400), 'white')
        image.putpixel(point, (0, 0, 0))
        image.save(buf, 'PNG')
        return buf.getvalue()
    a, b = png((500, 1200)), png((600, 1800))
    tap = dict(type='tap', x=500, y=900)
    assert capture.match_capture('CameraTakePhoto', a, b, tap, intervention=False) is None
    with patch.object(capture, '_CAMERA_CONTROLS', hashlib.sha256(b'\xff'*(1080*250*3)).hexdigest()):
        assert capture.match_capture('CameraTakePhoto', a, b, tap, intervention=False) == 'camera_preview'
        swipe = dict(type='swipe', x1=150, x2=800, y1=500, y2=500)
        assert capture.match_capture('CameraTakeVideo', a, b, swipe, intervention=False) is None
        with patch.object(capture, '_CAMERA_PHOTO_UPPER', hashlib.sha256(b'\xff'*(1080*1024*3)).hexdigest()):
            assert capture.match_capture('CameraTakeVideo', a, b, swipe, intervention=False) == 'camera_preview'
            assert capture.match_capture('CameraTakeVideo', a, b, swipe, intervention=True) is None
            assert capture.match_capture('CameraTakeVideo', a, b, dict(swipe, x1=5), intervention=False) is None
            assert capture.match_capture('CameraTakePhoto', a, b, swipe, intervention=False) is None
        assert capture.match_capture('CameraTakePhoto', a, b, tap, intervention=True) is None
        assert capture.match_capture('CameraTakePhoto', a, b, dict(tap, y=500), intervention=False) is None
        assert capture.match_capture('CameraTakePhoto', a, png((500, 2150)), tap, intervention=False) is None
        assert capture.match_capture('SimpleSmsSend', a, b, tap, intervention=False) is None
        assert capture.match_capture('CameraTakePhoto', a, b, dict(type='terminate', reason='done'), intervention=False) is None
    done = dict(type='terminate', reason='done')
    def touched(data):
        image = Image.open(io.BytesIO(data))
        image.paste('red', (539, 2178, 541, 2180))
        buf = io.BytesIO()
        image.save(buf, 'PNG')
        return buf.getvalue()
    with patch.object(capture, '_CAMERA_STRIP', hashlib.sha256(b'\xff'*(1080*250*3)).hexdigest()):
        assert capture.match_capture('OpenAppTaskEval', a, b, done, intervention=False) == 'camera_preview'
        assert capture.match_capture('OpenAppTaskEval', a, b, tap, intervention=False) is None
        assert capture.match_capture('OpenAppTaskEval', a, b, done, intervention=True) is None
        assert capture.match_capture('CameraTakePhoto', a, b, done, intervention=False) is None
        a, b = touched(a), touched(b)
        assert capture.match_capture('CameraTakePhoto', a, b, done, intervention=False) == 'camera_preview'
        assert capture.match_capture('CameraTakePhoto', a, b, done, intervention=True) is None
        assert capture.match_capture('CameraTakeVideo', a, b, done, intervention=False) is None
        assert capture.match_capture('CameraTakePhoto', a, b, tap, intervention=False) is None
        assert capture.match_capture('CameraTakePhoto', a, png((505, 2120)), done, intervention=False) is None


@pytest.mark.parametrize('state,action', [
    ('menu', dict(type='tap', x=110, y=580)),
    ('ready', dict(type='tap', x=500, y=920)),
    ('recording', dict(type='tap', x=500, y=920)),
    ('stopped', dict(type='terminate', reason='done')),
])
def test_video_preview_needs_stable_controls_and_specific_action(state, action):
    from alvarezgui import teacher_capture as capture
    def png(x, y):
        image = Image.new('RGB', (1080, 2400), 'white')
        image.putpixel((x, y), (0, 0, 0))
        buf = io.BytesIO()
        image.save(buf, 'PNG')
        return buf.getvalue()
    a, b = png(45, 1400), png(770, 1580)
    assert capture.match_capture('CameraTakeVideo', a, b, action, intervention=False) is None
    with patch.object(capture, '_video_state', return_value=state):
        assert capture.match_capture('CameraTakeVideo', a, b, action, intervention=False) == 'video_preview'
        assert capture.match_capture('CameraTakeVideo', a, b, action, intervention=True) is None
        assert capture.match_capture('CameraTakeVideo', a, b, {'type':'back'}, intervention=False) is None
        assert capture.match_capture('CameraTakeVideo', a, png(600, 222), action, intervention=False) is None
    with patch.object(capture, '_video_state', side_effect=[state, 'different']):
        assert capture.match_capture('CameraTakeVideo', a, b, action, intervention=False) is None


def test_sms_status_noise_is_not_a_caret_or_a_radio_setting():
    from alvarezgui.teacher_capture import match_capture
    def png(*points):
        im = Image.new('RGBA', (1080, 2400), 'white')
        for point in points:
            im.putpixel(point, (1, 2, 3, 255))
        buf = io.BytesIO()
        im.save(buf, 'PNG')
        return buf.getvalue()
    a, b = png(), png((122, 52), (950, 65))
    action = {'type': 'tap', 'x': 500, 'y': 510}
    for task in ('SimpleSmsSend', 'MarkorCreateNoteAndSms', 'SimpleSmsReply', 'SimpleSmsReplyMostRecent',
                 'SimpleSmsResend', 'SimpleSmsSendClipboardContent', 'SimpleSmsSendReceivedAddress'):
        assert match_capture(task, a, b, action, intervention=False) == 'emulator_status'
        assert match_capture(task, a, b, action, intervention=True) is None
        assert match_capture(task, a, png((42, 327)), action, intervention=False) is None
        assert match_capture(task, b, png((100, 200)), action, intervention=False) is None
    assert match_capture('SystemWifiTurnOff', a, b, action, intervention=False) is None


def test_emulator_never_falls_back_to_firecracker_when_worker_missing(tmp_path):
    args = SimpleNamespace(task='CameraTakePhoto', seed=7, commands=Path('-'), out=tmp_path,
                           resume=False, rootfs=None, env_file=tmp_path, require_capture=True)
    with patch.object(teach, 'Settings', return_value=SimpleNamespace(data_dir=tmp_path)), \
         patch.object(teach, 'runtime_from_settings') as local, pytest.raises(OSError):
        teach.main(args)
    local.assert_not_called()


def test_emulator_recording_uses_worker_goal_and_round_trips_into_replay(broker, tmp_path):
    runtime = broker.runtime
    task = 'SimpleSmsSend'
    eid = f'{task}:7'
    path = tmp_path/'screen.png'
    Image.new('RGB', (16, 20), 'orange').save(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    actions = [dict(type='tap', x=200, y=300), dict(type='terminate', reason='done')]
    runtime.execute.side_effect = [dict(done=False, reward={'success':False,'total':0}),
        dict(done=True, reward=dict(success=True, total=1, reward_version='android-world-v1',
                                    android_world_task=task, termination_requested=True))]
    lines = ''.join('look\n' + json.dumps(dict(input_sha256=digest, input_step=i, thought='Button visible', action=a))
                    + '\n' for i, a in enumerate(actions))
    args = SimpleNamespace(task=task, seed=7, commands=Path('-'), out=tmp_path,
                           resume=False, rootfs=None, env_file=tmp_path, require_capture=True)
    with patch.object(teach, 'Settings', return_value=SimpleNamespace(data_dir=tmp_path)), \
         patch.object(teach, 'runtime_from_settings') as local, patch.object(teach, 'default_instruction') as default, \
         patch.object(teach.sys, 'stdin', io.StringIO(lines)), patch.object(teach.signal, 'signal'), patch.object(teach, 'emit'):
        assert teach.main(args) == 0
    default.assert_not_called()
    local.assert_not_called()
    sandbox = runtime.create.call_args.args[0]
    runtime.create.assert_called_once_with(sandbox, teacher=True)
    runtime.destroy.assert_called_once_with(sandbox)
    assert runtime.pause.call_count == runtime.resume.call_count == 2
    raw = load(tmp_path)
    assert len(raw[eid]) == 2 and all(r['runtime_backend'] == runtime_for_task(task) for r in raw[eid])
    assert raw[eid][0]['conversations'][0]['content'] == 'Send a test message'
    assert eligible(eid, [dict(raw[eid][0], runtime_backend='docker_emulator')])
    assert not eligible(eid, [dict(raw[eid][0], runtime_backend='firecracker')])
    assert not eligible(eid, [{k:v for k,v in raw[eid][0].items() if k != 'runtime_backend'}])
    chosen, drops = raw_examples(raw, {}, {task})
    assert not drops
    for row in chosen[eid]:
        row['source'] = 'teacher'
    qc = dict(dataset_version='new', policy_version='test', round_id='r', selection='raw-v1',
              replay_pool={'selected':{}}, corrections={}, added=[dict(episode_id=eid, mistakes=[])])
    ds = assemble(raw, chosen, chosen[eid], qc, {}, tmp_path)
    assert ds.episodes[0]['runtime_backend'] == 'emulator'
    rows = ds.export(tmp_path)
    assert all(r['runtime_backend'] == 'emulator' for r in rows)
    assert 'emulator' not in json.dumps(rows[0]['conversations'])
    pool = ReplayPool()
    pool.add('new', rows, qc)
    assert eid in pool.episodes
    ds.episodes[0]['runtime_backend'] = 'firecracker'
    with pytest.raises(ValueError, match='runtime'):
        ds.export(tmp_path)
    raw[eid][-1]['reward']['android_world_task'] = 'CameraTakeVideo'
    assert eid in raw_examples(raw, {}, {task})[1]
