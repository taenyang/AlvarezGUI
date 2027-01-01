"""V2.1 contract tests; no gated data, credentials, DB or desktop required."""
import hashlib
import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from alvarezgui import native_tools as nt, working_memory as wm
from alvarezgui.console_store import ConsoleStore, EvaluationNotReadyError, EvaluationRequest, RolloutGroup, summarize_trials
from alvarezgui.consumer import Consumer
from alvarezgui.node_agent import osworld_v2_tasks as v21
from alvarezgui.node_agent.android_tasks import TASK_SETS, default_instruction
from alvarezgui.node_agent.osworld import OsworldConfig
from alvarezgui.node_agent.osworld_v2 import Episode, OsworldV21Runtime, score_of, task_path, worker_runtime
from alvarezgui.node_agent.runtime import RuntimeOperationError
from alvarezgui.policy_output import parse_policy_output, policy_instruction
from alvarezgui.scheduler import Scheduler
from alvarezgui.task_store import TaskStore
from alvarezgui.tool_grammar import grammar


TASKS = TASK_SETS[v21.SET_NAME]['tasks']


def request(tasks, **kwargs):
    return EvaluationRequest(model_versions=['base'], tasks=tasks, **kwargs)


def test_catalog_and_budgets():
    assert [name for name in TASK_SETS if name.startswith('osworld-v2')] == [v21.SET_NAME]
    assert len(TASKS) == len(set(v21.IMAGES)) == 108
    assert len(v21.LANES['offline']) == 82 and len(v21.ONLINE) == 26
    assert not v21.LANES['offline'] & v21.ONLINE
    assert request(TASKS).max_steps == 200
    assert request(TASKS, max_steps=500).max_steps == 500
    assert default_instruction(**TASKS[53]) == 'OSWorld V2.1 · 054'
    v1 = TASK_SETS['osworld-eval-verified']['tasks'][:1]
    assert request(v1).max_steps == 5
    for tasks, kwargs in [(v1, dict(max_steps=81)), (TASKS, dict(max_steps=501)), (v1 + TASKS, {}),
                          ([dict(TASKS[0], instruction='override')], {}), (TASKS, dict(step_budget='official')),
                          ([dict(TASKS[0], app_image='osworld:v2_1/109')], {}), (TASKS[:1] * 2, {})]:
        with pytest.raises(ValueError):
            request(tasks, **kwargs)
    with pytest.raises(ValueError, match='evaluation-only'):
        RolloutGroup(group_id='x', task=TASKS[0])


def node(lane, **resources):
    return dict(node_id='v21-' + lane, role='docker', status='READY', capacity={'sandboxes': 1},
                resources=dict(dict(runtime_backend='osworld', osworld_release=v21.COMMIT,
                                    osworld_v21_lane=lane, osworld_images=list(v21.IMAGES)), **resources))


@patch('alvarezgui.scheduler.ensure_group')
def test_routing_no_cross_fill(_):
    scheduler = Scheduler.__new__(Scheduler)
    scheduler._offline_images = ['osworld:chrome/a']
    scheduler.redis = Mock()
    scheduler.group = 'group'
    scheduler.redis.xinfo_groups.return_value = [dict(name='group', pending=0, lag=0)]
    store = Mock()
    store.claim_next_queued.return_value = None
    for lane in v21.LANES:
        store.reset_mock()
        bad = node('online', osworld_release='main')
        stale = dict(node('offline'), status='UNREACHABLE')
        scheduler._osworld_dispatch(store, [node(lane), stale, bad])
        store.claim_next_queued.assert_called_once_with('osworld', allowed_images=sorted(v21.LANES[lane]),
                                                        excluded_images=None)
    store.reset_mock()
    legacy = node('online')['resources']
    del legacy['osworld_release'], legacy['osworld_v21_lane']
    scheduler._osworld_dispatch(store, [dict(node('online'), resources=legacy)])
    store.claim_next_queued.assert_not_called()


def test_no_v2_on_shared_stream():
    connection = Mock()
    connection.transaction.return_value = nullcontext()
    connection.execute.return_value.fetchone.return_value = None
    assert TaskStore(connection).claim_next_queued('osworld') is None
    query, params = connection.execute.call_args.args
    assert 'NOT' in query and 'starts_with' in query and v21.PREFIX in params


@patch('alvarezgui.console_store.RegistryStore')
def test_submission_requires_every_requested_image_before_allocating(_):
    connection = Mock()
    connection.transaction.return_value = nullcontext()
    connection.execute.return_value.fetchone.return_value = None
    store = ConsoleStore(connection)
    store.list_nodes = Mock(return_value=[node('offline')])
    with pytest.raises(EvaluationNotReadyError, match='26'):
        store.create_evaluation(request(TASKS), 'test')
    assert connection.execute.call_count == 1
    assert 'INSERT' not in connection.execute.call_args.args[0]


def test_summary_full_coverage_only():
    trials = [dict(**t, outcome='unsuccessful', reward_total=0.25, graded=True, model_steps=2, steps=2,
                   latencies_ms=[]) for t in TASKS]
    summary = summarize_trials(trials)
    assert summary['mean_score'] == .25 and summary['partial_successes'] == 108
    assert summarize_trials(trials[:82])['mean_score'] is None
    trials[-1].update(outcome='error', graded=False)
    summary = summarize_trials(trials)
    assert summary['mean_score'] is None and summary['graded'] == 107
    assert summary['mean_graded_reward'] == .25


@pytest.mark.parametrize('bad', [None, {}, {'score': None}, -1, float('nan'), 2, {'score': 1, 'm': float('inf')}])
def test_malformed_evaluator_not_a_zero(bad):
    with pytest.raises((ValueError, KeyError, TypeError)):
        score_of(bad)


def test_ask_only_explicit_v21_desktop():
    transition = dict(app='Editor', target=dict(role='button', name='Save'), expected_effect='Clarification',
                      previous_outcome='unknown', observed_target='unknown')
    text = nt.render(nt.assistant(dict(thought='Ask.', memory={'blocker': None}, type='ask_user',
                                       question='Which file?', transition=transition)))
    assert 'ask_user' not in grammar(nt.DESKTOP, False, True)
    assert 'ask_user' in grammar(nt.DESKTOP, False, True, allow_ask_user=True)
    with pytest.raises(ValueError):
        parse_policy_output(text, nt.DESKTOP, memory_profile=wm.PATCH)
    action = parse_policy_output(text, nt.DESKTOP, memory_profile=wm.PATCH, allow_ask_user=True)
    assert action['question'] == 'Which file?'
    action.pop('memory_update')
    assert 'Which file?' in policy_instruction('Save', nt.DESKTOP, [action], memory_profile=wm.PATCH, allow_ask_user=True)
    with pytest.raises(ValueError):
        nt.definitions(nt.ANDROID, allow_ask_user=True)


def env():
    e = Mock(instruction='task', action_history=['old'], _traj_no=0)
    e._get_obs.return_value = {'screenshot': b'first'}
    e.step.side_effect = lambda c, pause: ({'screenshot': b'new'}, 0, c in ('DONE', 'FAIL'), {})
    return e


@patch('alvarezgui.node_agent.osworld_v2.time.sleep')
def test_single_phase_wait_ask_and_structured_grade(sleep):
    e = env()
    e.user_simulator.respond.return_value = 'Budget.xlsx'
    e.evaluate.return_value = {'score': .4, 'partial_scores': {'one': {'weight': .4, 'score': 1}}}
    ep = Episode(e, {})
    assert ep.ask('Which file?')['reward']['user_response'] == 'Budget.xlsx'
    assert ep.steps == 1 and ep.frame == b'first'
    e.step.assert_not_called()
    assert not ep.step('WAIT')['done']
    result = ep.grade('max_steps')
    assert result['done'] and not result['reward']['success'] and result['reward']['total'] == .4
    assert result['reward']['osworld_result'] == e.evaluate.return_value
    with pytest.raises(RuntimeOperationError):
        ep.grade('terminate')
    e.evaluate.assert_called_once()


@pytest.mark.parametrize('first,expected', [(0, 0), (.15, .15), (.4, 1)])
@patch('alvarezgui.node_agent.osworld_v2.time.sleep')
def test_gates_and_phase_reset(sleep, first, expected):
    e = env()
    second_setup = Mock()
    phases = [dict(instruction='one', evaluate=lambda env: first, gate_min_score=.4),
              dict(instruction='two', setup=second_setup, evaluate=lambda env: .7)]
    ep = Episode(e, SimpleNamespace(get_phases=lambda: phases))
    result = ep.step('DONE')
    if first == .4:
        assert not result['done'] and e.instruction == 'two' and ep.phase_start == 1
        assert e.action_history == [] and e._traj_no == 1
        second_setup.assert_called_once_with(e.setup_controller, use_proxy=False)
        result = ep.step('DONE')
    else:
        second_setup.assert_not_called()
    assert result['done'] and result['reward']['total'] == expected


@pytest.mark.parametrize('stop_at', [1, 2, 3, None])
@patch('alvarezgui.node_agent.osworld_v2.time.sleep')
def test_four_phase_boundary_and_state_reset(sleep, stop_at):
    # Synthetic protocol fixture only. No official task setup or evaluator is replaced.
    e = env()
    e.user_simulator.respond.return_value = 'sample answer'
    thresholds = [.35, .30, .10, .25]
    phases = []
    for i, limit in enumerate(thresholds, 1):
        phase = dict(instruction=f'stage {i}', setup=Mock(), evaluate=Mock(return_value=limit - .01 if i == stop_at else limit))
        if i < 4:
            phase['gate_min_score'] = limit
        phases.append(phase)
    ep = Episode(e, SimpleNamespace(get_phases=lambda: phases))
    last = stop_at or 4
    for i in range(1, last + 1):
        assert ep.env is e and ep.phase_index == i and ep.phase_start == 2 * (i - 1)
        assert ep.dialogue == [] and e.instruction == f'stage {i}'
        if i > 1:
            assert e.action_history == [] and e._step_no == 0 and e._traj_no == i - 1
            phases[i - 1]['setup'].assert_called_once_with(e.setup_controller, use_proxy=False)
        ep.ask('question')
        e.action_history.append('previous action')
        e._step_no = 1
        assert not ep.step('WAIT')['done']
        result = ep.grade('max_steps')
        assert result['done'] is (i == last)
    assert result['reward']['total'] == pytest.approx(sum(thresholds[:last]) - (.01 if stop_at else 0))
    assert len(result['reward']['osworld_result']['phase_results']) == last
    for phase in phases[last:]:
        phase['setup'].assert_not_called()
        phase['evaluate'].assert_not_called()


def test_budget_per_phase_and_memory_reset():
    c = Consumer.__new__(Consumer)
    c.lease_ttl = None
    c.runtime = Mock(spec=OsworldV21Runtime)
    c.runtime.observe.side_effect = [dict(phase_start=0, phase_instruction='one', user_dialogue=[]),
                                     dict(phase_start=1, phase_instruction='two', user_dialogue=[])]
    c.runtime.execute.return_value = dict(done=False, reward={'total': 0})
    c.runtime.finish_at_step_limit.side_effect = [dict(done=False, reward={'phase': {'score': .2}}),
                                                  dict(done=True, reward={'total': 1})]
    c._next_action = Mock(return_value=({'type': 'enter'}, None))
    c._final_observation = Mock(return_value={})
    c._destroy = Mock()
    c._upload_observation = Mock(return_value={})
    contexts = iter(dict(task_type='osworld', status='RUNNING_ENV', max_steps=1, current_step=i,
                         memory={'progress': 'old'}) for i in range(2))
    c._store_call = lambda name, *args: next(contexts) if name == 'get_execution_context' else True
    c._run_episode('t', 'e', 's', 'l')
    second = c._next_action.call_args.args[0]
    assert second['instruction'] == 'two' and not second['memory']
    assert c.runtime.finish_at_step_limit.call_count == 2


def test_verify_task_before_python_import(tmp_path):
    p = tmp_path / 'evaluation_examples/task_class/task_054.py'
    p.parent.mkdir(parents=True)
    p.write_bytes(b'# fixture')
    hashes = {p.name: {'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}}
    assert task_path(tmp_path, hashes, v21.IMAGES[53]) == p
    p.write_bytes(b'# changed')
    with pytest.raises(ValueError, match='hash mismatch'):
        task_path(tmp_path, hashes, v21.IMAGES[53])


def test_attached_worker_enables_strict_setup_transport(tmp_path, monkeypatch):
    import os
    import sys
    from alvarezgui.node_agent.osworld_v2 import attached_env

    monkeypatch.setenv('OSWORLD_STRICT_SETUP_TRANSPORT', '0')
    monkeypatch.setattr(sys, 'path', sys.path.copy())
    monkeypatch.setitem(sys.modules, 'desktop_env', SimpleNamespace(__file__=str(tmp_path / '__init__.py')))
    monkeypatch.setitem(sys.modules, 'desktop_env.desktop_env', SimpleNamespace(
        DesktopEnv=object, PythonController=object, SetupController=object))
    monkeypatch.setitem(sys.modules, 'desktop_env.providers.volume', SimpleNamespace(verify_linux_guest_volume=Mock()))
    monkeypatch.setitem(sys.modules, 'task_loader', SimpleNamespace(
        __file__=str(tmp_path / 'task_loader.py'), load_task_from_file=Mock()))
    attached_env(tmp_path)
    assert os.environ['OSWORLD_STRICT_SETUP_TRANSPORT'] == '1'


def test_renamed_disk_is_not_a_release(tmp_path):
    from alvarezgui.node_agent.osworld_v2 import verify_disk

    disk = tmp_path / 'osworld-v2-ubuntu-x86.qcow2'
    disk.write_bytes(b'wrong base')
    with pytest.raises(ValueError, match='disk digest mismatch'):
        verify_disk(disk)


@patch('alvarezgui.node_agent.osworld.time.sleep')
def test_v21_waits_for_full_desktop_before_setup(sleep, tmp_path):
    import struct

    def header(width, height):
        return b'\x89PNG\r\n\x1a\n\0\0\0\rIHDR' + struct.pack('>II', width, height)

    runtime = OsworldV21Runtime.__new__(OsworldV21Runtime)
    runtime.config = OsworldConfig('docker', tmp_path, tmp_path)
    with patch('alvarezgui.node_agent.osworld.OsworldRuntime._screenshot',
               side_effect=[header(1280, 800), header(1920, 1080)]) as screenshot:
        runtime._wait_ready('probe')
    assert screenshot.call_count == 2
    sleep.assert_called_once()


@pytest.mark.parametrize('reference', ['registry', 'local', 'mutable'])
def test_worker_image_pinned_on_load_and_boot(tmp_path, monkeypatch, reference):
    from alvarezgui.node_agent import osworld_v2 as worker
    image = 'example/image@sha256:' + 'a' * 64
    cfg_image = {'registry': image, 'local': worker.UBUNTU_IMAGE_ID, 'mutable': 'ow21/runtime:locked'}[reference]
    disk = tmp_path / 'base.qcow2'
    disk.touch()
    root = tmp_path / 'benchmark_releases'
    root.mkdir()
    manifest = dict(provider_images={'docker': {'ubuntu': dict(runtime_image=image, artifact_path=disk.name + '.zip')}},
                    assets={'commit': 'test'})
    (root / 'osworld-v2.1.json').write_text(json.dumps(manifest))
    monkeypatch.setenv('OSWORLD_FILE_BASE_URL', str(tmp_path))
    config = OsworldConfig('docker', tmp_path, tmp_path, image=cfg_image, vm_image=disk)
    settings = SimpleNamespace(osworld_v21_root=tmp_path, osworld_v21_acceptance=None,
                               server_mode='worker', osworld_eval_timing='reference')
    runtime = Mock(config=config)
    runtime._docker.return_value.stdout = json.dumps([dict(Id=worker.UBUNTU_IMAGE_ID, Os='linux', Architecture='amd64')])
    for key in ('verify_release', 'verify_assets', 'verify_disk'):
        monkeypatch.setattr(worker, key, Mock())
    monkeypatch.setattr(worker, 'OsworldV21Runtime', Mock(return_value=runtime))
    if reference == 'mutable':
        with pytest.raises(ValueError, match='pinned Ubuntu'):
            worker_runtime(settings, config, probe_image=v21.IMAGES[0])
        runtime._docker.assert_not_called()
    else:
        assert worker_runtime(settings, config, probe_image=v21.IMAGES[0]) is runtime
        runtime._docker.assert_called_once_with('image', 'inspect', cfg_image)
        assert runtime.lane is None


@pytest.mark.parametrize('wrong', [dict(Id='sha256:' + '1' * 64), dict(Os='windows'), dict(Architecture='arm64')])
def test_worker_rejects_unexpected_docker_identity(wrong):
    from alvarezgui.node_agent import osworld_v2 as worker
    runtime = Mock()
    details = dict(Id=worker.UBUNTU_IMAGE_ID, Os='linux', Architecture='amd64')
    runtime._docker.return_value.stdout = json.dumps([{**details, **wrong}])
    with pytest.raises(ValueError, match='linux/amd64'):
        worker.verify_runtime_image(runtime)


@pytest.mark.parametrize('phased', [False, True])
@pytest.mark.parametrize('reply', ['exception', '', '  ', '[refusal]: test', 'NO', 'no_call'])
@patch('alvarezgui.node_agent.osworld_v2.time.sleep')
def test_grade_service_failure_cannot_become_zero(sleep, reply, phased):
    def generate_text():
        if reply == 'exception':
            raise TimeoutError('private request details')
        return reply

    client = SimpleNamespace(generate_text=generate_text, generate_chat=lambda: 'ok')

    def evaluate(*args):
        if reply != 'no_call':
            try:
                generate_text()  # imported alias, not a lookup via the client at call time
            except TimeoutError:
                pass
        return 0

    e = env()
    e.evaluate = evaluate
    phases = [dict(instruction='one', evaluate=evaluate)] if phased else []
    ep = Episode(e, SimpleNamespace(get_phases=lambda: phases), grading_client=client)
    if reply in ('NO', 'no_call'):
        assert ep.grade('terminate')['reward']['total'] == 0
    else:
        with pytest.raises(RuntimeOperationError, match='grading service'):
            ep.grade('terminate')
        assert ep.results == []


def test_worker_rejects_mixed_lane_before_import(tmp_path):
    report = tmp_path / 'acceptance.json'
    report.write_text(json.dumps(dict(node_id='test', commit=v21.COMMIT, lane='offline', tasks=['054', '006'])))
    settings = SimpleNamespace(osworld_v21_root=tmp_path, osworld_v21_acceptance=report,
                               server_mode='worker', osworld_eval_timing='reference', node_id='test')
    with pytest.raises(ValueError, match='partition'):
        worker_runtime(settings, OsworldConfig('docker', tmp_path, tmp_path))


@patch('alvarezgui.node_agent.osworld_v2.time.sleep')
@patch('alvarezgui.node_agent.osworld_v2.attached_env')
def test_worker_lifecycle_no_v1_fallback(attached, sleep, tmp_path):
    path = tmp_path / 'evaluation_examples/task_class/task_054.py'
    path.parent.mkdir(parents=True)
    path.write_bytes(b'# fixture')
    disk = tmp_path / 'base.qcow2'
    disk.touch()
    hashes = {path.name: {'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}}
    e = env()
    e.evaluate.return_value = .25
    attached.return_value = (Mock(return_value=e), Mock(return_value=dict(id='054', volume_size=64)))
    runtime = OsworldV21Runtime(OsworldConfig('docker', tmp_path, tmp_path, vm_image=disk), tmp_path,
                                 {v21.IMAGES[53]}, hashes)
    runtime._docker, runtime._wait_ready = Mock(), Mock()
    with pytest.raises(RuntimeOperationError):
        runtime.create('s', reference_timing=True, app_image=v21.IMAGES[5])
    runtime.create('s', reference_timing=True, app_image=v21.IMAGES[53])
    args = runtime._docker.call_args.args
    assert f'{disk}:/base.qcow2:ro' in args and f'{disk}:/System.qcow2:ro' not in args
    assert 'DISK_SIZE=32G' in args  # the separate data disk
    assert args[-1] == '64G' and 'qemu-img create' in args[-3] and '/boot.qcow2' in args[-3]
    initialized = runtime.initialize_task('s', 'osworld', v21.IMAGES[53], 'placeholder', reference_timing=True)
    assert initialized['instruction'] == 'task'
    runtime.execute('s', {'type': 'tap', 'x': 500, 'y': 500})
    assert 'pyautogui.click(' in e.step.call_args.args[0]
    assert runtime.execute('s', {'type': 'terminate', 'reason': 'done'})['reward']['total'] == .25
    runtime.destroy('s')
    e.close.assert_called_once()
    assert not runtime.episodes and not runtime.pending and not runtime._port_for


@pytest.mark.parametrize('size', [None, 32, 50, 60, 64, 80, 100])
def test_v21_cold_boot_grows_only_the_system_overlay(tmp_path, size):
    disk = tmp_path / 'base.qcow2'
    runtime = OsworldV21Runtime.__new__(OsworldV21Runtime)
    runtime.config = OsworldConfig('docker', tmp_path, tmp_path, vm_image=disk, image='pinned-image')
    runtime.pending = {'s': {'volume_size': size}}
    args = runtime._cold_boot_args('s')
    if size is None or size <= 50:
        assert args == ['-v', f'{disk}:/System.qcow2:ro', 'pinned-image']
    else:
        assert args[:5] == ['-v', f'{disk}:/base.qcow2:ro', '--entrypoint', '/usr/bin/tini', 'pinned-image']
        assert args[-1] == f'{size}G'
        assert '-b /base.qcow2 /boot.qcow2 "$1"' in args[-3]
        assert args[-3].endswith('exec /run/entry.sh')


def test_gated_asset_snapshot_validates_git_and_lfs(tmp_path, monkeypatch):
    from alvarezgui.node_agent import osworld_v2 as v2

    assets = tmp_path / 'snapshot'
    assets.mkdir()
    git_id = hashlib.sha1(b'blob 3\0abc', usedforsecurity=False).hexdigest()
    lfs_id = hashlib.sha256(b'data').hexdigest()
    metadata = {'sha': 'revision', 'files': [{'rfilename': 'a', 'blobId': git_id, 'size': 3},
                                            {'rfilename': 'b', 'lfs': {'sha256': lfs_id}, 'size': 4}]}
    (tmp_path / 'snapshot.index.json').write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='index mismatch'):
        v2.verify_assets(assets, 'revision')
    index = json.dumps({'a': [3, git_id], 'b': [4, lfs_id]}, separators=(',', ':')).encode()
    monkeypatch.setattr(v2, 'ASSET_INDEX_SHA256', hashlib.sha256(index).hexdigest())
    (assets / 'a').write_bytes(b'abc')
    with pytest.raises(ValueError, match='incomplete'):
        v2.verify_assets(assets, 'revision')
    (assets / 'b').write_bytes(b'data')
    v2.verify_assets(assets, 'revision')
    (assets / 'b').write_bytes(b'fake')
    with pytest.raises(ValueError, match='digest mismatch'):
        v2.verify_assets(assets, 'revision')
