import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import check_osworld_v21_docker as probe


def container(disk):
    return dict(Image=probe.IMAGE_ID, State={'Running': True},
                Mounts=[dict(Destination='/System.qcow2', Source=str(disk), RW=False)],
                HostConfig={'Devices': [{'PathInContainer': '/dev/kvm'}]},
                NetworkSettings={'Ports': {f'{p}/tcp': [{'HostIp': '127.0.0.1', 'HostPort': str(26400 + i)}]
                                           for i, p in enumerate([5000, 9222, 8080])}})


@pytest.mark.parametrize('fault', ['none', 'service_exit', 'leftover', 'volume', 'guest_error'])
def test_hosted_service_teardown_precedes_empty_daemon_check(monkeypatch, tmp_path, fault):
    from contextlib import contextmanager

    events = []
    state = {'running': True}

    def docker(*args):
        if args == ('ps', '--format', '{{.Names}}'):
            return SimpleNamespace(stdout=b'gitlab\n' if state['running'] else b'')
        assert events[-1] == 'site_down'
        if args == ('ps', '-aq'):
            return SimpleNamespace(stdout=b'container' if fault == 'leftover' else b'')
        assert args == ('volume', 'ls', '-q')
        return SimpleNamespace(stdout=b'volume' if fault == 'volume' else b'')

    @contextmanager
    def sites(base, work, row, vm_stack):
        vm_stack.callback(events.append, 'daemon_down')
        row['hosted_service'] = 'gitlab'
        try:
            yield {}, docker
        finally:
            events.append('site_down')

    monkeypatch.setattr(probe, 'mock_sites', sites)
    monkeypatch.setattr(probe.hosted, 'daemon', Mock(side_effect=AssertionError('second daemon')))
    row = {}
    def run():
        with probe.private_services(tmp_path, tmp_path, row):
            events.append('vm')
            if fault == 'service_exit':
                state['running'] = False
            if fault == 'guest_error':
                raise RuntimeError('guest failed')
    if fault == 'none':
        run()
        assert row['services_before'] == row['services_after'] == ['gitlab']
        assert row['docker_empty'] is True
    else:
        with pytest.raises(RuntimeError):
            run()
        assert 'docker_empty' not in row
    assert events == ['vm', 'site_down', 'daemon_down']


def test_082_private_port_only_for_guest_console(tmp_path):
    args = ('run', '-e', 'USER_PORTS=5000,9222,8080', 'image')
    assert probe.aws_run_args(args) == ['run', '-e', 'USER_PORTS=5000,9222,8080,3000',
                                        '-p', '127.0.0.1:3000:3000', 'image']
    with pytest.raises(RuntimeError):
        probe.aws_run_args(('run', 'image'))
    disk = tmp_path / 'disk'
    data = container(disk)
    data['Mounts'][0]['Destination'] = '/base.qcow2'
    with pytest.raises(RuntimeError):
        probe.verify_container(data, disk, 26400, expanded=True, aws=True)
    ports = data['NetworkSettings']['Ports']
    ports['3000/tcp'] = [dict(HostIp='127.0.0.1', HostPort='3000')]
    probe.verify_container(data, disk, 26400, expanded=True, aws=True)
    with pytest.raises(RuntimeError):
        probe.verify_container(data, disk, 26400, expanded=True)
    ports['3000/tcp'][0]['HostIp'] = '0.0.0.0'
    with pytest.raises(RuntimeError):
        probe.verify_container(data, disk, 26400, expanded=True, aws=True)


def test_expanded_disk_requires_separate_base_mount(tmp_path):
    disk = tmp_path / 'disk'
    data = container(disk)
    with pytest.raises(RuntimeError):
        probe.verify_container(data, disk, 26400, expanded=True)
    data['Mounts'][0]['Destination'] = '/base.qcow2'
    probe.verify_container(data, disk, 26400, expanded=True)
    with pytest.raises(RuntimeError):
        probe.verify_container(data, disk, 26400)


@pytest.mark.parametrize('task,requested,disk,root,ok', [
    ('053', None, 50, 28.86, True), ('054', None, 45, 28.86, False),
    ('057', 80, 80, 78.07, True), ('057', None, 50, 28.86, False),
    ('082', 100, 100, 97.7, True), ('082', 100, 100, 28.86, False),
    ('030', 50, 50, 48.0, True), ('047', 60, 60, 58.39, True), ('064', 50, 50, 28.86, False),
    ('093', None, 50, 48.0, True), ('093', None, 50, 28.86, False), ('093', 50, 50, 48.0, False),
    ('107', 80, 80, 78.07, True), ('107', 80, 50, 48.0, False),
    ('061', 50, 50, 48.0, True), ('061', 50, 50, 28.86, False), ('061', None, 50, 28.86, False),
    ('076', 60, 60, 58.39, True), ('076', 60, 60, 28.86, False), ('076', None, 50, 28.86, False),
    ('091', 60, 60, 58.39, True), ('091', 60, 60, 28.86, False), ('091', None, 50, 28.86, False),
])
def test_guest_storage_distinguishes_partition_from_disk(task, requested, disk, root, ok):
    env = SimpleNamespace(task_config={'volume_size': requested}, controller=Mock())
    env.controller.execute_python_command.return_value = dict(output=json.dumps(['a'*64, int(root*2**30), disk*2**30]))
    if ok:
        assert probe.guest_storage(env, task)['disk_bytes'] == disk*2**30
    else:
        with pytest.raises(RuntimeError):
            probe.guest_storage(env, task)


@pytest.mark.parametrize('task,timeout', [('093', 1800), ('107', 1800), ('002', 900)])
def test_parent_timeout_never_keeps_partial_score(tmp_path, monkeypatch, task, timeout):
    if not tmp_path.is_relative_to('/home'):
        pytest.skip('private probe directories must be under /home')
    out = tmp_path / 'probe'
    monkeypatch.setattr(probe.sys, 'argv', ['probe', str(tmp_path), '--disk', str(tmp_path / 'disk'),
                                            '--task', task, '--output', str(out)])
    monkeypatch.setattr(probe.os, 'umask', Mock())
    monkeypatch.setattr(probe.os, 'killpg', Mock())
    proc = Mock(pid=123, returncode=-9)
    proc.wait.side_effect = [probe.subprocess.TimeoutExpired('probe', timeout), None]

    def popen(*args, **kwargs):
        from contextlib import nullcontext
        probe.batch.save(out / 'status.json', dict(task=task, stage='cleanup', wait_score=0))
        return nullcontext(proc)

    monkeypatch.setattr(probe.subprocess, 'Popen', popen)
    assert probe.main() == 1
    assert proc.wait.call_args_list[0].kwargs == {'timeout': timeout}
    probe.os.killpg.assert_called_once_with(123, probe.signal.SIGKILL)
    assert json.loads((out / 'result.json').read_bytes()) == dict(task=task, stage='cleanup', error='TimeoutExpired',
                                                                 timeout_seconds=timeout, scratch_removed=True)


@pytest.mark.parametrize('task,folder', [('001', 'positive-new'), ('076', 'docker-new'), ('092', 'batch-new')])
def test_reject_positive_outside_own_cohort(tmp_path, monkeypatch, task, folder):
    monkeypatch.setattr(probe.sys, 'argv', ['probe', str(tmp_path), '--disk', str(tmp_path / 'disk'),
                                            '--task', task, '--positive', '--output', str(tmp_path / folder / task)])
    monkeypatch.setattr(probe, 'run_parent', Mock())
    with pytest.raises(SystemExit):
        probe.main()
    probe.run_parent.assert_not_called()


@pytest.mark.parametrize('task,score,empty,extra,ok', [
    ('076', .15, True, {}, True), ('092', .30, True, {}, True),
    ('076', .05, True, {}, False), ('092', .30, False, {}, False),
    ('015', .05 + .8 * 6 * .1 / 13, True, {}, False),
    ('015', .05 + .8 * 6 * .1 / 13, True, dict(playback=dict(seconds=1.5, frames=60)), False),
    ('015', .05 + .8 * 6 * .1 / 13, True, dict(graded_column_verified=True, playback=dict(seconds=.1, frames=3)), False),
    ('015', .05 + .8 * 6 * .1 / 13, True, dict(graded_column_verified=True, playback=dict(seconds=1.2, frames=1)), False),
    ('015', .05 + .8 * 6 * .1 / 13, True, dict(graded_column_verified=True, playback=dict(seconds=1.2, frames=65)), True),
])
def test_seal_positive_never_publishes_wait(tmp_path, monkeypatch, task, score, empty, extra, ok):
    if not tmp_path.is_relative_to('/home'):
        pytest.skip('private probe directories must be under /home')
    out = tmp_path / 'positive-test' / task
    out.parent.mkdir()
    monkeypatch.setattr(probe.sys, 'argv', ['probe', str(tmp_path), '--disk', str(tmp_path / 'disk'),
                                            '--task', task, '--positive', '--output', str(out)])
    monkeypatch.setattr(probe.os, 'umask', Mock())

    def popen(cmd, **kwargs):
        from contextlib import nullcontext
        assert '--positive' in cmd
        probe.batch.save(out / 'status.json', dict(scope='private-docker-partial-positive-only', task=task,
                         stage='positive_observed', control_score=score, docker_empty=empty, **extra))
        return nullcontext(Mock(returncode=0))

    monkeypatch.setattr(probe.subprocess, 'Popen', popen)
    assert probe.main() == int(not ok)
    assert not (out / 'result.json').exists()
    row = json.loads((out / 'positive.json').read_bytes())
    assert ('control_score' in row) == ok and 'wait_score' not in row and row['scratch_removed']


def test_069_wait_must_stop_on_first_gate():
    phase = dict(phase_index=1, termination_reason='max_steps', score=0.)
    ep = SimpleNamespace(phases=[{'gate_min_score': .35}, {}, {}, {}], phase_index=1,
                         steps=1, phase_start=0, finished=True, results=[phase])
    result = dict(done=True, reward=dict(total=0.))
    assert probe.verify_first_gate(ep, result) == dict(phase_count=4, graded_phases=1, steps=1,
                                                       first_gate=.35, stopped_at_gate=True)
    with pytest.raises(RuntimeError):
        probe.verify_first_gate(ep, dict(result, done=False))
    with pytest.raises(RuntimeError):
        probe.verify_first_gate(ep, dict(result, reward=dict(total=.1)))
    phase['score'] = .35
    with pytest.raises(RuntimeError):
        probe.verify_first_gate(ep, dict(result, reward=dict(total=.35)))


def test_claim_ready_only_waits_before_original_launch(monkeypatch):
    import requests
    from contextlib import nullcontext

    calls = []
    commands = [['google-chrome', '--remote-debugging-port=1337'], ['socat', 'test'],
                ['google-chrome', '--new-tab', 'http://insurance-claim.ow21.test/']]

    class Controller:
        def launch(self, command):
            calls.append(command)

    class Env:
        chromium_port = 26401
        setup_controller = Controller()

        def _call_task_setup(self, config, proxy):
            for command in commands:
                self.setup_controller.launch(command)

    session = Mock()
    session.get.return_value.status_code = 200
    session.get.return_value.json.return_value = {'webSocketDebuggerUrl': 'ready'}
    monkeypatch.setattr(requests, 'Session', lambda: nullcontext(session))
    def wait(check, label, timeout):
        assert calls == commands[:2] and check()
    monkeypatch.setattr(probe.hosted, 'wait_ready', wait)
    runtime, row = SimpleNamespace(env_class=Env), {}
    probe.attach_claim_ready(runtime, row)
    env = runtime.env_class()
    env._call_task_setup({'id': '005'}, False)
    assert calls == commands and row['chrome_ready_ms'] >= 0
    assert 'launch' not in vars(env.setup_controller) and session.trust_env is False
    with pytest.raises(RuntimeError):
        env._call_task_setup({'id': '007'}, False)


def test_private_docker_verifies_actual_runtime(tmp_path):
    disk = tmp_path / 'disk'
    probe.verify_container(container(disk), disk, 26400)
    for change in [dict(Image='other'), dict(State={'Running': False}), dict(Mounts=[]),
                   dict(HostConfig={'Devices': []}), dict(NetworkSettings={'Ports': {}})]:
        with pytest.raises(RuntimeError):
            probe.verify_container({**container(disk), **change}, disk, 26400)
    row = container(disk)
    row['Mounts'][0]['RW'] = True
    with pytest.raises(RuntimeError):
        probe.verify_container(row, disk, 26400)
    row = container(disk)
    row['NetworkSettings']['Ports']['5000/tcp'][0]['HostIp'] = '0.0.0.0'
    with pytest.raises(RuntimeError):
        probe.verify_container(row, disk, 26400)
