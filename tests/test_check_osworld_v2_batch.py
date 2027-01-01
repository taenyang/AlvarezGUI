"""Offline batch checks; no gated assets, Docker, network namespaces or KVM needed."""
from pathlib import Path
import json
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import check_osworld_v2_batch as batch


def options(tmp_path):
    return SimpleNamespace(output=tmp_path, root=tmp_path, disk=tmp_path / 'disk',
                           assets=tmp_path / 'assets', usr=tmp_path / 'usr', timeout=90)


def test_output_cannot_relabel_existing_attempts(tmp_path):
    meta = dict(release=batch.v21.COMMIT, transport='local-kvm', model=None, setup_profile='isolated-web-v2')
    (tmp_path / 'summary.json').write_text(json.dumps(meta))
    batch.check_output_lane(tmp_path, 'offline', 'isolated-web-v2')
    for lane, profile in [('online', batch.net.PROFILE), ('offline', 'strict')]:
        with pytest.raises(ValueError, match='fresh'):
            batch.check_output_lane(tmp_path, lane, profile)
    assert json.loads((tmp_path / 'summary.json').read_text()) == meta


def test_only_explicit_offline_ids():
    assert batch.select(['001', '054', '001']) == ['001', '054']
    for ids in ([], ['1'], ['006'], ['001', '109'], ['../123']):
        with pytest.raises(ValueError):
            batch.select(ids)


@pytest.fixture
def fake_guest(tmp_path, monkeypatch):
    monkeypatch.setenv('TMPDIR', str(tmp_path))
    monkeypatch.setattr(batch.os, 'getpid', lambda: 1)
    monkeypatch.setattr(batch.subprocess, 'run', Mock())
    monkeypatch.setattr(batch.subprocess, 'check_output', Mock(return_value=b''))
    monkeypatch.setattr(batch, 'verify_release', Mock(return_value={}))
    guest = Mock()
    client = SimpleNamespace(generate_chat=lambda: None, generate_text=lambda: None)
    monkeypatch.setitem(batch.sys.modules, 'desktop_env.evaluators', SimpleNamespace(model_client=client))
    monkeypatch.setattr(batch, 'LocalDesktop', Mock(return_value=guest))
    return guest


@pytest.mark.parametrize('score, done, expected', [(0, True, 'complete'), (.1, True, 'review'),
                                                 (1, True, 'review'), (0, False, 'review')])
def test_wait_never_counts_as_model_success(fake_guest, tmp_path, score, done, expected):
    frame = tmp_path / 'input.png'
    frame.write_bytes(b'example')
    fake_guest.observe.return_value = dict(screen_width=1920, screen_height=1080,
                                           screen_hash='hash', image_uri=frame.as_uri())
    fake_guest.execute.return_value = dict(done=False, reward={})
    fake_guest.finish_at_step_limit.return_value = dict(done=done, reward={'total': score})
    row = {'task': '054'}
    batch.probe(options(tmp_path), tmp_path, row)
    assert row['stage'] == expected and row['wait_score'] == score
    assert (tmp_path / 'initial.png').read_bytes() == frame.read_bytes()
    fake_guest.execute.assert_called_once_with('probe', {'type': 'wait', 'duration_ms': 1000})
    fake_guest.destroy.assert_called_once_with('probe')


@pytest.mark.parametrize('denied', [True, False])
def test_online_setup_stops_before_action_and_always_destroys(fake_guest, tmp_path, denied):
    frame = tmp_path / 'input.png'
    frame.write_bytes(b'example')
    fake_guest.observe.return_value = dict(screen_width=1920, screen_height=1080,
                                           screen_hash='hash', image_uri=frame.as_uri())
    row = dict(task='014', lane='online', egress_denied=denied)
    if denied:
        batch.run_wait(fake_guest, tmp_path, row, '014', setup_only=True)
    else:
        with pytest.raises(RuntimeError, match='setup-only'):
            batch.run_wait(fake_guest, tmp_path, row, '014', setup_only=True)
    assert 'wait_score' not in row and 'done' not in row
    fake_guest.execute.assert_not_called()
    fake_guest.finish_at_step_limit.assert_not_called()
    fake_guest.destroy.assert_called_once_with('probe')


@pytest.mark.parametrize('ready,missing,expected', [('complete', 0, 'complete'), ('complete', 13, 'review'),
                                                   ('loading', 0, 'review')])
def test_compat_page_incomplete_even_with_zero_wait(ready, missing, expected):
    row = dict(done=True, wait_score=0, checks={'pages': {'8080': dict(ready=ready, missingImages=missing)}})
    assert batch.verdict(row) == expected


@pytest.mark.parametrize('task,count,window', [('042', 3, True), ('067', 2, True), ('084', 5, False), ('085', 6, False)])
def test_media_requires_inputs_and_executable_but_only_launched_apps_need_windows(task, count, window):
    env = Mock()
    execute = env.controller.execute_python_command
    execute.return_value = {'output': json.dumps([count, True, window])}
    assert batch.inspect_media(env, task)['input_files'] == count
    for failed in ([count - 1, True, window], [count, False, window]):
        execute.return_value = {'output': json.dumps(failed)}
        with pytest.raises(RuntimeError, match='prerequisites'):
            batch.inspect_media(env, task)
    if window:
        execute.return_value = {'output': json.dumps([count, True, False])}
        with pytest.raises(RuntimeError, match='window=False'):
            batch.inspect_media(env, task)


def test_monitor_catches_imported_alias_and_swallowed_failure():
    def fail(prompt):
        raise ValueError(prompt)

    client = SimpleNamespace(generate_text=fail, generate_chat=lambda: None)
    alias = client.generate_text
    row = {}
    with pytest.raises(RuntimeError, match='required a model service'):
        with batch.monitor_model_calls(row, client):
            with pytest.raises(ValueError):
                alias('not logged')
            client.generate_chat()
    assert row == {'model_calls': {'generate_chat': 1, 'generate_text': 1}}
    # Cleanup must also release the monitoring slot after an exception.
    with batch.monitor_model_calls(row, client):
        pass
    assert not any(row['model_calls'].values())


def test_baseline_digest_only_accepts_hash_or_missing():
    env = Mock()
    run = env.controller.execute_python_command
    run.return_value = {'output': 'a' * 64 + '\n'}
    assert batch.baseline_digest(env, '076') == 'a' * 64
    assert 'Rainforest_Monitoring_Draft.pptx' in run.call_args.args[0]
    run.return_value = {'output': 'missing'}
    assert batch.baseline_digest(env, '092') is None
    run.return_value = {'output': 'unexpected'}
    with pytest.raises(RuntimeError, match='digest'):
        batch.baseline_digest(env, '015')


def test_setup_failure_keeps_stage_and_releases_guest(fake_guest, tmp_path):
    fake_guest.initialize_task.side_effect = RuntimeError('setup failed')
    with pytest.raises(RuntimeError, match='setup failed'):
        batch.probe(options(tmp_path), tmp_path, {'task': '054'})
    status = json.loads((tmp_path / 'status.json').read_bytes())
    assert status['stage'] == 'setup' and 'wait_score' not in status
    fake_guest.destroy.assert_called_once_with('probe')
    fake_guest.finish_at_step_limit.assert_not_called()


def test_site_transport_does_not_enable_task_compat(fake_guest, tmp_path, monkeypatch):
    from contextlib import nullcontext

    args = options(tmp_path)
    args.sites_dir = tmp_path / 'isolated-web'
    sites = Mock(return_value=nullcontext())
    monkeypatch.setattr(batch, 'image_catalog', lambda root: (tmp_path, {}))
    monkeypatch.setattr(batch.web, 'isolated_sites', sites)
    monkeypatch.setattr(batch.web, 'attach_guest', Mock())
    inspect = Mock(return_value={'pages': {'mailhub': {'ready': 'complete', 'missingImages': 1}}})
    monkeypatch.setattr(batch.web, 'inspect_tabs', inspect)
    frame = tmp_path / 'frame.png'
    frame.write_bytes(b'frame')
    fake_guest.observe.return_value = dict(image_uri=frame.as_uri(), screen_width=1920,
                                           screen_height=1080, screen_hash='hash')
    fake_guest._environments = {'probe': Mock()}
    fake_guest.execute.return_value = {'done': False, 'reward': {}}
    fake_guest.finish_at_step_limit.return_value = {'done': True, 'reward': {'total': 0.0}}
    row = dict(task='018', memory_gib=8, setup_profile='isolated-web-v1')
    batch.probe(args, tmp_path, row)
    assert row['stage'] == 'review' and row['sites'] == ('mailhub',)
    assert batch.LocalDesktop.call_args.kwargs['setup_profile'] is None
    assert batch.LocalDesktop.call_args.args[0].memory == '8g'
    assert fake_guest.local_sites is True
    fake_guest.execute.assert_called_once_with('probe', {'type': 'wait', 'duration_ms': 1000})
    sites.assert_called_once_with(args.sites_dir, '018', tmp_path)


def test_external_route_refused_before_boot(fake_guest, tmp_path):
    batch.subprocess.check_output.return_value = b'default via gateway'
    with pytest.raises(RuntimeError, match='isolated networking'):
        batch.probe(options(tmp_path), tmp_path, {'task': '054'})
    fake_guest.create.assert_not_called()


def test_resume_reuses_only_matching_completed_attempts(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setenv('HF_TOKEN', 'test-only')

    def launch(cmd, **kwargs):
        assert 'HF_TOKEN' not in kwargs['env']
        assert '--net' in cmd and '--pid' in cmd and kwargs['start_new_session']
        calls.append(kwargs['cwd'])
        status = Path(cmd[cmd.index('--output') + 1]) / 'status.json'
        data = json.loads(status.read_bytes())
        frame = status.with_name('initial.png')
        frame.write_bytes(b'example')
        data.update(stage='setup' if len(calls) == 1 else 'complete',
                    screen_hash=batch.hashlib.sha256(frame.read_bytes()).hexdigest())
        batch.save(status, data)
        return Mock(wait=Mock(return_value=1 if len(calls) == 1 else 0))

    monkeypatch.setattr(batch.subprocess, 'Popen', launch)
    args = options(tmp_path)
    assert batch.run_one(args, '054', 'v1')['error'] == 'exit:1'
    row = batch.run_one(args, '054', 'v1')
    assert row['stage'] == 'complete'
    assert batch.run_one(args, '054', 'v1') == row
    (tmp_path / '054' / row['attempt'] / 'initial.png').write_bytes(b'changed')
    repaired = batch.run_one(args, '054', 'v1')
    assert repaired['attempt'] != row['attempt']
    assert batch.run_one(args, '054', 'v2')['attempt'] != repaired['attempt']
    assert len(calls) == 4 and all(not Path(directory).exists() for directory in calls)
    assert len(list(tmp_path.glob('054/*/result.json'))) == 4


def test_setup_transport_error_disqualifies_score(tmp_path, monkeypatch):
    def launch(cmd, **kwargs):
        status = Path(cmd[cmd.index('--output') + 1]) / 'status.json'
        row = json.loads(status.read_bytes())
        row.update(stage='setup', exception='setup_transport', wait_score=0, done=True)
        batch.save(status, row)
        return Mock(wait=Mock(return_value=1))

    monkeypatch.setattr(batch.subprocess, 'Popen', launch)
    row = batch.run_one(options(tmp_path), '022', 'v')
    assert row['stage'] == 'setup' and row['error'] == 'setup_transport'
    assert 'wait_score' not in row and 'done' not in row


def test_timeout_cleans_only_own_process_group(tmp_path, monkeypatch):
    process = Mock(pid=12345)
    process.wait.side_effect = [subprocess.TimeoutExpired('probe', 1), -9]
    monkeypatch.setattr(batch.subprocess, 'Popen', Mock(return_value=process))
    kill = Mock()
    monkeypatch.setattr(batch.os, 'killpg', kill)
    row = batch.run_one(options(tmp_path), '054', 'v')
    kill.assert_called_once_with(12345, batch.signal.SIGKILL)
    assert row['error'] == 'timeout' and 'wait_score' not in row
