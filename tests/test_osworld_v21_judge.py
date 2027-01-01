"""Synthetic judge requests only. Never load benchmark material or call a real model."""
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import socket
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import check_osworld_v2_batch as batch
from scripts import osworld_v21_judge as judge
from scripts import report_osworld_v2 as report


def config():
    return {judge.PREFIX + k: v for k, v in {
        'NAME': 'fixture', 'PROVIDER': 'openai_compatible',
        'BASE_URL': 'https://judge.invalid/v1', 'API_KEY': 'test-only',
    }.items()}


def test_judge_requires_own_settings_and_never_fingerprints_key():
    env = config()
    assert judge.configuration(env) == env
    assert judge.identity(env) == judge.identity({**env, judge.PREFIX + 'API_KEY': 'rotated'})
    assert judge.identity(env) != judge.identity({**env, judge.PREFIX + 'NAME': 'other'})
    with pytest.raises(ValueError, match='API_KEY'):
        judge.configuration({**env, judge.PREFIX + 'API_KEY': '', 'OPENAI_API_KEY': 'fallback'})
    with pytest.raises(ValueError, match='synthetic'):
        judge.configuration({**env, judge.PREFIX + 'API_KEY': 'synthetic-judge'})


@pytest.mark.parametrize(('uid', 'reply', 'valid'), [
    ('035', '{"matches": []}', True), ('035', '{}', False), ('035', 'not json', False),
    ('077', '1: NO\n2: YES', True), ('079', '1. NO\n2. NO', True),
    ('087', '1: YES\n1: NO', False), ('087', '1: YES', False), ('087', '', False),
    ('090', 'NO', True), ('090', 'not YES', False), ('090', '[refusal]: no', False),
])
def test_response_contract(uid, reply, valid):
    assert judge.validate_reply(uid, 'Checkpoints:\n1. First?\n2. Second?', reply) is valid


def test_gateway_fixed_destination_no_redirect_and_rejects_truncation(monkeypatch):
    session = Mock()
    monkeypatch.setattr(judge.requests, 'Session', lambda: SimpleSession(session))
    response = session.post.return_value
    response.status_code = 200
    choice = {'finish_reason': 'stop', 'message': {'content': 'NO'}}
    response.json.return_value = {'choices': [choice]}
    response.content = json.dumps(response.json.return_value).encode()
    with tempfile.TemporaryDirectory() as directory, judge.gateway(directory, config()) as server:
        def post(path='/v1/chat/completions', model='fixture'):
            client = HTTPConnection('localhost')
            client.sock = socket.socket(socket.AF_UNIX)
            client.sock.settimeout(5)
            client.sock.connect(str(Path(directory) / 'judge.sock'))
            try:
                client.request('POST', path, json.dumps({'model': model, 'messages': []}),
                               {'Authorization': 'Bearer not-forwarded'})
                reply = client.getresponse()
                reply.read()
                return reply.status
            finally:
                client.close()

        assert post('/v1/other') == 400
        assert post(model='other') == 400
        session.post.assert_not_called()
        assert post() == 200
        assert session.trust_env is False
        args, kwargs = session.post.call_args
        assert args == ('https://judge.invalid/v1/chat/completions',)
        assert kwargs['headers'] == {'Authorization': 'Bearer test-only'}
        assert not kwargs['allow_redirects']
        choice['finish_reason'] = 'length'
        assert post() == 400
        response.status_code = 307
        assert post() == 400
        assert server.delivered == 1


class SimpleSession:
    def __init__(self, session):
        self.session = session

    def __enter__(self):
        return self.session

    def __exit__(self, *args):
        pass


def test_preflight_only_accepts_synthetic_text_and_two_distinct_images():
    from scripts import check_osworld_v21_judge as preflight
    import requests

    with preflight.synthetic_service() as service, requests.Session() as session:
        session.trust_env = False
        with pytest.raises(ValueError, match='synthetic'):
            judge.configuration(service)

        def send(content):
            return session.post(service[judge.PREFIX + 'BASE_URL'] + '/chat/completions', timeout=3,
                                headers={'Authorization': 'Bearer synthetic-judge'},
                                json={'model': 'synthetic-judge', 'max_completion_tokens': 100,
                                      'messages': [{'role': 'user', 'content': content}]})

        assert send(preflight.TEXT).status_code == 200
        assert send('not a preflight prompt').status_code == 400
        parts = [{'type': 'text', 'text': preflight.PAIR}]
        image = {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AAAA'}}
        assert send(parts + [image, image]).status_code == 400
        other = {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,BBBB'}}
        assert send(parts + [image, other]).status_code == 400
        pair = [{'type': 'image_url', 'image_url': {'url': preflight.fixture_url(color)}} for color in ('red', 'blue')]
        assert send(parts + pair[::-1]).status_code == 400
        assert send(parts + pair).status_code == 200
        binary = send([{'type': 'text', 'text': preflight.BINARY}] + pair)
        assert binary.json()['choices'][0]['message']['content'] == 'NO'


def test_monitor_disqualifies_swallowed_judge_failure():
    client = SimpleNamespace(generate_chat=lambda: None, generate_text=lambda: None)
    row = {'judge_id': '1' * 64, 'judge_valid': 0}
    with pytest.raises(RuntimeError, match='incomplete'):
        with batch.monitor_model_calls(row, client):
            client.generate_text()
    row['judge_valid'] = 1
    with batch.monitor_model_calls(row, client):
        client.generate_text()


def test_reports_require_parent_and_child_agreement(tmp_path):
    frame = tmp_path / 'initial.png'
    frame.write_bytes(b'fixture')
    profile = judge.profile('strict')
    row = dict(task='087', stage='complete', wait_score=0, done=True, judge_id='a' * 64,
               model_calls={'generate_text': 1, 'generate_chat': 0}, judge_valid=1,
               judge_delivered=1, screen_hash=batch.hashlib.sha256(frame.read_bytes()).hexdigest())
    assert report.evidence('probe', row, profile, frame)['status'] == 'wait_zero'
    for change in [dict(judge_delivered=0), dict(judge_valid=True), dict(judge_id=None),
                   dict(lane='online'), dict(task='001'), dict(model_calls={'generate_chat': 1, 'generate_text': 1})]:
        item = report.evidence('probe', {**row, **change}, profile, frame)
        assert item['status'] == 'invalid_evidence' and item['wait_score'] is None
    assert report.evidence('probe', row, 'strict', frame)['reason'] == 'model_service_required'


@pytest.mark.parametrize('args', [['--task', '035'], ['--live-judge', '--task', '001'],
                                  ['--judge-input', '--shared-web'], ['--live-judge', '--task', '077'],
                                  ['--judge-input', '--live-judge', '--task', '090']])
def test_docker_judge_fails_closed_before_launch(tmp_path, monkeypatch, args):
    from scripts import check_osworld_v21_docker as probe
    output = tmp_path / 'attempt'
    monkeypatch.delenv(judge.PREFIX + 'API_KEY', raising=False)
    monkeypatch.setattr(probe.sys, 'argv', ['probe', str(tmp_path), '--disk', 'disk', '--output', str(output), *args])
    launch = Mock()
    monkeypatch.setattr(probe.subprocess, 'Popen', launch)
    with pytest.raises(SystemExit) as exc:
        probe.main()
    assert exc.value.code == 2 and not output.exists()
    launch.assert_not_called()


def test_slow_local_judge_rejects_remote_before_boot(tmp_path, monkeypatch):
    from scripts import check_osworld_v21_docker as probe
    monkeypatch.setenv('OW21_SLOW_LOCAL_JUDGE', '1')
    args = SimpleNamespace(online=False, online_setup=False)
    with pytest.raises(ValueError, match='loopback'):
        probe.run_parent(args, tmp_path, tmp_path / 'disk', tmp_path / 'probe', config=config())
    assert not (tmp_path / 'probe').exists()


@pytest.mark.parametrize('change', ['none', 'delivery', 'identity', 'exit', 'input', 'slow_local'])
def test_docker_parent_seals_only_live_deliveries(tmp_path, monkeypatch, change):
    from contextlib import nullcontext
    from scripts import check_osworld_v21_docker as probe
    if not tmp_path.is_relative_to('/home'):
        pytest.skip('private probe directories must be under /home')
    output = tmp_path / 'attempt'
    service = config()
    monkeypatch.delenv('OW21_SLOW_LOCAL_JUDGE', raising=False)
    if change == 'slow_local':
        service[judge.PREFIX + 'BASE_URL'] = 'http://127.0.0.1:12345/v1'
        monkeypatch.setenv('OW21_SLOW_LOCAL_JUDGE', '1')
    for key, value in service.items():
        monkeypatch.setenv(key, value)
    flag = '--judge-input' if change == 'input' else '--live-judge'
    monkeypatch.setattr(probe.sys, 'argv', ['probe', str(tmp_path), '--disk', 'disk', '--output', str(output),
                                            '--task', '087', flag])
    monkeypatch.setattr(probe.os, 'umask', Mock())
    gateway = Mock(return_value=nullcontext(SimpleNamespace(delivered=0 if change == 'delivery' else 1)))
    monkeypatch.setattr(judge, 'gateway', gateway)

    def launch(cmd, **kwargs):
        env = kwargs['env']
        assert flag in cmd and not any(key.startswith(judge.PREFIX) for key in env)
        assert 'test-only' not in str((env, cmd)) and 'judge.invalid' not in str((env, cmd))
        row = dict(task='087', model_calls=dict(generate_chat=0, generate_text=1), docker_empty=True)
        if change == 'input':
            assert 'OW21_JUDGE_NAME' not in env and 'OW21_JUDGE_ID' not in env
            row.update(scope=probe.INPUT_SCOPE, stage='input_observed', judge_input=dict(text_present=True, decoded_images=2))
        else:
            assert env['OW21_JUDGE_NAME'] == 'fixture' and env['OW21_JUDGE_ID'] == judge.identity(service)
            assert (env.get('OW21_SLOW_LOCAL_JUDGE') == '1') == (change == 'slow_local')
            row.update(scope=probe.JUDGE_SCOPE, stage='complete', done=True, wait_score=0, judge_valid=1,
                       setup_profile=probe.judge_profile('087'), judge_id='a' * 64 if change == 'identity' else env['OW21_JUDGE_ID'])
        batch.save(output / 'status.json', row)
        return nullcontext(Mock(returncode=int(change == 'exit')))

    monkeypatch.setattr(probe.subprocess, 'Popen', launch)
    assert probe.main() == int(change not in ('none', 'input', 'slow_local'))
    if change == 'input':
        gateway.assert_not_called()
        assert not (output / 'result.json').exists() and 'wait_score' not in json.loads((output / 'input.json').read_bytes())
    else:
        gateway.assert_called_once()
        assert gateway.call_args.kwargs['read_timeout'] == (600 if change == 'slow_local' else 120)
        row = json.loads((output / 'result.json').read_bytes())
        assert ('wait_score' in row) == (change in ('none', 'slow_local'))
        assert 'test-only' not in str(row) and 'judge.invalid' not in str(row)


def test_live_probe_does_not_inherit_key_or_endpoint(tmp_path, monkeypatch):
    args = SimpleNamespace(output=tmp_path, root=tmp_path, disk=tmp_path / 'disk', usr=tmp_path,
                           assets=tmp_path, timeout=10, judge_config=config())
    monkeypatch.setenv(judge.PREFIX + 'API_KEY', 'test-only')
    monkeypatch.setattr(judge, 'gateway', lambda *_: SimpleSession(SimpleNamespace(delivered=0)))

    def launch(cmd, **kwargs):
        assert kwargs['env']['OW21_JUDGE_NAME'] == 'fixture'
        assert not any(k.startswith(judge.PREFIX) for k in kwargs['env'])
        assert 'test-only' not in str(cmd) and 'judge.invalid' not in str(cmd)
        status = Path(cmd[cmd.index('--output') + 1]) / 'status.json'
        row = json.loads(status.read_bytes())
        row.update(stage='complete', wait_score=0, done=True, judge_valid=1,
                   model_calls={'generate_text': 1, 'generate_chat': 0})
        batch.save(status, row)
        return Mock(wait=Mock(return_value=0))

    monkeypatch.setattr(batch.subprocess, 'Popen', launch)
    row = batch.run_one(args, '087', 'fixture')
    assert row['error'] == 'judge_incomplete' and 'wait_score' not in row
    assert 'test-only' not in str(row) and 'judge.invalid' not in str(row)
