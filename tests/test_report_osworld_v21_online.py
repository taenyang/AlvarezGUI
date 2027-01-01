"""Synthetic online Docker checks. No external service, Docker or guest required."""
from contextlib import nullcontext
import hashlib
import json
import socket
import socketserver
from unittest.mock import Mock

import pytest

from scripts import report_osworld_v21_online as report

probe = report.probe
net = report.net


def record(root, task='009', *, setup=True, **extra):
    folder = root / task
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'initial.png').write_bytes(b'frame')
    (folder / 'probe.log').write_text('')
    size = probe.REQUESTED_GIB.get(task)
    row = dict(task=task, scope=probe.SETUP_SCOPE if setup else probe.ONLINE_SCOPE, lane='online',
               model=None, release=probe.v21.COMMIT, image_id=probe.IMAGE_ID, port_base=26400,
               container_verified=True, docker_empty=True, scratch_removed=True, no_default_route=True,
               screen_hash=hashlib.sha256(b'frame').hexdigest(), resolution=[1920, 1080],
               requested_gib=size, disk_bytes=50 * 2**30, root_bytes=48 * 2**30,
               setup_profile=net.PROFILE, proxy_gateway='172.17.0.1',
               model_calls=dict(generate_chat=0, generate_text=0))
    if setup:
        row.update(stage='setup_observed', egress_denied=True)
    else:
        row.update(stage='complete', done=True, wait_score=0, https_verified=True)
    if task in net.PUBLIC_TABS:
        row.update(public_tabs={k: not setup for k in net.PUBLIC_TABS[task]},
                   public_tab_status={k: 'browser_error' if setup else 'ready' for k in net.PUBLIC_TABS[task]})
    row.update(extra)
    (folder / ('setup.json' if setup else 'result.json')).write_text(json.dumps(row))
    return folder


def test_online_lane_and_setup_without_score(tmp_path):
    assert len(probe.ONLINE_TASKS) == 26 and not set(probe.ONLINE_TASKS).intersection((*probe.TASKS, *probe.JUDGE_TASKS))
    assert probe.ONLINE_SITES == {'016', '036', '039', '041'}
    folder = record(tmp_path)
    item = report.check(folder, '009', setup_only=True)
    assert item['egress_denied'] and 'wait_score' not in item and 'https_verified' not in item
    result = report.audit(tmp_path, setup_only=True)
    assert result['counts'] == {'setup_observed': 1, 'not_probed': 25} and result['measured'] == 0
    record(tmp_path, setup=False)
    for setup in (True, False):
        with pytest.raises(ValueError):
            report.check(folder, '009', setup_only=setup)


@pytest.mark.parametrize('bad', [dict(wait_score=0), dict(done=False), dict(https_verified=True), dict(egress_denied=1),
                                 dict(lane='offline'), dict(no_default_route=False), dict(screen_hash='wrong'),
                                 dict(proxy_gateway='127.0.0.1'), dict(model_calls=dict(generate_text=1, generate_chat=0)),
                                 dict(setup_profile=net.SITE_IMAGES), dict(public_tabs={}), dict(public_tab_status={}),
                                 dict(public_tabs={'taoyds.github.io': True}), dict(judge_id='a' * 64)])
def test_setup_rejects_mixed_or_inconsistent_evidence(tmp_path, bad):
    folder = record(tmp_path, **bad)
    with pytest.raises(ValueError):
        report.check(folder, '009', setup_only=True)


def test_explicit_retry_supersedes_previous_even_on_failure(tmp_path):
    first, second, third = [tmp_path / name for name in ('A', 'B', 'C')]
    folder = record(first)
    (folder / 'probe.log').write_text('Setup command transport failed')
    record(second)
    row = report.audit(first, setup_only=True, retries=[second])['rows']['009']
    assert row['status'] == 'setup_observed' and row['source'] == 'B/009'
    assert row['previous'][0]['status'] == 'unverified'
    record(third, docker_empty=False)
    row = report.audit(first, setup_only=True, retries=[second, third])['rows']['009']
    assert row['status'] == 'unverified' and len(row['previous']) == 2
    with pytest.raises(ValueError):
        report.audit(first, setup_only=True, retries=[first])


def test_blocked_setup_never_accepts_ready_public_page(tmp_path):
    folder = record(tmp_path, public_tabs={'taoyds.github.io': True}, public_tab_status={'taoyds.github.io': 'ready'})
    with pytest.raises(ValueError):
        report.check(folder, '009', setup_only=True)


def test_https_wait_requires_verified_transport_and_preserves_review(tmp_path):
    folder = record(tmp_path, setup=False)
    assert report.check(folder, '009', setup_only=False)['status'] == 'wait_zero'
    for bad in [dict(https_verified=False), dict(egress_denied=True), dict(scope=probe.SETUP_SCOPE)]:
        record(tmp_path, setup=False, **bad)
        with pytest.raises(ValueError):
            report.check(folder, '009', setup_only=False)
    record(tmp_path, setup=False, stage='review', public_tabs={'taoyds.github.io': False},
           public_tab_status={'taoyds.github.io': 'challenge'})
    row = report.check(folder, '009', setup_only=False)
    assert row['status'] == 'review' and row['wait_score'] == 0


def test_design_profile_is_docker_online_075_only(tmp_path):
    for task, setup in [('009', False), ('075', True)]:
        folder = record(tmp_path, task, setup=setup, setup_profile=net.FIGMA_PROFILE)
        with pytest.raises(ValueError, match='Figma profile'):
            report.check(folder, task, setup_only=setup)


@pytest.mark.parametrize('canvas', [None, False, True])
def test_design_profile_requires_visible_canvas_for_clear_wait(tmp_path, canvas):
    extra = {} if canvas is None else dict(public_render={
        'www.figma.com': dict(canvas=canvas, frame=True, accessNotice=False)})
    folder = record(tmp_path, '075', setup=False, setup_profile=net.FIGMA_PROFILE,
                    stage='complete' if canvas else 'review', **extra)
    row = report.check(folder, '075', setup_only=False)
    assert row['status'] == ('wait_zero' if canvas else 'review')
    if not canvas:
        assert row['reason'] == 'design_canvas_unverified'


def test_online_adaptation_and_no_disk_shrinking(tmp_path):
    folder = record(tmp_path, '023', online_setup_checked=True)
    assert report.check(folder, '023', setup_only=True)['disk_gib'] == 50
    for bad in [dict(disk_bytes=32 * 2**30), dict(root_bytes=29 * 2**30), dict(online_setup_checked=False)]:
        record(tmp_path, '023', **{'online_setup_checked': True, **bad})
        with pytest.raises(ValueError):
            report.check(folder, '023', setup_only=True)
    fields = dict(online_setup_checked=True, latex_tools={k: True for k in net.LATEX_TOOLS})
    tex = record(tmp_path, '037', **fields)
    assert report.check(tex, '037', setup_only=True)['latex_tools'] is True
    del fields['latex_tools']['project']
    record(tmp_path, '037', **fields)
    with pytest.raises(ValueError):
        report.check(tex, '037', setup_only=True)


def test_gitlab_requires_full_lifecycle(tmp_path):
    page = dict(text=10, ready='complete', chromeError=False, missingImages=0, missingRemoteImages=0, localImages=0)
    fields = dict(sites=['gitlab'], site_sessions_checked=True, hosted_service='gitlab',
                  services_before=['gitlab'], services_after=['gitlab'], checks={'pages': {'gitlab': page}})
    folder = record(tmp_path, '041', **fields)
    assert report.check(folder, '041', setup_only=True)['hosted_service'] == 'gitlab'
    for change in (dict(services_after=[]), dict(sites=[]), dict(site_sessions_checked=False)):
        record(tmp_path, '041', **{**fields, **change})
        with pytest.raises(ValueError):
            report.check(folder, '041', setup_only=True)


def test_local_denial_never_opens_upstream(monkeypatch):
    server = socketserver.ThreadingTCPServer(('127.0.0.1', 0), net.NoEgress)
    with net.serving(server, None):
        with socket.create_connection(server.server_address, timeout=3) as client:
            connect = Mock(side_effect=AssertionError('unexpected upstream'))
            monkeypatch.setattr(net.socket, 'create_connection', connect)
            client.sendall(b'CONNECT github.com:443 HTTP/1.1\r\nHost: github.com\r\n\r\n')
            assert client.recv(256).startswith(b'HTTP/1.1 403')
            connect.assert_not_called()


@pytest.mark.parametrize('options', [['--task', '009'], ['--task', '001', '--online-setup'],
                                     ['--task', '009', '--online'], ['--online-setup', '--shared-slots'],
                                     ['--task', '009', '--online-setup', '--mirror-site-images'],
                                     ['--task', '016', '--online', '--online-setup']])
def test_modes_fail_closed_before_launch(tmp_path, monkeypatch, options):
    out = tmp_path / 'online-new'
    monkeypatch.delenv('OW21_HTTP_PROXY', raising=False)
    monkeypatch.setattr(probe.sys, 'argv', ['probe', str(tmp_path), '--disk', 'disk', '--output', str(out), *options])
    launch = Mock()
    monkeypatch.setattr(probe.subprocess, 'Popen', launch)
    with pytest.raises(SystemExit) as exc:
        probe.main()
    assert exc.value.code == 2 and not out.exists()
    launch.assert_not_called()


@pytest.mark.parametrize('blocked,auth', [(False, False), (False, True), (True, True)])
def test_parent_never_forwards_proxy_settings(tmp_path, monkeypatch, blocked, auth):
    if not tmp_path.is_relative_to('/home'):
        pytest.skip('probe must run under /home')
    out = tmp_path / 'online-test'
    flag = '--online-setup' if blocked else '--online'
    monkeypatch.setattr(probe.sys, 'argv', ['probe', str(tmp_path), '--disk', 'disk', '--output', str(out),
                                           '--task', '016', flag, '--mirror-site-images'])
    monkeypatch.setenv('OW21_HTTP_PROXY', 'https://fixture.invalid:8893' if auth else 'http://fixture.invalid:8910')
    if auth:
        monkeypatch.setenv('OW21_PROXY_USERNAME', 'fixture-user')
        monkeypatch.setenv('OW21_PROXY_PASSWORD', 'fixture-password')
    else:
        monkeypatch.delenv('OW21_PROXY_USERNAME', raising=False)
        monkeypatch.delenv('OW21_PROXY_PASSWORD', raising=False)
    monkeypatch.setattr(probe.os, 'umask', Mock())
    gateway = Mock(return_value=nullcontext())
    monkeypatch.setattr(net, 'gateway', gateway)

    def launch(cmd, **kwargs):
        assert flag in cmd and '--mirror-site-images' in cmd
        assert not any(s in str((cmd, kwargs['env'])) for s in ('fixture.invalid', 'fixture-user', 'fixture-password'))
        assert not any('PROXY' in k.upper() for k in kwargs['env'])
        fields = dict(egress_denied=True, stage='setup_observed') if blocked else dict(https_verified=True, stage='complete')
        probe.batch.save(out / 'status.json', dict(docker_empty=True, **fields))
        return nullcontext(Mock(returncode=0))

    monkeypatch.setattr(probe.subprocess, 'Popen', launch)
    assert probe.main() == 0
    assert gateway.call_count == int(not blocked)
    assert (out / 'setup.json').exists() is blocked
    assert (out / 'result.json').exists() is not blocked
