"""Hosted site probe checks. No containers or real credentials needed."""
from contextlib import nullcontext
from unittest.mock import Mock

import pytest

from scripts import osworld_v21_hosted as hosted, osworld_v21_sites as sites


def test_private_daemon_rejects_host(tmp_path, monkeypatch):
    monkeypatch.setattr(hosted.os, 'getpid', lambda: 42)
    launch = Mock()
    monkeypatch.setattr(hosted.subprocess, 'Popen', launch)
    with pytest.raises(RuntimeError, match='private probe namespace'):
        with hosted.daemon(tmp_path):
            pytest.fail('host Docker must never start')
    launch.assert_not_called()


def test_corrupt_image_rejected_before_service_start(tmp_path, monkeypatch):
    (tmp_path / 'overleaf').mkdir()
    (tmp_path / 'overleaf/gitlab-ce.tar').write_bytes(b'truncated')
    launch = Mock()
    monkeypatch.setattr(hosted, 'daemon', launch)
    with pytest.raises(ValueError, match='gitlab-ce.tar'):
        with hosted.service(tmp_path, 'gitlab', 8100, tmp_path):
            pytest.fail('no service for invalid input')
    launch.assert_not_called()


def test_private_client_and_cleanup_on_guest_error(tmp_path, monkeypatch):
    docker = Mock()
    monkeypatch.setattr(hosted, 'verify_inputs', Mock())
    monkeypatch.setattr(hosted, 'daemon', lambda scratch: nullcontext(docker))
    monkeypatch.setattr(hosted, 'start_gitlab', lambda *a: {'GITLAB_URL': 'http://gitlab.ow21.test'})
    with pytest.raises(RuntimeError, match='guest failure'):
        with hosted.service(tmp_path, 'gitlab', 8100, tmp_path) as settings:
            assert settings['DOCKER_HOST'] == hosted.SOCKET
            raise RuntimeError('guest failure')
    assert docker.call_args.args == ('rm', '-f', '-v', 'gitlab')


@pytest.mark.parametrize(('service', 'containers'), [
    ('gitlab', ('gitlab',)), ('overleaf', ('overleaf', 'redis', 'mongo')),
])
def test_cleanup_when_startup_fails_before_yield(tmp_path, monkeypatch, service, containers):
    docker = Mock()
    monkeypatch.setattr(hosted, 'verify_inputs', Mock())
    monkeypatch.setattr(hosted, f'start_{service}', Mock(side_effect=RuntimeError('not ready')))
    with pytest.raises(RuntimeError, match='not ready'):
        with hosted.service(tmp_path, service, 8100, tmp_path, vm_docker=docker):
            pytest.fail('must not yield an unready service')
    assert docker.call_args.args == ('rm', '-f', '-v', *containers)


@pytest.mark.parametrize('bridge', [False, True])
def test_compose_preserves_redis_argument_and_mongo_operators(tmp_path, monkeypatch, bridge):
    (tmp_path / 'web-compose.yml').write_text('''
x-overleaf-env:
  OVERLEAF_SITE_URL: http://overleaf.${HOST_SUFFIX:-localhost}
services:
  overleaf_web_mongo: {command: [mongod, --bind_ip_all, --replSet, overleaf]}
  overleaf_web_redis: {command: [redis-server, --appendonly, yes]}
  overleaf_web_admin_bootstrap:
    working_dir: /service
    entrypoint: [sh, -lc, '$$or $$set $$unset']
''')
    (tmp_path / 'tex.lock').write_text('{}')
    monkeypatch.setattr(hosted, 'wait_ready', Mock())
    docker = Mock()
    hosted.start_overleaf(docker, 8100, tmp_path, tmp_path, vm_bridge=bridge)
    mongo, redis, bootstrap = docker.call_args_list[:3]
    assert redis.args[redis.args.index('--appendonly') + 1] == 'yes'
    if bridge:
        assert mongo.args[-4:] == ('--bind_ip', '127.0.0.1', '--replSet', 'overleaf')
        assert redis.args[-2:] == ('--bind', '127.0.0.1')
    else:
        assert '--bind_ip_all' in mongo.args and '--bind' not in redis.args
    assert bootstrap.args[-1] == '$or $set $unset'
    assert bootstrap.kwargs['extra']['OVERLEAF_SITE_URL'] == 'http://overleaf.ow21.test'
    assert all('--pull=never' in c.args for c in docker.call_args_list if c.args[0] == 'run')


@pytest.mark.parametrize(('task', 'expected'), [
    ('026', ('gitlab', 'teamchat')), ('041', ('gitlab',)),
    ('057', ('overleaf',)), ('072', ('overleaf', 'teamchat', 'wandb')),
])
def test_hosted_site_sets(task, expected):
    assert sites.SITES[task] == expected
    assert len(hosted.SITES.intersection(expected)) == 1
    assert 'overleaf-collab' not in expected
