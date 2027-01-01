"""Offline 082 transport. No guest or Docker daemon required."""
import hashlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import osworld_v21_aws as aws


def test_082_rejects_corrupt_input(tmp_path):
    (tmp_path / 'cache').mkdir()
    (tmp_path / 'cache' / aws.MEDIA).write_bytes(b'truncated')
    with pytest.raises(ValueError, match='media'):
        aws.verify_media(tmp_path)


@pytest.mark.parametrize('change', [dict(task='070'), dict(lane='online'), dict(sites=['awsconsole']),
                                    dict(setup_profile='strict')])
def test_082_never_attaches_to_other_environments(change):
    row = dict(task='082', sites=['mailhub'], setup_profile=aws.PROFILE)
    row.update(change)
    runtime = SimpleNamespace(env_class=object)
    with pytest.raises(ValueError, match='isolated MailHub'):
        aws.attach_guest(runtime, row)
    assert runtime.env_class is object
    assert not hasattr(runtime, 'aws_media')


def test_082_install_order_config_verification_and_original_compose(monkeypatch):
    for name in ('INSTALL', 'PULL', 'COMPOSE'):
        monkeypatch.setattr(aws, name, hashlib.sha256(name.encode()).hexdigest())
    controller = Mock()
    setup = aws.GuestSetup(controller)
    with pytest.raises(RuntimeError, match='unrecognized'):
        setup.execute(['bash', '-lc', 'PULL'], timeout=2400)
    controller.execute.assert_not_called()
    setup.execute(['bash', '-lc', 'INSTALL'], timeout=1800)
    script = controller.execute.call_args.args[0][-1]
    assert aws.DIGEST in script and script.index('sha256sum') < script.index('tar -xf')
    assert '/sys/block/vda/ro' in script and 'apt-get' not in script
    setup.execute(['bash', '-lc', 'PULL'], timeout=2400)
    script = controller.execute.call_args.args[0][-1]
    assert 'docker load' in script and 'docker pull' not in script
    assert all(tag in script and digest in script for tag, digest in aws.IMAGES.items())
    assert script.count('docker tag ') == 3
    with pytest.raises(RuntimeError, match='unrecognized'):
        setup.execute(['bash', '-lc', 'COMPOSE changed'], timeout=2400)
    compose = ['bash', '-lc', 'COMPOSE']
    setup.execute(compose, timeout=2400)
    controller.execute.assert_called_with(compose, quiet=True, check=True, timeout=2400)
    setup.execute(['post-setup'], quiet=True)
    controller.execute.assert_called_with(['post-setup'], quiet=True)


def test_082_failure_does_not_log_expanded_commands(monkeypatch):
    monkeypatch.setattr(aws, 'INSTALL', hashlib.sha256(b'install').hexdigest())
    controller = Mock()
    controller.execute.side_effect = RuntimeError('sensitive expanded command')
    setup = aws.GuestSetup(controller)
    with pytest.raises(RuntimeError, match='082 stage 0: command failed') as exc:
        setup.execute(['bash', '-lc', 'install'], timeout=1800)
    assert exc.value.__suppress_context__ and 'sensitive' not in str(exc.value)
    assert setup.stage == 0
