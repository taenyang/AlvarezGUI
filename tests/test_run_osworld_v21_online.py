"""Offline checks for the explicit online WAIT runner. No proxy or VM required."""
import argparse
import json
from unittest.mock import Mock

import pytest

from scripts import run_osworld_v21_online as runner


def test_gap_environment_is_opt_in(monkeypatch):
    monkeypatch.setenv('https_proxy', 'https://fixture:synthetic%23test@gap.proxy.baidu-int.com:8893')
    monkeypatch.delenv('OW21_HTTP_PROXY', raising=False)
    with pytest.raises(ValueError):
        runner.upstream(argparse.Namespace(gap_env=False, gap=False))
    proxy = runner.upstream(argparse.Namespace(gap_env=True, gap=False))
    assert proxy.authorization and proxy.tls.check_hostname and 'synthetic' not in repr(proxy)
    monkeypatch.setenv('https_proxy', 'https://fixture:synthetic@other.invalid:8893')
    with pytest.raises(ValueError):
        runner.upstream(argparse.Namespace(gap_env=True, gap=False))


def test_gap_prompt_requires_terminal(monkeypatch):
    monkeypatch.setattr(runner.sys.stdin, 'isatty', lambda: False)
    prompt = Mock()
    monkeypatch.setattr(runner.getpass, 'getpass', prompt)
    with pytest.raises(ValueError):
        runner.upstream(argparse.Namespace(gap_env=False, gap=True))
    prompt.assert_not_called()


def test_failed_preflight_starts_no_guests(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'preflight', Mock(side_effect=RuntimeError('CONNECT failed')))
    launch = Mock()
    monkeypatch.setattr(runner.probe, 'run_parent', launch)
    with pytest.raises(RuntimeError):
        runner.run(tmp_path, tmp_path / 'disk', tmp_path / 'out', object(), 1)
    assert not (tmp_path / 'out').exists()
    launch.assert_not_called()


@pytest.mark.parametrize('pilot', ['failed', 'missing', 'timeout', 'ready'])
def test_guest_gate_and_online_only_cohort(tmp_path, monkeypatch, pilot):
    out = tmp_path / 'online-test'
    proxy = object()
    monkeypatch.setattr(runner, 'preflight', Mock())
    tasks = []

    def launch(args, base, disk, directory, **kwargs):
        assert kwargs['proxy'] is proxy and kwargs['quiet']
        assert args.online and not args.online_setup and not args.judge_input
        assert args.mirror_site_images == (args.task in {'016', '036', '039'})
        assert directory == out / args.task
        tasks.append(args.task)
        return 1  # review exit codes alone must not decide admission

    def check(folder, task, *, setup_only):
        assert not setup_only
        if pilot == 'failed':
            raise ValueError('unverified')
        return dict(status='review', public_tabs=pilot != 'missing', page_open_timeout=pilot == 'timeout')

    def audit(directory, *, setup_only):
        assert not setup_only and directory == out
        return dict(counts={'review': len(tasks)}, measured=len(tasks))

    monkeypatch.setattr(runner.probe, 'run_parent', launch)
    monkeypatch.setattr(runner.report, 'check', check)
    monkeypatch.setattr(runner.report, 'audit', audit)
    assert runner.run(tmp_path, tmp_path / 'disk', out, proxy, 3) == int(pilot != 'ready')
    assert tasks[0] == '009'
    assert sorted(tasks) == (list(runner.probe.ONLINE_TASKS) if pilot == 'ready' else ['009'])
    assert json.loads((out / 'report.json').read_bytes())['measured'] == len(tasks)
