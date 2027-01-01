"""Synthetic evidence for the private Docker runtime rotation."""
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import osworld_v21_slots as slots
from scripts import report_osworld_v21_docker as report


def test_projection_requires_all_initial_records_and_only_declared_timed_extras():
    expected = (frozenset(['a', 'b']), frozenset(['later']))
    assert slots.match_records(['b', 'a'], expected) == 2
    assert slots.match_records(['later', 'a', 'b'], expected) == 3
    for keys in (None, ['a', 'later'], ['b', 'a', 'a'], ['a', 'b', 'foreign'], ['b', 1]):
        with pytest.raises(RuntimeError):
            slots.match_records(keys, expected)


def test_shared_site_counts_are_checked_on_each_snapshot():
    row = dict(task='018', sites=['mailhub'], setup_profile=report.probe.batch.web.IMAGE_PROFILE,
               checks={'pages': {'mailhub': dict(chromeError=False, text=50)}})
    expected = {'mailhub': (frozenset(['a']), frozenset(['b']))}
    good = [{'mailhub': 1}, {'mailhub': 2}]
    report.validate_site_checks({**row, 'site_checks': good}, expected, 2)
    for bad in (good[:1], [good[0], {}], [good[0], {'mailhub': 3}], [good[0], {'mailhub': True}]):
        with pytest.raises(ValueError):
            report.validate_site_checks({**row, 'site_checks': bad}, expected, 2)


def test_sibling_input_check_is_read_only():
    env = SimpleNamespace(controller=Mock())
    command = env.controller.execute_python_command
    command.return_value = {'output': '["053"]'}
    slots.check_files(env, '053')
    assert 'is_file()' in command.call_args.args[0]
    for output in ['[]', '["054"]', '["053", "054"]']:
        command.return_value = {'output': output}
        with pytest.raises(RuntimeError, match='sibling input'):
            slots.check_files(env, '053')


@pytest.fixture
def rotation(tmp_path):
    checks = [['001', '053', '054'], ['053', '054'], ['053', '054', '076'], ['053', '054'], ['054'], []]
    rows = {}
    for i, (task, port, ready, start, end) in enumerate([
        ('001', 26400, 2, 5, 6), ('053', 26403, 3, 11, 12), ('054', 26406, 4, 13, 14),
        ('076', 26400, 7, 8, 9),
    ]):
        folder = tmp_path / task
        folder.mkdir()
        (folder / 'initial.png').write_bytes(task.encode())
        digest = hashlib.sha256(task.encode()).hexdigest()
        rows[task] = dict(task=task, port_base=port, ready_ns=ready, wait_started_ns=start, destroyed_ns=end,
                          container_id=digest, upper_hash=digest, volume_id=digest, boot_hash=digest,
                          done=True, stage='complete', resolution=[1920, 1080], screen_hash=digest,
                          live_frames=[digest for group in checks if task in group], wait_score=0,
                          requested_gib=60 if task == '076' else None,
                          disk_bytes=(60 if task == '076' else 50)*2**30,
                          root_bytes=(58 if task == '076' else 29)*2**30)
    return dict(scope='private-docker-shared-slots', stage='complete', model=None, image_id=report.probe.IMAGE_ID,
                release=report.probe.v21.COMMIT, model_calls=dict(generate_chat=0, generate_text=0),
                docker_empty=True, scratch_removed=True, port_reused=True, live_checks=checks, slots=rows)


def test_interruption_never_becomes_a_zero(tmp_path, rotation):
    rotation['scope'] = slots.RECOVERY_SCOPE
    lost = rotation['slots']['001']
    for key in ('wait_started_ns', 'wait_score', 'done'):
        lost.pop(key)
    lost.update(stage='interrupted', interrupted_ns=5, loss_detected_ns=6, destroyed_ns=7)
    rotation['slots']['076']['ready_ns'] = 7.5
    path = tmp_path / 'result.json'
    path.write_text(json.dumps(rotation))
    assert report.shared_rows(tmp_path, recovery=True)['001']['stage'] == 'interrupted'
    with pytest.raises(ValueError):
        report.shared_rows(tmp_path)
    for change in [dict(wait_score=0), dict(done=False), dict(loss_detected_ns=5), dict(interrupted_ns=3)]:
        data = {**rotation, 'slots': {**rotation['slots'], '001': {**lost, **change}}}
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            report.shared_rows(tmp_path, recovery=True)


def test_interrupt_refuses_non_private_daemon(tmp_path, monkeypatch):
    monkeypatch.setattr('os.getpid', lambda: 1)
    monkeypatch.setenv('DOCKER_HOST', 'unix:///var/run/docker.sock')
    docker = Mock()
    with pytest.raises(RuntimeError, match='private recovery'):
        slots.interrupt_first(report.probe, docker, Mock(), {}, tmp_path)
    docker.assert_not_called()


def test_shared_report_rejects_partial_runs(tmp_path, rotation):
    path = tmp_path / 'result.json'
    path.write_text(json.dumps(rotation))
    assert report.shared_rows(tmp_path) == rotation['slots']
    for change in [dict(live_checks=rotation['live_checks'][:-1]), dict(docker_empty=False),
                   dict(model_calls=dict(generate_chat=1, generate_text=0)), dict(port_reused=False)]:
        path.write_text(json.dumps({**rotation, **change}))
        with pytest.raises(ValueError):
            report.shared_rows(tmp_path)


@pytest.mark.parametrize('key', ['container_id', 'upper_hash', 'boot_hash', 'volume_id'])
def test_port_reuse_must_not_reuse_guest_identity(rotation, key):
    rows = rotation['slots']
    rows['076'][key] = rows['001'][key]
    with pytest.raises(RuntimeError, match=key):
        slots.verify_distinct(list(rows.values()))


@pytest.mark.parametrize('change', [dict(port_base=26403), dict(live_frames=[]), dict(ready_ns=4), dict(done=False)])
def test_replacement_requires_released_port_and_fresh_snapshots(tmp_path, rotation, change):
    rotation['slots']['076'].update(change)
    (tmp_path / 'result.json').write_text(json.dumps(rotation))
    with pytest.raises((RuntimeError, ValueError)):
        report.shared_rows(tmp_path)
