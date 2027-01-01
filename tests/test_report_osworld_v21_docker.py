import hashlib
import json

import pytest

from scripts import report_osworld_v21_docker as report


def interval(n, start, end):
    return dict(container_id=str(n), upper_hash=f'upper-{n}', boot_hash=f'guest-{n}',
                namespaces={name: f'{name}:[{n}]' for name in ('net', 'mnt', 'pid')},
                started_ns=start * 10**9, destroy_started_ns=end * 10**9)


def test_common_interval_requires_overlap_and_distinct_resources():
    rows = [interval(1, 10, 90), interval(2, 15, 80), interval(3, 20, 100)]
    assert report.overlap(rows) == 60
    for key in ('container_id', 'upper_hash', 'boot_hash', 'namespaces'):
        with pytest.raises(ValueError, match='non-distinct'):
            report.overlap([rows[0], dict(rows[1], **{key: rows[0][key]})])
    with pytest.raises(ValueError, match='common'):
        report.overlap([rows[0], interval(4, 90, 100)])
    with pytest.raises(ValueError, match='two'):
        report.overlap([rows[0]])


@pytest.mark.parametrize('task,checks', [
    ('047', dict(application='hertreesfirstpuzzle')),
    ('061', dict(application='gimp', darktable_cli=True)),
    ('093', dict(application='impress')),
    ('094', dict(application='solvespace')),
    ('107', dict(kicad='10.0.6')),
    ('103', dict(freecad_package='0.19.2+dfsg1-3ubuntu1')),
    ('106', dict(slicer_archive='5.6.2')),
])
def test_application_evidence_requires_runtime_and_window(task, checks):
    row = dict(task=task, setup_profile=report.probe.batch.compat.PROFILE, readonly_media=True,
               checks={**checks, 'window': True})
    assert report.application_evidence(row)
    for change in (dict(checks=checks), dict(checks={'window': True}), dict(setup_profile='strict')):
        with pytest.raises(ValueError):
            report.application_evidence({**row, **change})
    if task in ('061', '093'):
        with pytest.raises(ValueError):
            report.application_evidence({**row, 'readonly_media': False})


def test_project_requires_both_editors_and_dependencies():
    checks = dict(code=True, writer=True, dependency_imports=True, project_files=True)
    row = dict(task='030', setup_profile=report.probe.batch.compat.PROFILE, checks=checks)
    assert report.application_evidence(row)
    for key in checks:
        with pytest.raises(ValueError):
            report.application_evidence({**row, 'checks': {**checks, key: False}})


@pytest.mark.parametrize('task,extra,invalid', [
    ('002', dict(courses=20, jquery=True, bootstrap=True), dict(courses=0)),
    ('002', dict(courses=20, jquery=True, bootstrap=True), dict(jquery=1)),
    ('022', {}, dict(chromeError=True)),
    ('024', dict(localScripts=1), dict(localScripts=0)),
    ('089', {}, dict(missingImages=1)),
])
def test_local_pages_require_rendered_content(task, extra, invalid):
    page = dict(ready='complete', missingImages=0, text=1, controls=2, chromeError=False, localImages=0, **extra)
    pages = {key: page.copy() for key in report.LOCAL_PAGES[task]}
    checks = dict(pages=pages, local_pdfs=87, website_pdfs=43)
    row = dict(task=task, setup_profile=report.probe.batch.compat.PROFILE, checks=checks)
    assert report.application_evidence(row)
    if task == '022':
        with pytest.raises(ValueError):
            report.application_evidence({**row, 'checks': dict(checks, local_pdfs=True)})
    key = next(iter(pages))
    del pages[key]
    with pytest.raises(ValueError):
        report.application_evidence(row)
    pages[key] = {**page, **invalid}
    with pytest.raises(ValueError):
        report.application_evidence(row)


def test_document_snapshot_is_not_the_graders_actual_copy():
    source, reference, changed = 'a' * 64, 'b' * 64, 'c' * 64
    row = dict(baseline_before=source, baseline_pregrade=source, baseline_after=changed,
               graded_document=dict(result=source, reference=reference))
    assert report.document_evidence(row, source, reference) == dict(
        grade_file_unchanged=False, graded_copy_matches=False, graded_copy_is_original=True)
    row['graded_document']['result'] = changed
    assert report.document_evidence(row, source, reference)['graded_copy_matches']
    for change in [dict(baseline_pregrade=changed), dict(graded_document=None), dict(baseline_after='')]:
        with pytest.raises(ValueError):
            report.document_evidence({**row, **change}, source, reference)


def test_document_trace_compares_returned_bytes_with_cache():
    from types import SimpleNamespace
    from scripts import osworld_v21_effects as effects

    class Controller:
        def _execute_setup(self):
            return None

        def get_file(self, data):
            return data

    controller = Controller()
    source = hashlib.sha256(b'original').hexdigest()
    reference = hashlib.sha256(b'reference').hexdigest()
    row = dict(baseline_before=source, baseline_pregrade=source, baseline_after='a' * 64,
               graded_document=dict(result=source, reference=reference))
    with effects.document_timing(SimpleNamespace(setup_controller=controller, controller=controller), row):
        controller._execute_setup()
        controller.get_file(b'original')
        controller.get_file(b'reference')
    events = row['document_events']
    evidence = report.document_evidence(row, source, reference)
    assert evidence['getter_matches_cache'] and evidence['graded_copy_is_original']
    assert not evidence['graded_copy_matches']
    for invalid in [events[:-1], events[::-1], [*events[:3], dict(events[3], digest='a'*64), *events[4:]]]:
        with pytest.raises(ValueError, match='getter trace'):
            report.document_evidence(dict(row, document_events=invalid), source, reference)


def test_stream_report_requires_verified_ranges_and_distinct_ready_players():
    page = dict(localVideos=3, seekableVideos=3, verifiedRanges=6, readyPlayers=2, playerReady=True)
    row = dict(task='050', setup_profile=report.probe.batch.web.STREAM_PROFILE, checks={'pages': {'streamview': page}})
    assert report.stream_evidence(row)['ready_players'] == 2
    for change in [dict(verifiedRanges=3), dict(readyPlayers=1), dict(readyPlayers=True), dict(localVideos=4)]:
        row['checks']['pages']['streamview'] = {**page, **change}
        with pytest.raises(ValueError):
            report.stream_evidence(row)
    row['checks']['pages']['streamview'] = dict(page, readyPlayers=1, playerReady=False)
    assert report.stream_evidence(row)['ready_players'] == 1


def test_smoke_report_requires_verified_web_evidence_and_cleanup(tmp_path):
    probe = report.probe
    (tmp_path / 'initial.png').write_bytes(b'frame')
    page = dict(ready='complete', chromeError=False, text=100, missingImages=0, localImages=1)
    row = dict(scope='private-docker-wait-only', model=None, task='018', release=probe.v21.COMMIT,
               image_id=probe.IMAGE_ID, stage='complete', done=True, container_verified=True,
               docker_empty=True, scratch_removed=True, model_calls=dict(generate_chat=0, generate_text=0),
               wait_score=0, resolution=[1920, 1080], port_base=26400, requested_gib=None,
               disk_bytes=50*1024**3, root_bytes=29*1024**3, site_sessions_checked=True,
               screen_hash=hashlib.sha256(b'frame').hexdigest(), checks={'pages': {'mailhub': page}})
    path = tmp_path / 'result.json'
    path.write_text(json.dumps(row))
    assert report.check(tmp_path, '018') == row
    for change in [dict(scratch_removed=False), dict(docker_empty=False), dict(wait_score=True),
                   dict(disk_bytes=10), dict(site_sessions_checked=False), dict(checks={'pages': {}}),
                   dict(screen_hash='bad'), dict(stage='setup'), dict(port_base=1234)]:
        path.write_text(json.dumps({**row, **change}))
        with pytest.raises(ValueError):
            report.check(tmp_path, '018')
