"""Synthetic, offline-only evidence for the Docker ledger."""
import csv
import hashlib
import json
import os
from collections import Counter

import pytest

from scripts import inventory_osworld_v21_docker as inv


@pytest.fixture
def base(tmp_path):
    inventory = tmp_path / 'inventory'
    inventory.mkdir()
    report = dict(summary=dict(scope='local-kvm-wait-only', release=inv.probe.v21.COMMIT),
                  rows={uid: dict(lane='offline', latest=dict(status='wait_zero', wait_score=0,
                                                             source='local', profile='strict'))
                        for uid in inv.offline_ids()})
    (inventory / 'report.json').write_text(json.dumps(report))
    return tmp_path


def attempt(base, number, uid='010', **changes):
    folder = base / f'docker-test-{number}' / uid
    folder.mkdir(parents=True)
    (folder / 'probe.log').write_text('')
    (folder / 'initial.png').write_bytes(b'frame')
    row = dict(scope='private-docker-wait-only', model=None, task=uid, release=inv.probe.v21.COMMIT,
               image_id=inv.probe.IMAGE_ID, stage='complete', done=True, container_verified=True,
               docker_empty=True, scratch_removed=True, model_calls=dict(generate_chat=0, generate_text=0),
               wait_score=0, resolution=[1920, 1080], port_base=26400, requested_gib=None,
               disk_bytes=50 * 2**30, root_bytes=29 * 2**30, screen_hash=hashlib.sha256(b'frame').hexdigest())
    row.update(changes)
    if row.get('error'):
        row.pop('wait_score')
    path = folder / 'result.json'
    path.write_text(json.dumps(row))
    os.utime(path, (number, number))
    return folder


def test_partition_has_no_online_substitution(base):
    groups = Counter(inv.group(uid) for uid in inv.offline_ids())
    assert groups == dict(desktop=27, website=29, hosted=5, judge=5, offline_setup=16)
    assert set(inv.probe.DESKTOP_TASKS) == {t for t in inv.offline_ids() if inv.group(t) == 'desktop'}
    assert set(inv.probe.WEB_TASKS) == {t for t in inv.offline_ids() if inv.group(t) == 'website'}
    assert set(inv.probe.APP_TASKS) == {t for t in inv.offline_ids() if inv.group(t) == 'offline_setup'}
    assert set(inv.probe.HOSTED_PROFILES) == {'026', '057', '072', '081', '082'}
    assert set(inv.probe.TASKS) == set(inv.offline_ids()) - inv.probe.batch.judge.TASKS
    assert len(inv.probe.TASKS) == len(set(inv.probe.TASKS))
    attempt(base, 1, '011')
    attempt(base, 2, '035')
    report = inv.build(base)
    assert report['summary']['measured'] == 0 and len(report['rejected']) == 2
    assert report['rows']['035']['latest']['status'] == 'invalid_evidence'
    assert report['rows']['077']['latest']['status'] == 'needs_judge'
    assert '011' not in report['rows']


@pytest.mark.parametrize('uid', ['026', '057', '072', '081', '082'])
def test_hosted_requires_service_lifecycle_and_complete_tabs(base, uid):
    sites = list(inv.probe.batch.web.SITES[uid])
    tabs = sites + (['awsconsole'] if uid == '082' else [])
    pages = {name: dict(ready='complete', text=12, chromeError=False, missingImages=0, localImages=0,
                        missingRemoteImages=0, missingRoles={}, missingSources={}) for name in tabs}
    size = {'057': 80, '082': 100}.get(uid)
    fields = dict(sites=sites, checks=dict(pages=pages), site_sessions_checked=True,
                  setup_profile=inv.probe.HOSTED_PROFILES[uid], requested_gib=size, disk_bytes=(size or 50) * 2**30,
                  root_bytes=(size - 2 if size else 29) * 2**30)
    if uid == '081':
        fields['compiler_pdf_verified'] = True
        mutations = [dict(compiler_pdf_verified=1), dict(hosted_service='overleaf')]
    elif uid == '082':
        fields.update(readonly_media=True, guest_aws_verified=True, aws_loopback_port=3000, aws_outer_gateway='10.82.0.1')
        mutations = [dict(readonly_media=False), dict(guest_aws_verified=False), dict(aws_loopback_port=3001),
                     dict(aws_outer_gateway='172.17.0.1')]
    else:
        names = ['gitlab'] if uid == '026' else ['mongo', 'overleaf', 'redis']
        fields.update(hosted_service=sites[0], services_before=names, services_after=names)
        mutations = [dict(services_before=[]), dict(services_after=names[:-1]), dict(hosted_service='other')]
    attempt(base, 1, uid, **fields)
    latest = inv.build(base)['rows'][uid]['latest']
    assert latest['status'] == 'wait_zero' and latest['checked_pages'] == len(tabs)
    mutations.extend([dict(setup_profile='strict'), dict(sites=[]), dict(site_sessions_checked=False),
                      dict(checks={'pages': {k: pages[k] for k in tabs[:-1]}}), dict(docker_empty=False),
                      dict(checks={'pages': {**pages, tabs[0]: dict(pages[tabs[0]], localImages=1)}})])
    for i, change in enumerate(mutations, 2):
        attempt(base, i, uid, **{**fields, **change})
        latest = inv.build(base)['rows'][uid]['latest']
        assert latest['status'] == 'invalid_evidence' and latest['wait_score'] is None


@pytest.mark.parametrize('change', ['valid', 'missing_guide', 'mirrored', 'wrong_profile', 'missing_session'])
def test_098_requires_guide_and_unmirrored_site(base, change):
    page = dict(ready='complete', text=12, chromeError=False, missingImages=0, localImages=0)
    pages = {'guide': page.copy(), 'visaapplication': page.copy()}
    if change == 'missing_guide':
        del pages['guide']
    if change == 'mirrored':
        pages['visaapplication']['localImages'] = 1
    profile = inv.probe.batch.web.IMAGE_PROFILE if change == 'wrong_profile' else inv.probe.batch.web.PROFILE
    attempt(base, 1, '098', setup_profile=profile, site_sessions_checked=change != 'missing_session',
            checks={'pages': pages})
    row = inv.build(base)['rows']['098']['latest']
    assert row['status'] == ('wait_zero' if change == 'valid' else 'invalid_evidence')
    if change != 'valid':
        assert row['wait_score'] is None


@pytest.mark.parametrize('uid,delay,valid', [('005', 0, True), ('005', 2010, True), ('005', True, False),
                                              ('005', -1, False), ('005', None, False), ('007', 10, False)])
def test_chrome_ready_requires_005_and_actual_readiness_evidence(base, uid, delay, valid):
    site, = inv.probe.batch.web.SITES[uid]
    page = dict(ready='complete', text=42, chromeError=False, missingImages=0, localImages=0)
    extra = {} if delay is None else {'chrome_ready_ms': delay}
    attempt(base, 1, uid, setup_profile=inv.probe.CLAIM_READY, site_sessions_checked=True,
            checks={'pages': {site: page}}, **extra)
    row = inv.build(base)['rows'][uid]
    if valid:
        assert row['latest']['chrome_ready_ms'] == delay and row['latest']['status'] == 'wait_zero'
        assert row['same_profile'] is False
    else:
        assert row['latest']['status'] == 'invalid_evidence' and row['latest']['wait_score'] is None


@pytest.mark.parametrize('change', [{}, {'readonly_media': False}, {'libero_setup_checked': False},
                                    {'setup_profile': inv.probe.batch.compat.PROFILE}])
def test_libero_requires_isolated_setup_and_media(base, change):
    fields = dict(setup_profile=inv.probe.batch.libero.PROFILE, libero_setup_checked=True, readonly_media=True,
                  requested_gib=50, root_bytes=48 * 2**30)
    attempt(base, 1, '064', **{**fields, **change})
    latest = inv.build(base)['rows']['064']['latest']
    assert latest['status'] == ('invalid_evidence' if change else 'wait_zero')
    if not change:
        assert latest['libero_setup_checked'] and latest['readonly_media']


@pytest.mark.parametrize('change', ['none', 'bad_input', 'no_cache', 'mirrored', 'no_roles', 'different_copy'])
def test_029_needs_original_checklist_and_keeps_image_review(base, change):
    original = 'a' * 64
    path = base / 'inventory/report.json'
    ref = json.loads(path.read_bytes())
    ref['rows']['029']['checklist_digest'] = original
    path.write_text(json.dumps(ref))
    page = dict(ready='complete', text=12, controls=3, localScripts=1, chromeError=False, localImages=0,
                missingImages=1, missingRemoteImages=1, missingSources={'invalid_domain': 1}, missingRoles={'event_card': 1})
    fields = dict(baseline_before=original, baseline_pregrade=original, baseline_after=original, graded_checklist=original)
    if change == 'bad_input':
        fields['baseline_before'] = 'b' * 64
    elif change == 'no_cache':
        del fields['graded_checklist']
    elif change == 'different_copy':
        fields['graded_checklist'] = 'c' * 64
    elif change == 'mirrored':
        page['localImages'] = 1
    elif change == 'no_roles':
        del page['missingRoles']
    attempt(base, 1, '029', stage='review', setup_profile=inv.probe.batch.compat.PROFILE,
            checks={'pages': {'8080': page}}, **fields)
    latest = inv.build(base)['rows']['029']['latest']
    if change in ('none', 'different_copy'):
        assert latest['status'] == 'review' and latest['checklist_input_verified']
        assert latest['graded_copy_matches'] is (change == 'none')
        assert latest['missing_roles'] == 'event_card:1'
    else:
        assert latest['status'] == 'invalid_evidence' and latest['wait_score'] is None


def test_web_counts_require_kvm_evidence_and_timeout_is_review(base):
    page = dict(ready='complete', text=42, chromeError=False, missingImages=0, localImages=0)
    folder = attempt(base, 1, '013', setup_profile=inv.probe.batch.web.PROFILE,
                     site_sessions_checked=True, checks={'pages': {'formcraft': page}})
    (folder / 'probe.log').write_text('Opening http://formcraft.ow21.test/ exceeds time limit')
    record = inv.build(base)['rows']['013']
    assert record['latest']['status'] == 'review'
    assert record['latest']['reason'] == 'page_open_timeout'
    assert record['latest']['wait_score'] == 0 and record['latest']['checked_pages'] == 1
    assert 'same_missing_images' not in record
    path = base / 'inventory/report.json'
    baseline = json.loads(path.read_bytes())
    baseline['rows']['013']['latest']['missing_images'] = 1
    path.write_text(json.dumps(baseline))
    assert inv.build(base)['rows']['013']['same_missing_images'] is False


def judge_fields(uid):
    fields = dict(scope=inv.probe.JUDGE_SCOPE, setup_profile=inv.probe.judge_profile(uid), judge_id='a' * 64,
                  model_calls=dict(generate_text=2, generate_chat=0), judge_valid=2, judge_delivered=2)
    if uid == '077':
        fields.update(requested_gib=60, disk_bytes=60 * 2**30, root_bytes=58 * 2**30)
    if uid in inv.probe.batch.judge.WEB_TASKS:
        site, = inv.probe.batch.web.SITES[uid]
        page = dict(ready='complete', text=20, chromeError=False, localImages=0, missingImages=1,
                    missingRemoteImages=0, missingRoles={'avatar': 1}, missingSources={'empty': 1})
        fields.update(sites=[site], checks={'pages': {site: page}}, site_sessions_checked=True, stage='review')
    return fields


@pytest.mark.parametrize('uid', inv.probe.JUDGE_TASKS)
def test_judge_separate_scope_and_comparison(base, uid):
    attempt(base, 1, uid, **judge_fields(uid))
    row = inv.build(base)['rows'][uid]
    assert row['latest']['status'] == ('review' if uid in inv.probe.batch.judge.WEB_TASKS else 'wait_zero')
    assert row['latest']['judge_delivered'] == row['latest']['generate_text'] == 2
    assert 'same_wait' not in row
    path = base / 'inventory/report.json'
    kvm = json.loads(path.read_bytes())
    for identity, comparable in [('b' * 64, False), ('a' * 64, True)]:
        kvm['rows'][uid]['latest'].update(judge_id=identity, profile=inv.probe.judge_profile(uid))
        path.write_text(json.dumps(kvm))
        assert ('same_wait' in inv.build(base)['rows'][uid]) is comparable


@pytest.mark.parametrize('change', [dict(judge_id=None), dict(judge_valid=True), dict(judge_delivered=1),
                                    dict(judge_input={}), dict(scope=inv.probe.INPUT_SCOPE), dict(sites=[]),
                                    dict(site_sessions_checked=False), dict(setup_profile='strict'),
                                    dict(model_calls=dict(generate_chat=False, generate_text=2)),
                                    dict(model_calls=dict(generate_chat=1, generate_text=2))])
def test_incomplete_live_judge_never_falls_back(base, change):
    fields = judge_fields('077')
    attempt(base, 1, '077', **fields)
    attempt(base, 2, '077', **{**fields, **change})
    row = inv.build(base)['rows']['077']
    assert row['latest']['status'] == 'invalid_evidence' and row['latest']['wait_score'] is None


def test_input_record_never_becomes_a_score(base):
    folder = attempt(base, 1, '090', scope=inv.probe.INPUT_SCOPE, setup_profile='strict', stage='input_observed',
                     judge_input=dict(text_present=True, decoded_images=2), model_calls=dict(generate_chat=0, generate_text=1))
    path = folder / 'result.json'
    row = json.loads(path.read_bytes())
    path.unlink()
    for k in ('done', 'wait_score'):
        del row[k]
    test_path = folder / 'input.json'
    test_path.write_text(json.dumps(row))
    assert inv.docker.check(folder, '090', input_only=True)['stage'] == 'input_observed'
    assert inv.build(base)['rows']['090']['latest']['status'] == 'needs_judge'
    test_path.write_text(json.dumps(dict(row, wait_score=0)))
    with pytest.raises(ValueError):
        inv.docker.check(folder, '090', input_only=True)


def test_latest_failure_not_best_and_never_rewrites_kvm(base):
    before = (base / 'inventory/report.json').read_bytes()
    attempt(base, 1)
    attempt(base, 2, error='RuntimeError', stage='setup')
    report = inv.build(base)
    assert report['summary']['attempts'] == {'wait_zero': 1, 'error': 1}
    assert report['rows']['010']['latest']['status'] == 'error'
    assert report['rows']['010']['latest']['wait_score'] is None
    attempt(base, 3, stage='review', wait_score=.1)
    report = inv.build(base)
    assert report['summary']['measured'] == 1 and report['summary']['equal_wait'] == 0
    assert report['rows']['010']['same_status'] is False
    inv.publish(base, report)
    with (base / 'docker-inventory/tasks.csv').open() as stream:
        rows = {r['task']: r for r in csv.DictReader(stream)}
    assert len(rows) == 82 and rows['010']['attempts'] == '3'
    assert rows['010']['wait_score'] == '0.1' and rows['035']['wait_score'] == ''
    assert (base / 'inventory/report.json').read_bytes() == before


@pytest.mark.parametrize('change', [dict(model='student'), dict(lane='online'), dict(setup_profile='online-https'),
                                    dict(wait_score=False), dict(docker_empty=False), dict(scratch_removed=False),
                                    dict(model_calls=dict(generate_chat=0, generate_text=1)), dict(screen_hash='bad')])
def test_invalid_latest_cannot_restore_earlier_score(base, change):
    attempt(base, 1)
    attempt(base, 2, **change)
    report = inv.build(base)
    assert report['summary']['measured'] == 0
    assert report['rows']['010']['latest']['status'] == 'invalid_evidence'
    assert report['rows']['010']['latest']['wait_score'] is None


def test_required_checks_and_missing_results(base):
    attempt(base, 1, '042')
    attempt(base, 2, '003')
    attempt(base, 3, '092')
    folder = attempt(base, 4, '012')
    (folder / 'probe.log').write_text('Setup command transport failed')
    report = inv.build(base)
    assert report['summary']['measured'] == 0
    assert len(report['rejected']) == 4


def test_recovery_interruption_is_not_a_wait(base, monkeypatch):
    attempt(base, 1, '001')
    folder = base / 'docker-recovery-X'
    folder.mkdir()
    (folder / 'probe.log').write_text('')
    raw = dict(scope=inv.docker.slots.RECOVERY_SCOPE, model=None, release=inv.probe.v21.COMMIT,
               docker_empty=True, scratch_removed=True, stage='complete')
    (folder / 'result.json').write_text(json.dumps(raw))
    monkeypatch.setattr(inv.docker, 'shared_rows', lambda *a, **kw: {'001': dict(task='001', stage='interrupted')})
    row = inv.build(base)['rows']['001']
    assert row['attempts'][-1]['status'] == 'interrupted'
    assert row['latest']['status'] == 'wait_zero' and row['attempts'][-1]['wait_score'] is None
