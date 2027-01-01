"""Synthetic evidence only. Neither imports nor redistributes gated task content."""
import csv
import hashlib
import json
import os

import pytest

from scripts import report_osworld_v2 as report


def test_inventory_uses_ast_not_execution():
    signals = report.inspect_source('''
from desktop_env.controllers.website import build_website_url
from desktop_env.evaluators.model_client import Judge
raise RuntimeError('do not execute')
SITE = 'calendar'
class Task:
    user_simulator = {'config': 'private'}
    volume_size = 60
    def setup(self):
        build_website_url(SITE)
        prepare_stateful_website_urls(app=['mailhub', 'calendar'])
    def evaluate(self, env):
        env.setup_controller.setup(["pyautogui.hotkey('ctrl', 's')"])
        self._try_export_from_app(env)
''')
    assert signals['sites'] == ['calendar', 'mailhub']
    assert signals['website_import'] and signals['judge_import'] and signals['simulator']
    assert signals['volume_gib'] == 60
    assert signals['grader_signals'] == ['export', 'postconfig', 'save']
    assert 'private' not in str(signals)


def test_grader_signals_follow_reachable_helpers_only():
    source = '''
def post(env):
    run_postconfig(env, ["pyautogui.hotkey('ctrl', 's')"])
class Task:
    def evaluate(self, env):
        return self._grade(env)
    def _grade(self, env):
        post(env)
        self._grade(env)
    def setup(self):
        self._try_export_from_app()
class Other:
    def _grade(self, env):
        self._try_export_from_app()
'''
    assert report.inspect_source(source)['grader_signals'] == ['postconfig', 'save']


def attempt(base, uid, number, *, profile='strict', memory=4, log='', **changes):
    folder = base / 'batch-test' / uid / str(number)
    folder.mkdir(parents=True)
    meta = dict(release=report.v21.COMMIT, transport='local-kvm', model=None, lane=changes.get('lane', 'offline'))
    (folder.parents[1] / 'summary.json').write_text(json.dumps(meta))
    (folder / 'probe.log').write_text(log)
    (folder / 'initial.png').write_bytes(b'frame')
    row = dict(task=uid, attempt=str(number), stage='complete', done=True, wait_score=0,
               memory_gib=memory, setup_profile=profile, screen_hash=hashlib.sha256(b'frame').hexdigest())
    row.update(changes)
    result = folder / 'result.json'
    result.write_text(json.dumps(row))
    os.utime(result, (number, number))
    return folder


@pytest.mark.parametrize(('uid', 'data', 'status'), [
    ('023', {'https_verified': False}, 'invalid_evidence'),
    ('023', {'online_setup_checked': 1}, 'review'),
    ('023', {'online_setup_checked': True}, 'wait_zero'),
    ('037', {'online_setup_checked': True, 'latex_tools': {'project': True}}, 'review'),
    ('037', {'online_setup_checked': True, 'latex_tools': dict.fromkeys(report.net.LATEX_TOOLS, True)}, 'wait_zero'),
    ('074', {'public_tabs': {'toolathlon.xyz': True}}, 'review'),
    ('074', {'public_tabs': dict.fromkeys(report.net.PUBLIC_TABS['074'], True)}, 'wait_zero'),
])
def test_online_prerequisites(tmp_path, uid, data, status):
    data.setdefault('https_verified', True)
    attempt(tmp_path, uid, 1, profile=report.net.PROFILE, lane='online', **data)
    rows = {uid: {'attempts': []}}
    report.collect(tmp_path, rows)
    assert rows[uid]['latest']['status'] == status


@pytest.mark.parametrize('status,ok,verdict', [('challenge', False, 'review'), ('ready', True, 'wait_zero'),
                                              ('challenge', True, 'invalid_evidence'), ('other', False, 'invalid_evidence')])
def test_public_status_must_match_checks(tmp_path, status, ok, verdict):
    host = 'www.figma.com'
    attempt(tmp_path, '075', 1, profile=report.net.PROFILE, lane='online', https_verified=True,
            public_tabs={host: ok}, public_tab_status={host: status})
    rows = {'075': {'attempts': []}}
    report.collect(tmp_path, rows)
    latest = rows['075']['latest']
    assert latest['status'] == verdict
    if verdict != 'invalid_evidence':
        assert latest['public_tab_status'] == f'{host}:{status}'
    else:
        assert latest['wait_score'] is None


def test_hidden_logo_is_still_missing_and_incomplete_checks_do_not_clear_review(tmp_path):
    page = dict(ready='complete', text=90, chromeError=False, localImages=4, missingImages=1,
                missingRemoteImages=0, hiddenBrokenLogo=True)
    for n, pages in enumerate([{'studio.streamview': page}, {}, {'studio.streamview': dict(page, missingImages=0)},
                               {'studio.streamview': dict(page, missingRemoteImages=-1)}]):
        attempt(tmp_path, '039', n + 1, profile=report.net.SITE_IMAGES, lane='online', https_verified=True,
                checks={'pages': pages})
    rows = {'039': {'attempts': []}}
    report.collect(tmp_path, rows)
    first, absent, inconsistent, invalid = rows['039']['attempts']
    assert first['reason'] == 'missing_images' and first['hidden_broken_logo']
    assert first['missing_images'] == 1 and first['missing_remote_images'] == 0
    assert absent['reason'] == inconsistent['reason'] == 'site_images_unverified'
    assert invalid['status'] == 'invalid_evidence'


@pytest.mark.parametrize('counts', [{'picsum': True}, {'unknown': 1}, {}, {'picsum': -1}])
def test_inconsistent_or_unrecognized_missing_sources_do_not_score(tmp_path, counts):
    page = dict(ready='complete', missingImages=1, missingSources=counts)
    attempt(tmp_path, '091', 1, checks={'pages': {'mailhub': page}})
    rows = {'091': {'attempts': []}}
    report.collect(tmp_path, rows)
    assert rows['091']['latest']['reason'] == 'invalid_image_sources'
    assert rows['091']['latest']['wait_score'] is None


def test_missing_sources_are_aggregated_without_changing_score(tmp_path):
    a = dict(ready='complete', missingImages=2, missingSources={'picsum': 2})
    b = dict(ready='complete', missingImages=2, missingSources={'picsum': 1, 'empty': 1})
    attempt(tmp_path, '073', 1, checks={'pages': {'mailhub': a, 'teamchat': b}})
    rows = {'073': {'attempts': []}}
    report.collect(tmp_path, rows)
    latest = rows['073']['latest']
    assert latest['missing_sources'] == 'empty:1;picsum:3'
    assert latest['reason'] == 'missing_images' and latest['wait_score'] == 0


@pytest.mark.parametrize('after,state', [('a' * 64, 'unchanged'), ('b' * 64, 'changed'), (None, 'missing')])
def test_baseline_does_not_discount_official_score(tmp_path, after, state):
    attempt(tmp_path, '092', 1, wait_score=.05, baseline_before='a' * 64, baseline_after=after)
    rows = {'092': {'attempts': []}}
    report.collect(tmp_path, rows)
    latest = rows['092']['latest']
    assert latest['baseline_file'] == state and latest['wait_score'] == .05
    assert latest['status'] == 'review' and 'nonzero_wait' in latest['reason']


def test_reject_online_evidence_in_offline_lane(tmp_path):
    attempt(tmp_path, '009', 1, profile=report.net.PROFILE, https_verified=True)
    with pytest.raises(ValueError, match='network lane'):
        report.collect(tmp_path, {'009': {'attempts': []}})


@pytest.mark.parametrize(('uid', 'reason'), [('047', 'game_window_unverified'), ('081', 'collab_unverified')])
def test_application_wait_zero_requires_preconditions(tmp_path, uid, reason):
    attempt(tmp_path, uid, 1)
    rows = {uid: {'attempts': []}}
    report.collect(tmp_path, rows)
    assert rows[uid]['latest']['reason'] == reason
    assert rows[uid]['latest']['status'] == 'review'


@pytest.mark.parametrize(('service', 'names', 'status'), [
    ('overleaf', ['overleaf', 'teamchat', 'wandb'], 'wait_zero'),
    ('overleaf', ['overleaf', 'teamchat'], 'review'),
    ('overleaf-collab', ['overleaf', 'teamchat', 'wandb'], 'review'),
])
def test_standard_overleaf_requires_all_hosted_pages(tmp_path, service, names, status):
    pages = {name: dict(ready='complete', text=42, chromeError=False, missingImages=0) for name in names}
    attempt(tmp_path, '072', 1, profile='isolated-web-v2', hosted_service=service, checks={'pages': pages})
    rows = {'072': {'attempts': []}}
    report.collect(tmp_path, rows)
    assert rows['072']['latest']['status'] == status


@pytest.mark.parametrize(('verified', 'names', 'missing', 'reason'), [
    (True, ['awsconsole', 'mailhub'], 0, None),
    (True, ['awsconsole', 'mailhub'], 1, 'missing_images'),
    (True, ['mailhub'], 0, 'guest_aws_unverified'),
    (1, ['awsconsole', 'mailhub'], 0, 'guest_aws_unverified'),
])
def test_082_requires_guest_health_and_both_pages(tmp_path, verified, names, missing, reason):
    pages = {name: dict(ready='complete', text=42, chromeError=False, missingImages=0) for name in names}
    pages['mailhub']['missingImages'] = missing
    attempt(tmp_path, '082', 1, profile='offline-guest-aws-v2', guest_aws_verified=verified, checks={'pages': pages})
    rows = {'082': {'attempts': []}}
    report.collect(tmp_path, rows)
    assert rows['082']['latest'].get('reason') == reason
    assert rows['082']['latest']['status'] == ('review' if reason else 'wait_zero')


def test_libero_requires_completed_setup(tmp_path):
    attempt(tmp_path, '064', 1, profile='offline-libero-v1')
    rows = {'064': {'attempts': []}}
    report.collect(tmp_path, rows)
    assert rows['064']['latest']['reason'] == 'missing_libero_setup'


def test_latest_not_best_and_no_variant_substitution(tmp_path):
    attempt(tmp_path, '038', 1, wait_score=1)
    attempt(tmp_path, '038', 2, stage='observe', error='timeout', log='Failed to get screenshot.')
    attempt(tmp_path, '038', 3, memory=8)
    attempt(tmp_path, '022', 4, log='Setup command transport failed')
    attempt(tmp_path, '022', 5, profile='offline-setup-v1')
    rows = {i: dict(attempts=[], sites=[], grader_signals=[]) for i in ('038', '022', '001')}
    report.collect(tmp_path, rows)
    assert rows['038']['latest']['reason'] == 'screenshot_failed'
    assert rows['038']['latest']['wait_score'] is None
    assert rows['038']['latest_by_profile']['strict-8g']['status'] == 'wait_zero'
    assert rows['022']['latest_by_profile']['strict']['wait_score'] is None
    assert rows['022']['latest']['profile'] == 'offline-setup-v1'
    summary = report.write_reports(tmp_path, rows, {}, {})
    assert summary['probed'] == 2 and summary['attempts'] == 5
    with (tmp_path / 'tasks.csv').open() as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == 3 and csv_rows[0]['wait_score'] == ''
    assert csv_rows[-1]['status'] == 'not_probed'


def test_reject_replaced_frame_missing_log_and_incomplete_phase(tmp_path):
    (attempt(tmp_path, '001', 1) / 'initial.png').write_bytes(b'replaced')
    (attempt(tmp_path, '002', 2) / 'probe.log').unlink()
    attempt(tmp_path, '069', 3, done=False)
    attempt(tmp_path, '029', 4, checks={'pages': {'8080': {'ready': 'complete', 'missingImages': 13}}})
    rows = {i: {'attempts': []} for i in ('001', '002', '069', '029')}
    report.collect(tmp_path, rows)
    assert [r['latest']['status'] for r in rows.values()] == ['invalid_evidence'] * 2 + ['review'] * 2
    assert rows['069']['latest']['wait_score'] is None
    assert rows['029']['latest']['missing_images'] == 13


def test_service_attempts_and_navigation_failures_are_not_negatives(tmp_path):
    attempt(tmp_path, '001', 1)
    attempt(tmp_path, '002', 2, model_calls={'generate_chat': 0, 'generate_text': 1})
    attempt(tmp_path, '003', 3, model_calls={'generate_chat': 0})
    attempt(tmp_path, '004', 4, model_calls={'generate_chat': 0, 'generate_text': 0},
            log='Opening http://localhost:1234/ exceeds time limit')
    rows = {i: {'attempts': []} for i in ('001', '002', '003', '004')}
    report.collect(tmp_path, rows)
    assert 'generate_chat' not in rows['001']['latest']
    assert rows['002']['latest']['reason'] == 'model_service_required'
    assert rows['002']['latest']['wait_score'] is None
    assert rows['003']['latest']['status'] == 'invalid_evidence'
    assert rows['004']['latest']['reason'] == 'page_open_timeout'
    assert rows['004']['latest']['generate_text'] == 0


@pytest.mark.parametrize('counts, status', [({}, 'invalid_evidence'),
    ({'localVideos': 3, 'seekableVideos': 2}, 'review'),
    ({'localVideos': 3, 'seekableVideos': 3}, 'wait_zero')])
def test_stream_evidence_requires_guest_range_reads(tmp_path, counts, status):
    attempt(tmp_path, '060', 1, profile='isolated-web-v2-stream-avatars',
            checks={'pages': {'streamview': {'ready': 'complete', **counts}}})
    rows = {'060': {'attempts': []}}
    report.collect(tmp_path, rows)
    assert rows['060']['latest']['status'] == status
    assert rows['060']['latest'].get('seekable_videos') == counts.get('seekableVideos')


@pytest.mark.parametrize('player, reason', [(None, 'player_not_ready'), (False, 'player_not_ready'), (True, None)])
def test_tutorial_range_read_is_not_player_readiness(tmp_path, player, reason):
    page = {'ready': 'complete', 'localVideos': 1, 'seekableVideos': 1}
    if player is not None:
        page['playerReady'] = player
    attempt(tmp_path, '015', 1, profile='isolated-web-v2-stream-avatars', checks={'pages': {'streamview': page}})
    rows = {'015': {'attempts': []}}
    report.collect(tmp_path, rows)
    latest = rows['015']['latest']
    assert latest.get('reason') == reason
    assert latest['player_ready'] is (player is True)
    assert latest['status'] == ('review' if reason else 'wait_zero')


@pytest.mark.parametrize('roles,expected', [({'avatar': 1}, 'identity_images'),
                                             ({'unknown': 1}, 'external_image'),
                                             ({'event_card': 1}, None), ({'avatar': True}, None), ({}, None)])
def test_image_roles_must_match_site_and_count(tmp_path, roles, expected):
    page = dict(ready='complete', missingImages=1, missingSources={'picsum': 1}, missingRoles=roles)
    attempt(tmp_path, '043', 1, checks={'pages': {'teamchat': page}})
    rows = {'043': {'attempts': []}}
    report.collect(tmp_path, rows)
    latest = rows['043']['latest']
    if expected is None:
        assert latest['status'] == 'invalid_evidence' and latest['wait_score'] is None
    else:
        assert latest['status'] == 'review' and report.review_category(latest) == expected


def test_event_images_and_checklist_copy_are_independent(tmp_path):
    digest = '1' * 64
    page = dict(ready='complete', missingImages=2, missingSources={'picsum': 2}, missingRoles={'event_card': 2})
    for attempt_id, copy in enumerate([digest, '2' * 64, None], start=1):
        attempt(tmp_path, '029', attempt_id, checks={'pages': {'8080': page}}, baseline_before=digest,
                baseline_pregrade=digest, baseline_after=digest, graded_checklist=copy)
    rows = {'029': {'attempts': [], 'checklist_digest': digest}}
    report.collect(tmp_path, rows)
    same, different, missing = rows['029']['attempts']
    assert same['checklist_input_verified']
    replaced = {'029': {'attempts': [], 'checklist_digest': '3' * 64}}
    report.collect(tmp_path, replaced)
    assert replaced['029']['attempts'][0]['reason'] == 'checklist_input'
    assert replaced['029']['attempts'][0]['wait_score'] is None
    assert same['grade_file_unchanged'] and same['wait_file_unchanged'] and same['graded_copy_matches']
    assert report.review_fields('029', same, {})['review_priority'] == 'P1'
    assert 'document_trace_mismatch' in different['reason']
    assert missing['status'] == 'invalid_evidence'


def test_changed_document_is_not_an_unchanged_baseline(tmp_path):
    before, after = 'a' * 64, 'b' * 64
    doc = dict(result=after, reference='c' * 64, structure=True, figure=False)
    attempt(tmp_path, '015', 1, baseline_before=before, baseline_pregrade=before,
            baseline_after=after, graded_document=doc, wait_score=.05)
    rows = {'015': {'attempts': []}}
    report.collect(tmp_path, rows)
    latest = rows['015']['latest']
    assert latest['wait_file_unchanged'] and not latest['grade_file_unchanged']
    assert latest['graded_copy_matches'] and latest['baseline_file'] == 'changed'
    assert latest['status'] == 'review' and latest['wait_score'] == .05
    assert report.review_fields('015', latest, {})['initial_credit'] == 'unverified'


def test_visible_tutorial_does_not_clear_review_and_attribution_expires(tmp_path):
    page = dict(ready='complete', localVideos=1, seekableVideos=1, playerReady=False,
                playerRoute='home', tutorialCard='visible')
    attempt(tmp_path, '015', 1, profile='isolated-web-v2-stream-history', checks={'pages': {'streamview': page}},
            wait_score=.05, model_calls=dict(generate_chat=0, generate_text=0),
            baseline_before='a' * 64, baseline_after='a' * 64)
    rows = {'015': dict(attempts=[], sites=['streamview'], grader_signals=[])}
    report.collect(tmp_path, rows)
    latest = rows['015']['latest']
    assert latest['tutorial_card'] == 'visible' and latest['player_ready'] is False
    assert latest['reason'] == 'player_not_ready;nonzero_wait'
    initial = dict(source=latest['source'], wait_score=.05, unchanged=True, components={'structure': .05})
    audit = dict(scope='local-wait-attribution-only', release=report.v21.COMMIT, results={'015': initial})
    (tmp_path / 'initial-audit.json').write_text(json.dumps(audit))
    summary = report.write_reports(tmp_path, rows, {}, {})
    assert summary['review_priorities'] == {'P1': 1}
    with (tmp_path / 'tasks.csv').open() as stream:
        row = next(csv.DictReader(stream))
    assert row['initial_credit'] == 'structure' and row['review_category'] == 'tutorial_access'
    assert row['status'] == 'review' and row['wait_score'] == '0.05'
    initial['source'] = 'another-attempt'
    assert report.review_fields('015', latest, audit['results'])['initial_credit'] == 'unverified'
    assert report.review_fields('015', dict(latest, status='error'), {}) == {}


@pytest.mark.parametrize('change,category', [
    ({'missing_sources': 'empty:1'}, 'empty_image_source'),
    ({'missing_sources': 'picsum:2;invalid_domain:1'}, 'mixed_image_sources'),
    ({'missing_sources': 'randomuser:3'}, 'external_image'),
    ({'missing_sources': 'indexed:1;picsum:1'}, 'image_delivery'),
    ({'hidden_broken_logo': True, 'missing_images': 1, 'missing_remote_images': 0}, 'hidden_logo'),
    ({'hidden_broken_logo': True, 'missing_images': 2}, 'unclassified_image'),
    ({'reason': 'missing_images;page_open_timeout'}, 'other_review'),
    ({'reason': 'nonzero_wait'}, 'scoring_baseline'),
])
def test_review_queue_preserves_uncertain_cases(change, category):
    latest = {'status': 'review', 'reason': 'missing_images', **change}
    assert report.review_category(latest) == category
    assert report.review_category(dict(latest, status='wait_zero')) is None


def test_public_canvas_cannot_substitute_for_tab_evidence(tmp_path):
    host = 'www.figma.com'
    flags = dict(canvas=True, frame=False, accessNotice=False)
    for i, extra in enumerate([{}, {'canvas': 1}, {'text': 'do not retain'}]):
        attempt(tmp_path, '075', i + 1, profile=report.net.PROFILE, lane='online', https_verified=True,
                public_tabs={host: False}, public_tab_status={host: 'short_text'},
                public_render={host: {**flags, **extra}})
    rows = {'075': {'attempts': []}}
    report.collect(tmp_path, rows)
    first, bad_type, extra_field = rows['075']['attempts']
    assert first['public_canvas'] and report.review_category(first) == 'public_access'
    assert bad_type['status'] == extra_field['status'] == 'invalid_evidence'


def test_mirrored_image_recheck_does_not_replace_unmirrored_evidence(tmp_path):
    attempt(tmp_path, '038', 1, profile='isolated-web-v2',
            checks={'pages': {'teamchat': {'ready': 'complete', 'missingImages': 17}}})
    attempt(tmp_path, '038', 2, profile='isolated-web-v2-images', checks={'pages': {
        'teamchat': {'ready': 'complete', 'missingImages': 0, 'localImages': 17},
        'mailhub': {'ready': 'complete', 'missingImages': 0, 'localImages': 1},
    }})
    rows = {'038': {'attempts': []}}
    report.collect(tmp_path, rows)
    profiles = rows['038']['latest_by_profile']
    assert profiles['isolated-web-v2']['status'] == 'review'
    assert 'mirrored_images' not in profiles['isolated-web-v2']
    assert profiles['isolated-web-v2-images']['mirrored_images'] == 18
    assert rows['038']['latest']['status'] == 'wait_zero'


@pytest.mark.parametrize('field', ['model', 'release', 'transport'])
def test_wrong_batch_refused(tmp_path, field):
    folder = attempt(tmp_path, '001', 1)
    path = folder.parents[1] / 'summary.json'
    meta = json.loads(path.read_bytes())
    meta[field] = 'different'
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='incompatible batch'):
        report.collect(tmp_path, {'001': {'attempts': []}})
