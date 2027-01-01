import json

import pytest

from scripts import report_osworld_v21_queue as report


def fixture(task='001'):
    calls = [dict(task=task, step=i, history=i, lease=True, memory=bool(i), dialogue=bool(i), frame='a'*64)
             for i in range(2)]
    guest = dict(port=26400, boot_hash='b'*64, container='c'*64, disk_bytes=50*1024**3,
                 root_bytes=28*1024**3, requested_gib=None)
    result = dict(status='FAILED', steps=2, detached=True, termination='max_steps',
                  diagnostic_reward=0.0, objects_checked=3, matched=True)
    return dict(scope='isolated-queue-integration-not-acceptance', policy='deterministic-protocol-fixture',
                release=report.probe.v21.COMMIT, stage='complete', host='offline', exit=0, plan={task: 0.0},
                slots=1, peak=1, graded=1, trial_count=1, entered=[task], leases=0, formal_mean=None,
                fixture_error=None, no_default_route=True, foreign_rejected=True, coverage_guard=True,
                private_stream=True, acked=True, slot_released=True, docker_empty=True, scratch_removed=True,
                final_stream_lengths=[0, 1], objects_checked=3, calls_seen=2, calls={'ep': calls},
                guests={task: guest}, results={task: result})


def test_partial_batch_is_not_acceptance(tmp_path):
    path = tmp_path / 'run.json'
    path.write_text(json.dumps(fixture()))
    summary = report.reconcile([path])
    assert summary['tasks'] == 1 and len(summary['not_probed']) == 81
    assert 'mean_score' not in summary and 'acceptance' not in summary
    with pytest.raises(ValueError, match='duplicate task'):
        report.reconcile([path, path])
    other = tmp_path / 'other.json'
    other.write_text(json.dumps(fixture('010')))
    with pytest.raises(ValueError, match='boot_hash'):
        report.reconcile([path, other])


@pytest.mark.parametrize('change', [dict(lane='online'), dict(graded=True),
                                    dict(exit=1), dict(scratch_removed=False), dict(leases=1),
                                    dict(final_stream_lengths=[1, 1]), dict(graded=0), dict(objects_checked=2),
                                    dict(formal_mean=0.0), dict(fixture_error='timeout'), dict(acked=False)])
def test_incomplete_or_mixed_evidence(change):
    with pytest.raises(ValueError):
        report.inspect_run({**fixture(), **change})


@pytest.mark.parametrize('change', [dict(task='010'), dict(memory=False), dict(dialogue=False),
                                    dict(frame='d'*64), dict(history=0), dict(lease=False)])
def test_cross_episode_or_stale_context(change):
    row = fixture()
    row['calls']['ep'][1].update(change)
    with pytest.raises(ValueError, match='episode'):
        report.inspect_run(row)


def test_ungraded_trial_or_online_task_never_counts():
    row = fixture()
    row['results']['001']['diagnostic_reward'] = None
    with pytest.raises(ValueError, match='outcome'):
        report.inspect_run(row)
    with pytest.raises(ValueError, match='batch'):
        report.inspect_run(fixture('009'))


def test_mock_site_readiness_and_missing_image_review():
    page = dict(ready='complete', missingImages=1, chromeError=False, text=120)
    row = dict(fixture('018'), lane='offline', queue_services_removed=True, task='018', sites=['mailhub'],
               setup_profile=report.probe.batch.web.IMAGE_PROFILE, site_sessions_checked=True,
               preconditions={'018': {'pages': {'mailhub': page}}})
    assert report.inspect_run(row)['018']['review_signal']
    page['missingImages'] = 0
    assert not report.inspect_run(row)['018']['review_signal']
    page['text'] = 0
    with pytest.raises(ValueError, match='tabs'):
        report.inspect_run(row)


def role_fixture(task, role, deliveries):
    return dict(fixture(task), lane='offline', task=task, queue_services_removed=True,
                preconditions={task: {}}, setup_profile='strict',
                dedicated_role=dict(role=role, ready=True, model='fixture', sha256='e'*64),
                role_deliveries=deliveries, role_released=True, role_error=None, reply_validated=0)


def test_offline_role_is_required_even_when_not_called():
    row = role_fixture('003', 'judge', 0)
    assert report.inspect_run(row)['003']['role_deliveries'] == 0
    del row['dedicated_role']
    with pytest.raises(ValueError, match='role evidence'):
        report.inspect_run(row)
    with pytest.raises(ValueError, match='supplemental'):
        report.inspect_run(fixture('003'))


def test_offline_user_must_verify_dialogue_and_release():
    row = role_fixture('034', 'user', 1)
    with pytest.raises(ValueError, match='simulator'):
        report.inspect_run(row)
    row['dialogue_verified'] = True
    assert report.inspect_run(row)['034']['role'] == 'user'
    for change in (dict(role_deliveries=0), dict(role_deliveries=2), dict(role_error='timeout'),
                   dict(role_released=False), dict(dedicated_role=None)):
        with pytest.raises(ValueError, match='role evidence'):
            report.inspect_run({**row, **change})


def test_offline_judge_needs_usable_deliveries():
    row = role_fixture('087', 'judge', 1)
    with pytest.raises(ValueError, match='reply count'):
        report.inspect_run(row)
    row['reply_validated'] = 1
    assert report.inspect_run(row)['087']['role_deliveries'] == 1
    for change in (dict(role_deliveries=0, reply_validated=0), dict(reply_validated=True),
                   dict(role_deliveries=2), dict(setup_profile='offline-setup-v15')):
        with pytest.raises(ValueError):
            report.inspect_run({**row, **change})


def test_offline_web_judge_requires_both_site_and_role():
    row = role_fixture('077', 'judge', 6)
    row['guests']['077'].update(requested_gib=60, root_bytes=59*1024**3, disk_bytes=60*1024**3)
    page = dict(ready='complete', text=123, chromeError=False, missingImages=1)
    row.update(sites=['mailhub'], site_sessions_checked=True, setup_profile=report.probe.batch.web.IMAGE_PROFILE,
               preconditions={'077': {'pages': {'mailhub': page}}}, reply_validated=6)
    assert report.inspect_run(row)['077']['review_signal']
    for change in (dict(site_sessions_checked=False), dict(reply_validated=5), dict(role_released=False)):
        with pytest.raises(ValueError):
            report.inspect_run({**row, **change})


def test_role_reports_cannot_be_pooled_or_attached_to_other_tasks():
    row = fixture('001')
    with pytest.raises(ValueError, match='unexpected role'):
        report.inspect_run(dict(row, role_deliveries=0))
    row.update(plan={'001': 0.0, '034': 0.0}, entered=['001', '034'], slots=2, peak=2, trial_count=2,
               graded=2, final_stream_lengths=[0, 2], objects_checked=6, calls_seen=4)
    for key in ('guests', 'results'):
        row[key]['034'] = row[key]['001']
    with pytest.raises(ValueError, match='per task'):
        report.inspect_run(row)


def online_fixture(task='009'):
    net = report.network.net
    hosts = net.PUBLIC_TABS.get(task, ())
    return dict(fixture(task), scope='isolated-online-queue-integration-not-acceptance',
                lane='online', task=task, queue_services_removed=True, preconditions={task: {}},
                upstream='agent:8891', setup_profile=net.PROFILE, https_verified=True,
                proxy_gateway='172.17.0.1', public_tabs=dict.fromkeys(hosts, True),
                public_tab_status=dict.fromkeys(hosts, 'ready'))


def test_online_requires_explicit_separate_cohort(tmp_path):
    first = tmp_path / '009.json'
    first.write_text(json.dumps(online_fixture()))
    with pytest.raises(ValueError, match='batch'):
        report.reconcile([first])
    summary = report.reconcile([first], online=True)
    assert summary['upstream'] == 'agent:8891' and len(summary['not_probed']) == 25
    assert summary['rows']['009']['public_tab_status'] == {'taoyds.github.io': 'ready'}
    other = tmp_path / '014.json'
    other.write_text(json.dumps(dict(online_fixture('014'), upstream='GAP:8893')))
    with pytest.raises(ValueError, match='upstream'):
        report.reconcile([first, other], online=True)
    with pytest.raises(ValueError, match='batch'):
        report.inspect_run(online_fixture('001'), online=True)


@pytest.mark.parametrize('change', [dict(https_verified=False), dict(egress_denied=True), dict(lane='offline'),
                                    dict(guard_reason='challenge'), dict(proxy_gateway='127.0.0.1'),
                                    dict(upstream='unknown'), dict(queue_services_removed=False),
                                    dict(public_tabs={}), dict(public_tab_status={'taoyds.github.io': 'challenge'})])
def test_online_rejects_inconsistent_egress(change):
    with pytest.raises(ValueError):
        report.inspect_run({**online_fixture(), **change}, online=True)


def test_challenge_and_missing_canvas_are_not_graded():
    blocked = online_fixture('011')
    host, = blocked['public_tabs']
    blocked.update(public_tabs={host: False}, public_tab_status={host: 'challenge'})
    with pytest.raises(ValueError, match='public tab'):
        report.inspect_run(blocked, online=True)
    with pytest.raises(ValueError, match='canvas'):
        report.inspect_run(online_fixture('075'), online=True)


def test_online_role_service_not_equivalent_to_model_delivery():
    row = online_fixture('074')
    with pytest.raises(ValueError, match='role evidence'):
        report.inspect_run(row, online=True)
    row.update(dedicated_role=dict(role='judge', ready=True, model='fixture', sha256='e'*64),
               role_deliveries=0, role_released=True, role_error=None)
    assert report.inspect_run(row, online=True)['074']['role_deliveries'] == 0
    for change in (dict(role_error='timeout'), dict(role_released=False), dict(role_deliveries=False)):
        with pytest.raises(ValueError, match='role evidence'):
            report.inspect_run({**row, **change}, online=True)


def test_online_user_must_deliver_a_response():
    row = online_fixture('095')
    row.update(dedicated_role=dict(role='user', ready=True, model='fixture', sha256='e'*64),
               role_deliveries=1, role_released=True, role_error=None)
    assert report.inspect_run(row, online=True)['095']['role_deliveries'] == 1
    with pytest.raises(ValueError, match='role evidence'):
        report.inspect_run(dict(row, role_deliveries=0), online=True)


def test_online_requires_installation_and_private_site_evidence():
    adapted = online_fixture('033')
    adapted['guests']['033'].update(requested_gib=50, root_bytes=49*1024**3)
    with pytest.raises(ValueError, match='adapted setup'):
        report.inspect_run(adapted, online=True)
    row = online_fixture('039')
    with pytest.raises(ValueError, match='private sites'):
        report.inspect_run(row, online=True)
    page = dict(chromeError=False, text=100, ready='complete', localImages=2, missingImages=1, missingRemoteImages=1)
    row.update(setup_profile=report.network.net.SITE_IMAGES, site_sessions_checked=True, sites=['studio.streamview'],
               preconditions={'039': {'pages': {'studio.streamview': page}}})
    assert report.inspect_run(row, online=True)['039']['review_signal']


def test_media_required_for_installer():
    row = dict(fixture('061'), lane='offline', task='061', queue_services_removed=True, verified_inputs=['061'],
               setup_profile=report.probe.batch.compat.PROFILE,
               preconditions={'061': dict(window=True, application='gimp', darktable_cli=True)})
    row['guests']['061'].update(root_bytes=49*1024**3, requested_gib=50)
    with pytest.raises(ValueError, match='supplemental'):
        report.inspect_run(row)
    row['media_checked'] = ['061']
    assert report.inspect_run(row)['061']['application'] == 'darktable-cli+gimp'
