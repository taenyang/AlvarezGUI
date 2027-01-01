"""Validate evidence from concurrent, isolated Docker smoke probes, not acceptance."""
import argparse
import hashlib
import json
import math
from pathlib import Path

if __package__:
    from . import check_osworld_v21_docker as probe, osworld_v21_slots as slots
else:
    import check_osworld_v21_docker as probe
    import osworld_v21_slots as slots


def overlap(rows):
    if len(rows) < 2:
        raise ValueError('need at least two probes')
    for key in ('container_id', 'upper_hash', 'boot_hash'):
        values = {r[key] for r in rows}
        if len(values) != len(rows) or not all(values):
            raise ValueError(f'non-distinct {key}')
    for key in ('net', 'mnt', 'pid'):
        values = {r['namespaces'][key] for r in rows}
        if len(values) != len(rows) or not all(values):
            raise ValueError(f'non-distinct {key} namespace')
    start = max(r['started_ns'] for r in rows)
    end = min(r['destroy_started_ns'] for r in rows)
    if end <= start:
        raise ValueError('no common container interval')
    return (end - start) / 1e9


def stream_evidence(row):
    task = row['task']
    page = row['checks']['pages']['streamview']
    count = len(probe.batch.web.TASK_STREAMS[task])
    expected = {'localVideos': count, 'seekableVideos': count, 'verifiedRanges': 2 * count}
    if (row.get('setup_profile') != probe.batch.web.STREAM_PROFILE
            or any(type(page.get(k)) is not int or page[k] != n for k, n in expected.items())):
        raise ValueError('unverified StreamView ranges')
    summary = dict(videos=count, verified_ranges=2 * count)
    if task in ('015', '050', '056'):
        wanted = 2 if task == '050' else 1
        ready = page.get('readyPlayers')
        if (type(ready) is not int or not 0 <= ready <= wanted
                or page.get('playerReady') is not (ready == wanted)):
            raise ValueError('inconsistent StreamView player evidence')
        summary.update(expected_players=wanted, ready_players=ready)
        if task == '015':
            if page.get('playerRoute') not in ('home', 'watch', 'other'):
                raise ValueError('missing StreamView route')
            summary.update(route=page['playerRoute'], tutorial_card=page.get('tutorialCard'))
    return summary


def document_evidence(row, original, reference):
    """Distinguish the bytes the official 015 getter read from the later VM snapshot."""
    doc = row.get('graded_document')
    after = row.get('baseline_after')
    if (not isinstance(doc, dict) or doc.get('reference') != reference
            or row.get('baseline_before') != original or row.get('baseline_pregrade') != original
            or any(not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value)
                   for value in (doc.get('result'), after))):
        raise ValueError('unverified 015 document evidence')
    result = dict(grade_file_unchanged=after == original, graded_copy_matches=doc['result'] == after,
                  graded_copy_is_original=doc['result'] == original)
    if 'document_events' in row:
        events = row['document_events']
        sequence = [(call, phase) for call in ('execute', 'fetch', 'fetch') for phase in ('start', 'return')]
        if (not isinstance(events, list) or any(not isinstance(e, dict) for e in events)
                or [(e.get('call'), e.get('phase')) for e in events] != sequence
                or any(type(e.get('elapsed_ns')) is not int or e['elapsed_ns'] < 0 for e in events)
                or any(a['elapsed_ns'] >= b['elapsed_ns'] for a, b in zip(events, events[1:]))
                or events[3].get('digest') != doc['result'] or events[5].get('digest') != reference):
            raise ValueError('inconsistent 015 getter trace')
        result.update(getter_matches_cache=True,
                      command_return_to_fetch_ms=(events[2]['elapsed_ns'] - events[1]['elapsed_ns']) / 1e6,
                      fetch_duration_ms=(events[3]['elapsed_ns'] - events[2]['elapsed_ns']) / 1e6)
    return result


LOCAL_PAGES = {
    '002': {'8080'}, '022': {str(port) for port in range(8081, 8087)}, '024': {'3000'}, '029': {'8080'},
    '089': {'/reference_slide1.png', '/reference_slide2.png'},
}


def local_application(task, checks):
    pages = checks.get('pages', {})
    if set(pages) != LOCAL_PAGES[task]:
        raise ValueError('missing local application page')
    for page in pages.values():
        missing = page.get('missingImages')
        if type(missing) is not int or missing < 0:
            raise ValueError('invalid local image count')
        if task == '089':
            if missing or page.get('ready') != 'complete':
                raise ValueError('reference image not loaded')
            continue
        fields = ['text', 'controls']
        if task in ('024', '029'):
            fields.append('localScripts')
        if task == '002':
            fields.append('courses')
            if page.get('jquery') is not True or page.get('bootstrap') is not True:
                raise ValueError('missing planner libraries')
        if (page.get('chromeError') is not False or type(page.get('localImages')) is not int
                or page['localImages'] != 0 or any(type(page.get(k)) is not int or page[k] <= 0 for k in fields)):
            raise ValueError('unverified local application')
        if task == '029' and not {'missingRoles', 'missingSources', 'missingRemoteImages'} <= page.keys():
            raise ValueError('missing event image diagnostics')
    if task == '022' and any(type(checks.get(k)) is not int or checks[k] <= 0 for k in ('local_pdfs', 'website_pdfs')):
        raise ValueError('missing PDF documents')
    return {'002': 'course planner', '022': 'loan documents', '024': 'React', '029': 'event booking',
            '089': 'reference slides'}[task]


def application_evidence(row):
    task = row['task']
    checks = row.get('checks', {})
    if task in probe.INSTALL_MEDIA and row.get('readonly_media') is not True:
        raise ValueError('missing read-only installer evidence')
    if task == '064':
        if row.get('setup_profile') != probe.batch.libero.PROFILE or row.get('libero_setup_checked') is not True:
            raise ValueError('missing LIBERO setup')
        return 'LIBERO'
    if row.get('setup_profile') != probe.batch.compat.PROFILE:
        raise ValueError('unexpected installation profile')
    if task in LOCAL_PAGES:
        return local_application(task, checks)
    if task == '030':
        if not all(checks.get(k) is True for k in ('project_files', 'dependency_imports', 'code', 'writer')):
            raise ValueError('incomplete project or editor evidence')
        return 'VS Code + Writer'
    if checks.get('window') is not True:
        raise ValueError('missing verified application window')
    windows = {'047': 'hertreesfirstpuzzle', '093': 'impress', '094': 'solvespace'}
    if task in windows and checks.get('application') == windows[task]:
        return windows[task]
    if task == '107' and checks.get('kicad') == '10.0.6':
        return 'KiCad 10.0.6'
    if task == '061':
        if checks.get('application') != 'gimp' or checks.get('darktable_cli') is not True:
            raise ValueError('incomplete Darktable evidence')
        return 'darktable-cli+gimp'
    if task in probe.batch.compat.CAD_TASKS and checks.get('freecad_package') == '0.19.2+dfsg1-3ubuntu1':
        return 'FreeCAD 0.19.2'
    if task in probe.batch.compat.SLICER_TASKS and checks.get('slicer_archive') == '5.6.2':
        return 'Slicer 5.6.2'
    raise ValueError('unexpected application build')


def checklist_evidence(row, ref):
    # A grader-side rewrite is a review signal, not a reason to substitute a different copy.
    for key in ('baseline_before', 'baseline_pregrade', 'baseline_after', 'graded_checklist'):
        value = row.get(key)
        if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError('missing 029 checklist digest')
    if row['baseline_before'] != ref.get('checklist_digest'):
        raise ValueError('unexpected 029 checklist input')
    return dict(checklist_input_verified=True, wait_file_unchanged=row['baseline_before'] == row['baseline_pregrade'],
                grade_file_unchanged=row['baseline_pregrade'] == row['baseline_after'],
                graded_copy_matches=row['graded_checklist'] == row['baseline_after'])


def hosted_evidence(row):
    task = row['task']
    names = probe.batch.web.SITES[task]
    if row.get('setup_profile') != probe.HOSTED_PROFILES[task] or row.get('sites') != list(names):
        raise ValueError('unexpected hosted setup')
    expected = {}
    if task == '081':
        expected.update(compiler_pdf_verified=True)
    elif task == '082':
        expected.update(guest_aws_verified=True, readonly_media=True, aws_loopback_port=3000,
                        aws_outer_gateway=probe.hosted.NESTED_BRIDGE.split('/')[0])
    else:
        service, = probe.hosted.SITES.intersection(names)
        containers = probe.SERVICE_CONTAINERS[service]
        expected.update(hosted_service=service, services_before=containers, services_after=containers)
    keys = {'hosted_service', 'services_before', 'services_after', 'compiler_pdf_verified',
            'guest_aws_verified', 'readonly_media', 'aws_loopback_port', 'aws_outer_gateway'}
    if keys.intersection(row) != expected.keys() or any(
            type(row[k]) is not type(value) or row[k] != value for k, value in expected.items()):
        raise ValueError('missing or inconsistent hosted service evidence')
    return expected


def check(folder, task, *, input_only=False):
    row = json.loads((folder / ('input.json' if input_only else 'result.json')).read_bytes())
    judged = task in probe.JUDGE_TASKS
    calls = row['model_calls']
    if input_only:
        scope = probe.INPUT_SCOPE
        evidence = row.get('judge_input', {})
        if (not judged or (folder / 'result.json').exists() or row['stage'] != 'input_observed'
                or {'wait_score', 'done', 'judge_id', 'judge_valid', 'judge_delivered'} & row.keys()
                or evidence.get('text_present') is not True or type(evidence.get('decoded_images')) is not int
                or evidence['decoded_images'] != (0 if task == '035' else 2)
                or calls != {'generate_chat': 0, 'generate_text': 1}
                or row.get('setup_profile') != (probe.batch.web.IMAGE_PROFILE if task in probe.batch.judge.WEB_TASKS else 'strict')):
            raise ValueError('unexpected judge input evidence')
    else:
        scope = probe.JUDGE_SCOPE if judged else 'private-docker-wait-only'
        if ('judge_input' in row or row.get('done') is not True or row['stage'] not in ('complete', 'review')
                or row['stage'] != probe.batch.verdict(row) or type(row['wait_score']) not in (float, int)
                or not 0 <= row['wait_score'] <= 1):
            raise ValueError('invalid WAIT result')
        if judged:
            if row.get('setup_profile') != probe.judge_profile(task) or not probe.batch.judge.verified(row):
                raise ValueError('incomplete live judge evidence')
        elif calls != {'generate_chat': 0, 'generate_text': 0} or {'judge_id', 'judge_valid', 'judge_delivered'} & row.keys():
            raise ValueError('unexpected judge calls')
    if (row.get('scope') != scope or row.get('model', True) is not None or row.get('lane', 'offline') != 'offline'
            or row['release'] != probe.v21.COMMIT or row['task'] != task or row['image_id'] != probe.IMAGE_ID
            or row.get('error') or row.get('exception') or any(type(n) is not int for n in calls.values())
            or any(row.get(k) is not True for k in ('container_verified', 'docker_empty', 'scratch_removed'))
            or row['resolution'] != [1920, 1080] or row['port_base'] != 26400
            or hashlib.sha256((folder / 'initial.png').read_bytes()).hexdigest() != row['screen_hash']):
        raise ValueError(f'incomplete evidence for {task}')
    check_storage(row, task)
    if task in probe.APP_TASKS:
        application_evidence(row)
    if task == '069' and (row.get('phase_probe') != dict(phase_count=4, graded_phases=1, steps=1,
                                                        first_gate=.35, stopped_at_gate=True)
                          or row['wait_score'] >= .35):
        raise ValueError('missing or inconsistent first-phase evidence')
    if row.get('setup_profile') == probe.CLAIM_READY or 'chrome_ready_ms' in row:
        if (task != '005' or row.get('setup_profile') != probe.CLAIM_READY
                or type(row.get('chrome_ready_ms')) is not int or row['chrome_ready_ms'] < 0):
            raise ValueError('incomplete Chrome readiness evidence')
    if judged and task not in probe.batch.judge.WEB_TASKS and (row.get('sites') or row.get('checks', {}).get('pages')):
        raise ValueError('unexpected judge sites')
    if task in probe.WEB_TASKS or task in probe.HOSTED_PROFILES or task in probe.batch.judge.WEB_TASKS:
        pages = row['checks']['pages']
        if judged and (row.get('sites') != list(probe.batch.web.SITES[task]) or any(
                type(p.get('missingImages')) is not int or p['missingImages'] < 0
                or not {'missingRoles', 'missingSources', 'missingRemoteImages'} <= p.keys() for p in pages.values())):
            raise ValueError('missing judge website evidence')
        expected_tabs = set(probe.batch.web.SITES[task]) - {'interfacinglinux'}
        if task in probe.HOSTED_PROFILES:
            hosted_evidence(row)
            if task == '082':
                expected_tabs.add('awsconsole')
            if any((p.get('localImages') != 0 and site != 'teamchat')
                   or not {'missingSources', 'missingRoles', 'missingRemoteImages'} <= p.keys()
                   for site, p in pages.items()):
                raise ValueError('incomplete hosted image evidence')
        if 'visaapplication' in expected_tabs:
            expected_tabs.add('guide')
        if task in probe.batch.web.TASK_STREAMS:
            stream_evidence(row)
        if (row.get('site_sessions_checked') is not True or set(pages) != expected_tabs
                or any(p['chromeError'] is not False or type(p['text']) is not int or p['text'] <= 0
                       or type(p.get('localImages')) is not int or p['localImages'] < 0
                       or (task in probe.PLAIN_SITES and p['localImages'] != 0) for p in pages.values())):
            raise ValueError('incomplete website evidence')
    return row


def check_storage(row, task):
    size = probe.REQUESTED_GIB.get(task)
    if (row['requested_gib'] != size or row['disk_bytes'] != max(size or 0, 50) * 1024**3
            or not 0 < row['root_bytes'] <= row['disk_bytes']
            or ((size or task == '093') and row['root_bytes'] < .95 * (size or 50) * 1024**3)):
        raise ValueError('inconsistent guest storage')


def validate_site_checks(row, expected, samples):
    counts = {name: (len(required), len(required) + len(timed))
              for name, (required, timed) in expected.items()}
    checks = row.get('site_checks')
    pages = row.get('checks', {}).get('pages', {})
    if (row.get('sites') != list(probe.batch.web.SITES[row['task']])
            or row.get('setup_profile') != probe.batch.web.IMAGE_PROFILE or pages.keys() != counts.keys()
            or not isinstance(checks, list) or len(checks) != samples
            or any(not isinstance(sample, dict) or sample.keys() != counts.keys()
                   or any(type(n) is not int or not counts[k][0] <= n <= counts[k][1] for k, n in sample.items())
                   for sample in checks)
            or any(p.get('chromeError') is not False or not p.get('text') for p in pages.values())):
        raise ValueError('incomplete shared site checks')


def shared_rows(directory, *, web=False, recovery=False):
    if web and recovery:
        raise ValueError('incompatible shared modes')
    data = json.loads((directory / 'result.json').read_bytes())
    first, replacement = (slots.WEB_FIRST, slots.WEB_REPLACE) if web else (slots.FIRST, slots.REPLACE)
    scope = slots.RECOVERY_SCOPE if recovery else slots.WEB_SCOPE if web else 'private-docker-shared-slots'
    survivors = first[1:]
    checks = [first, survivors, (*survivors, replacement), survivors, survivors[1:], ()]
    if (data.get('scope') != scope or data.get('stage') != 'complete'
            or data.get('model', True) is not None or data.get('error') or data['image_id'] != probe.IMAGE_ID
            or data['release'] != probe.v21.COMMIT or data['model_calls'] != {'generate_chat': 0, 'generate_text': 0}
            or any(data.get(k) is not True for k in ('docker_empty', 'scratch_removed', 'port_reused'))
            or data.get('live_checks') != [list(group) for group in checks]
            or set(data['slots']) != {*first, replacement}):
        raise ValueError('incomplete shared-slot evidence')
    rows = data['slots']
    if web:
        if (data.get('site_sessions_checked') is not True or data.get('setup_profile') != probe.batch.web.IMAGE_PROFILE
                or data.get('sites') != list(probe.batch.web.SITES['038'])):
            raise ValueError('unexpected shared website configuration')
        assets = directory.parent / 'release/cache/osworld_v2_assets'
        expected = slots.expected_records(assets)
        for task, row in rows.items():
            validate_site_checks(row, expected[task], sum(task in group for group in checks))
    slots.verify_distinct(list(rows.values()))
    for group in (checks[0], checks[2]):
        slots.verify_ports([rows[t] for t in group])
    for task, row in rows.items():
        if recovery and task == first[0]:
            if (row.get('stage') != 'interrupted' or {'wait_score', 'wait_started_ns', 'done'} & row.keys()
                    or not 0 < row['ready_ns'] < row['interrupted_ns'] < row['loss_detected_ns'] < row['destroyed_ns']):
                raise ValueError('invalid interruption evidence')
        elif (row['stage'] != probe.batch.verdict(row) or row['done'] is not True
              or type(row['wait_score']) not in (float, int) or not 0 <= row['wait_score'] <= 1
              or not 0 < row['ready_ns'] < row['wait_started_ns'] < row['destroyed_ns']):
            raise ValueError(f'incomplete WAIT evidence for {task}')
        if (row['task'] != task or row.get('error') or row['resolution'] != [1920, 1080]
                or len(row['live_frames']) != sum(task in group for group in checks)
                or any(not isinstance(h, str) or len(h) != 64 for h in row['live_frames'])
                or hashlib.sha256((directory / task / 'initial.png').read_bytes()).hexdigest() != row['screen_hash']):
            raise ValueError(f'incomplete shared-slot evidence for {task}')
        check_storage(row, task)
    sequence = [first[0], replacement, *survivors]
    if (rows[first[0]]['port_base'] != rows[replacement]['port_base']
            or max(rows[t]['ready_ns'] for t in first) >= rows[first[0]]['interrupted_ns' if recovery else 'wait_started_ns']
            or rows[replacement]['ready_ns'] <= rows[first[0]]['destroyed_ns']
            or any(rows[a]['destroyed_ns'] >= rows[b]['wait_started_ns'] for a, b in zip(sequence, sequence[1:]))):
        raise ValueError('invalid slot rotation')
    return rows


def judge_inputs(directory):
    """Full five-task input boundary audit. No WAIT scores or KVM comparisons."""
    rows = []
    for task in probe.JUDGE_TASKS:
        folder = directory / task
        log = (folder / 'probe.log').read_text(errors='replace')
        if 'Setup command transport failed' in log or 'Failed to launch application. Status code:' in log:
            raise ValueError('failed setup transport')
        rows.append(check(folder, task, input_only=True))
    return dict(scope=probe.INPUT_SCOPE, release=probe.v21.COMMIT, overlap_seconds=overlap(rows), results={
        row['task']: dict(**row['judge_input'], profile=row['setup_profile'],
                          disk_gib=row['disk_bytes'] // 2**30, root_gib=round(row['root_bytes'] / 2**30, 3),
                          missing_images=sum(p['missingImages'] for p in row.get('checks', {}).get('pages', {}).values()))
        for row in rows})


def compare(directory, tasks=None, *, web=False, recovery=False):
    inventory = json.loads((directory.parent / 'inventory/report.json').read_bytes())
    if inventory['summary']['release'] != probe.v21.COMMIT or inventory['summary']['scope'] != 'local-kvm-wait-only':
        raise ValueError('unexpected KVM ledger')
    if tasks is None:
        cohort = shared_rows(directory, web=web, recovery=recovery)
        rows = list(cohort.values())
        replacement = slots.WEB_REPLACE if web else slots.REPLACE
        report = dict(scope='private-docker-web-rotation-only' if web else 'private-docker-rotation-only',
                      release=probe.v21.COMMIT, results={}, reused_port=cohort[replacement]['port_base'],
                      live_counts=[3, 2, 3, 2, 1, 0])
        if recovery:
            report.update(scope='private-docker-recovery-only', interrupted_task=slots.FIRST[0])
    else:
        if len(set(tasks)) != len(tasks) or not set(tasks) <= set(probe.TASKS):
            raise ValueError('expected distinct supported tasks')
        rows = [check(directory / task, task) for task in tasks]
        report = dict(scope='private-docker-overlap-only', release=probe.v21.COMMIT,
                      overlap_seconds=overlap(rows), results={})
    for row in rows:
        task = row['task']
        if recovery and task == slots.FIRST[0]:
            report['results'][task] = dict(stage='interrupted', wait_score=None, loss_detected=True)
            continue
        ref = inventory['rows'][task]['latest']
        if ref['status'] not in ('review', 'wait_zero') or ref.get('wait_score') is None:
            raise ValueError('missing KVM comparison')
        item = dict(stage=row['stage'], wait_score=row['wait_score'], kvm_source=ref['source'],
                    same_wait=math.isclose(row['wait_score'], ref['wait_score'], abs_tol=1e-9),
                    root_bytes=row['root_bytes'], disk_bytes=row['disk_bytes'])
        if task in probe.APP_TASKS:
            item.update(application=application_evidence(row), setup_profile=row['setup_profile'],
                        kvm_setup_profile=ref['profile'])
        if task == '029':
            item.update(checklist_evidence(row, inventory['rows'][task]))
        if task in probe.batch.effects.TARGETS:
            effect = probe.batch.effects.summarize(task, row['grade_trace'])
            item.update(effect, grade_copy_check=row['grade_copy_check'])
            item['same_grade_observations'] = all(item[k] == ref.get(k) for k in (*effect, 'grade_copy_check'))
        if task == '015':
            assets = directory.parent / 'release/cache/osworld_v2_assets/task_015'
            name = 'Young’s_Modulus_Experimental_Report.docx'
            item['document'] = document_evidence(row, hashlib.sha256((assets / name).read_bytes()).hexdigest(),
                                                 hashlib.sha256((assets / ('gt_' + name)).read_bytes()).hexdigest())
            item['same_graded_copy_match'] = item['document']['graded_copy_matches'] == ref.get('graded_copy_matches')
        if task == '076':
            source = directory.parent / 'release/cache/osworld_v2_assets/task_076/Rainforest_Monitoring.pptx'
            item['original_unchanged'] = row['baseline_before'] == row['baseline_after'] == hashlib.sha256(source.read_bytes()).hexdigest()
        if task in probe.batch.web.TASK_STREAMS:
            media = item['media'] = stream_evidence(row)
            item['same_media_observations'] = (
                media['videos'] == ref.get('local_videos') == ref.get('seekable_videos')
                and ('ready_players' not in media or
                     (media['ready_players'] == media['expected_players']) is ref.get('player_ready'))
                and (task != '015' or (media['route'] == ref.get('player_route')
                                      and media['tutorial_card'] == ref.get('tutorial_card'))))
        if task in probe.HOSTED_PROFILES:
            item.update(hosted_evidence(row), setup_profile=row['setup_profile'], kvm_setup_profile=ref['profile'])
        if web or task in probe.WEB_TASKS or task in probe.HOSTED_PROFILES:
            item['sites'] = {k: {'missing': p['missingImages'], 'mirrored': p['localImages']}
                             for k, p in row['checks']['pages'].items()}
        if web:
            item['projection_samples'] = len(row['site_checks'])
            item['matched_records'] = row['site_checks'][0]
        report['results'][task] = item
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--tasks', nargs='+', choices=probe.TASKS)
    mode.add_argument('--judge-inputs', action='store_true', help='Check five parallel input-only probes without scores')
    mode.add_argument('--shared-slots', action='store_true')
    mode.add_argument('--shared-web', action='store_true')
    mode.add_argument('--recovery', action='store_true')
    args = parser.parse_args()
    directory = args.directory.resolve()
    report = judge_inputs(directory) if args.judge_inputs else compare(
        directory, args.tasks, web=args.shared_web, recovery=args.recovery)
    print(json.dumps(report, indent=2, allow_nan=False))
