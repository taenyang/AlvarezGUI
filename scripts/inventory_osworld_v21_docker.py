"""Offline Docker WAIT evidence, independent of the KVM ledger and worker acceptance."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re

if __package__:
    from . import report_osworld_v21_docker as docker, report_osworld_v2 as kvm
else:
    import report_osworld_v21_docker as docker
    import report_osworld_v2 as kvm

probe = docker.probe
SHARED = {'private-docker-shared-slots': {}, docker.slots.WEB_SCOPE: {'web': True},
          docker.slots.RECOVERY_SCOPE: {'recovery': True}}
VALID = {'wait_zero', 'review'}


def group(uid):
    if uid in probe.batch.judge.TASKS:
        return 'judge'
    if uid in probe.HOSTED_PROFILES:
        return 'hosted'
    if uid in probe.batch.web.SITES:
        return 'website'
    if uid in probe.batch.compat.COMMANDS or uid == '064':
        return 'offline_setup'
    return 'desktop'


def offline_ids():
    return sorted(image.removeprefix(probe.v21.PREFIX) for image in probe.v21.LANES['offline'])


def measured(base, folder, row, group_row, ref):
    uid = row['task']
    profile = row.get('setup_profile', 'strict')
    judged = uid in probe.JUDGE_TASKS
    if (row.get('lane', 'offline') != 'offline'
            or (not judged and uid not in probe.TASKS and uid not in docker.slots.WEB_FILES)):
        raise ValueError('invalid offline task')
    expected = probe.HOSTED_PROFILES.get(uid, 'strict')
    if judged:
        expected = probe.judge_profile(uid)
        if group_row['scope'] != probe.JUDGE_SCOPE or not probe.batch.judge.verified(row):
            raise ValueError('invalid judge delivery')
    elif uid in probe.APP_TASKS:
        expected = probe.batch.libero.PROFILE if uid == '064' else probe.batch.compat.PROFILE
    elif uid in probe.batch.web.TASK_STREAMS:
        expected = probe.batch.web.STREAM_PROFILE
    elif uid in probe.PLAIN_SITES:
        expected = probe.batch.web.PROFILE
    elif uid == '005' and 'chrome_ready_ms' in row:
        expected = probe.CLAIM_READY
    elif uid in probe.IMAGE_SITES:
        expected = probe.batch.web.IMAGE_PROFILE
    if profile != expected:
        raise ValueError('invalid offline profile')
    calls = group_row['model_calls']
    if not judged and (set(calls) != {'generate_chat', 'generate_text'} or any(type(n) is not int or n for n in calls.values())):
        raise ValueError('unexpected model calls')
    if uid in probe.batch.MEDIA_INPUTS:
        app, files = probe.batch.MEDIA_INPUTS[uid]
        checks = row.get('checks', {})
        if (checks.get('application') != app or checks.get('input_files') != len(files)
                or checks.get('executable') is not True or (app != 'reaper' and checks.get('window') is not True)):
            raise ValueError('missing media setup checks')
    if uid in probe.batch.effects.TARGETS and not {'grade_trace', 'grade_copy_check'} <= row.keys():
        raise ValueError('missing grading observations')
    if uid in probe.batch.BASELINE_FILES and not {'baseline_before', 'baseline_after'} <= row.keys():
        raise ValueError('missing file observations')
    if uid in probe.batch.effects.INPUTS:
        digest = ref.get('grade_input_digest')
        if not digest or row['grade_trace']['before'] != digest:
            raise ValueError('unverified initial presentation')
    item = kvm.evidence(str(folder.relative_to(base)), dict(row, model_calls=calls), profile, folder / 'initial.png')
    if item['status'] not in VALID or item.get('wait_score') is None:
        raise ValueError('invalid WAIT evidence')
    if uid in probe.batch.web.TASK_STREAMS:
        item.update(docker.stream_evidence(row))
    if uid in probe.APP_TASKS:
        item['application'] = docker.application_evidence(row)
        if uid in probe.INSTALL_MEDIA:
            item['readonly_media'] = row['readonly_media']
        if uid == '022':
            item.update({key: row['checks'][key] for key in ('local_pdfs', 'website_pdfs')})
        if uid == '002':
            item['courses'] = row['checks']['pages']['8080']['courses']
        if uid == '029':
            item.update(docker.checklist_evidence(row, ref))
    if uid == '015':
        assets = base / 'release/cache/osworld_v2_assets/task_015'
        name = 'Young’s_Modulus_Experimental_Report.docx'
        item.update(docker.document_evidence(row, hashlib.sha256((assets / name).read_bytes()).hexdigest(),
                                             hashlib.sha256((assets / ('gt_' + name)).read_bytes()).hexdigest()))
    if uid in probe.batch.MEDIA_INPUTS:
        item.update(application=checks['application'], input_files=checks['input_files'], window=checks.get('window'))
    if uid == '069':
        item['phase_probe'] = row['phase_probe']
    if profile == probe.CLAIM_READY:
        item['chrome_ready_ms'] = row['chrome_ready_ms']
    if uid in probe.HOSTED_PROFILES:
        item.update(docker.hosted_evidence(row))
    if (uid in probe.WEB_TASKS or uid in probe.HOSTED_PROFILES or uid in docker.LOCAL_PAGES
            or uid in probe.batch.judge.WEB_TASKS):
        pages = row['checks']['pages']
        item['checked_pages'] = len(pages)
        if uid != '089':  # Local PNG tabs only record whether the reference loaded.
            item['site_images'] = {name: dict(missing=p['missingImages'], mirrored=p['localImages'])
                                   for name, p in pages.items()}
    if uid in probe.batch.effects.INPUTS:
        item['grade_input_verified'] = True
    item['docker_stage'] = row['stage']
    item['disk_gib'] = row['disk_bytes'] // 2**30
    item['root_gib'] = round(row['root_bytes'] / 2**30, 3)
    return item


def collect(base, refs):
    # Do not recurse into live Docker roots, cache directories or arbitrary task files.
    paths = sorted([*base.glob('docker-*/result.json'), *base.glob('docker-*/*/result.json')])
    events = defaultdict(list)
    rejected = []
    for path in paths:
        folder = path.parent
        source = str(folder.relative_to(base))
        if folder.parent != base and (folder.parent / 'result.json').exists():
            continue
        raw = {}
        stamp = path.stat().st_mtime_ns
        try:
            raw = json.loads(path.read_bytes())
            if not isinstance(raw, dict):
                raise ValueError('not a record')
            scope = raw.get('scope')
            if (raw.get('release') != probe.v21.COMMIT or raw.get('model', True) is not None
                    or raw.get('scratch_removed') is not True or not (folder / 'probe.log').is_file()):
                raise ValueError('unsealed or incompatible record')
            if scope in ('private-docker-wait-only', probe.JUDGE_SCOPE):
                uid = raw['task']
                if (uid not in refs or (folder.name.isdigit() and folder.name != uid)
                        or (scope == probe.JUDGE_SCOPE) != (uid in probe.JUDGE_TASKS)):
                    raise ValueError('wrong task or lane')
                if raw.get('error'):
                    if 'wait_score' in raw:
                        raise ValueError('failure with a score')
                    events[uid].append((stamp, dict(source=source, status='error', profile=raw.get('setup_profile'),
                                        stage=raw['stage'], reason=raw['error'], scope=scope, wait_score=None)))
                    continue
                # Two first-generation probes predate storage evidence. Never
                # recover a score by guessing the missing port or disk size.
                if 'disk_bytes' not in raw and source in ('docker-smoke-B', 'docker-parallel-A/076'):
                    rejected.append(dict(source=source, reason='legacy_no_storage'))
                    continue
                rows = {uid: docker.check(folder, uid)}
            elif scope in SHARED:
                if raw.get('error'):
                    rejected.append(dict(source=source, reason='shared_failure', stage=raw['stage']))
                    continue
                rows = docker.shared_rows(folder, **SHARED[scope])
            else:
                raise ValueError('unknown probe type')
            text = (folder / 'probe.log').read_text(errors='replace')
            if 'Setup command transport failed' in text or 'Failed to launch application. Status code:' in text:
                raise ValueError('failed setup transport')
            pending = []
            for uid, row in rows.items():
                if uid not in refs:
                    raise ValueError('unexpected task')
                location = folder / uid if scope in SHARED else folder
                if row['stage'] == 'interrupted':
                    item = dict(status='interrupted', source=str(location.relative_to(base)), wait_score=None)
                else:
                    item = measured(base, location, row, raw, refs[uid])
                    if re.search(r'Opening [^\n]+ exceeds time limit', text):
                        # A shared log cannot attribute a timeout to one slot.
                        reason = 'shared_page_open_timeout' if scope in SHARED else 'page_open_timeout'
                        item.update(status='review', reason=';'.join(filter(None, (item.get('reason'), reason))))
                    if item['status'] == 'review':
                        item['review_category'] = kvm.review_category(item)
                item['scope'] = scope
                pending.append((uid, item))
            for uid, item in pending:
                events[uid].append((stamp, item))
        except (ValueError, KeyError, TypeError, AttributeError, OSError, RuntimeError) as exc:
            rejected.append(dict(source=source, reason='invalid_evidence', error=type(exc).__name__))
            # Never silently fall back to an older success after newer evidence fails validation.
            uid = folder.name if folder.name.isdigit() else raw.get('task') if isinstance(raw, dict) else None
            if isinstance(uid, str) and uid in refs:
                events[uid].append((stamp, dict(source=source, status='invalid_evidence', wait_score=None)))
    return events, rejected


def build(base):
    inventory = json.loads((base / 'inventory/report.json').read_bytes())
    if (inventory['summary'].get('scope') != 'local-kvm-wait-only'
            or inventory['summary'].get('release') != probe.v21.COMMIT):
        raise ValueError('wrong KVM baseline')
    refs = {uid: inventory['rows'][uid] for uid in offline_ids()}
    if any(ref['lane'] != 'offline' for ref in refs.values()):
        raise ValueError('inconsistent reference lane')
    events, rejected = collect(base, refs)
    rows = {}
    for uid, ref in refs.items():
        attempts = [item for _, item in sorted(events[uid], key=lambda pair: (pair[0], pair[1]['source']))]
        # A deliberate interruption is a recovery experiment, not a WAIT attempt.
        latest = next((item for item in reversed(attempts) if item['status'] != 'interrupted'), None)
        if latest is None:
            latest = dict(status='needs_judge' if group(uid) == 'judge' else 'not_probed', wait_score=None)
        prior = ref['latest']
        record = dict(group=group(uid), attempts=attempts, latest=latest, kvm_source=prior.get('source'),
                      kvm_status=prior['status'], kvm_profile=prior.get('profile'), kvm_wait=prior.get('wait_score'))
        comparable_judge = uid not in probe.JUDGE_TASKS or (
            latest.get('judge_id') and latest['judge_id'] == prior.get('judge_id'))
        if comparable_judge and latest['status'] in VALID and prior['status'] in VALID and prior.get('wait_score') is not None:
            record.update(same_wait=math.isclose(latest['wait_score'], prior['wait_score'], abs_tol=1e-9),
                          same_profile=latest['profile'] == prior.get('profile'), same_status=latest['status'] == prior['status'])
            if 'missing_images' in latest and 'missing_images' in prior:
                record.update(kvm_missing_images=prior['missing_images'],
                              same_missing_images=prior['missing_images'] == latest['missing_images'])
            if 'missing_roles' in latest and 'missing_roles' in prior:
                record['same_missing_roles'] = prior['missing_roles'] == latest['missing_roles']
            if 'missing_sources' in latest and 'missing_sources' in prior:
                record['same_missing_sources'] = prior['missing_sources'] == latest['missing_sources']
        rows[uid] = record
    statuses = Counter(r['latest']['status'] for r in rows.values())
    summary = dict(scope='private-docker-offline-wait-only', release=probe.v21.COMMIT, tasks=len(rows),
                   measured=sum(statuses[k] for k in VALID), latest_status=dict(statuses),
                   attempts=dict(Counter(t['status'] for r in rows.values() for t in r['attempts'])),
                   comparable=sum('same_wait' in r for r in rows.values()),
                   equal_wait=sum(r.get('same_wait') is True for r in rows.values()),
                   remaining=dict(Counter(r['group'] for r in rows.values() if r['latest']['status'] not in VALID)),
                   rejected_roots=len(rejected))
    return dict(summary=summary, rows=rows, rejected=rejected)


def publish(base, report):
    out = base / 'docker-inventory'
    out.mkdir(mode=0o700, exist_ok=True)
    fields = ('task group status stage reason wait_score profile scope attempts source disk_gib root_gib '
              'judge_id generate_text judge_valid judge_delivered generate_chat '
              'application readonly_media libero_setup_checked courses local_pdfs website_pdfs '
              'hosted_service compiler_pdf_verified guest_aws_verified aws_loopback_port aws_outer_gateway '
              'grade_effect grade_cache grade_copy_check baseline_file graded_copy_matches missing_images '
              'checklist_input_verified wait_file_unchanged grade_file_unchanged '
              'checked_pages chrome_ready_ms mirrored_images missing_remote_images missing_sources missing_roles hidden_broken_logo '
              'review_category kvm_source kvm_status kvm_wait kvm_profile same_wait same_status same_profile '
              'kvm_missing_images same_missing_images same_missing_sources same_missing_roles').split()
    buf = io.StringIO(newline='')
    writer = csv.DictWriter(buf, fields, extrasaction='ignore')
    writer.writeheader()
    for uid, row in report['rows'].items():
        writer.writerow({**row, **row['latest'], 'task': uid, 'attempts': len(row['attempts'])})
    for name, text in [('tasks.csv', buf.getvalue()), ('report.json', json.dumps(report, indent=2, allow_nan=False))]:
        temp = out / (name + '.tmp')
        temp.write_text(text, encoding='utf-8')
        temp.replace(out / name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    report = build(args.base)
    publish(args.base, report)
    print(json.dumps(report['summary'], indent=2))
    raise SystemExit(int(any(item['reason'] == 'invalid_evidence' for item in report['rejected'])))
