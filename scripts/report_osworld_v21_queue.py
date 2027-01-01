"""Reconcile isolated two-action V7 Worker probes. Never issue acceptance or scores."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path

if __package__:
    from . import report_osworld_v21_docker as docker, report_osworld_v21_online as network
else:
    import report_osworld_v21_docker as docker
    import report_osworld_v21_online as network

probe = docker.probe
OFFLINE = {image.removeprefix(probe.v21.PREFIX) for image in probe.v21.LANES['offline']}
DIGEST = re.compile('[a-f0-9]{64}')
# Roles required by the pinned tasks, even if a particular submission
# terminates before its grader reaches the model-dependent branch.
ONLINE_ROLES = {'041': 'judge', '074': 'judge', '075': 'judge', '078': 'judge', '095': 'user'}
OFFLINE_ROLES = {
    **dict.fromkeys(('007', '024', '026', '034', '098'), 'user'),
    **dict.fromkeys(('003', '008', '019', '025', '031', '035', '070', '077', '079',
                     '081', '082', '087', '089', '090', '092', '093'), 'judge'),
}


def role_evidence(row, task, *, online):
    expected = (ONLINE_ROLES if online else OFFLINE_ROLES).get(task)
    if not expected:
        if {'dedicated_role', 'role_deliveries', 'role_released', 'role_error', 'dialogue_verified', 'reply_validated'} & row.keys():
            raise ValueError('unexpected role evidence')
        return {}
    role = row.get('dedicated_role', {})
    deliveries = row.get('role_deliveries')
    if (not isinstance(role, dict) or role.get('role') != expected or role.get('ready') is not True
            or not isinstance(role.get('model'), str) or not role['model'].strip()
            or not isinstance(role.get('sha256'), str) or not DIGEST.fullmatch(role['sha256'])
            or row.get('role_released') is not True or row.get('role_error', 'missing') is not None
            or type(deliveries) is not int or deliveries < 0 or (expected == 'user' and deliveries != 1)):
        raise ValueError('incomplete dedicated role evidence')
    if not online:
        if expected == 'user' and row.get('dialogue_verified') is not True:
            raise ValueError('unverified simulator response')
        validated = row.get('reply_validated')
        if type(validated) is not int or validated != (deliveries if task in probe.batch.judge.TASKS else 0):
            raise ValueError('inconsistent validated reply count')
        if task in probe.batch.judge.TASKS and not deliveries:
            raise ValueError('missing required judge delivery')
    return dict(role=expected, role_deliveries=deliveries, role_model=role['model'])


def preconditions(row, task):
    if task in probe.DESKTOP_TASKS or task in probe.batch.judge.TASKS - probe.batch.judge.WEB_TASKS:
        if task in OFFLINE_ROLES:
            if (row.get('setup_profile') != 'strict' or row['preconditions'][task] != {}
                    or 'sites' in row or 'verified_inputs' in row):
                raise ValueError('unexpected strict role setup override')
        elif any(key in row for key in ('setup_profile', 'sites', 'preconditions', 'media_checked')):
            raise ValueError('unexpected strict setup override')
        return {'profile': 'strict'}
    checks = row['preconditions'][task]
    profile = row['setup_profile']
    evidence = dict(row, task=task, checks=checks)
    result = {'profile': profile}
    if task in probe.APP_TASKS:
        if set(row['verified_inputs']) != set(row['plan']) or 'sites' in row:
            raise ValueError('unexpected application inputs')
        evidence['readonly_media'] = task in row.get('media_checked', [])
        result['application'] = docker.application_evidence(evidence)
    else:
        web = probe.batch.web
        if task in probe.HOSTED_PROFILES:
            if task == '082':
                evidence['readonly_media'] = task in row.get('media_checked', [])
            docker.hosted_evidence(evidence)
        elif task in web.TASK_STREAMS:
            result['stream'] = docker.stream_evidence(evidence)
        elif task == '005':
            if profile != probe.CLAIM_READY or type(row.get('chrome_ready_ms')) is not int or row['chrome_ready_ms'] < 0:
                raise ValueError('missing Chrome readiness')
        elif profile != (web.IMAGE_PROFILE if task in probe.IMAGE_SITES or task in probe.batch.judge.WEB_TASKS else web.PROFILE):
            raise ValueError('unexpected website setup')
        names = web.SITES[task]
        expected = set(names) - {'interfacinglinux'}
        if 'visaapplication' in names:
            expected.add('guide')
        if task == '082':
            expected.add('awsconsole')
        if (row['sites'] != list(names) or row.get('site_sessions_checked') is not True
                or set(checks['pages']) != expected or any(page.get('chromeError') is not False
                    or type(page.get('text')) is not int or page['text'] <= 0 for page in checks['pages'].values())):
            raise ValueError('unverified website tabs')
    pages = checks.get('pages', {})
    if pages:
        if any(type(p.get('missingImages')) is not int or p['missingImages'] < 0 for p in pages.values()):
            raise ValueError('missing image counters')
        result['missing_images'] = sum(p['missingImages'] for p in pages.values())
        result['unfinished_pages'] = sum(p.get('ready') != 'complete' for p in pages.values())
        result['player_not_ready'] = any(p.get('playerReady') is False for p in pages.values())
    return result


def online_preconditions(row, task):
    if (row.get('task') != task or row.get('lane') != 'online' or row.get('queue_services_removed') is not True
            or row.get('upstream') not in ('agent:8891', 'GAP:8893') or set(row['preconditions']) != {task}
            or {'guard_reason', 'environment_failure', 'error', 'exception', 'wait_score'} & row.keys()):
        raise ValueError('invalid online queue evidence')
    checks = row['preconditions'][task]
    item = network.network_evidence(dict(row, checks=checks), task)
    if not all(row.get('public_tabs', {}).values()):
        raise ValueError('public tab not ready')
    if task == '075' and row.get('public_render', {}).get('www.figma.com', {}).get('canvas') is not True:
        raise ValueError('missing design canvas')
    item['unfinished_pages'] = sum(p.get('ready') != 'complete' for p in checks.get('pages', {}).values())
    return item


def inspect_run(row, *, online=False):
    """Reject incomplete batches, including totals that hide swapped or repeated episodes."""
    plan = row['plan']
    tasks = set(plan)
    n = len(tasks)
    flags = ('no_default_route', 'foreign_rejected', 'coverage_guard', 'private_stream',
             'acked', 'slot_released', 'docker_empty', 'scratch_removed')
    if online:
        valid_batch = n == 1 and tasks <= set(probe.ONLINE_TASKS) and row.get('scope') == 'isolated-online-queue-integration-not-acceptance'
    else:
        valid_batch = (n > 0 and tasks <= OFFLINE and row.get('lane', 'offline') == 'offline'
                       and row.get('scope') == 'isolated-queue-integration-not-acceptance')
    if (not valid_batch
            or row.get('policy') != 'deterministic-protocol-fixture' or row['release'] != probe.v21.COMMIT
            or row['stage'] != 'complete' or row['exit'] != 0 or row['leases'] != 0 or row['formal_mean'] is not None
            or row['fixture_error'] is not None or any(row.get(key) is not True for key in flags)
            or row['final_stream_lengths'] != [0, n] or row['objects_checked'] != 3 * n or row['calls_seen'] != 2 * n
            or any(type(row[key]) is not int or row[key] != n for key in ('slots', 'peak', 'trial_count', 'graded'))
            or row['entered'] != sorted(tasks) or set(row['guests']) != tasks or set(row['results']) != tasks):
        raise ValueError('incomplete private Worker batch')
    if not online and tasks.intersection(OFFLINE_ROLES) and n != 1:
        raise ValueError('dedicated role reports must be per task')
    if not online and (tasks.intersection(OFFLINE_ROLES) or not tasks <= set(probe.DESKTOP_TASKS)):
        if (row.get('lane') != 'offline' or row.get('queue_services_removed') is not True
                or row.get('task') not in tasks or set(row['preconditions']) != tasks
                or sorted(row.get('media_checked', [])) != sorted(tasks.intersection(probe.INSTALL_MEDIA))):
            raise ValueError('invalid supplemental setup evidence')
    episodes = {}
    for calls in row['calls'].values():
        if len(calls) != 2:
            raise ValueError('expected exactly two calls')
        task = calls[0]['task']
        if (task not in tasks or task in episodes or not DIGEST.fullmatch(calls[0]['frame'])
                or any(c['task'] != task or c['frame'] != calls[0]['frame'] or c['step'] != i or c['history'] != i
                       or c['lease'] is not True or c['memory'] is not bool(i) or c['dialogue'] is not bool(i)
                       for i, c in enumerate(calls))):
            raise ValueError('inconsistent episode history')
        episodes[task] = calls[0]['frame']
    if set(episodes) != tasks or len({g['port'] for g in row['guests'].values()}) != n:
        raise ValueError('incomplete episode or slot coverage')
    result = {}
    for task, item in row['results'].items():
        guest = row['guests'][task]
        docker.check_storage(guest, task)
        if (item['status'] != 'FAILED' or item['steps'] != 2 or item['termination'] != 'max_steps'
                or item['detached'] is not True or item['objects_checked'] != 3 or item['matched'] is not True
                or any(type(x) not in (int, float) or not 0 <= x <= 1 for x in (plan[task], item['diagnostic_reward']))
                or not math.isclose(plan[task], item['diagnostic_reward'])):
            raise ValueError('inconsistent diagnostic outcome')
        checks = online_preconditions(row, task) if online else preconditions(row, task)
        checks.update(role_evidence(row, task, online=online))
        review = bool(item['diagnostic_reward'] or checks.get('missing_images') or checks.get('unfinished_pages')
                      or checks.get('player_not_ready'))
        result[task] = dict(node=row['host'], diagnostic_reward=item['diagnostic_reward'],
                            initial_frame=episodes[task], review_signal=review, **checks)
    return result


def reconcile(paths, *, online=False):
    rows, hashes = {}, []
    upstream = None
    seen = {'boot_hash': set(), 'container': set()}
    for path in paths:
        raw = path.read_bytes()
        row = json.loads(raw)
        batch = inspect_run(row, online=online)
        if online:
            if upstream is not None and row['upstream'] != upstream:
                raise ValueError('cannot combine different upstreams')
            upstream = row['upstream']
        if rows.keys() & batch.keys():
            raise ValueError('duplicate task: select exactly one successful run per task')
        for guest in row['guests'].values():
            for key, values in seen.items():
                value = guest[key]
                if not DIGEST.fullmatch(value) or value in values:
                    raise ValueError(f'invalid or duplicate {key}')
                values.add(value)
        rows.update(batch)
        hashes.append(hashlib.sha256(raw).hexdigest())
    if not rows:
        raise ValueError('missing evidence')
    lane = 'online' if online else 'offline'
    expected = set(probe.ONLINE_TASKS) if online else OFFLINE
    summary = dict(scope=f'{lane}-private-queue-diagnostics-only', release=probe.v21.COMMIT,
                   batches=len(hashes), tasks=len(rows), fixture_calls=2 * len(rows), objects_checked=3 * len(rows),
                   review_signals=sorted(t for t, r in rows.items() if r['review_signal']),
                   not_probed=sorted(expected - rows.keys()), evidence_sha256=hashes, rows=rows)
    if online:
        summary['upstream'] = upstream
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports', nargs='+', type=Path, help='explicitly selected multi-slot *-preflight.json reports')
    parser.add_argument('--online', action='store_true', help='audit one online cohort, never mix lanes or upstreams')
    args = parser.parse_args()
    print(json.dumps(reconcile(args.reports, online=args.online), ensure_ascii=False, indent=2))
