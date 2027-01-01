"""Audit one private Docker online cohort. Never merge blocked setup with HTTPS WAIT."""
import argparse
from collections import Counter
import hashlib
from ipaddress import IPv4Address
import json
import math
from pathlib import Path
import re

if __package__:
    from . import report_osworld_v21_docker as docker, report_osworld_v2 as kvm
else:
    import report_osworld_v21_docker as docker
    import report_osworld_v2 as kvm

probe = docker.probe
net = probe.batch.net


def check(folder, task, *, setup_only):
    if task not in probe.ONLINE_TASKS or folder.name != task:
        raise ValueError('wrong online task')
    name, other = ('setup.json', 'result.json') if setup_only else ('result.json', 'setup.json')
    row = json.loads((folder / name).read_bytes())
    scope = probe.SETUP_SCOPE if setup_only else probe.ONLINE_SCOPE
    if (row['scope'] != scope or row['lane'] != 'online' or row['task'] != task
            or row['release'] != probe.v21.COMMIT or row['image_id'] != probe.IMAGE_ID
            or row.get('model', True) is not None or row.get('error') or row.get('exception')
            or (folder / other).exists() or (folder / 'input.json').exists() or any(folder.glob('tmp*'))
            or any(k.startswith('judge_') for k in row)
            or any(row.get(k) is not True for k in ('container_verified', 'docker_empty', 'scratch_removed', 'no_default_route'))
            or row['port_base'] != 26400 or row['resolution'] != [1920, 1080]
            or row['model_calls'] != {'generate_chat': 0, 'generate_text': 0}
            or any(type(v) is not int for v in row['model_calls'].values())):
        raise ValueError('incomplete online evidence')
    frame = folder / 'initial.png'
    if hashlib.sha256(frame.read_bytes()).hexdigest() != row['screen_hash']:
        raise ValueError('incorrect initial frame')
    docker.check_storage(row, task)
    profile = row['setup_profile']
    item = network_evidence(row, task, setup_only=setup_only)
    if setup_only:
        if {'done', 'wait_score'} & row.keys():
            raise ValueError('not a blocked setup')
    elif (row['stage'] not in ('complete', 'review') or row['done'] is not True
          or row['stage'] != probe.batch.verdict(row)):
        raise ValueError('unverified online WAIT')
    log = (folder / 'probe.log').read_text(errors='replace')
    if 'Setup command transport failed' in log or 'Failed to launch application. Status code:' in log:
        raise ValueError('failed setup transport')
    item.update(disk_gib=row['disk_bytes'] // 2**30, root_gib=round(row['root_bytes'] / 2**30, 3),
                page_open_timeout=bool(re.search(r'Opening [^\n]+ exceeds time limit', log)))
    if setup_only:
        item.update(status='setup_observed', egress_denied=True)
    else:
        evidence = kvm.evidence(str(folder.name), row, profile, frame)
        if evidence['status'] not in ('review', 'wait_zero') or evidence.get('wait_score') is None:
            raise ValueError('invalid WAIT evidence')
        if item['page_open_timeout']:
            evidence.update(status='review', reason=';'.join(filter(None, (evidence.get('reason'), 'page_open_timeout'))))
        item.update(evidence, https_verified=True)
    return item


def network_evidence(row, task, *, setup_only=False):
    """Shared checks for the online guest, independent of the WAIT or queue protocol."""
    gateway = IPv4Address(row['proxy_gateway'])
    if not gateway.is_private or gateway.is_loopback or gateway.is_link_local or gateway.is_unspecified or gateway.is_reserved:
        raise ValueError('unexpected proxy gateway')
    profile = row['setup_profile']
    if profile == net.FIGMA_PROFILE:
        if task != '075' or setup_only:
            raise ValueError('unexpected Figma profile')
    elif profile != net.PROFILE and not (task in net.IMAGE_TASKS and profile == net.SITE_IMAGES):
        raise ValueError('unexpected profile')
    if setup_only:
        if row['stage'] != 'setup_observed' or row.get('egress_denied') is not True or 'https_verified' in row:
            raise ValueError('not a blocked setup')
    elif row.get('https_verified') is not True or 'egress_denied' in row:
        raise ValueError('unverified online HTTPS')
    item = dict(profile=profile)
    if task in net.ADAPTED:
        if row.get('online_setup_checked') is not True:
            raise ValueError('missing adapted setup')
        item['online_setup_checked'] = True
    if task == '037':
        if set(row['latex_tools']) != set(net.LATEX_TOOLS) or not all(v is True for v in row['latex_tools'].values()):
            raise ValueError('missing LaTeX evidence')
        item['latex_tools'] = True
    hosts = set(net.PUBLIC_TABS.get(task, ()))
    details = row.get('public_tab_status', {})
    tabs = row.get('public_tabs', {})
    statuses = {'ready', 'loading', 'short_text', 'access_error', 'browser_error', 'challenge', 'target_missing'}
    if (not isinstance(tabs, dict) or not isinstance(details, dict) or set(tabs) != hosts or set(details) != hosts
            or any(details[h] not in statuses or tabs[h] is not (details[h] == 'ready') for h in hosts)
            or (setup_only and any(tabs.values()))):
        raise ValueError('missing or inconsistent public tabs')
    if hosts:
        item['public_tab_status'] = details
    sites = list(probe.batch.web.SITES.get(task, ()))
    pages = row.get('checks', {}).get('pages', {})
    if (row.get('sites', []) != sites or set(pages) != set(sites)
            or (sites and row.get('site_sessions_checked') is not True)):
        raise ValueError('missing private sites')
    if task == '041':
        if (row.get('hosted_service') != 'gitlab' or row.get('services_before') != ['gitlab']
                or row.get('services_after') != ['gitlab']):
            raise ValueError('missing GitLab lifecycle')
        item['hosted_service'] = 'gitlab'
    if sites:
        for page in pages.values():
            if (page['chromeError'] is not False or type(page['text']) is not int or page['text'] <= 0
                    or any(type(page[k]) is not int or page[k] < 0 for k in ('localImages', 'missingImages', 'missingRemoteImages'))
                    or page['missingRemoteImages'] > page['missingImages']
                    or (profile != net.SITE_IMAGES and page['localImages'])):
                raise ValueError('incomplete site render')
        item.update(checked_pages=len(pages), missing_images=sum(p['missingImages'] for p in pages.values()),
                    mirrored_images=sum(p['localImages'] for p in pages.values()))
    return item


def audit(directory, *, setup_only, retries=()):
    # Explicit chronological order only. A later failed attempt supersedes an earlier success.
    roots = (directory, *retries)
    if len(set(roots)) != len(roots) or any(not d.is_dir() or d.parent != directory.parent for d in roots):
        raise ValueError('expected distinct sibling batches in execution order')
    rows = {}
    if not setup_only:
        baseline = json.loads((directory.parent / 'inventory/report.json').read_bytes())
        if (baseline['summary']['scope'] != 'local-kvm-wait-only'
                or baseline['summary']['release'] != probe.v21.COMMIT):
            raise ValueError('unexpected KVM reference')
    for task in probe.ONLINE_TASKS:
        attempts = []
        for root in roots:
            folder = root / task
            if not folder.exists():
                continue
            try:
                item = check(folder, task, setup_only=setup_only)
            except (ValueError, KeyError, TypeError, AttributeError, OSError, RuntimeError) as exc:
                item = dict(status='unverified', reason=type(exc).__name__)
            item['source'] = f'{root.name}/{task}'
            attempts.append(item)
        if not attempts:
            rows[task] = dict(status='not_probed')
            continue
        item = attempts[-1]
        if len(attempts) > 1:
            item['previous'] = attempts[:-1]
        if item['status'] == 'unverified':
            rows[task] = item
            continue
        if not setup_only:
            ref = baseline['rows'][task]
            if ref['lane'] != 'online':
                raise ValueError('wrong KVM reference lane')
            prior = ref['latest']
            if prior['status'] in ('review', 'wait_zero') and prior.get('wait_score') is not None:
                item.update(same_wait=math.isclose(item['wait_score'], prior['wait_score'], abs_tol=1e-9),
                            same_profile=item['profile'] == prior.get('profile'))
        rows[task] = item
    counts = Counter(r['status'] for r in rows.values())
    return dict(scope=probe.SETUP_SCOPE if setup_only else probe.ONLINE_SCOPE, release=probe.v21.COMMIT,
                counts=dict(counts), measured=counts['wait_zero'] + counts['review'], rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--retry', action='append', type=Path, default=[], help='Later batch, in execution order')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--online-setup', action='store_true')
    mode.add_argument('--online', action='store_true')
    args = parser.parse_args()
    report = audit(args.directory.resolve(), setup_only=args.online_setup,
                   retries=[path.resolve() for path in args.retry])
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(int('unverified' in report['counts']))
