"""One offline Docker daemon, one runtime, three live slots. No platform registration."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time


# Existing setup inputs only: do not write marker files to a benchmark guest.
FILES = {'001': 'thunderbird-profile.tar.gz', '053': 'Videos/hogwarts_legacy_spiders.mp4',
         '054': 'Pictures/group_photo_2022.jpeg', '076': 'Desktop/Rainforest_Monitoring_Draft.pptx'}
FIRST = ('001', '053', '054')
REPLACE = '076'
WEB_FIRST = ('018', '031', '038')
WEB_REPLACE = '028'
WEB_SCOPE = 'private-docker-shared-web'
RECOVERY_SCOPE = 'private-docker-slot-recovery'
# Display collections only. Never query /api/state or read browser cookies here.
COLLECTIONS = {'mailhub': ('mail', 'emails', 'id'), 'teamchat': ('teamchat', 'channels', 'channelId'),
               'cloudcrm': ('workspace', 'accounts', 'accountId')}
WEB_FILES = {'018': {'mailhub': 'state.json'}, '028': {'mailhub': 'state.json'},
             '031': {'teamchat': 'state.json'},
             '038': {'mailhub': 'state_3.json', 'cloudcrm': 'state_1.json', 'teamchat': 'state_2.json'}}


def expected_records(assets):
    expected = {}
    seen = {site: set() for site in COLLECTIONS}
    for task, files in WEB_FILES.items():
        expected[task] = {}
        for site, name in files.items():
            src = json.loads((assets / f'task_{task}' / name).read_bytes())['data']
            _, collection, field = COLLECTIONS[site]
            keys = [entry[field] for entry in src.get('teamchat', src)[collection]]
            if not keys or not all(isinstance(k, str) and k for k in keys) or len(set(keys)) != len(keys):
                raise ValueError('invalid initial record keys')
            signature = frozenset(keys)
            if signature in seen[site]:
                raise ValueError('indistinguishable initial record sets')
            seen[site].add(signature)
            timed = [entry[field] for entry in src.get('time_data', [])] if task == '018' and site == 'mailhub' else []
            if (not all(isinstance(k, str) and k for k in timed) or len(set(timed)) != len(timed)
                    or signature.intersection(timed)):
                raise ValueError('invalid timed record keys')
            expected[task][site] = (signature, frozenset(timed))
    for site in COLLECTIONS:
        for task, sites in expected.items():
            if site not in sites:
                continue
            allowed = sites[site][0] | sites[site][1]
            if any(other != task and site in other_sites and other_sites[site][0] <= allowed
                   for other, other_sites in expected.items()):
                raise ValueError('ambiguous sibling projection')
    return expected


def match_records(ids, expected):
    required, timed = expected
    if not isinstance(ids, list) or not all(isinstance(key, str) for key in ids):
        raise RuntimeError('invalid display records')
    actual = set(ids)
    if len(ids) != len(actual) or not required <= actual or not actual <= required | timed:
        raise RuntimeError('missing, duplicate or foreign display records')
    return len(actual)


def check_sites(web, env, expected):
    from playwright.sync_api import sync_playwright
    from urllib.parse import urlsplit

    hosts = web.routes(expected)
    checked = {}
    with sync_playwright() as driver:
        browser = driver.chromium.connect_over_cdp(f'http://{env.vm_ip}:{env.chromium_port}', timeout=15000)
        for page in browser.contexts[0].pages:
            url = urlsplit(page.url)
            if url.scheme != 'http' or url.netloc not in hosts:
                continue
            site = hosts[url.netloc][0]
            root, collection, field = COLLECTIONS[site]
            ids = page.evaluate('''async ([path, root, collection, field]) => {
                if (document.readyState !== 'complete' || !document.body?.innerText.trim() ||
                    document.querySelector('#main-frame-error')) return null;
                const response = await fetch(path, {cache:'no-store', redirect:'error', signal:AbortSignal.timeout(15000)});
                if (!response.ok) return null;
                const records = (await response.json())[root]?.[collection];
                return Array.isArray(records) ? records.map(item => item[field]) : null;
            }''', [web.IMAGE_VIEWS[site], root, collection, field])
            if site in checked:
                raise RuntimeError('duplicate shared site tab: ' + site)
            checked[site] = match_records(ids, expected[site])
    if checked.keys() != expected.keys():
        raise RuntimeError('incomplete shared site tabs')
    return checked


def verify_distinct(rows):
    for key in ('container_id', 'upper_hash', 'boot_hash', 'volume_id'):
        values = {r[key] for r in rows}
        if not all(values) or len(values) != len(rows):
            raise RuntimeError(f'reused {key}')


def verify_ports(rows):
    ports = [r['port_base'] for r in rows]
    if sorted(ports) != [26400, 26403, 26406]:
        raise RuntimeError('expected three distinct runtime port triples')


def check_files(env, task):
    result = env.controller.execute_python_command(
        'from pathlib import Path; import json; '
        f'files={FILES!r}; print(json.dumps(sorted(k for k,v in files.items() if (Path.home()/v).is_file())))')
    if json.loads(result['output']) != [task]:
        raise RuntimeError('missing own or unexpected sibling input: ' + task)


def interrupt_first(probe, docker, runtime, row, folder):
    """Simulate loss of this probe's disposable 001 container before any WAIT."""
    from alvarezgui.node_agent.runtime import RuntimeOperationError
    import os

    sid = 'slot_001'
    if (os.getpid() != 1 or os.environ.get('DOCKER_HOST') != probe.hosted.SOCKET
            or row['task'] != FIRST[0] or row['stage'] != 'ready' or runtime.episodes[sid].steps):
        raise RuntimeError('not a fresh private recovery slot')
    data = json.loads(docker('inspect', runtime._container_name(sid)).stdout)[0]
    probe.verify_container(data, runtime.config.vm_image, row['port_base'])
    if data['Id'] != row['container_id'] or not data['HostConfig']['AutoRemove']:
        raise RuntimeError('not the original disposable container')
    frame = runtime._screenshot(sid, timeout=15)
    (folder / 'initial.png').write_bytes(frame)
    row.update(screen_hash=hashlib.sha256(frame).hexdigest(), resolution=[1920, 1080],
               interrupted_ns=time.monotonic_ns(), stage='interrupting')
    docker('kill', row['container_id'], timeout=30)
    probe.hosted.wait_ready(lambda: row['container_id'] not in docker('ps', '-aq', '--no-trunc').stdout.decode().split(),
                            'disposable container removal', 45)
    try:
        runtime._screenshot(sid, timeout=5)
    except RuntimeOperationError:
        row['loss_detected_ns'] = time.monotonic_ns()
    else:
        raise RuntimeError('lost slot still returned a live screenshot')
    runtime.destroy(sid)
    if any(sid in mapping for mapping in (runtime._port_for, runtime._environments, runtime.episodes, runtime.pending)):
        raise RuntimeError('lost slot still allocated')
    row.update(stage='interrupted', destroyed_ns=time.monotonic_ns())


def run(probe, docker, config, hashes, output, summary, *, site_images=None):
    from dataclasses import replace
    from contextlib import ExitStack
    import os

    web_mode = summary['scope'] == WEB_SCOPE
    first, replacement = (WEB_FIRST, WEB_REPLACE) if web_mode else (FIRST, REPLACE)
    expected = expected_records(Path(os.environ['OSWORLD_FILE_BASE_URL'])) if web_mode else {}
    tasks = (*first, replacement)
    rows = summary['slots'] = {t: dict(task=t, stage='pending') for t in tasks}
    for task in tasks:
        (output / task).mkdir()
        if web_mode:
            names = probe.batch.web.SITES[task]
            if set(names) != expected[task].keys() or not set(names) <= set(summary['sites']):
                raise RuntimeError('site set mismatch')
            rows[task].update(sites=names, setup_profile=probe.batch.web.IMAGE_PROFILE, site_checks=[])
        if task in probe.batch.effects.TARGETS:
            rows[task]['grade_trace'] = {}
    images = {t: probe.v21.PREFIX + t for t in tasks}
    if not set(images.values()) <= probe.v21.LANES['offline']:
        raise ValueError('offline tasks only')
    config = replace(config, capacity=3)
    runtime = probe.OsworldV21Runtime(config, config.tasks_dir, set(images.values()), hashes)
    from desktop_env.evaluators import model_client

    def save():
        probe.batch.save(output / 'status.json', summary)

    def snapshot(task):
        sid = 'slot_' + task
        env = runtime._environments[sid]
        data = json.loads(docker('inspect', runtime._container_name(sid)).stdout)[0]
        port = runtime._port_for[sid]
        probe.verify_container(data, config.vm_image, port, expanded=task == '076')
        upper = Path(data['GraphDriver']['Data']['UpperDir']).resolve()
        if not upper.is_relative_to(config.state_dir.parent / 'docker'):
            raise RuntimeError('writable layer outside private root')
        volumes = [m['Name'] for m in data['Mounts'] if m['Type'] == 'volume' and m['Destination'] == '/storage']
        if len(volumes) != 1:
            raise RuntimeError('missing private storage volume')
        if web_mode:
            rows[task]['site_checks'].append(check_sites(probe.batch.web, env, expected[task]))
        else:
            check_files(env, task)
        # observe() serves a cached frame. Require a *new* 1920x1080 guest screenshot.
        frame = runtime._screenshot(sid, timeout=15)
        identity = dict(container_id=data['Id'], upper_hash=hashlib.sha256(str(upper).encode()).hexdigest(),
                        volume_id=volumes[0], port_base=port, **probe.guest_storage(env, task))
        row = rows[task]
        if 'boot_hash' in row and any(row[k] != v for k, v in identity.items()):
            raise RuntimeError('surviving slot changed identity: ' + task)
        row.update(identity)
        row.setdefault('live_frames', []).append(hashlib.sha256(frame).hexdigest())

    def verify_live(active):
        for task in active:
            snapshot(task)
        if set(docker('ps', '-aq', '--no-trunc').stdout.decode().split()) != {rows[t]['container_id'] for t in active}:
            raise RuntimeError('unexpected remaining containers')
        if set(docker('volume', 'ls', '-q').stdout.decode().split()) != {rows[t]['volume_id'] for t in active}:
            raise RuntimeError('unexpected remaining volumes')
        if set(runtime._port_for) != {'slot_' + t for t in active}:
            raise RuntimeError('unexpected live runtime slots')
        if len(active) == 3:
            verify_ports([rows[t] for t in active])
        verify_distinct([rows[t] for t in active])
        summary.setdefault('live_checks', []).append(list(active))
        save()

    def start(task):
        sid = 'slot_' + task
        rows[task]['stage'] = 'boot'
        runtime.create(sid, reference_timing=True, app_image=images[task])
        rows[task]['stage'] = 'setup'
        runtime.initialize_task(sid, 'osworld', images[task], '', reference_timing=True)
        rows[task].update(stage='ready', ready_ns=time.monotonic_ns())

    def finish(task):
        row = rows[task]
        row['wait_started_ns'] = time.monotonic_ns()
        probe.batch.run_wait(runtime, output / task, row, images[task], sid='slot_' + task, initialized=True,
                             images=site_images)
        row['destroyed_ns'] = time.monotonic_ns()
        if (not row.get('done') or row['resolution'] != [1920, 1080]
                or hashlib.sha256((output / task / 'initial.png').read_bytes()).hexdigest() != row['screen_hash']):
            raise RuntimeError('invalid WAIT evidence')
        row['stage'] = probe.batch.verdict(row)
        save()

    def cleanup(task):
        sid = 'slot_' + task
        if sid in runtime._port_for:
            runtime.destroy(sid)

    # sys.monitoring is process-wide: count model calls once for the entire
    # cohort. Grading is serialized so per-task export counters never overlap.
    with probe.batch.monitor_model_calls(summary, model_client), ExitStack() as stack:
        if web_mode:
            stack.enter_context(probe.bridge_sites(docker, runtime, summary))
        for task in tasks:
            stack.callback(cleanup, task)
        summary['stage'] = 'shared_start'
        save()
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(start, first))
        verify_live(first)
        if summary['scope'] == RECOVERY_SCOPE:
            summary['stage'] = 'inject_exit'
            save()
            interrupt_first(probe, docker, runtime, rows[first[0]], output / first[0])
        else:
            summary['stage'] = 'release_first'
            finish(first[0])
        verify_live(first[1:])
        summary['stage'] = 'reuse_slot'
        save()
        start(replacement)
        verify_live((*first[1:], replacement))
        verify_distinct(list(rows.values()))
        if rows[replacement]['port_base'] != rows[first[0]]['port_base']:
            raise RuntimeError('released port triple not reused')
        summary['stage'] = 'finish_survivors'
        finish(replacement)
        verify_live(first[1:])
        finish(first[1])
        verify_live(first[2:])
        finish(first[2])
        verify_live(())
    summary['port_reused'] = True
    summary['review_tasks'] = [t for t in tasks if rows[t]['stage'] == 'review']
    summary['stage'] = 'complete'
