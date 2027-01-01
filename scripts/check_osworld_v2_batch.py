"""Local OSWorld 2.1 WAIT probes (offline by default), not a worker acceptance list or model scores.

The local QEMU userspace is extracted from the pinned Docker image. Run one fresh
network and PID namespace per task. Never import gated code in the batch parent.
"""
from __future__ import annotations

import argparse
import concurrent.futures
from contextlib import contextmanager, nullcontext
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid

from alvarezgui.node_agent import osworld_v2_compat as compat, osworld_v2_tasks as v21
from alvarezgui.node_agent.osworld import OsworldConfig
from alvarezgui.node_agent.osworld_v2 import (
    OsworldV21Runtime, asset_index, task_path, verify_asset, verify_disk, verify_release,
)


if __package__:
    from . import osworld_v21_judge as judge, osworld_v21_effects as effects
    from . import osworld_v21_aws as aws, osworld_v21_libero as libero, osworld_v21_online as net, osworld_v21_sites as web
else:
    import osworld_v21_effects as effects
    import osworld_v21_aws as aws
    import osworld_v21_judge as judge
    import osworld_v21_libero as libero
    import osworld_v21_online as net
    import osworld_v21_sites as web


class LocalDesktop(OsworldV21Runtime):
    """Use the production episode lifecycle, replacing only the Docker VM transport."""
    guest = None
    local_sites = False

    def _docker_run(self, sandbox_id, port):
        usr = self.usr
        lib = usr / 'lib/x86_64-linux-gnu'
        loader = [str(lib / 'ld-linux-x86-64.so.2'), '--library-path', str(lib)]
        env = dict(os.environ, QEMU_MODULE_DIR=str(lib / 'qemu'))
        state = self.config.state_dir
        disk, rom = state / 'boot.qcow2', state / 'uefi.rom'
        shutil.copyfile(usr / 'share/OVMF/edk2-x86_64-code.fd', rom)
        size = self.pending[sandbox_id].get('volume_size')
        subprocess.run([*loader, str(usr / 'bin/qemu-img'), 'create', '-q', '-f', 'qcow2', '-F', 'qcow2',
                        '-b', str(self.config.vm_image), str(disk), *([f'{int(size)}G'] if size and int(size) > 50 else [])],
                       check=True, env=env)
        media = []
        if self.setup_profile == compat.PROFILE:
            # Expose only the verified installer, never the host cache directory.
            name = {'061': compat.DARKTABLE, '093': compat.KDE_SNAP}.get(self.pending[sandbox_id]['id'])
            if name:
                archive = self.root / 'cache' / name
                media = ['-drive', f'file={archive},format=raw,if=virtio,readonly=on']
        if getattr(self, 'libero_media', False):
            archive = self.root / 'cache' / libero.PACKAGE_MEDIA
            media = ['-drive', f'file={archive},format=raw,if=virtio,readonly=on']
        restrict = '' if self.local_sites else 'restrict=on,'
        forwards = ','.join(f'hostfwd=tcp:127.0.0.1:{port + i}-:{p}' for i, p in enumerate((5000, 9222, 8080)))
        if getattr(self, 'aws_media', False):
            archive = self.root / 'cache' / aws.MEDIA
            media = ['-drive', f'file={archive},format=raw,if=virtio,readonly=on']
            # The official controller contacts vm_ip:3000; only this task's private loopback.
            forwards += ',hostfwd=tcp:127.0.0.1:3000-:3000'
        self.guest = subprocess.Popen([
            *loader, str(usr / 'bin/qemu-system-x86_64'), '-L', str(usr / 'share/qemu'),
            '-L', str(usr / 'share/seabios'), '-nodefaults', '-no-reboot', '-display', 'none',
            '-machine', 'q35,accel=kvm,smm=off,vmport=off,dump-guest-core=off,hpet=off',
            '-cpu', 'host', '-smp', str(self.config.cpus), '-m', self.config.memory.upper(),
            '-device', 'qemu-xhci,id=xhci', '-device', 'usb-tablet', '-device', 'usb-kbd',
            '-device', 'virtio-vga', '-drive', f'if=pflash,format=raw,file={rom}', '-hda', str(disk), *media,
            '-netdev', f'user,id=net0,{restrict}{forwards}', '-device', 'virtio-net-pci,netdev=net0,romfile=',
        ], cwd=state, env=env, stdin=subprocess.DEVNULL)

    def _remove_container(self, name_or_id, *, check=True):
        if self.guest is not None:
            self.guest.terminate()
            try:
                self.guest.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.guest.kill()
                self.guest.wait()
            self.guest = None
        (self.config.state_dir / 'boot.qcow2').unlink(missing_ok=True)

    def _screenshot(self, sandbox_id, timeout=None):
        if self.guest.poll() is not None:
            raise ChildProcessError('QEMU stopped during boot')
        return super()._screenshot(sandbox_id, timeout)


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def inspect_compat(env, task, *, images=None):
    """Probe only: inspect rendered tabs without clicking or exposing page content."""
    if task == '030':
        result = env.controller.execute_python_command(
            'import subprocess; windows=subprocess.check_output(["wmctrl","-lx"],text=True).lower(); '
            'print("code.code" in windows or "visual studio code" in windows, "writer" in windows)')
        if result['output'].split() != ['True', 'True']:
            raise RuntimeError('missing VS Code or Writer window')
        return {'project_files': True, 'dependency_imports': True, 'code': True, 'writer': True}
    if task == '061':
        result = env.controller.execute_python_command(
            'import subprocess; print(subprocess.check_output(["flatpak", "info", "--system", "--show-commit", '
            '"org.darktable.Darktable"],text=True).strip()); '
            'print(any("gimp" in x.lower() for x in subprocess.check_output(["wmctrl","-lx"],text=True).splitlines()))')
        if result['output'].split() != [compat.DARKTABLE_REFS['org.darktable.Darktable'], 'True']:
            raise RuntimeError('missing pinned Darktable or GIMP window')
        return {'window': True, 'application': 'gimp', 'darktable_cli': True}
    if task in ('047', '093', '094'):
        window = {'047': 'hertreesfirstpuzzle', '093': 'impress', '094': 'solvespace'}[task]
        result = env.controller.execute_python_command(
            f'import subprocess; print(any({window!r} in line.lower() for line in '
            'subprocess.check_output(["wmctrl","-lx"],text=True).splitlines()))')
        if result['output'].strip() != 'True':
            raise RuntimeError(f'missing {window} window')
        return {'window': True, 'application': window}
    if task in compat.CAD_TASKS:
        result = env.controller.execute_python_command(
            'import subprocess; print(any("freecad" in line.lower() for line in '
            'subprocess.check_output(["wmctrl","-lx"],text=True).splitlines()))')
        if result['output'].strip() != 'True':
            raise RuntimeError('missing FreeCAD window')
        return {'freecad_package': '0.19.2+dfsg1-3ubuntu1', 'window': True}
    if task in compat.SLICER_TASKS:
        result = env.controller.execute_python_command(
            'import subprocess; print(any("slicer" in line.lower() for line in '
            'subprocess.check_output(["wmctrl","-lx"],text=True).splitlines()))')
        if result['output'].strip() != 'True':
            raise RuntimeError('missing 3D Slicer window')
        return {'slicer_archive': '5.6.2', 'window': True}
    if task == '107':
        result = env.controller.execute_python_command(
            'import subprocess; print(subprocess.check_output(["kicad-cli","version"],text=True).strip()); '
            'print(any("kicad" in line.lower() for line in subprocess.check_output(["wmctrl","-lx"],text=True).splitlines()))')
        if result['output'].split() != ['10.0.6', 'True']:
            raise RuntimeError('missing KiCad 10.0.6 or project window')
        return {'kicad': '10.0.6', 'window': True}
    from playwright.sync_api import sync_playwright
    from urllib.parse import urlsplit

    if task == '089':
        references = {'/reference_slide1.png', '/reference_slide2.png'}
        pages = {}
        with sync_playwright() as driver:
            browser = driver.chromium.connect_over_cdp(f'http://{env.vm_ip}:{env.chromium_port}', timeout=15000)
            for page in browser.contexts[0].pages:
                url = urlsplit(page.url)
                if url.netloc == 'localhost:8010' and url.path in references:
                    pages[url.path] = page.evaluate('''() => ({ready: document.readyState,
                        missingImages: document.images.length === 1 && document.images[0].naturalWidth ? 0 : 1})''')
        if pages.keys() != references:
            raise RuntimeError('missing local reference tab')
        return {'pages': pages}

    port = 3000 if task == '024' else 8080
    ports = set(range(8081, 8087)) if task == '022' else {port}
    pages = {}
    with sync_playwright() as driver:
        browser = driver.chromium.connect_over_cdp(f'http://{env.vm_ip}:{env.chromium_port}', timeout=15000)
        for page in browser.contexts[0].pages:
            url = urlsplit(page.url)
            if url.hostname == ('0.0.0.0' if task == '002' else 'localhost') and url.port in ports:
                pages[url.port] = web.inspect_images(page, images or {}, site='event-booking' if task == '029' else None)
                pages[url.port].update(page.evaluate('''() => ({
                    controls: document.querySelectorAll('input,button,select,a').length,
                    localScripts: [...document.scripts].filter(s => s.src.startsWith(location.origin + '/')).length
                })'''))
                if task == '002':
                    pages[url.port].update(page.evaluate('''() => ({
                        jquery: window.jQuery?.fn?.jquery === '3.6.0',
                        bootstrap: window.bootstrap?.Modal?.VERSION === '5.1.3',
                        courses: document.querySelectorAll('#courses-container .course-card').length
                    })'''))
    if set(pages) != ports or any(p['chromeError'] or not p['text'] for p in pages.values()):
        raise RuntimeError('missing or empty local web page')
    checks = {'pages': pages}
    if task == '022':
        result = env.controller.execute_python_command(
            'from pathlib import Path; '
            'roots=[Path.home()/"Documents/LoanDocs", Path.home()/"self_hosted_websites"]; '
            'print(*[sum(f.read_bytes().startswith(b"%PDF-") for f in root.rglob("*.pdf")) for root in roots])')
        counts = [int(value) for value in result['output'].split()]
        if len(counts) != 2 or not all(counts):
            raise RuntimeError('missing local or website PDF documents')
        checks['local_pdfs'], checks['website_pdfs'] = counts
    elif task == '002':
        page = pages[8080]
        if not page['controls'] or not page['jquery'] or not page['bootstrap'] or not page['courses']:
            raise RuntimeError('planner libraries or course list unavailable')
    elif not pages[port]['controls'] or not pages[port]['localScripts']:
        raise RuntimeError('local application did not render')
    return checks


# These tasks can return zero for a missing output even if the application
# never opened (or, for REAPER, is not installed). Check before grading.
MEDIA_INPUTS = {
    '042': ('shotcut', ['raw_materials/A_roll.mp4', 'raw_materials/BGM.mp3', 'raw_materials/Logo.png']),
    '067': ('musescore', ['music.mp3', 'music_init.mscz']),
    '084': ('reaper', ['dry_voice.wav', 'music_bed.wav', 'processing_spec.txt', 'regions.txt', 'telephone_autopan.jsfx']),
    '085': ('reaper', ['take_1.wav', 'take_2.wav', 'take_3.wav', 'take_4.wav', 'segment_plan.txt', 'sting.wav']),
}


def inspect_media(env, task):
    app, files = MEDIA_INPUTS[task]
    # REAPER tasks start on the desktop by design; never launch the editor.
    result = env.controller.execute_python_command(
        'from pathlib import Path; import os, shutil, subprocess, json; '
        f'app={app!r}; files={files!r}; desktop=Path.home()/"Desktop"; '
        'paths=[desktop/name for name in files]; '
        'executable=bool(shutil.which(app)) or (app=="reaper" and any(os.access(p, os.X_OK) '
        'for p in ["/opt/REAPER/reaper", "/opt/reaper/reaper", Path.home()/"opt/REAPER/reaper"])); '
        'window=app in subprocess.check_output(["wmctrl","-lx"],text=True).lower(); '
        'print(json.dumps([sum(p.is_file() and p.stat().st_size>0 for p in paths),executable,window]))')
    count, executable, window = json.loads(result['output'])
    if count != len(files) or not executable or (app != 'reaper' and not window):
        raise RuntimeError(f'{app} prerequisites: files={count}/{len(files)}, executable={executable}, window={window}')
    return {'application': app, 'input_files': count, 'executable': executable, 'window': window}


def verdict(row):
    # A browser can report readyState=complete and still show broken remote images.
    # Keep the observed WAIT score for diagnosis, never promote it to acceptance.
    if 'grade_trace' in row and effects.needs_review(row['task'], row['grade_trace']):
        return 'review'
    if not all(row.get('public_tabs', {}).values()) or not all(row.get('latex_tools', {}).values()):
        return 'review'
    if (row.get('setup_profile') == net.FIGMA_PROFILE
            and row.get('public_render', {}).get('www.figma.com', {}).get('canvas') is not True):
        return 'review'
    pages = row.get('checks', {}).get('pages', {})
    if any(p['ready'] != 'complete' or p['missingImages'] or p.get('playerReady') is False for p in pages.values()):
        return 'review'
    return 'complete' if row['done'] and row['wait_score'] == 0 else 'review'


def image_catalog(root):
    assets = Path(os.environ['OSWORLD_FILE_BASE_URL'])
    release = json.loads((root / 'benchmark_releases/osworld-v2.1.json').read_bytes())
    index = asset_index(json.loads(assets.with_name(assets.name + '.index.json').read_bytes()),
                        release['assets']['commit'])
    return assets, index


def probe(args, directory, row):
    if os.getpid() != 1:
        raise RuntimeError('probe requires private PID namespace')
    subprocess.run(['ip', 'link', 'set', 'lo', 'up'], check=True)
    if any(subprocess.check_output(['ip', family, 'route']).strip() for family in ('-4', '-6')):
        raise RuntimeError('probe requires isolated networking')
    image = v21.PREFIX + row['task']
    online = row.get('lane') == 'online'
    if image not in v21.LANES['online' if online else 'offline']:
        raise ValueError('task outside assigned network lane')
    if online and row.get('setup_profile') != net.PROFILE and not (
            row.get('setup_profile') == net.SITE_IMAGES and row['task'] in net.IMAGE_TASKS and args.sites_dir):
        raise ValueError('unexpected online configuration')
    work = Path(os.environ['TMPDIR'])
    sites_dir = getattr(args, 'sites_dir', None)
    if sites_dir or row['task'] == '029':
        assets, index = image_catalog(args.root)
        # Only explicit mirrors expose verified files to the website router.
        args.image_catalog = {web.IMAGE_PREFIX + name: assets / name for name in index
                              if name.startswith('shared/external_images/')}
    if sites_dir:
        row['stage'] = 'sites'
        row['sites'] = web.SITES[row['task']]
        if row.get('setup_profile') in (web.IMAGE_PROFILE, web.STREAM_PROFILE, net.SITE_IMAGES, judge.profile(web.IMAGE_PROFILE)):
            images = web.verified_images(assets, index)
            save(work / 'images.json', {url: str(path) for url, path in images.items()})
            os.environ['OW21_IMAGES'] = '1'
            if row['setup_profile'] == web.STREAM_PROFILE:
                videos = web.verified_streams(assets, index, row['task'])
                save(work / 'streams.json', {url: str(path) for url, path in videos.items()})
                os.environ['OW21_STREAMS'] = '1'
        save(directory / 'status.json', row)
    with net.bridge(work) if online else nullcontext():
        with web.isolated_sites(sites_dir, row['task'], work) if sites_dir else nullcontext():
            for site in web.hosted.SITES.intersection(row.get('sites', ())):
                row['hosted_service'] = site
            if 'overleaf-collab' in row.get('sites', ()):
                row['compiler_pdf_verified'] = True
            run_guest(args, directory, row, work, image)


@contextmanager
def monitor_model_calls(row, client):
    """Count entries even through imported aliases, without recording inputs or changing outputs."""
    mon = sys.monitoring
    tool = mon.PROFILER_ID
    calls = row['model_calls'] = {'generate_chat': 0, 'generate_text': 0}
    codes = {getattr(client, name).__code__: name for name in calls}

    def entered(code, offset):
        calls[codes[code]] += 1

    mon.use_tool_id(tool, 'osworld-wait')
    try:
        mon.register_callback(tool, mon.events.PY_START, entered)
        for code in codes:
            mon.set_local_events(tool, code, mon.events.PY_START)
        yield
        # Some graders catch service failures and return zero. Only fully validated
        # calls in the explicit live profile may be counted as measured negatives.
        if 'judge_id' in row:
            if calls['generate_chat'] or not calls['generate_text'] or calls['generate_text'] != row.get('judge_valid'):
                raise RuntimeError('incomplete judge responses')
        elif any(calls.values()):
            raise RuntimeError('offline WAIT required a model service')
    finally:
        for code in codes:
            mon.set_local_events(tool, code, 0)
        mon.register_callback(tool, mon.events.PY_START, None)
        mon.free_tool_id(tool)


def run_guest(args, directory, row, work, image):
    config = OsworldConfig('docker', work, args.root, vm_image=args.disk, port_base=26400,
                           memory=f"{row.get('memory_gib', 4)}g")
    # Isolated sites are transport infrastructure, not an override of official task setup.
    online = row.get('lane') == 'online'
    use_libero = row.get('setup_profile') == libero.PROFILE
    if use_libero and (row['task'] != '064' or online or row.get('sites')):
        raise ValueError('LIBERO requires an isolated offline guest')
    profile = None if online or row.get('sites') or use_libero or 'judge_id' in row else row.get('setup_profile')
    runtime = LocalDesktop(config, args.root, {image}, verify_release(args.root), setup_profile=profile)
    runtime.usr = args.usr
    if use_libero:
        libero.attach_guest(runtime, row)
    if row.get('sites'):
        runtime.local_sites = True
        web.attach_guest(runtime, row['sites'])
    if row['task'] == '082':
        aws.attach_guest(runtime, row)
    if online:
        runtime.local_sites = True
        net.attach_guest(runtime, row)
    # LocalDesktop has validated the release and bound its desktop_env package.
    from desktop_env.evaluators import model_client
    with monitor_model_calls(row, model_client):
        run_wait(runtime, directory, row, image, images=getattr(args, 'image_catalog', None))
    row['stage'] = verdict(row)
    save(directory / 'status.json', row)


# Only in the local negative probe. Never transfer the document or expose it
# to the policy. The evaluator itself may save files before computing its score.
BASELINE_FILES = {
    '015': "/home/user/Desktop/Young's_Modulus_Experimental_Report.docx",
    '029': '/home/user/Desktop/QA_CHECKLIST.md',
    '076': '/home/user/Desktop/Rainforest_Monitoring_Draft.pptx',
    '092': '/home/user/Templates/PPTX Presentation.pptx',
}


def baseline_digest(env, task):
    path = BASELINE_FILES[task]
    result = env.controller.execute_python_command(
        'import hashlib; from pathlib import Path; '
        f'p = Path({path!r}); print(hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "missing")')
    value = (result or {}).get('output', '').strip()
    if value == 'missing':
        return None
    if len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise RuntimeError('invalid baseline digest')
    return value


def graded_document(env):
    """Read only the 015 grader's existing scratch copies, never export them."""
    from desktop_env.evaluators.metrics import docs

    folder = Path(env.cache_dir)
    name = Path(BASELINE_FILES['015']).name
    result, reference = folder / name, folder / ('gt_' + name)
    if not result.is_file() or not reference.is_file():
        return None
    original = docs.Document(result)
    return dict(result=hashlib.sha256(result.read_bytes()).hexdigest(),
                reference=hashlib.sha256(reference.read_bytes()).hexdigest(),
                structure=docs._young_modulus_structure_matches(original, docs.Document(reference)),
                figure=docs._young_modulus_has_fit_figure(original))


def run_wait(runtime, directory, row, image, *, images=None, sid='probe', initialized=False, setup_only=False):
    """Inspect initial conditions, optionally run one WAIT, and always destroy the slot."""

    def stage(name):
        row['stage'] = name
        save(directory / 'status.json', row)

    if not initialized:
        stage('boot')
        runtime.create(sid, reference_timing=True, app_image=image)
    try:
        if not initialized:
            stage('setup')
            runtime.initialize_task(sid, 'osworld', image, '', reference_timing=True)
        stage('observe')
        obs = runtime.observe(sid)
        row['resolution'] = [obs['screen_width'], obs['screen_height']]
        row['screen_hash'] = obs['screen_hash']
        from urllib.parse import unquote, urlsplit
        shutil.copyfile(unquote(urlsplit(obs['image_uri']).path), directory / 'initial.png')
        if row.get('setup_profile') == compat.PROFILE:
            stage('preconditions')
            row['checks'] = inspect_compat(runtime._environments[sid], row['task'], images=images)
        elif row.get('sites'):
            stage('preconditions')
            row['checks'] = web.inspect_tabs(runtime._environments[sid], row['sites'], task=row['task'], images=images)
        elif row['task'] in MEDIA_INPUTS:
            stage('preconditions')
            row['checks'] = inspect_media(runtime._environments[sid], row['task'])
        if row.get('lane') == 'online' and row['task'] in net.PUBLIC_TABS:
            stage('preconditions')
            row['public_tab_status'] = {}
            render = {}
            row['public_tabs'] = net.inspect_public_tabs(runtime._environments[sid], row['task'],
                                                         details=row['public_tab_status'], render=render)
            if render:
                row['public_render'] = render
        if row['task'] == '037':
            stage('preconditions')
            row['latex_tools'] = net.inspect_latex(runtime._environments[sid])
        if setup_only:
            if row.get('lane') != 'online' or row.get('egress_denied') is not True:
                raise RuntimeError('setup-only requires an isolated online task')
            return
        if row['task'] in BASELINE_FILES:
            stage('preconditions')
            row['baseline_before'] = baseline_digest(runtime._environments[sid], row['task'])
        trace = row.get('grade_trace')
        if trace is not None:
            env = runtime._environments[sid]
            trace['before'] = effects.sample(env, row['task'])
        stage('action')
        step = runtime.execute(sid, {'type': 'wait', 'duration_ms': 1000})
        if step['done'] or step['reward'].get('invalid_action'):
            raise RuntimeError('unexpected WAIT result')
        runtime.observe(sid)
        if row['task'] in ('015', '029'):
            row['baseline_pregrade'] = baseline_digest(runtime._environments[sid], row['task'])
        if trace is not None:
            trace['pregrade'] = effects.sample(env, row['task'])
        stage('grade')
        monitor = effects.monitor(env, row['task'], trace) if trace is not None else nullcontext()
        with monitor, judge.grading(row) if 'judge_id' in row else nullcontext():
            result = runtime.finish_at_step_limit(sid)
        if trace is not None:
            trace['after'] = effects.sample(env, row['task'])
            trace['cache'] = effects.cached(env, row['task'])
            assets = Path(os.environ['OSWORLD_FILE_BASE_URL'])
            task = row['task']
            row['grade_copy_check'] = effects.inspect_copy(env, task, assets)
            if task in effects.INPUTS and trace['cache'] is not None:
                row['slide_changes'] = effects.compare_text(
                    effects.ordered_text(assets / effects.INPUTS[task]),
                    effects.ordered_text(Path(env.cache_dir) / effects.TARGETS[task][1]))
                if task == '004':
                    row['official_text_changes'] = effects.locked_text_check(env, assets)
        if row['task'] in BASELINE_FILES:
            row['baseline_after'] = baseline_digest(runtime._environments[sid], row['task'])
        if row['task'] == '015':
            row['graded_document'] = graded_document(runtime._environments[sid])
        if row['task'] == '029':
            cached = Path(runtime._environments[sid].cache_dir) / Path(BASELINE_FILES['029']).name
            row['graded_checklist'] = hashlib.sha256(cached.read_bytes()).hexdigest() if cached.is_file() else None
        row['wait_score'] = result['reward']['total']
        row['done'] = result['done']
    finally:
        runtime.destroy(sid)


def select(ids, lane='offline'):
    if not ids or any(v21.PREFIX + i not in v21.LANES[lane] for i in ids):
        raise ValueError(f'explicit three-digit {lane} task IDs required')
    return list(dict.fromkeys(ids))


def run_one(args, task, fingerprint):
    out = args.output / task
    out.mkdir(exist_ok=True)
    latest = out / 'latest.json'
    if latest.exists() and not getattr(args, 'judge_config', None):
        old = json.loads(latest.read_bytes())
        if (old.get('fingerprint') == fingerprint and old.get('task') == task and not old.get('error')
                and old.get('stage') in ('complete', 'review')):
            frame = out / old['attempt'] / 'initial.png'
            if frame.is_file() and hashlib.sha256(frame.read_bytes()).hexdigest() == old.get('screen_hash'):
                return old
    directory = out / uuid.uuid4().hex[:12]
    directory.mkdir()
    status = directory / 'status.json'
    row = dict(task=task, fingerprint=fingerprint, attempt=directory.name, stage='import',
               memory_gib=getattr(args, 'memory_gib', 4))
    if getattr(args, 'sites_dir', None):
        row['setup_profile'] = web.STREAM_PROFILE if getattr(args, 'mirror_streams', False) else (web.IMAGE_PROFILE if args.mirror_images else web.PROFILE)
    if getattr(args, 'offline_compat', False):
        row['setup_profile'] = libero.PROFILE if task == '064' else compat.PROFILE
    if task == '082':
        row['setup_profile'] = aws.PROFILE
    if getattr(args, 'trace_grading', False):
        row['grade_trace'] = {}
    config = getattr(args, 'judge_config', None)
    if config:
        row.update(judge_id=judge.identity(config), setup_profile=judge.profile(row.get('setup_profile', 'strict')))
    proxy = getattr(args, 'online_proxy', None)
    if proxy:
        row.update(lane='online', setup_profile=net.SITE_IMAGES if args.mirror_site_images else net.PROFILE)
    save(status, row)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(dir=directory) as tmp, (directory / 'probe.log').open('wb') as log:
        env = dict(PATH=os.environ['PATH'], HOME=tmp, TMPDIR=tmp, TMP=tmp, TEMP=tmp,
                   XDG_CACHE_HOME=tmp, XDG_RUNTIME_DIR=tmp, PYTHONPATH=str(Path(__file__).resolve().parents[1] / 'src'),
                   PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                   OSWORLD_FILE_BASE_URL=str(args.assets), HF_HUB_OFFLINE='1',
                   PLAYWRIGHT_NODEJS_PATH=os.environ.get('PLAYWRIGHT_NODEJS_PATH') or shutil.which('node') or 'node')
        cmd = ['unshare', '--net', '--pid', '--fork', '--mount-proc', '--propagation', 'private', '--',
               sys.executable, '-u', str(Path(__file__).resolve()), str(args.root), '--disk', str(args.disk),
               '--usr', str(args.usr), '--output', str(directory), '--child', task]
        if getattr(args, 'sites_dir', None):
            env.update(WEBSITE_HOST_SUFFIX=web.SUFFIX, PROBE_PARENT_mnt=os.readlink('/proc/self/ns/mnt'),
                       PROBE_PARENT_net=os.readlink('/proc/self/ns/net'))
            cmd.extend(['--sites-dir', str(args.sites_dir)])
        if config:
            env['OW21_JUDGE_NAME'] = config[judge.PREFIX + 'NAME']
        with (net.gateway(tmp, proxy) if proxy else nullcontext(),
              judge.gateway(tmp, config) if config else nullcontext() as service):
            process = subprocess.Popen(cmd, cwd=tmp, env=env, start_new_session=True, stdout=log, stderr=log)
            try:
                code = process.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                code = None
        row = json.loads(status.read_bytes())
        if config:
            row['judge_delivered'] = service.delivered
            if code == 0 and not judge.verified(row):
                row['exception'] = 'judge_incomplete'
                code = 1
        if code != 0:
            row['error'] = 'timeout' if code is None else row.get('exception', f'exit:{code}')
            row.pop('wait_score', None)
            row.pop('done', None)
    row['seconds'] = round(time.monotonic() - started, 1)
    save(directory / 'result.json', row)
    save(latest, row)
    return row


def check_output_lane(output, lane, profile, judge_id=None):
    """Resuming a batch must not relabel old attempts with another transport or profile."""
    summary = output / 'summary.json'
    if not summary.exists():
        return
    previous = json.loads(summary.read_bytes())
    if (previous.get('release') != v21.COMMIT or previous.get('transport') != 'local-kvm'
            or previous.get('model', True) is not None or previous.get('lane', 'offline') != lane
            or previous.get('setup_profile', 'strict') != profile or previous.get('judge_id') != judge_id):
        raise ValueError('incompatible existing batch; use a fresh --output directory')


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--disk', required=True, type=Path)
    parser.add_argument('--usr', type=Path, required=True, help='QEMU userspace usr/ from the pinned runtime image')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--assets', type=Path)
    parser.add_argument('--jobs', type=int, choices=range(1, 5), default=2)
    parser.add_argument('--timeout', type=int, default=1200)
    parser.add_argument('--memory-gib', type=int, choices=(4, 8), default=4, help='Guest RAM for diagnostic runs')
    parser.add_argument('--mirror-site-images', action='store_true',
                        help='Online 016/036/039 only: use verified display images on local mock sites')
    parser.add_argument('--mirror-images', action='store_true', help='Use verified release images for supported browser views')
    parser.add_argument('--mirror-streams', action='store_true', help='Use verified StreamView display media for ' + '/'.join(web.TASK_STREAMS))
    parser.add_argument('--sites-dir', type=Path, help='Per-probe isolated OSWorld-web builds')
    parser.add_argument('--trace-grading', action='store_true', help='Observe save/export calls and file digests for five offline WAIT tasks')
    parser.add_argument('--offline-compat', action='store_true', help='Use labeled setup adjustments for supported tasks only')
    parser.add_argument('--live-judge', action='store_true', help='Send official grader requests to the explicitly configured dedicated judge')
    parser.add_argument('--online-proxy', help='Explicit credential-free HTTP proxy for the online-only HTTPS lane')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--tasks', nargs='+')
    mode.add_argument('--child', help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.root, args.disk, args.usr, args.output = [p.resolve() for p in (args.root, args.disk, args.usr, args.output)]
    if args.child:
        status = args.output / 'status.json'
        row = json.loads(status.read_bytes())
        try:
            return probe(args, args.output, row)
        except Exception as exc:
            # Only persist the category: upstream exceptions can include commands and credentials.
            row.pop('wait_score', None)
            row.pop('done', None)
            row['exception'] = type(exc).__name__
            if any(row.get('model_calls', {}).values()):
                row['exception'] = 'judge_incomplete' if 'judge_id' in row else 'model_service_required'
            if 'Setup command transport failed' in str(exc):
                row['exception'] = 'setup_transport'
            save(status, row)
            if 'judge_id' in row:
                return 1  # Do not serialize grader exceptions, inputs or invalid responses.
            raise
    lane = 'online' if args.online_proxy else 'offline'
    ids = select(args.tasks, lane)
    if args.trace_grading and (lane != 'offline' or args.sites_dir or args.live_judge or not set(ids) <= effects.TARGETS.keys()
                               or any((task == '061') != args.offline_compat for task in ids)):
        parser.error('--trace-grading requires strict 003/004/053/054 or separate --offline-compat 061')
    args.judge_config = None
    if args.live_judge:
        if (lane != 'offline' or not set(ids) <= judge.TASKS or args.offline_compat or
                any((task in judge.WEB_TASKS) != bool(args.sites_dir) for task in ids)):
            parser.error('--live-judge requires 035/077/079 with --sites-dir or 087/090 without it')
        try:
            args.judge_config = judge.configuration(os.environ)
        except ValueError as exc:
            parser.error(str(exc))
    if args.mirror_site_images and not (args.online_proxy and args.sites_dir and set(ids) <= net.IMAGE_TASKS):
        parser.error('--mirror-site-images is restricted to online 016/036/039 with --sites-dir')
    if args.online_proxy:
        net.endpoint(args.online_proxy)
        if args.offline_compat or args.mirror_images or args.mirror_streams:
            parser.error('online probes cannot reuse offline compatibility profiles')
    if any(i in web.SITES and web.hosted.SITES.intersection(web.SITES[i]) for i in ids) and not args.sites_dir:
        parser.error('hosted tasks require --sites-dir')
    if args.online_proxy and any(i in web.SITES for i in ids) and not args.sites_dir:
        parser.error('online tasks with mock sites require --sites-dir')
    if args.mirror_streams:
        if not args.sites_dir or not set(ids) <= web.TASK_STREAMS.keys():
            parser.error('--mirror-streams requires --sites-dir and only ' + '/'.join(web.TASK_STREAMS))
        args.mirror_images = True
    if args.mirror_images and not args.sites_dir:
        parser.error('--mirror-images requires --sites-dir')
    if args.sites_dir:
        if args.offline_compat or not set(ids) <= web.SITES.keys():
            parser.error('isolated website probes require only mapped tasks and no --offline-compat')
        args.sites_dir = args.sites_dir.resolve()
    if '082' in ids and (ids != ['082'] or not args.sites_dir or args.mirror_images):
        parser.error('082 requires a separate offline batch with --sites-dir and no mirrors')
    use_libero = args.offline_compat and ids == ['064']
    if args.offline_compat and not use_libero and not set(ids) <= compat.COMMANDS.keys():
        parser.error('offline compatibility probes are limited to ' + ', '.join(sorted(compat.COMMANDS)))

    args.assets = (args.assets or args.root / 'cache/osworld_v2_assets').resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / 'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    hashes = verify_release(args.root)
    verify_disk(args.disk)
    release = json.loads((args.root / 'benchmark_releases/osworld-v2.1.json').read_bytes())
    index = asset_index(json.loads(args.assets.with_name(args.assets.name + '.index.json').read_bytes()),
                        release['assets']['commit'])
    paths = [Path(__file__), Path(sys.modules[OsworldV21Runtime.__module__].__file__),
             Path(sys.modules[OsworldV21Runtime.__base__.__module__].__file__), args.usr / 'bin/qemu-system-x86_64']
    if args.trace_grading:
        paths.append(Path(effects.__file__))
    if '082' in ids:
        paths.append(Path(aws.__file__))
    if args.online_proxy:
        paths.append(Path(net.__file__))
    if args.offline_compat:
        paths.append(Path(libero.__file__ if use_libero else compat.__file__))
    if args.sites_dir or args.offline_compat:
        paths.append(Path(web.__file__))
    if args.sites_dir:
        paths.extend(web.verify_builds(args.sites_dir, {site for i in ids for site in web.SITES[i]}))
    if args.mirror_images or args.mirror_site_images:
        paths.extend(sorted(web.verified_images(args.assets, index).values()))
    if args.mirror_streams:
        paths.extend(sorted({path for task in ids for path in web.verified_streams(args.assets, index, task).values()}))
    digest = hashlib.sha256(f'guest-ram:{args.memory_gib};images:{args.mirror_images or args.mirror_site_images};streams:{args.mirror_streams}'.encode())
    for path in paths:
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    digest.update(f'lane:{lane};proxy:{args.online_proxy or ""}'.encode())
    if args.judge_config:
        digest.update(Path(judge.__file__).read_bytes())
        digest.update(judge.identity(args.judge_config).encode())
    fingerprint = digest.hexdigest()
    rows = {}
    pending = []
    for task in ids:
        try:
            if task == '082':
                aws.verify_media(args.root)
            elif use_libero:
                libero.verify_media(args.root)
            elif args.offline_compat:
                compat.verify_inputs(args.root, task)
            task_path(args.root, hashes, v21.PREFIX + task)
            # 007's official HITL variant reads a sibling folder, not task_007/.
            prefix = 'task_007_hitl/' if task == '007' else f'task_{task}/'
            matches = [name for name in index if name.startswith(prefix)]
            # 092, 093 and 095 launch applications without task-specific input files.
            if not matches and task not in ('092', '093', '095') and not (args.sites_dir and task in web.INLINE_STATE):
                raise ValueError('no task-specific manifest entries')
            for name in matches:
                verify_asset(args.assets / name, *index[name])
            pending.append(task)
        except (OSError, ValueError, compat.RuntimeOperationError) as exc:
            rows[task] = dict(task=task, stage='assets', error=type(exc).__name__)
    summary = dict(release=v21.COMMIT, transport='local-kvm', model=None, requested=ids, results=rows,
                   memory_gib=args.memory_gib)
    summary['setup_profile'] = compat.PROFILE if args.offline_compat else 'strict'
    if use_libero:
        summary['setup_profile'] = libero.PROFILE
    if args.sites_dir:
        summary['setup_profile'] = web.STREAM_PROFILE if getattr(args, 'mirror_streams', False) else (web.IMAGE_PROFILE if args.mirror_images else web.PROFILE)
    if ids == ['082']:
        summary['setup_profile'] = aws.PROFILE
    summary['lane'] = lane
    if args.online_proxy:
        summary['setup_profile'] = net.SITE_IMAGES if args.mirror_site_images else net.PROFILE
    if args.judge_config:
        summary['setup_profile'] = judge.profile(summary['setup_profile'])
        summary['judge_id'] = judge.identity(args.judge_config)
    check_output_lane(args.output, lane, summary['setup_profile'], summary.get('judge_id'))
    save(args.output / 'summary.json', summary)
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        jobs = {pool.submit(run_one, args, i, fingerprint): i for i in pending}
        for job in concurrent.futures.as_completed(jobs):
            task = jobs[job]
            row = rows[task] = job.result()
            save(args.output / 'summary.json', summary)
            print(task, row['stage'], row.get('error', ''), row.get('wait_score'), row['seconds'], flush=True)
    return int(any(r['stage'] != 'complete' or r.get('error') for r in rows.values()))


if __name__ == '__main__':
    raise SystemExit(main())
