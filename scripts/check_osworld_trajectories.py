"""Replay fixed GUI traces on fresh desktops. No queue/model requests or Drive tasks.

Upstream uses DesktopEnv.reset/step/evaluate with a cold, loopback-only Docker guest.
The other arms use separate template clones. This compares runners, not leaderboard scores.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import os
import shutil
import tempfile
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote, urlsplit

from PIL import Image, ImageChops

from alvarezgui.action import scale_action_to_screen, validate_action
from alvarezgui.config import Settings
from alvarezgui.node_agent import osworld_tasks as ow
from alvarezgui.node_agent.factory import runtime_from_settings
from alvarezgui.node_agent.osworld import OsworldRuntime, _guest_commands

if __package__:
    from .bench_osworld import check_volumes_removed, graceful_stop, preflight
else:
    from bench_osworld import check_volumes_removed, graceful_stop, preflight


ARMS = ('upstream', 'reference', 'fast')


def key(*keys):
    return dict(type='hotkey', keys=list(keys))


def text(value):
    return dict(type='text', text=value)


SAVE = key('ctrl', 's')
HOME = key('ctrl', 'home')
ENTER = dict(type='enter')
# The same actions, without consulting pixels, are replayed in all arms. A
# deliberate no-edit control must not receive credit for an unchanged setting.
TRACES = {
    '3ef2b351': [HOME, key('ctrl', 'e'), SAVE],
    'd52d6308': [key('tab')],
    '0ed39f63': [key('ctrl', 'h'), key('ctrl', 'a'), text('text'), key('tab'),
                 text('test'), key('ctrl', 'alt', 'enter'), key('esc'), SAVE],
    '2cd43775': [key('esc'), dict(type='terminate')],
    'ecc2413d': [key('ctrl', 'end'), key('ctrl', 'enter'), SAVE],
    'ec71221e': [HOME, key('down'), key('home'), *[key('shift', 'down') for _ in range(9)],
                 key('tab'), SAVE],
    'f9be0997': [key('winleft', 'v'), dict(type='tap', x=330, y=455), key('esc')],
    # Exercise scroll and context menus without performing the requested
    # freeze/filter. These are intentional negative controls, not solutions.
    '4188d3a4': [HOME, key('down'), key('alt', 'v'), key('esc'),
                 dict(type='scroll', x=500, y=500, dy=4), HOME, SAVE],
    'a746add2': [key('esc'), key('shift', 'f10'), key('esc'), dict(type='right_click', x=500, y=500), key('esc')],
    'a097acff': [key('ctrl', 'shift', 's'), key('ctrl', 'a'), text('/home/user/Desktop/pre.pptx'),
                 ENTER, ENTER],
    '6a33f9b9': [key('ctrl', 'a'), key('ctrl', 'm'), SAVE],
    'e0df059f': [key('winleft', 'e'), key('ctrl', 'l'), text('/home/user/Desktop'), ENTER,
                 key('ctrl', 'a'), key('f2'), key('ctrl', 'a'), text('todo_list_Jan_2'), ENTER],
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fixtures(task):
    for step in task['config']:
        if step['type'] == 'download':
            for f in step['parameters']['files']:
                yield f['url'], f"{uuid.uuid5(uuid.NAMESPACE_URL, f['url'])}_{Path(f['path']).name}"
    expected = task['evaluator'].get('expected') or {}
    if expected.get('type') == 'cloud_file':
        yield expected['path'], expected['dest']


def prepare_assets(config, tasks, assets):
    assets.mkdir(parents=True, exist_ok=True)
    manifest = assets / 'manifest.json'
    hashes = json.loads(manifest.read_text()) if manifest.exists() else {}
    runtime = OsworldRuntime(config)
    try:
        for task in tasks:
            for url, name in fixtures(task):
                if not url.startswith('https://huggingface.co/datasets/xlangai/ubuntu_osworld_file_cache/') or Path(name).name != name:
                    raise ValueError('unexpected fixture')
                ident = sha(url.encode())
                path = assets / ident
                if ident not in hashes:
                    if manifest.exists() or path.exists():
                        raise ValueError('incomplete fixture manifest; use a new assets directory')
                    runtime._fetch(url, path)
                    hashes[ident] = sha(path.read_bytes())
                if sha(path.read_bytes()) != hashes[ident]:
                    raise ValueError(f'changed fixture {name}')
        if not manifest.exists():
            with manifest.open('x') as f:
                json.dump(hashes, f, indent=2)
    finally:
        runtime._session.close()
    return hashes


def attach_upstream(runtime, sid, cache):
    # Avoid the upstream provider's public port bindings. Only the fresh VM
    # lifecycle is supplied locally; the controllers and evaluation are native.
    cls = ow.upstream_module('desktop_env.desktop_env').DesktopEnv
    env = cls.__new__(cls)
    port = runtime._port_for[sid]
    env.provider = SimpleNamespace(start_emulator=lambda *_: None, stop_emulator=lambda *_: None,
                                   get_ip_address=lambda _: f'127.0.0.1:{port}:{port+1}:0:{port+2}')
    env.path_to_vm = str(runtime.config.vm_image)
    env.provider_name, env.os_type, env.cache_dir_base = 'docker', 'Ubuntu', str(cache)
    env.screen_width, env.screen_height = runtime.config.screen
    env.client_password = os.environ.get('ALVAREZ_OSWORLD_GUEST_PASSWORD', 'password')
    env.disable_key_autorepeat, env.recording_update, env.vm_secret_mounts = True, 'off', []
    env.enable_proxy = env.current_use_proxy = env.is_environment_used = False
    env.require_a11y_tree = env.require_terminal = False
    env.headless, env._traj_no, env.action_space, env.action_history = True, -1, 'pyautogui', []
    env._start_emulator()
    # A failed non-idempotent HTTP action must be visible, not a scored miss.
    execute = env.controller.execute_python_command

    def checked(command):
        reply = execute(command)
        if not reply or reply.get('returncode') != 0:
            raise RuntimeError('upstream action failed')
        return reply

    env.controller.execute_python_command = checked
    return env


def local_frame(runtime, sid):
    obs = runtime.observe(sid)
    if sid not in runtime._reference_timing and sid not in runtime._desktops:
        raise RuntimeError('Desktop Agent capture fallback')
    return Path(unquote(urlsplit(obs['image_uri']).path)).read_bytes()


def save_frame(payload, path):
    with Image.open(io.BytesIO(payload)) as im:
        if im.size != (1920, 1080):
            raise RuntimeError('unexpected resolution')
        im.convert('RGB').resize((480, 270)).save(path)
    return sha(payload)


def document_parts(path):
    """Hash document XML separately from ZIP timestamps and application metadata."""
    if not path.is_file() or not zipfile.is_zipfile(path):
        return {}
    with zipfile.ZipFile(path) as package:
        return {name: sha(package.read(name)) for name in sorted(package.namelist())
                if name in ('word/document.xml', 'content.xml', 'xl/workbook.xml')
                or (name.startswith(('ppt/slides/slide', 'xl/worksheets/sheet')) and name.endswith('.xml'))}


def replay(config, arm, entry, task, actions, sid, state, output, assets, delay, check):
    folder = output / task['id'][:8] / arm
    folder.mkdir(parents=True)
    upstream = arm == 'upstream'
    reference = arm == 'reference'
    runtime = OsworldRuntime(replace(config, capacity=1, state_dir=state, desktop_agent=not upstream,
                                     desktop_agent_slots=None, adaptive_settle=False,
                                     template_dir=None if upstream else config.template_dir))
    row = dict(arm=arm, task=entry, sid=sid, stage='boot', frames=[], actions=[], pointer=[])
    runtime_action = runtime._desktop_action
    agent_inputs = []

    def record_action(sandbox_id, pixels):
        agent_inputs.append(pixels.copy())
        return runtime_action(sandbox_id, pixels)

    runtime._desktop_action = record_action
    volumes = set()
    try:
        check()
        start = time.monotonic()
        runtime.create(sid, reference_timing=reference)
        row['boot_s'] = round(time.monotonic() - start, 3)
        name = runtime._container_name(sid)
        fmt = '{{range .Mounts}}{{if eq .Type "volume"}} {{.Name}}{{end}}{{end}}'
        volumes.update(runtime._docker('inspect', '-f', fmt, name).stdout.decode().split())
        if not upstream and sid not in runtime.restored:
            raise RuntimeError('cold boot fallback')
        if (sid in runtime._desktops) != (arm == 'fast'):
            raise RuntimeError('unexpected Desktop Agent routing')
        if reference and runtime._docker('inspect', '-f', '{{json .HostConfig.PortBindings}}', name).stdout.find(b'5001/tcp') >= 0:
            raise RuntimeError('reference guest published a Desktop Agent port')
        row['controller'] = 'desktop_agent' if arm == 'fast' else 'PythonController'
        row['stage'] = 'setup'
        cache = state / task['id'] if upstream else runtime._cache_dir(sid)
        cache.mkdir(parents=True, exist_ok=True)
        for url, filename in fixtures(task):
            shutil.copyfile(assets / sha(url.encode()), cache / filename)
        start = time.monotonic()
        if upstream:
            env = attach_upstream(runtime, sid, state)
            env.reset(task_config=copy.deepcopy(task))
            time.sleep(60)
            frame = env._get_obs()['screenshot']
        else:
            runtime.initialize_task(sid, 'osworld', 'osworld:' + entry, '', reference_timing=reference)
            if reference:
                controller = runtime._environment(sid).controller
                commands = []
                screenshots = []
                execute, capture = controller.execute_python_command, controller.get_screenshot

                def record_command(command):
                    commands.append(command)
                    return execute(command)

                def record_capture():
                    data = capture()
                    screenshots.append(sha(data) if data else None)
                    return data

                controller.execute_python_command = record_command
                controller.get_screenshot = record_capture
            frame = local_frame(runtime, sid)
            if reference and entry.startswith('vs_code/') and len(screenshots) > 1:
                # First paint may discard incomplete samples, never a post-action frame.
                row['first_paint_discarded'] = len(screenshots) - 1
                screenshots = screenshots[-1:]
        row['init_s'] = round(time.monotonic() - start, 3)
        row['frames'].append(save_frame(frame, folder / '0.png'))
        row['autorepeat'] = runtime._command(sid, ['gsettings', 'get', 'org.gnome.desktop.peripherals.keyboard', 'repeat']).strip()
        row['stage'] = 'actions'
        for i, action in enumerate(actions, 1):
            check()
            pixels = scale_action_to_screen(action, *config.screen)
            terminal = action['type'] == 'terminate'
            if arm == 'fast':
                runtime.pause(sid)
                try:
                    time.sleep(delay)
                finally:
                    runtime.resume(sid)
            else:
                time.sleep(delay)
            row['actions'].append(pixels)
            if upstream:
                command = 'DONE' if terminal else '; '.join(_guest_commands(pixels))
                obs, _, done, _ = env.step(command, 0)
                if done != terminal:
                    raise RuntimeError('unexpected upstream termination')
                frame = obs['screenshot']
            else:
                result = runtime.execute(sid, action)
                if result['reward']['invalid_action'] or result['done'] != terminal:
                    raise RuntimeError('local action refused')
                if not terminal:
                    if reference:
                        if len(commands) != i or commands[-1] != '; '.join(_guest_commands(pixels)):
                            raise RuntimeError('reference controller received a different action')
                    elif agent_inputs != row['actions']:
                        raise RuntimeError('agent received different pixel-space actions')
                    frame = local_frame(runtime, sid)
            if not terminal:
                row['frames'].append(save_frame(frame, folder / f'{i}.png'))
                if 'x' in pixels:
                    pos = runtime._command(sid, ['python', '-c', 'import pyautogui; print(*pyautogui.position())'])
                    row['pointer'].append(dict(step=i, xy=list(map(int, pos.split()))))
        if reference:
            if screenshots != row['frames'] or agent_inputs:
                raise RuntimeError('reference observation did not come from PythonController')
            row['reference_captures'] = len(screenshots)
            row['reference_inputs'] = len(commands)
        row['stage'] = 'grade'
        check()
        if upstream:
            time.sleep(20)
            score = float(env.evaluate())
        else:
            if not terminal:
                result = runtime.finish_at_step_limit(sid)
            score = result['reward']['total']
        row['score'] = score
        row['termination'] = 'terminate' if terminal else 'max_steps'
        result_spec = task['evaluator']['result']
        if result_spec.get('dest'):
            path = cache / result_spec['dest']
            row['artifact_sha256'] = sha(path.read_bytes()) if path.is_file() else None
            row['document_parts'] = document_parts(path)
        row['stage'] = 'complete'
    except Exception as exc:
        row['error'] = type(exc).__name__
        row['detail'] = str(exc).split('http://')[0].split('https://')[0][:160]
    finally:
        try:
            if sid in runtime._sandboxes:
                runtime.destroy(sid)
            if runtime._docker('ps', '-aq', '--filter', 'name=' + runtime._container_name(sid) + '$').stdout.strip():
                raise RuntimeError(f'leftover container {sid}')
            check_volumes_removed(runtime, volumes)
            row['volumes_removed'] = len(volumes)
        finally:
            runtime._session.close()
    return row


def differences(output, key, left, right):
    if any(r['stage'] != 'complete' for r in (left, right)):
        return None
    if left['actions'] != right['actions'] or len(left['frames']) != len(right['frames']):
        raise ValueError('trajectory mismatch')
    changes = []
    for i in range(len(left['frames'])):
        frames = []
        for row in (left, right):
            with Image.open(output / key / row['arm'] / f'{i}.png') as im:
                frames.append(im.convert('L'))
        changes.append(round(sum(ImageChops.difference(*frames).histogram()[16:]) / 1296, 3))
    row = dict(score_delta=round(right['score'] - left['score'], 8), changed_pct=changes)
    if left.get('pointer') or right.get('pointer'):
        row['pointer_match'] = left.get('pointer') == right.get('pointer')
    if left.get('artifact_sha256') or right.get('artifact_sha256'):
        row['artifact_match'] = left.get('artifact_sha256') == right.get('artifact_sha256')
    if left.get('document_parts') or right.get('document_parts'):
        row['document_parts_match'] = left.get('document_parts') == right.get('document_parts')
    return row


def summarize(report):
    """Keep missing trials, score differences and visual differences separate."""
    summary = {'tasks': len(report), 'arms': {}, 'vs_upstream': {}}
    for arm in ARMS:
        runs = [item['runs'][arm] for item in report]
        complete = [r for r in runs if r['stage'] == 'complete']
        summary['arms'][arm] = dict(complete=len(complete),
            scores=[r['score'] if r['stage'] == 'complete' else None for r in runs],
            volumes_removed=sum(r['volumes_removed'] for r in runs))
        if arm == 'upstream':
            continue
        pairs = [(x['key'], x['comparisons'][arm]) for x in report if x['comparisons'][arm] is not None]
        changed = [v for _, diff in pairs for v in diff['changed_pct'][1:]]
        summary['vs_upstream'][arm] = dict(
            comparable=len(pairs), score_mismatch=[k for k, diff in pairs if diff['score_delta']],
            incomplete=[x['key'] for x in report if x['comparisons'][arm] is None],
            initial_under_1pct=sum(diff['changed_pct'][0] < 1 for _, diff in pairs),
            action_frames=len(changed), action_frames_under_1pct=sum(v < 1 for v in changed),
            action_frames_over_5pct=sum(v > 5 for v in changed),
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env-file', type=Path, default=Path('var/osworld.env'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--assets', type=Path)
    parser.add_argument('--tasks', nargs='+', choices=TRACES, default=list(TRACES))
    parser.add_argument('--parallel', type=int, choices=range(1, 5), default=2, help='number of triples')
    parser.add_argument('--port-base', type=int, default=29700)
    parser.add_argument('--delay-ms', type=int, default=650, help='simulated decision time')
    args = parser.parse_args()
    if len(set(args.tasks)) != len(args.tasks) or not 0 <= args.delay_ms <= 10000:
        parser.error('duplicate tasks or invalid delay')
    settings = Settings(_env_file=('.env', args.env_file))
    if settings.runtime_backend != 'osworld':
        parser.error('requires OSWorld')
    config = runtime_from_settings(settings).config
    if not config.template_dir or config.screen != (1920, 1080):
        parser.error('requires the pinned 1080p template')
    workers = 3 * min(len(args.tasks), args.parallel)
    if set(range(args.port_base, args.port_base + 3 * workers)).intersection(
            range(config.port_base, config.port_base + 3 * config.capacity)):
        parser.error('worker ports overlap')
    os.environ['ALVAREZ_OSWORLD_TASKS_DIR'] = str(config.tasks_dir)
    ow.upstream_module('desktop_env.desktop_env')
    catalog = ow._task_sets()['osworld-eval-verified']['tasks']
    cases = {}
    for key in args.tasks:
        entry, = [t['app_image'][8:] for t in catalog if t['app_image'].split('/')[1].startswith(key)]
        task = ow.load_task(str(config.tasks_dir), *entry.split('/'))
        if ow.requires_drive(task) or task.get('proxy') or entry not in ow.no_drive_tasks():
            parser.error('requires non-Drive, non-proxy tasks')
        cases[key] = entry, task, [validate_action(a, 'desktop') for a in TRACES[key]]
    output = args.output.resolve()
    output.mkdir(parents=True, mode=0o700)
    assets = args.assets or output / 'assets'
    hashes = prepare_assets(config, [c[1] for c in cases.values()], assets)
    runtime = OsworldRuntime(config)
    try:
        image = runtime._validated_template_image(config.template_dir)
    finally:
        runtime._session.close()
    inputs = dict(delay_ms=args.delay_ms, assets=hashes, actions={k: c[2] for k, c in cases.items()}, image=image)
    (output / 'inputs.json').write_text(json.dumps(inputs, indent=2))
    report = []
    with graceful_stop() as check, (output / 'results.jsonl').open('x') as log:
        for start in range(0, len(cases), args.parallel):
            check()
            batch = args.tasks[start:start + args.parallel]
            preflight(args.port_base, len(batch) * 3, config.memory)
            tag = 'bench-' + uuid.uuid4().hex[:12]
            with tempfile.TemporaryDirectory(dir='var', prefix='ow-bench-') as tmp, ThreadPoolExecutor(workers) as pool:
                futures = {}
                for key in batch:
                    for arm in ARMS:
                        j = len(futures)
                        sid = f'{tag}-{j}'
                        cfg = replace(config, port_base=args.port_base + j * 3)
                        futures[key, arm] = pool.submit(replay, cfg, arm, *cases[key], sid,
                                                        Path(tmp).resolve() / sid, output, assets,
                                                        args.delay_ms / 1000, check)
                for key in batch:
                    rows = {arm: futures[key, arm].result() for arm in ARMS}
                    item = dict(key=key, runs=rows, comparisons={arm: differences(output, key, rows['upstream'], rows[arm])
                                                              for arm in ('reference', 'fast')})
                    print(json.dumps(item), file=log, flush=True)
                    print(key, [r.get('score', r.get('error')) for r in rows.values()], flush=True)
                    report.append(item)
    summary = summarize(report)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    if any(row['incomplete'] for row in summary['vs_upstream'].values()):
        raise SystemExit('Incomplete triples; inspect results.jsonl (not zeros)')
    if any(row['score_mismatch'] for row in summary['vs_upstream'].values()):
        raise SystemExit('Score differences; inspect results.jsonl')


if __name__ == '__main__':
    main()
