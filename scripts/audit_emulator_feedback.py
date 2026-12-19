"""Measure action -> visible feedback on a disposable Golden AVD, not a model eval.

Each requested delay gets a fresh episode. Compare the first production observe()
with later observations, with/without stopping the VM for the same mock model wait.
No platform, model or object-store calls. Screens and UI dumps stay in --output.
"""
from __future__ import annotations

import argparse
import json
import re
import time
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import unquote, urlparse

from PIL import Image, ImageChops, ImageStat

from alvarezgui.action import normalize_point
from alvarezgui.node_agent.docker_emulator import DockerEmulatorConfig, DockerEmulatorRuntime
from alvarezgui.node_agent.runtime import RuntimeOperationError

TASKS = {"wifi": "SystemWifiTurnOff", "bluetooth": "SystemBluetoothTurnOff",
         "photo": "CameraTakePhoto", "video": "CameraTakeVideo"}
clock = time.monotonic


def millis(start: float) -> float:
    return round((clock() - start) * 1000, 1)


def tap(bounds: tuple[int, ...]) -> dict:
    left, top, right, bottom = bounds
    x, y = normalize_point((left + right) / 2, (top + bottom) / 2, 1080, 2400)
    return {"type": "tap", "x": x, "y": y}


def control(runtime, sid, folder, label, match):
    # Under concurrent load uiautomator can exit without creating a file. Retry
    # only this pre-action observation, never input or scoring. Avoid stale XML.
    for attempt in range(3):
        path = f'/data/local/tmp/audit-{uuid.uuid4().hex}.xml'
        try:
            runtime._adb(sid, 'shell', 'uiautomator', 'dump', path, timeout=15)
            xml = runtime._adb(sid, 'exec-out', 'cat', path, timeout=5)
            root = ET.fromstring(xml)
            break
        except (ET.ParseError, RuntimeOperationError) as exc:
            (folder / f'{label}-retry-{attempt}.txt').write_text(str(exc)[:300])
            if attempt == 2:
                raise
            time.sleep(0.5)
    (folder / f'{label}.xml').write_bytes(xml)
    nodes = [n for n in root.iter('node') if match(n)]
    if len(nodes) != 1 or nodes[0].get('enabled') != 'true':
        raise ValueError(f'{sid}: expected one enabled {label}, got {len(nodes)}; see {folder}')
    return tuple(map(int, re.findall(r'\d+', nodes[0].attrib['bounds'])))


def prepare(runtime, sid, folder, kind):
    def launch(*args):
        result = runtime._adb(sid, 'shell', 'am', 'start', '-W', '-a', *args)
        if b'Status: ok' not in result:
            raise RuntimeError(result[:250])
        time.sleep(1)

    if kind == 'wifi':
        launch('android.settings.WIFI_SETTINGS')
    elif kind == 'bluetooth':
        runtime._adb(sid, 'shell', 'cmd', 'statusbar', 'expand-notifications')
        time.sleep(1)
        return control(runtime, sid, folder, 'tile', lambda n: n.get('text') == 'Bluetooth')
    elif kind == 'video':
        launch('android.media.action.VIDEO_CAMERA', '-n', 'com.android.camera2/com.android.camera.CameraLauncher')
    if kind in ('photo', 'video'):
        return control(runtime, sid, folder, 'shutter', lambda n: n.get('content-desc') == 'Shutter')
    return control(runtime, sid, folder, 'switch', lambda n: n.get('checkable') == 'true'
                   and n.get('checked') == 'true' and 'Switch' in n.get('class', ''))


def state(runtime, sid, kind):
    if kind in ('wifi', 'bluetooth'):
        cmd = f'settings get global {kind}_on'
    else:
        collection = 'images' if kind == 'photo' else 'video'
        fields = '_id:is_pending' if kind == 'photo' else '_id:is_pending:duration'
        cmd = f'content query --uri content://media/external/{collection}/media --projection {fields}'
    return runtime._adb(sid, 'shell', cmd).decode().strip()


def capture(runtime, sid, label, start):
    begin = millis(start)
    obs = runtime.observe(sid)
    end = millis(start)
    if (obs['screen_width'], obs['screen_height']) != (1080, 2400):
        raise RuntimeError('unexpected screen dimensions')
    return dict(label=label, begin_ms=begin, end_ms=end, package=obs.get('foreground_package'),
                path=Path(unquote(urlparse(obs['image_uri']).path)).name, sha256=obs['screen_hash'])


def compare(folder, frames, bounds):
    def crop(frame):
        with Image.open(folder / frame['path']) as image:
            return image.crop(bounds).convert('RGB')

    before, after = crop(frames[0]), crop(frames[-1])
    for frame in frames:
        image = crop(frame)
        for key, ref in [('from_before', before), ('from_last', after)]:
            frame[key] = round(sum(ImageStat.Stat(ImageChops.difference(image, ref)).mean) / 3, 2)


def think(runtime, sid, paused, seconds):
    if paused:
        runtime.pause(sid)
    time.sleep(seconds)
    if paused:
        runtime.resume(sid)


def early_photo(runtime, sid, seed, paused, delay):
    """Tap the API 33 camera shutter and terminate without any intervening probes.

    Use the two recorded v16 inference durations, not its unknown tap coordinates.
    Inspect MediaStore after scoring, never re-grade the same episode.
    """
    runtime.initialize_task(sid, 'android_world', f'android_world:CameraTakePhoto:{seed}', '')
    before = capture(runtime, sid, 'start', clock())
    think(runtime, sid, paused, 0.702)
    action = {'type': 'tap', 'x': 500, 'y': 908}
    runtime.execute(sid, action)
    start = clock()
    time.sleep(delay / 1000)
    first = capture(runtime, sid, 'first', start)
    think(runtime, sid, paused, 0.530)
    terminate_ms = millis(start)
    reward = runtime.execute(sid, {'type': 'terminate', 'reason': 'audit'})['reward']
    scored_ms = millis(start)
    immediate = state(runtime, sid, 'photo')
    time.sleep(3)
    late = state(runtime, sid, 'photo')
    return dict(sid=sid, task='CameraTakePhoto', seed=seed, paused=paused, delay_ms=delay,
                frames=[before, first], terminate_ms=terminate_ms, scored_ms=scored_ms, score=reward['total'],
                immediate=immediate, late=late, action=action)


def episode(runtime, kind, seed, delay, paused, wait, sid):
    folder = runtime.config.state_dir / 'runs' / sid
    folder.mkdir(exist_ok=True, parents=True)
    name = TASKS[kind]
    runtime.initialize_task(sid, 'android_world', f'android_world:{name}:{seed}', '')
    bounds = prepare(runtime, sid, folder, kind)
    action = tap(bounds)
    initial = state(runtime, sid, kind)
    if kind in ('wifi', 'bluetooth') and initial != '1':
        raise ValueError(f'{kind} initial state: {initial!r}')
    frames = [capture(runtime, sid, 'before', clock())]
    think(runtime, sid, paused, wait)
    t = clock()
    runtime.execute(sid, action)
    start = clock()
    time.sleep(delay / 1000)
    frames.append(capture(runtime, sid, 'first', start))
    # Do not run diagnostic adb commands between first observe and pause.
    pause_at = millis(start)
    think(runtime, sid, paused, wait)
    resumed = clock()
    frames.append(capture(runtime, sid, 'after_think', start))
    samples = []
    for offset in (0, 1, 2):
        if offset:
            time.sleep(max(0, resumed + offset - clock()))
            frames.append(capture(runtime, sid, f'after_think_{offset}s', start))
        value = state(runtime, sid, kind)
        samples.append(dict(at_ms=millis(start), value=value))
    if kind == 'video':
        runtime.execute(sid, action)
        time.sleep(2)
        stop = capture(runtime, sid, 'stop', start)
    reward = runtime.execute(sid, {'type': 'terminate', 'reason': 'audit'})['reward']
    final = state(runtime, sid, kind)
    compare(folder, frames, bounds)
    if kind == 'video':
        frames.append(stop)
    return dict(sid=sid, task=name, seed=seed, delay_ms=delay, paused=paused, wait_s=wait,
                slot=runtime._slot_for[sid].container_name, bounds=bounds, action=action,
                action_ms=round((start-t)*1000, 1), pause_at_ms=pause_at,
                resumed_ms=round((resumed-start)*1000, 1), frames=frames, initial=initial,
                samples=samples, final=final, score=reward['total'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--template', type=Path, default=Path('var/golden-avd-cow-v1'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tasks', nargs='+', choices=TASKS, default=list(TASKS))
    parser.add_argument('--delays', nargs='+', type=int, default=[0, 100, 300, 500, 1000, 2000])
    parser.add_argument('--seed', type=int, default=1000001)
    parser.add_argument('--wait', type=float, default=0.603)
    parser.add_argument('--early-photo', action='store_true',
                        help='only run tap → observe → terminate, using 702/530 ms inference waits')
    args = parser.parse_args()
    if args.early_photo:
        args.tasks = ['photo']
    if min(args.delays) < 0 or not 0 < args.wait <= 60:
        parser.error('invalid delay or inference wait')
    root = args.output.resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    runtime = DockerEmulatorRuntime(DockerEmulatorConfig('docker', root, elastic=True, golden_reset=True,
        template_dir=args.template.resolve(), min_warm=0, capacity=1, max_instances=1))
    pool = runtime.pool
    pool.start('feedback-audit-' + uuid.uuid4().hex)
    try:
        with (root / 'report.jsonl').open('x') as out:
            for j, delay in enumerate(args.delays):
                for kind in args.tasks:
                    for paused in (bool(j % 2), not bool(j % 2)):
                        sid = f'{kind}-{j}-{delay}-{int(paused)}'
                        runtime.create(sid)
                        try:
                            if args.early_photo:
                                row = early_photo(runtime, sid, args.seed, paused, delay)
                            else:
                                row = episode(runtime, kind, args.seed, delay, paused, args.wait, sid)
                            print(json.dumps(row), file=out, flush=True)
                            print(sid, row['score'], row['frames'][1], flush=True)
                        except Exception:
                            slot = runtime._slot_for.get(sid)
                            if slot:
                                result = runtime._docker('logs', '--tail', '100', slot.container_name, check=False)
                                (root / f'{sid}.log').write_bytes((result.stdout or b'') + (result.stderr or b''))
                            raise
                        finally:
                            runtime.destroy(sid)
    finally:
        pool.close()
        if pool._owned():
            raise RuntimeError('audit container cleanup incomplete')


if __name__ == '__main__':
    main()
