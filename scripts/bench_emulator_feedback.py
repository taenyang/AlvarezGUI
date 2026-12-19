"""Synchronized eight-device feedback test on disposable AndroidWorld emulators.

Prepare native controls (including a synthetic SMS draft), then drive the real
runtime through pause/resume, tap, first observation and one official score.
No platform, model, or physical device is used. Keep all evidence in --output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

from alvarezgui.node_agent.android_world_tasks import task_registry
from alvarezgui.node_agent.docker_emulator import DockerEmulatorConfig, DockerEmulatorRuntime

if __package__:
    from .audit_emulator_feedback import TASKS, capture, compare, control, millis, prepare, state, tap, think
    from .bench_docker_emulator import pss_mib
else:
    from audit_emulator_feedback import TASKS, capture, compare, control, millis, prepare, state, tap, think
    from bench_docker_emulator import pss_mib

MIX = ('photo', 'wifi', 'bluetooth', 'sms', 'photo', 'wifi', 'bluetooth', 'video')


def draft(runtime, sid, folder, instruction):
    match = re.fullmatch(r'Send a text message using Simple SMS Messenger to (\+?\d+) with message: (.+)',
                         instruction.splitlines()[0])
    if not match:
        raise ValueError('unexpected synthetic SMS goal')
    number, body = match.groups()
    # Only run in the private, freshly restored emulator. Pre-fill the compose
    # screen; sending still requires a UI tap and the official SMS validator.
    runtime._adb(sid, 'shell', f'am start -W -a android.intent.action.SENDTO -d sms:{number} '
                 f'--es sms_body {shlex.quote(body)} -p com.simplemobiletools.smsmessenger')
    time.sleep(1)
    return control(runtime, sid, folder, 'send', lambda n: n.get('resource-id', '').endswith(':id/thread_send_message'))


def passed(row):
    if 'error' in row or 'cleanup_error' in row or row.get('score') != 1:
        return False
    if row['kind'] in ('wifi', 'bluetooth'):
        return row['fresh'] and row['immediate'] == row['late'] == '0'
    if row['kind'] in ('photo', 'video'):
        return all('is_pending=0' in row[key] for key in ('immediate', 'late'))
    return row['kind'] == 'sms'


def trial(runtime, row, gate):
    sid, kind = row['sid'], row['kind']
    folder = runtime.config.state_dir / 'runs' / sid
    folder.mkdir(parents=True, exist_ok=True)
    t = time.monotonic()
    try:
        runtime.create(sid)
        row['slot'] = runtime._slot_for[sid].container_name
        row['restore_ms'] = millis(t)
        name = 'SimpleSmsSend' if kind == 'sms' else TASKS[kind]
        goal = runtime.initialize_task(sid, 'android_world', f"android_world:{name}:{row['seed']}", '')
        if kind == 'sms':
            bounds = draft(runtime, sid, folder, goal['instruction'])
        elif kind == 'photo':
            bounds = (0, 2022, 1080, 2337)  # API 33 shutter; avoid extra UI probes before the tap.
        else:
            bounds = prepare(runtime, sid, folder, kind)
        if kind in ('wifi', 'bluetooth') and state(runtime, sid, kind) != '1':
            raise RuntimeError('switch was not on at setup')
        row['bounds'] = bounds
        row['action'] = tap(bounds)
        frames = row['frames'] = [capture(runtime, sid, 'before', t)]
        runtime.pause(sid)
        row['setup_ms'] = millis(t)
        gate.wait(timeout=120)
        time.sleep(0.702)
        runtime.resume(sid)
        row['tap_start'] = time.monotonic()
        runtime.execute(sid, row['action'])
        start = time.monotonic()
        row['input_ms'] = round(1000 * (start - row['tap_start']), 1)
        frames.append(capture(runtime, sid, 'first', start))
        think(runtime, sid, True, 0.530)
        if kind == 'video':
            time.sleep(3)
            runtime.execute(sid, row['action'])
            frames.append(capture(runtime, sid, 'stop', start))
            think(runtime, sid, True, 0.530)
        row['terminate_ms'] = millis(start)
        result = runtime.execute(sid, {'type': 'terminate', 'reason': 'load-test'})
        row['scored_ms'] = millis(start)
        row['score'] = result['reward']['total']
        if kind != 'sms':
            row['immediate'] = state(runtime, sid, kind)
        time.sleep(3)
        if kind != 'sms':
            row['late'] = state(runtime, sid, kind)
        frames.append(capture(runtime, sid, 'last', start))
        if kind in ('wifi', 'bluetooth'):
            compare(folder, frames, bounds)
            row['fresh'] = frames[1]['from_last'] < frames[1]['from_before']
        for frame in frames:
            if hashlib.sha256((folder / frame['path']).read_bytes()).hexdigest() != frame['sha256']:
                raise RuntimeError('frame digest mismatch')
    except Exception as exc:
        gate.abort()
        row['error'] = f'{type(exc).__name__}: {exc}'[:300]
    finally:
        if 'slot' in row:
            try:
                runtime.destroy(sid)
            except Exception as exc:
                row['cleanup_error'] = str(exc)[:300]
        row['elapsed_ms'] = millis(t)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--template', type=Path, default=Path('var/golden-avd-cow-v1'))
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--seed', type=int, default=1000041)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error('expected positive rounds')
    task_registry()
    root = args.output.resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    size = len(MIX)
    runtime = DockerEmulatorRuntime(DockerEmulatorConfig('docker', root, elastic=True, golden_reset=True,
        template_dir=args.template.resolve(), capacity=size, max_instances=size, min_warm=2, start_limit=4))
    pool = runtime.pool
    pool.start('feedback-mixed-' + uuid.uuid4().hex)
    failures = 0
    try:
        with ThreadPoolExecutor(size) as executor, (root / 'report.jsonl').open('x') as report:
            start = time.monotonic()
            slots = list(executor.map(lambda _: pool.acquire(), MIX))
            cohort = {s.container_name for s in slots}
            for slot in slots:
                pool.release(slot, bad=False)
            print('ready ms', millis(start), 'devices', len(cohort), flush=True)
            for j in range(args.rounds):
                gate = Barrier(size)
                cases = [dict(sid=f'mix-{j}-{i}', kind=kind, seed=args.seed+j) for i, kind in enumerate(MIX)]
                start = time.monotonic()
                rows = list(executor.map(lambda row: trial(runtime, row, gate), cases))
                elapsed = millis(start)
                slots_ok = {r.get('slot') for r in rows} == cohort
                scores = [r.get('score') for r in rows]
                errors = [r for r in rows if 'error' in r or 'cleanup_error' in r]
                record = dict(iteration=j, elapsed_ms=elapsed, slots_ok=slots_ok, cases=rows, pool=pool.stats())
                if not errors and slots_ok:
                    pss = list(executor.map(pss_mib, cohort))
                    record['pss_mib'] = sum(pss) if None not in pss else None
                    starts = [r['tap_start'] for r in rows]
                    record['tap_spread_ms'] = round((max(starts) - min(starts)) * 1000, 1)
                record['failed'] = [r['sid'] for r in rows if not passed(r)]
                print(json.dumps(record), file=report, flush=True)
                print(j, elapsed, 'ms', scores, 'errors', [(r['sid'], r.get('error'), r.get('cleanup_error'))
                      for r in errors], 'fresh', [r['fresh'] for r in rows if 'fresh' in r], flush=True)
                if errors or not slots_ok or len(cohort) != size:
                    raise RuntimeError('incomplete cohort or environment error, see report')
                print('PSS MiB', record['pss_mib'], 'tap spread ms', record['tap_spread_ms'], flush=True)
                failures += len(record['failed'])
    finally:
        pool.close()
        if pool._owned():
            raise RuntimeError('temporary pool cleanup incomplete')
    if failures:
        raise SystemExit(f'{failures} incorrect scores or stale frames; see report')


if __name__ == '__main__':
    main()
