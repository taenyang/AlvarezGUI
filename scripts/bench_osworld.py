"""Benchmark fresh OSWorld template clones on a local Linux Docker host, without the queue or model."""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import statistics
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path
from urllib.parse import unquote, urlsplit

from dotenv import dotenv_values

from alvarezgui.config import Settings
from alvarezgui.node_agent import osworld_tasks as ow
from alvarezgui.node_agent.factory import runtime_from_settings
from alvarezgui.node_agent.osworld import OsworldRuntime
from alvarezgui.node_agent.osworld_template import OVERLAY_TMPFS_MIB

if __package__:
    from .osworld_hotset import OFFICE, load_hotset, warm_base
else:
    from osworld_hotset import OFFICE, load_hotset, warm_base

# Opens Impress with no fixture downloads, account setup or external sites.
TASK = "osworld:libreoffice_impress/2cd43775-7085-45d8-89fa-9e35c0a915cf"
# Pinned, non-Drive smoke cases. Some fetch official fixtures; none need live web pages.
MIXED = (
    'libreoffice_impress/2cd43775', 'vs_code/eabc805a', 'vlc/7882ed6e', 'multi_apps/69acbb55',
    'libreoffice_calc/d681960f', 'thunderbird/a10b69e1', 'libreoffice_writer/6a33f9b9', 'os/94d95f96',
    'gimp/58d3eeeb', 'chrome/480bcfea', 'libreoffice_impress/0f84bef9', 'vs_code/ea98c5d7',
    'vlc/cb130f0d', 'libreoffice_calc/2bd59342', 'libreoffice_writer/f178a4a9', 'gimp/2e6f678f',
)
MIB = 2**20
EDITOR_TEXT = 'OSWorld X11 | Test? (a+b) #1!'
EDITOR_ACTIONS = (
    {'type': 'text', 'text': EDITOR_TEXT},
    {'type': 'hotkey', 'keys': ['ctrl', 'a']},
    {'type': 'text', 'text': 'Replacement line 2'},
    {'type': 'right_click', 'x': 500, 'y': 500},
    {'type': 'hotkey', 'keys': ['escape']},
    {'type': 'hotkey', 'keys': ['ctrl', 's']},
)
# Click beyond the end of a line at the same screen position before and after
# scrolling. The two saved edits identify the rows that actually received input.
SCROLL_LINES = tuple(f'Row {i:03d} ' + 'X' * (i % 37 + 1) for i in range(160))
SCROLL_ACTIONS = (
    {'type': 'tap', 'x': 500, 'y': 500},
    {'type': 'text', 'text': ' first'},
    {'type': 'scroll', 'x': 500, 'y': 500, 'dy': 5},
    {'type': 'tap', 'x': 500, 'y': 500},
    {'type': 'text', 'text': ' second'},
    {'type': 'scroll', 'x': 500, 'y': 500, 'dy': -12},
    {'type': 'hotkey', 'keys': ['ctrl', 's']},
)


def open_editor(runtime, sid, *, scroll=False):
    path = f'/tmp/editor-{sid}.txt'
    if scroll:
        local = runtime.config.state_dir / f'{sid}.txt'
        local.write_text('\n'.join(SCROLL_LINES) + '\n')
        runtime._upload(sid, path, local)
    else:
        runtime._command(sid, ['touch', path])
    runtime._post(sid, '/setup/launch', {'command': ['gedit', path], 'shell': False})
    deadline = time.monotonic() + 30
    while sid not in runtime._command(sid, ['wmctrl', '-l']):
        if time.monotonic() >= deadline:
            raise RuntimeError(f'editor window not ready on {sid}')
        time.sleep(.2)
    runtime._command(sid, ['wmctrl', '-r', sid, '-b', 'add,maximized_vert,maximized_horz'])
    time.sleep(.7)


def check_editor(runtime, sid, frames):
    from PIL import Image, ImageChops

    if runtime._guest_file(sid, f'/tmp/editor-{sid}.txt') != b'Replacement line 2\n':
        raise RuntimeError(f'editor save mismatch on {sid}')
    # Check the *first* observation following each action; no extra frame wait.
    # Compare editor body and menu regions, excluding title, status and clock.
    images = []
    for path in frames:
        with Image.open(path) as frame:
            images.append(frame.convert('RGB'))
    w, h = images[0].size
    body = (90, 73, w // 2, h // 3)  # pinned 1080p gedit first line starts at y=74
    menu = (w // 2, h // 2, 3 * w // 4, 4 * h // 5)

    def changed(i, j, region):
        diff = ImageChops.difference(images[i].crop(region), images[j].crop(region)).convert('L')
        return sum(diff.histogram()[32:])

    changes = [changed(i, i + 1, body if i < 3 else menu) for i in range(5)]
    if min(changes[:3]) < 150 or min(changes[3:]) < 1500 or changed(3, 5, menu) > 1000:
        raise RuntimeError(f'editor repaint check failed on {sid}: {changes}')
    return changes


def check_scroll(runtime, sid, frames):
    from PIL import Image, ImageChops

    saved = runtime._guest_file(sid, f'/tmp/editor-{sid}.txt') or b''
    lines = saved.decode().splitlines()
    edits = [i for i, (a, b) in enumerate(zip(SCROLL_LINES, lines)) if a != b]
    expected = list(SCROLL_LINES)
    if len(edits) == 2:
        expected[edits[0]] += ' first'
        expected[edits[1]] += ' second'
    if len(edits) != 2 or edits[0] == 0 or saved != ('\n'.join(expected) + '\n').encode():
        raise RuntimeError(f'scroll edit mismatch on {sid}: rows {edits}')

    # A scroll must move the text, not just the pointer. Compare the first
    # observation with the next one after tapping and the original after return.
    # Stay above the edited rows and outside the gutter/current-line highlight.
    images = []
    for path in frames:
        with Image.open(path) as frame:
            images.append(frame.crop((120, 120, 650, 420)).convert('L'))

    def changed(i, j):
        return sum(ImageChops.difference(images[i], images[j]).histogram()[32:])

    down, up = changed(2, 3), changed(5, 6)
    drift, returned = changed(3, 4), changed(0, 6)
    if min(down, up) < 1500 or max(drift, returned) > 500:
        raise RuntimeError(f'scroll repaint mismatch on {sid}: {down}, {up}, {drift}, {returned}')
    return dict(edited_rows=edits, down=down, up=up, drift=drift, returned=returned)


def host() -> dict:
    # /proc/stat guest time is already included in user/nice.
    cpu = list(map(int, Path('/proc/stat').read_text().splitlines()[0].split()[1:9]))
    mem = next(line for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
    psi = {name: int(Path(f'/proc/pressure/{name}').read_text().splitlines()[0].split('total=')[1])
           for name in ('io', 'memory')}
    compact = next(line.split()[1] for line in Path('/proc/vmstat').read_text().splitlines()
                   if line.startswith('compact_stall '))
    return dict(t=time.monotonic(), available_mib=int(mem.split()[1]) / 1024, total=sum(cpu),
                idle=cpu[3], iowait=cpu[4], io_some_us=psi['io'], memory_some_us=psi['memory'],
                compact_stall=int(compact))


def interval(a: dict, b: dict) -> dict:
    elapsed = b['t'] - a['t']
    total = b['total'] - a['total']
    wait = b['iowait'] - a['iowait']
    return dict(wall_s=round(elapsed, 3), host_busy_pct=round(100 * (1 - (b['idle'] - a['idle'] + wait) / total), 2),
                host_iowait_pct=round(100 * wait / total, 2),
                host_compact_stall=b['compact_stall'] - a['compact_stall'],
                host_memory_psi_pct=round((b['memory_some_us'] - a['memory_some_us']) / 1e4 / elapsed, 2),
                host_io_psi_pct=round((b['io_some_us'] - a['io_some_us']) / 1e4 / elapsed, 2))


def thp_status(proc: Path) -> tuple[int | None, str]:
    for line in (proc / 'status').read_text().splitlines():
        if line.startswith('THP_enabled:'):
            return int(line.split()[1]), 'proc_status'
    # Old kernels expose PR_GET_THP_DISABLE only for the calling process.
    # This is pre-exec evidence from the launcher, not a live procfs reading.
    try:
        if (proc / 'root/run/ow-thp-disabled').read_text() == '1\n':
            return 0, 'launcher_prctl'
    except FileNotFoundError:
        pass
    return None, 'unavailable'


def overlay_stats(proc: Path, tmpfs: bool) -> dict:
    root = proc / 'root'
    stats = {}
    if tmpfs:
        root /= 'volatile'
        if not any(line.split()[4] == '/volatile' and ' - tmpfs ' in line
                   for line in (proc / 'mountinfo').read_text().splitlines()):
            raise RuntimeError('clone is missing the requested tmpfs overlay')
        fs = os.statvfs(root)
        if fs.f_blocks * fs.f_frsize != OVERLAY_TMPFS_MIB * MIB:
            raise RuntimeError('unexpected overlay tmpfs capacity')
        stats['overlay_free_mib'] = round(fs.f_bavail * fs.f_frsize / MIB, 2)
        if fs.f_bavail * 10 < fs.f_blocks:
            raise RuntimeError('less than 10% free on clone tmpfs; rejecting timings')
    stats['cow_mib'] = (root / 'boot.qcow2').stat().st_blocks / 2048
    return stats


def sample(pid: int, *, tmpfs: bool = False) -> dict:
    # The template entrypoint execs QEMU as PID 1. No docker exec or guest process is needed.
    proc = Path('/proc') / str(pid)
    if not (proc / 'comm').read_text().startswith('qemu-system'):
        raise RuntimeError(f'expected QEMU as container init (pid {pid})')
    rollup = (proc / 'smaps_rollup').read_text().splitlines()
    memory = {line.split()[0]: int(line.split()[1]) for line in rollup if line.startswith(('Pss:', 'AnonHugePages:'))}
    thp, thp_source = thp_status(proc)
    io = {k.rstrip(':'): int(v) for k, v in (line.split() for line in (proc / 'io').read_text().splitlines())}
    ticks = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
    cpu_s = (int(ticks[11]) + int(ticks[12])) / os.sysconf('SC_CLK_TCK')
    return dict(pss_mib=round(memory['Pss:'] / 1024, 2), **overlay_stats(proc, tmpfs),
                thp_enabled=thp, thp_source=thp_source, huge_mib=memory['AnonHugePages:'] / 1024,
                cpu_s=cpu_s, read_mib=round(io['read_bytes'] / MIB, 2), write_mib=round(io['write_bytes'] / MIB, 2),
                logical_read_mib=round(io['rchar'] / MIB, 2))


def preflight(base: int, count: int, memory: str, *, tmpfs_overlay: bool = False) -> None:
    if not 1024 <= base <= 65536 - 3 * count:
        raise ValueError('invalid port range')
    ram_mib = int(memory[:-1]) * (1024 if memory[-1].lower() == 'g' else 1)
    overlay_mib = OVERLAY_TMPFS_MIB if tmpfs_overlay else 0
    if host()['available_mib'] < (ram_mib + overlay_mib + 512) * count + 32768:
        raise RuntimeError('insufficient memory to preserve 32 GiB of host headroom')
    for port in range(base, base + 3 * count):
        with socket.socket() as sock:
            # Ignore our previous batch's TIME_WAIT, but never bind over a listener.
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(('127.0.0.1', port))
            sock.listen()


def agent_sample(runtime, sid):
    # One private guest per clone. Emit resource counters only, never command lines.
    probe = """import json, os, pathlib, re
agents = []
for p in pathlib.Path('/proc').glob('[0-9]*'):
    try:
        args = (p/'cmdline').read_bytes().split(b'\\x00')
        if len(args) < 2 or not re.fullmatch(rb'/tmp/ow-desktop-[0-9a-f]{32}[.]py', args[1]):
            continue
        status = (p/'status').read_text().splitlines()
        rss = next(int(line.split()[1]) for line in status if line.startswith('VmRSS:'))
        mem = pathlib.Path('/proc/meminfo').read_text().splitlines()
        available = next(int(line.split()[1]) for line in mem if line.startswith('MemAvailable:'))
        agents.append(dict(pid=int(p.name), rss_kib=rss, fds=len(os.listdir(p/'fd')),
                           guest_available_kib=available))
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        continue
print(json.dumps(agents))"""
    found = json.loads(runtime._command(sid, ['python', '-c', probe]))
    if len(found) != 1:
        raise RuntimeError(f'expected one desktop agent in {sid}')
    return found[0]


class TimedRuntime(OsworldRuntime):
    def __init__(self, config, no_thp):
        # Explicit A/B setting, independent of the deployed worker's default.
        super().__init__(replace(config, disable_thp=no_thp))
        self.times = {}
        self.setup_times = {}
        self.settled = {}

    def _desktop_action(self, sid, pixels):
        ack = super()._desktop_action(sid, pixels)
        self.settled[sid] = ack.decode()
        return ack

    def _start_desktop(self, sid):
        start = time.monotonic()
        super()._start_desktop(sid)
        self.times[sid]['agent_s'] = round(time.monotonic() - start, 3)

    def _upload(self, sandbox_id, guest_path, local):
        start = time.monotonic()
        super()._upload(sandbox_id, guest_path, local)
        if sandbox_id in self.setup_times:  # agent upload belongs to boot, not fixtures
            self.setup_times[sandbox_id]['upload'] += time.monotonic() - start

    def _download_setup(self, sandbox_id, files):
        start = time.monotonic()
        super()._download_setup(sandbox_id, files)
        self.setup_times[sandbox_id]['download_and_upload'] += time.monotonic() - start

    def _post(self, sandbox_id, path, payload, **kwargs):
        start = time.monotonic()
        result = super()._post(sandbox_id, path, payload, **kwargs)
        if path == '/setup/open_file':
            self.setup_times[sandbox_id]['open_file'] += time.monotonic() - start
        return result

    def _docker_run(self, sandbox_id, port, **kwargs):
        super()._docker_run(sandbox_id, port, **kwargs)
        self.times[sandbox_id]['docker_done'] = time.monotonic()

    def _wait_ready(self, sandbox_id, *, restoring=False):
        if restoring:
            self.times[sandbox_id]['qmp_running'] = time.monotonic()
        return super()._wait_ready(sandbox_id, restoring=restoring)


def check_agent_slots(runtime, ids, phase):
    # Concurrent calls to create() may acquire ports in a different order than ids.
    limit = runtime.config.desktop_agent_slots
    slots = [(runtime._port_for[sid] - runtime.config.port_base) // 3 for sid in ids]
    expected = {sid for sid, slot in zip(ids, slots) if limit is None or slot < limit}
    if set(runtime._desktops) != expected:
        raise RuntimeError(f'desktop agent {phase} fallback or wrong slot; rejecting mixed timings')
    return [sid in expected for sid in ids]


def check_volumes_removed(runtime, volumes):
    if volumes:
        remaining = set(runtime._docker('volume', 'ls', '-q').stdout.decode().split()) & volumes
        if remaining:
            raise RuntimeError(f'{len(remaining)} leftover benchmark volumes: {sorted(remaining)}')


def fixture_prefixes(count, office):
    # Repeat the exact same pinned workload at 32, not 32 distinct tasks.
    fixtures = OFFICE if office else MIXED
    return [fixtures[i % len(fixtures)] for i in range(count)]


def batch(config, count: int, steps: int, no_thp: bool, *, mixed: bool = False, editor: bool = False,
          office: bool = False, scroll: bool = False, hotset=None, sample_agents: bool = False,
          check_stop=None, boot_batch_size: int | None = None) -> dict:
    if boot_batch_size is not None and boot_batch_size < 1:
        raise ValueError('boot batch size must be positive')
    wave_size = min(boot_batch_size or count, count)
    actions = SCROLL_ACTIONS if scroll else EDITOR_ACTIONS if editor else None
    if sum((editor, scroll, mixed, office)) > 1 or (actions and steps != len(actions)):
        raise ValueError('choose one workload and use its prescribed step count')
    preflight(config.port_base, count, config.memory, tmpfs_overlay=config.tmpfs_overlay)
    sample_clone = partial(sample, tmpfs=config.tmpfs_overlay)
    tag = 'bench-' + uuid.uuid4().hex[:12]
    ids = [f'{tag}-{i}' for i in range(count)]
    tasks = dict.fromkeys(ids, 'gedit-scroll' if scroll else 'gedit' if editor else TASK)
    frames = {sid: [] for sid in ids}
    if mixed or office:
        prefixes = fixture_prefixes(count, office)
        for sid, prefix in zip(ids, prefixes, strict=True):
            entry, = [e for e in ow.no_drive_tasks() if e.startswith(prefix)]
            if ow.requires_drive(ow.load_task(str(config.tasks_dir), *entry.split('/'))):
                raise ValueError('Drive tasks are not supported')
            tasks[sid] = 'osworld:' + entry
    marker = f'/tmp/{tag}'
    with tempfile.TemporaryDirectory(dir='var', prefix='ow-bench-') as tmp, ThreadPoolExecutor(count) as pool:
        runtime = TimedRuntime(replace(config, capacity=count, state_dir=Path(tmp)), no_thp)

        def create(sid):
            start = time.monotonic()
            runtime.times[sid] = {}
            runtime.create(sid)
            elapsed = time.monotonic() - start
            if sid not in runtime.restored:
                return round(elapsed, 3)
            times = runtime.times[sid]
            times['guest_s'] = round(start + elapsed - times['qmp_running'] - times.get('agent_s', 0), 3)
            times['migration_s'] = round(times.pop('qmp_running') - times['docker_done'], 3)
            times['launch_s'] = round(times.pop('docker_done') - start, 3)
            return round(elapsed, 3)

        def setup(sid):
            runtime._command(sid, ['touch', marker + '-' + sid])
            runtime.setup_times[sid] = dict(upload=0.0, download_and_upload=0.0, open_file=0.0)
            start = time.monotonic()
            if actions:
                open_editor(runtime, sid, scroll=scroll)
            else:
                runtime.initialize_task(sid, 'osworld', tasks[sid], '')
            if office or tasks[sid] == TASK:
                module = tasks[sid].split('/')[0].split('_')[-1]
                deadline = time.monotonic() + 45
                while f'libreoffice-{module}' not in runtime._command(sid, ['wmctrl', '-lx']):
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f'{module} window not ready on {sid}')
                    time.sleep(0.25)
            if office:
                runtime.setup_times[sid]['window'] = time.monotonic() - start
                obs = runtime.observe(sid)
                if (obs['screen_width'], obs['screen_height']) != config.screen:
                    raise RuntimeError(f'bad first frame on {sid}')
            return round(time.monotonic() - start, 3)

        agent_samples = {sid: [] for sid in ids}

        def exercise(sid):
            timings = []
            phases = []
            for index in range(steps):
                if check_stop:
                    check_stop()
                action = actions[index] if actions else {'type': 'hotkey', 'keys': ['shift']}
                start = time.monotonic()
                obs = runtime.observe(sid)
                if actions:
                    frames[sid].append(Path(unquote(urlsplit(obs['image_uri']).path)))
                if (obs['screen_width'], obs['screen_height']) != config.screen:
                    raise RuntimeError(f'bad resolution on {sid}')
                observed = time.monotonic()
                runtime.pause(sid)
                paused = time.monotonic()
                runtime.resume(sid)
                resumed = time.monotonic()
                result = runtime.execute(sid, action)
                if result['reward']['invalid_action']:
                    raise RuntimeError(f'guest rejected {action["type"]} on {sid}')
                end = time.monotonic()
                timings.append(round(end - start, 3))
                phases.append(dict(observe=round(observed - start, 4), pause=round(paused - observed, 4),
                                   resume=round(resumed - paused, 4), execute=round(end - resumed, 4),
                                   settle=runtime.settled.get(sid, 'official')))
                # Separate first-use allocations from sustained growth. Probes are
                # between steps, so wall throughput includes their cost.
                completed = index + 1
                if sample_agents and sid in runtime._desktops and completed < steps and (
                        completed == 10 or completed % 30 == 0):
                    agent_samples[sid].append(dict(step=completed, **agent_sample(runtime, sid)))
            return timings, phases

        def check(sid):
            found = runtime._command(sid, ['find', '/tmp', '-maxdepth', '1', '-name', tag + '-*']).splitlines()
            if found != [marker + '-' + sid] or not runtime.health(sid).healthy:
                raise RuntimeError(f'isolation or desktop health check failed on {sid}')

        def grade(sid):
            task = ow.load_task(str(config.tasks_dir), *tasks[sid].removeprefix('osworld:').split('/'))
            impossible = task['evaluator']['func'] == 'infeasible'
            result = runtime.execute(sid, {'type': 'infeasible' if impossible else 'terminate'})
            score = result['reward']['total']
            if not result['done'] or score != float(impossible):
                raise RuntimeError(f'unexpected smoke score on {tasks[sid]}: {score}')
            return score

        def parallel(fn, targets=ids):
            if check_stop and fn is not cleanup:
                check_stop()
            # Drain every future before teardown, even if another sandbox failed.
            futures = [pool.submit(fn, sid) for sid in targets]
            try:
                return [f.result() for f in futures]
            finally:
                wait(futures)

        def sample_agent(sid):
            return agent_sample(runtime, sid) if sid in runtime._desktops else None

        def cleanup(sid):
            if sid in runtime.restored or sid in runtime._sandboxes:
                runtime.destroy(sid)

        volumes = set()
        before = host()
        try:
            # Only create in waves. Keep one setup/interaction barrier and the
            # original sandbox order so both modes measure the same workload.
            boot, wave_times = [], []
            for offset in range(0, count, wave_size):
                wave = ids[offset:offset + wave_size]
                started = time.monotonic()
                boot.extend(parallel(create, wave))
                wave_times.append(round(time.monotonic() - started, 3))
                fallback = [sid for sid in wave if sid not in runtime.restored]
                if fallback:
                    raise RuntimeError(f'{len(fallback)}/{len(wave)} used cold fallback; rejecting mixed timings: {fallback}')
            ready = host()
            if config.qmp_pause and set(runtime._qmp_controls) != set(ids):
                raise RuntimeError('missing QMP control; rejecting mixed pause timings')
            agents = check_agent_slots(runtime, ids, 'startup') if config.desktop_agent else [False] * count
            names = [runtime._container_name(sid) for sid in ids]
            fmt = '{{.State.Pid}}{{range .Mounts}}{{if eq .Type "volume"}} {{.Name}}{{end}}{{end}}'
            pids = []
            for line in runtime._docker('inspect', '-f', fmt, *names).stdout.decode().splitlines():
                pid, *mounted = line.split()
                pids.append(int(pid))
                volumes.update(mounted)
            if len(set(pids)) != count:
                raise RuntimeError('missing or duplicate QEMU processes')
            initial = list(pool.map(sample_clone, pids))
            if no_thp and any(s['thp_enabled'] != 0 for s in initial):
                raise RuntimeError('could not verify THP disabled in QEMU')
            warm_s = warm_base(config.vm_image, hotset) if hotset else 0
            app_start = host()
            setup_times = parallel(setup)
            app_ready = host()
            setup_io = list(pool.map(sample_clone, pids)) if office or mixed else []
            agent_before = parallel(sample_agent) if sample_agents else []
            step_start = host() if setup_io or sample_agents else app_ready
            timings, step_phases = zip(*parallel(exercise))
            finished = host()
            if config.desktop_agent:
                check_agent_slots(runtime, ids, 'capture')
            active = list(pool.map(sample_clone, pids))
            if no_thp and any(s['thp_enabled'] != 0 for s in active):
                raise RuntimeError('could not verify THP disabled after exercise')
            agent_after = parallel(sample_agent) if sample_agents else []
            if sample_agents:
                for sid, first, last in zip(ids, agent_before, agent_after, strict=True):
                    if first and any(x['pid'] != first['pid'] for x in [*agent_samples[sid], last]):
                        raise RuntimeError(f'desktop agent changed during exercise on {sid}')
            parallel(check)
            repaints = parallel(lambda sid: check_editor(runtime, sid, frames[sid])) if editor else None
            scroll_checks = parallel(lambda sid: check_scroll(runtime, sid, frames[sid])) if scroll else None
            scores = parallel(grade) if mixed or office else None
        finally:
            teardown = time.monotonic()
            parallel(cleanup)
            if runtime._docker('ps', '-aq', '--filter', f'name=alvarez-osworld-{tag}-').stdout.strip():
                raise RuntimeError(f'leftover containers for {tag}')
            check_volumes_removed(runtime, volumes)
        workload = 'office' if office else 'mixed' if mixed else tasks[ids[0]]
        return dict(tag=tag, concurrency=count, steps=steps, task=workload, boot_s=boot,
                    boot_batch_size=wave_size, boot_waves_s=wave_times,
                    pause_backend='qmp' if config.qmp_pause else 'docker',
                    overlay_tmpfs_mib=OVERLAY_TMPFS_MIB if config.tmpfs_overlay else 0,
                    fixture_source='manifest' if config.fixture_dir is not None else 'network',
                    guest_proxy_enabled=bool(config.guest_proxy),
                    keep_base_cache=config.keep_base_cache, hotset_s=warm_s,
                    hotset_bytes=sum(end - start for start, end in hotset or []),
                    to_ready_s=round(app_ready['t'] - before['t'], 3),
                    setup_read_mib=[round(b['read_mib'] - a['read_mib'], 2) for a, b in zip(initial, setup_io)],
                    adaptive_settle=config.adaptive_settle, editor_repaint_pixels=repaints, scroll_checks=scroll_checks,
                    tasks=list(tasks.values()), smoke_scores=scores, desktop_agent=config.desktop_agent,
                    desktop_agent_slots=config.desktop_agent_slots, agent_by_task=agents,
                    agent_before=agent_before, agent_after=agent_after,
                    agent_samples=[agent_samples[sid] for sid in ids] if sample_agents else [],
                    boot=interval(before, ready), setup=interval(app_start, app_ready),
                    step=interval(step_start, finished), step_s=timings, step_phases_s=step_phases, setup_s=setup_times,
                    setup_phases_s=[{k: round(v, 4) for k, v in runtime.setup_times[sid].items()} for sid in ids],
                    steps_per_s=round(count * steps / (finished['t'] - step_start['t']), 2),
                    available_mib=[x['available_mib'] for x in (before, ready, finished)],
                    phases=[runtime.times[sid] for sid in ids], ready=initial, active=active,
                    volumes_removed=len(volumes), teardown_s=round(time.monotonic() - teardown, 3))


@contextmanager
def graceful_stop():
    # Don't interrupt submission, pause/resume or teardown halfway. A worker
    # noticing the flag raises through its Future; parallel() drains the rest.
    requested = None

    def request(signum, frame):
        nonlocal requested
        requested = signum

    def check():
        if requested is not None:
            raise SystemExit(128 + requested)

    previous = {sig: signal.signal(sig, request) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        yield check
        check()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env-file', type=Path, default=Path('var/osworld.env'))
    parser.add_argument('--levels', type=int, nargs='+', default=[1, 2, 4, 8, 16], choices=range(1, 33))
    parser.add_argument('--boot-batch-size', type=int, choices=range(1, 33), metavar='N',
                        help='wait for every N clones to boot before starting the next wave (default: all at once)')
    parser.add_argument('--steps', type=int)
    parser.add_argument('--rounds', type=int, default=1)
    parser.add_argument('--no-thp', action='store_true', help='disable THP for benchmark QEMUs only (Linux x86_64)')
    parser.add_argument('--tmpfs-overlay', action='store_true',
                        help=f'use a private {OVERLAY_TMPFS_MIB} MiB tmpfs per clone for disposable disk and UEFI writes')
    parser.add_argument('--qmp-pause', action='store_true', help='pause restored guests via QMP stop/cont instead of Docker')
    parser.add_argument('--desktop-agent', action='store_true', help='require resident X11 capture and actions')
    parser.add_argument('--desktop-agent-slots', type=int, help='limit --desktop-agent to the first N port slots')
    parser.add_argument('--sample-agents', action='store_true', help='sample guest agent RSS and FDs before, between and after steps')
    parser.add_argument('--adaptive-settle', action='store_true', help='use guest repaint sampling with --desktop-agent')
    workload = parser.add_mutually_exclusive_group()
    workload.add_argument('--editor', action='store_true', help='six actions with gedit repaint and file checks')
    workload.add_argument('--scroll', action='store_true', help='seven gedit actions with click and scroll checks')
    workload.add_argument('--mixed', action='store_true', help='run fixed non-Drive fixtures and grade the smoke actions')
    workload.add_argument('--office', action='store_true', help='cycle through Impress, Calc and Writer with grading')
    parser.add_argument('--keep-base-cache', action='store_true', help='retain immutable base cache during restore')
    parser.add_argument('--hotset', type=Path, help='read a profiled base hotset once after each batch restores')
    parser.add_argument('--prefetch', action='store_true', help='warm the template once before the first batch')
    parser.add_argument('--port-base', type=int, default=29700)
    parser.add_argument('--report', required=True, type=Path)
    args = parser.parse_args()
    if args.desktop_agent_slots is not None and (not args.desktop_agent or args.desktop_agent_slots < 1):
        parser.error('--desktop-agent-slots requires --desktop-agent and a positive slot count')
    if args.sample_agents and not args.desktop_agent:
        parser.error('--sample-agents requires --desktop-agent')
    if args.adaptive_settle and not args.desktop_agent:
        parser.error('--adaptive-settle requires --desktop-agent')
    actions = SCROLL_ACTIONS if args.scroll else EDITOR_ACTIONS if args.editor else None
    if args.steps is None:
        args.steps = len(actions) if actions else 3
    if actions and args.steps != len(actions):
        parser.error(f'this editor workload requires exactly {len(actions)} steps')
    if min(args.rounds, args.steps) < 1:
        parser.error('positive rounds and steps required')
    if args.no_thp and os.uname().machine != 'x86_64':
        parser.error('--no-thp is specific to the pinned Linux x86_64 image')
    settings = Settings(_env_file=('.env', args.env_file))
    os.environ['ALVAREZ_OSWORLD_TASKS_DIR'] = str(settings.osworld_tasks_dir)
    runtime = runtime_from_settings(settings)
    if not isinstance(runtime, OsworldRuntime) or not runtime.config.template_dir:
        parser.error('requires an OSWorld worker with a template')
    config = replace(runtime.config, port_base=args.port_base, desktop_agent=args.desktop_agent,
                     desktop_agent_slots=args.desktop_agent_slots, adaptive_settle=args.adaptive_settle,
                     keep_base_cache=args.keep_base_cache, qmp_pause=args.qmp_pause, tmpfs_overlay=args.tmpfs_overlay)
    hotset = load_hotset(args.hotset, runtime) if args.hotset else None
    if set(range(config.port_base, config.port_base + 3 * max(args.levels))).intersection(
            range(runtime.config.port_base, runtime.config.port_base + 3 * runtime.config.capacity)):
        parser.error('benchmark and worker ports overlap')
    if args.mixed and (node := dotenv_values(args.env_file).get('PLAYWRIGHT_NODEJS_PATH')):
        os.environ.setdefault('PLAYWRIGHT_NODEJS_PATH', node)
    with args.report.open('x') as report, graceful_stop() as check_stop:
        warm_s = None
        if args.prefetch:
            started = time.monotonic()
            thread = runtime.prefetch_template()
            if thread is None:
                parser.error('template prefetch requires KVM')
            thread.join()
            warm_s = round(time.monotonic() - started, 3)
            print(f'Template prefetch attempt: {warm_s}s', flush=True)
        for index in range(args.rounds):
            for n in args.levels:
                row = batch(config, n, args.steps, args.no_thp, mixed=args.mixed, editor=args.editor,
                            office=args.office, scroll=args.scroll, hotset=hotset, sample_agents=args.sample_agents,
                            check_stop=check_stop, boot_batch_size=args.boot_batch_size)
                check_stop()
                row.update(prefetch_attempt_s=warm_s, no_thp=args.no_thp, round=index + 1, cpus=config.cpus, memory=config.memory,
                           template=str(config.template_dir))
                print(json.dumps(row), file=report, flush=True)
                print(f"{n} VMs: boot median {statistics.median(row['boot_s']):.2f}s, "
                      f"all ready {row['boot']['wall_s']}s, {row['steps_per_s']} steps/s", flush=True)


if __name__ == '__main__':
    main()
