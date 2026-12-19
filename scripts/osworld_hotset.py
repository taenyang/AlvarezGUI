"""Measure physical qcow2 file offsets on disposable OSWorld clones, not the worker."""
from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
import time
import uuid
from dataclasses import replace
from pathlib import Path

from alvarezgui.config import Settings
from alvarezgui.node_agent import osworld_tasks as ow
from alvarezgui.node_agent.factory import runtime_from_settings
from alvarezgui.node_agent.osworld import OsworldRuntime

BLOCK = 4096
MAX_BYTES = 512 << 20
OFFICE = ('libreoffice_impress/2cd43775', 'libreoffice_calc/d681960f', 'libreoffice_writer/6a33f9b9')


def base_pages(lines, start: int, size: int) -> set[int]:
    # The qcow2 format node emits virtual guest offsets; only the underlying
    # file node gives byte ranges suitable for pread on the host's base file.
    nodes = set()
    pages = set()
    for line in lines:
        match = re.fullmatch(r'bdrv_open_common bs (0x[\da-f]+) filename "/System.qcow2" .*format_name "file"', line.strip())
        if match:
            nodes.add(match[1])
        if start <= 0 and line.startswith('bdrv_co_preadv_part '):
            read = re.match(r'bdrv_co_preadv_part bs (\S+) offset (\d+) bytes (\d+) ', line)
            if read and read[1] in nodes:
                offset, count = int(read[2]), int(read[3])
                if count <= 0 or offset + count > size:
                    raise ValueError('invalid base read')
                pages.update(range(offset // BLOCK, (offset + count + BLOCK - 1) // BLOCK))
        start -= len(line)
    if len(nodes) != 1 or not pages:
        raise ValueError('missing or ambiguous QEMU base-file trace')
    return pages


def ranges(pages, size):
    result = []
    for page in sorted(pages):
        start = page * BLOCK
        end = min(start + BLOCK, size)
        if result and result[-1][1] == start:
            result[-1][1] = end
        else:
            result.append([start, end])
    return result


def load_hotset(path, runtime):
    data = json.loads(path.read_text())
    if data['inputs'] != runtime._template_inputs():
        raise ValueError('hotset base or template inputs changed')
    spans = data['ranges']
    previous = total = 0
    for start, end in spans:
        if not (type(start) is type(end) is int and previous <= start < end <= data['inputs']['size']):
            raise ValueError('invalid or overlapping hotset range')
        total += end - start
        previous = end
    if not 0 < total <= MAX_BYTES:
        raise ValueError('empty or oversized hotset')
    return spans


def warm_base(base, spans):
    start_time = time.monotonic()
    with base.open('rb', buffering=0) as f:
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_RANDOM)  # avoid implicit sequential read-ahead
        for start, end in spans:
            while start < end:
                chunk = os.pread(f.fileno(), min(end - start, 1 << 20), start)
                if not chunk:
                    raise OSError('short base image read')
                start += len(chunk)
    return round(time.monotonic() - start_time, 4)


class TraceRuntime(OsworldRuntime):
    def _docker(self, *args, **kwargs):
        if args[0] == 'run' and '-incoming' in args:
            args += ('-trace', 'enable=bdrv_open_common', '-trace', 'enable=bdrv_co_preadv_part',
                     '-D', '/base-reads.log')
        return super()._docker(*args, **kwargs)

    def trace(self, entry, size):
        sid = 'bench-trace-' + uuid.uuid4().hex[:12]
        self.create(sid)
        try:
            if sid not in self.restored:
                raise RuntimeError('trace requires a template clone')
            pid = int(self._docker('inspect', '-f', '{{.State.Pid}}', self._container_name(sid)).stdout)
            log = Path(f'/proc/{pid}/root/base-reads.log')
            start = log.stat().st_size
            self.initialize_task(sid, 'osworld', 'osworld:' + entry, '')
            module = entry.split('/')[0].split('_')[-1]
            deadline = time.monotonic() + 45
            while f'libreoffice-{module}' not in self._command(sid, ['wmctrl', '-lx']):
                if time.monotonic() >= deadline:
                    raise RuntimeError('missing target window: ' + module)
                time.sleep(.2)
            self.observe(sid)
            with log.open(encoding='ascii') as lines:
                return base_pages(lines, start, size)
        finally:
            self.destroy(sid)


def main():
    if __package__:
        from .bench_osworld import preflight
    else:
        from bench_osworld import preflight
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env-file', type=Path, default=Path('var/osworld.env'))
    parser.add_argument('--port-base', type=int, default=29820)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    worker = runtime_from_settings(Settings(_env_file=('.env', args.env_file)))
    if not isinstance(worker, OsworldRuntime) or not worker.config.template_dir:
        parser.error('requires an OSWorld template')
    cfg = worker.config
    if args.port_base < cfg.port_base + 3 * cfg.capacity and args.port_base + 3 > cfg.port_base:
        parser.error('worker and trace ports overlap')
    if args.output.exists():
        parser.error('output must be a new file')
    preflight(args.port_base, 1, cfg.memory)
    os.environ['ALVAREZ_OSWORLD_TASKS_DIR'] = str(cfg.tasks_dir)
    with tempfile.TemporaryDirectory(dir='var', prefix='ow-trace-') as tmp:
        runtime = TraceRuntime(replace(cfg, port_base=args.port_base, capacity=1, state_dir=Path(tmp),
                                       desktop_agent=False, keep_base_cache=True))
        inputs = runtime._template_inputs()
        per_task = {}
        for prefix in OFFICE:
            entry, = [e for e in ow.no_drive_tasks() if e.startswith(prefix)]
            pages = runtime.trace(entry, inputs['size'])
            per_task[entry] = pages
            print(entry, len(pages) * BLOCK / 2**20, 'MiB', flush=True)
        common = set.intersection(*per_task.values())
        union = set.union(*per_task.values())
        spans = ranges(union, inputs['size'])
        print('common/union MiB:', len(common)*BLOCK/2**20, len(union)*BLOCK/2**20, 'ranges:', len(spans))
        with args.output.open('x') as out:
            json.dump(dict(inputs=inputs, ranges=spans, common_bytes=len(common)*BLOCK,
                           task_bytes={k: len(v)*BLOCK for k, v in per_task.items()}), out)


if __name__ == '__main__':
    main()
