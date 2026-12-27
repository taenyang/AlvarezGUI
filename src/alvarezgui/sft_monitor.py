"""SFT telemetry only: no sampling, optimizer or model inputs are modified here."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

log = logging.getLogger(__name__)


def sample_origins(directory: Path, rows: list[dict]) -> list[str] | None:
    """Join on verified sampling IDs; memory variants inherit the canonical step's role."""
    try:
        manifest = json.loads((directory / 'manifest.json').read_bytes())
        data = (directory / 'sampling.jsonl').read_bytes()
        if hashlib.sha256(data).hexdigest() != manifest['sha256']['sampling.jsonl']:
            raise ValueError('sampling checksum mismatch')
        samples = [json.loads(line) for line in data.splitlines() if line.strip()]
        role = {'new_demo': 'new', 'new_correction': 'new', 'replay': 'replay', 'protected_replay': 'replay'}
        by_step = {}
        for row, sample in zip(rows, samples, strict=True):
            if row['id'] != sample['sample_id']:
                raise ValueError('sampling order mismatch')
            if sample['role'] == 'memory_rebuild':
                continue
            origin = role[sample['role']]
            if by_step.setdefault(sample['step_uid'], origin) != origin:
                raise ValueError('ambiguous step role')
        return [by_step[s['step_uid']] for s in samples]
    except FileNotFoundError:
        return None  # Plain JSONL has no reliable new/replay distinction.
    except (OSError, ValueError, KeyError, TypeError) as exc:
        log.warning('SFT source metrics unavailable: %s', type(exc).__name__)
        return None


def gpu_snapshot(cards: int) -> dict[str, float]:
    """Mean device utilization and total device memory in the training pod, not host totals."""
    result = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used',
                             '--format=csv,noheader,nounits'], capture_output=True, text=True,
                            check=True, timeout=3)
    devices = [line.split(',') for line in result.stdout.splitlines() if line.strip()]
    if len(devices) != cards or any(len(pair) != 2 for pair in devices):
        raise ValueError('unexpected visible GPU count or output')
    values = {}
    for key, column, upper in [('gpu/sft_utilization_percent', 0, 100), ('gpu/sft_memory_used_mib', 1, math.inf)]:
        try:
            readings = [float(pair[column]) for pair in devices]
        except ValueError:  # e.g. utilization is N/A on some devices
            continue
        if readings and all(math.isfinite(n) and 0 <= n <= upper for n in readings):
            values[key] = sum(readings) / (cards if column == 0 else 1)
    return values


class PodMonitor:
    """GPU probes never run in the optimizer thread. The step callback remains the only file writer."""
    def __init__(self, cards: int, total: int):
        self.cards = cards
        self.total = total
        self.stop = threading.Event()
        self.gpu = deque(maxlen=1)
        self.times = deque(maxlen=101)
        self.thread = threading.Thread(target=self._sample, name='sft-gpu-monitor', daemon=True)

    def __enter__(self):
        try:
            self.thread.start()
        except RuntimeError:
            log.warning('SFT GPU sampling thread unavailable')
        return self

    def __exit__(self, *args):
        self.stop.set()
        if self.thread.is_alive():
            self.thread.join(timeout=4)

    def _sample(self):
        warned = False
        while not self.stop.is_set():
            try:
                values = gpu_snapshot(self.cards)
                if values:
                    self.gpu.append(values)
                warned = False
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                if not warned:
                    log.warning('SFT GPU metrics unavailable: %s', type(exc).__name__)
                    warned = True
            if self.stop.wait(5):
                break

    def metrics(self, step: int, batch_size: int, epoch_size: int) -> dict[str, float]:
        # Callbacks within a microbatch arrive together. Time only complete batches,
        # including the short last batch of each epoch. Exclude setup and resume downtime.
        position = step % epoch_size
        if position and position % batch_size:
            return {}
        now = time.monotonic()
        self.times.append((step, now))
        first, start = self.times[0]
        values = self.gpu.popleft() if self.gpu else {}
        if now > start and step > first:
            rate = (step - first) / (now - start)
            values['train/samples_per_second'] = rate
            values['train/eta_seconds'] = max(0, self.total - step) / rate
        elif step == self.total:
            values['train/eta_seconds'] = 0.
        return values
