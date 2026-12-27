"""Optional fixed-capacity H800 pool. One CFS lease per single-replica Deployment.

The launcher owns leases; the container only reports its UID and current lease.
Releasing a lease recycles the container, NOT the scheduled Pod: kubelet cleans up
all descendants (including SGLang's detached process groups) before its next job.
The worker runs from a standalone snapshot and needs only the standard library.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import re
import secrets
import signal
import subprocess
import threading
import time
from pathlib import Path
from urllib.request import Request, urlopen

log = logging.getLogger(__name__)
LABEL = 'alvarez-pool'
POOL_KEYS = {f'pool_{cards}g': cards for cards in (1, 2, 4, 8)}
MAX_PER_SIZE = 8
# For run_ owners, None denotes offline training; eval_ owners index their models separately.
RL_TRAINER, RL_ROLLOUT = 0, 1


def slots(config: str) -> dict[str, int]:
    """Comma-separated cards per Pod, e.g. '2,2,1'. Stable names across resizing."""
    result = {}
    if config.strip():
        for size in config.split(','):
            if size.strip() not in ('1', '2', '4', '8'):
                raise ValueError('ALVAREZ_H800_POOL expects comma-separated sizes 1,2,4,8')
            cards = int(size)
            result[f'alvarez-pool-{cards}g-{list(result.values()).count(cards)}'] = cards
    return result


def _read(path: Path) -> dict:
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return {}


def _write(path: Path, data: dict, *, exclusive: bool = False) -> None:
    tmp = path.with_suffix('.' + secrets.token_hex(8))
    try:
        tmp.write_text(json.dumps(data))
        if exclusive:
            os.link(tmp, path)  # Never overwrite a concurrent claim.
        else:
            tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def work_dir(root: Path, lease: dict) -> Path:
    owner = lease['owner']
    index = lease['index']
    if not re.fullmatch(r'[a-zA-Z0-9_.-]+', owner):
        raise ValueError('invalid pool owner')
    if owner.startswith('run_'):
        run = root / 'alvarez-runs' / owner
        if index is None or (type(index) is int and index == RL_TRAINER):
            return run
        if type(index) is int and index == RL_ROLLOUT:
            return run / 'serve'
    if type(index) is int and index >= 0 and owner.startswith('eval_'):
        return root / 'alvarez-serving' / owner / 'models' / str(index)
    raise ValueError('invalid pool work type')


class PodPool:
    """Single launcher per cluster, like the run/serving directory reconcilers."""

    def __init__(self, launcher, config: str, image: str, python: str):
        self.launcher = launcher
        self.desired = slots(config)
        self.defaults = {key: list(self.desired.values()).count(cards) for key, cards in POOL_KEYS.items()}
        self.image, self.python = image, python
        self.pods: dict[str, dict] = {}
        self.status = {}
        self._code = Path(__file__).read_bytes()
        self._script_name = 'worker-' + hashlib.sha256(self._code).hexdigest()[:16] + '.py'

    def capacity(self) -> dict[str, int]:
        # Report the operator's defaults, never feed console overrides back in as defaults.
        return {**self.defaults, **{f'max_{key}': max(MAX_PER_SIZE, count)
                                  for key, count in self.defaults.items()}}

    def resize(self, capacity: dict) -> None:
        limits = self.capacity()
        desired = {}
        for key, cards in POOL_KEYS.items():
            count = capacity.get(key, self.defaults[key])
            if type(count) is not int or not 0 <= count <= limits[f'max_{key}']:
                raise ValueError(f'invalid H800 capacity: {key}={count!r}')
            desired.update({f'alvarez-pool-{cards}g-{i}': cards for i in range(count)})
        if desired != self.desired:
            log.info('pool target changed: %s', desired)
            self.desired = desired

    @property
    def directory(self) -> Path:
        return self.launcher.root / 'alvarez-pool' / self.launcher.cluster

    def leases(self):
        for path in self.directory.glob('alvarez-pool-*/lease.json'):
            lease = _read(path)
            if lease:
                yield path.parent.name, lease

    def find(self, owner: str, index: int | None = None) -> str | None:
        return next((name for name, job in self.leases()
                     if (job['owner'], job['index']) == (owner, index)), None)

    def release(self, owner: str, index: int | None = None) -> None:
        for name, job in list(self.leases()):
            if job['owner'] == owner and (index is None or job['index'] == index):
                (self.directory / name / 'lease.json').unlink(missing_ok=True)
                log.info('pool %s: released %s index=%s', name, owner, job['index'])

    def restart(self, name: str) -> None:
        # Change the lease identity in place. The worker exits on a changed lease;
        # kubelet cleans up the old process tree before starting its replacement.
        path = self.directory / name / 'lease.json'
        job = _read(path)
        if not job:
            raise RuntimeError(f'missing pool lease for {name}')
        _write(path, {**job, 'id': secrets.token_hex(16)})

    def _ready(self, name: str, job_id: str | None) -> bool:
        pod = self.pods.get(name)
        if not pod:
            return False
        container = pod['spec']['containers'][0]
        gpu_count = container['resources']['limits'].get('baidu.com/gpu_count_best_effort')
        running = pod['status'].get('phase') == 'Running' and any(
            c['type'] == 'Ready' and c['status'] == 'True' for c in pod['status'].get('conditions', []))
        if not running or (job_id is None and (container['image'] != self.image
                                                or str(gpu_count) != str(self.desired.get(name)))):
            return False
        report = _read(self.directory / name / 'worker.json')
        return (report.get('uid') == pod['metadata']['uid'] and report.get('job') == job_id
                and time.time() - report.get('time', 0) < 45)

    def available(self, owner: str, index: int | None, cards: int):
        leased = {slot for slot, _ in self.leases()}
        for name, size in self.desired.items():
            if name in leased:
                continue
            if size != cards or not self._ready(name, None):
                continue
            pod = self.pods[name]
            # During a rolling update the Deployment may already point at the new
            # worker while its old Pod still reports idle. It cannot parse RL leases.
            if owner.startswith('run_') and index is not None:
                command = [self.python, '-u', str(self.directory / name / self._script_name)]
                if pod['spec']['containers'][0].get('command') != command:
                    continue
            yield name

    def claim(self, owner: str, index: int | None, cards: int, work: Path) -> str | None:
        current = self.find(owner, index)
        if current:
            return current
        for name in self.available(owner, index, cards):
            pod = self.pods[name]
            job = dict(owner=owner, index=index, id=secrets.token_hex(16), cards=cards,
                       uid=pod['metadata']['uid'], restarts=self._restarts(pod))
            if work_dir(self.launcher.root, job) != work:
                raise ValueError('pool job does not match its work directory')
            try:
                _write(self.directory / name / 'lease.json', job, exclusive=True)
            except FileExistsError:
                continue
            log.info('pool %s: assigned %s index=%s', name, owner, index)
            return name
        return None

    @staticmethod
    def _restarts(pod: dict) -> int:
        return max((s.get('restartCount', 0) for s in pod['status'].get('containerStatuses', [])), default=0)

    def endpoint(self, name: str, work: Path, restart_limit: int | None) -> str | None:
        job = _read(self.directory / name / 'lease.json')
        pod = self.pods.get(name)
        if not job or not pod:
            return None
        baseline = job['restarts'] if job['uid'] == pod['metadata']['uid'] else 0
        if restart_limit is not None and self._restarts(pod) - baseline > restart_limit:
            raise RuntimeError(f'{name} restarted too many times serving this lease')
        if not self._ready(name, job['id']):
            return None
        ready = _read(work / 'ready.json')
        ip = pod['status'].get('podIP')
        return f"http://{ip}:{ready['port']}" if ip and ready.get('port') else None

    def _manifest(self, name: str, cards: int, manifest) -> dict:
        directory = self.directory / name
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        script = directory / self._script_name
        if not script.exists():
            tmp = directory / ('worker-' + secrets.token_hex(8) + '.tmp')
            tmp.write_bytes(self._code)
            tmp.replace(script)
        obj = manifest(self.launcher.template(), name, name, script, cards=cards)
        obj['spec']['strategy'] = {'type': 'Recreate'}
        template = obj['spec']['template']
        for m in (obj['metadata'], template['metadata']):
            m['labels'].pop('alvarez-run', None)  # Per-run deletion must never delete a pool slot.
            m['labels'][LABEL] = '1'
        spec = template['spec']
        spec.pop('priorityClassName', None)  # Never reserve idle capacity at the template's critical priority.
        spec.pop('priority', None)
        spec['shareProcessNamespace'] = False
        container = spec['containers'][0]
        container['command'] = [self.python, '-u', str(script)]
        container.setdefault('env', []).append({'name': 'POOL_UID', 'valueFrom': {'fieldRef': {'fieldPath': 'metadata.uid'}}})
        container['livenessProbe'] = {
            'exec': {'command': ['bash', '-c', 'test -f /tmp/pool-alive && (( $(date +%s) - $(stat -c %Y /tmp/pool-alive) < 60 ))']},
            'initialDelaySeconds': 60, 'periodSeconds': 10, 'failureThreshold': 3}
        return obj

    def reconcile(self, manifest, *, drain: bool = False) -> None:
        """Keep busy slots across restarts/shrinks. Only an acknowledged idle worker may be leased."""
        self.pods.clear()
        self.status = {}
        if not self.desired and not self.directory.exists():
            return
        kube = self.launcher.kube
        deployed = json.loads(kube('get', 'deployments', '-l', LABEL+'=1', '-o', 'json'))['items']
        existing = {d['metadata']['name']: d for d in deployed}
        leases = dict(self.leases())
        wanted = {} if drain else dict(self.desired)
        for name, job in list(leases.items()):
            work = work_dir(self.launcher.root, job)
            if job['owner'].startswith('run_'):
                owner_dir = self.launcher.root / 'alvarez-runs' / job['owner']
            else:
                owner_dir = work.parents[1]
            spec = 'online.json' if _trainer(job) else 'spec.json'
            if (owner_dir / 'DONE').exists() or not (work / spec).exists():
                self.release(job['owner'], job['index'])
                del leases[name]
                continue
            wanted[name] = job['cards']
        if drain and leases:
            raise RuntimeError('cannot switch clusters with outstanding pool leases')
        for name in existing.keys() - wanted.keys():
            kube('delete', 'deployment', name, '--ignore-not-found', '--wait=false')
        updating = set()
        for name, cards in wanted.items():
            if name in existing and name in leases:
                continue  # Never roll the container of a busy slot to update its image/worker.
            if name in existing:
                old = existing[name]['spec']['template']['spec']['containers'][0]
                command = [self.python, '-u', str(self.directory / name / self._script_name)]
                if old['image'] == self.image and old['command'] == command:
                    continue
            updating.add(name)
            kube('apply', '-f', '-', stdin=json.dumps(self._manifest(name, cards, manifest)))
        pods = json.loads(kube('get', 'pods', '-l', LABEL+'=1', '-o', 'json'))['items']
        for name, cards in wanted.items():
            candidates = [p for p in pods if p['metadata']['labels'].get('gpu-be-label') == name]
            if name not in updating and len(candidates) == 1 and not candidates[0]['metadata'].get('deletionTimestamp'):
                self.pods[name] = candidates[0]
            job = leases.get(name, {})
            ready = self._ready(name, job.get('id'))
            self.status[name] = dict(cards=cards, owner=job.get('owner'), index=job.get('index'),
                                     draining=name not in self.desired,
                                     state=('busy' if job else 'idle') if ready else 'starting')


def _trainer(job: dict) -> bool:
    return job['owner'].startswith('run_') and job['index'] == RL_TRAINER


def _healthy(work: Path) -> bool:
    try:
        port = _read(work / 'ready.json')['port']
        token = (work / 'token').read_text().strip()
        request = Request(f'http://127.0.0.1:{int(port)}/health', headers={'Authorization': f'Bearer {token}'})
        with urlopen(request, timeout=5) as response:
            return response.status == 200
    except (OSError, ValueError, KeyError):
        return False


def worker(directory: Path, uid: str, stop: threading.Event, interval: float = 2.,
           heartbeat: Path = Path('/tmp/pool-alive')) -> None:
    """Serialize a replacement against its terminating predecessor, including across nodes."""
    with (directory / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _serve_one(directory, uid, stop, interval, heartbeat)


def _serve_one(directory: Path, uid: str, stop: threading.Event, interval: float, heartbeat: Path) -> None:
    """Run exactly one staged script per container; restartPolicy Always keeps the GPU allocation."""
    root = directory.parents[2]
    child = None
    job = None
    try:
        while not stop.is_set():
            lease = _read(directory / 'lease.json')
            if child is not None and (lease != job or child.poll() is not None):
                return
            if lease and child is None:
                job = lease
                work = work_dir(root, job)
                trainer = _trainer(job)
                if job['index'] is not None and not trainer:
                    (work / 'ready.json').unlink(missing_ok=True)
                script = work / ('worker.sh' if trainer else 'pod.sh')
                child = subprocess.Popen(['/bin/bash', str(script)], start_new_session=True)
                deadline = time.monotonic() + (600 if trainer else 900)
            if job and trainer:
                # Preserve WORKER_PROBES: the pool's own heartbeat can't detect a stalled trainer.
                try:
                    deadline = time.monotonic() + 60 - (time.time() - Path('/tmp/alive').stat().st_mtime)
                except FileNotFoundError:
                    pass
                if time.monotonic() > deadline:
                    return
            elif job and job['index'] is not None:
                if _healthy(work):
                    deadline = time.monotonic() + 30
                elif time.monotonic() > deadline:
                    return
            _write(directory / 'worker.json', dict(uid=uid, job=lease.get('id'), time=time.time()))
            heartbeat.touch()
            stop.wait(interval)
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


if __name__ == '__main__':
    stopped = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopped.set())
    worker(Path(__file__).resolve().parent, os.environ['POOL_UID'], stopped)
