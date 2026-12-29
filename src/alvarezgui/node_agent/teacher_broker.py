"""Host-local teacher leases. Only the Emulator worker owns the shared teacher pool.

One Unix stream owns one sandbox. Neither paths nor sandbox IDs are supplied by
clients. An EOF, idle timeout, or transport failure terminates the attempt.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import shutil
import socket
import socketserver
import stat
import threading
import uuid

from alvarezgui.config import canonical_backend
from alvarezgui.node_agent.android_world_tasks import (DOCKER_TASKS, TRAIN_SEEDS, official_max_steps,
                                                      validate_teacher_action)
from alvarezgui.node_agent.runtime import RuntimeOperationError
from alvarezgui.rsi_policy import excluded_seed

NAME = 'rsi-emulator.sock'
LIMIT = 65536
log = logging.getLogger(__name__)


def _receive(stream):
    line = stream.readline(LIMIT + 1)
    if not line:
        raise EOFError
    if len(line) > LIMIT or not line.endswith(b'\n'):
        raise ValueError('invalid teacher message')
    value = json.loads(line)
    if not isinstance(value, dict):
        raise ValueError('expected object')
    return value


def _send(sock, value):
    sock.sendall(json.dumps(value, ensure_ascii=False).encode() + b'\n')


class _Session(socketserver.StreamRequestHandler):
    timeout = 900  # teacher inference may take minutes; EOF releases immediately

    def handle(self):
        runtime = self.server.runtime
        sandbox = 'teach-' + uuid.uuid4().hex
        created = False
        try:
            first = _receive(self.rfile)
            name, seed = first.get('task'), first.get('seed')
            if (first.get('op') != 'start' or name not in DOCKER_TASKS or type(seed) is not int
                    or seed not in TRAIN_SEEDS or excluded_seed(seed)):
                raise ValueError('expected a device task and eligible training seed')
            runtime.create(sandbox, teacher=True)
            created = True
            init = runtime.initialize_task(sandbox, 'android_world', f'android_world:{name}:{seed}', '')
            goal = init['instruction']
            if not goal:
                raise RuntimeOperationError('empty Emulator goal')
            _send(self.request, dict(sandbox=sandbox, runtime_backend='emulator', instruction=goal))
            paused = done = False
            count = 0
            while True:
                request = _receive(self.rfile)
                op = request.get('op')
                if op == 'close':
                    created = False
                    runtime.destroy(sandbox)
                    _send(self.request, {'closed': True})
                    return
                if paused:
                    runtime.resume(sandbox)
                    paused = False
                if op in ('look', 'observe'):
                    reply = runtime.observe(sandbox)
                    if op == 'look':
                        runtime.pause(sandbox)
                        paused = True
                elif op == 'execute' and not done and count < max(40, 2 * official_max_steps(name)):
                    action = validate_teacher_action(request['action'], goal)
                    reply = runtime.execute(sandbox, action)
                    count += 1
                    done = reply['done']
                else:
                    raise ValueError('invalid teacher operation')
                _send(self.request, reply)
        except (EOFError, BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        except Exception as exc:
            log.warning('Emulator teacher %s failed: %s', sandbox, exc)
            try:
                _send(self.request, {'error': str(exc)[:240]})
            except OSError:
                pass
        finally:
            try:
                if created:
                    runtime.destroy(sandbox)
            finally:
                # Only scratch images under this server-generated ID. The recorder
                # copied every referenced PNG before sending the next command.
                scratch = self.server.path.parent / 'runs' / sandbox
                if scratch.is_dir() and not scratch.is_symlink():
                    shutil.rmtree(scratch)


class TeacherBroker(socketserver.ThreadingUnixStreamServer):
    daemon_threads = False
    block_on_close = True

    def __init__(self, runtime, root: Path, limit=2):
        # Start only after pool.start has acquired the exclusive worker lock.
        self.runtime = runtime
        self.path = root / NAME
        self.clients = set()
        self.lock = threading.Lock()
        self.limit = limit
        if self.path.exists():
            info = self.path.lstat()
            if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
                raise RuntimeError('unsafe teacher socket path')
            with socket.socket(socket.AF_UNIX) as probe:
                try:
                    probe.connect(str(self.path))
                except ConnectionRefusedError:
                    self.path.unlink()
                else:
                    raise RuntimeError('another teacher broker is running')
        super().__init__(str(self.path), _Session)
        self.path.chmod(0o600)
        self.thread = threading.Thread(target=self.serve_forever, daemon=True, name='teacher-broker')
        self.thread.start()

    def verify_request(self, request, client_address):
        with self.lock:
            if len(self.clients) >= self.limit:
                return False
            self.clients.add(request)
            return True

    def shutdown_request(self, request):
        with self.lock:
            self.clients.discard(request)
        super().shutdown_request(request)

    def close(self):
        self.shutdown()
        with self.lock:
            for sock in self.clients:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
        self.server_close()  # Join leases before the pool tears down its containers.
        self.path.unlink(missing_ok=True)


class TeacherLease:
    def __init__(self, root: Path, task: str, seed: int):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(110)
        try:
            self.sock.connect(str(root / NAME))
            self.stream = self.sock.makefile('rb')
            self.init = self._call('start', task=task, seed=seed)
            if canonical_backend(self.init.get('runtime_backend')) != 'emulator':
                raise RuntimeOperationError('unexpected teacher runtime')
            self.sandbox = self.init['sandbox']
        except BaseException:
            self.close()
            raise

    def _call(self, op, **kwargs):
        try:
            _send(self.sock, dict(op=op, **kwargs))
            reply = _receive(self.stream)
            if 'error' in reply:
                raise RuntimeOperationError(reply['error'])
            return reply
        except (EOFError, OSError, ValueError, RuntimeOperationError) as exc:
            self.close()  # Never resend a possibly executed command.
            raise RuntimeOperationError(f'Emulator {op} failed: {exc}') from exc

    def observe(self, sandbox_id):
        return self._call('observe')

    def look(self):
        return self._call('look')

    def execute(self, sandbox_id, action):
        return self._call('execute', action=action)

    def destroy(self, sandbox_id):
        try:
            if self.sock.fileno() >= 0:
                self._call('close')
        finally:
            self.close()

    def close(self):
        if hasattr(self, 'stream'):
            self.stream.close()
        self.sock.close()
