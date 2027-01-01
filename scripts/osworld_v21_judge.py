"""Opt-in, grade-only transport for the five audited offline WAIT evaluators."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import re
import socketserver
import threading

import requests

if __package__:
    from .check_osworld_v21_services import settings
else:
    from check_osworld_v21_services import settings

WEB_TASKS = {'035', '077', '079'}
TASKS = WEB_TASKS | {'087', '090'}
PREFIX = 'OSWORLD_EVAL_MODEL_'
PROFILE = 'offline-judge-v1'


def profile(setup):
    return f'{PROFILE}-{setup}'


def configuration(env):
    config = settings(env, ('judge',))
    if config[PREFIX + 'API_KEY'].startswith('synthetic-'):
        raise ValueError('synthetic service is not a judge')
    return config


def identity(config):
    public = [config[PREFIX + field] for field in ('PROVIDER', 'BASE_URL', 'NAME')]
    return hashlib.sha256(json.dumps(public).encode()).hexdigest()


def validate_reply(task, prompt, text):
    """Reject malformed judgments, never compute a score or rewrite a verdict."""
    if not isinstance(text, str) or not text.strip():
        return False
    if task == '035':
        # The official task checks row counts, types and indices and raises on failure.
        try:
            data = json.loads(re.sub(r'```(?:json)?\s*', '', text).strip().rstrip('`').strip())
        except ValueError:
            return False
        return isinstance(data, dict) and isinstance(data.get('matches'), list)
    if task == '090':
        return text.strip().upper() in ('YES', 'NO')
    if task not in ('077', '079', '087'):
        return False
    questions = re.findall(r'^(\d+)\. ', prompt.partition('Checkpoints:\n')[2], re.M)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not questions or len(questions) != len(lines):
        return False
    separator = ':' if task == '087' else '[:.]'
    return all(q == str(i) and re.fullmatch(rf'{i}{separator}\s*(YES|NO)', line, re.I)
               for i, (q, line) in enumerate(zip(questions, lines), 1))


class Handler(BaseHTTPRequestHandler):
    timeout = 15

    def log_message(self, *args):
        pass

    def do_POST(self):
        try:
            length = int(self.headers['Content-Length'])
            if self.path != '/v1/chat/completions' or not 0 < length <= 64 * 1024 * 1024:
                raise ValueError
            payload = json.loads(self.rfile.read(length))
            if payload['model'] != self.server.model or payload.get('stream') or payload.get('tools'):
                raise ValueError
            # No caller-controlled destination, credentials, query parameters or redirects.
            with requests.Session() as session:
                session.trust_env = False
                result = session.post(self.server.url, json=payload, timeout=(10, self.server.read_timeout), allow_redirects=False,
                                      headers={'Authorization': 'Bearer ' + self.server.key})
            if result.status_code != 200:
                raise ValueError
            choice = result.json()['choices'][0]
            if choice['finish_reason'] != 'stop' or choice['message'].get('refusal'):
                raise ValueError
            data = result.content
        except Exception:
            self.send_error(400, 'judge request rejected')
            return
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        self.server.delivered += 1


@contextmanager
def gateway(work, config, *, read_timeout=120):
    if read_timeout not in (120, 600):
        raise ValueError('unsupported judge timeout')
    # Filesystem socket under the mode-0700 attempt directory, not a guest TCP listener.
    with socketserver.UnixStreamServer(str(Path(work) / 'judge.sock'), Handler) as server:
        server.read_timeout = read_timeout
        server.model = config[PREFIX + 'NAME']
        server.key = config[PREFIX + 'API_KEY']
        server.url = config[PREFIX + 'BASE_URL'].rstrip('/') + '/chat/completions'
        server.delivered = 0
        thread = threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


class InputObserved(BaseException):
    """Stop before inference, including in evaluators that catch Exception and return zero."""


@contextmanager
def inspect_input(row):
    """One offline child only. Do not construct an HTTP client or supply a judgment."""
    from PIL import Image
    from desktop_env.evaluators.backends import ModelBackend, register_backend

    task = row['task']
    if (task not in TASKS or row['stage'] != 'grade' or 'judge_id' in row
            or any(k.startswith(PREFIX) for k in os.environ)):
        raise RuntimeError('unexpected judge input probe')

    @register_backend('ow21_input_only')
    class InputOnly(ModelBackend):
        def _generate_once(self, prompt, images, *, system=None):
            if not isinstance(prompt, str) or not prompt.strip() or len(images) != (0 if task == '035' else 2):
                raise RuntimeError('invalid judge input')
            for path in images:
                with Image.open(path) as image:
                    image.load()
            row['judge_input'] = {'text_present': True, 'decoded_images': len(images)}
            raise InputObserved()

    fields = {PREFIX + 'PROVIDER': 'ow21_input_only', PREFIX + 'NAME': 'input-only',
              PREFIX + 'API_KEY': 'local-only', PREFIX + 'RETRY_ATTEMPTS': '1'}
    os.environ.update(fields)
    try:
        yield
    finally:
        for key in fields:
            os.environ.pop(key, None)


@contextmanager
def grading(row):
    """Use the official request construction and parsing; only replace the HTTP transport."""
    import httpx
    from openai import OpenAI
    from desktop_env.evaluators.backends import ModelBackend, OpenAIBackend, register_backend

    path = Path(os.environ['TMPDIR']) / 'judge.sock'
    if row['task'] not in TASKS or row.get('lane', 'offline') != 'offline' or not path.is_socket():
        raise RuntimeError('unexpected judge environment')
    row['judge_valid'] = 0
    timeout = 620 if os.environ.get('OW21_SLOW_LOCAL_JUDGE') == '1' else 140
    with httpx.Client(transport=httpx.HTTPTransport(uds=str(path)), trust_env=False, timeout=timeout) as client:
        @register_backend('ow21_private_judge')
        class PrivateJudge(OpenAIBackend):
            def __init__(self, config):
                ModelBackend.__init__(self, config)
                self._client = OpenAI(api_key='local-only', base_url='http://localhost/v1',
                                      http_client=client, max_retries=0)

            def _generate_once(self, prompt, images, *, system=None):
                if len(images) != (0 if row['task'] == '035' else 2):
                    raise ValueError('unexpected judge input')
                text = super()._generate_once(prompt, images, system=system)
                if validate_reply(row['task'], prompt, text):
                    row['judge_valid'] += 1
                return text

        fields = {PREFIX + 'PROVIDER': 'ow21_private_judge', PREFIX + 'NAME': os.environ['OW21_JUDGE_NAME'],
                  PREFIX + 'API_KEY': 'local-only', PREFIX + 'RETRY_ATTEMPTS': '1'}
        previous = {key: os.environ.get(key) for key in fields}
        os.environ.update(fields)
        try:
            yield
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def verified(row):
    calls = row.get('model_calls', {})
    if not isinstance(calls, dict) or set(calls) != {'generate_text', 'generate_chat'}:
        return False
    count = calls['generate_text']
    return (row.get('task') in TASKS and row.get('lane', 'offline') == 'offline'
            and type(calls['generate_chat']) is int and calls['generate_chat'] == 0 and type(count) is int and count > 0
            and all(type(row.get(k)) is int and row[k] == count for k in ('judge_valid', 'judge_delivered'))
            and isinstance(row.get('judge_id'), str) and re.fullmatch('[0-9a-f]{64}', row['judge_id']) is not None)
