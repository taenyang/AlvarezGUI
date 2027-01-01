"""Synthetic OSWorld 2.1 service check. Never load tasks, reference answers or VM data."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread

from alvarezgui.node_agent.osworld_v2 import verify_release
from alvarezgui.node_agent.osworld_v2_services import ROLES, settings

@contextmanager
def loopback():
    """Two role-specific routes. Never attach this server to an evaluation."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            role = self.path.split('/')[1]
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            messages = body['messages']
            ok = (role in ROLES and self.path == f'/{role}/v1/chat/completions'
                  and self.headers.get('Authorization') == 'Bearer synthetic-' + role
                  and body.get('model') == 'test-' + role)
            if role == 'user':
                ok = ok and [m['role'] for m in messages] == ['system', 'user'] and 'PLUM' in messages[0]['content']
            else:
                ok = ok and any(part.get('type') == 'image_url' and
                                part['image_url']['url'].startswith('data:image/png;base64,')
                                for m in messages if isinstance(m['content'], list) for part in m['content'])
            if not ok:
                self.send_error(400)
                return
            seen.append(role)
            reply = 'PLUM' if role == 'user' else 'RED'
            data = json.dumps({'id': 'synthetic', 'object': 'chat.completion', 'created': 0, 'model': body['model'],
                               'choices': [{'index': 0, 'finish_reason': 'stop',
                                            'message': {'role': 'assistant', 'content': reply}}]}).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with HTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            env = {}
            for role, (prefix, model) in ROLES.items():
                env.update({prefix + 'PROVIDER': 'openai_compatible', prefix + model: 'test-' + role,
                            prefix + 'API_KEY': 'synthetic-' + role,
                            prefix + 'BASE_URL': f'http://127.0.0.1:{server.server_port}/{role}/v1'})
            yield settings(env)
            if seen != ['user', 'judge']:
                raise RuntimeError('unexpected service request sequence')
        finally:
            server.shutdown()
            thread.join()


def check(directory):
    from PIL import Image
    from desktop_env.user_simulator import create_user_simulator
    from desktop_env.evaluators.model_client import generate_text

    sim = create_user_simulator({'type': 'llm', 'knowledge': 'The one-word label is PLUM.'})
    sim.reset(instruction='Read back a label.')
    answer = sim.respond('What is the label? Reply with only the label.')
    if answer.strip().upper() != 'PLUM' or len(sim.get_history()) != 1:
        raise RuntimeError('unexpected simulator response')
    sim.reset(instruction='Another request.')
    if sim.get_history():
        raise RuntimeError('simulator history was not reset')
    image = directory / 'test.png'
    Image.new('RGB', (128, 128), 'red').save(image)
    answer = generate_text('What color is this image? Reply with a single English word.', image_paths=[str(image)])
    if answer.strip().upper() != 'RED':
        raise RuntimeError('unexpected vision response')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--live', action='store_true', help='Send synthetic inputs to both explicitly configured services')
    args = parser.parse_args()
    root = args.root.resolve()
    verify_release(root)
    config = nullcontext(settings(os.environ)) if args.live else loopback()
    sys.path.insert(0, str(root))
    os.umask(0o077)
    with TemporaryDirectory(dir=root.parent) as tmp, config as env:
        # Standalone process only. Never use shell proxy settings, global credentials or raw logging.
        path = os.environ['PATH']
        os.environ.clear()
        os.environ.update(env, PATH=path, TMPDIR=tmp, HOME=tmp, XDG_CACHE_HOME=tmp,
                          OSWORLD_EVAL_MODEL_RETRY_ATTEMPTS='1', HF_HUB_OFFLINE='1')
        os.chdir(tmp)
        try:
            check(Path(tmp))
        except Exception as exc:
            raise SystemExit(f'service check failed: {type(exc).__name__}') from None
        finally:
            os.chdir(root.parent)
    print(json.dumps({'mode': 'live' if args.live else 'loopback', 'simulator': 'ok', 'reset': 'ok',
                      'vision_judge': 'ok', 'tasks': 0}))


if __name__ == '__main__':
    main()
