"""Synthetic text and paired-image preflight for the dedicated V2.1 judge, never a task score."""
import argparse
import base64
from contextlib import contextmanager, nullcontext
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread

from alvarezgui.node_agent.osworld_v2 import verify_release

if __package__:
    from . import osworld_v21_judge as judge
    from .check_osworld_v2_batch import monitor_model_calls
else:
    import osworld_v21_judge as judge
    from check_osworld_v2_batch import monitor_model_calls


def fixture_url(color):
    from PIL import Image
    buf = BytesIO()
    Image.new('RGB', (128, 128), color).save(buf, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


@contextmanager
def synthetic_service():
    """Accept only the self-test requests; never start this from the batch probe."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            content = body['messages'][-1]['content']
            if (self.path != '/v1/chat/completions' or body.get('model') != 'synthetic-judge'
                    or self.headers.get('Authorization') != 'Bearer synthetic-judge'
                    or 'max_completion_tokens' not in body):
                self.send_error(400)
                return
            urls = [part['image_url']['url'] for part in content
                    if part.get('type') == 'image_url'] if isinstance(content, list) else []
            if content == TEXT:
                answer = '{"matches":[]}'
            elif urls == [fixture_url('red'), fixture_url('blue')] and content[0].get('text') in (PAIR, BINARY):
                answer = '1: YES\n2: NO' if content[0]['text'] == PAIR else 'NO'
            else:
                self.send_error(400)
                return
            data = json.dumps({'id': 'test', 'model': body['model'], 'object': 'chat.completion', 'created': 0,
                               'choices': [{'index': 0, 'finish_reason': 'stop',
                                            'message': {'role': 'assistant', 'content': answer}}]}).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with HTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield {judge.PREFIX + k: v for k, v in dict(PROVIDER='openai_compatible', NAME='synthetic-judge',
                   API_KEY='synthetic-judge', BASE_URL=f'http://127.0.0.1:{server.server_port}/v1').items()}
        finally:
            server.shutdown()
            thread.join()


TEXT = 'Return only a JSON object with one key "matches" whose value is an empty array.'
BINARY = 'Is image 2 red? Respond with YES or NO only.'
PAIR = ('Reply with one numbered line per question, exactly N: YES or N: NO.\n'
        'Checkpoints:\n1. Is image 1 red?\n2. Is image 2 red?')


def check(work, config):
    from PIL import Image
    from desktop_env.evaluators import model_client

    images = []
    for color in ('red', 'blue'):
        path = work / (color + '.png')
        Image.new('RGB', (128, 128), color).save(path)
        images.append(str(path))
    for task, prompt, files in [('035', TEXT, []), ('087', PAIR, images), ('090', BINARY, images)]:
        row = dict(task=task, judge_id=judge.identity(config))
        with judge.gateway(work, config) as server, monitor_model_calls(row, model_client), judge.grading(row):
            answer = model_client.generate_text(prompt, image_paths=files)
        (work / 'judge.sock').unlink(missing_ok=True)
        row['judge_delivered'] = server.delivered
        if not judge.verified(row) or server.delivered != 1:
            raise RuntimeError('unexpected delivery count')
        if task == '090':
            if answer.strip().upper() != 'NO':
                raise RuntimeError('unexpected binary response')
        elif files:
            if ''.join(answer.upper().split()) != '1:YES2:NO':
                raise RuntimeError('unexpected image order or colors')
        elif json.loads(answer) != {'matches': []}:
            raise RuntimeError('unexpected text response')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--live', action='store_true', help='Send synthetic probes only to the configured judge')
    args = parser.parse_args()
    root = args.root.resolve()
    verify_release(root)
    service = nullcontext(judge.configuration(os.environ)) if args.live else synthetic_service()
    sys.path.insert(0, str(root))
    os.umask(0o077)
    with TemporaryDirectory(dir=root.parent) as tmp, service as config:
        path = os.environ['PATH']
        os.environ.clear()
        os.environ.update(PATH=path, TMPDIR=tmp, HOME=tmp, XDG_CACHE_HOME=tmp, HF_HUB_OFFLINE='1',
                          OW21_JUDGE_NAME=config[judge.PREFIX + 'NAME'])
        os.chdir(tmp)
        try:
            check(Path(tmp), config)
        except Exception as exc:
            raise SystemExit(f'judge preflight failed: {type(exc).__name__}') from None
        finally:
            os.chdir(root.parent)
    print(json.dumps(dict(mode='live' if args.live else 'loopback', text='ok', paired_images='ok', binary='ok', tasks=0)))


if __name__ == '__main__':
    main()
