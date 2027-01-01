import hashlib
import json
import os
import re
import sys
import tempfile
import threading
import types
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from subprocess import CompletedProcess
from unittest import mock
from unittest.mock import Mock
from urllib.parse import parse_qs

from alvarezgui.action import validate_action
from alvarezgui.node_agent import osworld_desktop, osworld_tasks
from alvarezgui.node_agent.osworld import OsworldConfig, OsworldRuntime, _DesktopClient, _guest_commands
from alvarezgui.node_agent.runtime import (
    RuntimeOperationError, SandboxNotFoundError, SandboxState)


def png(width: int, height: int) -> bytes:
    # Only the signature and IHDR dimensions are read, by android._png_dimensions.
    return (b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\x0d" + b"IHDR"
            + width.to_bytes(4, "big") + height.to_bytes(4, "big"))


class _GuestHandler(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:  # keep the test output clean
        del args

    def do_GET(self) -> None:
        if self.path.startswith("/files/"):
            body = self.server.files.get(self.path)
            if body is None:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path != "/screenshot":
            self.send_error(404)
            return
        body = self.server.png
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length)
        if self.path == "/setup/upload":
            match = re.search(rb'name="file_path"\r\n\r\n([^\r]*)\r\n', body)
            guest_path = match.group(1).decode() if match else ""
            self.server.calls.append((self.path, {"file_path": guest_path}))
            self.server.uploaded[guest_path] = body
            data = b"File Uploaded"
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if self.path == "/file":
            payload = {"path": parse_qs(body.decode())["file_path"][0]}
        else:
            payload = json.loads(body or b"{}")
        self.server.calls.append((self.path, payload))
        if self.path == "/file":
            body = self.server.files.get(payload.get("path"))
            if body is None:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        data = json.dumps(self.server.replies.get(self.path, {"output": ""})).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class OsworldRuntimeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _GuestHandler)
        self.server.calls = []
        self.server.replies = {}
        self.server.files = {}
        self.server.uploaded = {}
        self.server.png = png(1920, 1080)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.tasks = Path(self.tmp.name) / "tasks"
        # Unit tests use a synthetic guest and no checkout. Exercise real
        # metric functions separately in the pinned-checkout integration tests.
        upstream = mock.patch.object(osworld_tasks, '_upstream_metrics', return_value=types.SimpleNamespace(
            exact_match=lambda actual, rules: float(actual == rules['expected']),
            check_json_settings=lambda path, rules: float(json.loads(Path(path).read_text()).items() >= rules['expected'].items()),
            compare_text_file=lambda actual, expected: float(Path(actual).read_bytes() == Path(expected).read_bytes()),
        ))
        upstream.start()
        self.addCleanup(upstream.stop)
        (self.tasks / "domain").mkdir(parents=True)
        (self.tasks / "domain" / "task1.json").write_text(json.dumps({
            "id": "task1",
            "instruction": "Save the file.",
            "config": [{"type": "execute", "parameters": {"command": "true", "shell": True}}],
            "evaluator": {
                "func": "exact_match",
                "result": {"type": "vm_command_line", "command": "cat /tmp/answer"},
                "expected": {"type": "rule", "rules": {"expected": "done"}},
            },
        }), encoding="utf-8")

    def runtime(self, **overrides) -> OsworldRuntime:
        disk = Path(self.tmp.name) / "default.qcow2"
        disk.write_bytes(b"x")
        values = dict(
            binary="docker", image="osworld:test", state_dir=Path(self.tmp.name), tasks_dir=self.tasks,
            port_base=self.server.server_address[1], capacity=1, api_timeout=5, ready_timeout=5,
            vm_image=disk, kvm=False,
        )
        values.update(overrides)
        runtime = OsworldRuntime(OsworldConfig(**values))
        runtime._docker = Mock(return_value=CompletedProcess([], 0, b"", b""))
        return runtime

    def test_episode_runs_over_the_guest_server_and_releases_its_port(self) -> None:
        runtime = self.runtime()
        self.assertEqual(runtime.create("s").state, SandboxState.READY)
        observation = runtime.observe("s")
        self.assertEqual((observation["screen_width"], observation["screen_height"]), (1920, 1080))

        runtime.execute("s", {"type": "tap", "x": 500, "y": 500})
        path, payload = self.server.calls[-1]
        self.assertEqual(path, "/execute")
        # The guest execs argv; a bare "pyautogui..." string would be shlex-split and fail to run.
        self.assertFalse(payload["shell"])
        self.assertEqual(payload["command"][:2], ["python", "-c"])
        self.assertTrue(payload["command"][2].endswith("pyautogui.click(960, 540)"))
        self.assertIn("pyautogui.FAILSAFE = False", payload["command"][2])

        runtime.destroy("s")
        self.assertEqual(runtime._sandboxes["s"].state, SandboxState.STOPPED)
        self.assertEqual(runtime._port_for, {})
        self.assertEqual(runtime._free_ports, [self.server.server_address[1]])
        self.assertEqual(runtime._docker.call_args.args[:3], ("rm", "-f", "-v"))

    def test_text_survives_quotes_and_newlines(self) -> None:
        runtime = self.runtime()
        runtime.create("s")
        runtime.observe("s")
        text = 'he said "hi"\nsecond line'
        runtime.execute("s", {"type": "text", "text": text})
        self.assertTrue(self.server.calls[-1][1]["command"][2].endswith(f"pyautogui.write({json.dumps(text)})"))

    def test_initialize_runs_setup_and_terminate_scores_with_the_task_evaluator(self) -> None:
        runtime = self.runtime()
        runtime.create("s")
        initialized = runtime.initialize_task("s", "osworld", "osworld:domain/task1", "")
        self.assertIn("Save the file.", initialized["instruction"])
        self.assertEqual(self.server.calls[-1], ("/setup/execute",
                                                 {"command": "true", "shell": True}))

        self.server.replies["/execute"] = {"output": "done"}
        result = runtime.execute("s", {"type": "terminate", "reason": "done"})
        self.assertTrue(result["done"])
        self.assertTrue(result["reward"]["success"])
        self.assertEqual(result["reward"]["total"], 1.0)
        self.assertEqual(result["reward"]["reward_version"], "osworld-v1")

    def test_first_paint_runs_after_setup_and_failure_does_not_publish_task(self):
        runtime = self.runtime()
        runtime.create('s')
        task = json.loads((self.tasks / 'domain/task1.json').read_text())
        task['config'] = [{'type': 'open', 'parameters': {'path': '/tmp/doc.odt'}}]
        (self.tasks / 'libreoffice_writer').mkdir()
        (self.tasks / 'libreoffice_writer/task1.json').write_text(json.dumps(task))
        for code, output, error in ((0, 'timeout', 'timed out'), (1, '', 'probe failed'), (0, 'ready\n', None)):
            self.server.replies['/execute'] = {'returncode': code, 'output': output}
            args = ('s', 'osworld', 'osworld:libreoffice_writer/task1', '')
            if error:
                with self.assertRaisesRegex(RuntimeOperationError, error):
                    runtime.initialize_task(*args)
                self.assertNotIn('s', runtime._tasks)
            else:
                runtime.initialize_task(*args)
                self.assertIn('s', runtime._tasks)
            self.assertEqual([x[0] for x in self.server.calls[-2:]], ['/setup/open_file', '/execute'])
            command = self.server.calls[-1][1]['command']
            self.assertEqual(command[-2:], ['libreoffice.libreoffice-writer', '0'])
            compile(command[2], '<first paint>', 'exec')

    def _reference_code(self, command):
        runtime = self.runtime()
        runtime.create('ref', reference_timing=True)
        self.addCleanup(runtime.destroy, 'ref')
        task = json.loads((self.tasks / 'domain/task1.json').read_text())
        task['config'] = [{'type': 'launch', 'parameters': {'command': command}}, {'type': 'activate_window'}]
        with mock.patch.object(osworld_tasks, 'load_task', return_value=task), \
                mock.patch.object(runtime, '_disable_key_autorepeat'), mock.patch.object(runtime, '_apply_setup'), \
                mock.patch('alvarezgui.node_agent.osworld.time.sleep') as sleep:
            runtime.initialize_task('ref', 'osworld', 'osworld:vs_code/test', '')
            sleep.assert_called_once_with(60)
        controller = Mock()
        runtime._environments['ref'] = types.SimpleNamespace(controller=controller)
        return runtime, controller

    @staticmethod
    def _editor_png(body, marker=0):
        from io import BytesIO
        from PIL import Image, ImageDraw

        image = Image.new('RGB', (1920, 1080), '#1f1f1f')
        draw = ImageDraw.Draw(image)
        for x in range(160, 560, 16):
            draw.line((x, 140, x, 210), fill='white', width=4)
            if body:
                draw.line((x + 600, 400, x + 600, 800), fill='white', width=4)
        image.putpixel((0, 0), (marker, 0, 0))
        stream = BytesIO()
        image.save(stream, format='PNG')
        return stream.getvalue()

    def test_reference_code_returns_only_the_checked_frame_and_never_rechecks_actions(self):
        from urllib.parse import urlsplit

        runtime, controller = self._reference_code(['code'])
        toolbar = self._editor_png(False)
        body = self._editor_png(True)
        last = self._editor_png(True, 99)
        # A transient title must not let the empty restored Settings pane through.
        listing = '0xff 0 code.Code host Welcome - Visual Studio Code'
        self.server.replies['/execute'] = {'returncode': 0, 'output': listing}
        controller.get_screenshot.side_effect = [toolbar] * 4 + [body] * 3 + [toolbar] + [body] * 3 + [last, toolbar]
        with mock.patch('alvarezgui.node_agent.osworld.time.sleep'):
            obs = runtime.observe('ref')
        self.assertEqual(controller.get_screenshot.call_count, 12)
        self.assertEqual(Path(urlsplit(obs['image_uri']).path).read_bytes(), last)
        self.assertEqual(obs['screen_hash'], hashlib.sha256(last).hexdigest())
        controller.execute_python_command.assert_not_called()
        self.assertTrue(all(payload['command'] == ['wmctrl', '-lx'] for _, payload in self.server.calls))
        calls = len(self.server.calls)
        self.assertEqual(runtime.observe('ref')['screen_hash'], hashlib.sha256(toolbar).hexdigest())
        self.assertEqual(len(self.server.calls), calls)

    def test_reference_code_accepts_sparse_file_but_checks_settings_title(self):
        runtime, controller = self._reference_code(['code', '/home/user/test.py'])
        toolbar = self._editor_png(False)
        body = self._editor_png(True)
        controller.get_screenshot.side_effect = [toolbar] * 4 + [body] * 4
        with mock.patch('alvarezgui.node_agent.osworld.time.sleep'):
            self.server.replies['/execute'] = {'returncode': 0, 'output': '0xff 0 code.Code host test.py - Visual Studio Code'}
            self.assertEqual(runtime.observe('ref')['screen_hash'], hashlib.sha256(toolbar).hexdigest())
            runtime._vscode_first_frame['ref'] = False
            self.server.replies['/execute']['output'] = '0xff 0 code.Code host Settings - Visual Studio Code'
            controller.get_screenshot.side_effect = [toolbar] * 4 + [body] * 4
            self.assertEqual(runtime.observe('ref')['screen_hash'], hashlib.sha256(body).hexdigest())

    def test_reference_code_timeout_does_not_publish_or_fall_back(self):
        runtime, controller = self._reference_code(['code'])
        controller.get_screenshot.return_value = self._editor_png(False)
        with mock.patch.object(runtime, '_post', return_value={'returncode': 0, 'output': '0xff 0 code.Code host Settings - Visual Studio Code'}), \
                mock.patch('alvarezgui.node_agent.osworld.time.monotonic', side_effect=[0, 0, 1, 61]), \
                mock.patch('alvarezgui.node_agent.osworld.time.sleep'), mock.patch.object(runtime, '_screenshot') as fallback:
            with self.assertRaisesRegex(RuntimeOperationError, 'first frame timed out: paint'):
                runtime.observe('ref')
            fallback.assert_not_called()
        self.assertIn('ref', runtime._vscode_first_frame)
        self.assertFalse(list(runtime.config.state_dir.rglob('screen-*.png')))
        controller.get_screenshot.return_value = None
        self.server.replies['/execute'] = {'returncode': 0, 'output': '0xff 0 code.Code host Settings - Visual Studio Code'}
        with self.assertRaisesRegex(RuntimeOperationError, 'first frame unavailable'):
            runtime.observe('ref')
        runtime.destroy('ref')
        self.assertNotIn('ref', runtime._vscode_first_frame)

    def test_file_getter_downloads_into_the_cache_and_grades_json(self) -> None:
        (self.tasks / "domain" / "task3.json").write_text(json.dumps({
            "instruction": "Set word wrap.",
            "evaluator": {
                "func": "check_json_settings",
                "result": {"type": "vm_file", "path": "/home/user/settings.json", "dest": "settings.json"},
                "expected": {"type": "rule", "rules": {"expected": {"editor.wordWrapColumn": 50}}},
            },
        }), encoding="utf-8")
        self.server.files["/home/user/settings.json"] = b'{"editor.wordWrapColumn": 50, "x": 1}'
        runtime = self.runtime()
        runtime.create("s")
        runtime.initialize_task("s", "osworld", "osworld:domain/task3", "")
        result = runtime.execute("s", {"type": "terminate", "reason": "done"})
        self.assertTrue(result["reward"]["success"])
        cached = Path(self.tmp.name) / "runs" / "s" / "cache" / "settings.json"
        self.assertEqual(cached.read_bytes(), self.server.files["/home/user/settings.json"])

    def test_download_setup_fetches_on_the_host_then_uploads_into_the_guest(self) -> None:
        self.server.files["/files/answer.txt"] = b"hello"
        (self.tasks / "domain" / "task5.json").write_text(json.dumps({
            "instruction": "Read the file.",
            "config": [{"type": "download", "parameters": {"files": [{
                "url": f"http://127.0.0.1:{self.server.server_address[1]}/files/answer.txt",
                "path": "/home/user/answer.txt"}]}}],
            "evaluator": {
                "func": "exact_match",
                "result": {"type": "vm_command_line", "command": "cat /home/user/answer.txt"},
                "expected": {"type": "rule", "rules": {"expected": "hello"}},
            },
        }), encoding="utf-8")
        runtime = self.runtime()
        runtime.create("s")
        runtime.initialize_task("s", "osworld", "osworld:domain/task5", "")
        self.assertIn("/home/user/answer.txt", self.server.uploaded)
        self.assertIn(b"hello", self.server.uploaded["/home/user/answer.txt"])

    def test_cloud_file_getter_downloads_the_expected_side_before_grading(self) -> None:
        self.server.files["/files/expected.txt"] = b"line\n"
        self.server.files["/home/user/out.txt"] = b"line\n"
        (self.tasks / "domain" / "task6.json").write_text(json.dumps({
            "instruction": "Match it.",
            "evaluator": {
                "func": "compare_text_file",
                "result": {"type": "vm_file", "path": "/home/user/out.txt"},
                "expected": {"type": "cloud_file", "dest": "expected.txt",
                             "path": f"http://127.0.0.1:{self.server.server_address[1]}/files/expected.txt"},
            },
        }), encoding="utf-8")
        runtime = self.runtime()
        runtime.create("s")
        runtime.initialize_task("s", "osworld", "osworld:domain/task6", "")
        result = runtime.execute("s", {"type": "terminate", "reason": "done"})
        self.assertTrue(result["reward"]["success"])
        self.assertEqual((Path(self.tmp.name) / "runs" / "s" / "cache" / "expected.txt").read_bytes(),
                         b"line\n")

    def test_command_getter_distinguishes_empty_output_from_missing_evidence(self):
        runtime = self.runtime()
        runtime.create('s')
        spec = {'type': 'vm_command_line', 'command': ['false']}
        self.server.replies['/execute'] = {'output': '', 'error': 'not found\n', 'returncode': 1}
        self.assertEqual(runtime._getter('s', spec), '')
        self.assertEqual(runtime._getter('s', {**spec, 'type': 'vm_command_error'}), 'not found\n')
        for response in ({'error': ''}, {'status': 'error', 'output': ''}, {'output': None}, []):
            self.server.replies['/execute'] = response
            with self.subTest(response=response), self.assertRaisesRegex(RuntimeOperationError, 'invalid guest response'):
                runtime._getter('s', spec)
        self.assertEqual(len(self.server.calls), 6)  # no command replay

    def test_multifile_getter_preserves_missing_positions_and_propagates_server_errors(self):
        runtime = self.runtime()
        runtime.create('s')
        spec = {'type': 'vm_file', 'multi': True, 'path': ['/empty', '/missing', '/sibling'],
                'dest': ['empty', 'missing', 'sibling'], 'gives': [1, 0]}
        self.server.files.update({'/empty': b'', '/sibling': b'kept'})
        first, missing = runtime._getter('s', spec)
        self.assertEqual(Path(first).read_bytes(), b'')
        self.assertIsNone(missing)
        self.assertEqual(runtime._cached('s', 'sibling').read_bytes(), b'kept')
        self.assertIsNone(runtime._getter('s', {**spec, 'gives': [1]}))
        for status in (204, 302, 500):
            with mock.patch.object(runtime._session, 'post', return_value=Mock(status_code=status)) as post, \
                    self.assertRaisesRegex(RuntimeOperationError, str(status)):
                runtime._getter('s', spec)
            post.assert_called_once()
        with mock.patch.object(runtime, '_cached', side_effect=FileNotFoundError('host cache')):
            with self.assertRaisesRegex(RuntimeOperationError, 'cannot cache evaluator file'):
                runtime._getter('s', spec)
        with self.assertRaises(osworld_tasks.UnsupportedOsworldTask):
            runtime._getter('s', {**spec, 'dest': ['one']})

    def test_reference_file_getter_waits_for_late_save_but_not_for_empty_file(self):
        runtime = self.runtime()
        runtime._reference_timing.add('ref')
        spec = dict(type='vm_file', path='/out.txt', dest='out.txt')
        with mock.patch.object(runtime, '_guest_file', side_effect=[None, None, b'saved', b'', None]) as read, \
                mock.patch('alvarezgui.node_agent.osworld.time.sleep') as sleep:
            self.assertEqual(Path(runtime._getter('ref', spec)).read_bytes(), b'saved')
            self.assertEqual(Path(runtime._getter('ref', spec)).read_bytes(), b'')
            self.assertIsNone(runtime._getter('fast', spec))
            self.assertEqual(read.call_count, 5)
            self.assertEqual(sleep.call_args_list, [mock.call(5), mock.call(5)])

    def test_incomplete_submission_retries_only_the_read_and_never_publishes_partial_data(self):
        import requests

        runtime = self.runtime()
        runtime.create('s')
        spec = dict(type='vm_file', path='/out.docx', dest='out.docx')
        partial = requests.exceptions.ChunkedEncodingError('IncompleteRead')
        complete = Mock(status_code=200, content=b'complete')
        with mock.patch.object(runtime._session, 'post', side_effect=[partial, complete]) as post, \
                mock.patch('alvarezgui.node_agent.osworld.time.sleep') as sleep, self.assertLogs(level='WARNING'):
            path = Path(runtime._getter('s', spec))
            self.assertEqual(path.read_bytes(), b'complete')
            self.assertEqual(post.call_count, 2)
            self.assertTrue(all(c.args[0].endswith('/file') for c in post.call_args_list))
            sleep.assert_called_once_with(0.5)
        for errors in ([partial, partial], [partial, Mock(status_code=404)]):
            with mock.patch.object(runtime._session, 'post', side_effect=errors) as post, \
                    mock.patch('alvarezgui.node_agent.osworld.time.sleep'), self.assertLogs(level='WARNING'), \
                    self.assertRaisesRegex(RuntimeOperationError, 'IncompleteRead'):
                runtime._getter('s', spec)
            self.assertEqual(post.call_count, 2)
            self.assertEqual(path.read_bytes(), b'complete')
        runtime._reference_timing.add('s')
        with mock.patch.object(runtime._session, 'post', side_effect=[Mock(status_code=404), partial, complete]) as post, \
                mock.patch('alvarezgui.node_agent.osworld.time.sleep') as sleep, self.assertLogs(level='WARNING'):
            runtime._getter('s', spec)
            self.assertEqual(post.call_count, 3)
            self.assertEqual(sleep.call_args_list, [mock.call(5), mock.call(5)])

    def test_offline_fixtures_use_url_and_content_hashes_without_network_fallback(self):
        root = Path(self.tmp.name) / 'fixtures'
        root.mkdir()
        url = 'https://example.test/input?revision=3'
        ident = hashlib.sha256(url.encode()).hexdigest()
        expected = hashlib.sha256(b'original').hexdigest()
        source = root / ident
        source.write_bytes(b'original')
        (root / 'manifest.json').write_text(json.dumps({ident: expected}))
        runtime = self.runtime(fixture_dir=root, download_proxy='http://example.test:8891')
        runtime.create('s')
        with mock.patch.object(runtime._session, 'get', side_effect=AssertionError('network fallback')):
            runtime._download_setup('s', [{'url': url, 'path': '/home/user/input'}])
            self.assertIn(b'original', self.server.uploaded['/home/user/input'])
            spec = dict(type='cloud_file', path=url, dest='expected', sha256=expected.upper())
            cached = Path(runtime._getter('s', spec))
            self.assertEqual(cached.read_bytes(), b'original')
            cached.write_bytes(b'changed')
            self.assertEqual(source.read_bytes(), b'original')
            with self.assertRaisesRegex(RuntimeOperationError, 'checksum mismatch'):
                runtime._getter('s', {**spec, 'sha256': '0' * 64})
            with self.assertRaisesRegex(RuntimeOperationError, 'not in offline manifest'):
                runtime._fetch(url + '4', cached)
            source.write_bytes(b'corrupt')
            with self.assertRaisesRegex(RuntimeOperationError, 'checksum mismatch'):
                runtime._fetch(url, cached)
            source.unlink()
            with self.assertRaisesRegex(RuntimeOperationError, 'missing offline fixture'):
                runtime._fetch(url, cached)
            source.symlink_to(cached)
            with self.assertRaisesRegex(RuntimeOperationError, 'missing offline fixture'):
                runtime._fetch(url, cached)
            self.assertEqual(cached.read_bytes(), b'changed')
            self.assertFalse(list(cached.parent.glob('*.part.*')))

    def test_general_worker_cache_only_fetches_unlisted_urls(self):
        root = Path(self.tmp.name) / 'fixtures'
        root.mkdir()
        url = 'https://example.test/input'
        key = hashlib.sha256(url.encode()).hexdigest()
        (root / 'manifest.json').write_text(json.dumps({key: hashlib.sha256(b'local').hexdigest()}))
        with self.assertRaises(ValueError):
            self.runtime(fixture_cache_dir=root, fixture_dir=root)
        runtime = self.runtime(fixture_cache_dir=root)
        target = root / 'out'
        with mock.patch.object(runtime._session, 'get') as get:
            with self.assertRaisesRegex(RuntimeOperationError, 'missing offline fixture'):
                runtime._fetch(url, target)
            (root / key).write_bytes(b'bad')
            with self.assertRaisesRegex(RuntimeOperationError, 'checksum mismatch'):
                runtime._fetch(url, target)
            (root / key).write_bytes(b'local')
            self.assertEqual(runtime._fetch(url, target).read_bytes(), b'local')
            get.assert_not_called()
            response = get.return_value.__enter__.return_value
            response.status_code = 200
            response.iter_content.return_value = [b'other']
            self.assertEqual(runtime._fetch(url + '?new', target).read_bytes(), b'other')
            get.assert_called_once()

    def test_offline_fixture_manifest_must_be_valid_at_startup(self):
        root = Path(self.tmp.name)
        for text in (None, '{', '[]', '{}', '{"bad": "bad"}', json.dumps({'a' * 64: None})):
            if text is not None:
                (root / 'manifest.json').write_text(text)
            with self.assertRaisesRegex(RuntimeOperationError, 'fixture manifest'):
                self.runtime(fixture_dir=root)

    def test_cloud_checksum_failure_does_not_publish_bad_bytes(self):
        runtime = self.runtime()
        target = runtime._cached('s', 'gold.txt')
        target.write_bytes(b'previous')
        url = f'http://127.0.0.1:{self.server.server_address[1]}/files/gold'
        spec = {'type': 'cloud_file', 'path': url, 'dest': 'gold.txt',
                'sha256': hashlib.sha256(b'expected').hexdigest().upper()}
        self.server.files['/files/gold'] = b'wrong'
        with self.assertRaisesRegex(RuntimeOperationError, 'checksum mismatch'):
            runtime._getter('s', spec)
        self.assertEqual(target.read_bytes(), b'previous')
        self.assertEqual(list(target.parent.iterdir()), [target])
        self.server.files['/files/gold'] = b'expected'
        self.assertEqual(Path(runtime._getter('s', spec)).read_bytes(), b'expected')
        with mock.patch.object(runtime, '_fetch') as fetch:
            runtime._getter('s', spec)
            for invalid in ('', 'bad', ['X' * 64], False):
                with self.assertRaises(osworld_tasks.UnsupportedOsworldTask):
                    runtime._getter('s', {**spec, 'sha256': invalid})
            fetch.assert_not_called()
        with self.assertRaises(RuntimeOperationError):
            runtime._getter('s', {**spec, 'path': url + '-missing', 'dest': 'new'})
        self.assertFalse((target.parent / 'new').exists())

    def test_only_explicit_infeasible_scores_on_an_impossible_task(self) -> None:
        runtime = self.runtime()
        runtime.create("s")
        runtime.initialize_task("s", "osworld", "osworld:domain/task1", "")
        self.assertFalse(runtime.execute("s", {"type": "infeasible"})["reward"]["success"])
        runtime._tasks["s"] = {"evaluator": {"func": "infeasible"}}
        for reason in ("infeasible", "invalid_output", "done"):
            result = runtime.execute("s", {"type": "terminate", "reason": reason})
            self.assertTrue(result["done"])
            self.assertEqual(result["reward"]["total"], 0.0)
        result = runtime.execute("s", {"type": "infeasible"})
        self.assertTrue(result["done"])
        self.assertEqual(result["reward"]["total"], 1.0)
        with self.assertRaises(ValueError):
            validate_action({"type": "infeasible"}, "android")

    def test_reference_timing_isolated_per_sandbox_waits_before_postconfig(self):
        runtime = self.runtime(capacity=2, adaptive_settle=True)
        # Both simulated slots use the same in-process guest HTTP fixture.
        with mock.patch.object(runtime, '_base_url', return_value=f'http://127.0.0.1:{runtime.config.port_base}'), \
                mock.patch('alvarezgui.node_agent.osworld.time.sleep') as sleep:
            runtime.create('ref', reference_timing=True)
            runtime.create('fast')
            self.server.replies['/execute'] = {'output': '[true, true]\n', 'returncode': 0}
            runtime.initialize_task('ref', 'osworld', 'osworld:domain/task1', '', reference_timing=True)
            runtime.initialize_task('fast', 'osworld', 'osworld:domain/task1', '')
            self.assertEqual([path for path, _ in self.server.calls], ['/execute', '/setup/execute', '/setup/execute'])
            probe = self.server.calls[0][1]['command'][2]
            compile(probe, '<keyboard policy>', 'exec')
            self.assertIn("'xset', 'r', 'off'", probe)
            sleep.assert_called_once_with(60)
            controller = Mock()
            controller.get_screenshot.return_value = png(1920, 1080)
            controller.execute_python_command.return_value = {'status': 'success', 'returncode': 0}
            runtime._environments['ref'] = types.SimpleNamespace(controller=controller)
            runtime.observe('ref')
            runtime.execute('ref', {'type': 'tap', 'x': 500, 'y': 500})
            controller.get_screenshot.assert_called_once_with()
            controller.execute_python_command.assert_called_once_with('pyautogui.click(960, 540)')
            sleep.assert_called_once_with(60)
            for sid in ('ref', 'fast'):
                runtime._tasks[sid]['evaluator']['postconfig'] = [{'type': 'sleep', 'parameters': {'seconds': 1}}]
            self.server.replies['/execute'] = {'output': 'done'}
            result = runtime.finish_at_step_limit('ref')
            self.assertEqual(result['reward']['total'], 1)
            self.assertEqual(result['reward']['termination_reason'], 'max_steps')
            self.assertEqual(result['reward']['osworld_timing'], 'reference')
            self.assertEqual(sleep.call_args_list, [mock.call(60), mock.call(20), mock.call(1)])
            sleep.reset_mock()
            result = runtime.execute('fast', {'type': 'terminate'})
            self.assertEqual(result['reward']['osworld_timing'], 'fast')
            sleep.assert_called_once_with(1)
            sleep.reset_mock()
            runtime._tasks['ref'] = {'evaluator': {'func': 'infeasible'}}
            self.assertEqual(runtime.finish_at_step_limit('ref')['reward']['total'], 0)
            self.assertEqual(runtime.execute('ref', {'type': 'infeasible'})['reward']['total'], 1)
            self.assertEqual(sleep.call_args_list, [mock.call(20), mock.call(20)])
        runtime.destroy('ref')
        self.assertNotIn('ref', runtime._reference_timing)
        with self.assertRaises(RuntimeOperationError):
            runtime.finish_at_step_limit('ref')

    def test_fast_office_settles_once_before_postconfig_for_both_terminal_paths(self):
        runtime = self.runtime()
        runtime.create('s')
        runtime._tasks['s'] = {'snapshot': 'libreoffice_impress', 'evaluator': {'func': 'infeasible'}}
        events = []
        with mock.patch('alvarezgui.node_agent.osworld.time.sleep', side_effect=events.append), \
                mock.patch.object(runtime, '_apply_setup', side_effect=lambda *_a, **_kw: events.append('post')):
            runtime.finish_at_step_limit('s')
            runtime.execute('s', {'type': 'terminate'})
            runtime._reference_timing.add('s')
            runtime.finish_at_step_limit('s')
        self.assertEqual(events, [1, 'post', 1, 'post', 20, 'post'])

    def test_fast_submission_waits_once_after_postconfig_only_for_guest_results(self):
        runtime = self.runtime()
        runtime.create('s')
        evaluator = {'func': ['exact_match', 'exact_match'],
                     'result': [{'type': 'vm_file', 'path': '/a'}, {'type': 'vm_file', 'path': '/b'}],
                     'postconfig': [{'type': 'sleep', 'parameters': {'seconds': 0.5}}]}
        runtime._tasks['s'] = {'evaluator': evaluator}
        events = []
        with mock.patch('alvarezgui.node_agent.osworld.time.sleep', side_effect=events.append), \
                mock.patch.object(osworld_tasks, 'score', side_effect=lambda *_: events.append('score') or 1.0):
            runtime.finish_at_step_limit('s')
            self.assertEqual(events, [0.5, 2, 'score'])
            events.clear()
            runtime._reference_timing.add('s')
            runtime.finish_at_step_limit('s')
            self.assertEqual(events, [20, 0.5, 'score'])
            events.clear()
            runtime._reference_timing.clear()
            evaluator.update(result={'type': 'rule'}, expected={'type': 'vm_file'})
            runtime.execute('s', {'type': 'terminate'})
            self.assertEqual(events, [0.5, 'score'])

    def test_reference_controller_does_not_fallback_or_replay_partial_input(self):
        runtime = self.runtime()
        runtime.create('s', reference_timing=True)
        controller = Mock()
        runtime._environments['s'] = types.SimpleNamespace(controller=controller)
        client = runtime._desktops['s'] = Mock()  # a stale client must not change routing
        with mock.patch.object(runtime, '_screenshot') as capture, mock.patch.object(runtime, '_pyautogui') as legacy:
            for payload in (None, b'not a PNG'):
                controller.get_screenshot.return_value = payload
                with self.assertRaises(RuntimeOperationError):
                    runtime.observe('s')
            controller.get_screenshot.return_value = png(1920, 1080)
            runtime.observe('s')
            swipe = dict(type='swipe', x1=0, y1=0, x2=500, y2=500, duration_ms=300)
            for response in (None, {}, {'status': 'error', 'returncode': 0}, {'returncode': 1}):
                controller.execute_python_command.reset_mock()
                controller.execute_python_command.return_value = response
                with self.assertRaisesRegex(RuntimeOperationError, 'outcome unknown'):
                    runtime.execute('s', swipe)
                controller.execute_python_command.assert_called_once_with(
                    "pyautogui.moveTo(0, 0); pyautogui.dragTo(960, 540, 0.30, button='left')")
            client.request.assert_not_called()
            legacy.assert_not_called()
            capture.assert_not_called()

    @mock.patch('alvarezgui.node_agent.osworld_template.wait_running')
    def test_reference_template_has_no_agent_process_or_port_and_releases_mode(self, wait):
        from dataclasses import replace

        runtime = self.template_runtime()
        runtime.config = replace(runtime.config, desktop_agent=True)
        self.server.replies['/execute'] = {'returncode': 0}
        with mock.patch.object(runtime, '_start_desktop') as start:
            runtime.create('s', reference_timing=True)
            self.assertIn('s', runtime.restored)
            run = next(c.args for c in runtime._docker.call_args_list if c.args[0] == 'run')
            self.assertNotIn('127.0.0.1::5001', run)
            self.assertNotIn('hostfwd=tcp::5001', run[run.index('-netdev') + 1])
            start.assert_not_called()
            runtime.destroy('s')
            runtime.create('s')
            start.assert_called_once_with('s')
            self.assertNotIn('s', runtime._reference_timing)

    def test_failed_reference_creation_clears_mode(self):
        runtime = self.runtime()
        with mock.patch.object(runtime, '_docker_run', side_effect=RuntimeOperationError('failed')):
            with self.assertRaisesRegex(RuntimeOperationError, 'failed'):
                runtime.create('s', reference_timing=True)
        self.assertNotIn('s', runtime._reference_timing)
        self.assertNotIn('s', runtime._port_for)

    def test_autorepeat_probe_errors_are_best_effort_like_upstream(self):
        runtime = self.runtime()
        for failure in (RuntimeOperationError('guest not ready'), ValueError('bad response')):
            with mock.patch.object(runtime, '_command', side_effect=failure) as command, \
                    self.assertLogs('alvarezgui.node_agent.osworld', level='WARNING'):
                runtime._disable_key_autorepeat('s')
                command.assert_called_once()

    def test_setup_stdout_and_verification(self) -> None:
        runtime = self.runtime()
        runtime.create("s")
        self.server.replies["/setup/execute"] = {"output": "saved", "returncode": 0}
        self.server.replies["/execute"] = {"returncode": 0}
        runtime._apply_setup("s", [{"type": "command", "parameters": {"command": ["true"], "stdout": "a"}},
                                   {"type": "execute_with_verification", "parameters": {
                                       "command": ["true"], "verification": {"command_success": "test -f /a"}}}])
        self.assertFalse(self.server.calls[0][1]["shell"])
        self.assertEqual(self.server.calls[-1], ("/execute", {"command": "test -f /a", "shell": True}))
        self.assertEqual(Path(runtime._getter("s", {"type": "cache_file", "path": "a"})).read_text(), "saved")
        with self.assertRaisesRegex(RuntimeOperationError, 'cache file missing'):
            runtime._getter('s', {'type': 'cache_file', 'path': 'missing.out'})
        self.assertEqual(runtime._getter('s', {'type': 'rule', 'rules': []}), [])
        with self.assertRaises(osworld_tasks.UnsupportedOsworldTask):
            runtime._cached("s", "../outside")

    def test_failed_setup_command_aborts_but_postconfig_can_find_no_submission(self) -> None:
        runtime = self.runtime()
        runtime.create("s")
        self.server.replies["/setup/execute"] = {"returncode": 1, "output": ""}
        steps = [{"type": "execute", "parameters": {"command": ["false"]}}]
        with self.assertRaisesRegex(RuntimeOperationError, "exited 1"):
            runtime._apply_setup("s", steps)
        runtime._apply_setup("s", steps, initializing=False)

    def test_chrome_preference_setup_does_not_depend_on_apt(self) -> None:
        runtime = self.runtime()
        runtime.create("s")
        sudo = "echo {CLIENT_PASSWORD} | sudo -S "
        runtime._apply_setup("s", [
            {"type": "execute", "parameters": {"command": f"{sudo}apt update -y && {sudo}apt install jq -y", "shell": True}},
            {"type": "execute", "parameters": {"shell": True, "command": (
                "cd /home/user/.config/google-chrome/Default && jq '. + "
                "{\"session\":{\"restore_on_startup\":4}}' Preferences > temp && mv temp Preferences")}},
        ])
        self.assertEqual(len(self.server.calls), 1)
        command = self.server.calls[0][1]["command"]
        self.assertIn("python3 -c", command)
        self.assertIn("restore_on_startup", command)
        self.assertNotIn("jq", command)

    def test_ubuntu_setup_uses_user_index_and_preloaded_apt_lists(self) -> None:
        runtime = self.runtime(guest_proxy="http://example.test:8891")
        runtime.create("s")
        sudo = "echo {CLIENT_PASSWORD} | sudo -S "
        steps = [
            {"type": "execute", "parameters": {"command": ["update-desktop-database"]}},
            {"type": "command", "parameters": {"command": f"{sudo}apt-get update && {sudo}apt-get install sysstat",
                                                "shell": True}},
            {"type": "command", "parameters": {"shell": True, "command": (
                'SETTINGS_PATH="$HOME/.config/Code/User/settings.json"; '
                '''jq '. + {"workbench.colorTheme": "Red"}' "$SETTINGS_PATH"''')}},
        ]
        runtime._apply_setup("s", steps)
        desktop, apt, theme = [payload["command"] for path, payload in self.server.calls]
        self.assertEqual(desktop, ["update-desktop-database", "/home/user/.local/share/applications"])
        self.assertNotIn("update", apt)
        self.assertIn("Acquire::https::Proxy=http://example.test:8891", apt)
        self.assertIn("install -y sysstat && command -v sar", apt)
        self.assertTrue(theme.startswith("python3 -c "))
        self.assertIn("workbench.colorTheme", theme)
        self.assertNotIn("jq", theme)

    def test_sysstat_staging_only_uses_the_pinned_candidate_during_setup(self):
        from alvarezgui.node_agent.osworld import _SYSSTAT_SHA256

        runtime = self.runtime(download_proxy='http://example.test:8891')
        runtime.create('s')
        step = {'type': 'command', 'parameters': {'shell': True, 'command':
                'echo {CLIENT_PASSWORD} | sudo -S apt-get update && echo {CLIENT_PASSWORD} | sudo -S apt-get install sysstat'}}
        with mock.patch.object(runtime, '_command', return_value='SHA256: wrong') as metadata, \
                mock.patch.object(runtime, '_fetch') as fetch, mock.patch.object(runtime, '_upload') as upload:
            runtime._apply_setup('s', [step])
            self.assertIn('apt-get install -y sysstat', self.server.calls[-1][1]['command'])
            fetch.assert_not_called()
            metadata.return_value = 'SHA256: ' + _SYSSTAT_SHA256 + '\n'
            runtime._apply_setup('s', [step])
            self.assertEqual(fetch.call_args.kwargs['checksum'], _SYSSTAT_SHA256)
            self.assertTrue(fetch.call_args.args[0].startswith('https://security.ubuntu.com/ubuntu/'))
            upload.assert_called_once()
            command = self.server.calls[-1][1]['command']
            self.assertIn('sha256sum -c - &&', command)
            self.assertIn('dpkg -i ' + upload.call_args.args[1], command)
            self.assertIn('command -v sar', command)
            runtime._apply_setup('s', [step], initializing=False)
            self.assertEqual(fetch.call_count, 1)
            self.assertNotIn('dpkg -i', self.server.calls[-1][1]['command'])
            fetch.side_effect = RuntimeOperationError('checksum mismatch')
            with self.assertRaisesRegex(RuntimeOperationError, 'checksum mismatch'):
                runtime._apply_setup('s', [step])
            upload.assert_called_once()
            self.assertEqual(len(self.server.calls), 3)

    def test_pinned_sysstat_needs_no_download_proxy(self):
        from alvarezgui.node_agent.osworld import _SYSSTAT_SHA256, _SYSSTAT_URL

        fixtures = Path(self.tmp.name) / 'fixtures'
        fixtures.mkdir()
        key = hashlib.sha256(_SYSSTAT_URL.encode()).hexdigest()
        (fixtures / 'manifest.json').write_text(json.dumps({key: _SYSSTAT_SHA256}))
        step = {'type': 'command', 'parameters': {'shell': True, 'command':
                'echo {CLIENT_PASSWORD} | sudo -S apt-get update && echo {CLIENT_PASSWORD} | sudo -S apt-get install sysstat'}}
        for options in ({'fixture_dir': fixtures},
                        {'fixture_cache_dir': fixtures, 'guest_proxy': 'http://example.test:8891'}):
            runtime = self.runtime(**options)
            runtime.create('s')
            with mock.patch.object(runtime, '_stage_sysstat', return_value='command -v sar') as stage:
                runtime._apply_setup('s', [step])
                stage.assert_called_once_with('s')
                self.assertEqual(self.server.calls[-1][1]['command'], 'command -v sar')
            runtime.destroy('s')

    def test_system_setup_checks_missing_account_and_directory_only(self) -> None:
        runtime = self.runtime()
        runtime.create("s")
        commands = ["mkdir /home/test1", "echo {CLIENT_PASSWORD} | sudo -S su - charles"]
        steps = [{"type": "execute", "parameters": {"command": command, "shell": True}} for command in commands]
        runtime._apply_setup("s", steps)
        directory, missing = [p["command"] for _, p in self.server.calls]
        self.assertIn("mkdir -p /home/test1 && test -d /home/test1", directory)
        self.assertEqual(missing, "getent passwd charles >/dev/null; test $? -eq 2")
        self.server.replies["/setup/execute"] = {"returncode": 1}
        with self.assertRaisesRegex(RuntimeOperationError, "exited 1"):
            runtime._apply_setup("s", steps[1:])
        with self.assertRaisesRegex(RuntimeOperationError, "evaluator dependency"):
            runtime._apply_setup("s", [{"type": "execute", "parameters": {
                "command": "sudo -S apt-get install -y expect", "shell": True}}], initializing=False)

    def test_extension_install_waits_and_verifies_exact_id(self) -> None:
        runtime = self.runtime(guest_proxy="http://example.test:8891")
        runtime.create("s")
        steps = [{"type": "command", "parameters": {"command": ["code", "--install-extension", "ms-python.python"]}}]
        with mock.patch.object(runtime, "_command", side_effect=["", "0", "ms-python.python\n"]) as command, \
                mock.patch("alvarezgui.node_agent.osworld.time.sleep"):
            runtime._apply_setup("s", steps)
        self.assertEqual(command.call_args.args[1], ["code", "--list-extensions"])
        self.assertEqual(len(self.server.calls), 1)
        path, payload = self.server.calls[0]
        self.assertEqual(path, "/setup/launch")
        self.assertIn("HTTPS_PROXY=http://example.test:8891", payload["command"][2])
        self.assertIn("code --install-extension ms-python.python", payload["command"][2])
        for replies, error in [(["124"], "exit 124"), (["0", "ms-python.python-other"], "missing")]:
            with mock.patch.object(runtime, "_command", side_effect=replies), self.assertRaisesRegex(RuntimeOperationError, error):
                runtime._apply_setup("s", steps)

    def test_guest_proxy_is_scoped_to_chrome_and_installers(self) -> None:
        proxy = "http://example.test:8891"
        runtime = self.runtime(guest_proxy=proxy)
        runtime.create("s")
        env = Mock()
        chrome = ["google-chrome", "--remote-debugging-port=1337"]
        apt = "sudo -S apt-get update && sudo -S apt-get install sysstat"
        commands = [apt, ["pip", "install", "pygame"], ["code", "--install-extension", "example.extension"],
                    ["code"], ["true"], "echo 'apt-get install hello'"]
        before = {k: v for k, v in os.environ.items() if k.lower().endswith("_proxy")}
        with mock.patch.object(runtime, "_environment", return_value=env):
            runtime._apply_setup("s", [{"type": "launch", "parameters": {"command": chrome}}])
            runtime._apply_setup("s", [{"type": "command", "parameters": {"command": cmd, "shell": isinstance(cmd, str)}}
                                       for cmd in commands])
        launch = env.setup_controller._launch_setup.call_args.kwargs["command"]
        self.assertIn(f"--proxy-server={proxy}", launch)
        self.assertIn("127.0.0.1", launch[2])
        self.assertEqual(chrome, ["google-chrome", "--remote-debugging-port=1337"])
        sent = [payload["command"] for path, payload in self.server.calls if path == "/setup/execute"]
        self.assertEqual(sent[0].count(f"Acquire::https::Proxy={proxy}"), 2)
        self.assertIn("install -y sysstat", sent[0])
        self.assertEqual(sent[1], ["pip", "install", "--proxy", proxy, "pygame"])
        self.assertIn(f"HTTPS_PROXY={proxy}", sent[2])
        self.assertEqual(sent[2][-3:], commands[2])
        self.assertEqual(sent[3:], commands[3:])
        self.assertEqual(before, {k: v for k, v in os.environ.items() if k.lower().endswith("_proxy")})
        self.assertNotIn(proxy, str(runtime._docker.call_args))

    def test_vs_code_launch_uses_only_explicit_guest_proxy_and_preserves_arguments(self):
        command = ['code', '-g', '/home/user/Desktop/doc_proc/']
        step = {'type': 'launch', 'parameters': {'command': command}}
        for proxy in ('', 'http://example.test:8891'):
            runtime = self.runtime(guest_proxy=proxy, download_proxy='http://fixtures.test:8891')
            env = Mock()
            with mock.patch.object(runtime, '_environment', return_value=env):
                runtime._apply_setup('s', [step])
            launched = env.setup_controller._launch_setup.call_args.kwargs['command']
            self.assertEqual(command, ['code', '-g', '/home/user/Desktop/doc_proc/'])
            if proxy:
                self.assertEqual(launched[:2], ['code', f'--proxy-server={proxy}'])
                self.assertIn('127.0.0.1', launched[2])
                self.assertEqual(launched[3:], command[1:])
            else:
                self.assertEqual(launched, command)

    def test_desktop_proxy_is_opt_in_and_applied_before_task_setup(self):
        proxy = 'http://example.test:8891'
        for options in ({}, {'guest_proxy': 'https://example.test:8891'},
                        {'guest_proxy': proxy, 'fixture_dir': self.tasks}):
            with self.assertRaisesRegex(ValueError, 'desktop proxy'):
                self.runtime(desktop_proxy=True, **options)
        runtime = self.runtime(guest_proxy=proxy, desktop_proxy=True)
        runtime.create('s')
        self.server.replies['/execute'] = {'returncode': 0}
        runtime.initialize_task('s', 'osworld', 'osworld:domain/task1', '')
        self.assertEqual([path for path, _ in self.server.calls], ['/execute', '/setup/execute'])
        args = self.server.calls[0][1]['command']
        self.assertEqual(args[-2:], ['example.test', '8891'])
        self.assertIn('ignore-hosts', args[2])
        self.assertNotIn(proxy, str(runtime._docker.call_args))
        self.server.replies['/execute'] = {'returncode': 1}
        with self.assertRaisesRegex(RuntimeOperationError, 'GNOME desktop proxy'):
            runtime.initialize_task('s', 'osworld', 'osworld:domain/task1', '')
        self.assertEqual(self.server.calls[-1][0], '/execute')

    def test_offline_vscode_only_fails_marketplace_lookup_on_editor_launch(self):
        fixtures = Path(self.tmp.name) / 'offline'
        fixtures.mkdir()
        (fixtures / 'manifest.json').write_text(json.dumps({'a' * 64: 'b' * 64}))
        for options in ({}, {'fixture_cache_dir': fixtures},
                        {'fixture_dir': fixtures, 'guest_proxy': 'http://example.test:8891'}):
            with self.assertRaisesRegex(ValueError, 'offline VS Code'):
                self.runtime(offline_vscode=True, **options)
        for enabled in (False, True):
            runtime = self.runtime(fixture_dir=fixtures, offline_vscode=enabled)
            env = Mock()
            launch = env.setup_controller._launch_setup
            for command, setup in [(['code', '/home/user/project'], True), (['code'], False),
                                   (['google-chrome'], True), ('code', True)]:
                step = {'type': 'launch', 'parameters': {'command': command}}
                original = command[:]
                with mock.patch.object(runtime, '_environment', return_value=env):
                    runtime._apply_setup('s', [step], initializing=setup)
                expected = original
                if enabled and setup and original[:1] == ['code']:
                    expected = ['code', '--host-resolver-rules=MAP marketplace.visualstudio.com ~NOTFOUND',
                                *original[1:]]
                self.assertEqual(launch.call_args.kwargs['command'], expected)
                self.assertEqual(command, original)

    def test_grading_proxy_does_not_change_setup_or_browser(self):
        proxy = 'http://example.test:8891'
        runtime = self.runtime(grading_proxy=proxy)
        runtime.create('s')
        step = {'type': 'command', 'parameters': {'command': 'pip install pysrt', 'shell': True}}
        runtime._apply_setup('s', [step])
        self.assertEqual(self.server.calls[-1][1]['command'], 'pip install pysrt')
        runtime._apply_setup('s', [step], initializing=False)
        self.assertEqual(self.server.calls[-1][1]['command'], f'pip install --proxy {proxy} pysrt')
        self.assertFalse(runtime.config.guest_proxy)
        self.server.replies['/setup/execute'] = {'returncode': 1}
        with self.assertRaisesRegex(RuntimeOperationError, 'dependency setup failed'):
            runtime._apply_setup('s', [step], initializing=False)

    def test_download_proxy_does_not_enable_guest_proxy(self) -> None:
        runtime = self.runtime(download_proxy="http://example.test:8891")
        runtime.create("s")
        cmd = ["pip", "install", "pygame"]
        runtime._apply_setup("s", [{"type": "command", "parameters": {"command": cmd}}])
        self.assertEqual(self.server.calls[-1][1]["command"], cmd)
        for bad in ('http://user@example.test:80', 'http://:secret@example.test:80', 'http://u:@example.test:80',
                    'http://u:bad%XY@example.test:80', 'https://u%3Aa:secret@host:80', 'http://u:p@ss@host:80',
                    'http://u:p@host:80/path', 'http://u:p\n@host:80', 'http://example.test:80;true',
                    'http://host:65536', 'http://host:0'):
            for key in ('guest_proxy', 'grading_proxy'):
                with self.assertRaises(ValueError) as ctx:
                    self.runtime(**{key: bad})
                self.assertNotIn(bad, str(ctx.exception))

    def test_authenticated_proxy_scoped_to_guest_and_upstream(self):
        guest = 'https://user:sample%40password@example.test:8893'
        grading = 'http://grader:other%23password@example.test:8892'
        runtime = self.runtime(guest_proxy=guest, desktop_proxy=True, grading_proxy=grading)
        runtime.create('s')
        self.server.replies['/execute'] = {'returncode': 0, 'output': '31001\n'}
        runtime._configure_desktop_proxy('s')
        self.assertEqual(self.server.calls[-1][1]['command'][-2:], ['127.0.0.1', '31001'])
        env = Mock()
        with mock.patch.object(runtime, '_environment', return_value=env):
            for app in ('google-chrome', 'code'):
                runtime._apply_setup('s', [{'type': 'launch', 'parameters': {'command': [app]}}])
                args = env.setup_controller._launch_setup.call_args.kwargs['command']
                self.assertEqual(args[1], '--proxy-server=http://127.0.0.1:31001')
        step = {'type': 'command', 'parameters': {'command': 'pip install pysrt', 'shell': True}}
        runtime._apply_setup('s', [step])
        self.assertEqual(self.server.calls[-1][1]['command'], 'pip install --proxy http://127.0.0.1:31001 pysrt')
        self.assertEqual(len(self.server.uploaded), 1)
        self.server.replies['/execute']['output'] = '31002\n'
        runtime._apply_setup('s', [step], initializing=False)
        self.assertEqual(self.server.calls[-1][1]['command'], 'pip install --proxy http://127.0.0.1:31002 pysrt')
        self.assertEqual(len(self.server.uploaded), 2)
        for proxy in (guest, grading):
            self.assertTrue(any(proxy.encode() in body for body in self.server.uploaded.values()))
            self.assertNotIn(proxy.split('@')[0], repr((runtime.config, self.server.calls, runtime._docker.call_args)))
        runtime.destroy('s')
        self.assertFalse(runtime._proxy_endpoints)

    def test_failed_proxy_start_never_falls_back_to_direct(self):
        runtime = self.runtime(grading_proxy='https://user:secret@example.test:8893')
        runtime.create('s')
        self.server.replies['/execute'] = {'returncode': 0, 'output': '0;unsafe'}
        step = {'type': 'command', 'parameters': {'command': ['pip', 'install', 'pysrt']}}
        with self.assertRaisesRegex(RuntimeOperationError, 'guest proxy initialization failed'):
            runtime._apply_setup('s', [step], initializing=False)
        self.assertNotIn('/setup/execute', [path for path, _ in self.server.calls])
        self.assertEqual(self.server.calls[-1][1]['command'][:2], ['rm', '-f'])

    def test_chrome_navigation_failure_is_not_a_model_miss(self) -> None:
        runtime = self.runtime()
        runtime.create("s")
        playwright = mock.MagicMock()
        setup = Mock()
        browser = setup._connect_chrome_over_cdp.return_value
        context = Mock(pages=[Mock()])
        browser.contexts = [context]
        page = context.new_page.return_value
        page.url = "https://example.test/"
        page.title.return_value = "Example"
        page.goto.return_value.status = 503
        env = types.SimpleNamespace(vm_ip="127.0.0.1", chromium_port=9222)
        with mock.patch.dict(sys.modules, {"playwright.sync_api": playwright, "desktop_env.controllers.setup": setup}), \
                mock.patch.object(runtime, "_environment", return_value=env):
            with self.assertRaisesRegex(RuntimeOperationError, "HTTP 503"):
                runtime._open_tabs("s", ["https://example.test/"])
            browser.close.assert_called_once()
            context.pages[0].close.assert_not_called()
            page.goto.return_value.status = 200
            page.title.return_value = "Access Denied"
            with self.assertRaisesRegex(RuntimeOperationError, "navigation blocked"):
                runtime._open_tabs("s", ["https://example.test/"])
            context.pages[0].close.assert_not_called()
            page.title.return_value = "Example"
            runtime._open_tabs("s", ["https://example.test/"])
            context.pages[0].close.assert_called_once()

    def test_evaluator_page_error_is_not_an_empty_submission(self) -> None:
        runtime = self.runtime()
        spec = {"type": "page_info", "url": "https://example.test/cart/"}
        getter = Mock()
        with mock.patch.object(osworld_tasks, "upstream_getter", return_value=getter), \
                mock.patch.object(runtime, "_environment"):
            for title, content in [("Connection failed", ""), ("Load timeout", "<html></html>")]:
                getter.return_value = {"title": title, "content": content}
                with self.assertRaisesRegex(RuntimeOperationError, "evaluator page"):
                    runtime._getter("s", spec)
            getter.return_value = {"title": "Cart", "content": "<html>empty cart</html>"}
            self.assertEqual(runtime._getter("s", spec), getter.return_value)

    def test_upstream_setup_and_getter_share_environment_until_teardown(self) -> None:
        runtime = self.runtime(capacity=3)
        runtime.create("s")
        setup, controller, getter = Mock(), Mock(), Mock(return_value="tabs")
        modules = {"desktop_env.controllers.setup": types.SimpleNamespace(SetupController=setup),
                   "desktop_env.controllers.python": types.SimpleNamespace(PythonController=controller),
                   "desktop_env.evaluators.getters": types.SimpleNamespace(get_open_tabs_info=getter)}
        with mock.patch.dict(sys.modules, modules):
            runtime._apply_setup("s", [{"type": "chrome_close_tabs", "parameters": {"urls_to_close": ["about:blank"]}}])
            setup.return_value._chrome_close_tabs_setup.assert_called_once_with(urls_to_close=["about:blank"])
            self.assertEqual(runtime._getter("s", {"type": "open_tabs_info"}), "tabs")
            env = getter.call_args.args[0]
            self.assertIs(env.setup_controller, setup.return_value)
            self.assertEqual(env.chromium_port, env.server_port + 1)
            self.assertEqual(env.vlc_port, env.server_port + 2)
            self.assertTrue(Path(env.cache_dir).is_dir())
        runtime.destroy("s")
        self.assertNotIn("s", runtime._environments)

    def test_unsupported_setup_step_is_refused_at_initialize(self) -> None:
        (self.tasks / "domain" / "task4.json").write_text(json.dumps({
            "instruction": "Open the cloud drive.",
            "config": [{"type": "googledrive", "parameters": {"operate": []}}],
            "evaluator": {"func": "exact_match", "result": {"type": "literal", "value": 1},
                          "expected": {"type": "rule", "rules": {"expected": 1}}},
        }), encoding="utf-8")
        runtime = self.runtime()
        runtime.create("s")
        with self.assertRaises(osworld_tasks.UnsupportedOsworldTask):
            runtime.initialize_task("s", "osworld", "osworld:domain/task4", "")

    def test_unsupported_evaluator_is_refused_before_the_policy_runs(self) -> None:
        (self.tasks / "domain" / "task2.json").write_text(json.dumps({
            "instruction": "Look at it.",
            "evaluator": {"func": "vm_screenshot_diff", "result": {}, "expected": {}},
        }), encoding="utf-8")
        runtime = self.runtime()
        runtime.create("s")
        with self.assertRaises(osworld_tasks.UnsupportedOsworldTask):
            runtime.initialize_task("s", "osworld", "osworld:domain/task2", "")

    def test_action_the_task_does_not_offer_is_invalid_not_an_environment_failure(self) -> None:
        runtime = self.runtime()
        runtime.create("s")
        result = runtime.execute("s", {"type": "back"})
        self.assertTrue(result["reward"]["invalid_action"])
        self.assertFalse(result["done"])
        self.assertEqual(self.server.calls, [])

    def test_capacity_changes_preserve_live_port_triples_and_drain_on_shrink(self):
        runtime = self.runtime()
        runtime._wait_ready = Mock()
        base = runtime.config.port_base
        runtime.create('a')
        runtime.set_capacity(3)
        runtime.create('b')
        runtime.create('c')
        self.assertEqual(runtime._port_for, {'a': base, 'b': base + 3, 'c': base + 6})
        ports = [arg for call in runtime._docker.call_args_list for arg in call.args if arg.startswith('127.0.0.1:')]
        self.assertEqual([int(arg.split(':')[1]) for arg in ports], list(range(base, base + 9)))
        runtime.set_capacity(1)
        runtime.destroy('a')
        runtime.destroy('b')
        self.assertEqual(runtime._free_ports, [base])
        self.assertEqual(runtime._port_for, {'c': base + 6})
        runtime.set_capacity(3)
        self.assertEqual(runtime._free_ports, [base, base + 3])
        runtime.destroy('c')
        self.assertEqual(runtime._free_ports, [base, base + 3, base + 6])
        with self.assertRaises(ValueError):
            runtime.set_capacity(65536)

    def test_worker_lock_and_reaping_are_scoped_to_node_and_state_directory(self):
        runtime = self.runtime()
        self.assertNotIn('worker=', str(runtime._docker.call_args_list))
        runtime.start_worker('one')
        self.addCleanup(runtime._worker_lock.close)
        owner = runtime._owner
        self.assertIn(f'label=alvarez.osworld.worker={owner}', runtime._docker.call_args.args)
        runtime._docker_run('a', runtime.config.port_base)
        self.assertIn(f'alvarez.osworld.worker={owner}', runtime._docker.call_args.args)
        self.assertIn(f'alvarez-osworld-{owner}-a', runtime._docker.call_args.args)
        successor = self.runtime()
        with self.assertRaises(BlockingIOError):
            successor.start_worker('one')
        successor._docker.assert_not_called()
        runtime._worker_lock.close()
        cid = 'a' * 64
        listing = f'{cid} alvarez-osworld-{owner}-a\n' + 'b' * 64 + ' alvarez-osworld-other-x\n'
        successor._docker.return_value = CompletedProcess([], 0, listing.encode(), b'')
        successor.start_worker('one')
        self.addCleanup(successor._worker_lock.close)
        self.assertEqual(successor._docker.call_count, 2)
        successor._docker.assert_called_with('rm', '-f', '-v', cid, check=True)

    @mock.patch('alvarezgui.node_agent.osworld.time.sleep')
    def test_pause_retries_only_transient_freezer_failure(self, sleep):
        runtime = self.runtime()
        runtime.create('s')
        runtime._docker.reset_mock()
        runtime._docker.side_effect = [RuntimeOperationError('unable to freeze'),
                                       CompletedProcess([], 0, b'false\n', b''),
                                       CompletedProcess([], 0, b'', b'')]
        self.assertEqual(runtime.pause('s').state, SandboxState.PAUSED)
        self.assertEqual([c.args[0] for c in runtime._docker.call_args_list], ['pause', 'inspect', 'pause'])
        sleep.assert_called_once()

    def test_pause_checks_if_already_frozen_and_propagates_other_errors(self):
        runtime = self.runtime()
        runtime.create('s')
        runtime._docker.side_effect = [RuntimeOperationError('not running'), RuntimeOperationError('unable to freeze'),
                                       CompletedProcess([], 0, b'true\n', b'')]
        with self.assertRaisesRegex(RuntimeOperationError, 'not running'):
            runtime.pause('s')
        self.assertEqual(runtime.pause('s').state, SandboxState.PAUSED)

    def test_cached_upstream_module_waits_for_import_completion(self):
        name = 'desktop_env.controllers.python'
        partial, complete = types.SimpleNamespace(), types.SimpleNamespace(PythonController=Mock())
        with mock.patch.dict(sys.modules, {name: partial}), \
             mock.patch.object(osworld_tasks.importlib, 'import_module', return_value=complete) as loader:
            self.assertIs(osworld_tasks.upstream_module(name), complete)
            loader.assert_called_once_with(name)

    def test_resume_probes_x_without_discarding_another_frame(self):
        runtime = self.runtime()
        self.server.replies['/screen_size'] = {'width': 1920, 'height': 1080}
        with mock.patch.object(runtime, '_screenshot', wraps=runtime._screenshot) as capture:
            runtime.create('s')
            first = runtime.observe('s')
            runtime.pause('s')
            self.assertEqual(runtime.resume('s').state, SandboxState.RUNNING)
            self.assertEqual(self.server.calls, [('/screen_size', {})])
            self.assertEqual(capture.call_count, 2)  # boot + actual observation
            self.server.png += b'changed'
            self.assertNotEqual(first['screen_hash'], runtime.observe('s')['screen_hash'])
            self.assertTrue(runtime.health('s').healthy)
            self.assertEqual(capture.call_count, 4)

    def test_resume_probe_timeout_falls_back_without_replaying_an_action(self):
        import requests

        runtime = self.runtime()
        runtime.create('s')
        runtime.observe('s')
        runtime.pause('s')
        with mock.patch.object(runtime._session, 'post', side_effect=requests.Timeout()) as post, \
             mock.patch.object(runtime, '_screenshot', wraps=runtime._screenshot) as capture:
            self.assertEqual(runtime.resume('s').state, SandboxState.RUNNING)
            post.assert_called_once_with(runtime._base_url('s') + '/screen_size', timeout=2.0)
            capture.assert_called_once()

    def test_resume_without_observation_or_matching_display_uses_full_ready_check(self):
        runtime = self.runtime()
        runtime.create('s')
        with mock.patch.object(runtime, '_wait_ready') as ready:
            runtime.pause('s')
            runtime.resume('s')
            self.assertEqual(self.server.calls, [])
            runtime.observe('s')
            for reply in (None, {}, {'width': 1280, 'height': 720}):
                self.server.replies['/screen_size'] = reply
                runtime.pause('s')
                runtime.resume('s')
            self.assertEqual(ready.call_count, 4)

    def test_container_boots_the_qcow2_with_user_mode_networking(self) -> None:
        disk = Path(self.tmp.name) / "Ubuntu.qcow2"
        disk.write_bytes(b"x")
        runtime = self.runtime(vm_image=disk, kvm=False)
        runtime.create("s")
        args = runtime._docker.call_args.args
        self.assertIn(f"{disk}:/System.qcow2:ro", args)
        self.assertIn("USER_PORTS=5000,9222,8080", args)
        port = self.server.server_address[1]
        self.assertIn(f"127.0.0.1:{port + 1}:9222", args)
        self.assertIn(f"127.0.0.1:{port + 2}:8080", args)
        self.assertIn("KVM=N", args)
        self.assertNotIn("--device", args)
        self.assertNotIn("--memory", args)  # RAM_SIZE sizes the guest; a cap here would OOM it

    def template_runtime(self):
        template = Path(self.tmp.name) / "template"
        template.mkdir()
        runtime = self.runtime(kvm=True, template_dir=template)
        runtime._docker.return_value = CompletedProcess([], 0, b"sha256:123\n", b"")
        sizes = {name: 1 for name in ("memory.bin", "disk.qcow2", "uefi.rom")}
        for name in sizes:
            (template / name).write_bytes(b"x")
        (template / "manifest.json").write_text(json.dumps({"inputs": runtime._template_inputs(), "sizes": sizes}))
        runtime._docker.reset_mock()
        return runtime

    @mock.patch('alvarezgui.node_agent.osworld_template.wait_running')
    def test_qmp_is_private_to_fast_clones_and_lives_until_destroy(self, wait):
        from dataclasses import replace
        from alvarezgui.node_agent import osworld_template

        runtime = self.template_runtime()
        runtime.config = replace(runtime.config, qmp_pause=True)
        self.server.replies['/execute'] = {'returncode': 0}
        runtime.create('s')
        control = wait.call_args.args[0]
        self.assertTrue(control.is_dir())
        runtime.observe('s')
        runtime._docker.reset_mock()
        with mock.patch.object(osworld_template, 'set_paused') as transition:
            for _ in range(2):
                self.assertEqual(runtime.pause('s').state, SandboxState.PAUSED)
            for _ in range(2):
                self.assertEqual(runtime.resume('s').state, SandboxState.RUNNING)
            self.assertEqual(transition.call_args_list, [mock.call(control, True, 5), mock.call(control, False, 5)])
        self.assertEqual(self.server.calls[-1][0], '/screen_size')
        runtime._docker.assert_not_called()
        runtime.destroy('s')
        self.assertFalse(control.exists())
        runtime.create('s', reference_timing=True)
        self.assertFalse(wait.call_args.args[0].exists())
        self.assertFalse(runtime._qmp_controls)
        runtime.destroy('s')

    @mock.patch('alvarezgui.node_agent.osworld_template.wait_running')
    def test_qmp_ambiguous_transition_fails_closed_without_replaying(self, wait):
        from dataclasses import replace
        from alvarezgui.node_agent import osworld_template

        runtime = self.template_runtime()
        runtime.config = replace(runtime.config, qmp_pause=True)
        self.server.replies['/execute'] = {'returncode': 0}
        for operation in ('pause', 'resume'):
            runtime.create('s')
            control = wait.call_args.args[0]
            if operation == 'resume':
                with mock.patch.object(osworld_template, 'set_paused'):
                    runtime.pause('s')
            runtime._docker.reset_mock()
            with mock.patch.object(osworld_template, 'set_paused', side_effect=RuntimeOperationError('lost reply')) as cmd:
                with self.assertRaisesRegex(RuntimeOperationError, 'lost reply'):
                    getattr(runtime, operation)('s')
                self.assertEqual(runtime.health('s').state, SandboxState.ERROR)
                with self.assertRaises(RuntimeOperationError):
                    runtime.execute('s', {'type': 'text', 'text': 'never sent'})
                cmd.assert_called_once()
            runtime._docker.assert_not_called()
            runtime.destroy('s')
            self.assertFalse(control.exists())

    @mock.patch('alvarezgui.node_agent.osworld_template.wait_running', side_effect=[TimeoutError(), None])
    def test_qmp_cleanup_after_retry_and_agent_startup_exception(self, wait):
        from dataclasses import replace

        runtime = self.template_runtime()
        runtime.config = replace(runtime.config, qmp_pause=True, desktop_agent=True)
        self.server.replies['/execute'] = {'returncode': 0}
        with mock.patch.object(runtime, '_start_desktop', side_effect=OSError('failed')), self.assertRaises(OSError):
            runtime.create('s')
        self.assertEqual(wait.call_count, 2)
        self.assertFalse(any(c.args[0].exists() for c in wait.call_args_list))
        self.assertFalse(runtime._qmp_controls or runtime.restored or runtime._port_for)

    @mock.patch('alvarezgui.node_agent.osworld_template.wait_running', side_effect=TimeoutError())
    def test_qmp_cold_fallback_uses_docker_and_never_reuses_failed_controls(self, wait):
        from dataclasses import replace

        runtime = self.template_runtime()
        runtime.config = replace(runtime.config, qmp_pause=True)
        with self.assertLogs(level='WARNING'):
            runtime.create('s')
        self.assertFalse(runtime._qmp_controls or runtime.restored)
        self.assertEqual(len({c.args[0] for c in wait.call_args_list}), 2)
        self.assertFalse(any(c.args[0].exists() for c in wait.call_args_list))
        runtime._docker.reset_mock()
        runtime.pause('s')
        runtime.resume('s')
        self.assertEqual([c.args[0] for c in runtime._docker.call_args_list], ['pause', 'unpause'])
        runtime.destroy('s')

    def test_prefetch_reads_only_validated_template_files_in_order(self):
        runtime = self.template_runtime()
        directory = runtime.config.template_dir
        reads = []
        original = Path.open

        def record(path, *args, **kwargs):
            if args == ('rb',):
                reads.append(path)
            return original(path, *args, **kwargs)

        with mock.patch.object(Path, 'open', record):
            thread = runtime.prefetch_template()
            thread.join(timeout=5)
            self.assertFalse(thread.is_alive())
        self.assertEqual(reads, [directory / f for f in ('memory.bin', 'disk.qcow2', 'uefi.rom')])
        self.assertEqual(runtime._docker.call_count, 1)
        self.assertEqual(runtime._docker.call_args.args[0], 'image')
        self.assertIsNone(self.runtime().prefetch_template())

    def test_prefetch_failure_does_not_disable_later_restores(self):
        runtime = self.template_runtime()
        (runtime.config.template_dir / 'memory.bin').unlink()
        with self.assertLogs(level='WARNING'):
            runtime.prefetch_template().join(timeout=5)
        self.assertEqual(runtime._retry_after, 0)
        self.assertFalse(runtime.restored)

    @mock.patch("alvarezgui.node_agent.osworld_template.wait_running")
    def test_template_uses_read_only_inputs_and_private_overlay(self, wait):
        runtime = self.template_runtime()
        self.server.replies["/execute"] = {"returncode": 0}
        runtime.create("s")
        wait.assert_called_once()
        args = runtime._docker.call_args.args
        self.assertIn(f"{runtime.config.template_dir}:/template:ro", args)
        self.assertIn(f"{runtime.config.vm_image}:/System.qcow2:ro", args)
        self.assertIn("file:/template/memory.bin", args)
        self.assertIn("sha256:123", args)
        self.assertIn("-b /template/disk.qcow2 /boot.qcow2", args[args.index("-ec") + 1])
        self.assertIn("s", runtime.restored)
        self.assertIn("date -s", self.server.calls[-1][1]["command"])
        runtime.destroy("s")
        self.assertFalse(runtime.restored)

    @mock.patch('alvarezgui.node_agent.osworld_template.wait_running')
    def test_desktop_agent_only_on_restored_clones_and_cleaned_on_destroy(self, wait):
        from dataclasses import replace

        runtime = self.template_runtime()
        runtime.config = replace(runtime.config, desktop_agent=True)
        self.server.replies['/execute'] = {'returncode': 0}
        runtime._docker.side_effect = lambda cmd, *args, **kwargs: CompletedProcess(
            [], 0, b'127.0.0.1:45501\n' if cmd == 'port' else b'sha256:123\n', b'')
        with mock.patch.object(_DesktopClient, 'wait_ready'):
            runtime.create('s')
        run = next(c.args for c in runtime._docker.call_args_list if c.args[0] == 'run')
        self.assertIn('127.0.0.1::5001', run)
        self.assertIn('hostfwd=tcp::5001-20.20.20.21:5001', run[run.index('-netdev') + 1])
        client = runtime._desktops['s']
        self.assertEqual(client.url, 'http://127.0.0.1:45501')
        self.assertFalse(client.session.trust_env)
        self.assertEqual(self.server.calls[-1][0], '/setup/launch')
        with mock.patch.object(client.session, 'close') as close:
            runtime.destroy('s')
            close.assert_called_once()
        self.assertNotIn('s', runtime._desktops)
        with mock.patch.object(_DesktopClient, 'wait_ready', side_effect=RuntimeOperationError('offline')), \
                self.assertLogs(level='WARNING'):
            runtime.create('s')
        self.assertIn('s', runtime.restored)
        self.assertNotIn('s', runtime._desktops)
        runtime.observe('s')
        runtime.destroy('s')

    def test_desktop_capture_is_fresh_and_falls_back_without_retrying_actions(self):
        runtime = self.runtime()
        runtime.create('s')
        client = runtime._desktops['s'] = Mock()
        end = b'\x00\x00\x00\x00IEND\xaeB`\x82'
        client.request.side_effect = [png(800, 600) + end, png(640, 480) + end, png(320, 200)]
        self.assertEqual(runtime.observe('s')['screen_width'], 800)
        self.assertEqual(runtime.observe('s')['screen_width'], 640)
        self.assertTrue(runtime.health('s').healthy)  # official server, not /screen
        with self.assertLogs(level='WARNING'):
            self.assertEqual(runtime.observe('s')['screen_width'], 1920)
        self.assertNotIn('s', runtime._desktops)
        client.session.close.assert_called_once()
        with mock.patch.object(runtime, '_pyautogui') as legacy, mock.patch('time.sleep'):
            runtime.execute('s', {'type': 'tap', 'x': 500, 'y': 500})
        legacy.assert_called_once_with('s', 'pyautogui.click(960, 540)')

    def test_desktop_action_timeout_redirect_or_bad_ack_is_not_replayed(self):
        import requests

        runtime = self.runtime()
        runtime.create('s')
        runtime.observe('s')
        client = runtime._desktops['s'] = _DesktopClient(12345, 'test')
        action = {'type': 'tap', 'x': 500, 'y': 500, 'thought': 'not sent'}
        for reply in [requests.Timeout(), Mock(status_code=307), Mock(status_code=500),
                      Mock(status_code=200, content=b'unknown')]:
            with mock.patch.object(client.session, 'post', side_effect=[reply]) as post, \
                    mock.patch.object(runtime, '_pyautogui') as legacy:
                with self.assertRaises(RuntimeOperationError):
                    runtime.execute('s', action)
                post.assert_called_once_with(client.url + '/action', json={'type': 'tap', 'x': 960, 'y': 540},
                                             timeout=5, allow_redirects=False)
                legacy.assert_not_called()
        with mock.patch.object(client, 'request', return_value=b'done') as request, mock.patch('time.sleep') as sleep:
            runtime.execute('s', action)
            sleep.assert_called_once_with(0.3)
            runtime.execute('s', {'type': 'wait', 'duration_ms': 500})
            self.assertTrue(runtime.execute('s', {'type': 'terminate'})['done'])
            self.assertTrue(runtime.execute('s', {'type': 'home'})['reward']['invalid_action'])
            request.assert_called_once()
        runtime.destroy('s')

    def test_guest_action_dispatch_is_data_only(self):
        gui = Mock()
        for kind in ('tap', 'double_click', 'right_click'):
            osworld_desktop.perform(gui, dict(type=kind, x=2, y=3))
        osworld_desktop.perform(gui, dict(type='swipe', x1=1, y1=2, x2=3, y2=4, duration_ms=300))
        osworld_desktop.perform(gui, dict(type='hotkey', keys=['ctrl', 's']))
        osworld_desktop.perform(gui, dict(type='scroll', dy=4, x=11, y=12))
        osworld_desktop.perform(gui, dict(type='enter'))
        text = '"; hello | world?'
        osworld_desktop.perform(gui, dict(type='text', text=text))
        with self.assertRaises(ValueError):
            osworld_desktop.perform(gui, dict(type='execute'))
        self.assertEqual(gui.mock_calls, [mock.call.click(2, 3), mock.call.doubleClick(2, 3),
                         mock.call.rightClick(2, 3), mock.call.moveTo(1, 2),
                         mock.call.dragTo(3, 4, 0.3, button='left'), mock.call.hotkey('ctrl', 's'),
                         mock.call.scroll(-4, x=11, y=12), mock.call.press('enter'), mock.call.write(text)])

    def test_template_invalidated_by_changed_base(self):
        runtime = self.template_runtime()
        runtime.config.vm_image.write_bytes(b"changed")
        with self.assertLogs(level="WARNING"):
            runtime.create("s")
        self.assertNotIn("-incoming", runtime._docker.call_args.args)

    def test_truncated_memory_is_not_restored(self):
        runtime = self.template_runtime()
        (runtime.config.template_dir / "memory.bin").write_bytes(b"")
        with self.assertLogs(level="WARNING"):
            runtime.create("s")
        self.assertNotIn("-incoming", runtime._docker.call_args.args)

    @mock.patch("alvarezgui.node_agent.osworld_template.wait_running", side_effect=[TimeoutError(), None])
    def test_restore_timeout_retries_with_new_container_and_same_ports(self, wait):
        runtime = self.template_runtime()
        self.server.replies['/execute'] = {'returncode': 0}
        with self.assertLogs(level='WARNING'):
            runtime.create('s')
        self.assertIn('s', runtime.restored)
        self.assertEqual(wait.call_count, 2)
        calls = runtime._docker.call_args_list
        self.assertEqual([call.args[0] for call in calls], ['image', 'run', 'rm', 'run'])
        self.assertIn('-incoming', calls[-1].args)
        self.assertEqual([x for x in calls[1].args if x.startswith('127.')],
                         [x for x in calls[-1].args if x.startswith('127.')])

    @mock.patch("alvarezgui.node_agent.osworld_template.wait_running", side_effect=[TimeoutError(), TimeoutError(), None])
    def test_repeated_timeouts_cold_boot_then_recover_after_cooldown(self, wait):
        runtime = self.template_runtime()
        self.server.replies['/execute'] = {'returncode': 0}
        with self.assertLogs(level='WARNING'):
            runtime.create('s')
        self.assertEqual(wait.call_count, 2)
        self.assertNotIn('s', runtime.restored)
        runtime.destroy('s')
        runtime.create('next')
        self.assertEqual(wait.call_count, 2)
        runtime.destroy('next')
        runtime._retry_after = 0
        runtime.create('last')
        self.assertIn('last', runtime.restored)
        self.assertEqual(wait.call_count, 3)

    @mock.patch("alvarezgui.node_agent.osworld_template.wait_running", side_effect=RuntimeOperationError("invalid stream"))
    def test_restore_failure_removes_clone_then_cold_boots_during_cooldown(self, wait):
        runtime = self.template_runtime()
        with self.assertLogs(level="WARNING"):
            self.assertEqual(runtime.create("s").state, SandboxState.READY)
        self.assertEqual([call.args[0] for call in runtime._docker.call_args_list], ["image", "run", "rm", "run"])
        self.assertNotIn("-incoming", runtime._docker.call_args.args)
        self.assertFalse(runtime.restored)
        runtime.destroy("s")
        runtime.create("next")
        wait.assert_called_once()
        self.assertNotIn("-incoming", runtime._docker.call_args.args)

    @mock.patch("alvarezgui.node_agent.osworld_template.wait_running")
    def test_failed_clock_sync_does_not_hand_out_stale_desktop(self, wait):
        runtime = self.template_runtime()
        self.server.replies["/execute"] = {"output": "1234", "returncode": 1}
        with self.assertLogs(level="WARNING"):
            runtime.create("s")
        wait.assert_called_once()
        self.assertNotIn("s", runtime.restored)
        self.assertNotIn("-incoming", runtime._docker.call_args.args)

    @mock.patch("alvarezgui.node_agent.osworld_template.capture", side_effect=RuntimeOperationError("migration"))
    def test_failed_capture_never_publishes_and_reclaims_builder(self, capture):
        runtime = self.runtime(kvm=True)
        target = Path(self.tmp.name) / "template"
        with self.assertRaisesRegex(RuntimeOperationError, "migration"):
            runtime.build_template(target, settle_seconds=0)
        self.assertFalse(target.exists())
        self.assertFalse(capture.call_args.args[0].exists())
        self.assertEqual(runtime._docker.call_args.args[:3], ("rm", "-f", "-v"))
        self.assertFalse(runtime._port_for)

    def test_missing_qcow2_fails_before_a_container_starts(self) -> None:
        runtime = self.runtime(vm_image=Path(self.tmp.name) / "absent.qcow2")
        with self.assertRaises(RuntimeOperationError):
            runtime.create("s")

    def test_failed_guest_input_is_an_invalid_action(self) -> None:
        runtime = self.runtime()
        runtime.create("s")
        runtime.observe("s")
        self.server.replies["/execute"] = {"output": "", "error": "Traceback ...", "returncode": 1}
        result = runtime.execute("s", {"type": "tap", "x": 1, "y": 1})
        self.assertTrue(result["reward"]["invalid_action"])

    def test_health_on_unknown_sandbox_asks_the_consumer_to_create_it(self) -> None:
        # The consumer only creates on SandboxNotFoundError; any other error fails the allocation.
        with self.assertRaises(SandboxNotFoundError):
            self.runtime().health("missing")

    def test_guest_commands_translate_the_desktop_action_set(self) -> None:
        self.assertEqual(_guest_commands({"type": "scroll", "x": 100, "y": 200, "dy": 5}),
                         ["pyautogui.scroll(-5, x=100, y=200)"])
        self.assertEqual(_guest_commands({"type": "hotkey", "keys": ["ctrl", "s"]}),
                         ['pyautogui.hotkey("ctrl", "s")'])
        self.assertEqual(_guest_commands({"type": "double_click", "x": 3, "y": 4}),
                         ["pyautogui.doubleClick(3, 4)"])
        self.assertIsNone(_guest_commands({"type": "home"}))


class OsworldTaskTest(unittest.TestCase):
    def fake_upstream(self, **metrics) -> None:
        """Stand in for the pinned checkout's desktop_env.evaluators.metrics module."""
        module = types.ModuleType("desktop_env.evaluators.metrics")
        for name, func in metrics.items():
            setattr(module, name, func)
        patcher = mock.patch.dict(sys.modules, {"desktop_env.evaluators.metrics": module})
        patcher.start()
        self.addCleanup(patcher.stop)
        osworld_tasks._upstream_metrics.cache_clear()
        self.addCleanup(osworld_tasks._upstream_metrics.cache_clear)

    def test_metrics_missing_locally_are_forwarded_to_the_checkout(self) -> None:
        self.fake_upstream(compare_table=lambda result, expected, **options: float(result == expected))
        evaluator = {
            "func": "compare_table",
            "result": {"type": "vm_file", "path": "/tmp/a.xlsx"},
            "expected": {"type": "rule", "rules": {}},
        }
        self.assertTrue(osworld_tasks.evaluator_supported(evaluator))
        value = osworld_tasks.score(
            {"func": "compare_table",
             "result": {"type": "literal", "value": "same"},
             "expected": {"type": "literal", "value": "same"}},
            lambda spec: spec.get("value"))
        self.assertEqual(value, 1.0)

    def test_builtin_names_use_upstream_without_silent_fallback(self):
        official = Mock(return_value=0.75)
        self.fake_upstream(check_direct_json_object=official)
        spec = {'func': 'check_direct_json_object', 'result': {'x': 1}, 'expected': {'expected': {'x': 1}}}
        self.assertEqual(osworld_tasks.score(spec, Mock()), 0.75)
        official.assert_called_once_with(spec['result'], spec['expected'])
        self.assertIsNone(osworld_tasks.metric('exact_match'))
        with self.assertRaisesRegex(osworld_tasks.UnsupportedOsworldTask, 'unsupported osworld metric'):
            osworld_tasks.score({'func': 'exact_match', 'result': 1}, Mock())

    @unittest.skipUnless(osworld_tasks.upstream_root(), 'needs a configured OSWorld checkout')
    def test_pinned_chrome_contains_metric_handles_substrings_and_missing_keys(self):
        # Actual rule from chrome/7f52cab9. Previously the local implementation
        # returned zero for a valid substring and one for the empty dictionary.
        rules = {'expected': {'q': 'drip coffee maker'}, 'expect_in_result': True}
        for result, expected in (({'q': 'drip coffee maker reviews'}, 1), ({}, 0),
                                 ({'q': 'drip coffee maker', 'page': 1}, 1), ({'q': 'tea'}, 0)):
            spec = {'func': 'check_direct_json_object', 'result': result, 'expected': rules}
            self.assertEqual(osworld_tasks.score(spec, Mock()), expected)

    def test_infeasible_does_not_require_a_result_getter(self) -> None:
        self.assertTrue(osworld_tasks.evaluator_supported({"func": "infeasible"}))
        self.assertFalse(osworld_tasks.evaluator_supported({"func": "infeasible", "postconfig": [{"type": "bogus"}]}))
        self.assertFalse(osworld_tasks.evaluator_supported({"func": ["infeasible"]}))

    def test_missing_submission_and_short_circuit(self) -> None:
        self.fake_upstream(exact_match=lambda actual, rules: float(actual == rules['expected']))
        getter = Mock(side_effect=FileNotFoundError())
        evaluator = {"func": ["exact_match", "exact_match"],
                     "result": [{"type": "cache_file"}, {"type": "vm_file"}]}
        self.assertEqual(osworld_tasks.score(evaluator, getter), 0.0)
        getter.assert_called_once_with({"type": "cache_file"})
        with self.assertRaises(FileNotFoundError):
            osworld_tasks.score({"func": "exact_match", "result": "ok", "expected": {"type": "local_file"}}, getter)

    def test_official_split_ignores_stray_files_and_gates_drive(self) -> None:
        from scripts.build_osworld_task_set import official_lists

        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            (path / "test_all.json").write_text('{"chrome":["b","a"],"multi_apps":["c"]}')
            (path / "test_nogdrive.json").write_text('{"chrome":["b","a"]}')
            default, drive = official_lists(path / "examples")
            self.assertEqual(default, ["chrome/a", "chrome/b"])
            self.assertEqual(drive, ["multi_apps/c"])
            with mock.patch.object(osworld_tasks, "_manifest", return_value={"eval": default, "drive": drive}):
                with mock.patch.dict(os.environ, ALVAREZ_OSWORLD_DRIVE_SETTINGS_DIR=str(path)):
                    self.assertNotIn("osworld-eval-full", osworld_tasks._task_sets())
                    for name in ("google/settings.json", "googledrive/settings.yml"):
                        (path / name).parent.mkdir()
                        (path / name).touch()
                    sets = osworld_tasks._task_sets()
                    self.assertNotIn("osworld-eval", sets)
                    self.assertEqual(len(sets["osworld-eval-full"]["tasks"]), 3)

    def test_verified_and_pending_cover_the_official_catalog_without_overlap(self) -> None:
        from alvarezgui.console_store import EvaluationRequest
        from alvarezgui.node_agent.android_tasks import TASK_SETS

        verified = TASK_SETS["osworld-eval-verified"]
        pending = TASK_SETS["osworld-eval-pending"]
        self.assertEqual(verified["purpose"], pending["purpose"])
        self.assertEqual(verified["purpose"], "eval")
        self.assertEqual((len(verified["tasks"]), len(pending["tasks"])), (347, 21))
        passed = {t["app_image"] for t in verified["tasks"]}
        waiting = {t["app_image"] for t in pending["tasks"]}
        official = {f"osworld:{entry}" for entry in osworld_tasks.no_drive_tasks()}
        self.assertEqual(len(official), 360)
        drive = {f"osworld:{entry}" for entry in osworld_tasks.DRIVE_TASKS}
        self.assertFalse(passed & waiting)
        self.assertEqual(len(passed | waiting), 368)
        self.assertEqual(passed | waiting, official | drive)
        self.assertEqual(waiting - official, drive)
        self.assertEqual(len(waiting & official), 13)
        self.assertIn('osworld:multi_apps/3f05f3b9-29ba-4b6b-95aa-2204697ffc06', waiting)
        with mock.patch.object(osworld_tasks, "drive_settings_dir", return_value=None):
            request = EvaluationRequest(model_versions=["m"], tasks=verified["tasks"])
            self.assertEqual(request.backend_for(request.tasks[0]), "osworld")
            with self.assertRaisesRegex(ValueError, "Google Drive"):
                EvaluationRequest(model_versions=["m"], tasks=pending["tasks"])
            with self.assertRaisesRegex(ValueError, "separate model action protocols"):
                EvaluationRequest(model_versions=["m"], tasks=verified["tasks"][:1] + TASK_SETS["android_world-eval"]["tasks"][:1])
        with mock.patch.object(osworld_tasks, "drive_settings_dir", return_value=Path("test")):
            EvaluationRequest(model_versions=["m"], runtime_backend="osworld", tasks=pending["tasks"])

    def test_smoke_report_requires_one_consistent_result_per_official_task(self) -> None:
        from scripts.build_osworld_task_set import pending_from_report

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "results.jsonl"
            entries = ["chrome/a", "os/b"]
            passed = {"task": "os/b", "stage": "complete", "ok": True, "score": 0.0}
            failed = {"task": "chrome/a", "stage": "grade", "ok": False}
            path.write_text("\n".join(map(json.dumps, [passed, failed])))
            self.assertEqual(pending_from_report(path, entries), ["chrome/a"])
            held = 'multi_apps/3f05f3b9-29ba-4b6b-95aa-2204697ffc06'
            path.write_text(json.dumps(dict(passed, task=held)))
            self.assertEqual(pending_from_report(path, [held]), [held])
            for rows in ([passed], [passed, failed, passed], [passed, dict(failed, ok=True)],
                         [passed, dict(failed, task="os/extra")]):
                path.write_text("\n".join(map(json.dumps, rows)))
                with self.assertRaises(ValueError):
                    pending_from_report(path, entries)

    def test_app_image_round_trip(self) -> None:
        self.assertEqual(osworld_tasks.parse_app_image("osworld:chrome/abc-123"),
                         ("chrome", "abc-123"))
        for bad in ("osworld:chrome", "osworld:/abc", "android_world:x:1", "osworld:a/b/c"):
            self.assertIsNone(osworld_tasks.parse_app_image(bad), bad)

    def test_task_set_script_lists_the_checkout(self) -> None:
        from scripts.build_osworld_task_set import select

        with tempfile.TemporaryDirectory() as root:
            for domain, name in (("chrome", "b"), ("chrome", "a"), ("os", "c")):
                (Path(root) / domain).mkdir(exist_ok=True)
                (Path(root) / domain / f"{name}.json").write_text("{}")
            self.assertEqual(select(Path(root)), ["chrome/a", "chrome/b", "os/c"])
            self.assertEqual(select(Path(root), ["chrome"], 1), ["chrome/a"])

    def test_manifest_becomes_a_named_eval_set(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            manifest = Path(root) / "sets.json"
            manifest.write_text(json.dumps({"eval": ["chrome/a", "os/c"], "pending": [], "train": []}))
            with mock.patch.object(osworld_tasks, "_SETS_FILE", manifest):
                sets = osworld_tasks._task_sets()
        self.assertEqual(sets["osworld-eval-verified"]["tasks"], [
            {"task_type": "osworld", "app_image": "osworld:chrome/a"},
            {"task_type": "osworld", "app_image": "osworld:os/c"},
        ])
        self.assertNotIn("osworld-train", sets)  # an empty side stays out of the console

    def test_actions_accept_the_desktop_types(self) -> None:
        validate_action({"type": "double_click", "x": 1, "y": 2}, "desktop")
        validate_action({"type": "right_click", "x": 1, "y": 2}, "desktop")
        validate_action({"type": "scroll", "x": 1, "y": 2, "dy": -3}, "desktop")
        validate_action({"type": "hotkey", "keys": ["ctrl", "shift", "s"]}, "desktop")
        with self.assertRaises(ValueError):
            validate_action({"type": "hotkey", "keys": ["ctrl; rm"]}, "desktop")
        with self.assertRaises(ValueError):  # Phone tasks never accept desktop actions.
            validate_action({"type": "double_click", "x": 1, "y": 2})

    def test_instruction_is_the_goal_and_images_come_from_setup_downloads(self) -> None:
        # The action schema belongs to the desktop output format, not the task text.
        self.assertEqual(osworld_tasks.format_instruction(" Set the image to Palette-Based. "),
                         "Set the image to Palette-Based.")
        task = {"config": [
            {"type": "download", "parameters": {"files": [
                {"url": "https://hf.co/gimp/x/computer.PNG?download=1", "path": "/home/user/Desktop/computer.png"},
                {"url": "https://hf.co/calc/x/sheet.xlsx", "path": "/home/user/sheet.xlsx"}]}},
            {"type": "launch", "parameters": {"command": ["gimp"]}},
        ]}
        self.assertEqual(osworld_tasks.image_urls(task), ["https://hf.co/gimp/x/computer.PNG?download=1"])
        self.assertEqual(osworld_tasks.image_urls({}), [])
