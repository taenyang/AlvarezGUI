"""Optional offline differential checks against OSWorld 824274da. No guests or network."""
import hashlib
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from alvarezgui.node_agent import osworld_tasks as ow
from alvarezgui.node_agent.osworld import OsworldConfig, OsworldRuntime


@unittest.skipUnless(ow.upstream_root() and importlib.util.find_spec('gymnasium'),
                     'requires the pinned OSWorld checkout and gymnasium')
class OsworldParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = ow.upstream_module('desktop_env.desktop_env').DesktopEnv

    def setUp(self):
        self.runtime = OsworldRuntime(OsworldConfig(binary='docker', state_dir=Path('unused'),
                                                    tasks_dir=ow.tasks_dir()))
        self.addCleanup(self.runtime._session.close)

    def bind(self, evaluator, fail=False):
        # Bind the actual upstream evaluator without constructing a VM provider.
        env = SimpleNamespace(setup_controller=Mock(), enable_proxy=False,
                              action_history=['FAIL' if fail else 'DONE'])
        self.reference._set_evaluator_info(env, {'evaluator': evaluator})
        return env

    def test_real_metric_inputs(self):
        rules = {'expected': {'q': 'drip coffee maker'}, 'expect_in_result': True}
        for result, expected in [({'q': 'drip coffee maker reviews'}, 1), ({}, 0),
                                 ({'q': 'tea'}, 0), ({'q': 'drip coffee maker', 'page': 2}, 1)]:
            evaluator = {'func': 'check_direct_json_object', 'result': {'type': 'rule', 'rules': result},
                         'expected': {'type': 'rule', 'rules': rules}}
            self.runtime._tasks['test'] = {'evaluator': evaluator}
            self.assertEqual(self.reference.evaluate(self.bind(evaluator)), expected)
            self.assertEqual(self.runtime._evaluate('test'), expected)

    def test_cache_and_rule_getters(self):
        from alvarezgui.node_agent.runtime import RuntimeOperationError

        with tempfile.TemporaryDirectory() as tmp:
            runtime = OsworldRuntime(OsworldConfig(binary='docker', state_dir=Path(tmp), tasks_dir=ow.tasks_dir()))
            self.addCleanup(runtime._session.close)
            env = SimpleNamespace(cache_dir=str(runtime._cache_dir('test')))
            spec = {'type': 'cache_file', 'path': 'postconfig.out'}
            official = ow.upstream_getter('cache_file')
            with self.assertRaises(AssertionError):
                official(env, spec)
            with self.assertRaises(RuntimeOperationError):
                runtime._getter('test', spec)
            runtime._cached('test', spec['path']).write_text('result')
            self.assertEqual(official(env, spec), runtime._getter('test', spec))
            for rules in ({'expected': 'ok'}, [], {}, False):
                spec = {'type': 'rule', 'rules': rules}
                self.assertEqual(ow.upstream_getter('rule')(env, spec), runtime._getter('test', spec))

    def test_multi_file_getters_match_contents_order_and_missing_positions(self):
        # Compare real upstream and local selection/serialization with deterministic transports.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / 'official'
            cache.mkdir()
            files = {'a': b'', 'b': b'B', 'c': b'C'}
            env = SimpleNamespace(controller=Mock(), cache_dir=str(cache))
            env.controller.get_file.side_effect = files.get
            runtime = OsworldRuntime(OsworldConfig(binary='docker', state_dir=root, tasks_dir=ow.tasks_dir()))
            self.addCleanup(runtime._session.close)

            def response(url, **kwargs):
                reply = Mock(status_code=200)
                reply.iter_content.return_value = [files[url]]
                reply.__enter__ = Mock(return_value=reply)
                reply.__exit__ = Mock(return_value=False)
                return reply

            def contents(value):
                if isinstance(value, list):
                    return [contents(v) for v in value]
                return None if value is None else Path(value).read_bytes()

            with patch.object(runtime, '_guest_file', side_effect=lambda sid, path: files.get(path)), \
                    patch.object(runtime._session, 'get', side_effect=response), \
                    patch('requests.get', side_effect=response):
                for kind in ('vm_file', 'cloud_file'):
                    paths = ['a', 'missing' if kind == 'vm_file' else 'b', 'c']
                    for i, gives in enumerate(([2, 0, 1], [1], [0], [2, 1])):
                        spec = dict(type=kind, multi=True, path=paths, gives=gives,
                                    dest=[f'{kind}-{i}-{p}' for p in paths])
                        if kind == 'cloud_file':
                            spec['sha256'] = [hashlib.sha256(files[p]).hexdigest() for p in paths]
                        with self.subTest(kind=kind, gives=gives):
                            reference = ow.upstream_getter(kind)(env, spec)
                            actual = runtime._getter('sid', spec)
                            self.assertEqual(contents(reference), contents(actual))
                            for dest in spec['dest']:
                                left, right = cache / dest, runtime._cache_dir('sid') / dest
                                self.assertEqual(left.exists(), right.exists())
                                if left.exists():
                                    self.assertEqual(left.read_bytes(), right.read_bytes())

    def test_command_getter_matches_upstream_stdout_and_stderr_even_on_nonzero_exit(self):
        payload = {'output': 'line one\nline two\n', 'error': 'not found\n', 'returncode': 1}
        response = Mock(status_code=200)
        response.json.return_value = payload
        env = SimpleNamespace(vm_ip='127.0.0.1', server_port=5000)
        with patch('requests.post', return_value=response) as remote, \
                patch.object(self.runtime, '_post', return_value=payload) as local:
            for kind in ('vm_command_line', 'vm_command_error'):
                spec = dict(type=kind, command=['false'], shell=False)
                self.assertEqual(ow.upstream_getter(kind)(env, spec), self.runtime._getter('s', spec))
                self.assertEqual(remote.call_args.kwargs['json'], local.call_args.args[2])

    def test_inventory_covers_catalog_without_executing_setup(self):
        from scripts.audit_osworld_adapters import inventory

        with patch('requests.post', side_effect=AssertionError('unexpected guest request')), \
                patch('requests.get', side_effect=AssertionError('unexpected download')):
            report = inventory(ow.tasks_dir())
        self.assertEqual((report['tasks'], report['verified'], report['drive']), (368, 348, 8))
        self.assertEqual(len(report['rewritten_tasks']), 9)
        self.assertEqual(len({r['task'] for r in report['entries']}), 368)
        self.assertEqual(sum(report['routes']['getters'].values()), 811)
        self.assertNotIn('unsupported', report['routes']['setup'])
        self.assertNotIn('unsupported', report['routes']['postconfig'])
        self.assertNotIn('CLIENT_PASSWORD', json.dumps(report))

    def test_unmodified_setup_and_postconfig_request_payloads(self):
        # Feed the same trusted specs to both dispatchers. No command is sent
        # to a real guest, and neither log nor failure output needs its text.
        from scripts.audit_osworld_adapters import setup_route

        setup = ow.upstream_module('desktop_env.controllers.setup').SetupController
        response = Mock(status_code=200, text='ok')
        response.json.return_value = dict(returncode=0, status='success', output='result', error='')
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, ALVAREZ_OSWORLD_GUEST_PASSWORD='fixture'):
            controller = setup('127.0.0.1', client_password='fixture', cache_dir=tmp)
            runtime = OsworldRuntime(OsworldConfig(binary='docker', state_dir=Path(tmp), tasks_dir=ow.tasks_dir()))
            self.addCleanup(runtime._session.close)
            with patch('requests.post', return_value=response) as remote, \
                    patch.object(runtime, '_post', return_value=response.json()) as local:
                for entry in ow.no_drive_tasks() + list(ow.DRIVE_TASKS):
                    task = ow.load_task(str(ow.tasks_dir()), *entry.split('/'))
                    for phase, steps in [('setup', task.get('config')), ('postconfig', task['evaluator'].get('postconfig'))]:
                        for i, step in enumerate(steps or []):
                            init = phase == 'setup'
                            if setup_route(step, init) not in ('command', 'guest_http'):
                                continue
                            with self.subTest(entry=entry, phase=phase, step=i):
                                remote.reset_mock(); local.reset_mock()
                                getattr(controller, f"_{step['type']}_setup")(**step['parameters'])
                                runtime._apply_setup('test', [step], initializing=init)
                                self.assertEqual((remote.call_count, local.call_count), (1, 1))
                                expected = json.loads(remote.call_args.kwargs['data'])
                                actual = local.call_args.args[2].copy()
                                # The pinned server treats omitted window flags as False
                                # and non-empty shell='true' as a true boolean.
                                if 'window_name' in actual:
                                    actual.setdefault('strict', False)
                                    actual.setdefault('by_class', False)
                                if 'shell' in expected:
                                    expected['shell'] = bool(expected['shell'])
                                self.assertEqual(remote.call_args.args[0], controller.http_server + local.call_args.args[1])
                                self.assertTrue(expected == actual, 'request payload differs')
                                for field in ('stdout', 'stderr'):
                                    if field in step['parameters']:
                                        name = step['parameters'][field]
                                        self.assertEqual((Path(tmp) / name).read_bytes(),
                                                         runtime._cached('test', name).read_bytes())

    @patch('alvarezgui.node_agent.osworld.time.sleep', return_value=None)
    def test_catalog_bindings_and_aggregation(self, _sleep):
        # Never run real setup or getters here, particularly the Drive ones.
        # Compare binding identity first, then feed both aggregation paths the
        # same controlled component scores, including a missing submission.
        catalog = json.loads((ow.tasks_dir().parent / 'test_all.json').read_text())
        entries = [f'{domain}/{key}' for domain, keys in catalog.items() for key in keys]
        self.assertEqual(len(set(entries)), 368)
        self.assertEqual(set(entries), set(ow.no_drive_tasks()) | set(ow.DRIVE_TASKS))
        for entry in entries:
            evaluator = ow.load_task(str(ow.tasks_dir()), *entry.split('/'))['evaluator']
            env = self.bind(evaluator)
            self.runtime._tasks['test'] = {'evaluator': evaluator}
            multi = isinstance(evaluator['func'], list)
            names = evaluator['func'] if multi else [evaluator['func']]
            bindings = env.metric if multi else [env.metric]
            for name, bound in zip(names, bindings, strict=True):
                if name != 'infeasible':
                    self.assertIs(ow.metric(name), bound, entry)
            for value in (0.0, 0.5, 1.0, None, 'FAIL'):
                with self.subTest(entry=entry, value=value):
                    env.action_history = ['FAIL'] if value == 'FAIL' else ['WAIT']
                    scores = [value] + [0.75] * (len(names) - 1)
                    components = [Mock(return_value=score) for score in scores]
                    env.metric = components if multi else components[0]
                    results = [Mock(return_value='result') for _ in names]
                    if value is None:
                        results[0].side_effect = FileNotFoundError()
                    env.result_getter = results if multi else results[0]
                    if evaluator.get('expected'):
                        expected = [Mock(return_value='expected') for _ in names]
                        env.expected_getter = expected if multi else expected[0]
                    upstream = self.reference.evaluate(env)
                    first = evaluator.get('result')
                    if multi:
                        first = first[0]

                    def getter(sid, spec):
                        if value is None and spec is first:
                            raise FileNotFoundError()
                        return 'result'

                    with patch.object(self.runtime, '_apply_setup') as setup, \
                            patch.object(self.runtime, '_getter', side_effect=getter), \
                            patch.object(ow, 'metric', side_effect=[Mock(return_value=v) for v in scores]):
                        actual = self.runtime._evaluate('test', infeasible=value == 'FAIL')
                    setup.assert_called_once_with('test', evaluator.get('postconfig') or [], initializing=False)
                    self.assertEqual(actual, upstream)
