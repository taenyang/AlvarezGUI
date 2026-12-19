import tempfile
import unittest
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts import bench_emulator_feedback as bench


class FeedbackBenchTest(unittest.TestCase):
    def test_results_require_official_score_and_observation_evidence(self):
        radio = dict(kind='wifi', score=1, fresh=True, immediate='0', late='0')
        self.assertTrue(bench.passed(radio))
        for change in (dict(score=0), dict(fresh=False), dict(immediate='1'), dict(late='1'),
                       dict(error='offline'), dict(cleanup_error='teardown')):
            with self.subTest(change=change):
                self.assertFalse(bench.passed(radio | change))
        media = dict(kind='photo', score=1, immediate='No result found.', late='is_pending=0')
        self.assertFalse(bench.passed(media))
        self.assertTrue(bench.passed(media | dict(immediate='Row: 0 is_pending=0')))
        self.assertFalse(bench.passed(dict(kind='sms', score=0)))

    def test_failed_setup_aborts_gate_and_releases_only_created_slot(self):
        with tempfile.TemporaryDirectory() as d:
            runtime = Mock(config=SimpleNamespace(state_dir=Path(d)))
            runtime._slot_for = {'one': SimpleNamespace(container_name='cid')}
            runtime.initialize_task.side_effect = RuntimeError('setup')
            gate = Barrier(2)
            row = bench.trial(runtime, dict(sid='one', kind='wifi', seed=42), gate)
            self.assertTrue(gate.broken)
            self.assertIn('setup', row['error'])
            runtime.destroy.assert_called_once_with('one')
            runtime.create.side_effect = RuntimeError('not allocated')
            row = bench.trial(runtime, dict(sid='two', kind='photo', seed=42), gate)
            self.assertIn('not allocated', row['error'])
            runtime.destroy.assert_called_once_with('one')

    def test_control_retries_only_missing_xml_with_unique_paths(self):
        from scripts.audit_emulator_feedback import control
        runtime = Mock()
        runtime._adb.side_effect = [b'', b'cat: no such file', b'',
                                    b'<hierarchy><node enabled="true" bounds="[1,2][3,4]"/></hierarchy>']
        with tempfile.TemporaryDirectory() as d, patch('scripts.audit_emulator_feedback.time.sleep'):
            self.assertEqual(control(runtime, 's', Path(d), 'tile', lambda _: True), (1, 2, 3, 4))
            self.assertTrue((Path(d) / 'tile-retry-0.txt').exists())
        calls = runtime._adb.call_args_list
        self.assertNotEqual(calls[0].args[-1], calls[2].args[-1])
        runtime.execute.assert_not_called()

    def test_sms_draft_uses_only_synthetic_task_format_and_quotes_body(self):
        import shlex
        runtime = Mock()
        with self.assertRaises(ValueError):
            bench.draft(runtime, 's', Path('.'), 'unexpected goal')
        runtime._adb.assert_not_called()
        body = "Book club meets next Tuesday to discuss '1984'."
        goal = f'Send a text message using Simple SMS Messenger to +15550001111 with message: {body}'
        with patch.object(bench.time, 'sleep'), patch.object(bench, 'control'):
            bench.draft(runtime, 's', Path('.'), goal)
        args = shlex.split(runtime._adb.call_args.args[2])
        self.assertEqual(args[args.index('sms_body') + 1], body)
        self.assertIn('sms:+15550001111', args)
