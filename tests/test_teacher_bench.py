import io
import json
import os
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import Mock, patch

os.environ.setdefault("TEACHER_API_KEY", "test")
os.environ.setdefault("TEACHER_GATEWAY", "http://gateway.test")

from scripts.teacher_bench import MAX_MISTAKES, no_effect, palette_selection  # noqa: E402


class NoEffectTest(unittest.TestCase):
    def test_unchanged_screen_after_a_step_is_a_mistake(self):
        self.assertTrue(no_effect(b"png", b"png", "tap"))

    def test_changed_screen_is_not_a_mistake(self):
        self.assertFalse(no_effect(b"png", b"png2", "tap"))

    def test_wait_may_leave_the_screen_unchanged(self):
        self.assertFalse(no_effect(b"png", b"png", "wait"))

    def test_first_step_has_nothing_to_mark(self):
        self.assertFalse(no_effect(None, b"png", None))

    def test_browser_brush_can_change_without_repainting(self):
        import io
        from PIL import Image, ImageDraw
        screen = Image.new("RGB", (1000, 2000), "white")
        ImageDraw.Draw(screen).rectangle((460, 1160, 540, 1240), fill="green")
        out = io.BytesIO()
        screen.save(out, format="PNG")
        action = {"type": "tap", "x": 500, "y": 600}
        self.assertTrue(palette_selection("BrowserDraw", out.getvalue(), action))
        self.assertFalse(palette_selection("BrowserMaze", out.getvalue(), action))
        self.assertFalse(palette_selection("BrowserDraw", out.getvalue(), {**action, "x": 200}))
        self.assertFalse(palette_selection("BrowserDraw", out.getvalue(), {"type": "swipe"}))

    def test_mistake_budget_matches_the_audit(self):
        self.assertEqual(MAX_MISTAKES, 1)


class RecorderProtocolTest(unittest.TestCase):
    def test_partial_line_times_out_and_buffered_lines_are_not_lost(self):
        from scripts import teacher_bench as bench
        reader, writer = os.pipe()
        with os.fdopen(reader, "rb") as pipe, os.fdopen(writer, "wb", buffering=0) as send:
            events = bench.recorder_events(pipe)
            send.write(b'log\n{"event":"step"}\n{"event":"finished"}\n{"event":')
            self.assertEqual(next(events)["event"], "step")
            self.assertEqual(next(events)["event"], "finished")
            with patch.object(bench, "EVENT_TIMEOUT", 0.02), self.assertRaises(TimeoutError):
                next(events)

    def test_quit_and_parent_eof_destroy_vm_without_screenshot(self):
        from scripts import teach_android_world as teach
        for command in ("quit\n", ""):
            runtime = Mock(spec=teach.FirecrackerAndroidRuntime)
            runtime.initialize_task.return_value = {"instruction": "test"}
            with tempfile.TemporaryDirectory() as tmp, patch.object(teach, "runtime_from_settings", return_value=runtime), \
                    patch.object(teach, "default_instruction", return_value="test"), patch.object(teach, "Settings"), \
                    patch.object(teach.signal, "signal"), patch.object(teach.sys, "stdin", io.StringIO(command)), \
                    patch.object(teach, "emit"):
                args = Namespace(env_file=Path(tmp), rootfs=None, task="T", seed=974, out=Path(tmp),
                                 commands=Path("-"), resume=False)
                runtime.config = Namespace(state_dir=Path(tmp))
                self.assertEqual(teach.main(args), 1)
            runtime.observe.assert_not_called()
            runtime.destroy.assert_called_once_with(runtime.create.call_args.args[0])

    def test_transient_capture_does_not_emit_extra_reply(self):
        from scripts import teach_android_world as teach
        runtime = Mock()
        error = teach.RuntimeOperationError("screen down")
        runtime.observe.side_effect = [error, {"image_uri": "ok"}, error, error, error]
        with patch.object(teach.time, "sleep"), patch.object(teach, "emit") as emit:
            self.assertEqual(teach.observe(runtime, "vm"), {"image_uri": "ok"})
            emit.assert_not_called()
            self.assertIsNone(teach.observe(runtime, "vm", attempts=2))
            self.assertIsNone(teach.observe(runtime, "vm", attempts=1, optional=True))
            emit.assert_called_once_with(event="observe_failed", attempt=2, error="screen down")

    def test_bench_recovers_from_silent_and_failed_recorders(self):
        import subprocess
        import sys
        from scripts import teacher_bench as bench
        spawn = subprocess.Popen
        for reply, expected in [('print(\'{"event":"observe_failed","error":"503"}\', flush=True)', 'observe_failed'),
                                ('import time; time.sleep(30)', 'recorder_failed')]:
            def fake(cmd, **kwargs):
                code = ('import sys\nprint(\'{"event":"ready","instruction":"test"}\', flush=True)\n'
                        'assert input() == "look"\n' + reply + '\nassert sys.stdin.read() == ""')
                return spawn([sys.executable, '-c', code], **kwargs)
            with tempfile.TemporaryDirectory() as tmp, patch.object(bench.subprocess, "Popen", side_effect=fake), \
                    patch.object(bench, "EVENT_TIMEOUT", 0.2):
                log = Path(tmp) / "results.jsonl"
                stats = bench.episode("test", "T", 974, Path(tmp), 1, log)
                self.assertEqual(stats["end"], expected)
                self.assertEqual(json.loads(log.read_text())["end"], expected)


if __name__ == "__main__":
    unittest.main()
