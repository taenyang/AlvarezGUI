import json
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

from alvarezgui.action import validate_action
from alvarezgui.node_agent import osworld_tasks
from alvarezgui.node_agent.osworld import OsworldConfig, OsworldRuntime, _guest_commands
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
        self.addCleanup(self.server.shutdown)
        self.tasks = Path(self.tmp.name) / "tasks"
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
        self.assertEqual(runtime._docker.call_args.args[0], "rm")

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

    def test_container_boots_the_qcow2_with_user_mode_networking(self) -> None:
        disk = Path(self.tmp.name) / "Ubuntu.qcow2"
        disk.write_bytes(b"x")
        runtime = self.runtime(vm_image=disk, kvm=False)
        runtime.create("s")
        args = runtime._docker.call_args.args
        self.assertIn(f"{disk}:/System.qcow2:ro", args)
        self.assertIn("USER_PORTS=5000", args)
        self.assertIn("KVM=N", args)
        self.assertNotIn("--device", args)
        self.assertNotIn("--memory", args)  # RAM_SIZE sizes the guest; a cap here would OOM it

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

    def test_infeasible_waits_for_the_give_up_signal(self) -> None:
        # Upstream has it as a no-op; scoring those tasks 0 would quietly fail every episode.
        self.fake_upstream(infeasible=lambda: None)
        self.assertFalse(osworld_tasks.evaluator_supported(
            {"func": "infeasible", "result": {"type": "literal", "value": "x"}}))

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
            manifest.write_text(json.dumps({"eval": ["chrome/a", "os/c"], "train": []}))
            original = osworld_tasks._SETS_FILE
            osworld_tasks._SETS_FILE = manifest
            try:
                sets = osworld_tasks._task_sets()
            finally:
                osworld_tasks._SETS_FILE = original
        self.assertEqual(sets["osworld-eval"]["tasks"], [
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
