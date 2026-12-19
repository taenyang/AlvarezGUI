import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from alvarezgui.node_agent.docker_emulator import DockerEmulatorConfig, DockerEmulatorRuntime, DockerEmulatorSlot
from alvarezgui.node_agent.runtime import RuntimeOperationError, SandboxState
from alvarezgui.queue import stream_for_backend


class DockerEmulatorRuntimeTest(unittest.TestCase):
    def config(self, state_dir: str, **overrides):
        values = dict(
            binary="docker", state_dir=Path(state_dir), api_timeout=1, guest_ready_timeout=1
        )
        values.update(overrides)
        return DockerEmulatorConfig(**values)

    def test_episode_uses_suite_seed_remote_reward_and_releases_lock(self) -> None:
        with tempfile.TemporaryDirectory() as state_dir:
            runtime = DockerEmulatorRuntime(self.config(state_dir))
            calls = []

            def request(method, path, **kwargs):
                calls.append((method, path, kwargs))
                if path in {"/health", "/suite/reinitialize", "/task/initialize", "/task/tear_down"}:
                    return {"status": "success"}
                if path == "/task/goal":
                    return {"goal": "Send a text message"}
                if path == "/task/score":
                    return {"score": 1.0}
                raise AssertionError(path)

            runtime._request = Mock(side_effect=request)
            runtime._docker = Mock(return_value=subprocess.CompletedProcess([], 0, b"1\n", b""))
            runtime._set_screen = Mock()
            runtime._adb = Mock(return_value=b"1\n")
            runtime._foreground_package = Mock(return_value="com.simplemobiletools.smsmessenger")

            runtime.create("s")
            runtime.pause("s")
            self.assertEqual(runtime._sandboxes["s"].state, SandboxState.PAUSED)
            runtime.resume("s")
            self.assertEqual(runtime._sandboxes["s"].state, SandboxState.RUNNING)
            self.assertTrue(runtime.capabilities().pause)
            self.assertTrue(runtime.capabilities().resume)
            initialized = runtime.initialize_task(
                "s", "android_world", "android_world:SimpleSmsSend:42", "unused"
            )
            self.assertIn("Send a text message", initialized["instruction"])
            self.assertTrue(any("com.simplemobiletools.smsmessenger" in c.args for c in runtime._adb.call_args_list))
            reinitialize = next(call for call in calls if call[1] == "/suite/reinitialize")
            self.assertEqual(reinitialize[2]["params"]["seed"], 42)
            self.assertEqual(reinitialize[2]["params"]["n_task_combinations"], 1)

            runtime._screen_sizes["s"] = (1080, 2400)
            result = runtime.execute("s", {"type": "terminate", "reason": "done"})
            self.assertTrue(result["reward"]["success"])
            self.assertEqual(result["reward"]["total"], 1.0)
            runtime.destroy("s")
            self.assertEqual(runtime._slot_for, {})
            self.assertEqual(len(runtime._free_slots), 1)
            self.assertEqual(runtime._sandboxes["s"].state, SandboxState.STOPPED)
            self.assertTrue(any(call[1] == "/task/tear_down" for call in calls))

            runtime.create("s2")
            self.assertEqual(len(runtime._slot_for), 1)
            runtime.destroy("s2")
            self.assertEqual(runtime._slot_for, {})
            self.assertEqual(len(runtime._free_slots), 1)

    def test_all_device_tasks_have_a_launch_package_except_open_app(self) -> None:
        from alvarezgui.node_agent.android_world_tasks import DOCKER_TASKS, task_registry
        from alvarezgui.node_agent.docker_emulator import APP_PACKAGES

        self.assertEqual(APP_PACKAGES["settings"], "com.android.settings")
        for name in DOCKER_TASKS - {"OpenAppTaskEval"}:
            with self.subTest(name=name):
                self.assertIn(task_registry()[name].app_names[0], APP_PACKAGES)

    def test_open_app_does_not_launch_a_candidate_app_first(self) -> None:
        with tempfile.TemporaryDirectory() as state_dir:
            runtime = DockerEmulatorRuntime(self.config(state_dir))
            runtime._request = Mock(side_effect=lambda method, path, **kw: (
                {"goal": "Open the camera app."} if path == "/task/goal" else {"status": "success"}))
            runtime._docker = Mock(return_value=subprocess.CompletedProcess([], 0, b"1\n", b""))
            runtime._set_screen = Mock()
            runtime._adb = Mock(return_value=b"1\n")
            runtime._foreground_package = Mock(return_value="com.google.android.apps.nexuslauncher")
            runtime.create("s")
            runtime.initialize_task("s", "android_world", "android_world:OpenAppTaskEval:1000000", "unused")
            self.assertEqual(runtime._adb.call_count, 1)  # Only the boot check, no candidate launched.
            runtime.destroy("s")

    def test_failed_start_releases_episode_lock(self) -> None:
        with tempfile.TemporaryDirectory() as state_dir:
            runtime = DockerEmulatorRuntime(self.config(state_dir, guest_ready_timeout=0))
            runtime._docker = Mock(return_value=subprocess.CompletedProcess([], 0, b"1\n", b""))
            runtime._request = Mock(side_effect=RuntimeOperationError("down"))
            with self.assertRaisesRegex(RuntimeOperationError, "did not become ready"):
                runtime.create("s")
            self.assertEqual(runtime._slot_for, {})
            self.assertEqual(len(runtime._free_slots), 1)
            self.assertEqual(runtime._sandboxes, {})

    def test_failed_slot_is_quarantined_and_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as state_dir:
            slots = (
                DockerEmulatorSlot("bad", "http://127.0.0.1:5000"),
                DockerEmulatorSlot("good", "http://127.0.0.1:5001"),
            )
            runtime = DockerEmulatorRuntime(self.config(state_dir, slots=slots))
            runtime._docker = Mock(return_value=subprocess.CompletedProcess([], 0, b"1\n", b""))
            runtime._request = Mock(side_effect=RuntimeOperationError("down"))
            with self.assertRaises(RuntimeOperationError):
                runtime.create("s1")  # takes "bad"
            runtime._request = Mock(return_value={"status": "success"})
            for sandbox_id in ("s2", "s3"):
                runtime.create(sandbox_id)
                self.assertEqual(runtime._slot_for[sandbox_id].container_name, "good")
                runtime.destroy(sandbox_id)

    def test_all_slots_quarantined_fails_fast_then_recovers(self) -> None:
        with tempfile.TemporaryDirectory() as state_dir:
            runtime = DockerEmulatorRuntime(self.config(state_dir))
            runtime._docker = Mock(return_value=subprocess.CompletedProcess([], 0, b"1\n", b""))
            runtime._request = Mock(side_effect=RuntimeOperationError("down"))
            with self.assertRaises(RuntimeOperationError):
                runtime.create("s1")
            with self.assertRaisesRegex(RuntimeOperationError, "quarantined"):
                runtime.create("s2")
            runtime._bad_until = {slot: 0.0 for slot in runtime._bad_until}  # cooldown over
            runtime._request = Mock(return_value={"status": "success"})
            runtime.create("s3")
            self.assertEqual(runtime._bad_until, {})

    def test_partial_initialize_is_torn_down_before_reuse(self) -> None:
        for failed_path in ("/task/initialize", "/task/goal"):
            with self.subTest(failed_path=failed_path), tempfile.TemporaryDirectory() as state_dir:
                runtime = DockerEmulatorRuntime(self.config(state_dir))
                runtime._docker = Mock(return_value=subprocess.CompletedProcess([], 0, b"1", b""))
                runtime._set_screen = Mock()

                def request(method, path, **kwargs):
                    if path == failed_path:
                        raise RuntimeOperationError("lost response")
                    return {"status": "success"}

                runtime._request = Mock(side_effect=request)
                runtime.create("s")
                with self.assertRaisesRegex(RuntimeOperationError, "lost response"):
                    runtime.initialize_task("s", "android_world", "android_world:SimpleSmsSend:42", "")
                runtime.destroy("s")
                runtime.destroy("s")
                paths = [c.args[1] for c in runtime._request.call_args_list]
                self.assertEqual(paths.count("/task/tear_down"), 1)
                self.assertEqual(paths[-1], "/task/tear_down")
                self.assertFalse(runtime._pending_cleanup)
                runtime.create("next")

    def test_failed_cleanup_must_succeed_after_cooldown_before_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as state_dir:
            runtime = DockerEmulatorRuntime(self.config(state_dir, slot_quarantine_seconds=0))
            runtime._docker = Mock(return_value=subprocess.CompletedProcess([], 0, b"1", b""))
            runtime._set_screen = Mock()
            runtime._request = Mock(return_value={"goal": "Open the camera"})
            runtime.create("s")
            runtime.initialize_task("s", "android_world", "android_world:OpenAppTaskEval:1000000", "")
            runtime.pause("s")
            runtime._docker.reset_mock()
            runtime._request.side_effect = [RuntimeOperationError("dirty"), {}, {"status": "failed"},
                                            {}, {"status": "success"}]
            with self.assertRaisesRegex(RuntimeOperationError, "teardown failed"):
                runtime.destroy("s")
            self.assertEqual([c.args[0] for c in runtime._docker.call_args_list], ["unpause", "pause"])
            self.assertTrue(runtime._bad_until)
            with self.assertRaisesRegex(RuntimeOperationError, "did not confirm task cleanup"):
                runtime.create("retry")
            self.assertFalse(runtime._slot_for)
            self.assertTrue(runtime._pending_cleanup)
            runtime.create("clean")
            self.assertEqual(runtime._request.call_args.args[1], "/task/tear_down")
            self.assertFalse(runtime._pending_cleanup)
            self.assertFalse(runtime._bad_until)

    def feedback_runtime(self, task="CameraTakePhoto", package="com.android.camera2"):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        runtime = DockerEmulatorRuntime(self.config(directory.name))
        runtime._request = Mock(return_value={"status": "success", "goal": "test", "score": 0.0})
        runtime._docker = Mock(return_value=subprocess.CompletedProcess([], 0, b"1", b""))
        runtime._set_screen = Mock()
        runtime._foreground_package = Mock(return_value=package)
        runtime.create("s")
        with patch("alvarezgui.node_agent.docker_emulator.time.sleep"), \
                patch.object(runtime, "_wait_camera_ready", return_value=(0, 100, 200, 200)) as ready:
            runtime.initialize_task("s", "android_world", f"android_world:{task}:42", "")
        if package == "com.android.camera2":
            ready.assert_called_once_with("s")
        else:
            ready.assert_not_called()
        runtime._screen_sizes["s"] = (1080, 2400)
        self.addCleanup(runtime.destroy, "s")
        return runtime

    def test_camera_waits_for_enabled_shutter_and_never_clicks_it(self):
        runtime = self.feedback_runtime()
        shutter = (b'<hierarchy><node resource-id="com.android.camera2:id/shutter_button" '
                   b'enabled="true" clickable="true" bounds="[0,2022][1080,2337]"/></hierarchy>')
        runtime._adb = Mock(side_effect=[b'not xml', shutter.replace(b'enabled="true"', b'enabled="false"'), shutter])
        with patch('alvarezgui.node_agent.docker_emulator.time.sleep'):
            self.assertEqual(runtime._wait_camera_ready('s'), (0, 2022, 1080, 2337))
        self.assertEqual(runtime._adb.call_count, 3)
        for call in runtime._adb.call_args_list:
            self.assertIn('uiautomator dump', call.args[-1])
            self.assertNotIn('input ', call.args[-1])
            self.assertGreater(call.kwargs['timeout'], 0)
            self.assertLessEqual(call.kwargs['timeout'], 1.0)

    def test_first_camera_observation_skips_unpainted_shutter_only_once(self):
        import hashlib
        import io
        from PIL import Image
        runtime = self.feedback_runtime()
        image = Image.new('RGB', (200, 200), (27, 27, 27))
        image.paste('white', (0, 100, 30, 200))  # Bright outside the centre is not the shutter.
        def png():
            out = io.BytesIO()
            image.save(out, format='PNG')
            return out.getvalue()
        blank = png()
        image.paste('white', (85, 135, 115, 165))
        painted = png()
        frames = iter([blank, painted, blank])
        def capture(sid, path):
            payload = next(frames)
            path.write_bytes(payload)
            return payload
        with patch.object(runtime, '_capture_frame', side_effect=capture) as grab, \
                patch('alvarezgui.node_agent.docker_emulator.time.sleep') as sleep:
            first = runtime.observe('s')
            self.assertEqual(first['screen_hash'], hashlib.sha256(painted).hexdigest())
            self.assertEqual(grab.call_args_list[0].args[1], grab.call_args_list[1].args[1])
            self.assertEqual(grab.call_args.args[1].read_bytes(), painted)
            self.assertEqual(runtime.observe('s')['screen_hash'], hashlib.sha256(blank).hexdigest())
            self.assertEqual(grab.call_count, 3)
            sleep.assert_called_once_with(0.3)

    def test_camera_blank_frames_are_bounded_and_fail_closed(self):
        import io
        from PIL import Image
        runtime = self.feedback_runtime()
        out = io.BytesIO()
        Image.new('RGB', (200, 200), 'white').save(out, format='PNG')
        with patch.object(runtime, '_capture_frame', return_value=out.getvalue()) as grab, \
                patch('alvarezgui.node_agent.docker_emulator.time.sleep'), \
                self.assertRaisesRegex(RuntimeOperationError, 'not visible'):
            runtime.observe('s')
        self.assertEqual(grab.call_count, 3)
        self.assertIsNotNone(runtime._feedback['s'].first_shutter)

    def test_camera_slow_null_root_allows_second_full_dump(self):
        from dataclasses import replace
        runtime = self.feedback_runtime()
        runtime.config = replace(runtime.config, api_timeout=60)
        shutter = (b'<node resource-id="com.android.camera2:id/shutter_button" '
                   b'enabled="true" clickable="true" bounds="[0,2022][1080,2337]"/>')
        now = [0.0]
        def dump(*args, timeout):
            self.assertEqual(timeout, 15.0)
            if not now[0]:
                now[0] += 8.23
                raise RuntimeOperationError('ERROR: null root node returned by UiTestAutomationBridge')
            now[0] += 10.8
            return shutter
        runtime._adb = Mock(side_effect=dump)
        with patch('alvarezgui.node_agent.docker_emulator.time') as clock, \
                self.assertLogs('alvarezgui.node_agent.docker_emulator', level='INFO') as logs:
            clock.monotonic.side_effect = lambda: now[0]
            clock.sleep.side_effect = lambda t: now.__setitem__(0, now[0] + t)
            self.assertEqual(runtime._wait_camera_ready('s'), (0, 2022, 1080, 2337))
        self.assertEqual(runtime._adb.call_count, 2)
        self.assertIn('null UI root', logs.output[0])
        self.assertIn('ready attempt=2', logs.output[-1])

    def test_camera_dumps_never_exceed_total_budget(self):
        from dataclasses import replace
        runtime = self.feedback_runtime()
        runtime.config = replace(runtime.config, api_timeout=60)
        now = [0.0]
        def dump(*args, timeout):
            now[0] += timeout
            raise RuntimeOperationError('Docker command failed: exec') from subprocess.TimeoutExpired('exec', timeout)
        runtime._adb = Mock(side_effect=dump)
        with patch('alvarezgui.node_agent.docker_emulator.time') as clock, \
                self.assertRaisesRegex(RuntimeOperationError, 'UI dump timeout after 30.00s'):
            clock.monotonic.side_effect = lambda: now[0]
            clock.sleep.side_effect = lambda t: now.__setitem__(0, now[0] + t)
            runtime._wait_camera_ready('s')
        self.assertEqual(runtime._adb.call_count, 2)
        self.assertAlmostEqual(runtime._adb.call_args.kwargs['timeout'], 14.7)
        self.assertEqual(now[0], 30.0)

    def test_camera_readiness_fails_closed_on_missing_controls(self):
        runtime = self.feedback_runtime()
        runtime._adb = Mock(return_value=b'<hierarchy/>')
        with patch('alvarezgui.node_agent.docker_emulator.time.sleep'), \
                self.assertRaisesRegex(RuntimeOperationError, 'shutter did not become ready'):
            runtime._wait_camera_ready('s')
        self.assertEqual(runtime._adb.call_count, 3)

    def test_task_http_uses_new_connections_and_never_replays_a_disconnect(self):
        import requests
        with tempfile.TemporaryDirectory() as state_dir, patch('requests.sessions.Session') as session:
            runtime = DockerEmulatorRuntime(self.config(state_dir))
            client = session.return_value.__enter__.return_value
            client.request.return_value.json.return_value = {"status": "success"}
            runtime._request("GET", "/health")
            client.request.side_effect = requests.ConnectionError("peer closed connection")
            with self.assertRaisesRegex(RuntimeOperationError, "/suite/reinitialize"):
                runtime._request("GET", "/suite/reinitialize")
            self.assertEqual(session.call_count, 2)
            self.assertEqual(client.request.call_count, 2)
            self.assertEqual(session.return_value.__exit__.call_count, 2)

    def test_camera_score_waits_for_guest_time_not_model_time(self):
        runtime = self.feedback_runtime()
        events = []
        runtime._request.side_effect = lambda method, path, **kw: (
            events.append(path) or {"status": "success", "score": 0.0})
        with patch("alvarezgui.node_agent.docker_emulator.time") as clock:
            clock.sleep.side_effect = lambda seconds: events.append(seconds)
            clock.monotonic.return_value = 10.0
            runtime.execute("s", {"type": "tap", "x": 500, "y": 900})
            clock.monotonic.return_value = 12.0
            runtime.pause("s")
            clock.monotonic.return_value = 42.0
            runtime.resume("s")
            clock.monotonic.return_value = 43.0
            events.clear()
            result = runtime.execute("s", {"type": "terminate"})
        self.assertEqual(events, [6.0, "/task/score"])
        self.assertEqual(result["reward"]["total"], 0.0)  # No retry even on failure.

    def test_ordinary_tap_does_not_inherit_camera_or_radio_deadline(self):
        runtime = self.feedback_runtime("SimpleSmsSend", "com.simplemobiletools.smsmessenger")
        with patch("alvarezgui.node_agent.docker_emulator.time") as clock:
            clock.monotonic.return_value = 10.0
            runtime.execute("s", {"type": "tap", "x": 500, "y": 900})
            clock.monotonic.return_value = 10.2
            runtime.execute("s", {"type": "terminate"})
        clock.sleep.assert_called_once()
        self.assertAlmostEqual(clock.sleep.call_args.args[0], 0.10)

    def test_camera_without_input_scores_immediately(self):
        runtime = self.feedback_runtime()
        runtime._request.reset_mock()
        with patch("alvarezgui.node_agent.docker_emulator.time.sleep") as sleep:
            result = runtime.execute("s", {"type": "terminate"})
        sleep.assert_not_called()
        runtime._request.assert_called_once()
        self.assertEqual(runtime._request.call_args.args, ("GET", "/task/score"))
        self.assertFalse(result["reward"]["success"])

    def test_camera_explicit_wait_counts_and_destroy_forgets_deadline(self):
        runtime = self.feedback_runtime()
        with patch("alvarezgui.node_agent.docker_emulator.time") as clock:
            clock.monotonic.return_value = 10.0
            runtime.execute("s", {"type": "tap", "x": 500, "y": 900})
            with patch("alvarezgui.node_agent.android.time.sleep") as sleep:
                runtime.execute("s", {"type": "wait", "duration_ms": 10000})
                sleep.assert_called_once_with(10.0)
            clock.monotonic.return_value = 20.0
            runtime.execute("s", {"type": "terminate"})
            clock.sleep.assert_not_called()
        runtime.destroy("s")
        self.assertNotIn("s", runtime._feedback)

    def test_adb_waits_before_first_capture_and_credits_persistence(self):
        runtime = self.feedback_runtime("SystemWifiTurnOff", "com.android.settings")
        events = []
        png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + (1080).to_bytes(4) + (2400).to_bytes(4)
        def adb(*args, output=None, **kwargs):
            if output:
                events.append("capture")
                output.write_bytes(png)
        runtime._adb = adb
        with patch("alvarezgui.node_agent.docker_emulator.time") as clock:
            clock.sleep.side_effect = lambda seconds: events.append(seconds)
            clock.monotonic.return_value = 10.0
            runtime.execute("s", {"type": "tap", "x": 900, "y": 300})
            clock.monotonic.return_value = 10.75
            runtime.observe("s")
            clock.monotonic.return_value = 12.5
            runtime.observe("s")
        self.assertEqual(events, [1.25, "capture", "capture"])

    def test_notification_shade_and_grpc_fallback_share_the_same_wait(self):
        runtime = self.feedback_runtime("SystemBluetoothTurnOff", "com.android.settings")
        runtime._foreground_package.return_value = None
        screen = runtime._screens["s"] = Mock(transition=False)
        screen.capture.return_value = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + (1080).to_bytes(4) + (2400).to_bytes(4)
        runtime.observe("s")
        screen.capture.side_effect = RuntimeOperationError("unavailable")
        with patch("alvarezgui.node_agent.docker_emulator.time") as clock, \
                patch("alvarezgui.node_agent.android.AndroidRuntime._capture_png", return_value=b"adb"), \
                self.assertLogs(level="WARNING"):
            clock.monotonic.return_value = 10.0
            runtime.execute("s", {"type": "tap", "x": 800, "y": 100})
            self.assertEqual(runtime._capture_png("s", runtime.config.state_dir / "a.png"), b"adb")
            clock.sleep.assert_called_once_with(2.0)
        self.assertNotIn("s", runtime._screens)

    def test_grpc_screen_reused_until_destroy_and_fallback_is_sticky(self) -> None:
        with tempfile.TemporaryDirectory() as state_dir, patch(
            "alvarezgui.node_agent.docker_emulator._EmulatorScreen"
        ) as open_screen:
            runtime = DockerEmulatorRuntime(self.config(state_dir, grpc_screenshot=True))
            runtime._docker = Mock(return_value=subprocess.CompletedProcess([], 0, b"172.17.0.10\n", b""))
            runtime._request = Mock(return_value={"status": "success"})
            runtime._adb = Mock(return_value=b"1")
            png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + (1080).to_bytes(4) + (2400).to_bytes(4)
            screen = open_screen.return_value
            screen.transition = False
            screen.capture.side_effect = [png, RuntimeOperationError("empty frame")]
            runtime.create("s")
            open_screen.assert_called_once_with("172.17.0.10")
            self.assertEqual(runtime.observe("s")["screen_width"], 1080)
            runtime._adb.assert_called_once()
            runtime._adb.side_effect = lambda *a, output, **kw: output.write_bytes(png)
            with self.assertLogs(level="WARNING"):
                self.assertEqual(runtime.observe("s")["screen_height"], 2400)
            runtime.observe("s")
            self.assertEqual(screen.capture.call_count, 2)
            self.assertEqual(runtime._adb.call_count, 3)
            runtime.destroy("s")
            screen.channel.close.assert_called_once()
            runtime._adb.side_effect = None
            runtime.create("next")
            runtime.destroy("next")
            self.assertEqual(screen.channel.close.call_count, 2)

    def test_grpc_waits_only_remaining_settle_time_and_rejects_truncated_frame(self) -> None:
        from alvarezgui.node_agent.docker_emulator import _EmulatorScreen

        screen = _EmulatorScreen.__new__(_EmulatorScreen)
        screen.format = Mock()
        screen.stub = Mock()
        screen.capture_after = 10.125
        header = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + (1080).to_bytes(4) + (2400).to_bytes(4)
        frame = SimpleNamespace(format=SimpleNamespace(width=1080, height=2400), image=header)
        screen.stub.getScreenshot.return_value = frame
        with patch("alvarezgui.node_agent.docker_emulator.time") as clock:
            clock.monotonic.side_effect = [10.0, 11.0]
            with self.assertRaisesRegex(RuntimeOperationError, "incomplete"):
                screen.capture()
            frame.image += b"IEND\xaeB`\x82"
            self.assertEqual(screen.capture(), frame.image)
            clock.sleep.assert_called_once_with(0.125)

    def test_first_and_navigation_frames_use_adb_then_return_to_grpc(self) -> None:
        with tempfile.TemporaryDirectory() as state_dir, patch("alvarezgui.node_agent.docker_emulator.time.sleep"):
            runtime = DockerEmulatorRuntime(self.config(state_dir))
            runtime._docker = Mock(return_value=subprocess.CompletedProcess([], 0, b"1", b""))
            runtime._request = Mock(return_value={"status": "success", "goal": "Turn off WiFi"})
            runtime._set_screen = Mock()
            runtime._foreground_package = Mock(side_effect=[None, "com.android.settings"])
            runtime.create("s")
            screen = runtime._screens["s"] = Mock()
            screen.capture.return_value = b"grpc"
            runtime.initialize_task("s", "android_world", "android_world:SystemWifiTurnOff:1000000", "")
            path = Path(state_dir) / "capture.png"
            for action in (None, "home", "back"):
                if action:
                    runtime.execute("s", {"type": action})
                runtime._docker.reset_mock()
                self.assertEqual(runtime._capture_png("s", path), b"grpc")
                self.assertEqual(runtime._docker.call_args.args[-3:], ("exec-out", "screencap", "-p"))
                self.assertEqual(runtime._capture_png("s", path), b"grpc")
                self.assertEqual(runtime._docker.call_count, 1)
            runtime.destroy("s")

    def test_benchmark_requires_disposable_local_slots(self) -> None:
        from scripts.bench_docker_emulator import LABEL, slot_from_inspect, summary

        info = {"Config": {"Labels": {}}, "Name": "/one", "NetworkSettings": {
            "Ports": {"5000/tcp": [{"HostIp": "127.0.0.1", "HostPort": "32000"}]}}}
        with self.assertRaisesRegex(ValueError, "not a disposable"):
            slot_from_inspect(info)
        info["Config"]["Labels"]["alvarez.experiment"] = LABEL
        self.assertEqual(slot_from_inspect(info), DockerEmulatorSlot("one", "http://127.0.0.1:32000"))
        info["NetworkSettings"]["Ports"]["5000/tcp"][0]["HostIp"] = "0.0.0.0"
        with self.assertRaisesRegex(ValueError, "loopback"):
            slot_from_inspect(info)
        self.assertEqual(summary([1, 3, 2]), {"n": 3, "p50_ms": 2, "p95_ms": 3})

    def test_http_healthy_does_not_mask_unbooted_device(self) -> None:
        with tempfile.TemporaryDirectory() as state_dir:
            runtime = DockerEmulatorRuntime(self.config(state_dir, slot_quarantine_seconds=0))
            runtime._docker = Mock(return_value=subprocess.CompletedProcess([], 0, b"", b""))
            runtime._request = Mock(return_value={"status": "success"})
            with self.assertRaisesRegex(RuntimeOperationError, "boot incomplete"):
                runtime.create("bad")
            self.assertTrue(runtime._bad_until)
            runtime._adb = Mock(side_effect=[b"1\n", b"0", RuntimeOperationError("offline")])
            runtime.create("s")
            self.assertFalse(runtime.health("s").healthy)
            self.assertFalse(runtime.health("s").healthy)

    def test_invalid_first_frame_quarantines_booted_slot_before_task_setup(self) -> None:
        with tempfile.TemporaryDirectory() as state_dir:
            runtime = DockerEmulatorRuntime(self.config(state_dir))
            runtime._docker = Mock(return_value=subprocess.CompletedProcess([], 0, b"1", b""))
            runtime._request = Mock(return_value={"status": "success"})
            runtime._capture_png = Mock(return_value=b"")
            runtime.create("s")
            with self.assertRaisesRegex(RuntimeOperationError, "not a PNG"):
                runtime.initialize_task("s", "android_world", "android_world:SimpleSmsSend:42", "")
            self.assertEqual(runtime._sandboxes["s"].state, SandboxState.ERROR)
            runtime.destroy("s")
            self.assertTrue(runtime._bad_until)
            self.assertEqual([c.args[1] for c in runtime._request.call_args_list], ["/health"])

    def test_cold_slot_starts_after_unsuccessful_thaw(self) -> None:
        with tempfile.TemporaryDirectory() as state_dir:
            runtime = DockerEmulatorRuntime(self.config(state_dir))
            runtime._docker = Mock(side_effect=[subprocess.CompletedProcess([], 1), subprocess.CompletedProcess([], 0)])
            runtime._adb = Mock(return_value=b"1")
            runtime._request = Mock(return_value={"status": "success"})
            runtime.create("s")
            self.assertEqual([c.args[0] for c in runtime._docker.call_args_list], ["unpause", "start"])

    def test_released_slot_is_frozen_and_thawed_without_restarting(self) -> None:
        with tempfile.TemporaryDirectory() as state_dir:
            slots = (
                DockerEmulatorSlot("one", "http://127.0.0.1:5000"),
                DockerEmulatorSlot("two", "http://127.0.0.1:5001"),
            )
            runtime = DockerEmulatorRuntime(self.config(state_dir, slots=slots))
            runtime._docker = Mock(return_value=subprocess.CompletedProcess([], 0, b"1\n", b""))
            runtime._request = Mock(return_value={"status": "success"})
            runtime.create("s")
            self.assertEqual([c.args[:2] for c in runtime._docker.call_args_list],
                             [("unpause", "one"), ("exec", "one")])
            runtime._docker.reset_mock()
            runtime.destroy("s")
            self.assertEqual([c.args[:2] for c in runtime._docker.call_args_list], [("pause", "one")])

    def test_pool_allocates_and_reuses_slots_across_parallel_sandboxes(self) -> None:
        with tempfile.TemporaryDirectory() as state_dir:
            slots = (
                DockerEmulatorSlot("one", "http://127.0.0.1:5000"),
                DockerEmulatorSlot("two", "http://127.0.0.1:5001"),
            )
            runtime = DockerEmulatorRuntime(self.config(state_dir, slots=slots))
            runtime._docker = Mock(return_value=subprocess.CompletedProcess([], 0, b"1\n", b""))
            runtime._request = Mock(return_value={"status": "success"})
            runtime.create("s1")
            runtime.create("s2")
            self.assertNotEqual(runtime._slot_for["s1"], runtime._slot_for["s2"])
            paused_container = runtime._slot_for["s1"].container_name
            runtime.pause("s1")
            runtime.resume("s1")
            self.assertTrue(any(
                call.args[0] == "pause" and call.args[1] == paused_container
                for call in runtime._docker.call_args_list
            ))

            third = threading.Thread(target=runtime.create, args=("s3",))
            third.start()
            third.join(0.05)
            self.assertTrue(third.is_alive())
            released = runtime._slot_for["s1"].container_name
            runtime.destroy("s1")
            third.join(2)
            self.assertFalse(third.is_alive())
            self.assertEqual(runtime._slot_for["s3"].container_name, released)
            runtime.destroy("s2")
            runtime.destroy("s3")
            self.assertEqual(runtime._slot_for, {})
            self.assertEqual(len(runtime._free_slots), 2)

    def test_factory_parses_emulator_slot_pool(self) -> None:
        from alvarezgui.config import Settings
        from alvarezgui.node_agent.factory import runtime_from_settings

        settings = Settings(
            _env_file=None, postgres_password="x", minio_root_password="password",
            runtime_backend="docker_emulator",
            docker_emulator_slots="one=http://127.0.0.1:5000,two=http://127.0.0.1:5001",
            docker_emulator_grpc_screenshot=True,
        )
        runtime = runtime_from_settings(settings)
        self.assertTrue(runtime.config.grpc_screenshot)
        self.assertEqual(
            [(slot.container_name, slot.base_url) for slot in runtime.config.slots],
            [("one", "http://127.0.0.1:5000"), ("two", "http://127.0.0.1:5001")],
        )

    def test_evaluation_request_matches_device_task_backend(self) -> None:
        from alvarezgui.console_store import EvaluationRequest

        body = {
            "model_versions": ["v1"],
            "tasks": [{"task_type": "android_world", "app_image": "android_world:SimpleSmsSend:1000000"}],
        }
        EvaluationRequest(**body, runtime_backend="docker_emulator")
        automatic = EvaluationRequest(**body)
        self.assertEqual(automatic.backend_for(automatic.tasks[0]), "docker_emulator")
        with self.assertRaises(ValueError):
            EvaluationRequest(**body, runtime_backend="firecracker")

        body["tasks"][0]["app_image"] = "android_world:ExpenseDeleteSingle:1000000"
        EvaluationRequest(**body, runtime_backend="firecracker")
        with self.assertRaises(ValueError):
            EvaluationRequest(**body, runtime_backend="docker_emulator")

    def test_server_capacity_does_not_read_firecracker_config(self) -> None:
        from alvarezgui.server import sandbox_ceiling

        with tempfile.TemporaryDirectory() as state_dir:
            config = self.config(state_dir)
            bounds = sandbox_ceiling(
                SimpleNamespace(runtime_backend="docker_emulator"),
                config,
                {"cpu_count": 4, "memory_total_bytes": 8 * 2**30},
            )
        self.assertEqual(bounds["network"], 1)
        self.assertEqual(bounds["cpu"], 4)
        self.assertEqual(bounds["memory"], 4)

        with tempfile.TemporaryDirectory() as state_dir:
            slots = (
                DockerEmulatorSlot("one", "http://127.0.0.1:5000"),
                DockerEmulatorSlot("two", "http://127.0.0.1:5001"),
            )
            bounds = sandbox_ceiling(
                SimpleNamespace(runtime_backend="docker_emulator"),
                self.config(state_dir, slots=slots),
                {"cpu_count": 4, "memory_total_bytes": 8 * 2**30},
            )
        self.assertEqual(bounds["network"], 2)

    def test_docker_emulator_has_its_own_stream(self) -> None:
        self.assertEqual(stream_for_backend("docker_emulator"), "alvarez:tasks:docker_emulator")


if __name__ == "__main__":
    unittest.main()
