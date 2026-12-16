import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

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
            runtime._docker = Mock(return_value=subprocess.CompletedProcess([], 0, b"", b""))
            runtime._set_screen = Mock()
            runtime._adb = Mock(return_value=b"")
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

    def test_open_app_does_not_launch_a_candidate_app_first(self) -> None:
        with tempfile.TemporaryDirectory() as state_dir:
            runtime = DockerEmulatorRuntime(self.config(state_dir))
            runtime._request = Mock(side_effect=lambda method, path, **kw: (
                {"goal": "Open the camera app."} if path == "/task/goal" else {"status": "success"}))
            runtime._docker = Mock(return_value=subprocess.CompletedProcess([], 0, b"", b""))
            runtime._set_screen = Mock()
            runtime._adb = Mock(return_value=b"")
            runtime._foreground_package = Mock(return_value="com.google.android.apps.nexuslauncher")
            runtime.create("s")
            runtime.initialize_task("s", "android_world", "android_world:OpenAppTaskEval:1000000", "unused")
            self.assertFalse(any("monkey" in call.args for call in runtime._adb.call_args_list))
            runtime.destroy("s")

    def test_failed_start_releases_episode_lock(self) -> None:
        with tempfile.TemporaryDirectory() as state_dir:
            runtime = DockerEmulatorRuntime(self.config(state_dir, guest_ready_timeout=0))
            runtime._docker = Mock(return_value=subprocess.CompletedProcess([], 0, b"", b""))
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
            runtime._docker = Mock(return_value=subprocess.CompletedProcess([], 0, b"", b""))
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
            runtime._docker = Mock(return_value=subprocess.CompletedProcess([], 0, b"", b""))
            runtime._request = Mock(side_effect=RuntimeOperationError("down"))
            with self.assertRaises(RuntimeOperationError):
                runtime.create("s1")
            with self.assertRaisesRegex(RuntimeOperationError, "quarantined"):
                runtime.create("s2")
            runtime._bad_until = {slot: 0.0 for slot in runtime._bad_until}  # cooldown over
            runtime._request = Mock(return_value={"status": "success"})
            runtime.create("s3")
            self.assertEqual(runtime._bad_until, {})

    def test_released_slot_is_frozen_and_thawed_before_start(self) -> None:
        with tempfile.TemporaryDirectory() as state_dir:
            slots = (
                DockerEmulatorSlot("one", "http://127.0.0.1:5000"),
                DockerEmulatorSlot("two", "http://127.0.0.1:5001"),
            )
            runtime = DockerEmulatorRuntime(self.config(state_dir, slots=slots))
            runtime._docker = Mock(return_value=subprocess.CompletedProcess([], 0, b"", b""))
            runtime._request = Mock(return_value={"status": "success"})
            runtime.create("s")
            self.assertEqual([c.args[:2] for c in runtime._docker.call_args_list],
                             [("unpause", "one"), ("start", "one")])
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
            runtime._docker = Mock(return_value=subprocess.CompletedProcess([], 0, b"", b""))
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
        )
        runtime = runtime_from_settings(settings)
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
