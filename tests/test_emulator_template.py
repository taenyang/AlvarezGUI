import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from alvarezgui.node_agent.docker_emulator import (
    GOLDEN_NAME, DockerEmulatorConfig, DockerEmulatorRuntime, DockerEmulatorSlot,
)
from alvarezgui.node_agent import emulator_template
from alvarezgui.node_agent.runtime import RuntimeOperationError, SandboxState
from scripts import bench_emulator_pool
from scripts import build_emulator_template as builder

BOOT = "6415f73b-f137-476d-a7e7-9432f0945196"
IDENTITY = f"cid {BOOT} 127.0.0.1:5000".encode()
GET = GOLDEN_NAME.encode() + b"\r\nOK\r\n"
STATE = f"{BOOT}\ngolden-v1\n1\ncom.simplemobiletools.smsmessenger\n".encode()


class GoldenAVDTest(unittest.TestCase):
    def setUp(self):
        self.slot = DockerEmulatorSlot("gold-test", "http://127.0.0.1:5000")
        self.runtime = DockerEmulatorRuntime(DockerEmulatorConfig(
            "docker", Path("."), slots=(self.slot,), golden_reset=True,
        ))
        self.runtime._docker = Mock(return_value=subprocess.CompletedProcess([], 0, IDENTITY))
        self.runtime._request = Mock(return_value={"status": "success"})
        self.runtime._adb = Mock(side_effect=[b"marked\n", b"OK\r\n", GET, STATE] * 2)

    def test_factory_opt_in(self):
        from alvarezgui.config import Settings
        from alvarezgui.node_agent.factory import runtime_from_settings

        settings = Settings(_env_file=None, postgres_password="x", minio_root_password="password",
                            runtime_backend="docker_emulator", docker_emulator_golden_reset=True)
        self.assertTrue(runtime_from_settings(settings).config.golden_reset)
        self.assertFalse(DockerEmulatorConfig("docker", Path(".")).golden_reset)

    def test_reset_every_allocation_not_every_step(self):
        r = self.runtime
        for sid in ("one", "two"):
            self.assertIs(r.create(sid).state, SandboxState.READY)
            r.pause(sid)
            r.resume(sid)
            r.destroy(sid)
        loads = [call.args for call in r._adb.call_args_list if "load" in call.args]
        self.assertEqual(loads, [(sid, "emu", "avd", "snapshot", "load", GOLDEN_NAME) for sid in ("one", "two")])
        self.assertFalse(r.capabilities().snapshot)  # No mid-episode snapshot API.
        self.assertNotIn("restart", [call.args[0] for call in r._docker.call_args_list])

    def test_reject_unlabelled_or_misrouted_slot_without_mutating_it(self):
        for identity in (b"cid 127.0.0.1:5000", IDENTITY.replace(b"5000", b"5001"), b"cid unknown 127.0.0.1:5000"):
            with self.subTest(identity=identity):
                r = self.runtime
                r._bad_until.clear()
                r._docker.reset_mock()
                r._docker.return_value.stdout = identity
                with self.assertRaisesRegex(RuntimeOperationError, "not a matching"):
                    r.create("bad")
                self.assertEqual([c.args[0] for c in r._docker.call_args_list], ["inspect"])
                self.assertIn(self.slot, r._bad_until)
                self.assertFalse(r._slot_for)

    def test_ko_with_success_exit_code_rebuilds_once(self):
        r = self.runtime
        r._adb.side_effect = [b"marked", b"KO: no such snapshot", GET, STATE]
        with self.assertLogs(level="WARNING"):
            self.assertIs(r.create("s").state, SandboxState.READY)
        self.assertEqual(r._docker.call_args.args, ("restart", "-t", "3", "cid"))
        self.assertEqual(r._request.call_count, 2)

    def test_dirty_task_restarts_external_server_before_clearing_pending(self):
        r = self.runtime
        r._pending_cleanup[self.slot] = Mock()
        r._adb.side_effect = [GET, STATE]
        with self.assertLogs(level="WARNING"):
            r.create("s")
        self.assertEqual(r._docker.call_args.args[0], "restart")
        self.assertFalse(r._pending_cleanup)
        self.assertEqual(r._adb.call_count, 2)

    def test_wrong_boot_or_noop_load_fails_closed_after_one_rebuild(self):
        for reply in (STATE.replace(b"golden-v1", b"dirty"), STATE.replace(BOOT.encode(), b"cold"),
                      STATE.replace(b"smsmessenger", b"other")):
            with self.subTest(reply=reply):
                r = self.runtime
                r._bad_until.clear()
                r._docker.reset_mock()
                r._adb.side_effect = [b"marked", b"OK", GET, reply, GET, reply]
                with self.assertLogs(level="WARNING"), self.assertRaisesRegex(RuntimeOperationError, "mismatch"):
                    r.create("s")
                self.assertEqual([c.args[0] for c in r._docker.call_args_list].count("restart"), 1)
                self.assertIn(self.slot, r._bad_until)
                self.assertFalse(r._sandboxes)
                self.assertFalse(r._slot_for)

    def test_builder_does_not_remove_an_existing_slot_on_name_conflict(self):
        with patch.object(builder, "metadata", return_value={"image": "image", "boot_id": BOOT}), \
             patch.object(builder, "docker", side_effect=subprocess.CalledProcessError(125, "docker")) as docker:
            with self.assertRaises(subprocess.CalledProcessError):
                builder.launch(Path("/nonexistent"), "busy", 5000)
            self.assertEqual(docker.call_count, 1)
            self.assertEqual(docker.call_args.args[0], "run")
            self.assertIn("type=bind,src=/nonexistent,dst=/golden,readonly", docker.call_args.args)

    def test_convert_uses_named_disk_view_and_preserves_original(self):
        with tempfile.TemporaryDirectory() as td:
            source, target = Path(td) / "source", Path(td) / "target"
            source.mkdir()
            target.mkdir()
            manifest = {"image": "sha256:" + "1" * 64, "snapshot": GOLDEN_NAME, "boot_id": BOOT}
            (source / "manifest.json").write_text(json.dumps(manifest))
            for path in emulator_template.template_files(source, manifest):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"abc")
            with patch.object(builder, "docker") as docker:
                builder.convert(source, target)
            args = docker.call_args.args
            self.assertEqual(args[args.index("-l") + 1], GOLDEN_NAME)
            self.assertIn(f"type=bind,src={source},dst=/original,readonly", args)
            self.assertFalse((target / builder.AVD / "userdata-qemu.img.qcow2").exists())
            self.assertTrue((source / builder.AVD / "userdata-qemu.img.qcow2").exists())
            with self.assertRaisesRegex(ValueError, "userdata-base"):
                builder.metadata(target)
            (target / builder.BASE).write_bytes(b"disk")
            self.assertEqual(emulator_template.prefetch(target), 13)
            with patch.object(builder, "docker") as docker:
                builder.start(manifest["image"], "test", 5100, template=target, boot_id=BOOT)
            self.assertIn(f"AVD_DISK_FORMAT={builder.COW_FORMAT}", docker.call_args.args)
            self.assertNotIn(" -read-only ", builder.START)
            self.assertIn(f"snapshot -c {GOLDEN_NAME}", builder.START)

    def test_background_prefetch_is_optional_and_failure_is_nonfatal(self):
        self.assertIsNone(self.runtime.prefetch_template())
        r = DockerEmulatorRuntime(DockerEmulatorConfig("docker", Path("."), template_dir=Path("missing")))
        self.assertIsNone(r.prefetch_template())
        r = DockerEmulatorRuntime(DockerEmulatorConfig(
            "docker", Path("."), template_dir=Path("missing"), golden_reset=True))
        with self.assertLogs(level="WARNING"):
            thread = r.prefetch_template()
            thread.join(2)
            self.assertFalse(thread.is_alive())

    def test_mixed_pool_covers_all_device_tasks_and_cleans_up_failed_boot(self):
        from alvarezgui.node_agent.android_world_tasks import DOCKER_TASKS

        self.assertEqual(set(bench_emulator_pool.TASKS), DOCKER_TASKS)
        with patch.object(bench_emulator_pool, "metadata", return_value={"image": "img", "boot_id": BOOT}), \
             patch.object(builder, "start", return_value="test-cid"), \
             patch.object(builder, "docker", return_value="127.0.0.1:5000") as docker, \
             patch.object(builder, "wait_health", side_effect=RuntimeError("boot failed")):
            with self.assertRaisesRegex(RuntimeError, "boot failed"):
                bench_emulator_pool.run_level(Path("."), 1, 1, 1, None)
            self.assertEqual(docker.call_args.args, ("rm", "-f", "test-cid"))

    def test_elastic_benchmark_aborts_and_closes_on_device_replacement(self):
        from io import StringIO

        report = StringIO()
        with (patch.object(bench_emulator_pool, 'metadata', return_value={}),
              patch.object(bench_emulator_pool, 'DockerEmulatorRuntime') as constructor,
              patch.object(bench_emulator_pool, 'resources', return_value={'pid': 123}),
              patch.object(bench_emulator_pool, 'cpu_seconds', return_value=0),
              patch.object(builder, 'start') as launch):
            runtime = constructor.return_value
            runtime.pool.acquire.return_value = self.slot
            runtime.pool.stats.return_value = {'active': 0}
            runtime._slot_for = {'b0-0': DockerEmulatorSlot('other', self.slot.base_url)}
            runtime._adb.return_value = b'clean'
            runtime.observe.return_value = {'screen_width': 1080, 'screen_height': 2400}
            with self.assertRaisesRegex(RuntimeError, 'devices changed'):
                bench_emulator_pool.run_level(Path('.'), 1, 2, 1, report, elastic=True)
        launch.assert_not_called()
        runtime.pool.close.assert_called_once()
        runtime.destroy.assert_called_once_with('b0-0')
        self.assertEqual(json.loads(report.getvalue().splitlines()[-1])['event'], 'cohort_changed')

    def test_missing_or_empty_snapshot_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "manifest.json").write_text(json.dumps({
                "boot_id": BOOT, "image": "sha256:" + "a" * 64, "snapshot": GOLDEN_NAME,
            }))
            (root / builder.AVD).mkdir()
            (root / builder.AVD / "userdata-qemu.img.qcow2").touch()
            with self.assertRaisesRegex(ValueError, "empty Golden"):
                builder.metadata(root)
