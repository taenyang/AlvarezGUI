import json
import subprocess
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

from alvarezgui.config import Settings
from alvarezgui.node_agent import emulator_template as template
from alvarezgui.node_agent.emulator import EmulatorConfig, EmulatorRuntime, EmulatorSlot
from alvarezgui.node_agent.runtime import RuntimeOperationError
from alvarezgui.server import consumer_for_settings, heartbeat


class ElasticEmulatorTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifest = dict(image='sha256:' + 'a' * 64, snapshot=template.GOLDEN_NAME,
                             boot_id='6415f73b-f137-476d-a7e7-9432f0945196', format=template.COW_FORMAT)
        (self.root / 'manifest.json').write_text(json.dumps(self.manifest))
        for path in template.template_files(self.root, self.manifest):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'golden')
        self.created = []
        self.removed = []
        self.lock = threading.Lock()

    def docker(self, cmd, *args, **kwargs):
        data = ''
        with self.lock:
            if cmd == 'create':
                data = f'{len(self.created) + 1:064x}'
                self.created.append(data)
            elif cmd == 'port':
                data = f'127.0.0.1:{5000 + int(args[0], 16)}'
            elif cmd == 'rm':
                self.removed.append(args[-1])
            elif cmd == 'ps' and 'status=paused' in args:
                data = '\n'.join(self.created)
        return subprocess.CompletedProcess([], 0, stdout=data.encode())

    def runtime(self, **overrides):
        options = dict(elastic=True, template_dir=self.root, golden_reset=True, capacity=3, min_warm=1)
        r = EmulatorRuntime(EmulatorConfig('docker', self.root, **(options | overrides)))
        r._docker = Mock(side_effect=self.docker)
        r._wait_ready = Mock()
        r._adb = Mock(return_value=b"OK\r\n")
        r._golden_identity = Mock(side_effect=lambda slot: (slot.container_name, self.manifest['boot_id']))
        r._reset_golden = Mock()
        self.addCleanup(r.pool.close)
        return r

    def wait(self, pool, **expected):
        with pool.condition:
            ready = pool.condition.wait_for(lambda: expected.items() <= pool.stats().items(), timeout=3)
            self.assertTrue(ready, pool.stats())

    def test_requires_worker_and_exclusive_cow_template(self):
        for override in [dict(golden_reset=False), dict(template_dir=None), dict(capacity=17),
                         dict(slots=(EmulatorSlot('static', 'http://localhost'),)), dict(start_limit=0)]:
            with self.subTest(override=override), self.assertRaises(ValueError):
                self.runtime(**override)
        r = self.runtime()
        with self.assertRaisesRegex(RuntimeOperationError, 'not running'):
            r.create('sandbox')
        r._docker.assert_not_called()
        self.assertFalse(r._sandboxes)
        del self.manifest['format']
        (self.root / 'manifest.json').write_text(json.dumps(self.manifest))
        (self.root / template.AVD / 'userdata-qemu.img.qcow2').write_bytes(b'full')
        with self.assertRaisesRegex(ValueError, 'COW template'):
            self.runtime()

    def test_worker_lock_and_stale_owner_filter(self):
        r = self.runtime(min_warm=0)
        p = r.pool
        old = 'd' * 64
        def docker(cmd, *args, **kwargs):
            if cmd == 'ps':
                self.assertIn('label=alvarez.emulator.worker=' + p.owner, args)
                output = f'{old} {p.prefix}{"0" * 32}\n{"a" * 64} androidworld-official\nabc {p.prefix}bad'
                return subprocess.CompletedProcess([], 0, stdout=output.encode())
            return self.docker(cmd, *args, **kwargs)
        r._docker.side_effect = docker
        p.start('a')
        self.assertEqual(self.removed, [old])
        r._docker.side_effect = self.docker
        other = self.runtime(min_warm=0)
        with self.assertRaises(BlockingIOError):
            other.pool.start('a')
        other._docker.assert_not_called()
        p.close()
        other.pool.start('a')

    def test_interactive_pool_refuses_excess_sessions_and_retires_idle_slots(self):
        runtime = self.runtime(capacity=1, min_warm=0, idle_seconds=0)
        runtime.pool.start('lab')
        runtime.create('one', interactive=True)
        with self.assertRaisesRegex(RuntimeOperationError, '名额已满'):
            runtime.create('two', interactive=True)
        self.assertEqual(runtime.pool.stats()['active'], 1)
        self.assertEqual(runtime.pool.stats()['waiting'], 0)
        runtime.destroy('one')
        self.wait(runtime.pool, warm=0, active=0, retiring=0)
        self.assertEqual(self.created, self.removed)

    def test_automatic_refill_eviction_and_task_reset(self):
        r = self.runtime(capacity=2, idle_seconds=0)
        p = r.pool
        p.start('a')
        self.wait(p, warm=1)
        args = next(c.args for c in r._docker.call_args_list if c.args[0] == 'create')
        self.assertIn('127.0.0.1::5000', args)
        self.assertIn(f'type=bind,src={self.root},dst=/golden,readonly', args)
        self.assertIn(self.manifest['image'], args)
        r.create('one')
        r.pause('one')
        self.wait(p, warm=1, active=1)
        first = r._slot_for['one']
        r.destroy('one')
        self.wait(p, warm=1, active=0, retiring=0)
        self.assertEqual(self.removed, [self.created[1]])
        p.resize(1)
        r.create('two')
        self.assertEqual(first, r._slot_for['two'])
        self.assertEqual(r._reset_golden.call_count, 2)
        r.destroy('two')
        p.close()
        self.assertCountEqual(self.removed, self.created)

    def test_startup_bound_and_shrink_drain_with_waiter(self):
        r = self.runtime(start_limit=2, min_warm=0)
        p = r.pool
        boot = threading.Event()
        barrier = threading.Barrier(3)
        def wait_ready(url):
            if url.endswith(('5001', '5002')):
                barrier.wait(timeout=3)
                boot.wait(3)
        r._wait_ready.side_effect = wait_ready
        p.start('a')
        with ThreadPoolExecutor(max_workers=3) as executor:
            leases = [executor.submit(p.acquire) for _ in range(3)]
            barrier.wait(timeout=3)
            self.wait(p, starting=2, waiting=3)
            self.assertEqual(len(self.created), 2)
            boot.set()
            slots = [f.result(timeout=3) for f in leases]
            self.assertEqual(len(set(slots)), 3)
            p.resize(1)
            future = executor.submit(p.acquire)
            self.wait(p, waiting=1, active=3)
            for slot in slots[:2]:
                p.release(slot, bad=False)
            self.wait(p, active=1, warm=0, waiting=1, retiring=0)
            self.assertFalse(future.done())
            self.assertNotIn(slots[2].container_name, self.removed)
            p.release(slots[2], bad=False)
            self.assertEqual(future.result(timeout=3), slots[2])
            p.release(slots[2], bad=False)

    def test_transient_port_failure_does_not_fail_waiting_trials(self):
        r = self.runtime(capacity=1, min_warm=0)
        def docker(cmd, *args, **kwargs):
            if cmd == 'start' and len(self.created) == 1:
                raise RuntimeOperationError('driver failed programming external connectivity')
            return self.docker(cmd, *args, **kwargs)
        r._docker.side_effect = docker
        r.pool.start('a')
        with ThreadPoolExecutor(1) as executor:
            future = executor.submit(r.create, 'one')
            with r.pool.condition:
                self.assertTrue(r.pool.condition.wait_for(lambda: bool(r.pool.error), timeout=3))
                self.assertFalse(future.done())
                r.pool.retry_at = 0
                r.pool.condition.notify_all()
            future.result(timeout=5)
        self.assertEqual(self.removed, self.created[:1])
        self.assertEqual(r._slot_for['one'].container_name, self.created[1])

    def test_failed_start_removes_only_new_container_and_fails_promptly(self):
        r = self.runtime(capacity=1, min_warm=0)
        r._wait_ready.side_effect = RuntimeOperationError('not healthy')
        r.pool.start('a')
        with self.assertRaisesRegex(RuntimeOperationError, 'not healthy'):
            r.create('one')
        self.wait(r.pool, starting=0, warm=0, retiring=0, active=0)
        self.assertEqual(self.created, self.removed)
        self.assertEqual(len(self.created), 1)
        self.assertFalse(r._slot_for)

    def test_missing_warm_instance_replaced_before_reset_and_failed_teardown_retired(self):
        r = self.runtime(capacity=1)
        r.pool.start('a')
        r._golden_identity.side_effect = [RuntimeOperationError('gone'), ('cid', self.manifest['boot_id'])]
        r.create('one')
        self.assertEqual(self.removed, self.created[:1])
        self.assertEqual(r._reset_golden.call_count, 1)
        remote = Mock()
        remote.tear_down.side_effect = RuntimeOperationError('lost response')
        r._pending_cleanup[r._slot_for['one']] = remote
        with self.assertRaisesRegex(RuntimeOperationError, 'teardown failed'):
            r.destroy('one')
        self.wait(r.pool, warm=1, active=0)
        self.assertEqual(self.removed, self.created[:2])
        self.assertFalse(r._pending_cleanup)

    def test_guest_stop_and_start_bracket_container_freeze(self):
        r = self.runtime(capacity=1)
        r.pool.start('a')
        r.create('one')
        calls = Mock()
        calls.attach_mock(r._adb, 'adb')
        calls.attach_mock(r._docker, 'docker')
        r.pause('one')
        r.pause('one')
        r.resume('one')
        r.resume('one')
        self.assertEqual([(name, args[-1] if name == 'adb' else args[0])
                          for name, args, _ in calls.mock_calls if name == 'adb' or args[0] != 'ps'],
                         [('adb', 'stop'), ('docker', 'pause'), ('docker', 'unpause'), ('adb', 'start')])
        self.assertEqual(r._reset_golden.call_count, 1)
        r.destroy('one')

    def test_rejected_avd_resume_retires_slot_without_replaying_episode(self):
        r = self.runtime(capacity=1, min_warm=0)
        r.pool.start('a')
        r.create('one')
        r.pause('one')
        r._adb.return_value = b'KO: could not start'
        with self.assertRaisesRegex(RuntimeOperationError, 'rejected avd start'):
            r.resume('one')
        r.destroy('one')
        self.wait(r.pool, retiring=0, active=0)
        self.assertEqual(self.created, self.removed)
        self.assertEqual(r._reset_golden.call_count, 1)

    def test_cancel_paused_task_resumes_guest_before_teardown(self):
        r = self.runtime(capacity=1)
        r.pool.start('a')
        r.create('cancel')
        remote = Mock()
        r._pending_cleanup[r._slot_for['cancel']] = remote
        r.pause('cancel')
        r.destroy('cancel')
        r._adb.assert_called_with('cancel', 'emu', 'avd', 'start', timeout=10)
        remote.tear_down.assert_called_once()
        self.wait(r.pool, active=0, warm=1)

    def test_restart_tracks_new_endpoint_before_health_checks_and_reuse(self):
        r = self.runtime(capacity=1)
        p = r.pool
        p.start('a')
        self.wait(p, warm=1)
        old = next(iter(p.idle))
        fresh = EmulatorSlot(old.container_name, 'http://127.0.0.1:5501')
        r._request = Mock(side_effect=RuntimeOperationError('guest exited'))
        r._verify_golden = Mock()
        r._reset_golden = EmulatorRuntime._reset_golden.__get__(r)
        r._wait_ready.reset_mock()
        with patch.object(p, 'endpoint', return_value=fresh), self.assertLogs(level='WARNING'):
            r.create('one')
        r._wait_ready.assert_called_once_with(fresh.base_url)
        self.assertEqual(p.active, {fresh})
        self.assertEqual(r._slot_for['one'], fresh)
        r._golden_identity.assert_called_with(fresh)
        r.destroy('one')
        self.assertEqual(set(p.idle), {fresh})
        self.assertFalse(p.active)

    def test_restart_rejects_changed_identity_before_contacting_new_server(self):
        r = self.runtime(capacity=1, min_warm=0)
        p = r.pool
        p.start('a')
        r._reset_golden = EmulatorRuntime._reset_golden.__get__(r)
        r._request = Mock(side_effect=RuntimeOperationError('guest exited'))
        r._golden_identity.side_effect = [('cid', 'boot'), ('other', 'boot')]
        with self.assertLogs(level='WARNING'), self.assertRaisesRegex(RuntimeOperationError, 'identity changed'):
            r.create('lost')
        self.assertEqual(r._wait_ready.call_count, 1)  # initial boot only
        self.wait(p, warm=0, active=0, retiring=0)
        self.assertEqual(self.removed, self.created)
        self.assertFalse(r._slot_for)

    def test_idle_reconciliation_does_not_retire_released_or_active_slot(self):
        r = self.runtime(capacity=1)
        p = r.pool
        p.start('a')
        self.wait(p, warm=1)
        snapshot = dict(p.idle)
        slot = p.acquire()
        with patch.object(r, '_docker', return_value=Mock(stdout=b'')):
            p._check_idle(snapshot)
            p.release(slot, bad=False)
            p._check_idle(snapshot)
            self.assertIn(slot, p.idle)
            self.assertFalse(p.retiring)
        self.assertFalse(self.removed)

    def test_lifespan_drains_and_closes_before_uvicorn_returns(self):
        from alvarezgui import server

        settings = Settings(_env_file=None, postgres_password='x', minio_root_password='password',
                            console_password='secret', server_mode='worker', runtime_backend='emulator',
                            data_dir=self.root)
        consumer, app = Mock(), Mock()
        pool = consumer.runtime.pool

        def run(*args, **kwargs):
            event, callback = app.router.add_event_handler.call_args.args
            self.assertEqual(event, 'shutdown')
            callback()
            consumer.close.assert_called_once()
            pool.close.assert_called_once()

        with (patch.object(server, 'Settings', return_value=settings),
              patch.object(server, 'client'), patch.object(server, 'heartbeat'),
              patch.object(server, 'consumer_for_settings', return_value=consumer),
              patch.object(server, 'serve_fixture'), patch.object(server, 'forever'),
              patch.object(server, 'destroy_active_sandboxes'),
              patch.object(server, 'create_app', return_value=app),
              patch.object(server.uvicorn, 'run', side_effect=run)):
            server.main()
        pool.start.assert_called_once_with(settings.node_id)
        pool.close.assert_called_once()

    @patch('alvarezgui.server.connect')
    @patch('alvarezgui.server.ConsoleStore')
    @patch('alvarezgui.server.node_resources', return_value={'cpu_count': 128, 'memory_total_bytes': 128 << 30})
    def test_console_capacity_and_stats(self, resources, store, connect):
        settings = Settings(_env_file=None, postgres_password='x', minio_root_password='password',
                            runtime_backend='emulator', emulator_elastic=True,
                            emulator_golden_reset=True, emulator_template_dir=self.root,
                            sandbox_capacity=8, emulator_slots='')
        consumer = consumer_for_settings(settings, Mock(), None)
        self.addCleanup(consumer.close)
        for count in (16, 2):
            store.return_value.heartbeat_node.return_value = {'sandboxes': count}
            heartbeat(settings, consumer)
            beat = store.return_value.heartbeat_node.call_args.args[1]
            self.assertEqual(beat.capacity, {'sandboxes': 8, 'max_sandboxes': 16})
            self.assertEqual(beat.resources['emulator_pool']['active'], 0)
            self.assertEqual(consumer.worker_count, count)
            self.assertEqual(consumer.runtime.pool.capacity, count)
