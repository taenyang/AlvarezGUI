import json
import tempfile
import threading
import unittest
import uuid
from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock, patch

from alvarezgui.console_store import ConsoleStore, NodeHeartbeat
from testdb import test_settings
from alvarezgui.consumer import Consumer
from alvarezgui.db import connect
from alvarezgui.model import FakeModelService
from alvarezgui.node_agent.runtime import RuntimeOperationError, SandboxNotFoundError, SandboxState
from alvarezgui.policy_output import format_history_action
from runtime_stub import StubRuntime
from alvarezgui.queue import EPISODE_ID_FIELD, TASK_ID_FIELD, stream_for_backend
from alvarezgui.scheduler import Scheduler
from alvarezgui.task_store import TaskCreateRequest, TaskStore


class SchedulerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.settings = test_settings()

    def setUp(self) -> None:
        import redis

        self.redis = redis.Redis(
            host=self.settings.redis_host,
            port=self.settings.redis_port,
            db=15,  # Backend-routing tests use the real stream names, never the platform Redis DB.
            decode_responses=True,
        )
        self.stream = f"alvarez:test:{uuid.uuid4().hex}"
        self.group = f"group-{uuid.uuid4().hex}"
        with connect(self.settings) as connection:
            connection.execute("TRUNCATE episodes, tasks CASCADE")

    def tearDown(self) -> None:
        self.redis.delete(self.stream)

    def create(self, priority: int = 5) -> dict:
        request = TaskCreateRequest(
            task_type="shopping",
            instruction="buy an item",
            app_image="android-shop-v1",
            policy_version="policy-v1",
            max_steps=10,
            priority=priority,
        )
        with connect(self.settings) as connection:
            return TaskStore(connection).create_task(request, uuid.uuid4().hex)[0]

    def scheduler(self, redis_client=None, stale_after=timedelta(minutes=5)) -> Scheduler:
        return Scheduler(
            self.settings,
            redis_client or self.redis,
            stream=self.stream,
            group=self.group,
            stale_after=stale_after,
        )

    def consumer(self, runtime=None, model_service=None, wait_mode="pause", worker_count=1) -> Consumer:
        return Consumer(
            self.settings,
            runtime or StubRuntime(),
            self.redis,
            consumer_name=f"consumer-{uuid.uuid4().hex}",
            stream=self.stream,
            group=self.group,
            claim_idle_ms=0,
            worker_count=worker_count,
            model_service=model_service,
            wait_mode=wait_mode,
        )

    def test_evaluation_retry_sweep_is_rate_limited(self) -> None:
        scheduler = self.scheduler()
        with patch("alvarezgui.scheduler.ConsoleStore.retry_errored_trials", return_value=[]) as retry:
            scheduler.run_once()
            scheduler.run_once()
        self.assertEqual(retry.call_count, 1)

    def test_consumer_processes_batch_concurrently(self) -> None:
        consumer = self.consumer(worker_count=2)
        barrier = threading.Barrier(3)
        release = threading.Event()
        lock = threading.Lock()
        active = 0
        maximum = 0

        def process(message_id, fields):
            nonlocal active, maximum
            with lock:
                active += 1
                maximum = max(maximum, active)
            barrier.wait(timeout=5)
            release.wait(timeout=5)
            with lock:
                active -= 1

        consumer._process_and_ack = process
        entries = [
            ("1-0", {"task_id": "task-1"}),
            ("2-0", {"task_id": "task-2"}),
            ("3-0", {"task_id": "task-3"}),
        ]
        self.assertEqual(consumer._submit_batch(entries), 2)
        barrier.wait(timeout=5)
        self.assertEqual(maximum, 2)
        self.assertEqual(consumer._available_slots(), 0)
        self.assertEqual(consumer._submit_batch(entries[2:]), 0)
        with patch.object(consumer, "cleanup_canceled"), patch.object(consumer.redis, "xautoclaim") as claim, \
             patch.object(consumer.redis, "xreadgroup") as read:
            self.assertEqual(consumer.run_once(), 0)
        claim.assert_not_called()
        read.assert_not_called()
        release.set()
        consumer.close()
        self.assertEqual(consumer._available_slots(), 2)

    def test_reclaimed_message_is_not_processed_twice_while_in_flight(self) -> None:
        # XAUTOCLAIM returns this consumer's own unacked message once it idles; processing it again
        # would initialize and then destroy the sandbox the first thread is using.
        consumer = self.consumer(worker_count=4)
        release = threading.Event()
        calls = []
        consumer._process_and_ack = lambda message_id, fields: (calls.append(message_id), release.wait(timeout=5))
        self.assertEqual(consumer._submit_batch([("1-0", {"task_id": "task-1"})]), 1)
        with patch.object(consumer, "cleanup_canceled"), \
             patch.object(consumer.redis, "xautoclaim", return_value=("0-0", [("1-0", {"task_id": "task-1"})], [])), \
             patch.object(consumer.redis, "xreadgroup", return_value=[]):
            consumer.run_once()
        self.assertEqual(calls, ["1-0"])
        release.set()
        consumer.close()
        self.assertEqual(consumer._active_ids, set())  # finished messages may be reclaimed again

    def test_redispatched_task_is_not_run_twice(self) -> None:
        # A task still ALLOCATING after 5 minutes (serialized AndroidWorld setup) is dispatched again under
        # a new message id; running both would share sandbox_<task_id>, one pausing or destroying the other's.
        consumer = self.consumer(worker_count=4)
        release = threading.Event()
        calls = []
        consumer._process_and_ack = lambda message_id, fields: (calls.append(message_id), release.wait(timeout=5))
        with patch.object(consumer.redis, "xack") as ack:
            self.assertEqual(consumer._submit_batch([("1-0", {"task_id": "task-1"})]), 1)
            consumer._submit_batch([("2-0", {"task_id": "task-1"}), ("3-0", {"task_id": "task-2"})])
        self.assertEqual(calls, ["1-0", "3-0"])
        ack.assert_called_once_with(consumer.stream, consumer.group, "2-0")
        release.set()
        consumer.close()
        self.assertEqual(consumer._active_tasks, set())

    def test_consumer_worker_count_changes_while_running(self) -> None:
        consumer = self.consumer(worker_count=2)
        release = threading.Event()
        consumer._process_and_ack = lambda message_id, fields: release.wait(timeout=5)
        entries = [(f"{i}-0", {"task_id": f"task-{i}"}) for i in range(5)]
        self.assertEqual(consumer._submit_batch(entries), 2)
        consumer.worker_count = 1  # Lowered: running work continues, nothing new starts.
        self.assertEqual(consumer._available_slots(), 0)
        consumer.worker_count = 4  # Raised beyond the starting size: the pool grows with it.
        self.assertEqual(consumer._submit_batch(entries[2:]), 2)
        release.set()
        consumer.close()

    def status(self, task_id: str) -> dict:
        with connect(self.settings) as connection:
            return TaskStore(connection).get_dispatch(task_id)

    def test_priority_claim_updates_task_and_episode(self) -> None:
        low = self.create(priority=1)
        high = self.create(priority=10)
        with connect(self.settings) as connection:
            claimed = TaskStore(connection).claim_next_queued()
        self.assertEqual(claimed["task_id"], high["task_id"])
        self.assertEqual(self.status(high["task_id"])["status"], "ALLOCATING")
        self.assertEqual(self.status(high["task_id"])["episode_status"], "ALLOCATING")
        self.assertEqual(self.status(low["task_id"])["status"], "QUEUED")

    def test_runtime_backend_routes_to_matching_consumer(self) -> None:
        settings = self.settings.model_copy(update={"runtime_backend": "firecracker"})
        with connect(settings) as connection:
            created = TaskStore(connection).create_task(
                TaskCreateRequest(
                    task_type="shopping",
                    instruction="buy an item",
                    app_image="android-shop-v1",
                    policy_version="policy-v1",
                    max_steps=10,
                    runtime_backend="firecracker",
                ),
                uuid.uuid4().hex,
            )[0]
        group = f"group-{uuid.uuid4().hex}"
        scheduler = Scheduler(settings, self.redis, group=group)
        firecracker_stream = stream_for_backend("firecracker")
        self.redis.delete(firecracker_stream)
        scheduler.run_once()
        self.assertEqual(self.redis.xlen(firecracker_stream), 1)
        Consumer(
            settings,
            StubRuntime(),
            self.redis,
            consumer_name=f"consumer-{uuid.uuid4().hex}",
            group=group,
            claim_idle_ms=0,
        ).run_once()
        self.assertEqual(self.status(created["task_id"])["status"], "SUCCEEDED")
        with connect(settings) as connection:
            actual = connection.execute(
                "SELECT actual_runtime_backend FROM episodes WHERE episode_id = %s",
                (created["episode_id"],),
            ).fetchone()["actual_runtime_backend"]
        self.assertEqual(actual, "firecracker")
        self.redis.delete(firecracker_stream)

    def test_docker_scheduler_scopes_capacity_and_records_actual_backend(self) -> None:
        firecracker = self.create(priority=10)
        settings = self.settings.model_copy(update={"runtime_backend": "emulator"})
        with connect(settings) as connection:
            store = TaskStore(connection)
            store.claim_next_queued("firecracker")
            created = store.create_task(TaskCreateRequest(
                task_type="shopping", instruction="buy", app_image="android-shop-v1",
                policy_version="policy-v1", max_steps=2, runtime_backend="emulator",
            ), uuid.uuid4().hex)[0]
        stream = stream_for_backend("emulator")
        redis_client = self.redis
        redis_client.delete(stream)
        self.addCleanup(redis_client.delete, stream)
        scheduler = Scheduler(settings, redis_client, group=self.group, max_active=1)
        self.assertEqual(scheduler.run_once()["task_id"], created["task_id"])
        self.assertEqual(redis_client.xlen(stream), 1)
        runtime = StubRuntime()
        consumer = Consumer(settings, runtime, redis_client, group=self.group, model_service=FakeModelService())
        self.addCleanup(consumer.close)
        consumer.run_once()
        with connect(settings) as connection:
            task = TaskStore(connection).get_task(created["task_id"])
            self.assertEqual(task["status"], "SUCCEEDED")
            self.assertEqual(task["episode"]["actual_runtime_backend"], "emulator")
        self.assertEqual(self.status(firecracker["task_id"])["status"], "ALLOCATING")
        self.assertIsNone(scheduler.run_once())

    def test_scheduler_uses_live_backend_capacity(self) -> None:
        with connect(self.settings) as connection:
            connection.execute("TRUNCATE nodes")
            store = TaskStore(connection)
            for _ in range(2):
                store.create_task(TaskCreateRequest(
                    task_type="shopping", instruction="buy", app_image="android-shop-v1",
                    policy_version="policy-v1", max_steps=2, runtime_backend="emulator",
                ), uuid.uuid4().hex)
            ConsoleStore(connection).heartbeat_node("local-firecracker", NodeHeartbeat(
                role="microvm", capacity={"sandboxes": 4},
            ))
        scheduler = Scheduler(
            self.settings, self.redis, stream=self.stream, group=self.group,
            runtime_backends=("emulator",), use_node_capacity=True,
        )
        try:
            self.assertIsNone(scheduler.run_once())
            with connect(self.settings) as connection:
                ConsoleStore(connection).heartbeat_node("remote-docker", NodeHeartbeat(
                    role="docker", capacity={"sandboxes": 1},
                ))
                connection.execute("UPDATE nodes SET last_heartbeat_at = CURRENT_TIMESTAMP - INTERVAL '1 minute' WHERE node_id='remote-docker'")
            self.assertIsNone(scheduler.run_once())
            with connect(self.settings) as connection:
                ConsoleStore(connection).heartbeat_node("remote-docker", NodeHeartbeat(
                    role="docker", capacity={"sandboxes": 1},
                ))
            self.assertIsNotNone(scheduler.run_once())
            self.assertIsNone(scheduler.run_once())
            with connect(self.settings) as connection:
                ConsoleStore(connection).heartbeat_node("remote-docker", NodeHeartbeat(
                    role="docker", capacity={"sandboxes": 1, "max_sandboxes": 2},
                ))
                ConsoleStore(connection).set_node_limits("remote-docker", {"sandboxes": 2})
            self.assertIsNotNone(scheduler.run_once())  # The console limit, not the reported default, applies.
        finally:
            with connect(self.settings) as connection:
                connection.execute("TRUNCATE nodes")

    def test_scheduler_dispatches_a_batch_up_to_capacity_at_once(self) -> None:
        with connect(self.settings) as connection:
            connection.execute("TRUNCATE nodes")
            store = TaskStore(connection)
            for _ in range(5):
                store.create_task(TaskCreateRequest(
                    task_type="shopping", instruction="buy", app_image="android-shop-v1",
                    policy_version="policy-v1", max_steps=2,
                ), uuid.uuid4().hex)
            ConsoleStore(connection).heartbeat_node("local-firecracker", NodeHeartbeat(
                role="microvm", capacity={"sandboxes": 3},
            ))
        scheduler = Scheduler(self.settings, self.redis, stream=self.stream, group=self.group,
                              use_node_capacity=True)
        try:
            self.assertEqual(scheduler.run_until_idle(), 3)
            self.assertEqual(scheduler.run_until_idle(), 0)  # full: the rest stay QUEUED
            with connect(self.settings) as connection:
                self.assertEqual(TaskStore(connection).count_active("firecracker"), 3)
                self.assertEqual(connection.execute(
                    "SELECT count(*) AS n FROM tasks WHERE status = 'QUEUED'").fetchone()["n"], 2)
        finally:
            with connect(self.settings) as connection:
                connection.execute("TRUNCATE nodes")

    def test_capacity_is_scoped_to_the_exact_runtime_backend(self) -> None:
        with connect(self.settings) as connection:
            connection.execute("TRUNCATE nodes")
            store = TaskStore(connection)
            for _ in range(3):
                store.create_task(TaskCreateRequest(
                    task_type="shopping", instruction="buy", app_image="android-shop-v1",
                    policy_version="policy-v1", max_steps=2, runtime_backend="emulator",
                ), uuid.uuid4().hex)
            ConsoleStore(connection).heartbeat_node("osworld", NodeHeartbeat(
                role="docker", capacity={"sandboxes": 7}, resources={"runtime_backend": "osworld"},
            ))
            for index in (1, 2):
                ConsoleStore(connection).heartbeat_node(f"emulator-{index}", NodeHeartbeat(
                    role="docker", capacity={"sandboxes": 1},
                    resources={"runtime_backend": "emulator"},
                ))
        scheduler = Scheduler(self.settings, self.redis, stream=self.stream, group=self.group,
                              runtime_backends=("emulator",), use_node_capacity=True)
        try:
            self.assertEqual(scheduler.run_until_idle(), 2)
            with connect(self.settings) as connection:
                self.assertEqual(TaskStore(connection).count_active("emulator"), 2)
                self.assertEqual(connection.execute(
                    "SELECT count(*) AS n FROM tasks WHERE status = 'QUEUED'").fetchone()["n"], 1)
        finally:
            with connect(self.settings) as connection:
                connection.execute("TRUNCATE nodes")

    def test_offline_desktop_private_streams_limit_pending_and_lag(self):
        from alvarezgui.queue import osworld_node_stream
        from alvarezgui.node_agent.osworld_tasks import TASK_SETS
        offline = TASK_SETS['osworld-eval-verified']['tasks'][0]['app_image']
        remote = osworld_node_stream('offline-test')
        regular = stream_for_backend('osworld')
        self.redis.delete(remote, regular)
        self.addCleanup(self.redis.delete, remote, regular)
        scheduler = Scheduler(self.settings, self.redis, group=self.group,
                              runtime_backends=('osworld',), use_node_capacity=True)
        with connect(self.settings) as db:
            db.execute('TRUNCATE nodes')
            cs = ConsoleStore(db)
            for name, extra in [('offline-test', {'osworld_images': [offline]}), ('regular', {})]:
                cs.heartbeat_node(name, NodeHeartbeat(role='docker', capacity={'sandboxes': 1},
                                  resources={'runtime_backend': 'osworld', **extra}))
            ids = [TaskStore(db).create_task(TaskCreateRequest(task_type='osworld', app_image=image,
                   instruction='test', policy_version='test', max_steps=1, runtime_backend='osworld',
                   priority=priority), uuid.uuid4().hex)[0]['task_id']
                   for image, priority in [('osworld:online/task', 10), (offline, 5), (offline, 1)]]
        try:
            self.assertEqual(scheduler.run_once()['task_id'], ids[1])
            self.assertEqual(self.redis.xlen(remote), 1)
            self.assertEqual(scheduler.run_once()['task_id'], ids[0])
            self.assertEqual(self.redis.xlen(regular), 1)
            self.redis.xreadgroup(self.group, 'offline-test', {remote: '>'}, count=1)
            with connect(self.settings) as db:
                TaskStore(db).cancel_task(ids[1], 'still pending in Redis')
            self.assertIsNone(scheduler.run_once())
            self.redis.xack(remote, self.group, self.redis.xrange(remote)[0][0])
            self.assertEqual(scheduler.run_once()['task_id'], ids[2])
        finally:
            with connect(self.settings) as db:
                db.execute('TRUNCATE nodes')

    def test_v21_paired_admission_and_retries_stay_on_private_streams(self):
        from alvarezgui.console_store import EvaluationNotReadyError, EvaluationRequest
        from alvarezgui.node_agent import osworld_v2_tasks as v21
        from alvarezgui.queue import osworld_node_stream
        from alvarezgui.registry import ModelVersionRequest, RegistryStore

        key = uuid.uuid4().hex
        versions = [f'fixture-{key}-{i}' for i in range(2)]
        request = EvaluationRequest(model_versions=versions, tasks=v21.TASK_SET['tasks'],
                                    output_format='desktop-tool-v7', seed=1000000)
        public = stream_for_backend('osworld')
        streams = {lane: osworld_node_stream(f'{key}-{lane}') for lane in v21.LANES}
        self.addCleanup(self.redis.delete, *streams.values())
        public_length = self.redis.xlen(public)

        def cleanup():
            with connect(self.settings) as db:
                db.execute('DELETE FROM tasks WHERE policy_version = ANY(%s)', (versions,))
                db.execute('DELETE FROM evaluations WHERE idempotency_key = %s', (key,))
                db.execute('DELETE FROM model_versions WHERE version = ANY(%s)', (versions,))
                db.execute('DELETE FROM nodes WHERE node_id LIKE %s', (key + '-%',))

        self.addCleanup(cleanup)

        def beat(lane, capacity, images=None):
            resources = {'runtime_backend': 'osworld'}
            if lane in v21.LANES:
                resources.update(osworld_release=v21.COMMIT, osworld_v21_lane=lane,
                                 osworld_images=sorted(v21.LANES[lane] if images is None else images))
            with connect(self.settings) as db:
                ConsoleStore(db).heartbeat_node(f'{key}-{lane}', NodeHeartbeat(
                    role='docker', capacity={'sandboxes': capacity}, resources=resources))

        with connect(self.settings) as db:
            db.execute('TRUNCATE nodes')
            for version in versions:
                RegistryStore(db).register_model(ModelVersionRequest(version=version, base_model='fixture', status='READY'))
        beat('legacy', 4)
        beat('offline', 1)
        beat('online', 1, v21.ONLINE - {v21.PREFIX + '011', v21.PREFIX + '075'})
        with connect(self.settings) as db:
            with self.assertRaisesRegex(EvaluationNotReadyError, '2 题'):
                ConsoleStore(db).create_evaluation(request, key)
            self.assertEqual(db.execute('SELECT count(*) AS n FROM tasks').fetchone()['n'], 0)
        beat('online', 1)
        scheduler = Scheduler(self.settings, self.redis, group=self.group,
                              runtime_backends=('osworld',), use_node_capacity=True)
        with connect(self.settings) as db:
            store = ConsoleStore(db)
            evaluation, created = store.create_evaluation(request, key)
            self.assertTrue(created)
            self.assertFalse(store.create_evaluation(request, key)[1])
            eid = evaluation['eval_id']
            slots = db.execute('SELECT policy_version, app_image, max_steps, seed FROM tasks WHERE eval_id = %s',
                               (eid,)).fetchall()
            self.assertCountEqual([(r['policy_version'], r['app_image'], r['max_steps'], r['seed']) for r in slots],
                                  [(v, image, 200, 1000000) for v in versions for image in v21.IMAGES])
        self.assertIsNone(scheduler.run_once())  # no model endpoint yet
        with connect(self.settings) as db:
            ConsoleStore(db).set_version_endpoint(eid, versions[0], 'http://127.0.0.1:1', 'fixture-only')
        # Narrow advertised coverage after admission. A legacy node cannot fill the gaps.
        beat('offline', 1, [v21.PREFIX + '076'])
        beat('online', 0)
        initial = scheduler.run_once()
        self.assertIsNone(scheduler.run_once())
        self.assertEqual(self.redis.xlen(streams['online']), 0)
        with connect(self.settings) as db:
            context = TaskStore(db).get_execution_context(initial['task_id'], initial['episode_id'])
            self.assertEqual(context['app_image'], v21.PREFIX + '076')
            self.assertTrue(TaskStore(db).mark_failed_allocation(initial['task_id'], initial['episode_id'], 'fixture'))
            self.assertEqual(len(ConsoleStore(db).retry_errored_trials(eid)), 1)
            self.assertFalse(ConsoleStore(db).retry_errored_trials(eid))
        beat('offline', 0)
        beat('online', 1, [v21.PREFIX + '009'])
        online = scheduler.run_once()
        self.assertIsNone(scheduler.run_once())
        with connect(self.settings) as db:
            self.assertEqual(TaskStore(db).get_dispatch(online['task_id'])['app_image'], v21.PREFIX + '009')
        beat('offline', 2, [v21.PREFIX + '076'])
        retry = scheduler.run_once()
        self.assertNotEqual(retry['task_id'], initial['task_id'])
        with connect(self.settings) as db:
            retried = TaskStore(db).get_execution_context(retry['task_id'], retry['episode_id'])
            for field in ('app_image', 'policy_version', 'max_steps', 'seed', 'output_format'):
                self.assertEqual(retried[field], context[field])
            result = ConsoleStore(db).get_evaluation(eid)
            self.assertEqual(len(result['trials']), 216)
            self.assertTrue(all(s['mean_score'] is None and s['graded'] == 0 for s in result['summary']))
        self.assertEqual(self.redis.xlen(public), public_length)
        for lane, expected in [('offline', [initial, retry]), ('online', [online])]:
            self.assertEqual([fields[TASK_ID_FIELD] for _, fields in self.redis.xrange(streams[lane])],
                             [d['task_id'] for d in expected])

    def test_expired_non_v21_lease_still_requeues_same_episode(self):
        task = self.create()['task_id']
        with connect(self.settings) as db:
            store = TaskStore(db)
            episode = store.claim_next_queued('firecracker')['episode_id']
            self.assertTrue(store.mark_running_env(task, episode, 'sandbox'))
            store.create_lease(task, episode, 'sandbox', 'test', timedelta(seconds=-1))
            self.assertEqual(store.requeue_expired_leases(), 1)
            self.assertEqual(store.claim_next_queued('firecracker')['episode_id'], episode)

    def test_v21_expired_lease_preserves_attempt_but_restarts_from_step_zero(self):
        from alvarezgui.console_store import EvaluationRequest
        from alvarezgui.node_agent import osworld_v2_tasks as v21
        from alvarezgui.registry import ModelVersionRequest, RegistryStore

        key = uuid.uuid4().hex
        image = v21.PREFIX + '076'
        with connect(self.settings) as db:
            # Roll back the entire scenario, including the heartbeat and registry row.
            with db.transaction(force_rollback=True):
                store, console = TaskStore(db), ConsoleStore(db)
                RegistryStore(db).register_model(ModelVersionRequest(version=key, base_model='fixture', status='READY'))
                console.heartbeat_node(key, NodeHeartbeat(role='docker', capacity={'sandboxes': 1}, resources={
                    'runtime_backend': 'osworld', 'osworld_release': v21.COMMIT,
                    'osworld_v21_lane': 'offline', 'osworld_images': [image]}))
                req = EvaluationRequest(model_versions=[key], tasks=[dict(task_type='osworld', app_image=image)],
                                        seed=1000000, output_format='desktop-tool-v7')
                eid = console.create_evaluation(req, key)[0]['eval_id']
                console.set_version_endpoint(eid, key, 'http://127.0.0.1:1', 'fixture-only')
                first = store.claim_next_queued('osworld', allowed_images=[image])
                task, episode = first['task_id'], first['episode_id']
                self.assertTrue(store.mark_running_env(task, episode, 'sandbox', 'osworld'))
                lease = store.create_lease(task, episode, 'sandbox', key, timedelta(minutes=2))['lease_id']
                self.assertTrue(store.record_step(task, episode, 0, {'image_uri': 'memory://prior'},
                                {'type': 'wait', 'duration_ms': 1000}, {'total': 0}, False, lease,
                                {'output_format': 'desktop-tool-v7', 'memory_after': {'progress': 'prior'}}))
                self.assertTrue(store.mark_waiting_model(task, episode, lease))
                db.execute("UPDATE sandbox_leases SET expires_at = now() - interval '1 second' WHERE lease_id = %s",
                           (lease,))
                self.assertEqual(store.requeue_expired_leases(), 1)
                self.assertEqual(store.requeue_expired_leases(), 0)
                self.assertIsNone(store.claim_next_queued('osworld', allowed_images=[image]))
                self.assertEqual(store.get_dispatch(task, episode)['status'], 'FAILED')
                self.assertEqual(store.get_execution_context(task, episode)['memory'], {'progress': 'prior'})
                trial, = console.get_evaluation(eid)['trials']
                self.assertEqual(trial['outcome'], 'error')
                self.assertFalse(trial['graded'])
                self.assertEqual(len(console.retry_errored_trials(eid)), 1)
                retry = store.claim_next_queued('osworld', allowed_images=[image])
                self.assertNotEqual(retry['episode_id'], episode)
                ctx = store.get_execution_context(retry['task_id'], retry['episode_id'])
                self.assertEqual((ctx['current_step'], ctx['memory'], ctx['seed'], ctx['max_steps']),
                                 (0, None, 1000000, 200))
                self.assertEqual(store.recent_actions(retry['episode_id'], 16), [])

    def test_strict_osworld_partition_survives_capacity_loss_and_requeue(self):
        from alvarezgui.node_agent.osworld_tasks import TASK_SETS
        from alvarezgui.queue import osworld_node_stream

        offline, online = [t['app_image'] for t in TASK_SETS['osworld-eval-verified']['tasks'][:2]]
        regular = stream_for_backend('osworld')
        private = osworld_node_stream('offline-test')
        self.redis.delete(regular, private)
        self.addCleanup(self.redis.delete, regular, private)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'tasks.json'
            path.write_text(json.dumps({offline: []}))
            settings = self.settings.model_copy(update={'osworld_strict_offline_index': path})
            scheduler = Scheduler(settings, self.redis, group=self.group,
                                  runtime_backends=('osworld',), use_node_capacity=True)

        def clear_nodes():
            with connect(self.settings) as db:
                db.execute('TRUNCATE nodes')

        clear_nodes()
        self.addCleanup(clear_nodes)

        def heartbeat(name, slots, **extra):
            with connect(self.settings) as db:
                ConsoleStore(db).heartbeat_node(name, NodeHeartbeat(
                    role='docker', capacity={'sandboxes': slots}, resources={'runtime_backend': 'osworld', **extra},
                ))

        def enqueue(image, priority):
            with connect(self.settings) as db:
                return TaskStore(db).create_task(TaskCreateRequest(
                    task_type='osworld', app_image=image, instruction='test', policy_version='test', max_steps=1,
                    runtime_backend='osworld', priority=priority,
                ), uuid.uuid4().hex)[0]['task_id']

        # Even when no private node is registered, 215 skips higher-priority offline tasks.
        heartbeat('regular', 4)
        first = enqueue(offline, 10)
        second = enqueue(offline, 9)
        other = enqueue(online, 1)
        self.assertEqual(scheduler.run_once()['task_id'], other)
        self.assertIsNone(scheduler.run_once())
        self.assertEqual(self.redis.xlen(regular), 1)
        heartbeat('offline-test', 1, osworld_images=[offline])
        self.assertEqual(scheduler.run_once()['task_id'], first)
        self.assertIsNone(scheduler.run_once())  # private lag full, regular still available
        self.redis.xreadgroup(self.group, 'offline-test', {private: '>'}, count=1)
        self.assertIsNone(scheduler.run_once())  # private pending full
        self.redis.xack(private, self.group, self.redis.xrange(private)[0][0])
        with connect(self.settings) as db:
            db.execute("UPDATE tasks SET updated_at = now() - interval '1 hour' WHERE task_id = %s", (first,))
        heartbeat('offline-test', 0, osworld_images=[offline])
        self.assertIsNone(scheduler.run_once())
        with connect(self.settings) as db:
            self.assertEqual(db.execute("SELECT count(*) AS n FROM tasks WHERE task_id IN (%s, %s) "
                                        "AND status = 'QUEUED'", (first, second)).fetchone()['n'], 2)
        heartbeat('offline-test', 2, osworld_images=[offline, online])
        self.assertEqual(scheduler.run_until_idle(), 2)
        self.assertEqual(self.redis.xlen(private), 3)
        self.assertEqual(self.redis.xlen(regular), 1)
        # A newer worker advertising extra images must not absorb online tasks either.
        heartbeat('offline-test', 4, osworld_images=[offline, online])
        next_online = enqueue(online, 1)
        self.assertEqual(scheduler.run_once()['task_id'], next_online)
        self.assertEqual(self.redis.xlen(regular), 2)
        heartbeat('regular', 0)
        enqueue(online, 1)
        self.assertIsNone(scheduler.run_once())
        self.assertEqual(self.redis.xlen(private), 3)

    def test_strict_osworld_rejects_invalid_index_or_single_stream(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'tasks.json'
            settings = self.settings.model_copy(update={'osworld_strict_offline_index': path})
            for invalid in ({}, [], {'osworld:unknown/id': []}):
                path.write_text(json.dumps(invalid))
                with self.assertRaisesRegex(ValueError, 'offline index'):
                    Scheduler(settings, self.redis, runtime_backends=('osworld',), use_node_capacity=True)
            with self.assertRaisesRegex(ValueError, 'node capacity'):
                Scheduler(settings, self.redis, runtime_backends=('osworld',), stream=self.stream)

    def test_control_plane_scheduler_dispatches_each_backend_stream(self) -> None:
        firecracker = self.create()
        with connect(self.settings) as connection:
            docker = TaskStore(connection).create_task(
                TaskCreateRequest(
                    task_type="shopping",
                    instruction="buy",
                    app_image="android-shop-v1",
                    policy_version="policy-v1",
                    max_steps=2,
                    runtime_backend="emulator",
                ),
                uuid.uuid4().hex,
            )[0]
        group = f"group-{uuid.uuid4().hex}"
        firecracker_stream = stream_for_backend("firecracker")
        docker_stream = stream_for_backend("emulator")
        self.redis.delete(firecracker_stream, docker_stream)
        self.addCleanup(self.redis.delete, firecracker_stream, docker_stream)
        scheduler = Scheduler(
            self.settings,
            self.redis,
            group=group,
            runtime_backends=("firecracker", "emulator"),
        )

        self.assertEqual(scheduler.run_once()["task_id"], firecracker["task_id"])
        self.assertEqual(scheduler.run_once()["task_id"], docker["task_id"])
        self.assertEqual(self.redis.xlen(firecracker_stream), 1)
        self.assertEqual(self.redis.xlen(docker_stream), 1)

    def test_wrong_backend_consumer_does_not_create_sandbox(self) -> None:
        created = self.create()
        self.scheduler().run_once()
        runtime = Mock()
        consumer = Consumer(self.settings.model_copy(update={"runtime_backend": "emulator"}),
                            runtime, self.redis, stream=self.stream, group=self.group)
        self.addCleanup(consumer.close)
        consumer.run_once()
        runtime.create.assert_not_called()
        self.assertEqual(self.status(created["task_id"])["status"], "FAILED")

    def test_scheduler_publishes_ids_and_consumer_completes_episode(self) -> None:
        created = self.create()
        self.scheduler().run_once()
        entries = self.redis.xrange(self.stream)
        self.assertEqual(len(entries), 1)
        fields = entries[0][1]
        self.assertEqual(fields[TASK_ID_FIELD], created["task_id"])
        self.assertEqual(fields[EPISODE_ID_FIELD], created["episode_id"])

        runtime = StubRuntime()
        self.consumer(runtime).run_once()
        dispatch = self.status(created["task_id"])
        self.assertEqual(dispatch["status"], "SUCCEEDED")
        self.assertEqual(dispatch["episode_status"], "SUCCEEDED")
        self.assertIsNone(dispatch["sandbox_id"])
        self.assertEqual(runtime.health(f"sandbox_{created['task_id']}").state, SandboxState.STOPPED)
        with connect(self.settings) as connection:
            step = connection.execute(
                "SELECT step_id, observation, action, reward, done FROM steps WHERE episode_id = %s",
                (created["episode_id"],),
            ).fetchone()
        self.assertEqual(step["step_id"], 0)
        self.assertEqual(step["action"], {"type": "terminate", "reason": "fixed_policy"})
        self.assertEqual(step["reward"]["success"], True)
        self.assertTrue(step["done"])

    def test_memory_commits_per_episode_and_never_reaches_the_device(self):
        from alvarezgui import working_memory as wm
        from alvarezgui.model import InferenceResponse
        requests = []
        def infer(request):
            requests.append(request)
            if request.history:
                action = dict(type='terminate', reason='done', thought='Done.', memory_update={})
            else:
                action = dict(type='back', thought='Back.', memory_update={'set': {'count': '1'}})
            return InferenceResponse(request_id=request.request_id, model_version=request.model_version,
                                     raw_output=json.dumps(action), action=action, output_format=wm.FORMAT, latency_ms=1)
        class Device(StubRuntime):
            def execute(inner, sandbox_id, action):
                self.assertNotIn('memory_update', action)
                if action['type'] == 'back':
                    return {'done': False, 'reward': {'total': 0, 'success': False}}
                return super().execute(sandbox_id, action)
        worker = self.consumer(Device(), Mock(infer=infer))
        self.addCleanup(worker.close)
        for _ in range(2):
            created = self.create()
            self.scheduler().run_once()
            worker.run_once()
            self.assertEqual(self.status(created['task_id'])['status'], 'SUCCEEDED')
        self.assertEqual([r.memory for r in requests], [{}, {'count': '1'}, {}, {'count': '1'}])
        self.assertNotIn('memory_update', requests[1].history[0])

    def test_model_wait_snapshot_restore_completes_episode(self) -> None:
        created = self.create()
        self.scheduler().run_once()
        runtime = StubRuntime()
        self.consumer(runtime, FakeModelService(), "snapshot_stop").run_once()
        dispatch = self.status(created["task_id"])
        self.assertEqual(dispatch["status"], "SUCCEEDED")
        with connect(self.settings) as connection:
            step = connection.execute(
                "SELECT action FROM steps WHERE episode_id = %s",
                (created["episode_id"],),
            ).fetchone()
        self.assertEqual(step["action"]["reason"], "fake_model")
        self.assertEqual(runtime.health(f"sandbox_{created['task_id']}").state, SandboxState.STOPPED)

    def test_terminal_false_reward_marks_episode_failed(self) -> None:
        created = self.create()
        self.scheduler().run_once()

        class UnsuccessfulTerminateRuntime(StubRuntime):
            def execute(inner_self, sandbox_id: str, action: dict) -> dict:
                return {
                    "done": True,
                    "reward": {
                        "total": 0.0,
                        "progress": 0.0,
                        "success": False,
                        "invalid_action": False,
                        "safety_penalty": 0.0,
                        "reward_version": "android-task-v1",
                    },
                }

        runtime = UnsuccessfulTerminateRuntime()
        self.consumer(runtime).run_once()

        self.assertEqual(self.status(created["task_id"])["status"], "FAILED")
        with connect(self.settings) as connection:
            step = connection.execute(
                "SELECT done, reward FROM steps WHERE episode_id = %s",
                (created["episode_id"],),
            ).fetchone()
        self.assertTrue(step["done"])
        self.assertFalse(step["reward"]["success"])

    def test_duplicate_delivery_is_idempotent(self) -> None:
        created = self.create()
        self.scheduler().run_once()
        runtime = StubRuntime()
        consumer = self.consumer(runtime)
        consumer.run_once()
        self.redis.xadd(
            self.stream,
            {TASK_ID_FIELD: created["task_id"], EPISODE_ID_FIELD: created["episode_id"]},
        )
        consumer.run_once()
        self.assertEqual(self.status(created["task_id"])["status"], "SUCCEEDED")
        self.assertEqual(runtime.health(f"sandbox_{created['task_id']}").state, SandboxState.STOPPED)
        with connect(self.settings) as connection:
            self.assertEqual(
                connection.execute(
                    "SELECT count(*) AS count FROM steps WHERE episode_id = %s",
                    (created["episode_id"],),
                ).fetchone()["count"],
                1,
            )

    def test_cancel_before_consuming_does_not_allocate(self) -> None:
        created = self.create()
        self.scheduler().run_once()
        with connect(self.settings) as connection:
            TaskStore(connection).cancel_task(created["task_id"], "user_requested")
        runtime = StubRuntime()
        self.consumer(runtime).run_once()
        self.assertEqual(self.status(created["task_id"])["status"], "CANCELED")
        with self.assertRaises(SandboxNotFoundError):
            runtime.health(f"sandbox_{created['task_id']}")

    def test_runtime_allocation_failure_marks_both_failed(self) -> None:
        created = self.create()
        self.scheduler().run_once()

        class FailingRuntime(StubRuntime):
            def create(inner_self, sandbox_id: str):
                raise RuntimeError("runtime unavailable")

        self.consumer(FailingRuntime()).run_once()
        dispatch = self.status(created["task_id"])
        self.assertEqual(dispatch["status"], "FAILED")
        self.assertEqual(dispatch["episode_status"], "FAILED")
        with connect(self.settings) as connection:
            result = connection.execute(
                "SELECT result FROM episodes WHERE episode_id = %s",
                (created["episode_id"],),
            ).fetchone()["result"]
        self.assertEqual(result, {"error": "runtime unavailable"})

    def test_episode_failure_is_recorded_even_when_cleanup_fails(self) -> None:
        # The VM died mid-episode and destroy() then failed too ("sandbox has no network"): the task must
        # still end FAILED with the real error now, not sit on its lease and come back as "unhealthy".
        created = self.create()
        self.scheduler().run_once()

        class DyingRuntime(StubRuntime):
            def observe(inner_self, sandbox_id: str):
                raise RuntimeOperationError("firecracker API request failed: /vm")

            def destroy(inner_self, sandbox_id: str):
                raise RuntimeOperationError(f"sandbox has no network: {sandbox_id}")

        self.consumer(DyingRuntime()).run_once()
        dispatch = self.status(created["task_id"])
        self.assertEqual((dispatch["status"], dispatch["episode_status"]), ("FAILED", "FAILED"))
        with connect(self.settings) as connection:
            result = connection.execute(
                "SELECT result FROM episodes WHERE episode_id = %s", (created["episode_id"],)
            ).fetchone()["result"]
        self.assertEqual(result, {"error": "firecracker API request failed: /vm"})

    def test_cancel_after_create_cleans_sandbox(self) -> None:
        created = self.create()
        self.scheduler().run_once()

        class CancelOnCreate(StubRuntime):
            def create(inner_self, sandbox_id: str):
                result = super().create(sandbox_id)
                with connect(self.settings) as connection:
                    TaskStore(connection).cancel_task(created["task_id"], "race")
                return result

        runtime = CancelOnCreate()
        self.consumer(runtime).run_once()
        dispatch = self.status(created["task_id"])
        self.assertEqual(dispatch["status"], "CANCELED")
        self.assertIsNone(dispatch["sandbox_id"])
        self.assertEqual(runtime.health(f"sandbox_{created['task_id']}").state, SandboxState.STOPPED)

    def test_cleanup_after_running_env_cancel_clears_reference(self) -> None:
        created = self.create()
        runtime = StubRuntime()
        sandbox_id = f"sandbox_{created['task_id']}"
        runtime.create(sandbox_id)
        with connect(self.settings) as connection:
            connection.execute(
                """
                UPDATE tasks SET status = 'RUNNING_ENV', sandbox_id = %s
                WHERE task_id = %s
                """,
                (sandbox_id, created["task_id"]),
            )
            connection.execute(
                "UPDATE episodes SET status = 'RUNNING_ENV' WHERE episode_id = %s",
                (created["episode_id"],),
            )
            TaskStore(connection).cancel_task(created["task_id"], "user_requested")
        self.consumer(runtime).cleanup_canceled()
        dispatch = self.status(created["task_id"])
        self.assertIsNone(dispatch["sandbox_id"])
        self.assertEqual(runtime.health(sandbox_id).state, SandboxState.STOPPED)

    def test_cleanup_does_not_claim_another_backend_sandbox(self) -> None:
        with connect(self.settings) as connection:
            created = TaskStore(connection).create_task(
                TaskCreateRequest(
                    task_type="shopping",
                    instruction="buy an item",
                    app_image="android-shop-v1",
                    policy_version="policy-v1",
                    max_steps=10,
                    runtime_backend="firecracker",
                ),
                uuid.uuid4().hex,
            )[0]
            connection.execute(
                """
                UPDATE tasks SET status = 'CANCELED', sandbox_id = %s, runtime_backend = 'fake'
                WHERE task_id = %s
                """,
                (f"sandbox_{created['task_id']}", created["task_id"]),
            )
        runtime = StubRuntime()
        runtime.create(f"sandbox_{created['task_id']}")
        self.consumer(runtime).cleanup_canceled()
        dispatch = self.status(created["task_id"])
        self.assertEqual(dispatch["sandbox_id"], f"sandbox_{created['task_id']}")
        self.assertEqual(runtime.health(dispatch["sandbox_id"]).state, SandboxState.READY)

    def test_publish_failure_leaves_allocating_then_recovers(self) -> None:
        created = self.create()
        failing = Mock(wraps=self.redis)
        failing.xadd.side_effect = RuntimeError("redis unavailable")
        with self.assertRaisesRegex(RuntimeError, "redis unavailable"):
            self.scheduler(failing).run_once()
        self.assertEqual(self.status(created["task_id"])["status"], "ALLOCATING")

        with connect(self.settings) as connection:
            connection.execute(
                "UPDATE tasks SET updated_at = CURRENT_TIMESTAMP - INTERVAL '10 minutes' WHERE task_id = %s",
                (created["task_id"],),
            )
        self.scheduler().run_once()
        self.assertEqual(self.status(created["task_id"])["status"], "ALLOCATING")

    def test_task_retried_after_its_sandbox_was_destroyed_gets_a_new_one(self) -> None:
        # A requeued task reuses sandbox_<task_id>; the first attempt destroyed it (STOPPED), which used to
        # fail the retry with "sandbox is unhealthy" before it ran a single step.
        created = self.create()
        self.scheduler().run_once()
        runtime = StubRuntime()
        sandbox_id = f"sandbox_{created['task_id']}"
        runtime.create(sandbox_id)
        runtime.destroy(sandbox_id)
        self.consumer(runtime).run_once()
        with connect(self.settings) as connection:
            result = connection.execute("SELECT result FROM episodes WHERE episode_id = %s",
                                        (created["episode_id"],)).fetchone()["result"]
        self.assertNotIn("unhealthy", str(result))
        self.assertNotEqual(self.status(created["task_id"])["status"], "FAILED")

    def test_consumer_keeps_its_allocating_tasks_from_going_stale(self) -> None:
        # Serialized AndroidWorld setup can hold a task in ALLOCATING past the 5-minute stale threshold;
        # the consumer refreshes it so the scheduler does not dispatch it a second time.
        created = self.create()
        self.scheduler().run_once()
        with connect(self.settings) as connection:
            connection.execute(
                "UPDATE tasks SET updated_at = CURRENT_TIMESTAMP - INTERVAL '10 minutes' WHERE task_id = %s",
                (created["task_id"],),
            )
        consumer = self.consumer(worker_count=4)
        consumer._active_tasks.add(created["task_id"])
        consumer._touch_allocating()
        with connect(self.settings) as connection:
            self.assertEqual(TaskStore(connection).requeue_stale_allocating(), 0)
        self.assertEqual(self.status(created["task_id"])["status"], "ALLOCATING")

    def test_recent_actions_carry_what_each_step_did(self) -> None:
        created = self.create()
        apps = ["com.x", "com.x", "com.y"]
        with connect(self.settings) as connection:
            for step, app in enumerate(apps):
                connection.execute(
                    "INSERT INTO steps (episode_id, step_id, observation, action, reward, done) "
                    "VALUES (%s, %s, %s, %s, '{}', false)",
                    (created["episode_id"], step,
                     json.dumps({"foreground_package": app}),
                     json.dumps({"type": "tap", "x": step, "y": 0, "thought": f"t{step}"})))
            history = TaskStore(connection).recent_actions(created["episode_id"], 8)
        self.assertEqual([a.get("foreground") for a in history], ["com.x", "com.y", None])
        self.assertEqual(format_history_action(history[0], history_outcomes=True),
                         't0 {"type":"tap","x":0,"y":0} -> com.x')
        self.assertEqual(format_history_action(history[0]), 't0 {"type":"tap","x":0,"y":0}')
        # The newest step has no successor yet, so it carries no outcome and renders as it always did.
        self.assertEqual(format_history_action(history[-1]), 't2 {"type":"tap","x":2,"y":0}')

    def test_recent_actions_are_the_episode_history_oldest_first(self) -> None:
        created = self.create()
        with connect(self.settings) as connection:
            for step, action in enumerate([{"type": "tap", "x": step, "y": 0} for step in range(5)]):
                connection.execute(
                    "INSERT INTO steps (episode_id, step_id, observation, action, reward, done) "
                    "VALUES (%s, %s, '{}', %s, '{}', false)",
                    (created["episode_id"], step, json.dumps(action)))
            store = TaskStore(connection)
            self.assertEqual([a["x"] for a in store.recent_actions(created["episode_id"], 3)], [2, 3, 4])
            self.assertEqual(store.recent_actions("episode_none", 3), [])

    def test_old_message_for_canceled_task_is_acknowledged(self) -> None:
        created = self.create()
        self.scheduler().run_once()
        with connect(self.settings) as connection:
            TaskStore(connection).cancel_task(created["task_id"], "user_requested")
        consumer = self.consumer(StubRuntime())
        self.assertEqual(consumer.run_once(), 1)
        self.assertEqual(self.redis.xpending(self.stream, self.group)["pending"], 0)


if __name__ == "__main__":
    unittest.main()
