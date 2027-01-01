from __future__ import annotations

import base64
import json
import logging
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import url2pathname

import redis

from alvarezgui import transition as tr, native_tools as nt, working_memory as wm
from alvarezgui.action import validate_action
from alvarezgui.artifacts import get as get_artifact, local_file, put_png, remove_local_screenshot
from alvarezgui.config import MAX_SANDBOXES, Settings
from alvarezgui.db import connect
from alvarezgui.model import InferenceRequest, InvalidActionOutputError, ModelService, ModelUnavailableError
from alvarezgui.model_http import HttpModelService
from alvarezgui.policy_output import MAX_HISTORY, FORMAT_ACTION_SPACES, action_space_for
from alvarezgui.node_agent.factory import runtime_from_settings
from alvarezgui.node_agent.osworld import OsworldRuntime
from alvarezgui.node_agent.osworld_v2 import OsworldV21Runtime
from alvarezgui.node_agent.runtime import (
    InvalidStateError,
    Runtime,
    RuntimeOperationError,
    SandboxNotFoundError,
    SandboxState,
    SnapshotNotFoundError,
)
from alvarezgui.queue import (
    EPISODE_ID_FIELD,
    LIFECYCLE_CONSUMER_GROUP,
    TASK_CONSUMER_GROUP,
    TASK_ID_FIELD,
    client,
    ensure_group,
    lifecycle_stream_for_node,
    stream_for_backend,
)
from alvarezgui.task_store import AW_HOME_GROUP, TaskStore


log = logging.getLogger("alvarezgui.consumer")
# Under the scheduler's 5-minute stale-ALLOCATING threshold.
ALLOCATING_TOUCH_SECONDS = 60


def home_open_app(context: dict[str, Any]) -> bool:
    return (context.get('task_type') == 'android_world' and context.get('group_id') == AW_HOME_GROUP
            and bool(context.get('eval_id')) and not context.get('run_id'))


# Replacement after endpoint withdrawal took 37 min on eval_deb48a90 (12-19).
H800_MODEL_WAIT_SECONDS = 2700
H800_MODEL_POLL_SECONDS = 10


class Consumer:
    def __init__(
        self,
        settings: Settings | None = None,
        runtime: Runtime | None = None,
        redis_client: redis.Redis | None = None,
        *,
        consumer_name: str | None = None,
        stream: str | None = None,
        group: str = TASK_CONSUMER_GROUP,
        claim_idle_ms: int = 30_000,
        batch_size: int = 10,
        worker_count: int = 1,
        node_id: str | None = None,
        lease_ttl: timedelta = timedelta(minutes=2),
        model_service: ModelService | None = None,
        wait_mode: str = "pause",
    ) -> None:
        self.settings = settings or Settings()
        self.runtime = runtime or runtime_from_settings(self.settings)
        self.redis = redis_client or client(self.settings)
        self.consumer_name = consumer_name or f"consumer-{os.getpid()}"
        self.runtime_backend = self.settings.runtime_backend
        self.stream = stream or stream_for_backend(self.runtime_backend)
        self.group = group
        self.claim_idle_ms = claim_idle_ms
        self.batch_size = batch_size
        if worker_count < 1:
            raise ValueError("worker_count must be positive")
        # Assignable while running: the node heartbeat applies the console's sandbox limit here.
        self.worker_count = worker_count
        self._executor = ThreadPoolExecutor(
            max_workers=max(worker_count, MAX_SANDBOXES),  # Threads start lazily, up to worker_count busy.
            thread_name_prefix=f"{self.runtime_backend}-worker",
        )
        # Bound short-lived task DB connections independently of sandbox fan-out.
        # Four hosts x two Android workers must leave slots for leases and the API.
        self._store_slots = threading.BoundedSemaphore(8)
        self._in_flight: set[Future[object]] = set()
        # Message ids a worker thread is processing. A message is acked only when its episode ends, so
        # XAUTOCLAIM hands it back to this consumer every claim_idle_ms; a second thread would then
        # initialize the same sandbox_<task_id> again and, losing mark_running_env, destroy it under the
        # first thread (AndroidWorld allocation alone often passes 30 s).
        self._active_ids: set[str] = set()
        # Task ids being run here. AndroidWorld setup is serialized, so with ~30 trials a task can stay
        # ALLOCATING past the scheduler's 5-minute stale threshold and be dispatched again under a new
        # message id; a second run would share sandbox_<task_id> and destroy it from under the first.
        self._active_tasks: set[str] = set()
        self._in_flight_lock = threading.Lock()
        self._last_touch = 0.0
        self.node_id = node_id if node_id is not None else self.settings.node_id
        self.lease_ttl = lease_ttl
        self.model_service = model_service  # Tests inject one; production uses each task's H800 endpoint.
        if wait_mode not in {"pause", "snapshot_stop"}:
            raise ValueError("wait_mode must be pause or snapshot_stop")
        if wait_mode == "snapshot_stop" and not self.runtime.capabilities().snapshot:
            raise ValueError(f"runtime backend {self.runtime_backend} does not support snapshot_stop")
        self.wait_mode = wait_mode

    def run_once(self) -> int:
        ensure_group(self.redis, self.stream, self.group)
        self.cleanup_canceled()
        self._touch_allocating()
        processed = 0
        available = self._available_slots()
        if available:
            _, claimed = self.redis.xautoclaim(
                self.stream,
                self.group,
                self.consumer_name,
                self.claim_idle_ms,
                start_id="0-0",
                count=min(self.batch_size, available),
            )[:2]
            with self._in_flight_lock:
                claimed = [entry for entry in claimed if entry[0] not in self._active_ids]
            processed += self._submit_batch(claimed)
            available -= len(claimed)
        if available:
            messages = self.redis.xreadgroup(
                self.group,
                self.consumer_name,
                {self.stream: ">"},
                count=min(self.batch_size, available),
                block=1,
            )
            for _, entries in messages:
                processed += self._submit_batch(entries[:available])
                available -= min(len(entries), available)
        self.cleanup_canceled()
        return processed

    def _touch_allocating(self) -> None:
        # AndroidWorld setup is serialized, so a task can wait in ALLOCATING past the scheduler's stale
        # threshold; refresh what this consumer still holds so it is not requeued and run twice.
        now = time.monotonic()
        if now - self._last_touch < ALLOCATING_TOUCH_SECONDS:
            return
        self._last_touch = now
        with self._in_flight_lock:
            task_ids = list(self._active_tasks)
        try:
            self._store_call("touch_allocating", task_ids)
        except Exception:
            log.warning("refreshing allocating tasks failed", exc_info=True)

    def _available_slots(self) -> int:
        with self._in_flight_lock:
            self._in_flight.difference_update(
                [future for future in self._in_flight if future.done()]
            )
            # A lowered limit lets in-flight work finish; nothing new starts until it drains below.
            return max(0, self.worker_count - len(self._in_flight))

    def _submit_batch(self, entries: list[tuple[str, dict[str, Any]]]) -> int:
        if self.worker_count == 1 and not isinstance(self.runtime, OsworldV21Runtime):
            for message_id, fields in entries:
                self._process_and_ack(message_id, fields)
            return len(entries)
        submitted = 0
        for message_id, fields in entries[: self._available_slots()]:
            task_id = _field(fields, TASK_ID_FIELD)
            with self._in_flight_lock:
                if len(self._in_flight) >= self.worker_count:
                    break
                duplicate = task_id is not None and task_id in self._active_tasks
                if not duplicate:
                    self._active_ids.add(message_id)
                    if task_id:
                        self._active_tasks.add(task_id)
            if duplicate:
                # The running copy carries the task on; it reads the current status, not this message.
                self.redis.xack(self.stream, self.group, message_id)
                continue
            with self._in_flight_lock:
                future = self._executor.submit(self._process_and_ack, message_id, fields)
                self._in_flight.add(future)
            future.add_done_callback(
                lambda _, message_id=message_id, task_id=task_id: self._release(message_id, task_id))
            future.add_done_callback(self._log_worker_failure)
            submitted += 1
        return submitted

    def _release(self, message_id: str, task_id: str | None = None) -> None:
        with self._in_flight_lock:
            self._active_ids.discard(message_id)
            self._active_tasks.discard(task_id)

    @staticmethod
    def _log_worker_failure(future: Future[object]) -> None:
        if future.cancelled():
            return
        try:
            future.result()
        except Exception:
            log.exception("consumer worker failed")

    def run_forever(self) -> None:
        while True:
            self.run_once()

    def run_lifecycle_once(self) -> int:
        stream = lifecycle_stream_for_node(self.runtime_backend, self.node_id)
        ensure_group(self.redis, stream, LIFECYCLE_CONSUMER_GROUP)
        # Lock before claiming so a second worker cannot overtake a pending command.
        # The transaction lock is released when a crashed worker's connection closes.
        with connect(self.settings) as connection:
            locked = connection.execute(
                "SELECT pg_try_advisory_xact_lock(hashtextextended(%s, 0)) AS locked",
                (stream,),
            ).fetchone()["locked"]
            if not locked:
                return 0
            _, entries = self.redis.xautoclaim(
                stream, LIFECYCLE_CONSUMER_GROUP, self.consumer_name,
                min_idle_time=1000, start_id="0-0", count=1,
            )[:2]
            if not entries:
                if self.redis.xpending(stream, LIFECYCLE_CONSUMER_GROUP)["pending"]:
                    return 0
                messages = self.redis.xreadgroup(
                    LIFECYCLE_CONSUMER_GROUP, self.consumer_name, {stream: ">"}, count=1, block=1,
                )
                entries = [entry for _, batch in messages for entry in batch]
            for message_id, fields in entries:
                self._process_lifecycle(fields)
                with self.redis.pipeline() as pipeline:
                    pipeline.xack(stream, LIFECYCLE_CONSUMER_GROUP, message_id)
                    pipeline.xdel(stream, message_id)
                    pipeline.execute()
            return len(entries)

    def _process_lifecycle(self, fields: dict[str, Any]) -> None:
        response_key = _field(fields, "response_key")
        if not response_key:
            log.warning("discarding lifecycle message without a response key")
            return
        result_key = response_key + ":result"
        cached = self.redis.get(result_key)
        if cached is not None:
            response = json.loads(cached)
        else:
            response = self._execute_lifecycle(fields, response_key)
            # Persist the result before replying/acking so a crash can replay it without
            # repeating the runtime operation (including destroy after lease removal).
            self.redis.set(result_key, json.dumps(response), ex=86400)
            self.redis.delete(response_key + ":started")
        with self.redis.pipeline() as pipeline:
            pipeline.rpush(response_key, json.dumps(response))
            pipeline.expire(response_key, 60)
            pipeline.execute()

    def _execute_lifecycle(self, fields: dict[str, Any], response_key: str) -> dict[str, Any]:
        command: dict[str, Any] = {}
        try:
            command = json.loads(_field(fields, "command") or "{}")
            if not isinstance(command, dict):
                raise RuntimeOperationError("invalid lifecycle command")
            if command.get("expires_at", 0) <= time.time():
                raise RuntimeOperationError("lifecycle command expired")
            with connect(self.settings) as connection:
                store = TaskStore(connection)
                lease = store.validate_lease(command.get("lease_id", ""), command.get("sandbox_id", ""))
                if lease is None or lease["node_id"] != self.node_id or lease["runtime_backend"] != self.runtime_backend:
                    raise RuntimeOperationError("lease is expired, invalid, or owned by another node")
                sandbox_id = command["sandbox_id"]
                operation = command["operation"]
                snapshot_id = command.get("snapshot_id")
                first_attempt = self.redis.set(response_key + ":started", "1", nx=True, ex=86400)
                if not first_attempt and operation in {"snapshot_stop", "restore"}:
                    raise InvalidStateError("lifecycle execution was interrupted; snapshot state must be reconciled before retry")
                if operation == "pause":
                    result = self.runtime.pause(sandbox_id)
                elif operation == "resume":
                    result = self.runtime.resume(sandbox_id)
                elif operation == "snapshot_stop":
                    if not self.runtime.capabilities().snapshot:
                        raise InvalidStateError("runtime does not support snapshots")
                    self.runtime.pause(sandbox_id)
                    snapshot = self.runtime.snapshot(sandbox_id)
                    snapshot_id = snapshot.snapshot_id
                    result = self.runtime.health(sandbox_id)
                elif operation == "restore":
                    if not snapshot_id:
                        raise InvalidStateError("snapshot_id is required")
                    if not self.runtime.capabilities().restore:
                        raise InvalidStateError("runtime does not support snapshot restore")
                    result = self.runtime.restore(sandbox_id, snapshot_id)
                elif operation == "destroy":
                    result = self.runtime.destroy(sandbox_id)
                    store.finish_sandbox_destroy(command["lease_id"], sandbox_id)
                else:
                    raise RuntimeOperationError(f"unsupported lifecycle operation: {operation}")
                state = result.state
            response = {"ok": True, "state": str(state), "snapshot_id": snapshot_id}
        except SandboxNotFoundError:
            response = {"ok": False, "error_type": "not_found", "detail": "sandbox not found"}
        except SnapshotNotFoundError:
            response = {"ok": False, "error_type": "not_found", "detail": "snapshot not found"}
        except (InvalidStateError, RuntimeOperationError) as exc:
            response = {"ok": False, "error_type": "conflict", "detail": str(exc)}
        except redis.RedisError:
            raise  # Keep the message pending when the execution journal is unavailable.
        except Exception as exc:
            log.exception("lifecycle command failed")
            response = {"ok": False, "error_type": "error", "detail": str(exc)[:300]}
        response["sandbox_id"] = command.get("sandbox_id") if isinstance(command, dict) else None
        return response

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)

    def cleanup_canceled(self) -> None:
        canceled = self._store_call("list_canceled_sandboxes", self.runtime_backend)
        for row in canceled:
            task_id = row["task_id"]
            sandbox_id = row["sandbox_id"]
            try:
                self.runtime.destroy(sandbox_id)
            except SandboxNotFoundError:
                pass
            self._store_call("clear_sandbox_if_canceled", task_id, sandbox_id)

    def _process_and_ack(self, message_id: str, fields: dict[str, Any]) -> None:
        self._process(fields)
        self.redis.xack(self.stream, self.group, message_id)

    def _reference_timing(self, context: dict[str, Any]) -> bool:
        return (context.get('task_type') == 'osworld' and bool(context.get('eval_id'))
                and self.settings.osworld_eval_timing == 'reference')

    def _process(self, fields: dict[str, Any]) -> None:
        task_id = _field(fields, TASK_ID_FIELD)
        episode_id = _field(fields, EPISODE_ID_FIELD)
        if not task_id or not episode_id:
            return

        dispatch = self._store_call("get_dispatch", task_id, episode_id)
        if (
            dispatch is None
            or dispatch["status"] != "ALLOCATING"
            or dispatch["episode_status"] != "ALLOCATING"
            or dispatch["sandbox_id"] is not None
        ):
            return
        if dispatch["runtime_backend"] != self.runtime_backend:
            self._store_call(
                "mark_failed_allocation",
                task_id,
                episode_id,
                f"runtime backend mismatch: task={dispatch['runtime_backend']} node={self.runtime_backend}",
            )
            return

        sandbox_id = f"sandbox_{task_id}"
        try:
            try:
                health = self.runtime.health(sandbox_id)
            except SandboxNotFoundError:
                health = None
            if health is None or health.state is SandboxState.STOPPED:
                # The QEMU port map is fixed at creation, before task setup.
                if isinstance(self.runtime, OsworldV21Runtime):
                    self.runtime.create(sandbox_id, reference_timing=self._reference_timing(dispatch),
                                        app_image=dispatch['app_image'])
                elif self._reference_timing(dispatch) and isinstance(self.runtime, OsworldRuntime):
                    self.runtime.create(sandbox_id, reference_timing=True)
                else:
                    self.runtime.create(sandbox_id)
            elif not health.healthy:
                raise RuntimeOperationError(f"sandbox is unhealthy: {sandbox_id}")
        except Exception as exc:
            self._destroy(sandbox_id)
            self._store_call("mark_failed_allocation", task_id, episode_id, str(exc))
            return

        try:
            context = self._store_call("get_execution_context", task_id, episode_id)
            if context is None:
                raise RuntimeOperationError("task execution context is missing")
            args = (sandbox_id, context['task_type'], context['app_image'], context['instruction'])
            if self._reference_timing(context):
                if not isinstance(self.runtime, OsworldRuntime):
                    raise RuntimeOperationError('OSWorld evaluation requires the desktop runtime')
                initialized = self.runtime.initialize_task(*args, reference_timing=True)
            elif home_open_app(context):
                initialized = self.runtime.initialize_task(*args, home_open_app=True)
            else:
                initialized = self.runtime.initialize_task(*args)
        except Exception as exc:
            log.warning("task %s failed to initialize in %s", task_id, sandbox_id, exc_info=True)
            self._destroy(sandbox_id)
            self._store_call("mark_failed_allocation", task_id, episode_id, str(exc))
            return

        if not self._store_call(
            "mark_running_env", task_id, episode_id, sandbox_id, self.runtime_backend,
            initialized.get("instruction"),
        ):
            self._destroy(sandbox_id)
            return

        try:
            lease = self._store_call(
                "create_lease",
                task_id,
                episode_id,
                sandbox_id,
                self.node_id,
                self.lease_ttl,
            )
        except Exception as exc:
            self._destroy(sandbox_id)
            self._store_call("mark_failed_execution", task_id, episode_id, str(exc))
            self._store_call("clear_sandbox_if_terminal", task_id, sandbox_id)
            return

        current = self._store_call("get_dispatch", task_id, episode_id)
        if current is None or current["status"] == "CANCELED":
            self._destroy(sandbox_id)
            self._store_call("clear_sandbox_if_canceled", task_id, sandbox_id)
            return

        try:
            self._run_episode(task_id, episode_id, sandbox_id, lease["lease_id"])
        except Exception as exc:
            log.warning("task %s failed in %s", task_id, sandbox_id, exc_info=True)
            self._destroy(sandbox_id)
            self._store_call("mark_failed_execution", task_id, episode_id, str(exc), lease["lease_id"])
            self._store_call("clear_sandbox_if_terminal", task_id, sandbox_id)
            return

    def _run_episode(
        self,
        task_id: str,
        episode_id: str,
        sandbox_id: str,
        lease_id: str,
    ) -> None:
        model_lost_at: float | None = None
        while True:
            if not self._store_call("heartbeat_lease", lease_id, sandbox_id, self.lease_ttl):
                raise RuntimeOperationError("sandbox lease expired")
            context = self._store_call("get_execution_context", task_id, episode_id)
            if context is None or context["status"] != "RUNNING_ENV":
                return
            invalid: str | None = None
            try:
                observation = self.runtime.observe(sandbox_id)
                if isinstance(self.runtime, OsworldV21Runtime):
                    # Keep globally unique step ids, but reset the model and budget for every phase.
                    context['instruction'] = observation['phase_instruction']
                    if observation['user_dialogue']:
                        context['instruction'] += '\nUser dialogue: ' + json.dumps(observation['user_dialogue'], ensure_ascii=False)
                    context['phase_start'] = observation['phase_start']
                    context['max_steps'] += context['phase_start']
                    if context['current_step'] == context['phase_start']:
                        context['memory'] = {}
                action, model_output = self._next_action(context, observation, sandbox_id, lease_id)
            except InvalidActionOutputError as exc:
                # Record the first rejected output for audit. No device action or memory commit.
                invalid = str(exc)
                action = {"type": "terminate", "reason": "invalid_output"}
                model_output = {"raw_output": exc.raw_output, "model_version": context["policy_version"],
                                "output_format": exc.output_format, "invalid": True}
                if exc.v7_audit and exc.output_format in nt.SPACES:
                    model_output['v7_audit'] = exc.v7_audit
                if exc.rollout_trace and context.get('run_id') and not context.get('eval_id'):
                    model_output['rollout_trace'] = exc.rollout_trace.model_dump()
            except ModelUnavailableError as exc:
                # The H800 serving pod is preemptible: wait for the launcher to publish its replacement.
                model_lost_at = model_lost_at or time.monotonic()
                if time.monotonic() - model_lost_at > H800_MODEL_WAIT_SECONDS:
                    raise RuntimeOperationError(
                        f"H800 model service was unavailable for {H800_MODEL_WAIT_SECONDS}s"
                    ) from exc
                time.sleep(H800_MODEL_POLL_SECONDS)
                continue
            model_lost_at = None
            if invalid is None:
                result = self.runtime.execute(sandbox_id, action)
                if result["reward"].get("invalid_action"):
                    # Treat actions refused by the runtime like unparseable output.
                    invalid = f"invalid action-v1 output: {action} is outside the task controls"
                    if model_output and model_output.get('output_format') in nt.VISUAL:
                        model_output['invalid'] = True
                        if model_output.get('v7_audit'):
                            model_output['v7_audit']['rejection'] = 'runtime'
                        for key in ('transition', 'app_before', 'app_after', 'memory_update', 'memory_after', *nt.EXTRA):
                            model_output.pop(key, None)
                elif (not result['done'] and 'phase' not in result['reward'] and context.get('task_type') == 'osworld'
                      and context['current_step'] + 1 >= context['max_steps']):
                    # postconfig may mutate the guest. Grade once, before teardown,
                    # and persist the original action and reward in one transaction.
                    if not isinstance(self.runtime, OsworldRuntime):
                        raise RuntimeOperationError('OSWorld grading requires the desktop runtime')
                    last_response = result['reward'].get('user_response')
                    result = self.runtime.finish_at_step_limit(sandbox_id)
                    if last_response is not None:
                        result['reward']['user_response'] = last_response
            else:
                result = {"done": False, "reward": {"total": 0.0, "success": False}}
            if invalid is not None:
                result = {"done": False, "reward": {**result["reward"], "invalid_action": True}}
            final_observation = self._final_observation(sandbox_id) if result["done"] else None
            recorded_observation = self._upload_observation(observation, sandbox_id)
            recorded_final_observation = self._upload_observation(final_observation, sandbox_id)
            recorded = self._store_call(
                "record_step",
                task_id,
                episode_id,
                context["current_step"],
                recorded_observation,
                action,
                result["reward"],
                result["done"],
                lease_id,
                model_output,
                recorded_final_observation,
            )
            if invalid is not None and recorded:
                raise InvalidActionOutputError(invalid)  # mark_failed_execution: outcome invalid_output.

            if not recorded or result["done"]:
                if result["done"]:
                    self._destroy(sandbox_id)
                    self._store_call("clear_sandbox_if_terminal", task_id, sandbox_id)
                return
            if context["current_step"] + 1 >= context["max_steps"] and "phase" not in result["reward"]:
                raise RuntimeOperationError("maximum task steps exceeded")

    def _next_action(
        self,
        context: dict[str, Any],
        observation: dict[str, Any],
        sandbox_id: str,
        lease_id: str,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        model_service = self.model_service
        if context.get("model_endpoint"):
            model_service = HttpModelService(
                context["model_endpoint"], self.settings.model_request_timeout_seconds, context.get("model_token")
            )
        elif model_service is None and self.settings.model_backend == "http":
            # Every model is served on H800: its evaluation pod, its run's rollout service, or a version
            # put online there from the console.
            raise ModelUnavailableError(f"{context['policy_version']} is not online on H800")
        if model_service is None:
            return {"type": "terminate", "reason": "fixed_policy"}, None
        if not self._store_call(
            "mark_waiting_model", context["task_id"], context["episode_id"], lease_id
        ):
            raise RuntimeOperationError("task could not enter WAITING_MODEL")
        if not self._store_call("heartbeat_lease", lease_id, sandbox_id, self.lease_ttl):
            self._store_call(
                "mark_running_after_model", context["task_id"], context["episode_id"], lease_id
            )
            raise RuntimeOperationError("sandbox lease expired")
        snapshot_id = None
        pause_guest = not self._reference_timing(context)
        try:
            if pause_guest:
                self.runtime.pause(sandbox_id)
            if pause_guest and self.wait_mode == "snapshot_stop":
                snapshot_id = self.runtime.snapshot(sandbox_id).snapshot_id
            phase_start = context.get('phase_start', 0)
            step = context['current_step'] - phase_start
            fmt = context.get('output_format') or context.get('previous_output_format')
            space = action_space_for(context.get('task_type', ''))
            frames = []
            if fmt in nt.VISUAL:
                if FORMAT_ACTION_SPACES[fmt] != space:
                    raise RuntimeOperationError('V6 policy does not match task action space')
                history, uris = self._store_call('transition_history', context['episode_id'], context['current_step'],
                                                 fmt, phase_start)
                frames = [_model_image_uri(uri, self.settings) for uri in uris]
            else:
                history = self._store_call('recent_actions', context['episode_id'], MAX_HISTORY)
                if phase_start:
                    history = history[-step:] if step else []
            request = InferenceRequest(
                request_id=f"{context['episode_id']}-{context['current_step']}",
                model_version=context["policy_version"],
                instruction=context["instruction"],
                image_uri=_model_image_uri(
                    str(observation.get("image_uri", f"memory://{sandbox_id}")),
                    self.settings,
                ),
                ui_tree_uri=None if fmt in nt.VISUAL else observation.get("ui_tree_uri"),
                history=history,
                history_image_uris=frames,
                memory=context.get("memory") or {},
                temperature=context.get("temperature") or 0.0,
                timeout_ms=int(self.settings.model_request_timeout_seconds * 1000),
                seed=_step_seed(context.get("seed"), context["current_step"]),
                action_space=space,
                allow_open_app=home_open_app(context),
                allow_ask_user=isinstance(self.runtime, OsworldV21Runtime),
                trace_rollout=bool(context.get('run_id')) and not context.get('eval_id'),
            )
            # One prediction per decision. Only service unavailability is retried by _run_episode.
            response = model_service.infer(request)
            model_output = {
                "raw_output": response.raw_output,
                "model_version": response.model_version,
                "latency_ms": response.latency_ms,
                "output_format": response.output_format,
                "entropy": response.entropy,
                **({'rollout_trace': response.rollout_trace.model_dump(exclude_none=True)}
                   if request.trace_rollout and response.rollout_trace else {}),
                **({'memory_normalized': True} if getattr(response, 'memory_normalized', False) is True else {}),
            }
            # A thought-action-v1 reply carries its reasoning alongside the action. Keep it on the recorded
            # step (recent_actions feeds it back as history) but never hand it to the runtime, whose action
            # models forbid unknown keys.
            thought = response.action.get("thought") if isinstance(response.action, dict) else None
            # The snapshot is committed with record_step, never on a rejected
            # proposal or failed execution. Keep it out of device actions.
            payload = dict(response.action)
            if fmt in nt.VISUAL and response.output_format != fmt:
                raise RuntimeOperationError('V6 model returned the wrong output format')
            if response.output_format in nt.VISUAL:
                # A bare base can inherit V6 from its peer at first inference. Later steps must
                # match the committed protocol; never execute a V6 decision without its frames.
                if (FORMAT_ACTION_SPACES[response.output_format] != space or (step and fmt != response.output_format)
                        or response.request_id != request.request_id or response.model_version != request.model_version):
                    raise RuntimeOperationError('unexpected V6 response')
                audit = getattr(response, 'v7_audit', None) if response.output_format in nt.SPACES else None
                if audit:
                    model_output['v7_audit'] = audit
                prediction = tr.validate(payload.pop('transition', None), first=step == 0,
                                         warnings=[] if audit else None)
                model_output['transition'] = prediction
                if history:
                    # These describe the PREVIOUS action from model predictions, not OS state.
                    model_output['app_before'] = history[-1]['transition']['app']
                    model_output['app_after'] = prediction['app']
            if response.output_format in wm.FORMATS:
                delta = payload.pop('memory_update')
                if response.output_format in nt.SPACES:
                    after = wm.apply(request.memory, delta, profile=wm.PATCH, fmt=response.output_format)
                    nt.check_finish(payload, response.output_format, request.instruction, after)
                    for key in nt.EXTRA:
                        if key in payload:
                            model_output[key] = payload.pop(key)
                else:
                    after = wm.apply(request.memory, delta)
                model_output.update(memory_update=delta, memory_after=after)
            action = validate_action({k: v for k, v in payload.items() if k != "thought"},
                                     request.action_space, allow_open_app=request.allow_open_app,
                                     allow_ask_user=request.allow_ask_user and response.output_format == nt.DESKTOP)
            if isinstance(thought, str) and thought.strip():
                action = {**action, "thought": thought}
            if not self._store_call("heartbeat_lease", lease_id, sandbox_id, self.lease_ttl):
                raise RuntimeOperationError("sandbox lease expired")
        finally:
            if self._store_call("validate_lease", lease_id, sandbox_id) is None:
                raise RuntimeOperationError("sandbox lease expired")
            if snapshot_id is not None:
                self.runtime.restore(sandbox_id, snapshot_id)
            elif pause_guest:
                self.runtime.resume(sandbox_id)
            if not self._store_call(
                "mark_running_after_model", context["task_id"], context["episode_id"], lease_id
            ):
                raise RuntimeOperationError("task could not resume after model inference")
        return action, model_output

    def _upload_observation(
        self, observation: dict[str, Any] | None, sandbox_id: str
    ) -> dict[str, Any] | None:
        if not observation:
            return observation
        image_uri = observation.get("image_uri")
        if not isinstance(image_uri, str) or urlparse(image_uri).scheme != "file":
            return observation
        path = local_file(image_uri)
        if path is None:
            return observation
        uploaded_uri = put_png(self.settings, path.read_bytes(), sandbox_id=sandbox_id)
        remove_local_screenshot(self.settings, image_uri)
        recorded = dict(observation)
        recorded["image_uri"] = uploaded_uri
        return recorded

    def _final_observation(self, sandbox_id: str) -> dict[str, Any] | None:
        try:
            return self.runtime.observe(sandbox_id)
        except Exception:
            # The final screenshot is only for display; never fail a finished episode over it.
            log.warning("final observation unavailable for %s", sandbox_id, exc_info=True)
            return None

    def _destroy(self, sandbox_id: str) -> None:
        # Never gated on the lease: an expired lease is deleted and the task requeued with sandbox_id
        # cleared, so nothing else would ever destroy this VM; leaked VMs kept their /30 until the
        # 63-subnet pool ran dry ("no network endpoint available"). Safe because sandbox_<task_id> is
        # local to this runtime and _active_tasks keeps a second attempt of the task off it meanwhile.
        # Called from failure paths: a cleanup error must not replace the task's own failure. It used to
        # escape (e.g. "sandbox has no network" after the VM died), leaving the task unmarked until its
        # lease expired 5 min later and the retry reported a misleading "sandbox is unhealthy".
        try:
            self.runtime.destroy(sandbox_id)
        except SandboxNotFoundError:
            pass
        except Exception:
            log.warning("destroying %s failed", sandbox_id, exc_info=True)

    def _store_call(self, method: str, *args: Any) -> Any:
        with self._store_slots, connect(self.settings) as connection:
            return getattr(TaskStore(connection), method)(*args)


def _model_image_uri(image_uri: str, settings: Settings | None = None) -> str:
    parsed = urlparse(image_uri)
    if parsed.scheme == "s3":
        if settings is None:
            raise RuntimeOperationError("MinIO settings are required for an s3:// screenshot")
        payload = get_artifact(settings, image_uri)
    elif parsed.scheme == "file":
        if parsed.netloc:
            raise RuntimeOperationError("screenshot URI must be a local file")
        payload = Path(url2pathname(parsed.path)).read_bytes()
    else:
        return image_uri
    return "data:image/png;base64," + base64.b64encode(payload).decode("ascii")


def _step_seed(seed: int | None, step: int) -> int | None:
    # Same seed on every step would replay the same sample whenever the screen is unchanged.
    return None if seed is None else seed * 1000 + step


def _field(fields: dict[str, Any], name: str) -> str | None:
    value = fields.get(name)
    if isinstance(value, bytes):
        value = value.decode()
    return value if isinstance(value, str) and value else None


def main() -> None:
    Consumer().run_forever()


if __name__ == "__main__":
    main()
