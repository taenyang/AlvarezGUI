from __future__ import annotations

import hashlib
import json
import uuid
from datetime import timedelta
from typing import Any

import psycopg
from psycopg.types.json import Json
from pydantic import BaseModel, Field

from alvarezgui import transition as tr, native_tools as nt
from alvarezgui.config import LEGACY_EMULATOR, RuntimeBackend
from alvarezgui.node_agent import osworld_v2_tasks as v21
from alvarezgui.policy_output import MAX_HISTORY

CANCELLABLE_STATUSES = ("QUEUED", "ALLOCATING", "RUNNING_ENV", "WAITING_MODEL")


# Select a service by owner, never by endpoint availability. The same joins govern
# dispatch and every step. Ambiguous or orphaned links cannot match a service.
TASK_SERVICE_JOINS = """
    LEFT JOIN training_runs AS r ON r.run_id = t.run_id AND t.eval_id IS NULL
    LEFT JOIN evaluations AS ev ON ev.eval_id = t.eval_id AND t.run_id IS NULL
    LEFT JOIN evaluation_model_endpoints AS me
           ON me.eval_id = ev.eval_id AND me.model_version = t.policy_version
    LEFT JOIN model_deployments AS d ON t.eval_id IS NULL AND t.run_id IS NULL
           AND d.model_version = t.policy_version AND d.rsi_owner IS NULL
"""
# Legacy single-Pod evaluations have one endpoint for all their versions.
TASK_ENDPOINT_SQL = """CASE WHEN t.run_id IS NOT NULL THEN r.model_endpoint
    WHEN t.eval_id IS NULL THEN d.endpoint
    WHEN me.eval_id IS NOT NULL THEN me.endpoint ELSE ev.model_endpoint END"""
TASK_TOKEN_SQL = """CASE WHEN t.run_id IS NOT NULL THEN r.model_token
    WHEN t.eval_id IS NULL THEN d.token
    WHEN me.eval_id IS NOT NULL THEN me.token ELSE ev.model_token END"""


class TaskCreateRequest(BaseModel):
    task_type: str = Field(min_length=1)
    instruction: str = Field(min_length=1)
    app_image: str = Field(min_length=1)
    policy_version: str = Field(min_length=1)
    max_steps: int = Field(ge=1)
    priority: int = 5
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    seed: int | None = None
    runtime_backend: RuntimeBackend = "firecracker"


AW_HOME_GROUP = "android-world:home-open-app-v1"
TASK_LINK_FIELDS = ("run_id", "round", "group_id", "eval_id")


class CancelRequest(BaseModel):
    reason: str = Field(min_length=1)


class TaskNotFoundError(Exception):
    pass


class IdempotencyConflictError(Exception):
    pass


class TaskStateConflictError(Exception):
    pass


class TaskStore:
    def __init__(self, connection: psycopg.Connection) -> None:
        self.connection = connection

    def create_task(
        self,
        request: TaskCreateRequest,
        idempotency_key: str,
        links: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Create a task; ``links`` ties internal rollouts and eval trials to their parent."""
        links = links or {}
        if request.app_image.startswith(v21.PREFIX) and not (
            links.get('eval_id') and request.task_type == request.runtime_backend == 'osworld'
            and request.app_image in v21.IMAGES
        ):
            raise TaskStateConflictError('OSWorld V2.1 requires a dedicated evaluation')
        if set(links) - set(TASK_LINK_FIELDS):
            raise ValueError("unknown task link field")
        if links.get('run_id') is not None and links.get('eval_id') is not None:
            raise ValueError('task must not have both training and evaluation owners')
        values = request.model_dump(mode="json")
        fingerprint_values = {**values, **links}
        fingerprint = self._fingerprint(fingerprint_values)
        legacy_fingerprint_values = {
            key: value for key, value in fingerprint_values.items() if key != "runtime_backend"
        }
        accepted_fingerprints = {fingerprint}
        if request.runtime_backend == "emulator":
            accepted_fingerprints.add(self._fingerprint(dict(fingerprint_values, runtime_backend=LEGACY_EMULATOR)))
        if request.runtime_backend == "firecracker":
            accepted_fingerprints.add(self._fingerprint(legacy_fingerprint_values))
        task_id = f"task_{uuid.uuid4().hex}"

        with self.connection.transaction():
            # Rollout/eval creators may hold this lock concurrently; model deletion's FOR UPDATE still excludes them.
            policy = self.connection.execute(
                "SELECT status FROM model_versions WHERE version = %s FOR SHARE",
                (values["policy_version"],),
            ).fetchone()
            if policy is not None and policy["status"] == "RETIRED":
                raise TaskStateConflictError("model version is retired")
            inserted = self.connection.execute(
                """
                INSERT INTO tasks (
                    task_id, task_type, instruction, app_image, policy_version,
                    max_steps, priority, status, sandbox_id, current_step,
                    idempotency_key, request_fingerprint, temperature, seed,
                    runtime_backend, run_id, round, group_id, eval_id
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, 'QUEUED', NULL, 0, %s, %s,
                          %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (idempotency_key) DO NOTHING
                RETURNING task_id
                """,
                (
                    task_id,
                    values["task_type"],
                    values["instruction"],
                    values["app_image"],
                    values["policy_version"],
                    values["max_steps"],
                    values["priority"],
                    idempotency_key,
                    fingerprint,
                    values["temperature"],
                    values["seed"],
                    values["runtime_backend"],
                    *(links.get(name) for name in TASK_LINK_FIELDS),
                ),
            ).fetchone()
            if inserted is None:
                existing = self.connection.execute(
                    "SELECT task_id, request_fingerprint FROM tasks WHERE idempotency_key = %s",
                    (idempotency_key,),
                ).fetchone()
                if existing is None:
                    raise RuntimeError("idempotency key insert was not observable")
                if existing["request_fingerprint"] not in accepted_fingerprints:
                    raise IdempotencyConflictError
                task_id = existing["task_id"]
                return self._create_response(task_id), False

            episode_id = f"episode_{uuid.uuid4().hex}"
            self.connection.execute(
                """
                INSERT INTO episodes (episode_id, task_id, status)
                VALUES (%s, %s, 'QUEUED')
                """,
                (episode_id, task_id),
            )
            return self._create_response(task_id), True

    def get_task(self, task_id: str) -> dict[str, Any]:
        with self.connection.transaction():
            row = self._fetch_task(task_id)
            if row is None:
                raise TaskNotFoundError
            return self._task_response(row)

    def cancel_task(self, task_id: str, reason: str) -> dict[str, str]:
        with self.connection.transaction():
            row = self.connection.execute(
                """
                UPDATE tasks
                SET status = 'CANCELED', updated_at = CURRENT_TIMESTAMP
                WHERE task_id = %s AND status IN (%s, %s, %s, %s)
                RETURNING task_id
                """,
                (task_id, *CANCELLABLE_STATUSES),
            ).fetchone()
            if row is None:
                status = self.connection.execute(
                    "SELECT status FROM tasks WHERE task_id = %s",
                    (task_id,),
                ).fetchone()
                if status is None:
                    raise TaskNotFoundError
                raise TaskStateConflictError

            updated = self.connection.execute(
                """
                UPDATE episodes
                SET status = 'CANCELED', cancel_reason = %s, updated_at = CURRENT_TIMESTAMP
                WHERE task_id = %s
                """,
                (reason, task_id),
            )
            if updated.rowcount != 1:
                raise RuntimeError("task episode is missing")
            return {"task_id": row["task_id"], "status": "CANCELED"}

    def claim_next_queued(self, runtime_backend: str | None = None, *,
                          allowed_images: list[str] | None = None,
                          excluded_images: list[str] | None = None) -> dict[str, Any] | None:
        query = f"""
            SELECT t.task_id, e.episode_id, t.runtime_backend
            FROM tasks AS t
            JOIN episodes AS e ON e.task_id = t.task_id
            {TASK_SERVICE_JOINS}
            WHERE t.status = 'QUEUED' AND e.status = 'QUEUED'
              AND t.runtime_backend IN ('firecracker', 'docker', 'emulator', 'osworld')
              AND ((t.run_id IS NULL AND t.eval_id IS NULL) OR ({TASK_ENDPOINT_SQL}) IS NOT NULL)
        """
        params: tuple[Any, ...] = ()
        if runtime_backend is not None:
            query += " AND t.runtime_backend = %s"
            params = (runtime_backend,)
        # Even a scheduler without capacity routing must never leak V2 to a V1 stream.
        if allowed_images is None and runtime_backend in (None, 'osworld'):
            query += " AND NOT (t.task_type = 'osworld' AND starts_with(t.app_image, %s))"
            params += (v21.PREFIX,)
        if allowed_images is not None or excluded_images is not None:
            if runtime_backend != 'osworld':
                raise ValueError('image filtering is only supported for OSWorld')
            if allowed_images is not None and excluded_images is not None:
                raise ValueError('choose either allowed or excluded images')
            if allowed_images is not None:
                query += " AND t.task_type = 'osworld' AND t.app_image = ANY(%s::text[])"
                params += (allowed_images,)
            else:
                query += " AND NOT (t.task_type = 'osworld' AND t.app_image = ANY(%s::text[]))"
                params += (excluded_images,)
        query += """
            ORDER BY t.priority DESC, t.created_at, t.task_id
            FOR UPDATE OF t, e SKIP LOCKED
            LIMIT 1
        """
        with self.connection.transaction():
            row = self.connection.execute(query, params).fetchone()
            if row is None:
                return None

            updated = self.connection.execute(
                """
                UPDATE tasks
                SET status = 'ALLOCATING', updated_at = CURRENT_TIMESTAMP
                WHERE task_id = %s AND status = 'QUEUED'
                """,
                (row["task_id"],),
            )
            episode_updated = self.connection.execute(
                """
                UPDATE episodes
                SET status = 'ALLOCATING', updated_at = CURRENT_TIMESTAMP
                WHERE task_id = %s AND episode_id = %s AND status = 'QUEUED'
                """,
                (row["task_id"], row["episode_id"]),
            )
            if updated.rowcount != 1 or episode_updated.rowcount != 1:
                raise RuntimeError("queued task changed while claiming")
            return row

    def count_active(self, runtime_backend: str | None = None) -> int:
        query = (
            "SELECT count(*) AS count FROM tasks "
            "WHERE runtime_backend IN ('firecracker', 'docker', 'emulator', 'osworld') "
            "AND status IN ('ALLOCATING', 'RUNNING_ENV', 'WAITING_MODEL')"
        )
        params: tuple[Any, ...] = ()
        if runtime_backend is not None:
            query += " AND runtime_backend = %s"
            params = (runtime_backend,)
        with self.connection.transaction():
            return self.connection.execute(query, params).fetchone()["count"]

    def touch_allocating(self, task_ids: list[str]) -> int:
        """Keep tasks a consumer is still setting up from looking stale to requeue_stale_allocating."""
        if not task_ids:
            return 0
        with self.connection.transaction():
            return self.connection.execute(
                "UPDATE tasks SET updated_at = CURRENT_TIMESTAMP WHERE task_id = ANY(%s) AND status = 'ALLOCATING'",
                (task_ids,),
            ).rowcount

    def requeue_stale_allocating(self, stale_after: timedelta = timedelta(minutes=5)) -> int:
        with self.connection.transaction():
            rows = self.connection.execute(
                """
                WITH stale AS (
                    SELECT t.task_id
                    FROM tasks AS t
                    JOIN episodes AS e ON e.task_id = t.task_id
                    WHERE t.status = 'ALLOCATING'
                      AND e.status = 'ALLOCATING'
                      AND t.runtime_backend IN ('firecracker', 'docker', 'emulator', 'osworld')
                      AND t.sandbox_id IS NULL
                      AND t.updated_at < CURRENT_TIMESTAMP - (%s * INTERVAL '1 second')
                    FOR UPDATE OF t, e
                ), reset_tasks AS (
                    UPDATE tasks AS t
                    SET status = 'QUEUED', updated_at = CURRENT_TIMESTAMP
                    FROM stale
                    WHERE t.task_id = stale.task_id
                    RETURNING t.task_id
                )
                UPDATE episodes AS e
                SET status = 'QUEUED', updated_at = CURRENT_TIMESTAMP
                FROM reset_tasks
                WHERE e.task_id = reset_tasks.task_id
                RETURNING e.task_id
                """,
                (stale_after.total_seconds(),),
            ).fetchall()
            return len(rows)

    def get_dispatch(self, task_id: str, episode_id: str | None = None) -> dict[str, Any] | None:
        query = """
            SELECT t.task_id, e.episode_id, t.status, e.status AS episode_status,
                   t.sandbox_id, t.runtime_backend, t.task_type, t.eval_id, t.app_image
            FROM tasks AS t
            JOIN episodes AS e ON e.task_id = t.task_id
            WHERE t.task_id = %s
        """
        params: tuple[Any, ...] = (task_id,)
        if episode_id is not None:
            query += " AND e.episode_id = %s"
            params += (episode_id,)
        with self.connection.transaction():
            return self.connection.execute(query, params).fetchone()

    def mark_running_env(
        self, task_id: str, episode_id: str, sandbox_id: str, actual_runtime_backend: str = "firecracker",
        instruction: str | None = None,
    ) -> bool:
        with self.connection.transaction():
            updated = self.connection.execute(
                """
                UPDATE tasks AS t
                SET status = 'RUNNING_ENV', sandbox_id = %s,
                    instruction = COALESCE(%s, t.instruction),
                    started_at = CURRENT_TIMESTAMP, updated_at = CURRENT_TIMESTAMP
                FROM episodes AS e
                WHERE t.task_id = %s AND e.task_id = t.task_id
                  AND e.episode_id = %s
                  AND t.status = 'ALLOCATING' AND e.status = 'ALLOCATING'
                  AND t.sandbox_id IS NULL
                  AND t.runtime_backend = %s
                RETURNING t.task_id
                """,
                (sandbox_id, instruction, task_id, episode_id, actual_runtime_backend),
            ).fetchone()
            if updated is None:
                return False
            episode_updated = self.connection.execute(
                """
                UPDATE episodes
                SET status = 'RUNNING_ENV', actual_runtime_backend = %s,
                    updated_at = CURRENT_TIMESTAMP
                WHERE task_id = %s AND episode_id = %s AND status = 'ALLOCATING'
                """,
                (actual_runtime_backend, task_id, episode_id),
            )
            if episode_updated.rowcount != 1:
                raise RuntimeError("allocated task episode is missing")
            return True

    def mark_failed_allocation(self, task_id: str, episode_id: str, reason: str) -> bool:
        result = {"error": reason[:500]}
        with self.connection.transaction():
            updated = self.connection.execute(
                """
                UPDATE tasks AS t
                SET status = 'FAILED', updated_at = CURRENT_TIMESTAMP
                FROM episodes AS e
                WHERE t.task_id = %s AND e.task_id = t.task_id
                  AND e.episode_id = %s
                  AND t.status = 'ALLOCATING' AND e.status = 'ALLOCATING'
                RETURNING t.task_id
                """,
                (task_id, episode_id),
            ).fetchone()
            if updated is None:
                return False
            episode_updated = self.connection.execute(
                """
                UPDATE episodes
                SET status = 'FAILED', result = %s, updated_at = CURRENT_TIMESTAMP
                WHERE task_id = %s AND episode_id = %s AND status = 'ALLOCATING'
                """,
                (Json(result), task_id, episode_id),
            )
            if episode_updated.rowcount != 1:
                raise RuntimeError("failed task episode is missing")
            return True

    def get_execution_context(self, task_id: str, episode_id: str) -> dict[str, Any] | None:
        with self.connection.transaction():
            return self.connection.execute(
                f"""
                SELECT t.task_id, t.task_type, t.instruction, t.app_image, t.policy_version,
                       t.max_steps, t.current_step, t.status, t.temperature, t.seed,
                       t.eval_id, t.run_id, t.group_id,
                       prev.model_output->'memory_after' AS memory,
                       prev.model_output->>'output_format' AS previous_output_format,
                       COALESCE(m.metrics->>'output_format', ev.output_format,
                                r.config->>'output_format') AS output_format,
                       t.runtime_backend, e.episode_id, e.status AS episode_status,
                       e.actual_runtime_backend,
                       {TASK_ENDPOINT_SQL} AS model_endpoint, {TASK_TOKEN_SQL} AS model_token
                FROM tasks AS t
                JOIN episodes AS e ON e.task_id = t.task_id
                LEFT JOIN steps AS prev ON prev.episode_id = e.episode_id AND prev.step_id = t.current_step - 1
                LEFT JOIN model_versions AS m ON m.version = t.policy_version
                {TASK_SERVICE_JOINS}
                WHERE t.task_id = %s AND e.episode_id = %s
                """,
                (task_id, episode_id),
            ).fetchone()

    def recent_actions(self, episode_id: str, limit: int) -> list[dict[str, Any]]:
        """This episode's last ``limit`` executed actions, oldest first (the policy's history).

        ``foreground`` is the app the next step observed. The newest action has no successor yet and so
        carries no outcome.
        """
        with self.connection.transaction():
            rows = self.connection.execute(
                "SELECT action, observation->>'foreground_package' AS foreground "
                "FROM steps WHERE episode_id = %s ORDER BY step_id DESC LIMIT %s",
                (episode_id, limit + 1),  # one extra: the oldest only serves as the previous outcome
            ).fetchall()
        rows.reverse()
        history = []
        for index, row in enumerate(rows):
            action = dict(row["action"])
            following = rows[index + 1] if index + 1 < len(rows) else None
            if following is not None and following["foreground"]:
                action["foreground"] = following["foreground"]
            history.append(action)
        return history[-limit:]

    def transition_history(
        self, episode_id: str, current_step: int, output_format: str, phase_start: int = 0,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """V6 sees only committed predictions, executed actions and their pre-action images.

        Select the actions and frames together so a gap cannot silently shift a marker onto
        the wrong screenshot. Foreground packages, UI trees and rewards are never prompt inputs.
        """
        if output_format not in nt.VISUAL or type(current_step) is not int or current_step < 0:
            raise ValueError('invalid V6 history request')
        if not 0 <= phase_start <= current_step:
            raise ValueError('invalid phase start')
        if current_step == phase_start:
            return [], []
        start = max(phase_start, current_step - MAX_HISTORY)
        with self.connection.transaction():
            rows = self.connection.execute(
                """SELECT step_id, action, observation->>'image_uri' AS image_uri,
                          model_output->'transition' AS transition, model_output->>'output_format' AS output_format,
                          model_output->'invalid' AS invalid, reward->'invalid_action' AS invalid_action, done
                   FROM steps WHERE episode_id = %s AND step_id >= %s AND step_id < %s
                   ORDER BY step_id""",
                (episode_id, start, current_step),
            ).fetchall()
        if len(rows) != current_step - start:
            raise TaskStateConflictError('incomplete V6 episode history')
        history, images = [], []
        for step_id, row in enumerate(rows, start):
            if (row['step_id'] != step_id or row['invalid'] or row['invalid_action'] or row['done']
                    or row['output_format'] != output_format or not isinstance(row['action'], dict)
                    or row['action'].get('type') in (None, 'terminate', 'infeasible')):
                raise TaskStateConflictError('invalid V6 episode history')
            action = dict(row['action'])
            action.pop('foreground', None)
            action['transition'] = tr.validate(row['transition'], first=step_id == phase_start,
                                               warnings=[] if output_format in nt.SPACES else None)
            history.append(action)
            if step_id >= current_step - tr.FRAMES:
                if not isinstance(row['image_uri'], str) or not row['image_uri'].strip():
                    raise TaskStateConflictError('missing V6 historical screenshot')
                images.append(row['image_uri'])
        return history, images

    def create_lease(
        self,
        task_id: str,
        episode_id: str,
        sandbox_id: str,
        node_id: str,
        ttl: timedelta,
    ) -> dict[str, Any]:
        lease_id = f"lease_{uuid.uuid4().hex}"
        with self.connection.transaction():
            existing = self.connection.execute(
                """
                SELECT lease_id, sandbox_id, task_id, episode_id, node_id,
                       expires_at, last_heartbeat_at
                FROM sandbox_leases
                WHERE task_id = %s AND episode_id = %s
                  AND expires_at > CURRENT_TIMESTAMP
                FOR UPDATE
                """,
                (task_id, episode_id),
            ).fetchone()
            if existing is not None:
                return existing
            self.connection.execute(
                """
                DELETE FROM sandbox_leases
                WHERE task_id = %s OR sandbox_id = %s
                """,
                (task_id, sandbox_id),
            )
            inserted = self.connection.execute(
                """
                INSERT INTO sandbox_leases (
                    lease_id, sandbox_id, task_id, episode_id, node_id,
                    expires_at
                )
                SELECT %s, %s, %s, %s, %s,
                       CURRENT_TIMESTAMP + (%s * INTERVAL '1 second')
                WHERE EXISTS (
                    SELECT 1
                    FROM tasks AS t
                    JOIN episodes AS e ON e.task_id = t.task_id
                    WHERE t.task_id = %s AND e.episode_id = %s
                      AND t.runtime_backend IN ('firecracker', 'docker', 'emulator', 'osworld')
                      AND t.status = 'RUNNING_ENV'
                      AND e.status = 'RUNNING_ENV'
                )
                RETURNING lease_id, sandbox_id, task_id, episode_id, node_id,
                          expires_at, last_heartbeat_at
                """,
                (
                    lease_id,
                    sandbox_id,
                    task_id,
                    episode_id,
                    node_id,
                    ttl.total_seconds(),
                    task_id,
                    episode_id,
                ),
            ).fetchone()
            if inserted is None:
                raise TaskStateConflictError("task is no longer running")
            return inserted

    def validate_lease(self, lease_id: str, sandbox_id: str) -> dict[str, Any] | None:
        with self.connection.transaction():
            return self.connection.execute(
                """
                SELECT l.lease_id, l.sandbox_id, l.task_id, l.episode_id, l.node_id,
                       l.expires_at, l.last_heartbeat_at, t.runtime_backend
                FROM sandbox_leases AS l
                JOIN tasks AS t ON t.task_id = l.task_id
                WHERE l.lease_id = %s AND l.sandbox_id = %s
                  AND t.runtime_backend IN ('firecracker', 'docker', 'emulator', 'osworld')
                  AND expires_at > CURRENT_TIMESTAMP
                """,
                (lease_id, sandbox_id),
            ).fetchone()

    def heartbeat_lease(self, lease_id: str, sandbox_id: str, ttl: timedelta) -> bool:
        with self.connection.transaction():
            updated = self.connection.execute(
                """
                UPDATE sandbox_leases AS l
                SET expires_at = CURRENT_TIMESTAMP + (%s * INTERVAL '1 second'),
                    last_heartbeat_at = CURRENT_TIMESTAMP
                FROM tasks AS t
                WHERE l.task_id = t.task_id
                  AND l.lease_id = %s AND l.sandbox_id = %s
                  AND t.runtime_backend IN ('firecracker', 'docker', 'emulator', 'osworld')
                  AND l.expires_at > CURRENT_TIMESTAMP
                """,
                (ttl.total_seconds(), lease_id, sandbox_id),
            )
            return updated.rowcount == 1

    def finish_sandbox_destroy(self, lease_id: str, sandbox_id: str) -> bool:
        with self.connection.transaction():
            task = self.connection.execute(
                """
                SELECT t.task_id, t.status
                FROM tasks AS t JOIN sandbox_leases AS l ON l.task_id = t.task_id
                WHERE l.lease_id = %s AND l.sandbox_id = %s AND t.sandbox_id = l.sandbox_id
                FOR UPDATE OF t
                """,
                (lease_id, sandbox_id),
            ).fetchone()
            if task is None:
                return False
            if task["status"] in CANCELLABLE_STATUSES:
                self.cancel_task(task["task_id"], "sandbox destroyed by lifecycle request")
            return self.clear_sandbox_if_terminal(task["task_id"], sandbox_id)

    def requeue_expired_leases(self) -> int:
        with self.connection.transaction():
            rows = self.connection.execute(
                """
                DELETE FROM sandbox_leases
                WHERE expires_at <= CURRENT_TIMESTAMP
                RETURNING task_id, episode_id
                """
            ).fetchall()
            for row in rows:
                # V2.1 cannot restore the guest, phase or dialogue. Preserve the lost
                # attempt and let retry_errored_trials allocate a new episode and budget.
                updated = self.connection.execute(
                    """
                    UPDATE tasks
                    SET status = CASE WHEN runtime_backend = 'osworld' AND eval_id IS NOT NULL
                                           AND starts_with(app_image, %s)
                                      THEN 'FAILED' ELSE 'QUEUED' END,
                        sandbox_id = NULL, updated_at = CURRENT_TIMESTAMP
                    WHERE task_id = %s
                      AND runtime_backend IN ('firecracker', 'docker', 'emulator', 'osworld')
                      AND status IN ('ALLOCATING', 'RUNNING_ENV', 'WAITING_MODEL')
                    RETURNING status
                    """,
                    (v21.PREFIX, row["task_id"]),
                ).fetchone()
                if updated is None:
                    continue
                self.connection.execute(
                    """
                    UPDATE episodes
                    SET status = %s, updated_at = CURRENT_TIMESTAMP,
                        result = CASE WHEN %s THEN jsonb_build_object('error', 'OSWorld V2.1 sandbox lease expired')
                                      ELSE result END
                    WHERE task_id = %s AND episode_id = %s
                      AND status IN ('ALLOCATING', 'RUNNING_ENV', 'WAITING_MODEL')
                    """,
                    (updated['status'], updated['status'] == 'FAILED', row["task_id"], row["episode_id"]),
                )
            return len(rows)

    def mark_waiting_model(self, task_id: str, episode_id: str, lease_id: str | None = None) -> bool:
        with self.connection.transaction():
            if lease_id is not None and not self._has_valid_lease(lease_id, task_id, episode_id):
                return False
            updated = self.connection.execute(
                """
                UPDATE tasks AS t
                SET status = 'WAITING_MODEL', updated_at = CURRENT_TIMESTAMP
                FROM episodes AS e
                WHERE t.task_id = %s AND e.task_id = t.task_id
                  AND e.episode_id = %s
                  AND t.status = 'RUNNING_ENV' AND e.status = 'RUNNING_ENV'
                """,
                (task_id, episode_id),
            )
            if updated.rowcount != 1:
                return False
            episode_updated = self.connection.execute(
                """
                UPDATE episodes
                SET status = 'WAITING_MODEL', updated_at = CURRENT_TIMESTAMP
                WHERE task_id = %s AND episode_id = %s AND status = 'RUNNING_ENV'
                """,
                (task_id, episode_id),
            )
            if episode_updated.rowcount != 1:
                raise RuntimeError("running task episode is missing")
            return True

    def mark_running_after_model(self, task_id: str, episode_id: str, lease_id: str | None = None) -> bool:
        with self.connection.transaction():
            if lease_id is not None and not self._has_valid_lease(lease_id, task_id, episode_id):
                return False
            updated = self.connection.execute(
                """
                UPDATE tasks AS t
                SET status = 'RUNNING_ENV', updated_at = CURRENT_TIMESTAMP
                FROM episodes AS e
                WHERE t.task_id = %s AND e.task_id = t.task_id
                  AND e.episode_id = %s
                  AND t.status = 'WAITING_MODEL' AND e.status = 'WAITING_MODEL'
                """,
                (task_id, episode_id),
            )
            if updated.rowcount != 1:
                return False
            episode_updated = self.connection.execute(
                """
                UPDATE episodes
                SET status = 'RUNNING_ENV', updated_at = CURRENT_TIMESTAMP
                WHERE task_id = %s AND episode_id = %s AND status = 'WAITING_MODEL'
                """,
                (task_id, episode_id),
            )
            if episode_updated.rowcount != 1:
                raise RuntimeError("waiting task episode is missing")
            return True

    def record_step(
        self,
        task_id: str,
        episode_id: str,
        step_id: int,
        observation: dict[str, Any],
        action: dict[str, Any],
        reward: dict[str, Any],
        done: bool,
        lease_id: str | None = None,
        model_output: dict[str, Any] | None = None,
        final_observation: dict[str, Any] | None = None,
    ) -> bool:
        with self.connection.transaction():
            existing = self.connection.execute(
                """
                SELECT 1
                FROM steps
                WHERE episode_id = %s AND step_id = %s
                """,
                (episode_id, step_id),
            ).fetchone()
            if existing is not None:
                return False

            current = self.connection.execute(
                """
                SELECT t.current_step, t.status, e.status AS episode_status
                FROM tasks AS t
                JOIN episodes AS e ON e.task_id = t.task_id
                WHERE t.task_id = %s AND e.episode_id = %s
                FOR UPDATE OF t, e
                """,
                (task_id, episode_id),
            ).fetchone()
            if current is None:
                raise TaskNotFoundError
            if lease_id is not None and not self._has_valid_lease(lease_id, task_id, episode_id):
                raise TaskStateConflictError("sandbox lease expired")
            if (
                current["status"] != "RUNNING_ENV"
                or current["episode_status"] != "RUNNING_ENV"
                or current["current_step"] != step_id
            ):
                raise TaskStateConflictError

            self.connection.execute(
                """
                INSERT INTO steps (episode_id, step_id, observation, action, reward, done, model_output)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    episode_id,
                    step_id,
                    Json(observation),
                    Json(action),
                    Json(reward),
                    done,
                    Json(model_output) if model_output is not None else None,
                ),
            )
            status = (
                "SUCCEEDED"
                if done and reward.get("success") is True
                else "FAILED"
                if done
                else "RUNNING_ENV"
            )
            self.connection.execute(
                """
                UPDATE tasks
                SET status = %s, current_step = current_step + 1,
                    updated_at = CURRENT_TIMESTAMP
                WHERE task_id = %s
                """,
                (status, task_id),
            )
            if done:
                self.connection.execute(
                    """
                    UPDATE episodes
                    SET status = %s, result = %s, updated_at = CURRENT_TIMESTAMP
                    WHERE task_id = %s AND episode_id = %s
                    """,
                    (
                        status,
                        Json({"final_reward": reward, "final_observation": final_observation}),
                        task_id,
                        episode_id,
                    ),
                )
            else:
                self.connection.execute(
                    """
                    UPDATE episodes
                    SET status = %s, updated_at = CURRENT_TIMESTAMP
                    WHERE task_id = %s AND episode_id = %s
                    """,
                    (status, task_id, episode_id),
                )
            return True

    def mark_failed_execution(
        self,
        task_id: str,
        episode_id: str,
        reason: str,
        lease_id: str | None = None,
    ) -> bool:
        result = {"error": reason[:500]}
        with self.connection.transaction():
            if lease_id is not None and not self._has_valid_lease(lease_id, task_id, episode_id):
                return False
            updated = self.connection.execute(
                """
                UPDATE tasks AS t
                SET status = 'FAILED', updated_at = CURRENT_TIMESTAMP
                FROM episodes AS e
                WHERE t.task_id = %s AND e.task_id = t.task_id
                  AND e.episode_id = %s
                  AND t.status = 'RUNNING_ENV' AND e.status = 'RUNNING_ENV'
                RETURNING t.task_id
                """,
                (task_id, episode_id),
            ).fetchone()
            if updated is None:
                return False
            episode_updated = self.connection.execute(
                """
                UPDATE episodes
                SET status = 'FAILED', result = %s, updated_at = CURRENT_TIMESTAMP
                WHERE task_id = %s AND episode_id = %s AND status = 'RUNNING_ENV'
                """,
                (Json(result), task_id, episode_id),
            )
            if episode_updated.rowcount != 1:
                raise RuntimeError("failed task episode is missing")
            return True

    def _has_valid_lease(self, lease_id: str, task_id: str, episode_id: str) -> bool:
        return self.connection.execute(
            """
            SELECT 1
            FROM sandbox_leases
            WHERE lease_id = %s AND task_id = %s AND episode_id = %s
              AND expires_at > CURRENT_TIMESTAMP
            """,
            (lease_id, task_id, episode_id),
        ).fetchone() is not None

    def list_canceled_sandboxes(self, runtime_backend: str) -> list[dict[str, str]]:
        with self.connection.transaction():
            return self.connection.execute(
                """
                SELECT task_id, sandbox_id
                FROM tasks
                WHERE status = 'CANCELED' AND sandbox_id IS NOT NULL
                  AND runtime_backend = %s
                """,
                (runtime_backend,),
            ).fetchall()

    def clear_sandbox_if_canceled(self, task_id: str, sandbox_id: str) -> bool:
        with self.connection.transaction():
            updated = self.connection.execute(
                """
                UPDATE tasks
                SET sandbox_id = NULL, updated_at = CURRENT_TIMESTAMP
                WHERE task_id = %s AND status = 'CANCELED' AND sandbox_id = %s
                """,
                (task_id, sandbox_id),
            )
            if updated.rowcount == 1:
                self.connection.execute(
                    "DELETE FROM sandbox_leases WHERE task_id = %s AND sandbox_id = %s",
                    (task_id, sandbox_id),
                )
            return updated.rowcount == 1

    def clear_sandbox_if_terminal(self, task_id: str, sandbox_id: str) -> bool:
        with self.connection.transaction():
            updated = self.connection.execute(
                """
                UPDATE tasks
                SET sandbox_id = NULL, updated_at = CURRENT_TIMESTAMP
                WHERE task_id = %s AND status IN ('SUCCEEDED', 'FAILED', 'CANCELED')
                  AND sandbox_id = %s
                """,
                (task_id, sandbox_id),
            )
            if updated.rowcount == 1:
                self.connection.execute(
                    "DELETE FROM sandbox_leases WHERE task_id = %s AND sandbox_id = %s",
                    (task_id, sandbox_id),
                )
            return updated.rowcount == 1

    def _create_response(self, task_id: str) -> dict[str, Any]:
        row = self.connection.execute(
            """
            SELECT t.task_id, e.episode_id, t.status, t.created_at
            FROM tasks AS t
            JOIN episodes AS e ON e.task_id = t.task_id
            WHERE t.task_id = %s
            """,
            (task_id,),
        ).fetchone()
        if row is None:
            raise RuntimeError("created task is missing")
        return row

    def _fetch_task(self, task_id: str) -> dict[str, Any] | None:
        return self.connection.execute(
            """
            SELECT
                t.task_id, t.task_type, t.instruction, t.app_image,
                t.policy_version, t.max_steps, t.priority, t.status,
                t.sandbox_id, t.current_step, t.started_at, t.runtime_backend,
                t.created_at, t.updated_at,
                e.episode_id, e.status AS episode_status,
                e.environment_version, e.seed, e.result, e.actual_runtime_backend,
                e.cancel_reason, e.created_at AS episode_created_at,
                e.updated_at AS episode_updated_at
            FROM tasks AS t
            JOIN episodes AS e ON e.task_id = t.task_id
            WHERE t.task_id = %s
            """,
            (task_id,),
        ).fetchone()

    @staticmethod
    def _fingerprint(values: dict[str, Any]) -> str:
        payload = json.dumps(
            values,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @staticmethod
    def _task_response(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "task_id": row["task_id"],
            "task_type": row["task_type"],
            "instruction": row["instruction"],
            "app_image": row["app_image"],
            "policy_version": row["policy_version"],
            "runtime_backend": row["runtime_backend"],
            "max_steps": row["max_steps"],
            "priority": row["priority"],
            "status": row["status"],
            "sandbox_id": row["sandbox_id"],
            "current_step": row["current_step"],
            "episode_id": row["episode_id"],
            "started_at": row["started_at"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "episode": {
                "episode_id": row["episode_id"],
                "task_id": row["task_id"],
                "status": row["episode_status"],
                "environment_version": row["environment_version"],
                "runtime_backend": row["actual_runtime_backend"],
                "actual_runtime_backend": row["actual_runtime_backend"],
                "seed": row["seed"],
                "result": row["result"],
                "cancel_reason": row["cancel_reason"],
                "created_at": row["episode_created_at"],
                "updated_at": row["episode_updated_at"],
            },
        }
