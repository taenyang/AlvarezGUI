from __future__ import annotations

import hashlib
import json
import statistics
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse
from urllib.request import url2pathname

import psycopg
from psycopg.types.json import Json
from pydantic import BaseModel, Field, model_validator

from alvarezgui.config import LEGACY_EMULATOR, RuntimeBackend
from alvarezgui.h800_pool import POOL_KEYS
from alvarezgui.node_agent import osworld_v2_tasks as v21
from alvarezgui.node_agent.android_tasks import default_instruction
from alvarezgui.policy_output import OutputFormat, invalid_policy_output
from alvarezgui.registry import ADAPTER_SQL, RegistryStore, TaskSpec, VersionNotFoundError
from alvarezgui.task_store import AW_HOME_GROUP, IdempotencyConflictError, TaskCreateRequest, TaskStore

ACTIVE_STATUSES = ("QUEUED", "ALLOCATING", "RUNNING_ENV", "WAITING_MODEL")


class StillActiveError(Exception):
    """Deleting would race a sandbox or training agent that still owns the work."""


class EvaluationNotReadyError(Exception):
    pass


class RuntimeBackendRetiredError(Exception):
    """A historical runtime cannot be used to create new work."""


EVAL_PRIORITY = 4  # Below ROLLOUT_PRIORITY: online RL must not starve behind a large eval queue.
# Automatic attempts per evaluation slot (model, task, seed) after infrastructure errors.
# An explicit console retry may exceed this limit. Backoff spans ~17.5 minutes before jitter.
MAX_TRIAL_ATTEMPTS = 6
AUTOMATIC_RETRY_BATCH = 5
CIRCUIT_ERROR_COUNT = 20


def _retry_delay_seconds(attempts: int, slot: tuple[Any, ...]) -> float:
    """Deterministic exponential backoff with jitter; a restart replays the same schedule."""
    base = min(300, 30 * 2 ** (attempts - 1))
    digest = hashlib.sha256(repr(slot).encode()).digest()
    jitter = 0.8 + int.from_bytes(digest[:8]) / 2**64 * 0.4
    return base * jitter


def _retry_due(row: dict[str, Any], attempts: int, slot: tuple[Any, ...]) -> bool:
    delay = _retry_delay_seconds(attempts, slot)
    return datetime.now(timezone.utc) >= row["updated_at"] + timedelta(seconds=delay)


# A public deployment of the same weights does not make an evaluation ready.
READY_MODELS_SQL = """ARRAY(
                      SELECT v.version FROM jsonb_array_elements_text(ev.model_versions) AS v(version)
                      WHERE ev.model_endpoint IS NOT NULL OR EXISTS (
                          SELECT 1 FROM evaluation_model_endpoints AS me
                          WHERE me.eval_id = ev.eval_id AND me.model_version = v.version AND me.endpoint IS NOT NULL)
                      ORDER BY v.version)"""
ROLLOUT_PRIORITY = 5


class NodeHeartbeat(BaseModel):
    role: str = Field(pattern="^(microvm|docker|gpu)$")
    address: str = Field(default="", max_length=200)
    # ``{key: default}``; a ``max_<key>`` entry makes ``key`` adjustable in the console up to that value.
    capacity: dict[str, Any] = Field(default_factory=dict)
    resources: dict[str, Any] = Field(default_factory=dict)
    heartbeat_interval_seconds: int = Field(default=10, ge=1, le=600)


def effective_capacity(capacity: dict[str, Any], limits: dict[str, Any]) -> dict[str, Any]:
    """The node's reported capacity with console limits applied, never above its ``max_<key>``."""
    merged = dict(capacity)
    for key, value in limits.items():
        ceiling = capacity.get(f"max_{key}")
        if type(ceiling) is int and type(value) is int:
            merged[key] = min(value, ceiling)
    return merged


class EvaluationRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=100, pattern=r"(?s).*\S.*")
    model_versions: list[str] = Field(min_length=1, max_length=6)
    # Per-arm opt-in. Persist on each trial, including infrastructure retries.
    home_open_app_versions: list[str] = Field(default_factory=list)
    tasks: list[TaskSpec] = Field(min_length=1)
    trials_per_task: int = Field(default=1, ge=1, le=50)
    max_steps: int = Field(default=5, ge=1, le=500)
    # "fixed": every task gets max_steps. "official": an AndroidWorld task gets upstream's own budget,
    # int(10 * complexity) (10-120 steps); other task types keep max_steps.
    step_budget: Literal["fixed", "official"] = "fixed"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    seed: int = 0
    runtime_backend: Literal["auto"] | RuntimeBackend = "auto"
    # The H800 launcher deploys the models for this evaluation; older evaluations may record "4090".
    accelerator: Literal["h800"] = "h800"
    # None: each model serves the format it was trained on (a base model defaults to action-v1).
    # Set it to collect trajectories in thought-action-v1, which a base model learns from the prompt;
    # a fine-tuned checkpoint rejects a format other than its own.
    output_format: OutputFormat | None = None
    run_id: str | None = None

    def backend_for(self, spec: TaskSpec) -> str:
        if spec.task_type == "android_world":
            from alvarezgui.node_agent.android_world_tasks import parse_app_image, runtime_for_task

            name, _ = parse_app_image(spec.app_image)  # TaskSpec already validated the image.
            return runtime_for_task(name)
        if spec.task_type == "osworld":
            return "osworld"
        # Android fixtures can run on either worker.
        return "firecracker" if self.runtime_backend == "auto" else self.runtime_backend

    @model_validator(mode="after")
    def _bounded(self) -> "EvaluationRequest":
        from alvarezgui.node_agent.android_world_tasks import is_formal_eval_image

        v2 = [s for s in self.tasks if s.app_image in v21.IMAGES]
        if v2:
            if len(v2) != len(self.tasks) or any(s.task_type != 'osworld' for s in v2):
                raise ValueError('OSWorld V2.1 requires a separate evaluation')
            if any(s.instruction is not None for s in v2) or self.step_budget != 'fixed':
                raise ValueError('OSWorld V2.1 uses official task instructions and a fixed step budget')
            if len({s.app_image for s in v2}) != len(v2):
                raise ValueError('duplicate OSWorld V2.1 task')
            if 'max_steps' not in self.model_fields_set:
                self.max_steps = 200
        elif self.max_steps > 80:
            raise ValueError('max_steps above 80 requires OSWorld V2.1')
        if self.home_open_app_versions and (
            not set(self.home_open_app_versions) <= set(self.model_versions)
            or any(spec.task_type != "android_world" for spec in self.tasks)
        ):
            raise ValueError("home_open_app_versions requires selected AndroidWorld models")
        if any(spec.task_type == "osworld" for spec in self.tasks):
            from alvarezgui.node_agent.osworld_tasks import DRIVE_TASKS, drive_settings_dir

            if self.output_format in ('thought-memory-action-v2', 'android-transition-v6', 'android-tool-v7'):
                raise ValueError('memory protocol is Android only')
            if any(spec.task_type != "osworld" for spec in self.tasks):
                raise ValueError("OSWorld and Android require separate model action protocols")
            # Refuse an unconfigured Drive batch before allocating desktops or starting model inference.
            if any(spec.app_image.removeprefix("osworld:") in DRIVE_TASKS for spec in self.tasks):
                if drive_settings_dir() is None:
                    raise ValueError("OSWorld 题集包含 Google Drive 任务，请先配置专用测试账号；初始化可能删除云端文件")
        elif self.output_format in ('desktop-thought-memory-action-v2', 'desktop-transition-v6', 'desktop-tool-v7'):
            raise ValueError('desktop memory requires OSWorld tasks')
        elif self.runtime_backend == "osworld" and not self.run_id:
            raise ValueError("osworld runtime requires OSWorld tasks")
        for spec in self.tasks:
            # Older training agents sent the rollout backend even for an unrelated evaluation pool.
            if not self.run_id and self.runtime_backend not in ("auto", self.backend_for(spec)):
                raise ValueError(f"{spec.app_image} requires {self.backend_for(spec)}; use runtime_backend=auto")
            if spec.task_type == "android_world":
                if not is_formal_eval_image(spec.app_image):
                    raise ValueError("AndroidWorld non-preflighted seed")
                if spec.instruction is not None:
                    raise ValueError("AndroidWorld evaluations use the frozen task instruction")
        return self


def task_max_steps(request: EvaluationRequest, spec: TaskSpec) -> int:
    """The step limit one trial runs under; the evaluation's max_steps stays as recorded (the fixed value)."""
    if request.step_budget == "official" and spec.task_type == "android_world":
        from alvarezgui.node_agent.android_world_tasks import official_max_steps, parse_app_image

        parsed = parse_app_image(spec.app_image)
        if parsed is not None:
            return official_max_steps(parsed[0])
    return request.max_steps


class ModelEndpointRequest(BaseModel):
    """Both set to publish an H800 model service, both null to withdraw it."""

    endpoint: str | None = Field(default=None, pattern=r"^http://[A-Za-z0-9.-]+:\d{1,5}$")
    token: str | None = Field(default=None, min_length=16, max_length=200)

    @model_validator(mode="after")
    def _together(self) -> "ModelEndpointRequest":
        if (self.endpoint is None) != (self.token is None):
            raise ValueError("endpoint and token must be set together")
        return self


class VersionEndpointRequest(ModelEndpointRequest):
    model_version: str = Field(min_length=1, max_length=200)


class ServingFailure(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


class DeploymentStatusRequest(ModelEndpointRequest):
    """The launcher reports a resident H800 deployment: its endpoint, or None plus why it is not serving."""

    rsi_owner: str | None = Field(default=None, min_length=1)
    error: str | None = Field(default=None, max_length=2000)


class RolloutGroup(BaseModel):
    group_id: str = Field(min_length=1, max_length=200)
    task: TaskSpec

    @model_validator(mode='after')
    def _training_task(self):
        if self.task.app_image in v21.IMAGES:
            raise ValueError('OSWorld V2.1 tasks are evaluation-only')
        return self


class RolloutRetryRequest(BaseModel):
    round: int = Field(ge=0)
    max_attempts: int = Field(ge=1, le=10)


class RolloutRequest(BaseModel):
    round: int = Field(ge=0)
    # Dynamic sampling appends fresh slots to the same group instead of replacing its original rollouts.
    slot_offset: int = Field(default=0, ge=0)
    policy_version: str = Field(min_length=1)
    group_size: int = Field(ge=2, le=16)
    max_steps: int = Field(ge=1, le=50)
    temperature: float = Field(ge=0.0, le=2.0)
    seed: int = 0
    groups: list[RolloutGroup] = Field(min_length=1, max_length=16)


def trial_outcome(status: str, result: dict[str, Any] | None) -> str:
    """Classify a finished task for evaluation tables."""
    if status == "SUCCEEDED":
        return "success"
    if status == "CANCELED":
        return "canceled"
    if status in ACTIVE_STATUSES:
        return "queued" if status == "QUEUED" else "running"
    result = result or {}
    if "final_reward" in result:
        return "unsuccessful"
    error = str(result.get("error", ""))
    if invalid_policy_output(error):
        return "invalid_output"
    if "maximum task steps" in error:
        return "max_steps"
    return "error"


_V7_CHECKS = ('tool', 'arguments', 'decision', 'memory', 'terminal')


def _output_counts(steps: list[dict[str, Any]]) -> Counter:
    """Count observations, not assumptions: a skipped check or missing finish reason is unknown."""
    counts = Counter()
    for step in steps:
        output = step.get('model_output')
        if not output or not isinstance(output, dict):
            continue
        if (output.get('invalid') is True or (step.get('reward') or {}).get('invalid_action') is True
                or (step.get('action') or {}).get('reason') == 'invalid_output'):
            counts['rejected'] += 1
        audit = output.get('v7_audit')
        if not isinstance(audit, dict) or audit.get('revision') != 'audit-v2':
            continue
        counts['audited'] += 1
        checks = audit.get('checks')
        if isinstance(checks, dict):
            for name in _V7_CHECKS:
                value = checks.get(name)
                if isinstance(value, bool):
                    counts[name + '_checked'] += 1
                    counts[name] += int(value)
        if isinstance(audit.get('truncated'), bool):
            counts['truncated_checked'] += 1
            counts['truncated'] += int(audit['truncated'])
    return counts


def _output_summary(scored: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter()
    total = 0
    for trial in scored:
        observed = trial.get('_output_counts')
        if observed is None:
            observed = _output_counts(trial.get('step_records', []))
        counts.update(observed)
        # Older workers ended the trial without writing its rejected response to steps.
        # New workers already include it in model_steps. Count that attempt exactly once.
        missing = int(trial['outcome'] == 'invalid_output' and not observed['rejected'])
        total += trial['model_steps'] + missing
        counts['rejected'] += missing
    accepted = total - counts['rejected']
    summary = dict(output_attempts=total, execution_rejections=counts['rejected'],
                   format_rate=accepted / total if total else None)
    if counts['audited']:
        summary['v7_audit'] = dict(revision='audit-v2', audited=counts['audited'])
        for name in (*_V7_CHECKS, 'truncated'):
            checked = counts[name + '_checked']
            summary['v7_audit'][name] = dict(count=counts[name], checked=checked,
                                            rate=counts[name] / checked if checked else None)
    return summary


def summarize_trials(trials: list[dict[str, Any]]) -> dict[str, Any]:
    finished = [t for t in trials if t["outcome"] not in {"queued", "running"}]
    scored = [t for t in finished if t["outcome"] not in {"canceled", "error"}]
    successes = sum(t["outcome"] == "success" for t in scored)
    invalid = sum(t["outcome"] == "invalid_output" for t in scored)
    latencies = sorted(latency for t in scored for latency in t["latencies_ms"])
    # pass@k: a task counts once if any of its k trials succeeded (k = trials_per_task).
    passed: dict[tuple[str, str], bool] = {}
    for t in scored:
        key = (t["task_type"], t["app_image"])
        passed[key] = passed.get(key, False) or t["outcome"] == "success"
    # Missing final_reward is not a measured zero. Keep the existing platform
    # denominator separate from the raw OSWorld score and its coverage.
    osworld = {}
    if trials and all(t['task_type'] == 'osworld' for t in trials):
        grades = [t['reward_total'] for t in finished if t.get('graded')]
        osworld = {
            'graded': len(grades),
            'grading_coverage': len(grades) / len(trials),
            'mean_graded_reward': statistics.fmean(grades) if grades else None,
            'mean_all_reward': sum(grades) / len(trials) if len(finished) == len(trials) else None,
            'graded_at_limit': sum(t.get('termination_reason') == 'max_steps' for t in finished),
        }
        if all(t['app_image'] in v21.IMAGES for t in trials):
            complete = len(grades) == len(trials) and {t['app_image'] for t in trials} == set(v21.IMAGES)
            osworld.update(benchmark=v21.RELEASE, mean_score=statistics.fmean(grades) if complete else None,
                           partial_successes=sum(0 < score < 1 for score in grades))
    return {
        **osworld,
        "trials": len(trials),
        "finished": len(finished),
        "scored": len(scored),
        "successes": successes,
        "success_rate": successes / len(scored) if scored else None,
        "tasks_scored": len(passed),
        "tasks_passed": sum(passed.values()),
        "pass_at_k": sum(passed.values()) / len(passed) if passed else None,
        "mean_reward": statistics.fmean(t["reward_total"] for t in scored) if scored else None,
        "mean_steps": statistics.fmean(t["steps"] for t in scored) if scored else None,
        "invalid_outputs": invalid,
        **_output_summary(scored),
        "latency_p50_ms": _percentile(latencies, 0.5),
        "latency_p95_ms": _percentile(latencies, 0.95),
        "outcomes": {name: sum(t["outcome"] == name for t in trials) for name in sorted({t["outcome"] for t in trials})},
    }


def _percentile(values: list[int], q: float) -> float | None:
    if not values:
        return None
    return float(values[min(len(values) - 1, round(q * (len(values) - 1)))])


def screenshot_path(image_uri: str | None, roots: list[Path]) -> Path | None:
    """Map a stored file:// screenshot URI to a path inside an allowed artifact root."""
    if not image_uri:
        return None
    parsed = urlparse(image_uri)
    if parsed.scheme != "file" or parsed.netloc:
        return None
    path = Path(url2pathname(parsed.path)).resolve()
    if not any(path.is_relative_to(root.resolve()) for root in roots):
        return None
    return path if path.is_file() else None


class ConsoleStore:
    def __init__(self, connection: psycopg.Connection) -> None:
        self.connection = connection

    # --- nodes and sandboxes -------------------------------------------------

    def heartbeat_node(self, node_id: str, beat: NodeHeartbeat) -> dict[str, Any]:
        """Record the beat; returns the node's effective capacity so it can apply console limits."""
        with self.connection.transaction():
            row = self.connection.execute(
                """
                INSERT INTO nodes (node_id, role, address, capacity, resources,
                                   heartbeat_interval_seconds, last_heartbeat_at)
                VALUES (%s, %s, %s, %s, %s, %s, CURRENT_TIMESTAMP)
                ON CONFLICT (node_id) DO UPDATE SET
                    role = EXCLUDED.role, address = EXCLUDED.address,
                    capacity = EXCLUDED.capacity, resources = EXCLUDED.resources,
                    heartbeat_interval_seconds = EXCLUDED.heartbeat_interval_seconds,
                    last_heartbeat_at = CURRENT_TIMESTAMP
                RETURNING capacity, limits
                """,
                (
                    node_id,
                    beat.role,
                    beat.address,
                    Json(beat.capacity),
                    Json(beat.resources),
                    beat.heartbeat_interval_seconds,
                ),
            ).fetchone()
        return effective_capacity(row["capacity"], row["limits"])

    def set_node_limits(self, node_id: str, limits: dict[str, int]) -> dict[str, Any]:
        """Store console concurrency limits; each must lie within the node's reported ``max_<key>``."""
        if not limits:
            raise ValueError("no limit given")
        with self.connection.transaction():
            row = self.connection.execute(
                "SELECT capacity FROM nodes WHERE node_id = %s FOR UPDATE", (node_id,)
            ).fetchone()
            if row is None:
                raise LookupError(node_id)
            for key, value in limits.items():
                ceiling = row["capacity"].get(f"max_{key}")
                if type(ceiling) is not int:
                    raise ValueError(f"{key} is not adjustable on {node_id}")
                minimum = 0 if key in POOL_KEYS else 1
                if type(value) is not int or not minimum <= value <= ceiling:
                    raise ValueError(f"{key} must be between {minimum} and {ceiling}")
            row = self.connection.execute(
                "UPDATE nodes SET limits = limits || %s::jsonb WHERE node_id = %s RETURNING capacity, limits",
                (Json(limits), node_id),
            ).fetchone()
        return {"node_id": node_id, "capacity": effective_capacity(row["capacity"], row["limits"]),
                "limits": row["limits"]}

    def list_nodes(self) -> list[dict[str, Any]]:
        with self.connection.transaction():
            rows = self.connection.execute(
                """
                SELECT n.node_id, n.role, n.address, n.capacity, n.limits, n.resources,
                       n.last_heartbeat_at,
                       CASE WHEN n.last_heartbeat_at
                                 < CURRENT_TIMESTAMP - 3 * n.heartbeat_interval_seconds * INTERVAL '1 second'
                            THEN 'UNREACHABLE' ELSE 'READY' END AS status,
                       (SELECT count(*) FROM sandbox_leases l
                        JOIN tasks t ON t.task_id = l.task_id
                        WHERE l.node_id = n.node_id
                          AND t.runtime_backend IN ('firecracker', 'docker', 'emulator', 'osworld')
                          AND l.expires_at > CURRENT_TIMESTAMP) AS active_sandboxes
                FROM nodes AS n ORDER BY n.role DESC, n.node_id
                """
            ).fetchall()
        for row in rows:
            row["capacity"] = effective_capacity(row["capacity"], row["limits"])
        return rows

    def list_sandboxes(self) -> list[dict[str, Any]]:
        with self.connection.transaction():
            return self.connection.execute(
                """
                SELECT t.sandbox_id, t.task_id, t.status AS task_status, t.task_type,
                       t.policy_version, t.current_step, t.max_steps, t.run_id, t.eval_id,
                       t.runtime_backend, e.episode_id, l.node_id, l.lease_id,
                       GREATEST(0, EXTRACT(EPOCH FROM l.expires_at - CURRENT_TIMESTAMP))::int
                           AS lease_remaining_seconds,
                       (SELECT max(s.step_id) FROM steps s WHERE s.episode_id = e.episode_id) AS latest_step
                FROM tasks AS t
                JOIN episodes AS e ON e.task_id = t.task_id
                LEFT JOIN sandbox_leases AS l ON l.task_id = t.task_id
                WHERE t.sandbox_id IS NOT NULL
                  AND t.runtime_backend IN ('firecracker', 'docker', 'emulator', 'osworld')
                ORDER BY t.started_at NULLS LAST
                """
            ).fetchall()

    def task_status_counts(self) -> dict[str, int]:
        with self.connection.transaction():
            rows = self.connection.execute(
                "SELECT status, count(*) AS count FROM tasks GROUP BY status"
            ).fetchall()
        return {row["status"]: row["count"] for row in rows}

    # --- episodes ------------------------------------------------------------

    def get_episode(self, episode_id: str) -> dict[str, Any] | None:
        with self.connection.transaction():
            episode = self.connection.execute(
                """
                SELECT e.episode_id, e.status, e.result, e.created_at, e.updated_at,
                       t.task_id, t.task_type, t.app_image, t.instruction, t.policy_version,
                       t.max_steps, t.current_step, t.temperature, t.seed, t.sandbox_id,
                       t.runtime_backend, e.actual_runtime_backend,
                       t.run_id, t.round, t.group_id, t.eval_id, t.status AS task_status
                FROM episodes AS e JOIN tasks AS t ON t.task_id = e.task_id
                WHERE e.episode_id = %s
                """,
                (episode_id,),
            ).fetchone()
            if episode is None:
                return None
            steps = self.connection.execute(
                """
                SELECT step_id, observation, action, reward, done, model_output, created_at
                FROM steps WHERE episode_id = %s ORDER BY step_id
                """,
                (episode_id,),
            ).fetchall()
        result = episode["result"] or {}
        episode["outcome"] = trial_outcome(episode["task_status"], result)
        episode["has_final_screenshot"] = bool((result.get("final_observation") or {}).get("image_uri"))
        if "final_observation" in result:
            result = {**result, "final_observation": _public_observation(result["final_observation"])}
        episode["result"] = result
        episode["steps"] = [
            {**step, "observation": _public_observation(step["observation"])} for step in steps
        ]
        return episode

    def step_image_uri(self, episode_id: str, step_id: int | None) -> str | None:
        with self.connection.transaction():
            if step_id is None:
                row = self.connection.execute(
                    "SELECT result->'final_observation'->>'image_uri' AS uri FROM episodes WHERE episode_id = %s",
                    (episode_id,),
                ).fetchone()
            else:
                row = self.connection.execute(
                    "SELECT observation->>'image_uri' AS uri FROM steps WHERE episode_id = %s AND step_id = %s",
                    (episode_id, step_id),
                ).fetchone()
        return None if row is None else row["uri"]

    def latest_image_uri(self, sandbox_id: str) -> str | None:
        with self.connection.transaction():
            row = self.connection.execute(
                """
                SELECT s.observation->>'image_uri' AS uri
                FROM tasks t JOIN episodes e ON e.task_id = t.task_id
                JOIN steps s ON s.episode_id = e.episode_id
                WHERE t.sandbox_id = %s ORDER BY s.step_id DESC LIMIT 1
                """,
                (sandbox_id,),
            ).fetchone()
        return None if row is None else row["uri"]

    # --- evaluations ---------------------------------------------------------

    def create_evaluation(self, request: EvaluationRequest, idempotency_key: str) -> tuple[dict[str, Any], bool]:
        values = request.model_dump(mode="json")
        backends = [request.backend_for(spec) for spec in request.tasks]
        runtime_backend = backends[0] if len(set(backends)) == 1 else "mixed"
        fingerprint_values = dict(values)
        if request.runtime_backend == "auto" and runtime_backend != "mixed":
            # Preserve idempotency for pre-auto requests that defaulted to Firecracker.
            fingerprint_values["runtime_backend"] = runtime_backend
        if not request.home_open_app_versions:
            del fingerprint_values["home_open_app_versions"]
        if request.output_format is None:
            del fingerprint_values["output_format"]
        if request.step_budget == "fixed":  # replays of requests made before step_budget existed
            del fingerprint_values["step_budget"]
        digest = lambda fields: hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()
        fingerprint = digest(fingerprint_values)
        # Replays of requests made before later fields existed: runtime_backend (then always firecracker),
        # and accelerator (then defaulting to 4090, which was left out of the fingerprint).
        variants = [fingerprint_values]
        if fingerprint_values["runtime_backend"] == "emulator":
            variants.append(dict(fingerprint_values, runtime_backend=LEGACY_EMULATOR))
        if fingerprint_values["runtime_backend"] == "firecracker":
            legacy = {key: value for key, value in fingerprint_values.items() if key != "runtime_backend"}
            variants.append(legacy)
            if request.name is None:
                variants.append({key: value for key, value in legacy.items() if key != "name"})
        variants += [{key: value for key, value in fields.items() if key != "accelerator"} for fields in variants]
        accepted_fingerprints = {digest(fields) for fields in variants}
        eval_id = f"eval_{uuid.uuid4().hex}"
        evaluation_name = request.name or f"评测 {eval_id}"
        seeds = [request.seed + index for index in range(request.trials_per_task)]
        with self.connection.transaction():
            existing = self.connection.execute(
                """
                SELECT ev.eval_id, ev.name,
                       (SELECT CASE WHEN min(runtime_backend) <> max(runtime_backend) THEN 'mixed'
                                    ELSE min(runtime_backend) END FROM tasks WHERE eval_id = ev.eval_id) AS runtime_backend,
                       ev.request_fingerprint
                FROM evaluations AS ev WHERE ev.idempotency_key = %s
                """,
                (idempotency_key,),
            ).fetchone()
            if existing is not None:
                if existing["request_fingerprint"] not in accepted_fingerprints:
                    raise IdempotencyConflictError
                return {
                    "eval_id": existing["eval_id"],
                    "name": existing["name"],
                    "runtime_backend": existing["runtime_backend"],
                }, False
            RegistryStore(self.connection).require_full_weights(request.model_versions)
            if request.tasks[0].app_image in v21.IMAGES:
                available = {i for node in self.list_nodes() for i in v21.node_images(node)}
                missing = {s.app_image for s in request.tasks} - available
                if missing:
                    raise EvaluationNotReadyError(
                        f'OSWorld V2.1 有 {len(missing)} 题无已验收的在线 Worker，未启动评测')
            if request.run_id is not None:
                run = self.connection.execute(
                    "SELECT runtime_backend FROM training_runs WHERE run_id = %s",
                    (request.run_id,),
                ).fetchone()
                if run is None:
                    raise VersionNotFoundError(f"training run not found: {request.run_id}")
                if run["runtime_backend"] == "fake":
                    raise RuntimeBackendRetiredError("historical fake runtime is read-only")
            self.connection.execute(
                """
                INSERT INTO evaluations (eval_id, name, run_id, model_versions, task_set, trials_per_task,
                                         max_steps, temperature, seeds, idempotency_key, request_fingerprint,
                                         accelerator, output_format, step_budget)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    eval_id,
                    evaluation_name,
                    request.run_id,
                    Json(request.model_versions),
                    Json(values["tasks"]),
                    request.trials_per_task,
                    request.max_steps,
                    request.temperature,
                    Json(seeds),
                    idempotency_key,
                    fingerprint,
                    request.accelerator,
                    request.output_format,
                    request.step_budget,
                ),
            )
            # Hand baseline protection to the evaluation in the same transaction as admission.
            if request.run_id and idempotency_key == f"{request.run_id}:auto-eval":
                self.connection.execute(
                    "UPDATE training_runs SET baseline_pending = false WHERE run_id = %s AND baseline_pending "
                    "AND config->>'eval_baseline' = ANY(%s)", (request.run_id, request.model_versions),
                )
            tasks = TaskStore(self.connection)
            for model_version in request.model_versions:
                for task_index, spec in enumerate(request.tasks):
                    for seed in seeds:
                        tasks.create_task(
                            TaskCreateRequest(
                                task_type=spec.task_type,
                                instruction=spec.instruction or default_instruction(spec.task_type, spec.app_image),
                                app_image=spec.app_image,
                                policy_version=model_version,
                                max_steps=task_max_steps(request, spec),
                                priority=EVAL_PRIORITY,
                                temperature=request.temperature,
                                seed=seed,
                                runtime_backend=backends[task_index],
                            ),
                            f"{eval_id}:{model_version}:{task_index}:{seed}",
                            {"eval_id": eval_id, **({"group_id": AW_HOME_GROUP}
                                if model_version in request.home_open_app_versions else {})},
                        )
        return {"eval_id": eval_id, "name": evaluation_name, "runtime_backend": runtime_backend}, True

    def list_evaluations(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.connection.transaction():
            rows = self.connection.execute(
                f"""
                SELECT ev.eval_id, ev.name, ev.run_id, ev.model_versions, ev.task_set, ev.trials_per_task,
                       ev.step_budget, ev.max_steps, ev.seeds, ev.temperature, ev.created_at, ev.accelerator,
                       (ev.model_endpoint IS NOT NULL
                        OR cardinality({READY_MODELS_SQL}) = jsonb_array_length(ev.model_versions)) AS model_ready,
                       {READY_MODELS_SQL} AS ready_models,
                       CASE WHEN min(t.runtime_backend) <> max(t.runtime_backend) THEN 'mixed'
                            ELSE min(t.runtime_backend) END AS runtime_backend,
                       count(t.task_id) AS trials,
                       count(t.task_id) FILTER (WHERE t.status IN ('QUEUED','ALLOCATING','RUNNING_ENV','WAITING_MODEL'))
                           AS active,
                       count(t.task_id) FILTER (WHERE t.status = 'SUCCEEDED') AS successes,
                       count(t.task_id) FILTER (WHERE t.status = 'CANCELED') AS canceled
                FROM evaluations AS ev LEFT JOIN (
                    -- Latest attempt per slot: a retried trial counts once.
                    SELECT DISTINCT ON (eval_id, policy_version, task_type, app_image, seed) *
                    FROM tasks WHERE eval_id IS NOT NULL
                    ORDER BY eval_id, policy_version, task_type, app_image, seed, created_at DESC
                ) AS t ON t.eval_id = ev.eval_id
                GROUP BY ev.eval_id ORDER BY ev.created_at DESC LIMIT %s
                """,
                (limit,),
            ).fetchall()
        for row in rows:
            row["status"] = _evaluation_status(row["active"], row["canceled"])
        return rows

    def get_evaluation(self, eval_id: str) -> dict[str, Any] | None:
        with self.connection.transaction():
            evaluation = self.connection.execute(
                f"""
                SELECT ev.eval_id, ev.name, ev.run_id, ev.model_versions, ev.task_set, ev.trials_per_task, ev.max_steps,
                       ev.step_budget, ev.temperature, ev.seeds, ev.created_at, ev.accelerator,
                       (ev.model_endpoint IS NOT NULL
                        OR cardinality({READY_MODELS_SQL}) = jsonb_array_length(ev.model_versions)) AS model_ready,
                       {READY_MODELS_SQL} AS ready_models,
                       (SELECT CASE WHEN min(runtime_backend) <> max(runtime_backend) THEN 'mixed'
                                    ELSE min(runtime_backend) END FROM tasks WHERE eval_id = ev.eval_id) AS runtime_backend
                FROM evaluations AS ev WHERE ev.eval_id = %s
                """,
                (eval_id,),
            ).fetchone()
            if evaluation is None:
                return None
            trials = _latest_attempts(self._trials("t.eval_id = %s", (eval_id,)))
        summary = []
        for model_version in evaluation["model_versions"]:
            model_trials = [t for t in trials if t["policy_version"] == model_version]
            per_task = []
            for spec in evaluation["task_set"]:
                task_trials = [
                    t for t in model_trials
                    if t["task_type"] == spec["task_type"] and t["app_image"] == spec["app_image"]
                ]
                per_task.append({"task_type": spec["task_type"], "app_image": spec["app_image"],
                                 **summarize_trials(task_trials)})
            summary.append({"model_version": model_version, **summarize_trials(model_trials), "tasks": per_task})
        evaluation["status"] = _evaluation_status(
            sum(t["outcome"] in {"queued", "running"} for t in trials),
            sum(t["outcome"] == "canceled" for t in trials),
        )
        evaluation["summary"] = summary
        for trial in trials:
            trial.pop('_output_counts', None)
        evaluation["trials"] = trials
        return evaluation

    def evaluation_task_ids(self, eval_id: str) -> list[str] | None:
        """Active trial ids, or None if the evaluation does not exist."""
        with self.connection.transaction():
            if self.connection.execute("SELECT 1 FROM evaluations WHERE eval_id = %s", (eval_id,)).fetchone() is None:
                return None
            return [
                row["task_id"]
                for row in self.connection.execute(
                    "SELECT task_id FROM tasks WHERE eval_id = %s AND status = ANY(%s)",
                    (eval_id, list(ACTIVE_STATUSES)),
                ).fetchall()
            ]

    def active_h800_evaluations(self) -> list[dict[str, Any]]:
        """H800 evaluations with unfinished trials, for the launcher that deploys their models."""
        with self.connection.transaction():
            return self.connection.execute(
                """
                SELECT ev.eval_id, ev.model_versions, ev.model_endpoint, ev.output_format,
                       COALESCE((SELECT jsonb_object_agg(me.model_version, me.endpoint) FROM evaluation_model_endpoints AS me
                                 WHERE me.eval_id = ev.eval_id), '{}'::jsonb) AS model_endpoints,
                       (SELECT jsonb_agg(DISTINCT t.policy_version) FROM tasks AS t
                        WHERE t.eval_id = ev.eval_id AND t.status = ANY(%s)) AS active_versions
                FROM evaluations AS ev
                WHERE ev.accelerator = 'h800'
                  AND EXISTS (SELECT 1 FROM tasks AS t WHERE t.eval_id = ev.eval_id AND t.status = ANY(%s))
                ORDER BY ev.created_at
                """,
                (list(ACTIVE_STATUSES), list(ACTIVE_STATUSES)),
            ).fetchall()

    def set_version_endpoint(self, eval_id: str, model_version: str, endpoint: str | None, token: str | None) -> bool:
        """Publish (or withdraw, with None) one model's H800 service; that model's queued trials wait for it."""
        with self.connection.transaction():
            evaluation = self.connection.execute(
                "SELECT model_versions FROM evaluations WHERE eval_id = %s AND accelerator = 'h800' FOR UPDATE",
                (eval_id,),
            ).fetchone()
            if evaluation is None or model_version not in evaluation["model_versions"]:
                return False
            if endpoint is None:
                self.connection.execute(
                    "DELETE FROM evaluation_model_endpoints WHERE eval_id = %s AND model_version = %s",
                    (eval_id, model_version),
                )
            else:
                self.connection.execute(
                    """
                    INSERT INTO evaluation_model_endpoints (eval_id, model_version, endpoint, token)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (eval_id, model_version) DO UPDATE SET endpoint = EXCLUDED.endpoint, token = EXCLUDED.token
                    """,
                    (eval_id, model_version, endpoint, token),
                )
            return True

    def set_model_endpoint(self, eval_id: str, endpoint: str | None, token: str | None) -> bool:
        """Legacy single-pod evaluations: one endpoint for every model; queued trials wait for it."""
        with self.connection.transaction():
            return self.connection.execute(
                "UPDATE evaluations SET model_endpoint = %s, model_token = %s WHERE eval_id = %s AND accelerator = 'h800'",
                (endpoint, token, eval_id),
            ).rowcount == 1

    def delete_evaluation(self, eval_id: str) -> bool:
        with self.connection.transaction():
            if self.connection.execute(
                "SELECT 1 FROM evaluations WHERE eval_id = %s FOR UPDATE", (eval_id,)
            ).fetchone() is None:
                return False
            self._delete_tasks("eval_id", eval_id)
            self.connection.execute("DELETE FROM evaluations WHERE eval_id = %s", (eval_id,))
            return True

    def delete_training_run(self, run_id: str) -> bool:
        """Delete a finished run with its rollouts and metrics; registered checkpoints and evaluations stay."""
        with self.connection.transaction():
            run = self.connection.execute(
                "SELECT status FROM training_runs WHERE run_id = %s FOR UPDATE", (run_id,)
            ).fetchone()
            if run is None:
                return False
            if run["status"] in {"QUEUED", "RUNNING"}:
                raise StillActiveError("cancel the training run before deleting it")
            self._delete_tasks("run_id", run_id)
            self.connection.execute("DELETE FROM training_runs WHERE run_id = %s", (run_id,))
            return True

    def _delete_tasks(self, column: str, value: str) -> None:
        # Episodes, steps and leases cascade; refuse while a consumer may still be writing to a sandbox.
        busy = self.connection.execute(
            f"""
            SELECT 1 FROM tasks
            WHERE {column} = %s AND (status = ANY(%s) OR sandbox_id IS NOT NULL)
            LIMIT 1 FOR UPDATE
            """,
            (value, list(ACTIVE_STATUSES)),
        ).fetchone()
        if busy is not None:
            raise StillActiveError("trials are still running or their sandbox is being cleaned up")
        self.connection.execute(f"DELETE FROM tasks WHERE {column} = %s", (value,))

    # --- training rollouts ---------------------------------------------------

    def create_rollouts(self, run_id: str, request: RolloutRequest) -> list[dict[str, Any]]:
        created = []
        with self.connection.transaction():
            policy = self.connection.execute(
                "SELECT status FROM model_versions WHERE version = %s FOR SHARE", (request.policy_version,)
            ).fetchone()
            if policy is None or policy["status"] == "RETIRED":
                raise VersionNotFoundError(f"model version not found: {request.policy_version}")
            run = self.connection.execute(
                "SELECT runtime_backend FROM training_runs WHERE run_id = %s",
                (run_id,),
            ).fetchone()
            if run is None:
                raise VersionNotFoundError(f"training run not found: {run_id}")
            runtime_backend = run["runtime_backend"]
            if runtime_backend == "fake":
                raise RuntimeBackendRetiredError("historical fake runtime is read-only")
            tasks = TaskStore(self.connection)
            for group in request.groups:
                spec = group.task
                for index in range(request.slot_offset, request.slot_offset + request.group_size):
                    result, _ = tasks.create_task(
                        TaskCreateRequest(
                            task_type=spec.task_type,
                            instruction=spec.instruction or default_instruction(spec.task_type, spec.app_image),
                            app_image=spec.app_image,
                            policy_version=request.policy_version,
                            max_steps=request.max_steps,
                            priority=ROLLOUT_PRIORITY,
                            temperature=request.temperature,
                            seed=request.seed + index,
                            runtime_backend=runtime_backend,
                        ),
                        f"{run_id}:round-{request.round}:{group.group_id}:{index}",
                        {"run_id": run_id, "round": request.round, "group_id": group.group_id},
                    )
                    created.append(result)
        return created

    def list_rollouts(self, run_id: str, round_number: int | None = None,
                      actions_only: bool = False, *, history_only: bool = False) -> list[dict[str, Any]]:
        """Latest attempt per slot. History replay needs only slot keys and outcomes, never step records."""
        where, params = "t.run_id = %s", (run_id,)
        if round_number is not None:
            where, params = where + " AND t.round = %s", params + (round_number,)
        with self.connection.transaction():
            trials = self._trials(where, params, include_steps=True, actions_only=actions_only, history_only=history_only)
        # A slot is (round, group, seed); _trials orders attempts by creation, so the last one wins.
        latest: dict[tuple[Any, ...], dict[str, Any]] = {}
        attempts: dict[tuple[Any, ...], int] = {}
        for trial in trials:
            slot = (trial["round"], trial["group_id"], trial["seed"])
            latest[slot] = trial
            attempts[slot] = attempts.get(slot, 0) + 1
        return [{**trial, "attempts": attempts[slot]} for slot, trial in latest.items()]

    def _infrastructure_circuit_open(self) -> bool:
        """Stop retry storms during a shared outage; two quiet minutes close the circuit."""
        rows = self.connection.execute(
            """
            SELECT t.status, e.result FROM tasks AS t JOIN episodes AS e ON e.task_id = t.task_id
            WHERE t.status = 'FAILED' AND (t.eval_id IS NOT NULL OR t.run_id IS NOT NULL)
              AND t.updated_at > CURRENT_TIMESTAMP - interval '2 minutes'
            """
        ).fetchall()
        return sum(trial_outcome(row["status"], row["result"]) == "error" for row in rows) >= CIRCUIT_ERROR_COUNT

    def retry_rollouts(self, run_id: str, request: RolloutRetryRequest) -> dict[str, Any]:
        """Rerun infrastructure errors with bounded backoff; deferred slots must keep the round waiting."""
        created = []
        deferred = 0
        with self.connection.transaction():
            rows = self.connection.execute(
                """
                SELECT t.task_type, t.instruction, t.app_image, t.policy_version, t.max_steps, t.temperature,
                       t.seed, t.group_id, t.runtime_backend, t.status, t.updated_at, e.result
                FROM tasks AS t JOIN episodes AS e ON e.task_id = t.task_id
                WHERE t.run_id = %s AND t.round = %s
                ORDER BY t.group_id, t.seed, t.created_at
                FOR UPDATE OF t
                """,
                (run_id, request.round),
            ).fetchall()
            latest: dict[tuple[Any, ...], dict[str, Any]] = {}
            attempts: dict[tuple[Any, ...], int] = {}
            for row in rows:
                slot = (row["group_id"], row["seed"])
                latest[slot] = row
                attempts[slot] = attempts.get(slot, 0) + 1
            circuit_open = self._infrastructure_circuit_open()
            tasks = TaskStore(self.connection)
            for slot, row in latest.items():
                if attempts[slot] >= request.max_attempts or trial_outcome(row["status"], row["result"]) != "error":
                    continue
                if (circuit_open or len(created) >= AUTOMATIC_RETRY_BATCH
                        or not _retry_due(row, attempts[slot], (run_id, request.round, *slot))):
                    deferred += 1
                    continue
                result, _ = tasks.create_task(
                    TaskCreateRequest(
                        task_type=row["task_type"], instruction=row["instruction"], app_image=row["app_image"],
                        policy_version=row["policy_version"], max_steps=row["max_steps"], priority=ROLLOUT_PRIORITY,
                        temperature=row["temperature"], seed=row["seed"], runtime_backend=row["runtime_backend"],
                    ),
                    f"{run_id}:round-{request.round}:{row['group_id']}:seed-{row['seed']}:attempt-{attempts[slot] + 1}",
                    {"run_id": run_id, "round": request.round, "group_id": row["group_id"]},
                )
                created.append(result)
        return {"tasks": created, "deferred": deferred}

    def retry_errored_trials(self, eval_id: str | None = None) -> list[dict[str, Any]]:
        """Requeue, with the same seed, each evaluation slot whose latest attempt hit an infrastructure
        error (outcome "error"), or, for an explicit eval_id, was canceled by an H800 model service failure;
        policy outcomes and user cancellations stay. Without eval_id (the scheduler's sweep) only
        evaluations with an error in the last 30 minutes are scanned, up to MAX_TRIAL_ATTEMPTS.
        An explicit eval_id bypasses the automatic cap, backoff, batch limit and circuit breaker."""
        automatic = eval_id is None
        scope = ("t.eval_id = %s", (eval_id,)) if eval_id else (
            """t.eval_id IN (SELECT eval_id FROM tasks WHERE eval_id IS NOT NULL AND status = 'FAILED'
                             AND updated_at > CURRENT_TIMESTAMP - interval '30 minutes')""", ())
        created = []
        with self.connection.transaction():
            if automatic and self._infrastructure_circuit_open():
                return []
            rows = self.connection.execute(
                f"""
                SELECT t.eval_id, t.group_id, t.task_type, t.instruction, t.app_image, t.policy_version, t.max_steps,
                       t.temperature, t.seed, t.runtime_backend, t.status, t.updated_at, e.result, e.cancel_reason
                FROM tasks AS t JOIN episodes AS e ON e.task_id = t.task_id
                JOIN model_versions AS m ON m.version = t.policy_version
                WHERE {scope[0]} AND NOT ({ADAPTER_SQL})
                ORDER BY t.created_at
                FOR UPDATE OF t
                """,
                scope[1],
            ).fetchall()
            latest: dict[tuple[Any, ...], dict[str, Any]] = {}
            attempts: dict[tuple[Any, ...], int] = {}
            for row in rows:
                slot = (row["eval_id"], row["policy_version"], row["task_type"], row["app_image"], row["seed"])
                latest[slot] = row
                attempts[slot] = attempts.get(slot, 0) + 1
            tasks = TaskStore(self.connection)
            for slot, row in latest.items():
                outcome = trial_outcome(row["status"], row["result"])
                # An explicit retry also requeues trials canceled because a model pod died, not by a user.
                infra_canceled = (not automatic and outcome == "canceled"
                                  and (row["cancel_reason"] or "").startswith("h800_model_service_failed"))
                if outcome != "error" and not infra_canceled:
                    continue
                if automatic and (
                        attempts[slot] >= MAX_TRIAL_ATTEMPTS or len(created) >= AUTOMATIC_RETRY_BATCH
                        or not _retry_due(row, attempts[slot], slot)):
                    continue
                result, _ = tasks.create_task(
                    TaskCreateRequest(
                        task_type=row["task_type"], instruction=row["instruction"], app_image=row["app_image"],
                        policy_version=row["policy_version"], max_steps=row["max_steps"], priority=EVAL_PRIORITY,
                        temperature=row["temperature"], seed=row["seed"], runtime_backend=row["runtime_backend"],
                    ),
                    f"{row['eval_id']}:{row['policy_version']}:{row['app_image']}:{row['seed']}:attempt-{attempts[slot] + 1}",
                    {"eval_id": row["eval_id"], **({"group_id": row["group_id"]} if row["group_id"] else {})},
                )
                created.append(result)
        return created

    def run_evaluations(self, run_id: str) -> list[str]:
        with self.connection.transaction():
            rows = self.connection.execute(
                "SELECT eval_id FROM evaluations WHERE run_id = %s ORDER BY created_at", (run_id,)
            ).fetchall()
        return [row["eval_id"] for row in rows]

    def _trials(self, where: str, params: tuple[Any, ...], include_steps: bool = False,
                actions_only: bool = False, history_only: bool = False) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            f"""
            SELECT t.task_id, t.policy_version, t.task_type, t.app_image, t.instruction, t.seed, t.status,
                   t.current_step, t.round, t.group_id, t.runtime_backend,
                   e.episode_id, e.actual_runtime_backend, e.result
            FROM tasks AS t JOIN episodes AS e ON e.task_id = t.task_id
            WHERE {where}
            ORDER BY t.round NULLS FIRST, t.group_id NULLS FIRST, t.policy_version, t.task_type, t.seed, t.created_at
            """,
            params,
        ).fetchall()
        if history_only:
            return [dict(round=r['round'], group_id=r['group_id'], seed=r['seed'], app_image=r['app_image'],
                         outcome=trial_outcome(r['status'], r['result'])) for r in rows]
        steps_by_episode: dict[str, list[dict[str, Any]]] = {}
        if rows:
            # actions_only skips observation and keeps only what model_steps / latencies_ms read below:
            # whether model_output is truthy (a non-empty object) and its latency_ms.
            columns = ("step_id, action, CASE WHEN model_output IS NULL OR model_output = '{}'::jsonb THEN model_output"
                       " ELSE jsonb_strip_nulls(jsonb_build_object('model', true, 'latency_ms', model_output->'latency_ms'))"
                       " END AS model_output" if actions_only else "step_id, observation, action, reward, done, model_output")
            for step in self.connection.execute(
                f"""
                SELECT episode_id, {columns}
                FROM steps WHERE episode_id = ANY(%s) ORDER BY episode_id, step_id
                """,
                ([row["episode_id"] for row in rows],),
            ).fetchall():
                steps_by_episode.setdefault(step["episode_id"], []).append(step)
        trials = []
        for row in rows:
            steps = steps_by_episode.get(row["episode_id"], [])
            result = row.pop("result") or {}
            final_reward = result.get("final_reward") or {}
            trial = {
                **row,
                "outcome": trial_outcome(row["status"], result),
                "requested_runtime_backend": row["runtime_backend"],
                "actual_runtime_backend": row["actual_runtime_backend"],
                "error": result.get("error"),
                "reward_total": float(final_reward.get("total", 0.0)),
                "steps": len(steps),
                "model_steps": sum(1 for step in steps if step["model_output"]),
                "latencies_ms": [
                    int(step["model_output"]["latency_ms"])
                    for step in steps
                    if step["model_output"] and "latency_ms" in step["model_output"]
                ],
            }
            # Only evaluation summaries need the compact step counters. Rollout APIs keep their
            # original shape, in particular the inexpensive actions_only projection.
            if not include_steps:
                trial['_output_counts'] = _output_counts(steps)
            if row['app_image'] in v21.IMAGES:
                trial['osworld_result'] = final_reward.get('osworld_result')
            if row['task_type'] == 'osworld':
                trial.update(graded='total' in final_reward,
                             termination_reason=final_reward.get('termination_reason'),
                             osworld_timing=final_reward.get('osworld_timing'))
            if include_steps:
                trial["step_records"] = ([{"step_id": s["step_id"], "action": s["action"]} for s in steps]
                                         if actions_only else steps)
            trials.append(trial)
        return trials


def _latest_attempts(trials: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One trial per evaluation slot (model, task, seed): the last attempt, with its attempt count.
    _trials orders attempts of a slot by creation."""
    latest: dict[tuple[Any, ...], dict[str, Any]] = {}
    attempts: dict[tuple[Any, ...], int] = {}
    for trial in trials:
        slot = (trial["policy_version"], trial["task_type"], trial["app_image"], trial["seed"])
        latest[slot] = trial
        attempts[slot] = attempts.get(slot, 0) + 1
    return [{**trial, "attempts": attempts[slot]} for slot, trial in latest.items()]


def _evaluation_status(active: int, canceled: int) -> str:
    if active:
        return "RUNNING"
    return "CANCELED" if canceled else "FINISHED"


def _public_observation(observation: dict[str, Any] | None) -> dict[str, Any] | None:
    if observation is None:
        return None
    hidden = {"image_uri"}
    public = {key: value for key, value in observation.items() if key not in hidden}
    public["has_screenshot"] = bool(observation.get("image_uri"))
    return public
