from __future__ import annotations

import hashlib
import json
import shutil
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Any, Callable, Literal
from urllib.parse import urlparse
from urllib.request import url2pathname

import psycopg
from psycopg.types.json import Json
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from alvarezgui.config import LEGACY_EMULATOR, RuntimeBackend
from alvarezgui.node_agent import osworld_v2_tasks as v21
from alvarezgui.node_agent.android_tasks import TASK_SETS, resolve_android_task
from alvarezgui.sft_plan import SFTPlanConfig
from alvarezgui.policy_output import OutputFormat


class RegistryConflictError(Exception):
    pass


class VersionNotFoundError(Exception):
    pass


class ModelInUseError(Exception):
    def __init__(
        self,
        references: dict[str, int],
        training_run_ids: list[str] | None = None,
        evaluation_ids: list[str] | None = None,
    ) -> None:
        self.references = references
        self.training_run_ids = training_run_ids or []
        self.evaluation_ids = evaluation_ids or []
        super().__init__("model version is referenced")


class CheckpointUnmanagedError(Exception):
    pass


class ModelProtectedError(Exception):
    pass


class IncompatibleBaseModelError(Exception):
    pass


# Official base weights every experiment trains from; never deletable through the API.
PROTECTED_MODEL_VERSIONS = ("minicpm-v-4.7-1b", "qwen3-vl-8b-instruct",
                            "qwen3.6-35b-a3b", "minicpm-v-4.7-35b-a3b", "qwen4-35b-a3b")

# The trainer records finetuning_method in every model it registers; LoRA output is a PEFT adapter.
# ponytail: models registered without trainer metrics read as full weights; the claim-time
# adapter_config.json check stays as the backstop.
ADAPTER_SQL = "COALESCE(metrics->>'finetuning_method', '') = 'lora'"
# A version's resident H800 service, if the console requested one; never the token (it is a secret).
DEPLOYMENT_COLUMNS = "d.endpoint AS h800_endpoint, d.requested_at AS h800_requested_at, d.error AS h800_error"


class CheckpointCleanupError(Exception):
    pass


class ModelVersionRequest(BaseModel):
    version: str = Field(min_length=1)
    base_model: str = Field(min_length=1)
    checkpoint_uri: str | None = None
    status: Literal["REGISTERED", "READY", "RETIRED"] = "REGISTERED"
    metrics: dict[str, Any] = Field(default_factory=dict)
    # Trained versions register as checkpoints of their run; publishing promotes one to the run's model.
    run_id: str | None = Field(default=None, min_length=1)


ANDROID_SFT_SCHEMA = "android-sft-v1"


class DatasetRequest(BaseModel):
    dataset_version: str = Field(min_length=1)
    source: str = Field(min_length=1)
    schema_version: str = Field(min_length=1)
    output_format: OutputFormat | None = None
    sample_count: int = Field(ge=0)


class TaskSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_type: str = Field(min_length=1)
    app_image: str = Field(min_length=1)
    instruction: str | None = Field(default=None, min_length=1, max_length=2_000)

    @model_validator(mode="after")
    def _known_task(self) -> "TaskSpec":
        resolve_android_task(self.task_type, self.app_image)
        return self


class SFTRecipeConfig(BaseModel):
    """Portable training settings only. No run identity, data sources or evaluation settings."""

    model_config = ConfigDict(extra="forbid")

    finetuning_method: Literal["full", "lora"] = "full"
    output_format: OutputFormat = "action-v1"
    train_merger_mlp: bool = False
    batch_size: int = Field(default=1, ge=1, le=16)
    cache_preprocessed: bool = False
    gradient_checkpointing: bool = True
    # SFT reshuffles rows every epoch by default; policy algorithms keep rollout order (forced off below).
    shuffle: bool = True
    sft_plan: SFTPlanConfig | None = None
    learning_rate: float = Field(default=1e-6, gt=0, le=1e-3)
    epochs: int = Field(default=1, ge=1, le=10)
    gradient_accumulation: int = Field(default=1, ge=1, le=64)
    # Gradient L2-norm clip per optimizer update; None leaves gradients unclipped.
    max_grad_norm: float | None = Field(default=None, gt=0, le=1000)
    seed: int = Field(default=0, ge=0, lt=2**32)
    # Keep every N-th round (online RL) or epoch (offline) as a checkpoint; None keeps only the final model.
    checkpoint_every: int | None = Field(default=None, ge=1, le=100)
    # Keep only the newest trainable-only state for preempted SFT pods.
    resume_every_updates: int | None = Field(default=None, ge=1, le=100_000)

    @model_validator(mode="after")
    def _compatible(self) -> "SFTRecipeConfig":
        if self.train_merger_mlp and self.finetuning_method != "lora":
            raise ValueError("train_merger_mlp requires LoRA")
        if self.sft_plan is not None:
            self.sft_plan.validate_budget(self.epochs, self.shuffle)
        return self

    @property
    def rsi_compatible(self) -> bool:
        return self.finetuning_method == "lora" and self.train_merger_mlp and self.output_format in ("thought-action-v1", "thought-memory-action-v2", "android-tool-v7")


RecipeName = Annotated[str, Field(min_length=1, max_length=80, pattern=r"^[\p{L}\p{N}][\p{L}\p{N} ._-]*$")]


class RecipeRef(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: RecipeName
    version: int = Field(ge=1, le=2**31 - 1, strict=True)


class SaveRecipeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: RecipeName
    config: SFTRecipeConfig


class TrainingConfig(SFTRecipeConfig):
    """Whitelisted training knobs; paths and commands are resolved server-side, never accepted."""

    recipe: RecipeRef | None = None
    model_name: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$",
    )
    # Every run trains on H800 (on-demand Kubernetes pods, concurrent); older runs may record "4090".
    accelerator: Literal["h800"] = "h800"
    # Clip range [1 - clip_epsilon, 1 + clip_epsilon_high]; clip_epsilon_high None means symmetric.
    clip_epsilon: float = Field(default=0.2, gt=0, le=1)
    clip_epsilon_high: float | None = Field(default=None, gt=0, le=1)
    # Policy-algorithm components (training_agent.step_advantages). None takes the algorithm's preset
    # (ALGORITHM_PRESETS), so a run that sets none of them trains exactly as that algorithm did before.
    advantage_std: bool | None = None  # divide (r - mean) by the group std
    drop_zero_variance_groups: bool | None = None  # drop equal-reward groups before the loss normalization
    overlong: Literal["fail", "mask", "penalty"] | None = None  # rollouts that hit max_steps
    overlong_penalty: float = Field(default=-0.1, ge=-1, le=0)  # their reward under overlong="penalty"
    loss_normalization: Literal["per_rollout", "batch_steps", "constant"] | None = None
    loss_normalization_constant: int | None = Field(default=None, ge=1, le=1000)  # None: max_steps
    step_advantage_omega: float | None = Field(default=None, ge=0, le=10)  # GiGPO step term; 0 turns it off
    step_advantage_gamma: float | None = Field(default=None, gt=0, le=1)
    credit_assignment: Literal["local"] | None = None  # local step penalties; None preserves terminal-return credit
    invalid_output_reward: float = Field(default=-0.2, ge=-1, le=0)
    # Extra group-size samples for an all-equal group; zero preserves the original one-shot rollout.
    mixed_group_resamples: int = Field(default=0, ge=0, le=3)
    # Penalize only repeated actions from an unchanged screen; final task success stays a separate metric.
    stuck_penalty: float = Field(default=0.0, ge=-1, le=0)
    group_size: int = Field(default=4, ge=2, le=16)
    adaptive_group_size: bool = False
    route_replay: bool = False
    rollout_trace_sidecar: bool = False
    # ponytail: 100 is only a runaway guard (about 18-36 h at 11-23 min a round), not a tuned limit.
    rounds: int = Field(default=1, ge=1, le=100)
    # Online RL pool. A run's automatic evaluation uses only eval_tasks, never this pool.
    tasks: list[TaskSpec] = Field(default_factory=list)
    # Online RL draws this many pool tasks per round (seeded, every task once before repeats); None = all.
    tasks_per_round: int | None = Field(default=None, ge=1, le=16)
    eval_tasks: list[TaskSpec] = Field(default_factory=list)
    # Names from TASK_SETS, expanded into tasks / eval_tasks at creation.
    train_set: str | None = None
    eval_set: str | None = None
    temperature: float = Field(default=1.0, ge=0, le=2)
    max_steps: int = Field(default=3, ge=1, le=50)
    eval_trials: int = Field(default=4, ge=0, le=50)
    # RSI must evaluate with trials 0..N-1 even when the recipe uses a different training seed.
    eval_seed: int | None = Field(default=None, ge=0, lt=2**31)
    # Registered model the automatic evaluation runs in the same request as the trained one, so the two are
    # compared on the same day (AndroidWorld scores drift across days). None evaluates the trained model alone.
    eval_baseline: str | None = Field(default=None, min_length=1, max_length=200)
    # Step limit of the automatic evaluation: "official" is AndroidWorld's per-task int(10 * complexity),
    # "fixed" is the previous behavior (max_steps for online RL, SFT_EVAL_MAX_STEPS for SFT).
    eval_step_budget: Literal["fixed", "official"] = "fixed"
    # Evaluate the candidate and any paired baseline under the same start/action protocol.
    eval_home_open_app: bool = False

    @model_validator(mode="after")
    def _task_sets(self) -> "TrainingConfig":
        for name, key, purpose in ((self.train_set, "tasks", "train"), (self.eval_set, "eval_tasks", "eval")):
            if name is None:
                continue
            if name not in TASK_SETS:
                raise ValueError(f"unknown task set {name!r}")
            if TASK_SETS[name]["purpose"] != purpose:
                raise ValueError(f"{name!r} is not {'a training' if purpose == 'train' else 'an evaluation'} set")
            expanded = [TaskSpec(**task) for task in TASK_SETS[name]["tasks"]]
            if getattr(self, key) and getattr(self, key) != expanded:
                raise ValueError(f"{key} conflicts with task set {name!r}")
            setattr(self, key, expanded)
        if any(t.app_image in v21.IMAGES for t in self.tasks):
            raise ValueError('OSWorld V2.1 tasks are evaluation-only')
        if self.eval_home_open_app and (not self.eval_tasks or any(t.task_type != 'android_world' for t in self.eval_tasks)):
            raise ValueError('eval_home_open_app requires an AndroidWorld evaluation set')
        # Trial seeds are consecutive and stored in PostgreSQL integer columns.
        first_seed = self.seed if self.eval_seed is None else self.eval_seed
        if self.eval_tasks and self.eval_trials and first_seed + self.eval_trials > 2**31:
            raise ValueError("自动评测 seed 超出范围，最后一次须小于 2^31")
        # One rollout request carries at most 16 groups.
        if self.tasks_per_round is None and len(self.tasks) > 16:
            raise ValueError("tasks_per_round is required for more than 16 tasks")
        return self


class TrainingRunRequest(BaseModel):
    algorithm: str = Field(pattern="^(sft|grpo|dapo|dr_grpo|gigpo)$")
    base_model: str = Field(min_length=1)
    dataset_version: str | None = Field(default=None, min_length=1)
    environment_version: str = Field(min_length=1)
    reward_version: str = Field(min_length=1)
    runtime_backend: RuntimeBackend = "firecracker"
    config: TrainingConfig = Field(default_factory=TrainingConfig)

    @model_validator(mode="after")
    def _data_source(self) -> "TrainingRunRequest":
        # Policy algorithms may use language LoRA (FP32 adapter), micro-batches and the preprocessing cache;
        # the rest of the recipe stays SFT-only.
        if self.config.output_format in ('android-transition-v6', 'android-tool-v7') and (
                self.algorithm != 'sft' or self.runtime_backend == 'osworld'):
            raise ValueError('Android visual history requires Android SFT')
        if self.config.output_format in ('desktop-thought-memory-action-v2', 'desktop-transition-v6', 'desktop-tool-v7') and (
                self.algorithm != 'sft' or self.runtime_backend != 'osworld'):
            raise ValueError('desktop memory requires OSWorld SFT')
        explicit_shuffle = "shuffle" in self.config.model_fields_set and self.config.shuffle
        if self.algorithm != "sft" and (self.config.train_merger_mlp or explicit_shuffle):
            raise ValueError("merger and shuffling currently require SFT")
        if self.algorithm != 'sft' and self.config.sft_plan is not None:
            raise ValueError('sft_plan requires SFT')
        if self.algorithm != "sft":
            if self.config.recipe is not None:
                raise ValueError("recipe requires SFT")
            self.config.shuffle = False
        components = ("advantage_std", "drop_zero_variance_groups", "overlong", "loss_normalization",
                      "loss_normalization_constant", "step_advantage_omega", "step_advantage_gamma",
                      "credit_assignment")
        if self.algorithm == "sft" and any(getattr(self.config, name) is not None for name in components):
            raise ValueError("policy-algorithm components apply only to grpo, dapo, dr_grpo and gigpo")
        if (self.config.route_replay or self.config.rollout_trace_sidecar) and (
                self.algorithm == 'sft' or self.dataset_version is not None
                or self.config.batch_size != 1 or self.config.temperature != 1):
            raise ValueError('route_replay requires online policy training, batch_size=1 and temperature=1')
        if self.config.adaptive_group_size and (self.algorithm == 'sft' or self.dataset_version is not None):
            raise ValueError('adaptive_group_size requires online policy training')
        if self.algorithm == "sft" and (self.config.mixed_group_resamples or self.config.stuck_penalty):
            raise ValueError("rollout resampling and stuck penalties require an online policy algorithm")
        if self.algorithm == "sft" and self.dataset_version is None:
            raise ValueError("sft requires dataset_version")
        if self.algorithm != "sft" and self.dataset_version is None and not self.config.tasks:
            raise ValueError(f"{self.algorithm} requires dataset_version or config.tasks for online rollouts")
        return self


class MetricPoint(BaseModel):
    name: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_./-]+$")
    step: int = Field(ge=0)
    value: float

    @field_validator("value")
    @classmethod
    def _finite(cls, value: float) -> float:
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("metric value must be finite")
        return value


RUN_COLUMNS = """run_id, algorithm, base_model, dataset_version,
                 environment_version, reward_version, runtime_backend,
                 config, status, checkpoint_uri, metrics, created_at, updated_at"""
LOG_TAIL_CHARS = 20_000


class RegistryStore:
    def __init__(self, connection: psycopg.Connection) -> None:
        self.connection = connection

    def require_full_weights(self, versions: list[str]) -> None:
        """Check all selected versions before creating work, holding their locks until commit."""
        rows = self.connection.execute(
            f"SELECT version, {ADAPTER_SQL} AS adapter FROM model_versions "
            "WHERE version = ANY(%s) AND status != 'RETIRED' ORDER BY version FOR SHARE",
            (versions,),
        ).fetchall()
        missing = sorted(set(versions) - {row["version"] for row in rows})
        if missing:
            raise VersionNotFoundError(f"model version not found: {', '.join(missing)}")
        adapters = [row["version"] for row in rows if row["adapter"]]
        if adapters:
            raise IncompatibleBaseModelError(
                f"LoRA adapter 不能直接用于训练、评测或 RSI 迭代，请先合并为完整权重：{', '.join(adapters)}"
            )

    def continuation_adapter(self, version: str) -> dict[str, str] | None:
        """Resolve a merge's direct parent for LoRA SFT, never by guessing a version suffix."""
        row = self.connection.execute(
            "SELECT base_model, metrics->>'merged_from' AS source FROM model_versions WHERE version = %s",
            (version,),
        ).fetchone()
        if not row or row["source"] is None:
            return None  # Original full weights: create a fresh adapter.
        source = row["source"]
        adapter = self.connection.execute(
            "SELECT checkpoint_uri FROM model_versions WHERE version = %s AND status != 'RETIRED' "
            f"AND {ADAPTER_SQL} FOR SHARE", (source,),
        ).fetchone()
        if source != row["base_model"] or not adapter or not adapter["checkpoint_uri"]:
            raise IncompatibleBaseModelError(f"{version} 的原始 LoRA adapter {source} 不可用，无法续训")
        return {"version": source, "checkpoint_uri": adapter["checkpoint_uri"]}

    def register_model(self, request: ModelVersionRequest) -> dict[str, Any]:
        with self.connection.transaction():
            parent = self.connection.execute(
                "SELECT status FROM model_versions WHERE version = %s FOR UPDATE",
                (request.base_model,),
            ).fetchone()
            if parent is not None and parent["status"] == "RETIRED":
                raise VersionNotFoundError("base model version not found")
            try:
                return self.connection.execute(
                    """
                    INSERT INTO model_versions
                        (version, base_model, checkpoint_uri, status, metrics, run_id, kind)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    RETURNING version, base_model, checkpoint_uri, status, metrics, created_at, run_id, kind
                    """,
                    (
                        request.version,
                        request.base_model,
                        request.checkpoint_uri,
                        request.status,
                        Json(request.metrics),
                        request.run_id,
                        "model" if request.run_id is None else "checkpoint",
                    ),
                ).fetchone()
            except psycopg.errors.UniqueViolation as exc:
                raise RegistryConflictError("model version already exists") from exc

    def register_dataset(self, request: DatasetRequest) -> dict[str, Any]:
        from alvarezgui import osworld_quality as desktop, osworld_v5_rsi as v5, working_memory as wm
        if desktop.guarded(request.dataset_version):
            memory = request.dataset_version in (v5.CONTROL, v5.VERSION)
            uri = urlparse(request.source)
            path = Path(url2pathname(uri.path))
            desktop.require(uri.scheme in ('', 'file') and not uri.netloc and path.is_absolute()
                            and path.name == 'train.jsonl' and (memory or request.dataset_version in desktop.RELEASES)
                            and request.output_format == (wm.DESKTOP_FORMAT if memory else desktop.FORMAT) and request.schema_version == 'desktop-sft-v1',
                            'invalid desktop release metadata')
            verifier = v5.verify_release if memory else desktop.verify_release
            rows = verifier(request.dataset_version, path.parent)
            desktop.require(len(rows) == request.sample_count, 'registration count')
        with self.connection.transaction():
            try:
                return self.connection.execute(
                    """
                    INSERT INTO datasets
                        (dataset_version, source, schema_version, output_format, sample_count)
                    VALUES (%s, %s, %s, %s, %s)
                    RETURNING dataset_version, source, schema_version, output_format, sample_count, created_at
                    """,
                    (
                        request.dataset_version,
                        request.source,
                        request.schema_version,
                        request.output_format,
                        request.sample_count,
                    ),
                ).fetchone()
            except psycopg.errors.UniqueViolation as exc:
                raise RegistryConflictError("dataset version already exists") from exc

    def save_recipe(self, request: SaveRecipeRequest) -> dict:
        with self.connection.transaction():
            # Serialize writers for one name, including the first version (no row to lock yet).
            self.connection.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", ("sft:" + request.name,))
            return self.connection.execute(
                """INSERT INTO training_recipes (name, version, config)
                   SELECT %s, COALESCE(max(version), 0) + 1, %s
                   FROM training_recipes WHERE name = %s
                   RETURNING name, version, config, created_at""",
                (request.name, Json(request.config.model_dump(mode="json")), request.name),
            ).fetchone()

    def list_recipes(self) -> list[dict]:
        return self.connection.execute(
            "SELECT name, version, config, created_at FROM training_recipes ORDER BY name, version DESC"
        ).fetchall()

    def recipe_config(self, ref: RecipeRef) -> SFTRecipeConfig:
        row = self.connection.execute(
            "SELECT config FROM training_recipes WHERE name = %s AND version = %s", (ref.name, ref.version),
        ).fetchone()
        if row is None:
            raise VersionNotFoundError(f"训练配方不存在：{ref.name} v{ref.version}")
        return SFTRecipeConfig.model_validate(row["config"])

    def check_recipe(self, config: TrainingConfig) -> None:
        if config.recipe is not None:
            saved = self.recipe_config(config.recipe)
            if config.model_dump(include=set(SFTRecipeConfig.model_fields)) != saved.model_dump():
                raise RegistryConflictError("训练参数与配方版本不一致，请另存新版本或取消关联")

    def _new_run_id(self, request: TrainingRunRequest, start: datetime | None = None) -> str:
        """run_<algorithm>_<data>_<YYYYmmdd-HHMMSS> in UTC+8; data is the online train_set or
        dataset_version. A taken second moves to the next free one. At most 63 characters, the
        Kubernetes label limit (H800 launcher labels pods alvarez-run=<run_id>)."""
        data = re.sub(r"[^A-Za-z0-9.-]+", "-", request.config.train_set or request.dataset_version or "tasks")
        head = f"run_{request.algorithm}_"
        prefix = head + data[:63 - len(head) - len("_20261126-165322")].strip(".-") + "_"
        moment = start or datetime.now(timezone(timedelta(hours=8))).replace(microsecond=0)
        # Serialize concurrent submissions of the same algorithm and data: without this, two requests in
        # the same second both see an empty SELECT and the second INSERT dies on the run_id primary key.
        # Held to the end of the caller's transaction, which is where the INSERT happens.
        self.connection.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (prefix,))
        # ponytail: one SELECT per taken second; fine for human-paced submissions.
        while True:
            run_id = prefix + moment.strftime("%Y%m%d-%H%M%S")
            if self.connection.execute("SELECT 1 FROM training_runs WHERE run_id = %s", (run_id,)).fetchone() is None:
                return run_id
            moment += timedelta(seconds=1)

    def create_training_run(
        self,
        request: TrainingRunRequest,
        idempotency_key: str,
    ) -> tuple[dict[str, Any], bool]:
        values = request.model_dump(mode="json")
        # Omit absent extensions so legacy idempotency fingerprints remain valid.
        for key in ("sft_plan", "recipe", "eval_seed"):
            if values["config"][key] is None:
                values["config"].pop(key)
        for key in ('route_replay', 'rollout_trace_sidecar', 'eval_home_open_app'):
            if not values['config'][key]:
                values['config'].pop(key)
        fingerprint = _fingerprint(values)
        legacy_values = {key: value for key, value in values.items() if key != "runtime_backend"}
        accepted_fingerprints = {fingerprint}
        if request.runtime_backend == "emulator":
            accepted_fingerprints.add(_fingerprint(dict(values, runtime_backend=LEGACY_EMULATOR)))
        if request.runtime_backend == "firecracker":
            accepted_fingerprints.add(_fingerprint(legacy_values))
        run_id = None
        with self.connection.transaction():
            existing = self.connection.execute(
                """
                SELECT run_id, request_fingerprint, algorithm, base_model,
                       dataset_version, environment_version, reward_version, runtime_backend,
                       config, status, checkpoint_uri, metrics, created_at, updated_at
                FROM training_runs WHERE idempotency_key = %s
                """,
                (idempotency_key,),
            ).fetchone()
            if existing is not None:
                if existing["request_fingerprint"] not in accepted_fingerprints:
                    raise RegistryConflictError("idempotency key conflict")
                return existing, False
            self.check_recipe(request.config)
            versions = [request.base_model]
            if request.config.eval_baseline:
                versions.append(request.config.eval_baseline)
            self.require_full_weights(versions)
            if request.algorithm == "sft" and request.config.finetuning_method == "lora":
                self.continuation_adapter(request.base_model)  # Reject broken lineage before queuing.
            if request.dataset_version is not None:
                dataset = self.connection.execute(
                    "SELECT output_format FROM datasets WHERE dataset_version = %s", (request.dataset_version,),
                ).fetchone()
                if dataset is None:
                    raise VersionNotFoundError("dataset version not found")
                if (request.algorithm == 'sft' and dataset['output_format']
                        and dataset['output_format'] != request.config.output_format):
                    raise RegistryConflictError('dataset output_format does not match the training recipe')
            run_id = self._new_run_id(request)
            inserted = self.connection.execute(
                """
                INSERT INTO training_runs (
                    run_id, algorithm, base_model, dataset_version,
                    environment_version, reward_version, runtime_backend, config, status,
                    idempotency_key, request_fingerprint, baseline_pending
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'QUEUED', %s, %s, %s)
                ON CONFLICT (idempotency_key) DO NOTHING
                RETURNING run_id, algorithm, base_model, dataset_version,
                          environment_version, reward_version, runtime_backend, config, status,
                          checkpoint_uri, metrics, created_at, updated_at
                """,
                (
                    run_id,
                    request.algorithm,
                    request.base_model,
                    request.dataset_version,
                    request.environment_version,
                    request.reward_version,
                    request.runtime_backend,
                    Json(values["config"]),
                    idempotency_key,
                    fingerprint,
                    bool(request.config.eval_baseline and request.config.eval_trials and request.config.eval_tasks),
                ),
            ).fetchone()
            if inserted is not None:
                return inserted, True
            existing = self.connection.execute(
                """
                SELECT run_id, request_fingerprint, algorithm, base_model,
                       dataset_version, environment_version, reward_version, runtime_backend,
                       config, status, checkpoint_uri, metrics, created_at, updated_at
                FROM training_runs WHERE idempotency_key = %s
                """,
                (idempotency_key,),
            ).fetchone()
            if existing is None or existing["request_fingerprint"] not in accepted_fingerprints:
                raise RegistryConflictError("idempotency key conflict")
            return existing, False

    def claim_next_training_run(self) -> dict[str, Any] | None:
        with self.connection.transaction():
            row = self.connection.execute(
                """
                SELECT run_id, algorithm, base_model, dataset_version,
                       environment_version, reward_version, runtime_backend, config, status,
                       checkpoint_uri, metrics, created_at, updated_at,
                       (SELECT checkpoint_uri FROM model_versions m WHERE m.version = training_runs.base_model)
                           AS base_model_checkpoint_uri,
                       (SELECT source FROM datasets d WHERE d.dataset_version = training_runs.dataset_version)
                           AS dataset_source
                FROM training_runs
                WHERE status = 'QUEUED' AND runtime_backend IN ('firecracker', 'docker', 'emulator', 'osworld')
                  AND config->>'accelerator' = 'h800'
                ORDER BY created_at, run_id
                FOR UPDATE SKIP LOCKED
                LIMIT 1
                """,
            ).fetchone()
            if row is None:
                return None
            updated = self.connection.execute(
                """
                UPDATE training_runs
                SET status = 'RUNNING', updated_at = CURRENT_TIMESTAMP
                WHERE run_id = %s AND status = 'QUEUED'
                RETURNING run_id, algorithm, base_model, dataset_version,
                          environment_version, reward_version, runtime_backend, config, status,
                          checkpoint_uri, metrics, created_at, updated_at,
                          (SELECT checkpoint_uri FROM model_versions m WHERE m.version = training_runs.base_model)
                              AS base_model_checkpoint_uri,
                          (SELECT source FROM datasets d WHERE d.dataset_version = training_runs.dataset_version)
                              AS dataset_source
                """,
                (row["run_id"],),
            ).fetchone()
            if updated is None:
                raise RuntimeError("training run changed while claiming")
            if updated["algorithm"] == "sft" and updated["config"].get("finetuning_method") == "lora":
                # Only the private claim contains the source. The run and its eval baseline stay full versions.
                try:
                    updated["continuation_adapter"] = self.continuation_adapter(updated["base_model"])
                except IncompatibleBaseModelError as exc:
                    # A stale queued run must not block every later claim, or silently train a new adapter.
                    self.finish_training_run(updated["run_id"], succeeded=False, metrics={"error": str(exc)})
                    return None
            return updated

    def finish_training_run(
        self,
        run_id: str,
        *,
        succeeded: bool,
        metrics: dict[str, Any],
        checkpoint_uri: str | None = None,
    ) -> bool:
        status = "SUCCEEDED" if succeeded else "FAILED"
        with self.connection.transaction():
            updated = self.connection.execute(
                """
                UPDATE training_runs
                SET status = %s, metrics = %s, checkpoint_uri = %s,
                    updated_at = CURRENT_TIMESTAMP
                WHERE run_id = %s AND runtime_backend IN ('firecracker', 'docker', 'emulator', 'osworld') AND status = 'RUNNING'
                """,
                (status, Json(metrics), checkpoint_uri, run_id),
            )
            return updated.rowcount == 1

    def get_training_run(self, run_id: str) -> dict[str, Any] | None:
        with self.connection.transaction():
            return self.connection.execute(
                f"SELECT {RUN_COLUMNS}, log_tail FROM training_runs WHERE run_id = %s",
                (run_id,),
            ).fetchone()

    def list_training_runs(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.connection.transaction():
            return self.connection.execute(
                f"SELECT {RUN_COLUMNS} FROM training_runs ORDER BY created_at DESC LIMIT %s",
                (limit,),
            ).fetchall()

    def cancel_training_run(self, run_id: str) -> str | None:
        """Cancel a queued or running run; returns the resulting status, or None if unknown."""
        with self.connection.transaction():
            row = self.connection.execute(
                """
                UPDATE training_runs SET status = 'CANCELED', updated_at = CURRENT_TIMESTAMP
                WHERE run_id = %s AND runtime_backend IN ('firecracker', 'docker', 'emulator', 'osworld')
                  AND status IN ('QUEUED', 'RUNNING')
                RETURNING status
                """,
                (run_id,),
            ).fetchone()
            if row is None:
                row = self.connection.execute(
                    "SELECT status FROM training_runs WHERE run_id = %s", (run_id,)
                ).fetchone()
            return None if row is None else row["status"]

    def set_model_endpoint(self, run_id: str, endpoint: str | None, token: str | None) -> bool:
        """Publish (or withdraw, with None) an H800 run's rollout policy service; its rollouts wait for it."""
        with self.connection.transaction():
            return self.connection.execute(
                "UPDATE training_runs SET model_endpoint = %s, model_token = %s "
                "WHERE run_id = %s AND config->>'accelerator' = 'h800'",
                (endpoint, token, run_id),
            ).rowcount == 1

    def run_status(self, run_id: str) -> str | None:
        with self.connection.transaction():
            row = self.connection.execute(
                "SELECT status FROM training_runs WHERE run_id = %s", (run_id,)
            ).fetchone()
            return None if row is None else row["status"]

    def record_metrics(self, run_id: str, points: list[MetricPoint]) -> None:
        with self.connection.transaction():
            with self.connection.cursor() as cursor:
                cursor.executemany(
                    """
                    INSERT INTO training_metrics (run_id, name, step, value)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (run_id, name, step) DO UPDATE SET value = EXCLUDED.value
                    """,
                    [(run_id, point.name, point.step, point.value) for point in points],
                )

    def get_metrics(self, run_id: str, since_step: int = -1,
                    max_points: int | None = None) -> dict[str, list[list[float]]]:
        """Downsample measurements by mean; state/counter series retain each bucket's last value."""
        with self.connection.transaction():
            if max_points is None:
                rows = self.connection.execute(
                    """
                    SELECT name, step, value FROM training_metrics
                    WHERE run_id = %s AND step > %s
                    ORDER BY name, step
                    """,
                    (run_id, since_step),
                ).fetchall()
            else:
                rows = self.connection.execute(
                    """
                    SELECT name, max(step) AS step,
                           CASE WHEN name IN ('train/optimizer_step', 'train/progress', 'train/curriculum_stage',
                                              'train/eta_seconds', 'train/grad_clip_rate')
                                THEN (array_agg(value ORDER BY step DESC))[1] ELSE avg(value) END AS value FROM (
                        SELECT name, step, value,
                               (row_number() OVER w - 1) * %s / count(*) OVER (PARTITION BY name) AS bucket
                        FROM training_metrics
                        WHERE run_id = %s AND step > %s
                        WINDOW w AS (PARTITION BY name ORDER BY step)
                    ) points
                    GROUP BY name, bucket
                    ORDER BY name, step
                    """,
                    (max_points, run_id, since_step),
                ).fetchall()
        series: dict[str, list[list[float]]] = {}
        for row in rows:
            series.setdefault(row["name"], []).append([row["step"], row["value"]])
        return series

    def append_log(self, run_id: str, lines: list[str]) -> None:
        text = "".join(line.rstrip("\n") + "\n" for line in lines)
        with self.connection.transaction():
            self.connection.execute(
                """
                UPDATE training_runs SET log_tail = right(log_tail || %s, %s)
                WHERE run_id = %s
                """,
                (text, LOG_TAIL_CHARS, run_id),
            )

    def delete_model_version(
        self,
        version: str,
        checkpoint_root: Path | None,
        *,
        cascade_training_runs: bool = False,
        checkpoint_cleanup: Callable[[str], bool] | None = None,
    ) -> dict[str, Any]:
        with self.connection.transaction():
            model = self.connection.execute(
                """
                SELECT version, checkpoint_uri, status
                FROM model_versions
                WHERE version = %s
                FOR UPDATE
                """,
                (version,),
            ).fetchone()
            if model is None:
                raise VersionNotFoundError("model version not found")
            if version in PROTECTED_MODEL_VERSIONS:
                raise ModelProtectedError("base model version is protected")
            training_run_ids = self._model_training_run_ids(version, model["checkpoint_uri"])
            evaluation_ids = self._model_evaluation_ids(version)
            references = self._model_references(version, model["checkpoint_uri"])
            blocking = {name: count for name, count in references.items() if name != "shared_checkpoint"}
            if blocking:
                cascadeable = {"training_runs", "evaluations", "tasks"}
                if not cascade_training_runs or not set(blocking) <= cascadeable:
                    raise ModelInUseError(references, training_run_ids, evaluation_ids)
                self._delete_model_evaluations(version, evaluation_ids, training_run_ids)
                self._delete_model_tasks(version, training_run_ids, evaluation_ids)
                for run_id in training_run_ids:
                    run = self.connection.execute(
                        "SELECT status FROM training_runs WHERE run_id = %s FOR UPDATE",
                        (run_id,),
                    ).fetchone()
                    if run is None:
                        continue
                    if run["status"] in {"QUEUED", "RUNNING"}:
                        raise ModelInUseError(
                            {"training_runs": len(training_run_ids)}, training_run_ids, evaluation_ids
                        )
                    self._delete_training_run(run_id)
                references = self._model_references(version, model["checkpoint_uri"])
                blocking = {name: count for name, count in references.items() if name != "shared_checkpoint"}
                if blocking:
                    raise ModelInUseError(
                        references,
                        self._model_training_run_ids(version, model["checkpoint_uri"]),
                        self._model_evaluation_ids(version),
                    )
            shared_checkpoint = bool(references.get("shared_checkpoint"))
            checkpoint = (
                None
                if checkpoint_cleanup is not None or shared_checkpoint
                else _managed_checkpoint_path(model["checkpoint_uri"], checkpoint_root)
            )
            if model["status"] != "RETIRED":
                self.connection.execute(
                    "UPDATE model_versions SET status = 'RETIRED' WHERE version = %s",
                    (version,),
                )

        try:
            checkpoint_deleted = False
            if checkpoint_cleanup is not None and model["checkpoint_uri"] is not None and not shared_checkpoint:
                checkpoint_deleted = checkpoint_cleanup(version)
            elif checkpoint is not None and checkpoint.exists():
                if checkpoint.is_dir():
                    shutil.rmtree(checkpoint)
                else:
                    checkpoint.unlink()
                checkpoint_deleted = True
        except OSError as exc:
            raise CheckpointCleanupError(str(exc)) from exc

        with self.connection.transaction():
            current = self.connection.execute(
                """
                SELECT version, checkpoint_uri, status
                FROM model_versions
                WHERE version = %s
                FOR UPDATE
                """,
                (version,),
            ).fetchone()
            if current is None:
                return {"version": version, "deleted": True, "checkpoint_deleted": checkpoint_deleted}
            if current["status"] != "RETIRED":
                raise ModelInUseError({"model_version": 1})
            references = self._model_references(version, current["checkpoint_uri"])
            blocking = {name: count for name, count in references.items() if name != "shared_checkpoint"}
            if blocking:
                raise ModelInUseError(references)
            self.connection.execute("DELETE FROM model_versions WHERE version = %s", (version,))
        return {"version": version, "deleted": True, "checkpoint_deleted": checkpoint_deleted}

    def _delete_training_run(self, run_id: str) -> None:
        busy = self.connection.execute(
            """
            SELECT 1 FROM tasks
            WHERE run_id = %s
              AND (status IN ('QUEUED', 'ALLOCATING', 'RUNNING_ENV', 'WAITING_MODEL')
                   OR sandbox_id IS NOT NULL)
            LIMIT 1
            FOR UPDATE
            """,
            (run_id,),
        ).fetchone()
        if busy is not None:
            raise ModelInUseError({"training_runs": 1}, [run_id])
        self.connection.execute("DELETE FROM tasks WHERE run_id = %s", (run_id,))
        self.connection.execute("DELETE FROM training_runs WHERE run_id = %s", (run_id,))

    def _delete_model_evaluations(
        self,
        version: str,
        evaluation_ids: list[str],
        training_run_ids: list[str],
    ) -> None:
        if not evaluation_ids:
            return
        evaluations = self.connection.execute(
            "SELECT eval_id, run_id FROM evaluations WHERE eval_id = ANY(%s) FOR UPDATE",
            (evaluation_ids,),
        ).fetchall()
        for evaluation in evaluations:
            if evaluation["run_id"] is None:
                continue
            run = self.connection.execute(
                "SELECT status FROM training_runs WHERE run_id = %s FOR UPDATE",
                (evaluation["run_id"],),
            ).fetchone()
            if run is not None and run["status"] in {"QUEUED", "RUNNING"}:
                raise ModelInUseError(
                    {"evaluations": len(evaluation_ids)}, training_run_ids, evaluation_ids
                )
        tasks = self.connection.execute(
            """
            SELECT eval_id, status, sandbox_id
            FROM tasks
            WHERE eval_id = ANY(%s)
            FOR UPDATE
            """,
            (evaluation_ids,),
        ).fetchall()
        for task in tasks:
            if task["status"] in {"QUEUED", "ALLOCATING", "RUNNING_ENV", "WAITING_MODEL"} \
                    or task["sandbox_id"] is not None:
                raise ModelInUseError(
                    {"evaluations": len(evaluation_ids)}, training_run_ids, evaluation_ids
                )
        self.connection.execute("DELETE FROM tasks WHERE eval_id = ANY(%s)", (evaluation_ids,))
        self.connection.execute("DELETE FROM evaluations WHERE eval_id = ANY(%s)", (evaluation_ids,))

    def _delete_model_tasks(
        self,
        version: str,
        training_run_ids: list[str],
        evaluation_ids: list[str],
    ) -> None:
        tasks = self.connection.execute(
            """
            SELECT task_id, status, sandbox_id
            FROM tasks
            WHERE policy_version = %s AND run_id IS NULL AND eval_id IS NULL
            FOR UPDATE
            """,
            (version,),
        ).fetchall()
        for task in tasks:
            if task["status"] in {"QUEUED", "ALLOCATING", "RUNNING_ENV", "WAITING_MODEL"} \
                    or task["sandbox_id"] is not None:
                raise ModelInUseError({"tasks": len(tasks)}, training_run_ids, evaluation_ids)
        self.connection.execute(
            "DELETE FROM tasks WHERE policy_version = %s AND run_id IS NULL AND eval_id IS NULL",
            (version,),
        )

    def _model_evaluation_ids(self, version: str) -> list[str]:
        return [
            row["eval_id"]
            for row in self.connection.execute(
                """
                SELECT eval_id FROM evaluations
                WHERE model_versions @> %s::jsonb
                ORDER BY created_at, eval_id
                """,
                (Json([version]),),
            ).fetchall()
        ]

    def _model_training_run_ids(self, version: str, checkpoint_uri: str | None) -> list[str]:
        return [
            row["run_id"]
            for row in self.connection.execute(
                """
                SELECT run_id FROM training_runs
                WHERE base_model = %s OR metrics->>'model_version' = %s OR checkpoint_uri = %s
                ORDER BY created_at, run_id
                """,
                (version, version, checkpoint_uri),
            ).fetchall()
        ]

    def _model_references(self, version: str, checkpoint_uri: str | None) -> dict[str, int]:
        references: dict[str, int] = {}
        checks = {
            "training_runs": (
                "SELECT count(*) AS count FROM training_runs "
                "WHERE base_model = %s OR metrics->>'model_version' = %s "
                "OR checkpoint_uri = %s",
                (version, version, checkpoint_uri),
            ),
            # An unrelated comparison model must not be cascaded into deletion of the run.
            "pending_eval_baselines": (
                "SELECT count(*) AS count FROM training_runs WHERE config->>'eval_baseline' = %s "
                "AND baseline_pending AND status IN ('QUEUED', 'RUNNING', 'SUCCEEDED')",
                (version,),
            ),
            "evaluations": (
                "SELECT count(*) AS count FROM evaluations WHERE model_versions @> %s::jsonb",
                (Json([version]),),
            ),
            "tasks": (
                "SELECT count(*) AS count FROM tasks "
                "WHERE policy_version = %s AND run_id IS NULL",
                (version,),
            ),
            "child_models": (
                "SELECT count(*) AS count FROM model_versions "
                "WHERE base_model = %s AND version <> %s",
                (version, version),
            ),
            "artifacts": (
                "SELECT count(*) AS count FROM artifacts WHERE uri = %s",
                (checkpoint_uri,),
            ),
        }
        for name, (query, params) in checks.items():
            count = self.connection.execute(query, params).fetchone()["count"]
            if count:
                references[name] = count
        if checkpoint_uri:
            overlapping = self.connection.execute(
                """
                SELECT version, checkpoint_uri
                FROM model_versions
                WHERE version <> %s AND checkpoint_uri IS NOT NULL
                """,
                (version,),
            ).fetchall()
            target = _managed_checkpoint_path(checkpoint_uri, None, allow_unmanaged=True)
            if target is not None:
                shared = sum(
                    _paths_overlap(target, other["checkpoint_uri"])
                    for other in overlapping
                )
                if shared:
                    references["shared_checkpoint"] = shared
        return references

    def get_model_version(self, version: str) -> dict[str, Any] | None:
        with self.connection.transaction():
            return self.connection.execute(
                f"""
                SELECT version, base_model, checkpoint_uri, status, metrics, created_at, run_id, kind,
                       {ADAPTER_SQL} AS adapter
                FROM model_versions WHERE version = %s
                """,
                (version,),
            ).fetchone()

    def list_model_versions(self) -> list[dict[str, Any]]:
        with self.connection.transaction():
            return self.connection.execute(
                f"""
                SELECT version, base_model, checkpoint_uri, status, metrics, created_at, run_id, kind,
                       version = ANY(%s) AS protected, {ADAPTER_SQL} AS adapter,
                       {DEPLOYMENT_COLUMNS}
                FROM model_versions AS m LEFT JOIN model_deployments AS d ON d.model_version = m.version AND d.rsi_owner IS NULL
                ORDER BY created_at
                """,
                (list(PROTECTED_MODEL_VERSIONS),),
            ).fetchall()

    # --- resident H800 deployments ---------------------------------------------------
    # Public services and temporary RSI students have separate ownership. Neither
    # is a source of training or evaluation endpoints.

    def list_deployments(self) -> list[dict[str, Any]]:
        with self.connection.transaction():
            # The runner holds this session lock before requesting a temporary student.
            # If its connection died (including SIGKILL), the next launcher poll reaps it.
            self.connection.execute("""
                DELETE FROM model_deployments WHERE rsi_owner IS NOT NULL
                AND pg_try_advisory_xact_lock(hashtext(rsi_owner))
            """)
            return self.connection.execute(
                # Seconds, not a timestamp: the launcher compares it with a file's mtime.
                "SELECT model_version, EXTRACT(EPOCH FROM requested_at)::float8 AS requested_epoch, "
                "endpoint, token, error, d.rsi_owner, m.metrics->>'eval_memory_compat' AS eval_memory_compat "
                "FROM model_deployments d JOIN model_versions m ON m.version = d.model_version ORDER BY requested_at"
            ).fetchall()

    def request_deployment(self, version: str) -> dict[str, Any] | None:
        """Request a resident H800 service, or re-request it: that restarts a pod whose startup failed.

        None when the version does not exist or is retired.
        """
        with self.connection.transaction():
            known = self.connection.execute(
                "SELECT 1 FROM model_versions WHERE version = %s AND status != 'RETIRED' FOR UPDATE", (version,)
            ).fetchone()
            if known is None:
                return None
            row = self.connection.execute(
                """
                INSERT INTO model_deployments (model_version) VALUES (%s)
                ON CONFLICT (model_version) DO UPDATE
                    SET requested_at = CURRENT_TIMESTAMP, endpoint = NULL, token = NULL,
                        error = NULL, updated_at = CURRENT_TIMESTAMP
                    WHERE model_deployments.rsi_owner IS NULL
                RETURNING model_version, endpoint, error
                """,
                (version,),
            ).fetchone()
            if row is None:
                raise RegistryConflictError('该版本正由 RSI 临时部署使用，不能改为公共服务')
            return row

    def withdraw_deployment(self, version: str) -> bool:
        with self.connection.transaction():
            return self.connection.execute(
                "DELETE FROM model_deployments WHERE model_version = %s AND rsi_owner IS NULL", (version,)
            ).rowcount == 1

    def set_deployment_endpoint(self, version: str, endpoint: str | None, token: str | None,
                               error: str | None, *, rsi_owner: str | None = None) -> bool:
        """A late status report may not publish, withdraw or fail a different owner's service."""
        with self.connection.transaction():
            return self.connection.execute(
                """
                UPDATE model_deployments SET endpoint = %s, token = %s, error = %s, updated_at = CURRENT_TIMESTAMP
                WHERE model_version = %s AND rsi_owner IS NOT DISTINCT FROM %s
                """,
                (endpoint, token, error, version, rsi_owner),
            ).rowcount == 1

    def promote_model_version(self, version: str) -> dict[str, Any]:
        """Make ``version`` its run's model; the run's previous model becomes a checkpoint."""
        with self.connection.transaction():
            row = self.connection.execute(
                "SELECT run_id, status FROM model_versions WHERE version = %s FOR UPDATE", (version,)
            ).fetchone()
            if row is None or row["status"] == "RETIRED":
                raise VersionNotFoundError("model version not found")
            if row["run_id"] is None:
                raise RegistryConflictError("only versions produced by a training run can be promoted")
            # Two statements: the one-model-per-run index is checked row by row.
            self.connection.execute(
                "UPDATE model_versions SET kind = 'checkpoint' WHERE run_id = %s AND version <> %s",
                (row["run_id"], version),
            )
            self.connection.execute("UPDATE model_versions SET kind = 'model' WHERE version = %s", (version,))
            # The run's output follows the choice; an active run records its own output when it finishes.
            self.connection.execute(
                """
                UPDATE training_runs
                SET metrics = jsonb_set(metrics, '{model_version}', to_jsonb(%s::text)),
                    checkpoint_uri = (SELECT checkpoint_uri FROM model_versions WHERE version = %s),
                    updated_at = CURRENT_TIMESTAMP
                WHERE run_id = %s AND status NOT IN ('QUEUED', 'RUNNING')
                """,
                (version, version, row["run_id"]),
            )
        return self.get_model_version(version)

    def delete_dataset(self, version: str) -> dict[str, Any] | None:
        """Unregister a dataset no run references; returns the deleted row, None if unknown."""
        with self.connection.transaction():
            if self.connection.execute(
                "SELECT 1 FROM training_runs WHERE dataset_version = %s LIMIT 1", (version,)
            ).fetchone():
                raise RegistryConflictError("dataset is referenced by a training run")
            return self.connection.execute(
                "DELETE FROM datasets WHERE dataset_version = %s RETURNING dataset_version, source", (version,)
            ).fetchone()

    def list_datasets(self) -> list[dict[str, Any]]:
        with self.connection.transaction():
            return self.connection.execute(
                """
                SELECT dataset_version, source, schema_version, output_format, sample_count, created_at
                FROM datasets ORDER BY created_at
                """
            ).fetchall()


def _managed_checkpoint_path(
    uri: str | None,
    root: Path | None,
    *,
    allow_unmanaged: bool = False,
) -> Path | None:
    if uri is None:
        return None
    parsed = urlparse(uri)
    if parsed.scheme != "file" or parsed.netloc:
        if allow_unmanaged:
            return None
        raise CheckpointUnmanagedError("checkpoint URI is not a local file")
    path = Path(url2pathname(parsed.path)).expanduser()
    resolved = path.resolve(strict=False)
    if root is None:
        if allow_unmanaged:
            return resolved
        raise CheckpointUnmanagedError("checkpoint cleanup root is not configured")
    cleanup_root = root.expanduser().resolve(strict=False)
    if resolved == cleanup_root or cleanup_root not in resolved.parents:
        raise CheckpointUnmanagedError("checkpoint is outside the cleanup root")
    current = path
    while current != current.parent and current != cleanup_root:
        if current.is_symlink():
            raise CheckpointUnmanagedError("checkpoint path contains a symlink")
        current = current.parent
    if path.is_symlink():
        raise CheckpointUnmanagedError("checkpoint path is a symlink")
    return path


def _paths_overlap(target: Path, uri: str) -> bool:
    other = _managed_checkpoint_path(uri, None, allow_unmanaged=True)
    if other is None:
        return False
    target_resolved = target.resolve(strict=False)
    other_resolved = other.resolve(strict=False)
    return (
        target_resolved == other_resolved
        or target_resolved in other_resolved.parents
        or other_resolved in target_resolved.parents
    )


def _fingerprint(values: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(values, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
