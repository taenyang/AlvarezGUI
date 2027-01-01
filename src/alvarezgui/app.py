import base64
import functools
import hashlib
import hmac
import json
import mimetypes
import os
import re
import time
import uuid
import zlib
import shutil
import subprocess
import sys
import tempfile
import threading
import zipfile
from collections.abc import Generator
from datetime import timedelta
from pathlib import Path, PurePosixPath
from urllib.parse import parse_qs, unquote, urlparse
from urllib.request import ProxyHandler, build_opener

import psycopg
import redis
from fastapi import Body, Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, Response, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator
from typing import Any, Literal
from starlette.background import BackgroundTask

from alvarezgui.action import validate_action
from alvarezgui.artifacts import get as get_artifact, put_png
from alvarezgui.auth import SESSION_COOKIE, SESSION_SECONDS, ConsoleAuth
from alvarezgui import rsi_strategy, working_memory as wm, native_tools as nt, tool_review
from alvarezgui.rsi_review import episode_evidence
from alvarezgui.config import Settings
from alvarezgui.console_store import (
    ConsoleStore,
    StillActiveError,
    EvaluationRequest,
    ModelEndpointRequest,
    VersionEndpointRequest,
    DeploymentStatusRequest,
    NodeHeartbeat,
    RolloutRequest,
    RolloutRetryRequest,
    EvaluationNotReadyError,
    RuntimeBackendRetiredError,
    ServingFailure,
    screenshot_path,
)
from alvarezgui.node_agent.android_tasks import TASK_CATALOG, TASK_SETS, UnsupportedAndroidTask, default_instruction
from alvarezgui.node_agent.android_world_tasks import EVAL_SEEDS, TRAIN_SEEDS, parse_app_image
from alvarezgui.queue import (
    RUNTIME_BACKENDS,
    TASK_CONSUMER_GROUP,
    lifecycle_stream_for_node,
    osworld_node_stream,
    stream_for_backend,
)
from alvarezgui.model import (
    FakeModelService,
    InferenceRequest,
    InferenceResponse,
    InvalidActionOutputError,
    InferenceTimeoutError,
    ModelService,
    ModelUnavailableError,
    ModelVersionNotFoundError,
)
from alvarezgui.model_http import HttpModelService
from alvarezgui.node_agent.runtime import (
    InvalidStateError,
    Runtime,
    RuntimeOperationError,
    SandboxNotFoundError,
    SnapshotNotFoundError,
)
from alvarezgui.registry import (
    ANDROID_SFT_SCHEMA,
    CheckpointCleanupError,
    CheckpointUnmanagedError,
    IncompatibleBaseModelError,
    ModelProtectedError,
    DatasetRequest,
    MetricPoint,
    ModelInUseError,
    ModelVersionRequest,
    RecipeRef,
    RegistryConflictError,
    RegistryStore,
    SaveRecipeRequest,
    TaskSpec,
    TrainingRunRequest,
    VersionNotFoundError,
)
from alvarezgui.db import connect, get_db
from alvarezgui.device_lab import DeviceLab, add_device_routes
from alvarezgui.h800_launcher import CFS_ROOT, MERGE_TARGET, cfs_checkpoint, cfs_staged_copy, serving_file
from alvarezgui.policy_training import DatasetValidationError, _validate_row, validate_rows
from alvarezgui.sft_plan import SAMPLING_MODES, make_plan
from alvarezgui.rsi import (EVAL_NAMES, EVAL_TASKS, GATE3, LEGACY_EVAL_IMAGES, RECORD, RsiStore,
                             apply_old_recheck, check_round_contract, outdated_champion, review_goal, validate_recording)
from alvarezgui.task_store import (
    CancelRequest,
    IdempotencyConflictError,
    TaskCreateRequest,
    TaskNotFoundError,
    TaskStateConflictError,
    TaskStore,
)


class LifecycleRequest(BaseModel):
    operation: Literal["pause", "resume", "snapshot_stop", "restore", "destroy"]
    mode: Literal["pause", "snapshot_stop"] = "pause"
    lease_id: str = Field(min_length=1)
    snapshot_id: str | None = None


class HeartbeatRequest(BaseModel):
    lease_id: str = Field(min_length=1)
    ttl_seconds: int = Field(default=120, ge=1, le=3_600)


class MetricsRequest(BaseModel):
    points: list[MetricPoint] = Field(min_length=1, max_length=1_000)


class LogsRequest(BaseModel):
    lines: list[str] = Field(min_length=1, max_length=500)


class ClientInferenceRequest(BaseModel):
    """Public device clients may submit inline screenshots, never server-side paths."""
    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1, max_length=128)
    model_version: str = Field(min_length=1, max_length=200)
    instruction: str = Field(min_length=1, max_length=4000)
    image_uri: str = Field(min_length=1, max_length=12 * 1024 * 1024)
    history: list[dict[str, Any]] = Field(default_factory=list, max_length=16)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    seed: int | None = None
    timeout_ms: int = Field(default=120_000, ge=1, le=300_000)

    @field_validator("image_uri")
    @classmethod
    def data_image_only(cls, value: str) -> str:
        if not value.startswith(("data:image/png;base64,", "data:image/jpeg;base64,")):
            raise ValueError("screenshots must be inline PNG or JPEG data URIs")
        return value

    @field_validator("history")
    @classmethod
    def bounded_history(cls, value: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if len(json.dumps(value, ensure_ascii=False)) > 65_536:
            raise ValueError("history exceeds 64 KiB")
        return value


class PhoneInferenceRequest(ClientInferenceRequest):
    memory: dict[str, str] = Field(default_factory=dict)

    @field_validator('memory')
    @classmethod
    def bounded_memory(cls, value: dict[str, str]) -> dict[str, str]:
        return wm.validate(value)


class MacInferenceRequest(ClientInferenceRequest):
    @field_validator("history")
    @classmethod
    def desktop_history(cls, value: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if any(not isinstance(action.get("type"), str) for action in value):
            raise ValueError("expected desktop actions")
        return [validate_action(action, "desktop") for action in value]


class FinishRequest(BaseModel):
    succeeded: bool
    metrics: dict[str, Any] = Field(default_factory=dict)
    checkpoint_uri: str | None = None


class MergeRequest(BaseModel):
    # Becomes a directory name on CFS (alvarez-checkpoints/merged/<target>).
    target_version: str | None = Field(default=None, pattern=f"^{MERGE_TARGET}$")


class RsiRoundRequest(BaseModel):
    """A self-improvement round: diagnose a paired evaluation of `base_version`, then record its weak tasks.

    The default is the current champion. Runs starting elsewhere are experiments and cannot promote.
    """
    model_config = ConfigDict(extra="forbid")
    base_version: str = Field(min_length=1, max_length=200)
    prev_eval_id: str = Field(min_length=1, max_length=100)
    recipe: RecipeRef | None = None
    strategy_version: int | None = Field(default=None, strict=True, ge=0, le=2**31 - 1)
    preview_digest: str | None = Field(default=None, pattern='^[0-9a-f]{64}$')
    same_state: bool = True  # actual recording requires separate confirmation
    auto_diagnose: bool = True  # write the targets' gaps from the failing screenshots in the background


CONSOLE_DIR = Path(__file__).parent / "console"
REPO_DIR = Path(__file__).resolve().parents[2]
DOC_IMAGES_DIR = REPO_DIR / "docs" / "images"
# Only publish the guide's articles, never arbitrary files from the checkout.
GUIDE_ARTICLES = {
    "docs/sandbox.md", "docs/worker-runtime.md", "mac-agent/README.md",
    "docs/osworld.md", "docs/sft.md", "docs/rl.md", "docs/rsi.md", "android-agent/README.md",
}
PHONE_INFER_PATH = "/api/v1/phone/infer"
MAC_INFER_PATH = "/api/v1/mac/infer"
MAC_MODELS_PATH = "/api/v1/mac/models"
# The login page loads these before a session exists; the rest of /console/static stays behind login.
PUBLIC_PATHS = {"/console/login", "/console/static/style.css", "/console/static/theme.js", PHONE_INFER_PATH, MAC_INFER_PATH, MAC_MODELS_PATH}
MAX_SCREENSHOT_BYTES = 10 * 1024 * 1024
# Uploaded datasets land here; PATH_MAP mirrors it to CFS alvarez-data, so H800 staging syncs the images.
DATASET_ROOT = Path("/home/alvarez-datasets")
NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]*$"


def _valid_png(payload: bytes | bytearray) -> bool:
    # Validate framing and checksums without decompressing untrusted image data.
    if not payload.startswith(b"\x89PNG\r\n\x1a\n"):
        return False
    offset = 8
    has_image = False
    while offset + 12 <= len(payload):
        size = int.from_bytes(payload[offset:offset + 4], "big")
        kind = payload[offset + 4:offset + 8]
        end = offset + 8 + size
        if end + 4 > len(payload):
            return False
        if zlib.crc32(payload[offset + 4:end]) != int.from_bytes(payload[end:end + 4], "big"):
            return False
        if offset == 8:
            if kind != b"IHDR" or size != 13:
                return False
            if not int.from_bytes(payload[offset + 8:offset + 12], "big") or not int.from_bytes(payload[offset + 12:offset + 16], "big"):
                return False
        elif kind == b"IHDR":
            return False
        if kind == b"IDAT" and size:
            has_image = True
        if kind == b"IEND":
            return has_image and size == 0 and end + 4 == len(payload)
        offset = end + 4
    return False


def create_app(
    settings: Settings | None = None,
    runtime: Runtime | None = None,
    model_service: ModelService | None = None,
    redis_client: redis.Redis | None = None,
) -> FastAPI:
    current_settings = settings or Settings()
    # Uploaded task sets; built-in ones live in code (android_tasks.TASK_SETS).
    task_set_dir = current_settings.data_dir / "task-sets"
    for path in sorted(task_set_dir.glob("*.json")) if task_set_dir.is_dir() else []:
        TASK_SETS.setdefault(path.stem, {**json.loads(path.read_text(encoding="utf-8")), "custom": True})
    app = FastAPI(title="AlvarezGUI Control Plane")
    current_runtime = runtime
    device_lab = DeviceLab(current_settings, current_runtime, model_service)
    current_model_service = model_service or FakeModelService()

    def require_runtime() -> Runtime:
        if current_runtime is None:
            raise HTTPException(status_code=409, detail="runtime is owned by a worker node")
        return current_runtime
    password = current_settings.console_password
    auth = ConsoleAuth(password.get_secret_value()) if password is not None else None
    artifact_roots = [current_settings.microvm_state_dir / "runs", current_settings.data_dir / "runs"]

    def database() -> Generator[psycopg.Connection, None, None]:
        yield from get_db(current_settings)

    @app.exception_handler(psycopg.errors.UndefinedTable)
    async def schema_not_ready(request: object, exc: psycopg.errors.UndefinedTable) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": "database schema is not ready"})

    @app.exception_handler(IncompatibleBaseModelError)
    async def incompatible_model(request: Request, exc: IncompatibleBaseModelError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        # Drop echoed input: it may hold NaN (not JSON-serializable) or a pasted secret.
        errors = [{key: value for key, value in error.items() if key not in {"input", "ctx"}} for error in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": jsonable_encoder(errors)})

    @app.middleware("http")
    async def require_login(request: Request, call_next: Any) -> Response:
        if auth is None or request.url.path in PUBLIC_PATHS or (
            request.url.path.startswith("/api/v1/devices/")
            and request.url.path.endswith("/phone-agent/action")
        ):
            return await call_next(request)
        if auth.bearer_ok(request.headers.get("authorization")) or auth.session_ok(
            request.cookies.get(SESSION_COOKIE)
        ):
            return await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/console"):
            return RedirectResponse("/console/login", status_code=303)
        return JSONResponse(status_code=401, content={"detail": "authentication required"})

    @app.post("/internal/v1/artifacts/screenshots")
    async def upload_screenshot(request: Request) -> dict[str, str]:
        content_length = request.headers.get("content-length")
        if content_length is not None and (not content_length.isdigit() or int(content_length) > MAX_SCREENSHOT_BYTES):
            raise HTTPException(status_code=413, detail="screenshot exceeds 10 MiB")
        payload = bytearray()
        async for chunk in request.stream():
            payload.extend(chunk)
            if len(payload) > MAX_SCREENSHOT_BYTES:
                raise HTTPException(status_code=413, detail="screenshot exceeds 10 MiB")
        if not _valid_png(payload):
            raise HTTPException(status_code=422, detail="payload is not a valid PNG")
        try:
            return {"image_uri": put_png(current_settings, bytes(payload), sandbox_id="uploaded")}
        except Exception as exc:
            raise HTTPException(status_code=503, detail="could not store screenshot") from exc

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse("/console/", status_code=303)

    @app.get("/console/login", include_in_schema=False)
    def login_page() -> FileResponse:
        return FileResponse(CONSOLE_DIR / "login.html", headers={"Cache-Control": "no-store"})

    @app.post("/console/login", include_in_schema=False)
    async def login(request: Request) -> Response:
        if auth is None:
            return RedirectResponse("/console/", status_code=303)
        form = parse_qs((await request.body()).decode("utf-8", "replace"))
        client_ip = request.client.host if request.client else "unknown"
        result = auth.login(client_ip, (form.get("password") or [""])[0])
        if result is None:
            return RedirectResponse("/console/login?error=locked", status_code=303)
        if not result:
            return RedirectResponse("/console/login?error=1", status_code=303)
        response = RedirectResponse("/console/", status_code=303)
        response.set_cookie(
            SESSION_COOKIE,
            auth.issue_session(),
            max_age=SESSION_SECONDS,
            httponly=True,
            samesite="strict",
            path="/",
        )
        return response

    @app.post("/console/logout", include_in_schema=False)
    def logout() -> Response:
        response = RedirectResponse("/console/login", status_code=303)
        response.delete_cookie(SESSION_COOKIE, path="/")
        return response

    @app.get("/console/", include_in_schema=False)
    def console_index() -> FileResponse:
        return FileResponse(CONSOLE_DIR / "index.html", headers={"Cache-Control": "no-store"})

    app.mount("/console/static", StaticFiles(directory=CONSOLE_DIR), name="console-static")

    # The console guide page renders the repository README, so the two never drift apart.
    @app.get("/console/readme", include_in_schema=False)
    def console_readme() -> FileResponse:
        if not (REPO_DIR / "README.md").is_file():
            raise HTTPException(status_code=404)
        return FileResponse(REPO_DIR / "README.md", media_type="text/markdown; charset=utf-8")

    @app.get("/console/guide/{article:path}", include_in_schema=False)
    def console_guide_article(article: str) -> FileResponse:
        if article not in GUIDE_ARTICLES:
            raise HTTPException(status_code=404)
        path = REPO_DIR / article
        if not path.is_file() or path.resolve() != path:
            raise HTTPException(status_code=404)
        return FileResponse(path, media_type="text/markdown; charset=utf-8")

    @app.get("/console/docs/images/{name}", include_in_schema=False)
    def console_doc_image(name: str) -> FileResponse:
        if name not in {path.name for path in DOC_IMAGES_DIR.glob("*.png")}:
            raise HTTPException(status_code=404)
        return FileResponse(DOC_IMAGES_DIR / name)

    @app.post("/api/v1/tasks")
    def create_task(
        request: TaskCreateRequest,
        response: Response,
        idempotency_key: str = Header(..., alias="Idempotency-Key", min_length=1),
        connection: psycopg.Connection = Depends(database),
    ) -> dict:
        if not idempotency_key.strip():
            raise HTTPException(status_code=422, detail="Idempotency-Key must not be blank")
        try:
            result, created = TaskStore(connection).create_task(request, idempotency_key.strip())
        except IdempotencyConflictError:
            raise HTTPException(status_code=409, detail="idempotency key conflict") from None
        except TaskStateConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None
        response.status_code = 201 if created else 200
        return result

    @app.get("/api/v1/tasks/{task_id}")
    def get_task(
        task_id: str,
        connection: psycopg.Connection = Depends(database),
    ) -> dict:
        try:
            return TaskStore(connection).get_task(task_id)
        except TaskNotFoundError:
            raise HTTPException(status_code=404, detail="task not found") from None

    @app.post("/api/v1/tasks/{task_id}/cancel")
    def cancel_task(
        task_id: str,
        request: CancelRequest,
        connection: psycopg.Connection = Depends(database),
    ) -> dict[str, str]:
        try:
            return TaskStore(connection).cancel_task(task_id, request.reason)
        except TaskNotFoundError:
            raise HTTPException(status_code=404, detail="task not found") from None
        except TaskStateConflictError:
            raise HTTPException(status_code=409, detail="task cannot be canceled") from None

    # The list and the inference lookup must agree, including when a model goes offline
    # between selection and upload. Unknown formats are allowed for untrained base models.
    mac_deployments = """
        FROM model_deployments d JOIN model_versions m ON m.version = d.model_version
        WHERE d.rsi_owner IS NULL AND d.endpoint IS NOT NULL AND d.endpoint <> ''
          AND d.error IS NULL AND m.status <> 'RETIRED'
          AND (m.metrics->>'output_format' IN ('desktop-action-v1', 'desktop-thought-action-v1')
               OR (m.metrics->>'output_format' IS NULL AND m.run_id IS NULL AND m.kind = 'model'))
    """

    def infer_device(request: InferenceRequest) -> InferenceResponse:
        service = model_service
        if service is None:
            with connect(current_settings) as connection:
                if request.action_space == "desktop":
                    row = connection.execute(
                        "SELECT d.endpoint, d.token " + mac_deployments + " AND d.model_version = %s",
                        (request.model_version,),
                    ).fetchone()
                else:
                    row = connection.execute(
                        "SELECT endpoint, token FROM model_deployments "
                        "WHERE model_version = %s AND rsi_owner IS NULL AND endpoint IS NOT NULL",
                        (request.model_version,),
                    ).fetchone()
            if row is None:
                raise HTTPException(status_code=503, detail="model is not online on H800")
            service = HttpModelService(
                row["endpoint"], current_settings.model_request_timeout_seconds, row["token"]
            )
        try:
            return service.infer(request)
        except ModelVersionNotFoundError:
            raise HTTPException(status_code=404, detail="model version not found") from None
        except ModelUnavailableError:
            raise HTTPException(status_code=503, detail="model unavailable") from None
        except InferenceTimeoutError:
            raise HTTPException(status_code=504, detail="inference timeout") from None
        except InvalidActionOutputError:
            raise HTTPException(status_code=422, detail="invalid action output") from None

    @app.post(PHONE_INFER_PATH)
    def phone_infer(
        request: PhoneInferenceRequest,
        http_response: Response,
        authorization: str | None = Header(default=None),
    ) -> dict:
        token = current_settings.phone_api_token
        if token is None:
            raise HTTPException(status_code=503, detail="phone API is not configured")
        expected = f"Bearer {token.get_secret_value()}"
        if authorization is None or not hmac.compare_digest(authorization, expected):
            raise HTTPException(status_code=401, detail="invalid phone API token")
        result = infer_device(InferenceRequest(**request.model_dump(mode="json")))
        http_response.headers["Cache-Control"] = "no-store"
        payload = result.model_dump(mode="json")
        if result.output_format == wm.FORMAT:
            delta = payload['action'].pop('memory_update')
            payload['memory_after'] = wm.apply(request.memory, delta)
        return payload

    def require_mac_token(authorization: str | None = Header(default=None)) -> None:
        token = current_settings.mac_api_token
        if token is None:
            raise HTTPException(status_code=503, detail="Mac API is not configured")
        expected = f"Bearer {token.get_secret_value()}".encode()
        if not authorization or not hmac.compare_digest(authorization.encode(), expected):
            raise HTTPException(status_code=401, detail="invalid Mac API token")

    @app.get(MAC_MODELS_PATH, dependencies=[Depends(require_mac_token)])
    def mac_models(http_response: Response) -> dict[str, list[str]]:
        http_response.headers["Cache-Control"] = "no-store"
        with connect(current_settings) as connection:
            rows = connection.execute(
                "SELECT m.version " + mac_deployments + " ORDER BY m.created_at DESC, m.version"
            ).fetchall()
        return {"models": [row["version"] for row in rows]}

    @app.post(MAC_INFER_PATH, dependencies=[Depends(require_mac_token)])
    def mac_infer(request: MacInferenceRequest, http_response: Response) -> dict:
        if not request.image_uri.startswith("data:image/png;base64,"):
            raise HTTPException(status_code=422, detail="expected an inline PNG")
        try:
            image = base64.b64decode(request.image_uri.removeprefix("data:image/png;base64,"), validate=True)
        except ValueError:
            raise HTTPException(status_code=422, detail="invalid PNG") from None
        if not _valid_png(image) or max(int.from_bytes(image[i:i+4], "big") for i in (16, 20)) > 4096:
            raise HTTPException(status_code=422, detail="expected a PNG up to 4096 pixels per side")
        result = infer_device(InferenceRequest(action_space="desktop", **request.model_dump(mode="json")))
        if (result.request_id != request.request_id or result.model_version != request.model_version
                or result.output_format not in {"desktop-action-v1", "desktop-thought-action-v1"}):
            raise HTTPException(status_code=502, detail="unexpected desktop model response")
        try:
            action = validate_action({k: v for k, v in result.action.items() if k != "thought"}, "desktop")
        except (ValueError, TypeError):
            raise HTTPException(status_code=502, detail="invalid desktop action") from None
        http_response.headers["Cache-Control"] = "no-store"
        return {"request_id": request.request_id, "action": action, "latency_ms": result.latency_ms}

    @app.post("/internal/v1/model/infer")
    def infer_model(request: InferenceRequest) -> dict:
        try:
            return current_model_service.infer(request).model_dump(mode="json")
        except ModelVersionNotFoundError:
            raise HTTPException(status_code=404, detail="model version not found") from None
        except ModelUnavailableError:
            raise HTTPException(status_code=503, detail="model unavailable") from None
        except InferenceTimeoutError:
            raise HTTPException(status_code=504, detail="inference timeout") from None
        except InvalidActionOutputError:
            raise HTTPException(status_code=422, detail="invalid action output") from None

    @app.post("/internal/v1/model-versions")
    def register_model(
        request: ModelVersionRequest,
        connection: psycopg.Connection = Depends(database),
    ) -> dict:
        try:
            return RegistryStore(connection).register_model(request)
        except VersionNotFoundError:
            raise HTTPException(status_code=404, detail="base model version not found") from None
        except RegistryConflictError:
            raise HTTPException(status_code=409, detail="model version already exists") from None

    @app.post("/internal/v1/datasets")
    def register_dataset(
        request: DatasetRequest,
        connection: psycopg.Connection = Depends(database),
    ) -> dict:
        try:
            return RegistryStore(connection).register_dataset(request)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            raise HTTPException(status_code=422, detail=f"dataset verification failed: {exc}") from None
        except RegistryConflictError:
            raise HTTPException(status_code=409, detail="dataset version already exists") from None

    @app.get("/api/v1/training/recipes")
    def list_recipes(connection: psycopg.Connection = Depends(database)) -> list[dict]:
        return RegistryStore(connection).list_recipes()

    @app.post("/api/v1/training/recipes", status_code=201)
    def save_recipe(request: SaveRecipeRequest, connection: psycopg.Connection = Depends(database)) -> dict:
        return RegistryStore(connection).save_recipe(request)

    def preview_sft(request: TrainingRunRequest, connection: psycopg.Connection) -> dict:
        if request.algorithm != 'sft' or not request.dataset_version:
            raise HTTPException(status_code=422, detail='训练计划预览仅适用于 SFT')
        config = request.config
        try:
            rows = dataset_by_version(request.dataset_version, connection)
            validate_rows(rows, config.output_format, 'sft')
            if config.output_format in nt.SPACES:
                tool_review.require_reviewed(rows)
            return make_plan(rows, config.sft_plan or {}, epochs=config.epochs, batch_size=config.batch_size,
                             gradient_accumulation=config.gradient_accumulation, learning_rate=config.learning_rate,
                             seed=config.seed, shuffle=config.shuffle).summary
        except (ValueError, TypeError, KeyError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    @app.post('/api/v1/training/preview')
    def preview_training(request: TrainingRunRequest, connection: psycopg.Connection = Depends(database)) -> dict:
        try:
            RegistryStore(connection).check_recipe(request.config)
        except VersionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None
        except RegistryConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None
        return preview_sft(request, connection)

    @app.post("/api/v1/training/runs")
    def create_training_run(
        request: TrainingRunRequest,
        response: Response,
        idempotency_key: str = Header(..., alias="Idempotency-Key", min_length=1),
        connection: psycopg.Connection = Depends(database),
    ) -> dict:
        if not idempotency_key.strip():
            raise HTTPException(status_code=422, detail="Idempotency-Key must not be blank")
        if request.config.sft_plan is not None or (request.algorithm == 'sft' and request.config.output_format in wm.FORMATS):
            preview_sft(request, connection)
        try:
            result, created = RegistryStore(connection).create_training_run(
                request, idempotency_key.strip()
            )
        except VersionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None
        except RegistryConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None
        response.status_code = 201 if created else 200
        return result

    @app.get("/api/v1/training/runs/{run_id}")
    def get_training_run(
        run_id: str,
        connection: psycopg.Connection = Depends(database),
    ) -> dict:
        result = RegistryStore(connection).get_training_run(run_id)
        if result is None:
            raise HTTPException(status_code=404, detail="training run not found")
        result["evaluations"] = ConsoleStore(connection).run_evaluations(run_id)
        return result

    def dispatch_lifecycle(lease: dict[str, Any], sandbox_id: str, request: LifecycleRequest) -> dict[str, Any]:
        if redis_client is None:
            raise HTTPException(status_code=503, detail="lifecycle queue is unavailable")
        command_id = uuid.uuid4().hex
        response_key = f"alvarez:lifecycle:response:{command_id}"
        command = {
            "sandbox_id": sandbox_id,
            "lease_id": request.lease_id,
            "operation": request.operation,
            "snapshot_id": request.snapshot_id,
            "expires_at": time.time() + current_settings.lifecycle_command_ttl_seconds,
        }
        stream = lifecycle_stream_for_node(lease["runtime_backend"], lease["node_id"])
        try:
            with redis_client.pipeline() as pipeline:
                pipeline.xadd(stream, {"response_key": response_key, "command": json.dumps(command)})
                pipeline.expire(stream, current_settings.lifecycle_command_ttl_seconds * 2)
                pipeline.set(response_key + ":request", json.dumps(command), ex=86400)
                pipeline.execute()
            response = redis_client.blpop(response_key, timeout=current_settings.lifecycle_timeout_seconds)
        except redis.RedisError as exc:
            raise HTTPException(status_code=503, detail="lifecycle queue is unavailable") from exc
        if response is None:
            raise HTTPException(status_code=504, detail={
                "message": "runtime worker did not complete lifecycle operation; query command status before retrying",
                "command_id": command_id,
            })
        result = json.loads(response[1])
        if not result.get("ok"):
            status = {"not_found": 404, "conflict": 409}.get(result.get("error_type"), 503)
            raise HTTPException(status_code=status, detail=result.get("detail", "lifecycle operation failed"))
        return {
            "sandbox_id": sandbox_id,
            "lease_id": request.lease_id,
            "state": result["state"],
            "snapshot_id": result.get("snapshot_id"),
            "command_id": command_id,
        }

    @app.get("/internal/v1/sandboxes/{sandbox_id}/lifecycle/{command_id}")
    def lifecycle_status(sandbox_id: str, command_id: uuid.UUID) -> dict[str, Any]:
        if redis_client is None:
            raise HTTPException(status_code=503, detail="lifecycle queue is unavailable")
        response_key = f"alvarez:lifecycle:response:{command_id.hex}"
        try:
            saved = redis_client.get(response_key + ":request")
            if saved is None or json.loads(saved)["sandbox_id"] != sandbox_id:
                raise HTTPException(status_code=404, detail="lifecycle command not found")
            result = redis_client.get(response_key + ":result")
            if result is not None:
                return {"command_id": command_id.hex, "status": "COMPLETED", "result": json.loads(result)}
            started = redis_client.exists(response_key + ":started")
        except redis.RedisError as exc:
            raise HTTPException(status_code=503, detail="lifecycle queue is unavailable") from exc
        status = "PENDING"
        if started:
            status = "STARTED"
        elif json.loads(saved)["expires_at"] <= time.time():
            status = "EXPIRED"
        return {"command_id": command_id.hex, "status": status}

    @app.post("/internal/v1/sandboxes/{sandbox_id}/lifecycle")
    def lifecycle(
        sandbox_id: str,
        request: LifecycleRequest,
        connection: psycopg.Connection = Depends(database),
    ) -> dict:
        if request.operation == "restore" and not request.snapshot_id:
            raise HTTPException(status_code=422, detail="snapshot_id is required")
        store = TaskStore(connection)
        lease = store.validate_lease(request.lease_id, sandbox_id)
        if lease is None:
            raise HTTPException(status_code=409, detail="lease expired or invalid")
        if current_runtime is None or lease["node_id"] != current_settings.node_id:
            return dispatch_lifecycle(lease, sandbox_id, request)

        snapshot_id = request.snapshot_id
        runtime_backend = require_runtime()
        try:
            if request.operation == "pause":
                result = runtime_backend.pause(sandbox_id)
            elif request.operation == "resume":
                result = runtime_backend.resume(sandbox_id)
            elif request.operation == "snapshot_stop":
                if not runtime_backend.capabilities().snapshot:
                    raise HTTPException(status_code=409, detail="runtime does not support snapshots")
                runtime_backend.pause(sandbox_id)
                snapshot = runtime_backend.snapshot(sandbox_id)
                snapshot_id = snapshot.snapshot_id
                result = runtime_backend.health(sandbox_id)
            elif request.operation == "restore":
                if not snapshot_id:
                    raise HTTPException(status_code=422, detail="snapshot_id is required")
                if not runtime_backend.capabilities().restore:
                    raise HTTPException(status_code=409, detail="runtime does not support snapshot restore")
                result = runtime_backend.restore(sandbox_id, snapshot_id)
            else:
                result = runtime_backend.destroy(sandbox_id)
                store.finish_sandbox_destroy(request.lease_id, sandbox_id)
        except SandboxNotFoundError:
            raise HTTPException(status_code=404, detail="sandbox not found") from None
        except SnapshotNotFoundError:
            raise HTTPException(status_code=404, detail="snapshot not found") from None
        except InvalidStateError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None
        return {
            "sandbox_id": sandbox_id,
            "lease_id": request.lease_id,
            "state": result.state,
            "snapshot_id": snapshot_id,
        }

    @app.post("/internal/v1/sandboxes/{sandbox_id}/heartbeat")
    def heartbeat(
        sandbox_id: str,
        request: HeartbeatRequest,
        connection: psycopg.Connection = Depends(database),
    ) -> dict[str, object]:
        renewed = TaskStore(connection).heartbeat_lease(
            request.lease_id,
            sandbox_id,
            timedelta(seconds=request.ttl_seconds),
        )
        if not renewed:
            raise HTTPException(status_code=409, detail="lease expired or invalid")
        return {"sandbox_id": sandbox_id, "lease_id": request.lease_id, "renewed": True}

    # --- console: resources ----------------------------------------------------

    def queue_stats(nodes) -> dict[str, Any]:
        if redis_client is None:
            return {"available": False}
        try:
            by_backend = {}
            for backend in RUNTIME_BACKENDS:
                streams = [stream_for_backend(backend)]
                if backend == 'osworld':
                    streams.extend(osworld_node_stream(n['node_id']) for n in nodes
                                   if 'osworld_images' in n['resources'])
                pending = length = 0
                for stream in streams:
                    try:
                        pending += redis_client.xpending(stream, TASK_CONSUMER_GROUP)["pending"]
                    except redis.ResponseError as exc:
                        if not str(exc).startswith("NOGROUP"):
                            raise
                    length += redis_client.xlen(stream)
                by_backend[backend] = {"length": length, "pending": pending}
            return {
                "available": True,
                "length": sum(stats["length"] for stats in by_backend.values()),
                "pending": sum(stats["pending"] for stats in by_backend.values()),
                "by_backend": by_backend,
            }
        except redis.RedisError as exc:
            return {"available": False, "error": str(exc)[:200]}

    def sandboxes_with_health(store: ConsoleStore, node_id: str | None = None) -> list[dict[str, Any]]:
        rows = [row for row in store.list_sandboxes() if node_id is None or row["node_id"] == node_id]
        for row in rows:
            if row["node_id"] != current_settings.node_id:
                row["state"], row["healthy"] = "REMOTE", None
                continue
            try:
                if current_runtime is None:
                    continue
                health = current_runtime.health(row["sandbox_id"])
                row["state"], row["healthy"] = str(health.state), health.healthy
            except Exception:
                row["state"], row["healthy"] = "UNKNOWN", False
        return rows

    @app.get("/api/v1/overview")
    def overview(connection: psycopg.Connection = Depends(database)) -> dict[str, Any]:
        store = ConsoleStore(connection)
        nodes = store.list_nodes()
        return {
            "nodes": nodes,
            "task_status_counts": store.task_status_counts(),
            "queue": queue_stats(nodes),
        }

    # Separate from the overview: each sandbox costs a runtime health check, so the console asks for a
    # node's sandboxes only while that node is expanded.
    @app.get("/api/v1/sandboxes")
    def list_sandboxes(node_id: str | None = None, connection: psycopg.Connection = Depends(database)) -> list[dict]:
        return sandboxes_with_health(ConsoleStore(connection), node_id)

    @app.post("/internal/v1/nodes/{node_id}/heartbeat")
    def node_heartbeat(
        node_id: str, beat: NodeHeartbeat, connection: psycopg.Connection = Depends(database)
    ) -> dict[str, Any]:
        return {"node_id": node_id, "capacity": ConsoleStore(connection).heartbeat_node(node_id, beat)}

    @app.put("/api/v1/nodes/{node_id}/limits")
    def set_node_limits(
        node_id: str, limits: dict[str, StrictInt] = Body(), connection: psycopg.Connection = Depends(database)
    ) -> dict[str, Any]:
        try:
            return ConsoleStore(connection).set_node_limits(node_id, limits)
        except LookupError:
            raise HTTPException(status_code=404, detail="node not found") from None
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    @app.post("/api/v1/sandboxes/{sandbox_id}/destroy")
    def destroy_sandbox(sandbox_id: str, connection: psycopg.Connection = Depends(database)) -> dict:
        # Destroy goes through task cancellation so the lease owner (the consumer) tears the VM down.
        with connection.transaction():
            row = connection.execute(
                "SELECT task_id FROM tasks WHERE sandbox_id = %s AND runtime_backend IN ('firecracker', 'docker', 'emulator', 'osworld')",
                (sandbox_id,),
            ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="sandbox not found")
        try:
            return TaskStore(connection).cancel_task(row["task_id"], "console_destroy")
        except TaskStateConflictError:
            raise HTTPException(status_code=409, detail="sandbox task already finished") from None

    def image_response(uri: str | None) -> Response:
        if isinstance(uri, str) and uri.startswith("s3://"):
            try:
                payload = get_artifact(current_settings, uri)
            except RuntimeOperationError:
                raise HTTPException(status_code=404, detail="screenshot not found") from None
            return Response(content=payload, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})
        path = screenshot_path(uri, artifact_roots)
        if path is None:
            raise HTTPException(status_code=404, detail="screenshot not found")
        return FileResponse(path, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/api/v1/sandboxes/{sandbox_id}/screenshot")
    def sandbox_screenshot(sandbox_id: str, connection: psycopg.Connection = Depends(database)) -> FileResponse:
        return image_response(ConsoleStore(connection).latest_image_uri(sandbox_id))

    # --- console: catalog and episodes ------------------------------------------

    @app.get("/api/v1/catalog")
    def catalog(connection: psycopg.Connection = Depends(database)) -> dict[str, Any]:
        store = RegistryStore(connection)
        return {
            "tasks": list(TASK_CATALOG),
            "task_sets": [{"name": name, **task_set} for name, task_set in TASK_SETS.items()],
            "model_versions": store.list_model_versions(),
            "sft_sampling_modes": SAMPLING_MODES,
            "datasets": store.list_datasets(),
            "runtime_backend": current_settings.runtime_backend,
            "runtime_backends": list(current_settings.scheduler_backend_list),
            "runtime_capabilities": current_runtime.capabilities() if current_runtime else None,
            "device_backends": device_lab.backends,
        }

    # Dataset versions are immutable (re-registering conflicts), so rows cache by version.
    @functools.lru_cache(maxsize=4)
    def dataset_rows(version: str, source: str) -> list[dict[str, Any]]:
        parsed = urlparse(source)
        if parsed.scheme not in {"", "file"}:
            raise HTTPException(status_code=409, detail=f"dataset source is not a file: {source}")
        try:
            text = serving_file(unquote(parsed.path)).decode("utf-8")
        except OSError as exc:
            raise HTTPException(status_code=503, detail=f"dataset file unavailable: {exc}") from None
        return [json.loads(line) for line in text.splitlines() if line.strip()]

    def dataset_by_version(version: str, connection: psycopg.Connection) -> list[dict[str, Any]]:
        row = next((d for d in RegistryStore(connection).list_datasets() if d["dataset_version"] == version), None)
        if row is None:
            raise HTTPException(status_code=404, detail="dataset not found")
        return dataset_rows(version, row["source"])

    @app.get("/api/v1/datasets/{version}/rows")
    def get_dataset_rows(
        version: str, offset: int = Query(default=0, ge=0), limit: int = Query(default=20, ge=1, le=200),
        connection: psycopg.Connection = Depends(database),
    ) -> dict[str, Any]:
        rows = dataset_by_version(version, connection)
        return {"total": len(rows), "offset": offset, "rows": [
            {"index": index, **row} for index, row in enumerate(rows[offset:offset + limit], offset)]}

    @app.get("/api/v1/datasets/{version}/rows/{index}/image")
    def get_dataset_image(version: str, index: int, connection: psycopg.Connection = Depends(database)) -> Response:
        rows = dataset_by_version(version, connection)
        if not 0 <= index < len(rows) or not isinstance(rows[index].get("image"), str):
            raise HTTPException(status_code=404, detail="row not found")
        try:
            payload = serving_file(rows[index]["image"])
        except OSError:
            raise HTTPException(status_code=404, detail="image not found") from None
        if not _valid_png(payload):
            raise HTTPException(status_code=404, detail="image is not a PNG")
        return Response(content=payload, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/api/v1/datasets/{version}/qc")
    def get_dataset_qc(version: str, connection: psycopg.Connection = Depends(database)) -> dict[str, Any]:
        """The quality-control report the build wrote beside train.jsonl; datasets built before the policy have none."""
        row = next((d for d in RegistryStore(connection).list_datasets() if d["dataset_version"] == version), None)
        if row is None:
            raise HTTPException(status_code=404, detail="dataset not found")
        directory = Path(unquote(urlparse(row["source"]).path)).parent
        try:
            qc = json.loads(serving_file(str(directory / "qc.json")))
        except FileNotFoundError:
            qc = None
        # Migrated releases keep their original QC untouched. The v8 root never had a QC file.
        if not (qc or {}).get("trajectory"):
            try:
                migration = json.loads(serving_file(str(directory / "migration.json")))
            except FileNotFoundError:
                migration = None
            if migration and migration.get("dataset_version") == version:
                qc = qc or {"dataset_version": version, "base": migration["base"], "rows": migration["rows"],
                            "replay_rows": migration["replay_rows"], "added": [], "policy_version": "历史基础集"}
                qc.update(trajectory=migration["trajectory"], migration_audit=migration["audit"])
        if qc is None:
            raise HTTPException(status_code=404, detail="dataset has no qc report")
        if qc.get("round_id"):
            rnd = RsiStore(connection).get(qc["round_id"])
            if rnd and rnd["dataset_version"] == version and rnd["decision"]:
                qc["gate3"] = {"eval_id": rnd["eval_id"], "verdict": rnd["decision"]["verdict"],
                               "promote": rnd["decision"]["promote"]}
        return qc

    @app.get("/api/v1/datasets/{version}/download")
    def download_dataset(version: str, connection: psycopg.Connection = Depends(database)) -> FileResponse:
        """A zip of rows.jsonl plus every referenced image, with ``image`` rewritten to ``images/<n>.png``."""
        rows = dataset_by_version(version, connection)
        # ponytail: built in a temp file (datasets reach GBs of PNGs); stream the zip if disk becomes the limit.
        handle = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
        handle.close()
        names: dict[str, str] = {}
        try:
            with zipfile.ZipFile(handle.name, "w") as archive:  # PNGs are already compressed: store them.
                out = []
                def pack_image(image):
                    if image not in names:
                        names[image] = f"images/{len(names)}{Path(image).suffix or '.png'}"
                        archive.writestr(names[image], serving_file(image))
                    return names[image]

                for row in rows:
                    if isinstance(row.get('image'), str):
                        row = {**row, 'image': pack_image(row['image'])}
                    if 'history_images' in row:
                        row['history_images'] = [pack_image(p) for p in row['history_images']]
                    out.append(json.dumps(row, ensure_ascii=False) + "\n")
                archive.writestr("rows.jsonl", "".join(out), compress_type=zipfile.ZIP_DEFLATED)
        except OSError as exc:
            Path(handle.name).unlink(missing_ok=True)
            raise HTTPException(status_code=503, detail=f"dataset file unavailable: {exc}") from None
        return FileResponse(handle.name, media_type="application/zip", filename=f"{version}.zip",
                            background=BackgroundTask(Path(handle.name).unlink, missing_ok=True))

    @app.post("/api/v1/datasets/upload")
    def upload_dataset(
        file: UploadFile = File(...),
        dataset_version: str = Form(..., pattern=NAME_PATTERN),  # Trust boundary: a path component.
        schema_version: str = Form(default=ANDROID_SFT_SCHEMA, min_length=1),
        connection: psycopg.Connection = Depends(database),
    ) -> dict:
        """A zip as downloaded (rows.jsonl + images/) or a bare JSONL whose image paths already exist here."""
        target_dir = DATASET_ROOT / dataset_version
        if target_dir.exists():
            raise HTTPException(status_code=409, detail=f"directory already exists: {target_dir}")
        target_dir.mkdir(parents=True)
        try:
            if zipfile.is_zipfile(file.file):
                file.file.seek(0)
                with zipfile.ZipFile(file.file) as archive:
                    text = archive.read("rows.jsonl").decode("utf-8")
                    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
                    if not all(isinstance(row, dict) for row in rows):
                        raise ValueError("every line must be a JSON object")
                    (target_dir / "images").mkdir()
                    def unpack_image(image):
                        if not isinstance(image, str) or PurePosixPath(image).name in ('', '..', '.'):
                            raise ValueError('invalid image name')
                        local = target_dir / 'images' / PurePosixPath(image).name
                        if not local.exists():
                            data = archive.read(f'images/{local.name}')
                            if not _valid_png(data):
                                raise ValueError(f'images/{local.name} is not a valid PNG')
                            local.write_bytes(data)
                        return str(local)

                    for row in rows:
                        if isinstance(row.get('image'), str):
                            row['image'] = unpack_image(row['image'])
                        if 'history_images' in row:
                            paths = row['history_images']
                            if not isinstance(paths, list) or len(paths) > 2:
                                raise ValueError('invalid history_images')
                            row['history_images'] = [unpack_image(p) for p in paths]
            else:
                file.file.seek(0)
                rows = [json.loads(line) for line in file.file.read().decode("utf-8").splitlines() if line.strip()]
            if not rows:
                raise ValueError("dataset is empty")
            if not all(isinstance(row, dict) for row in rows):
                raise ValueError("every line must be a JSON object")
            # The trainer's own rules, so a bad dataset fails here instead of on an H800 pod. Report up to
            # 20 bad rows at once; line numbers count non-blank lines.
            errors = []
            for line, row in enumerate(rows, 1):
                try:
                    _validate_row(row, line)
                except DatasetValidationError as exc:
                    errors.append(str(exc))
                    if len(errors) == 20:
                        break
            if errors:
                raise ValueError("\n".join(errors))
            output_format = str(rows[0].get("output_format", "action-v1"))
            validate_rows(rows, output_format)
        except (KeyError, ValueError, zipfile.BadZipFile) as exc:  # JSONDecodeError/UnicodeDecodeError too.
            shutil.rmtree(target_dir, ignore_errors=True)
            raise HTTPException(status_code=422, detail=f"invalid dataset:\n{exc}") from None
        target = target_dir / "rows.jsonl"
        target.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        try:
            return RegistryStore(connection).register_dataset(DatasetRequest(
                dataset_version=dataset_version, source=str(target),
                schema_version=schema_version, output_format=output_format, sample_count=len(rows)))
        except ValueError as exc:
            shutil.rmtree(target_dir, ignore_errors=True)
            raise HTTPException(status_code=422, detail=str(exc)) from None
        except RegistryConflictError:
            shutil.rmtree(target_dir, ignore_errors=True)
            raise HTTPException(status_code=409, detail="dataset version already exists") from None

    @app.delete("/api/v1/datasets/{version}")
    def delete_dataset(version: str, connection: psycopg.Connection = Depends(database)) -> dict:
        try:
            row = RegistryStore(connection).delete_dataset(version)
        except RegistryConflictError:
            raise HTTPException(status_code=409, detail="dataset is used by a training run; delete the run first") from None
        if row is None:
            raise HTTPException(status_code=404, detail="dataset not found")
        dataset_rows.cache_clear()  # A re-upload under this version reuses the same source path.
        # Files go only for uploads (their exact layout); other sources, e.g. teacher datasets, stay on disk.
        uploaded = DATASET_ROOT / version
        if unquote(urlparse(row["source"]).path) == str(uploaded / "rows.jsonl"):
            shutil.rmtree(uploaded, ignore_errors=True)
        return {"deleted": version}

    @app.get("/api/v1/task-sets/{name}/download")
    def download_task_set(name: str) -> Response:
        if name not in TASK_SETS:
            raise HTTPException(status_code=404, detail="task set not found")
        task_set = TASK_SETS[name]
        body = {"name": name, "label": task_set["label"], "purpose": task_set["purpose"], "tasks": task_set["tasks"]}
        return Response(content=json.dumps(body, ensure_ascii=False, indent=2), media_type="application/json",
                        headers={"Content-Disposition": f'attachment; filename="{name}.json"'})

    @app.post("/api/v1/task-sets/upload")
    def upload_task_set(
        file: UploadFile = File(...),
        name: str = Form(..., pattern=NAME_PATTERN),
        label: str = Form(..., min_length=1, max_length=200),
        purpose: Literal["train", "eval"] = Form(...),
    ) -> dict:
        """A JSON file as downloaded ({..., "tasks": [...]}) or a bare task list; the form sets name/label/purpose."""
        if name in TASK_SETS:
            raise HTTPException(status_code=409, detail="task set already exists")
        try:
            data = json.loads(file.file.read().decode("utf-8"))
            tasks = data["tasks"] if isinstance(data, dict) else data
            tasks = [TaskSpec(**task).model_dump(exclude_none=True) for task in tasks]
            if not tasks:
                raise ValueError("task set is empty")
            # Train and eval seeds live in disjoint ranges so their task parameters never coincide;
            # a train set on eval seeds would leak evaluation tasks into training.
            seeds = TRAIN_SEEDS if purpose == "train" else EVAL_SEEDS
            for task in tasks:
                parsed = parse_app_image(task["app_image"]) if task["task_type"] == "android_world" else None
                if parsed is not None and parsed[1] not in seeds:
                    raise ValueError(f"{task['app_image']}: a {purpose} seed must be in "
                                     f"{seeds.start}..{seeds.stop - 1}")
        except (KeyError, TypeError, ValueError, UnsupportedAndroidTask) as exc:  # ValidationError is a ValueError.
            raise HTTPException(status_code=422, detail=f"invalid task set: {exc}") from None
        task_set = {"label": label, "purpose": purpose, "tasks": tasks}
        task_set_dir.mkdir(parents=True, exist_ok=True)
        (task_set_dir / f"{name}.json").write_text(json.dumps(task_set, ensure_ascii=False, indent=2), encoding="utf-8")
        TASK_SETS[name] = {**task_set, "custom": True}
        return {"name": name, "task_count": len(tasks)}

    @app.delete("/api/v1/task-sets/{name}")
    def delete_task_set(name: str) -> dict:
        if name not in TASK_SETS:
            raise HTTPException(status_code=404, detail="task set not found")
        if not TASK_SETS[name].get("custom"):
            raise HTTPException(status_code=409, detail="built-in task sets are defined in code and cannot be deleted")
        # Runs copied their tasks at creation, so existing runs are unaffected.
        (task_set_dir / f"{name}.json").unlink(missing_ok=True)
        del TASK_SETS[name]
        return {"deleted": name}

    @app.get("/api/v1/task-sets/{name}")
    def get_task_set(name: str) -> dict[str, Any]:
        if name not in TASK_SETS:
            raise HTTPException(status_code=404, detail="task set not found")

        def goal(task: dict[str, Any]) -> str | None:  # What the seed generated, so a hand-made set can be checked.
            try:
                return task.get("instruction") or default_instruction(task["task_type"], task["app_image"])
            except Exception:
                return None

        return {"name": name, **TASK_SETS[name], "tasks": [
            {**task, "instruction": goal(task), "images": task_images(task)}
            for task in TASK_SETS[name]["tasks"]]}

    def task_images(task: dict[str, Any]) -> list[str]:
        """The task's own images: files its setup downloads that are pictures (osworld only)."""
        from alvarezgui.node_agent import osworld_tasks

        parsed = osworld_tasks.parse_app_image(task.get("app_image", "")) if task.get("task_type") == "osworld" else None
        if parsed is None or parsed[0] == "v2_1":
            return []
        try:
            return osworld_tasks.image_urls(osworld_tasks.load_task(str(osworld_tasks.tasks_dir()), *parsed))
        except osworld_tasks.UnsupportedOsworldTask:
            return []

    @app.get("/api/v1/task-sets/{name}/tasks/{index}/images/{image_index}")
    def task_image(name: str, index: int, image_index: int) -> FileResponse:
        """Proxy one task image: task fixtures live on huggingface.co, which the browser cannot reach."""
        tasks = TASK_SETS.get(name, {}).get("tasks") or []
        if not 0 <= index < len(tasks):
            raise HTTPException(status_code=404, detail="task not found")
        urls = task_images(tasks[index])
        if not 0 <= image_index < len(urls):
            raise HTTPException(status_code=404, detail="task image not found")
        url = urls[image_index]
        suffix = PurePosixPath(urlparse(url).path).suffix.lower()
        cached = current_settings.data_dir / "task-images" / f"{hashlib.sha256(url.encode()).hexdigest()}{suffix}"
        if not cached.is_file():
            proxy = current_settings.osworld_download_proxy
            handlers = [ProxyHandler({"http": proxy, "https": proxy})] if proxy else []
            try:
                with build_opener(*handlers).open(url, timeout=30) as response:
                    payload = response.read()
            except (OSError, ValueError) as exc:
                raise HTTPException(status_code=502, detail=f"cannot fetch task image: {exc}") from None
            cached.parent.mkdir(parents=True, exist_ok=True)
            partial = cached.with_name(f"{cached.name}.{uuid.uuid4().hex}.part")
            partial.write_bytes(payload)
            partial.replace(cached)
        return FileResponse(cached, media_type=mimetypes.guess_type(cached.name)[0] or "application/octet-stream")

    @app.get("/internal/v1/model-versions/{version}")
    def get_model_version(version: str, connection: psycopg.Connection = Depends(database)) -> dict:
        row = RegistryStore(connection).get_model_version(version)
        if row is None:
            raise HTTPException(status_code=404, detail="model version not found")
        return row

    @app.post("/api/v1/model-versions/{version}/online")
    def online_model_version(version: str, connection: psycopg.Connection = Depends(database)) -> dict[str, Any]:
        try:
            row = RegistryStore(connection).request_deployment(version)
        except RegistryConflictError as exc:
            raise HTTPException(status_code=409, detail={'code': 'DEPLOYMENT_OWNED', 'message': str(exc)}) from exc
        if row is None:
            raise HTTPException(status_code=404, detail={
                "code": "MODEL_NOT_FOUND", "message": "model version not found",
            })
        return {"version": version, "accelerator": "h800", "online": row["endpoint"] is not None,
                "endpoint": row["endpoint"]}

    @app.post("/api/v1/model-versions/{version}/offline")
    def offline_model_version(version: str, connection: psycopg.Connection = Depends(database)) -> dict[str, Any]:
        if not RegistryStore(connection).withdraw_deployment(version):
            raise HTTPException(status_code=404, detail={
                "code": "DEPLOYMENT_NOT_FOUND", "message": "this version is not online on H800",
            })
        return {"version": version, "accelerator": "h800", "online": False}

    @app.post("/api/v1/model-versions/{version}/promote")
    def promote_model_version(version: str, connection: psycopg.Connection = Depends(database)) -> dict[str, Any]:
        try:
            return RegistryStore(connection).promote_model_version(version)
        except VersionNotFoundError:
            raise HTTPException(status_code=404, detail={"code": "MODEL_NOT_FOUND", "message": "model version not found"}) from None
        except RegistryConflictError as exc:
            raise HTTPException(status_code=409, detail={"code": "NOT_A_RUN_CHECKPOINT", "message": str(exc)}) from None

    @app.post("/api/v1/model-versions/{version}/merge", status_code=202)
    def merge_model_version(
        version: str, request: MergeRequest, connection: psycopg.Connection = Depends(database),
    ) -> dict[str, Any]:
        """Queue merging ``version``'s LoRA adapter into full weights on H800; the launcher registers the
        result as ``target_version`` (child of ``version``) once its pod finishes, usually in a few minutes."""
        store = RegistryStore(connection)
        model = store.get_model_version(version)
        if model is None or model["status"] == "RETIRED":
            raise HTTPException(status_code=404, detail={"code": "MODEL_NOT_FOUND", "message": "model version not found"})
        if not model["adapter"]:
            raise HTTPException(status_code=409, detail={
                "code": "NOT_ADAPTER", "message": f"{version} already has full weights",
            })
        target = request.target_version or f"{version}-merged"
        work, output = CFS_ROOT / "alvarez-merges" / target, CFS_ROOT / "alvarez-checkpoints" / "merged" / target
        if len(target) > 100 or store.get_model_version(target) is not None or output.exists():
            raise HTTPException(status_code=409, detail={
                "code": "MODEL_EXISTS", "message": f"model version {target} already exists or is too long",
            })
        if (work / "FAILED").exists() and (work / "DONE").exists():
            shutil.rmtree(work)  # A failed earlier attempt; its reason was logged by the launcher.
        try:
            work.mkdir(parents=True)
        except FileExistsError:
            raise HTTPException(status_code=409, detail={
                "code": "MERGE_PENDING", "message": f"a merge into {target} is already queued",
            }) from None
        fields = ("output_format", "visual_views", "memory_profile", "eval_memory_compat", "tool_revision")
        metrics = {key: model["metrics"][key] for key in fields if key in model["metrics"]}
        pending = work / "request.json.tmp"
        pending.write_text(json.dumps({"version": version, "target": target,
                                       "metrics": {**metrics, "merged_from": version}}))
        pending.replace(work / "request.json")
        return {"version": target, "merged_from": version, "status": "QUEUED"}

    @app.delete("/api/v1/model-versions/{version}")
    def delete_model_version(
        version: str,
        cascade_training_runs: bool = Query(default=False),
        connection: psycopg.Connection = Depends(database),
    ) -> dict:
        # A resident H800 service is deleted with its version, and running trials may still be sampling
        # from it: 下线 H800 first (that waits for no one, so it is the operator's call).
        # Its own transaction: a bare execute opens an implicit one that turns the registry's later
        # transactions into savepoints, so a failed cleanup would roll back the RETIRED mark too.
        with connection.transaction():
            deployed = connection.execute(
                "SELECT endpoint FROM model_deployments WHERE model_version = %s", (version,)
            ).fetchone()
        if deployed is not None and deployed["endpoint"]:
            raise HTTPException(status_code=409, detail={
                "code": "MODEL_DEPLOYED", "message": "model version is online on H800; take it offline first",
            })
        model = RegistryStore(connection).get_model_version(version)
        original = cfs_checkpoint(model["checkpoint_uri"]) if model else None
        try:
            # CFS has its own validated cleanup path; do not require the local managed root for it.
            def cleanup_cfs(_version: str) -> bool:
                if original is not None and original.is_dir():
                    shutil.rmtree(original)
                    return True
                return False

            result = RegistryStore(connection).delete_model_version(
                version,
                current_settings.checkpoint_cleanup_root,
                cascade_training_runs=cascade_training_runs,
                checkpoint_cleanup=cleanup_cfs if original is not None else None,
            )
            # The registry owns checkpoint cleanup and deliberately preserves shared checkpoints.
            # Do not remove ``original`` here as well: aliases may point at another version's weights.
            # A copy staged for H800 evaluations must not outlive the model: a later model at the
            # same path would otherwise be served from the stale copy.
            staged = cfs_staged_copy(model["checkpoint_uri"]) if model else None
            if staged is not None:
                shutil.rmtree(staged)
            return result
        except VersionNotFoundError:
            raise HTTPException(status_code=404, detail={
                "code": "MODEL_NOT_FOUND",
                "message": "model version not found",
            }) from None
        except ModelInUseError as exc:
            raise HTTPException(status_code=409, detail={
                "code": "MODEL_IN_USE",
                "message": ("模型正用于待提交的训练后成对评测" if exc.references.get("pending_eval_baselines")
                            else "model version is referenced"),
                "references": exc.references,
                "training_run_ids": exc.training_run_ids,
                "evaluation_ids": exc.evaluation_ids,
            }) from None
        except ModelProtectedError as exc:
            raise HTTPException(status_code=409, detail={
                "code": "MODEL_PROTECTED",
                "message": str(exc),
            }) from None
        except CheckpointUnmanagedError as exc:
            raise HTTPException(status_code=409, detail={
                "code": "CHECKPOINT_UNMANAGED",
                "message": str(exc),
            }) from None
        except CheckpointCleanupError as exc:
            raise HTTPException(status_code=503, detail={
                "code": "CHECKPOINT_CLEANUP_FAILED",
                "message": str(exc),
            }) from None

    @app.get("/api/v1/episodes/{episode_id}")
    def get_episode(episode_id: str, connection: psycopg.Connection = Depends(database)) -> dict:
        episode = ConsoleStore(connection).get_episode(episode_id)
        if episode is None:
            raise HTTPException(status_code=404, detail="episode not found")
        return episode

    @app.get("/api/v1/episodes/{episode_id}/steps/{step_id}/screenshot")
    def step_screenshot(
        episode_id: str, step_id: int, connection: psycopg.Connection = Depends(database)
    ) -> FileResponse:
        return image_response(ConsoleStore(connection).step_image_uri(episode_id, step_id))

    @app.get("/api/v1/episodes/{episode_id}/final-screenshot")
    def final_screenshot(episode_id: str, connection: psycopg.Connection = Depends(database)) -> FileResponse:
        return image_response(ConsoleStore(connection).step_image_uri(episode_id, None))

    # --- console: training runs ---------------------------------------------------

    @app.get("/api/v1/training/runs")
    def list_training_runs(connection: psycopg.Connection = Depends(database)) -> list[dict]:
        return RegistryStore(connection).list_training_runs()

    @app.post("/api/v1/training/runs/{run_id}/cancel")
    def cancel_training_run(run_id: str, connection: psycopg.Connection = Depends(database)) -> dict:
        status = RegistryStore(connection).cancel_training_run(run_id)
        if status is None:
            raise HTTPException(status_code=404, detail="training run not found")
        if status != "CANCELED":
            raise HTTPException(status_code=409, detail=f"training run already {status}")
        # Queued rollout tasks would otherwise still occupy sandboxes after the run stops.
        with connection.transaction():
            active = connection.execute(
                "SELECT task_id FROM tasks WHERE run_id = %s"
                " AND status IN ('QUEUED','ALLOCATING','RUNNING_ENV','WAITING_MODEL')",
                (run_id,),
            ).fetchall()
        cancel_tasks(connection, [row["task_id"] for row in active], "training_run_canceled")
        return {"run_id": run_id, "status": status}

    def cancel_tasks(connection: psycopg.Connection, task_ids: list[str], reason: str) -> int:
        canceled = 0
        for task_id in task_ids:
            try:
                TaskStore(connection).cancel_task(task_id, reason)
                canceled += 1
            except TaskStateConflictError:
                pass  # Finished between listing and canceling.
        return canceled

    @app.delete("/api/v1/training/runs/{run_id}")
    def delete_training_run(run_id: str, connection: psycopg.Connection = Depends(database)) -> dict:
        try:
            deleted = ConsoleStore(connection).delete_training_run(run_id)
        except StillActiveError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None
        if not deleted:
            raise HTTPException(status_code=404, detail="training run not found")
        return {"run_id": run_id, "deleted": True}

    @app.get("/api/v1/training/runs/{run_id}/metrics")
    def training_metrics(
        run_id: str,
        since_step: int = Query(default=-1, ge=-1),
        max_points: int | None = Query(default=None, ge=2, le=100_000),
        connection: psycopg.Connection = Depends(database),
    ) -> dict[str, Any]:
        return {"run_id": run_id, "series": RegistryStore(connection).get_metrics(run_id, since_step, max_points)}

    @app.get("/api/v1/training/runs/{run_id}/rollouts")
    def training_rollouts(run_id: str, actions_only: bool = False,
                          connection: psycopg.Connection = Depends(database)) -> list[dict]:
        return ConsoleStore(connection).list_rollouts(run_id, actions_only=actions_only)

    # --- H800 launcher -------------------------------------------------------------

    @app.post("/internal/v1/training/claim")
    def claim_training_run(connection: psycopg.Connection = Depends(database)) -> dict[str, Any]:
        return {"run": RegistryStore(connection).claim_next_training_run()}

    def require_run(store: RegistryStore, run_id: str) -> str:
        status = store.run_status(run_id)
        if status is None:
            raise HTTPException(status_code=404, detail="training run not found")
        return status

    def require_live_run(store: RegistryStore, run_id: str) -> str:
        run = store.get_training_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="training run not found")
        if run["runtime_backend"] == "fake":
            raise HTTPException(status_code=409, detail="historical runtime is read-only")
        return run["status"]

    @app.post("/internal/v1/training/runs/{run_id}/metrics")
    def post_training_metrics(
        run_id: str, request: MetricsRequest, connection: psycopg.Connection = Depends(database)
    ) -> dict[str, str]:
        store = RegistryStore(connection)
        status = require_live_run(store, run_id)
        store.record_metrics(run_id, request.points)
        return {"run_id": run_id, "status": status}

    @app.post("/internal/v1/training/runs/{run_id}/logs")
    def post_training_logs(
        run_id: str, request: LogsRequest, connection: psycopg.Connection = Depends(database)
    ) -> dict[str, str]:
        store = RegistryStore(connection)
        status = require_live_run(store, run_id)
        store.append_log(run_id, request.lines)
        return {"run_id": run_id, "status": status}

    @app.post("/internal/v1/training/runs/{run_id}/rollouts")
    def post_training_rollouts(
        run_id: str, request: RolloutRequest, connection: psycopg.Connection = Depends(database)
    ) -> dict[str, Any]:
        if require_live_run(RegistryStore(connection), run_id) != "RUNNING":
            raise HTTPException(status_code=409, detail="training run is not running")
        try:
            return {"tasks": ConsoleStore(connection).create_rollouts(run_id, request)}
        except VersionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None
        except RuntimeBackendRetiredError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None

    @app.post("/internal/v1/training/runs/{run_id}/rollouts/retry")
    def retry_training_rollouts(
        run_id: str, request: RolloutRetryRequest, connection: psycopg.Connection = Depends(database)
    ) -> dict[str, Any]:
        if require_live_run(RegistryStore(connection), run_id) != "RUNNING":
            raise HTTPException(status_code=409, detail="training run is not running")
        return ConsoleStore(connection).retry_rollouts(run_id, request)

    @app.get("/internal/v1/training/runs/{run_id}/rollouts")
    def get_training_rollouts(
        run_id: str,
        round: int = Query(ge=0),
        history_only: bool = False,
        connection: psycopg.Connection = Depends(database),
    ) -> dict[str, Any]:
        store = RegistryStore(connection)
        return {"status": require_run(store, run_id),
                "tasks": ConsoleStore(connection).list_rollouts(run_id, round, history_only=history_only)}

    @app.post("/internal/v1/training/runs/{run_id}/finish")
    def finish_training(
        run_id: str, request: FinishRequest, connection: psycopg.Connection = Depends(database)
    ) -> dict[str, Any]:
        store = RegistryStore(connection)
        require_live_run(store, run_id)
        updated = store.finish_training_run(
            run_id, succeeded=request.succeeded, metrics=request.metrics, checkpoint_uri=request.checkpoint_uri
        )
        return {"run_id": run_id, "updated": updated, "status": store.run_status(run_id)}

    # --- console: evaluations -------------------------------------------------------

    @app.post("/api/v1/evaluations")
    def create_evaluation(
        request: EvaluationRequest,
        response: Response,
        idempotency_key: str = Header(..., alias="Idempotency-Key", min_length=1),
        connection: psycopg.Connection = Depends(database),
    ) -> dict:
        try:
            result, created = ConsoleStore(connection).create_evaluation(request, idempotency_key.strip())
        except VersionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None
        except IdempotencyConflictError:
            raise HTTPException(status_code=409, detail="idempotency key conflict") from None
        except (RuntimeBackendRetiredError, EvaluationNotReadyError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None
        response.status_code = 201 if created else 200
        return result

    @app.post("/api/v1/evaluations/{eval_id}/cancel")
    def cancel_evaluation(eval_id: str, connection: psycopg.Connection = Depends(database)) -> dict:
        task_ids = ConsoleStore(connection).evaluation_task_ids(eval_id)
        if task_ids is None:
            raise HTTPException(status_code=404, detail="evaluation not found")
        if not task_ids:
            raise HTTPException(status_code=409, detail="evaluation already finished")
        return {"eval_id": eval_id, "canceled_trials": cancel_tasks(connection, task_ids, "evaluation_canceled")}

    @app.post("/api/v1/evaluations/{eval_id}/retry")
    def retry_evaluation(eval_id: str, connection: psycopg.Connection = Depends(database)) -> dict:
        store = ConsoleStore(connection)
        if store.evaluation_task_ids(eval_id) is None:
            raise HTTPException(status_code=404, detail="evaluation not found")
        return {"eval_id": eval_id, "retried_trials": len(store.retry_errored_trials(eval_id))}

    # H800 launcher: deploy the models of accelerator=h800 evaluations, then publish the endpoint.
    @app.get("/internal/v1/evaluations/h800")
    def active_h800_evaluations(connection: psycopg.Connection = Depends(database)) -> list[dict]:
        return ConsoleStore(connection).active_h800_evaluations()

    # H800 launcher: keep a pod for each resident deployment, then report its endpoint or why it failed.
    @app.get("/internal/v1/deployments/h800")
    def h800_deployments(connection: psycopg.Connection = Depends(database)) -> list[dict]:
        return RegistryStore(connection).list_deployments()

    @app.put("/internal/v1/deployments/{version}/endpoint")
    def publish_deployment_endpoint(
        version: str, request: DeploymentStatusRequest, connection: psycopg.Connection = Depends(database)
    ) -> dict:
        if not RegistryStore(connection).set_deployment_endpoint(
                version, request.endpoint, request.token, request.error, rsi_owner=request.rsi_owner):
            raise HTTPException(status_code=404, detail="H800 deployment not found")
        return {"model_version": version, "online": request.endpoint is not None}

    @app.put("/internal/v1/evaluations/{eval_id}/model-endpoint")
    def publish_model_endpoint(
        eval_id: str, request: ModelEndpointRequest, connection: psycopg.Connection = Depends(database)
    ) -> dict:
        if not ConsoleStore(connection).set_model_endpoint(eval_id, request.endpoint, request.token):
            raise HTTPException(status_code=404, detail="H800 evaluation not found")
        return {"eval_id": eval_id, "model_ready": request.endpoint is not None}

    @app.put("/internal/v1/evaluations/{eval_id}/version-endpoint")
    def publish_version_endpoint(
        eval_id: str, request: VersionEndpointRequest, connection: psycopg.Connection = Depends(database)
    ) -> dict:
        """One H800 pod per model: that model's trials start once its own service is published."""
        if not ConsoleStore(connection).set_version_endpoint(eval_id, request.model_version, request.endpoint,
                                                             request.token):
            raise HTTPException(status_code=404, detail="H800 evaluation or model version not found")
        return {"eval_id": eval_id, "model_version": request.model_version, "model_ready": request.endpoint is not None}

    @app.put("/internal/v1/training/runs/{run_id}/model-endpoint")
    def publish_training_model_endpoint(
        run_id: str, request: ModelEndpointRequest, connection: psycopg.Connection = Depends(database)
    ) -> dict:
        if not RegistryStore(connection).set_model_endpoint(run_id, request.endpoint, request.token):
            raise HTTPException(status_code=404, detail="H800 training run not found")
        return {"run_id": run_id, "model_ready": request.endpoint is not None}

    @app.post("/internal/v1/evaluations/{eval_id}/serving-failed")
    def h800_serving_failed(
        eval_id: str, request: ServingFailure, connection: psycopg.Connection = Depends(database)
    ) -> dict:
        task_ids = ConsoleStore(connection).evaluation_task_ids(eval_id)
        if task_ids is None:
            raise HTTPException(status_code=404, detail="evaluation not found")
        reason = f"h800_model_service_failed: {request.message}"
        return {"eval_id": eval_id, "canceled_trials": cancel_tasks(connection, task_ids, reason)}

    @app.delete("/api/v1/evaluations/{eval_id}")
    def delete_evaluation(eval_id: str, connection: psycopg.Connection = Depends(database)) -> dict:
        try:
            deleted = ConsoleStore(connection).delete_evaluation(eval_id)
        except StillActiveError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None
        if not deleted:
            raise HTTPException(status_code=404, detail="evaluation not found")
        return {"eval_id": eval_id, "deleted": True}

    @app.get("/api/v1/evaluations")
    def list_evaluations(connection: psycopg.Connection = Depends(database)) -> list[dict]:
        return ConsoleStore(connection).list_evaluations()

    # ---- RSI rounds: diagnose -> record (scripts/rsi_round.py) -> train -> paired eval -> verdict.
    # The console creates the round and reads its state; the long-running recording and dataset build
    # run in scripts/rsi_round.py on this host, which writes each step back through RsiStore.

    def spawn_rsi_step(round_id: str, step: str, student: str | None = None) -> dict:
        """Run one stage of scripts/rsi_round.py in the background; it reports progress back through RsiStore."""
        work = current_settings.data_dir / "rsi" / round_id
        work.mkdir(parents=True, exist_ok=True)
        pid_file = work / f"{step}.pid"
        if pid_file.exists():
            pid = int(pid_file.read_text() or 0)
            try:
                os.kill(pid, 0)
                raise HTTPException(status_code=409, detail=f"{step} is already running (pid {pid})")
            except ProcessLookupError:
                pass
        log = (work / f"{step}.log").open("a")
        process = subprocess.Popen(
            [sys.executable, str(REPO_DIR / "scripts/rsi_round.py"), round_id, "--from", step,
             *(["--student", student] if student else [])],
            cwd=REPO_DIR, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            env={**os.environ, "ALVAREZ_DATA_DIR": str(current_settings.data_dir.resolve())})
        # Reap completed children promptly: a zombie PID passes kill(pid, 0) and blocks the next stage.
        threading.Thread(target=process.wait, daemon=True).start()
        pid_file.write_text(str(process.pid))
        return {"round_id": round_id, "step": step, "pid": process.pid, "log": str(log.name)}

    @app.get('/api/v1/rsi/osworld')
    @app.get('/api/v1/rsi/osworld/v7')
    def desktop_rsi_status() -> dict:
        from alvarezgui import osworld_rsi as desktop
        state = desktop.status(current_settings.data_dir)
        state['actions'] = desktop.allowed_stages(state)
        return state

    @app.post('/api/v1/rsi/osworld/v7/{stage}')
    def desktop_v7_stage(stage: str, eval_id: str | None = None, base: str | None = None,
                         preview_digest: str | None = None, number: int | None = None,
                         confirm: str | None = None) -> dict:
        import fcntl
        from alvarezgui import osworld_rsi as desktop
        if stage not in {'diagnose', 'review', 'record', 'resume', 'pause', 'preview', 'publish',
                         'train', 'evaluate', 'verdict', 'adopt', 'retain'}:
            raise HTTPException(422, '未知桌面阶段')
        if stage == 'diagnose' and (not eval_id or not base or not re.fullmatch('[a-f0-9]{64}', preview_digest or '')):
            raise HTTPException(422, '请选择同场评测，完成 audit-v2 预览后再建轮')
        if stage in {'review', 'publish', 'train', 'evaluate', 'verdict', 'adopt', 'retain'} and confirm != stage:
            raise HTTPException(422, '请单独确认本次操作')
        data = current_settings.data_dir.resolve()
        work = desktop.work(data)
        work.mkdir(mode=0o700, parents=True, exist_ok=True)
        def check(state):
            if number != state['number'] and not (number is None and state['number'] == 1):
                raise HTTPException(409, '轮次已变化，请刷新')
            allowed = desktop.allowed_stages(state)
            if stage not in allowed and not (stage == 'pause' and 'record' in allowed):
                raise HTTPException(409, '当前轮次或执行状态不允许该操作')
        with (work/'lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                state = desktop.status(data, holding_lock=True)
            except BlockingIOError:
                if stage != 'pause':
                    raise HTTPException(409, 'V7 阶段正在运行') from None
                state = desktop.status(data)
            check(state)
            if stage == 'pause':
                _, _, active = desktop.campaign(work)
                (active/'STOP').touch()
                return {'paused': True}
            cmd = [sys.executable, str(REPO_DIR/'scripts/osworld_rsi.py'), stage]
            if stage == 'diagnose':
                if base != state['base']:
                    raise HTTPException(422, '请选择当前桌面基座')
                cmd.extend(['--eval-id=' + eval_id, '--base=' + base, '--preview-digest=' + preview_digest])
            desktop.save(work/'stage.json', stage)
            # Inherit the locked descriptor so validation and launch cannot race.
            with (work/'controller.log').open('a') as log:
                process = subprocess.Popen(cmd, cwd=REPO_DIR, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True, pass_fds=(lock.fileno(),), env={**os.environ,
                        'ALVAREZ_DATA_DIR': str(data), 'ALVAREZ_V7_DESKTOP_LOCK_FD': str(lock.fileno())})
            threading.Thread(target=process.wait, daemon=True).start()
            return {'stage': stage, 'pid': process.pid}

    @app.get('/api/v1/rsi/osworld/diagnosis')
    def desktop_rsi_diagnosis(eval_id: str, version: str, connection: psycopg.Connection = Depends(database)) -> dict:
        from alvarezgui import osworld_rsi as desktop
        _, parent, _ = desktop.campaign(desktop.work(current_settings.data_dir))
        if version != parent['base']:
            raise HTTPException(422, '请选择当前桌面 V7 权重')
        try:
            rows = desktop.source_trials(connection, eval_id, current_settings.osworld_tasks_dir, parent)
            return desktop.preview(rows, eval_id, parent)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    @app.get("/api/v1/rsi/champion")
    def rsi_champion(connection: psycopg.Connection = Depends(database)) -> dict:
        return RsiStore(connection).champion()

    @app.get("/api/v1/rsi/rounds")
    def list_rsi_rounds(connection: psycopg.Connection = Depends(database)) -> list[dict]:
        with connection.transaction():
            return RsiStore(connection).list()

    def require_rsi_models(connection: psycopg.Connection, *versions: str) -> None:
        try:
            RegistryStore(connection).require_full_weights(list(versions))
        except VersionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None

    @app.get('/api/v1/rsi/strategies')
    def rsi_strategies(connection: psycopg.Connection = Depends(database)) -> dict:
        return rsi_strategy.catalog(connection)

    @app.post('/api/v1/rsi/strategies', status_code=201)
    def save_rsi_strategy(request: rsi_strategy.SaveStrategy, connection: psycopg.Connection = Depends(database)) -> dict:
        try:
            return rsi_strategy.save(connection, request)
        except VersionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    def check_rsi_source(connection, request):
        require_rsi_models(connection, request.base_version)
        evaluation = connection.execute(
            "SELECT model_versions, step_budget, trials_per_task, temperature, seeds FROM evaluations WHERE eval_id = %s", (request.prev_eval_id,)).fetchone()
        if evaluation is None:
            raise HTTPException(status_code=404, detail="evaluation not found")
        if request.base_version not in evaluation["model_versions"]:
            raise HTTPException(status_code=422, detail="base model is not part of that evaluation")
        if (evaluation["step_budget"] != "official" or evaluation["temperature"] != 0 or
                evaluation["trials_per_task"] != GATE3["eval_trials"] or
                evaluation["seeds"] != list(range(GATE3["eval_trials"]))):
            raise HTTPException(status_code=422, detail="诊断需要官方预算、温度 0 的四次验收评测")
        if ConsoleStore(connection).evaluation_task_ids(request.prev_eval_id):
            raise HTTPException(status_code=409, detail="evaluation is still running")

    @app.post('/api/v1/rsi/strategies/preview')
    def preview_rsi_strategy(request: rsi_strategy.StrategyPreview,
                             connection: psycopg.Connection = Depends(database)) -> dict:
        try:
            with connection.transaction():
                check_rsi_source(connection, request)
                return rsi_strategy.preview(connection, request)
        except VersionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        except OSError:
            raise HTTPException(status_code=409, detail='无法读取底座或回放文件，请检查 CFS') from None

    @app.post("/api/v1/rsi/rounds", status_code=201)
    def create_rsi_round(request: RsiRoundRequest, connection: psycopg.Connection = Depends(database)) -> dict:
        with connection.transaction():
            check_rsi_source(connection, request)
            if request.strategy_version is not None:
                if not request.preview_digest or request.recipe or 'same_state' in request.model_fields_set:
                    raise HTTPException(status_code=422, detail='请先预览策略；配方与同状态设置由策略版本指定')
            elif request.preview_digest:
                raise HTTPException(status_code=422, detail='缺少策略版本')
            try:
                row = RsiStore(connection).create(request.base_version, request.prev_eval_id,
                                                  same_state=request.same_state, recipe=request.recipe,
                                                  strategy_version=request.strategy_version, digest=request.preview_digest)
            except VersionNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from None
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from None
            except OSError:
                raise HTTPException(status_code=409, detail='无法读取底座或回放文件，请检查 CFS') from None
        # Policy: diagnose before recording. The gaps are written from the base model's failing screenshots by a
        # model in the background; the operator reviews and edits them in the console before starting to record.
        if request.auto_diagnose:
            spawn_rsi_step(row["round_id"], "diagnose")
        return row

    @app.get("/api/v1/rsi/rounds/{round_id}")
    def get_rsi_round(round_id: str, connection: psycopg.Connection = Depends(database)) -> dict:
        with connection.transaction():
            row = RsiStore(connection).get(round_id)
            if row and row["status"] == "EVALUATING" and row["eval_id"]:
                # The round stays EVALUATING until the operator rules on the finished pair.
                row["evaluation_finished"] = ConsoleStore(connection).evaluation_task_ids(row["eval_id"]) == []
        if row is None:
            raise HTTPException(status_code=404, detail="round not found")
        return row

    @app.put("/api/v1/rsi/rounds/{round_id}/targets")
    def set_rsi_targets(round_id: str, targets: list[dict[str, Any]] = Body(),
                        connection: psycopg.Connection = Depends(database)) -> dict:
        """Operator edit of the recording list before recording starts (drop a task, change seed counts)."""
        clean = []
        for item in targets:
            task, seeds = item.get("task"), item.get("seeds")
            if not isinstance(task, str) or task not in EVAL_NAMES or any(t["task"] == task for t in clean):
                raise HTTPException(status_code=422, detail=f"bad or duplicate task {task!r}")
            if not isinstance(seeds, int) or not RECORD["min_variants"] <= seeds <= 6:
                raise HTTPException(status_code=422, detail=f"seeds for {task} must be 2..6")
            gap = item.get("gap", "")
            if not isinstance(gap, str) or len(gap) > 500:
                raise HTTPException(status_code=422, detail=f"gap for {task} must be text up to 500 chars")
            if not isinstance(item.get("recovery", False), bool):
                raise HTTPException(status_code=422, detail="recovery must be boolean")
            skill = item.get("recovery_skill", "")
            count = item.get("recovery_count", int(item.get("recovery", False)))
            if type(count) is not int or not 0 <= count <= min(2, seeds - 1):
                raise HTTPException(status_code=422, detail=f"{task} 恢复条数必须为 0–2，至少保留一条 clean")
            if not isinstance(skill, str) or len(skill) > 300 or (count and len(skill.strip()) < 6):
                raise HTTPException(status_code=422, detail=f"{task} 请填写恢复技能、可见症状和纠正方法（6–300 字符）")
            clean.append({"task": task, "seeds": seeds, "gap": gap.strip(), "recovery": bool(count),
                          "recovery_skill": skill.strip() if count else "", "recovery_count": count,
                          "clean_count": seeds - count})
        with connection.transaction():
            row = RsiStore(connection).get(round_id, lock=True)
            if row is None:
                raise HTTPException(status_code=404, detail="round not found")
            if row["status"] != "DIAGNOSED":
                raise HTTPException(status_code=409, detail="targets are fixed once recording starts")
            if not {t["task"] for t in clean} <= {t["task"] for t in row["targets"]}:
                raise HTTPException(status_code=422, detail="只允许修改已诊断的靶题")
            if row['diagnosis'].get('output_format') == nt.ANDROID and any(t['recovery_count'] for t in clean):
                raise HTTPException(422, 'V7 仅允许自然恢复，不能设置人为错误配额')
            existing = {t["task"]: t for t in row["targets"]}
            for target in clean:
                original = existing[target["task"]]
                if target["recovery_skill"] != original.get("recovery_skill", ""):
                    for key in ("rules", "rules_for", "rules_by"):
                        original.pop(key, None)
                if target["gap"] != original.get("gap", ""):
                    for key in ("evidence", "gap_from", "rules", "rules_for", "rules_by", "skills"):
                        original.pop(key, None)
                    original["gap_by"] = "人工" if target["gap"] else None
                original.update(target, quota_manual=True)
                original.pop('quota_source', None)
            return RsiStore(connection).update(round_id, targets=[existing[t["task"]] for t in clean])

    @app.post("/api/v1/rsi/rounds/{round_id}/start")
    def start_rsi_round(round_id: str, step: str = Query(pattern="^(diagnose|record|build|train|follow)$"),
                        student: Literal["auto", "online"] | None = None,
                        connection: psycopg.Connection = Depends(database)) -> dict:
        """Run the round's next stage on this host; the script reports progress back through RsiStore."""
        with connection.transaction():
            store = RsiStore(connection)
            row = store.get(round_id)
            if row is None:
                raise HTTPException(status_code=404, detail="round not found")
            require_rsi_models(connection, row["base_version"])
        allowed = {"diagnose": {"DIAGNOSED"}, "record": {"DIAGNOSED", "PAUSED"},
                   "build": {"RECORDED", "REVIEWED"}, "train": {"BUILT"}, "follow": {"SUBMITTED", "FAILED"}}
        if bool(row["run_id"]) != (step == "follow"):
            raise HTTPException(status_code=409, detail="training run does not match requested step")
        if row["status"] not in allowed[step] and not (row["status"] == "FAILED" and not row["run_id"]):
            raise HTTPException(status_code=409, detail=f"cannot {step} from {row['status']}")
        if step in ("build", "train") and outdated_champion(row, store.champion()["version"]):
            raise HTTPException(status_code=409, detail="当前最佳底座已变更，请重新建轮")
        if step == "train" and not row["dataset_version"]:
            raise HTTPException(status_code=409, detail="build a dataset first")
        if step == "record" and not row["targets"]:
            raise HTTPException(status_code=409, detail="没有靶题")
        # RSI recording: diagnose before recording. Every target needs the specific skill or
        # recovery the base model is missing, written after looking at its failing frames; a success rate is not one.
        missing = [t["task"] for t in row["targets"] if not (t.get("gap") or "").strip()]
        if step == "record" and missing:
            raise HTTPException(status_code=409, detail={
                "code": "GAP_MISSING", "message": "先逐帧看失败轨迹，给每道靶题写明缺的技能再录制", "tasks": missing})
        same_state = step == "record" and row["diagnosis"].get("same_state")
        if student and not same_state:
            raise HTTPException(status_code=422, detail="只有同状态录制可指定学生部署方式")
        if same_state and not student and row["diagnosis"].get("stage_versions", {}).get("record", 0) >= 12:
            raise HTTPException(status_code=409, detail="请确认向教师发送学生提议与历史，并选择 online 或 auto 部署")
        if step == "record":
            try:
                validate_recording(connection, row, auto_student=student == 'auto')
            except ValueError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from None
        if step == "record" and row["status"] == "PAUSED":
            (rsi_dir(round_id) / "recording/PAUSE").unlink(missing_ok=True)
        return spawn_rsi_step(round_id, step, student)

    def rsi_dir(round_id: str) -> Path:
        if not re.fullmatch(r"rsi_[0-9a-f]{16}", round_id):  # it becomes a path below data_dir
            raise HTTPException(status_code=404, detail="round not found")
        return current_settings.data_dir / "rsi" / round_id

    def rsi_trajectory(round_id: str, episode_id: str) -> Path:
        """Match rsi_round.py: a later teacher directory wins a shared seed."""
        task, _, seed = episode_id.rpartition(":")
        if not re.fullmatch(NAME_PATTERN, task) or not seed.isdigit():
            raise HTTPException(status_code=422, detail="bad episode id")
        root = (rsi_dir(round_id) / "recording").resolve()
        paths = sorted(root.glob(f"*/{task}-{seed}/trajectory.jsonl"))
        if not paths or not paths[-1].resolve().is_relative_to(root):
            raise HTTPException(status_code=404, detail="episode not recorded")
        return paths[-1]

    def rsi_episode_rows(round_id: str, episode_id: str) -> list[dict]:
        path = rsi_trajectory(round_id, episode_id)
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        return sorted((r for r in rows if r["episode_id"] == episode_id), key=lambda r: r["step_id"])

    @app.get("/api/v1/rsi/rounds/{round_id}/episodes/{episode_id}")
    def rsi_episode(round_id: str, episode_id: str, connection: psycopg.Connection = Depends(database)) -> list[dict]:
        rows = rsi_episode_rows(round_id, episode_id)
        with connection.transaction():
            rnd = RsiStore(connection).get(round_id)
        progress = ((rnd or {}).get('diagnosis') or {}).get('visual_progress') or {}
        key = progress.get('episodes', {}).get(episode_id, {}).get('evidence_sha256')
        evidence = episode_evidence(rsi_dir(round_id), rows, key) if key else {}
        steps = [{"step_id": r["step_id"], "thought": r.get("thought", ""), "mistake": bool(r.get("mistake")),
                  **({'memory': r['memory'], 'memory_update': r.get('memory_update', {})} if 'memory' in r else {}),
                  **({'visual_review': evidence[r['step_id']]} if r['step_id'] in evidence else {}),
                  "actor": (r.get("intervention") or {}).get("actor", "teacher"),
                  "evidence": (r.get("intervention") or {}).get("evidence"),
                  "error_type": (r.get("intervention") or {}).get("error_type"),
                  "proposal": (r.get("intervention") or {}).get("proposal") if (r.get("intervention") or {}).get("actor") == "correction" else None,
                  "action": r["conversations"][-1]["content"] if isinstance(r.get("conversations"), list) else None}
                 for r in rows]
        # Retain the steps-array contract without repeating a long recipe at every step.
        if steps:
            try:
                steps[0]["instruction"] = review_goal(rows[0])
            except ValueError:
                steps[0]["instruction"] = None
        return steps

    @app.get("/api/v1/rsi/rounds/{round_id}/episodes/{episode_id}/frames/{step_id}")
    def rsi_frame(round_id: str, episode_id: str, step_id: int) -> FileResponse:
        row = next((r for r in rsi_episode_rows(round_id, episode_id) if r["step_id"] == step_id), None)
        root = (rsi_dir(round_id) / "recording").resolve()
        image = Path(row["image"]).resolve() if row else None
        if image is None or not image.is_relative_to(root) or not image.is_file():
            raise HTTPException(status_code=404, detail="frame not found")
        return FileResponse(image, media_type="image/png")

    @app.post("/api/v1/rsi/rounds/{round_id}/verdict")
    def rsi_verdict(round_id: str, infra_checked: bool = False,
                    connection: psycopg.Connection = Depends(database)) -> dict:
        """Rule on the round's paired evaluation; PROMOTED moves the next round's base, otherwise it stays."""
        with connection.transaction():
            store = RsiStore(connection)
            row = store.get(round_id, lock=True)
            if row is None:
                raise HTTPException(status_code=404, detail="round not found")
            if row["status"] != "EVALUATING" or not (row["eval_id"] and row["model_version"]):
                raise HTTPException(status_code=409, detail="round has no pending paired evaluation")
            if ConsoleStore(connection).evaluation_task_ids(row["eval_id"]):
                raise HTTPException(status_code=409, detail="evaluation is still running")
            if infra_checked and not (row["diagnosis"].get("invalid_evaluations") and
                                      (row["decision"] or {}).get("infra_warning")):
                raise HTTPException(status_code=409, detail="需先排查环境并重跑评测")
            require_rsi_models(connection, row["base_version"], row["model_version"])
            try:
                check_round_contract(connection, row, paired=True)
            except ValueError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from None
            decision = store.verdict(row["eval_id"], row["base_version"], row["model_version"],
                                     [t["task"] for t in row["targets"]], infra_checked=infra_checked,
                                     gate_version=(row["diagnosis"].get("stage_versions") or {}).get("gate3", 9),
                                     reference=row["diagnosis"].get("reference_version"))
            decision["infra_checked"] = infra_checked
            if decision["invalid"]:
                # Return normally so both the decision and the reason survive transaction commit.
                return store.update(round_id, decision=decision, note="评测无效，排查环境后重跑成对评测")
            champion = store.champion(lock=True)
            parent = row["diagnosis"].get("champion", champion)
            if row["base_version"] != champion["version"] or parent["version"] != row["base_version"]:
                decision.update(promote=False, old_recheck=False)
                decision["reasons"].append("实验轮或当前最佳底座已变更，不替换底座")
            apply_old_recheck(decision, row["diagnosis"].get("old_recheck"))
            if decision["old_recheck"]:
                return store.update(round_id, decision=decision, note="旧题保护：需手动同场复验一次，或取消本轮")
            return store.update(round_id, decision=decision, note=None,
                                status="PROMOTED" if decision["promote"] else "ROLLED_BACK")

    @app.post("/api/v1/rsi/rounds/{round_id}/reevaluate")
    def rsi_reevaluate(round_id: str, connection: psycopg.Connection = Depends(database)) -> dict:
        """Explicit operator action: a fresh pair, never splice trials across requests."""
        with connection.transaction():
            store = RsiStore(connection)
            row = store.get(round_id, lock=True)
            if row is None:
                raise HTTPException(status_code=404, detail="round not found")
            decision = row["decision"] or {}
            if row["status"] != "EVALUATING" or not (decision.get("invalid") or decision.get("old_recheck")):
                raise HTTPException(status_code=409, detail="no pending evaluation retry")
            console = ConsoleStore(connection)
            if console.evaluation_task_ids(row["eval_id"]):
                raise HTTPException(status_code=409, detail="evaluation is still running")
            versions = [row["base_version"], row["model_version"]]
            if reference := row["diagnosis"].get("reference_version"):
                versions.append(reference)
            request = EvaluationRequest(model_versions=versions,
                                        home_open_app_versions=versions if row['diagnosis'].get('eval_home_open_app') else [],
                                        tasks=EVAL_TASKS, trials_per_task=GATE3["eval_trials"], step_budget="official",
                                        temperature=0.0, seed=0, run_id=row["run_id"])
            try:
                result, _ = console.create_evaluation(request, f"{round_id}:rerun:{row['eval_id']}")
            except (VersionNotFoundError, RuntimeBackendRetiredError, IdempotencyConflictError) as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from None
            diagnosis = row["diagnosis"]
            if decision.get("old_recheck"):
                targets = {t["task"] for t in row["targets"]}
                diagnosis["old_recheck"] = {"eval_id": row["eval_id"], "decision": decision,
                                            "old_losses": [m["task"] for m in decision["tasks"]["moves"]
                                                           if m["task"] not in targets and m["delta"] < 0]}
            else:
                diagnosis.setdefault("invalid_evaluations", []).append({"eval_id": row["eval_id"], "decision": decision})
            return store.update(round_id, diagnosis=diagnosis, eval_id=result["eval_id"], decision=None,
                                note="已重新提交完整成对评测")

    @app.post("/api/v1/rsi/rounds/{round_id}/pause")
    def pause_rsi_recording(round_id: str, connection: psycopg.Connection = Depends(database)) -> dict:
        with connection.transaction():
            row = RsiStore(connection).get(round_id, lock=True)
            if not row or row["status"] != "RECORDING":
                raise HTTPException(status_code=409, detail="只能暂停录制中的轮次")
            marker = rsi_dir(round_id) / "recording/PAUSE"
            marker.touch()
            return RsiStore(connection).update(round_id, note="等待当前轨迹完成后暂停")

    @app.post("/api/v1/rsi/rounds/{round_id}/cancel")
    def cancel_rsi_round(round_id: str, connection: psycopg.Connection = Depends(database)) -> dict:
        """Stop a round; the runner script polls the status and exits. Trained models and evaluations stay."""
        with connection.transaction():
            store = RsiStore(connection)
            row = store.get(round_id, lock=True)
            if row is None:
                raise HTTPException(status_code=404, detail="round not found")
            if row["status"] in {"PROMOTED", "ROLLED_BACK", "FAILED", "CANCELED"}:
                raise HTTPException(status_code=409, detail="round already ended")
            return store.update(round_id, status="CANCELED", note="canceled from the console")

    @app.delete("/api/v1/rsi/rounds/{round_id}")
    def delete_rsi_round(round_id: str, connection: psycopg.Connection = Depends(database)) -> dict:
        """Forget a round record; datasets, runs, models and evaluations it made are deleted on their own pages."""
        with connection.transaction():
            store = RsiStore(connection)
            row = store.get(round_id, lock=True)
            if row is None:
                raise HTTPException(status_code=404, detail="round not found")
            if row["status"] in {"DIAGNOSING", "RECORDING", "REVIEWING", "BUILDING", "SUBMITTED"}:
                raise HTTPException(status_code=409, detail="cancel the round before deleting it")
            if row["status"] == "PROMOTED":
                raise HTTPException(status_code=409, detail="保留已晋级底座的来源记录")
            store.delete(round_id)
        return {"round_id": round_id, "deleted": True}

    @app.get("/api/v1/evaluations/{eval_id}")
    def get_evaluation(eval_id: str, connection: psycopg.Connection = Depends(database)) -> dict:
        evaluation = ConsoleStore(connection).get_evaluation(eval_id)
        if evaluation is None:
            raise HTTPException(status_code=404, detail="evaluation not found")
        if (evaluation["status"] == "FINISHED" and len(evaluation["model_versions"]) == 2 and
                evaluation["trials_per_task"] == GATE3["old_task_trials"] and evaluation["step_budget"] == "official"
                and evaluation["temperature"] == 0
                and len(evaluation["task_set"]) in (len(EVAL_TASKS), len(LEGACY_EVAL_IMAGES))
                and all(t["task_type"] == "android_world" for t in evaluation["task_set"])):
            evaluation["daily_regression"] = RsiStore(connection).verdict(eval_id, *evaluation["model_versions"], daily=True)
        return evaluation

    add_device_routes(app, device_lab)

    return app
