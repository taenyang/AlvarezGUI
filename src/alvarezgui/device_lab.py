"""Device lab: an interactive sandbox plus agent loop driven straight from the console.

The platform console normally runs batch episodes through the Redis queue and the consumer.
For hands-on testing that round trip is the wrong shape: the operator wants a live screen,
manual taps and one-command model runs. This module keeps a sandbox in an in-process session
and drives observe/execute directly on the node-local runtime, calling the same model service
and strict policy parser the consumer uses. Sessions die with the process, like every other
runtime handle; acceptable for a lab, and destroy refuses nothing on an already-dead VM.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import io
import json
import re
import shlex
import tempfile
import threading
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Header, HTTPException, Response, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from alvarezgui.action import validate_action
from alvarezgui.artifacts import local_file, remove_local_screenshot
from alvarezgui.config import MAX_SANDBOXES, RuntimeBackend, Settings
from alvarezgui.db import connect
from alvarezgui.model_http import HttpModelService
from alvarezgui.model import (
    InferenceRequest,
    InferenceResponse,
    InvalidActionOutputError,
    ModelService,
    ModelUnavailableError,
    ModelVersionNotFoundError,
)
from alvarezgui.node_agent.android import AndroidRuntime
from alvarezgui.node_agent.android_world_tasks import parse_app_image, runtime_for_task
from alvarezgui.node_agent.factory import runtime_from_settings
from alvarezgui.node_agent.runtime import InvalidStateError, Runtime, RuntimeOperationError
from alvarezgui import working_memory as wm
from alvarezgui.policy_output import MAX_HISTORY, format_for, policy_instruction, retry_hint

# Same path-safe shape the android runtimes require (node_agent/android.py _validate_id).
SANDBOX_ID_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,63}$")
MAX_SESSIONS = 4  # shared by phones and desktops, including boots in progress
AGENT_STEP_INTERVAL = 1.5  # let the UI settle before the next screenshot, as the teacher loop does
UI_SETTLE_SECONDS = 0.8  # short settle so the frame sent back shows the action's result
INVALID_OUTPUT_RETRIES = 2
UNAVAILABLE_WAIT_SECONDS = 10.0  # a preempted serving pod comes back; a missing one does not
PHONE_PACKAGE = "com.alvarezgui.phone"
PHONE_COMPONENT = f"{PHONE_PACKAGE}/{PHONE_PACKAGE}.AgentAccessibilityService"
PHONE_AGENT_APK = Path(__file__).resolve().parents[2] / "android-agent/app/build/outputs/apk/debug/app-debug.apk"
MAX_APK_BYTES = 50 * 1024 * 1024


@dataclass
class DeviceSession:
    sandbox_id: str
    runtime_backend: str
    task_kind: str = "free"  # free: no oracle, no initialize_task (the runtime refuses terminate)
    instruction: str = ""
    app_image: str = ""
    model_version: str | None = None
    temperature: float = 0.0
    max_steps: int = 30
    # idle | running | stopped | error
    status: str = "idle"
    phone_agent_active: bool = False
    done: bool = False
    error: str | None = None
    history: list[dict[str, Any]] = field(default_factory=list)  # executed actions, oldest first
    steps: list[dict[str, Any]] = field(default_factory=list)  # display rows
    image_uri: str | None = None
    screen_hash: str | None = None  # what the console polls to know the frame changed
    screen: tuple[int, int] = (0, 0)
    # PNG the device showed when each manual step ran (None for model steps), for teacher recordings.
    frames: list[bytes | None] = field(default_factory=list)
    saved_to: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    # Never hold lock over model I/O. Dispatch serializes physical actions with stop/restart.
    dispatch: threading.Lock = field(default_factory=threading.Lock)
    cancel: threading.Event = field(default_factory=threading.Event)
    changed: threading.Event = field(default_factory=threading.Event)
    revision: int = 0
    instruction_version: int = 0
    context_start: int = 0
    issuing: str | None = None
    # A blocking HTTP call cannot be revoked. Allow a replacement to start without
    # waiting on one stale request, but cap outstanding model calls per device.
    inference: ThreadPoolExecutor = field(default_factory=lambda: ThreadPoolExecutor(
        max_workers=2, thread_name_prefix="lab-infer"))
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def action_space(self) -> Literal["android", "desktop"]:
        return "desktop" if self.runtime_backend == "osworld" else "android"

    def touch(self) -> None:
        self.revision += 1
        self.updated_at = datetime.now(timezone.utc)

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "sandbox_id": self.sandbox_id,
                "runtime_backend": self.runtime_backend,
                "task_kind": self.task_kind,
                "instruction": self.instruction,
                "instruction_version": self.instruction_version,
                "revision": self.revision,
                "model_version": self.model_version,
                "status": self.status,
                "done": self.done,
                "error": self.error,
                "steps": list(self.steps),
                "has_screen": self.image_uri is not None,
                "screen_hash": self.screen_hash,
                "screen": {"width": self.screen[0], "height": self.screen[1]},
                "max_steps": self.max_steps,
                "phone_agent_active": self.phone_agent_active,
                "step_count": len(self.history),
                "saved_to": self.saved_to,
                "recording_space": self.action_space,
            }


def _data_uri(uri: str) -> str:
    """PNG screenshot as a base64 data URI for the model request (mirrors the consumer helper)."""
    path = local_file(uri)
    if path is None:
        return uri
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


class DeviceLab:
    """In-process registry of interactive sandboxes and their agent loops."""

    def __init__(self, settings: Settings, runtime: Runtime | None, model_service: ModelService | None = None) -> None:
        # None: each request goes to the version's H800 deployment (resource page 上线到 H800).
        self.settings = settings
        self.runtime = runtime
        self._extra_runtimes: dict[str, Runtime] = {}
        self._runtime_lock = threading.Lock()
        self.model_service = model_service
        self._sessions: dict[str, DeviceSession] = {}
        self._starting: set[str] = set()
        self._registry_lock = threading.Lock()

    @property
    def backends(self) -> list[str]:
        if self.runtime is None:
            return []
        if self.settings.runtime_backend == "osworld":
            return ["osworld"]
        if self.settings.runtime_backend == "emulator":
            return ["emulator", "osworld"]
        return ["emulator", "firecracker", "osworld"]

    def _start_extra_runtime(self, backend: str) -> Runtime:
        # Only share read-only templates with other workers. Never take a static
        # slot, a port or a container owned by an evaluation or a recording.
        settings = self.settings
        env = settings.data_dir / f"{backend}.env"
        configured = (settings.emulator_template_dir if backend == "emulator"
                      else settings.osworld_image and settings.osworld_vm_image)
        if not configured and env.is_file():
            settings = Settings(_env_file=(".env", env), postgres_password=settings.postgres_password,
                                minio_root_password=settings.minio_root_password)
        state_dir = self.settings.data_dir / "runs" / "device-lab"
        state_dir.mkdir(parents=True, exist_ok=True)
        owner = f"{self.settings.node_id}-device-lab"
        options = {"runtime_backend": backend, "data_dir": state_dir, "sandbox_capacity": MAX_SESSIONS}
        if backend == "emulator":
            if not (settings.emulator_elastic and settings.emulator_golden_reset and settings.emulator_template_dir):
                raise HTTPException(status_code=409, detail="本机未配置弹性 Emulator 模板，请检查 emulator.env 或选择 Firecracker")
            # No warm reserve: destroying a lab session should release the actual AVD.
            options.update(emulator_min_warm=0, emulator_idle_seconds=0, emulator_slots="",
                           sandbox_capacity=min(MAX_SESSIONS, settings.emulator_max_instances))
            runtime = runtime_from_settings(settings.model_copy(update=options))
            runtime.pool.start(owner)
        else:
            if not settings.osworld_image or not settings.osworld_vm_image:
                raise HTTPException(status_code=409, detail="本机未配置 OSWorld，请检查 ALVAREZ_OSWORLD_IMAGE 和 ALVAREZ_OSWORLD_VM_IMAGE")
            options.update(osworld_port_base=settings.osworld_port_base + 3 * MAX_SANDBOXES)
            runtime = runtime_from_settings(settings.model_copy(update=options))
            runtime.start_worker(owner)
        return runtime

    def require_runtime(self, session: DeviceSession) -> Runtime:
        backend = session.runtime_backend
        if self.runtime is None:
            raise HTTPException(status_code=409, detail="runtime is owned by a worker node")
        if backend == self.settings.runtime_backend:
            return self.runtime
        if backend not in self.backends:
            raise HTTPException(status_code=409, detail=f"本节点没有可用的 {backend} 运行时")
        with self._runtime_lock:
            if backend not in self._extra_runtimes:
                try:
                    self._extra_runtimes[backend] = self._start_extra_runtime(backend)
                except (OSError, ValueError, RuntimeOperationError) as exc:
                    raise HTTPException(status_code=503, detail=f"{backend} 运行时启动失败：{exc}") from exc
            return self._extra_runtimes[backend]

    def close(self) -> None:
        try:
            for sandbox_id in list(self._sessions):
                self.destroy(sandbox_id)
        finally:
            # The native worker pool is owned and closed by server.py, not by the lab.
            emulator = self._extra_runtimes.pop("emulator", None)
            if emulator is not None:
                emulator.pool.close()

    def get(self, sandbox_id: str) -> DeviceSession:
        session = self._sessions.get(sandbox_id)
        if session is None:
            raise HTTPException(status_code=404, detail="device session not found")
        return session

    def list(self) -> list[dict[str, Any]]:
        with self._registry_lock:
            sessions = list(self._sessions.values())
        return [session.snapshot() for session in sessions]

    def create(self, sandbox_id: str, task_type: str, app_image: str, instruction: str,
               runtime_backend: str | None = None) -> DeviceSession:
        sandbox_id = sandbox_id or f"lab-{uuid.uuid4().hex[:8]}"
        if not SANDBOX_ID_PATTERN.match(sandbox_id):
            raise HTTPException(status_code=422, detail="sandbox_id must start with a letter (letters, digits, ., -, _)")
        if task_type == "android_world":
            parsed = parse_app_image(app_image)
            if parsed is None:
                raise HTTPException(status_code=422, detail="无效的 Android World 任务或 seed")
            required = runtime_for_task(parsed[0])
            if runtime_backend and runtime_backend != required:
                raise HTTPException(status_code=422, detail=f"该任务需要 {required}")
            runtime_backend = required
        if (task_type in {"free", "android_launch_smoke", "android_launch_smoke_drawer"}
                and self.settings.runtime_backend != "osworld"):
            runtime_backend = runtime_backend or "emulator"
        backend = runtime_backend or self.settings.runtime_backend
        if task_type == "shopping" and backend == "emulator":
            raise HTTPException(status_code=422, detail="测试商城需要 Firecracker")
        if task_type != "free" and (backend == "osworld") != (task_type == "osworld"):
            raise HTTPException(status_code=422, detail="任务类型与设备不匹配")
        session = DeviceSession(sandbox_id=sandbox_id, runtime_backend=backend, app_image=app_image)
        with self._registry_lock:
            if sandbox_id in self._sessions or sandbox_id in self._starting:
                raise HTTPException(status_code=409, detail="sandbox already has a device session")
            if len(self._sessions) + len(self._starting) >= MAX_SESSIONS:
                raise HTTPException(status_code=409, detail=f"device lab holds at most {MAX_SESSIONS} sandboxes")
            self._starting.add(sandbox_id)
        try:
            self._boot(session, task_type, instruction)
        except BaseException:
            with self._registry_lock:
                self._starting.remove(sandbox_id)
            raise
        with self._registry_lock:
            self._starting.remove(sandbox_id)
            self._sessions[sandbox_id] = session
        return session

    def _boot(self, session: DeviceSession, task_type: str, instruction: str) -> None:
        runtime = self.require_runtime(session)
        sandbox_id = session.sandbox_id
        try:
            if session.runtime_backend == "emulator" and runtime is not self.runtime:
                runtime.create(sandbox_id, interactive=True)
            else:
                runtime.create(sandbox_id)
        except InvalidStateError:
            raise HTTPException(status_code=409, detail="sandbox id is taken on this node") from None
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"failed to start sandbox: {exc}") from exc
        # task_type "free": boot to the launcher with no oracle, so terminate is handled here
        # (the runtime refuses it for an uninitialized task) and anything goes UI-wise.
        if task_type and task_type != "free":
            # android_world goals are decided during setup; pass "" and read the one in effect back,
            # exactly as the teacher script does (a filled expectation fails the runtime's match check).
            expect = "" if task_type == "android_world" else instruction
            try:
                initialized = runtime.initialize_task(sandbox_id, task_type, session.app_image, expect)
            except ValueError as exc:  # UnsupportedAndroidTask and friends are the caller's fault
                self._destroy_quietly(session)
                raise HTTPException(status_code=422, detail=f"cannot start task: {exc}") from None
            except Exception as exc:
                self._destroy_quietly(session)
                raise HTTPException(status_code=503, detail=f"failed to initialize task: {exc}") from None
            effective = initialized.get("instruction") if isinstance(initialized, dict) else None
            session.instruction = str(effective) if effective else instruction
            session.task_kind = str(initialized.get("task_kind") or task_type) if isinstance(initialized, dict) else task_type
        else:
            session.instruction = instruction
        try:
            self.refresh(session)
        except Exception as exc:
            self._destroy_quietly(session)
            raise HTTPException(status_code=503, detail=f"first screenshot failed: {exc}") from None

    def destroy(self, sandbox_id: str) -> None:
        session = self.get(sandbox_id)
        self.stop_agent(sandbox_id)
        session.inference.shutdown(wait=False, cancel_futures=True)
        with self._registry_lock:
            self._sessions.pop(sandbox_id, None)
        self._destroy_quietly(session)
        with session.lock:
            if session.image_uri:
                remove_local_screenshot(self.settings, session.image_uri)

    def _destroy_quietly(self, session: DeviceSession) -> None:
        try:
            self.require_runtime(session).destroy(session.sandbox_id)
        except Exception:
            pass  # a dead sandbox dies with the node; what the operator sees is the session list

    def refresh(self, session: DeviceSession) -> None:
        observation = self.require_runtime(session).observe(session.sandbox_id)
        with session.lock:
            previous, session.image_uri = session.image_uri, observation.get("image_uri")
            session.screen_hash = observation.get("screen_hash")
            width, height = observation.get("screen_width"), observation.get("screen_height")
            if width and height:
                session.screen = (int(width), int(height))
            session.touch()
        # observe() writes one PNG per call; the console only ever shows the latest frame.
        if previous and previous != session.image_uri:
            remove_local_screenshot(self.settings, previous)

    def act(self, session: DeviceSession, action: dict[str, Any], source: str,
            model_output: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute one action on the device and record it (manual tap or agent step).

        The thought rides along in the recorded history (as in the consumer), so thought-action-v1
        checkpoints get the same history lines they were served during training; the runtime never
        sees it. A free session has no oracle, so the runtime rejects terminate; end it here instead.
        """
        if source == "user" and session.phone_agent_active:
            raise HTTPException(status_code=409, detail="APK Agent is running; stop it before manual control")
        thought = action.get("thought") if isinstance(action, dict) else None
        clean = validate_action({key: value for key, value in action.items() if key != "thought"}, session.action_space)
        frame = None
        if source == "user":
            # Fresh frame: the training image must be the screen the action actually ran on.
            self.refresh(session)
            path = local_file(session.image_uri or "")
            frame = path.read_bytes() if path is not None and path.is_file() else None
        if session.task_kind == "free" and clean["type"] in {"terminate", "infeasible"}:
            result = {"done": True, "reward": {"total": 0.0, "progress": 0.0, "success": False,
                                               "invalid_action": False, "safety_penalty": 0.0,
                                               "reward_version": "free-v1",
                                               "termination_requested": True,
                                               "reason": clean.get("reason")}}
        else:
            result = self.require_runtime(session).execute(session.sandbox_id, clean)
        recorded = {**clean, "thought": thought} if isinstance(thought, str) and thought.strip() else clean
        with session.lock:
            if source == "model":
                session.issuing = None
            session.history.append(recorded)
            row: dict[str, Any] = {
                "step": len(session.steps) + 1,
                "action": recorded,
                "done": bool(result.get("done")),
                "source": source,
                "reward": result.get("reward") or {},
            }
            if model_output:
                row.update(model_output)
            session.steps.append(row)
            session.frames.append(frame)
            if result.get("done"):
                session.done = True
            session.touch()
        return result

    def delete_step(self, sandbox_id: str, step: int) -> DeviceSession:
        session = self.get(sandbox_id)
        with session.lock:
            if session.status == "running":
                raise HTTPException(status_code=409, detail="agent loop is running; stop it first")
            if not 1 <= step <= len(session.steps):
                raise HTTPException(status_code=404, detail="device step not found")
            session.steps.pop(step - 1)
            session.frames.pop(step - 1)
            # Invalid model outputs have display rows but no executable action in model history.
            session.history[:] = [row["action"] for row in session.steps if row["action"] is not None]
            for index, row in enumerate(session.steps, 1):
                row["step"] = index
            session.done = bool(session.steps and session.steps[-1]["done"])
            session.saved_to = None
            session.touch()
        return session

    def _recording_root(self, space: str) -> Path:
        # Keep desktop actions out of the Android teacher dataset builder's glob.
        return self.settings.data_dir / ("teacher-console-desktop" if space == "desktop" else "teacher-console")

    def save_recording(self, sandbox_id: str, instruction: str = "") -> dict[str, Any]:
        """Save the pre-action screens and the actions of an all-manual demonstration."""
        session = self.get(sandbox_id)
        with session.lock:
            if session.status == "running":
                raise HTTPException(status_code=409, detail="agent loop is running; stop it first")
            if not session.steps:
                raise HTTPException(status_code=409, detail="nothing recorded yet")
            if any(row["source"] != "user" for row in session.steps) or None in session.frames:
                # Model steps as targets would teach the student its own outputs.
                raise HTTPException(status_code=409, detail="recording holds model steps; only all-manual sessions can be saved")
            last = session.steps[-1]
            if last["action"]["type"] != "terminate":
                raise HTTPException(status_code=409, detail="finish the task (terminate) before saving")
            if session.task_kind != "free" and not last["reward"].get("success"):
                raise HTTPException(status_code=409, detail="task oracle did not grade this episode a success")
            steps, frames = list(session.steps), list(session.frames)
            instruction = (instruction.strip() if session.task_kind == "free" else "") or session.instruction
            app_image, screen = session.app_image, session.screen
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        episode = f"console-{sandbox_id}-{stamp}"
        root = self._recording_root(session.action_space)
        root.mkdir(parents=True, exist_ok=True)
        out = root / episode
        rows, history = [], []
        # Publish only after the screenshots and all rows have been written.
        with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
            staging = Path(tmp)
            for index, (step, frame) in enumerate(zip(steps, frames, strict=True)):
                name = f"{index:03d}.png"
                (staging / name).write_bytes(frame)
                action = {key: value for key, value in step["action"].items() if key != "thought"}
                row = {
                    "id": f"{episode}:{index}", "episode_id": episode,
                    "group_id": app_image.split(":")[1] if app_image.count(":") >= 2 else session.task_kind,
                    "step_id": index, "image": str((out / name).resolve()),
                    "reward": step["reward"], "done": step["done"], "app_image": app_image,
                    "thought": step["action"].get("thought", ""), "source": "human-console",
                }
                prompt = instruction
                if session.action_space == "desktop":
                    fmt = "desktop-action-v1"
                    prompt = policy_instruction(instruction, fmt, history)
                    row.update(task_type="osworld", runtime_backend=session.runtime_backend, output_format=fmt,
                               screen=f"{screen[0]}x{screen[1]}", instruction=instruction, history=history,
                               history_steps=MAX_HISTORY)
                    history = (history + [action])[-MAX_HISTORY:]
                row["conversations"] = [{"role": "user", "content": prompt},
                                        {"role": "assistant", "content": json.dumps(action, separators=(",", ":"))}]
                rows.append(row)
            (staging / "trajectory.jsonl").write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
            staging.rename(out)
        with session.lock:
            session.saved_to = str(out)
        return {"path": str(out), "steps": len(rows)}

    def list_recordings(self, space: str = "android") -> list[dict[str, Any]]:
        root = self._recording_root(space)
        paths = sorted(root.glob("*/trajectory.jsonl"), key=lambda path: path.parent.name, reverse=True)
        return [{"episode": path.parent.name,
                 "steps": sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())}
                for path in paths]

    def load_recording(self, episode: str, space: str = "android") -> dict[str, Any]:
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]*", episode):
            raise HTTPException(status_code=404, detail="recording not found")
        path = self._recording_root(space) / episode / "trajectory.jsonl"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="recording not found")
        actions = []
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                content = next(m["content"] for m in row["conversations"] if m["role"] == "assistant")
                actions.append(validate_action(json.loads(content), space))
        except (ValueError, TypeError, KeyError, StopIteration) as exc:
            raise HTTPException(status_code=422, detail="轨迹格式错误或动作与设备不兼容") from exc
        return {"episode": episode, "actions": actions}

    def start_agent(self, sandbox_id: str, model_version: str, instruction: str,
                    max_steps: int, temperature: float) -> DeviceSession:
        session = self.get(sandbox_id)
        with session.dispatch, session.lock:
            if session.status == "running":
                raise HTTPException(status_code=409, detail="agent loop is already running")
            if session.phone_agent_active:
                raise HTTPException(status_code=409, detail="APK Agent is running; stop it first")
            if instruction.strip():
                session.instruction = instruction.strip()
            elif not session.instruction:
                raise HTTPException(status_code=422, detail="instruction is required")
            session.model_version = model_version
            session.temperature = temperature
            session.max_steps = max_steps
            session.done = False
            session.error = None
            session.history.clear()
            session.steps.clear()
            session.frames.clear()
            session.saved_to = None
            session.context_start = 0
            session.instruction_version += 1
            session.cancel = cancel = threading.Event()
            session.changed = threading.Event()
            session.status = "running"
            session.touch()
        threading.Thread(target=self._agent_loop, args=(session, cancel),
                         name=f"device-lab-{sandbox_id}", daemon=True).start()
        return session

    def update_instruction(self, sandbox_id: str, text: str, mode: str, version: int) -> DeviceSession:
        session = self.get(sandbox_id)
        text = text.strip()
        if not text:
            raise HTTPException(status_code=422, detail="请输入指令")
        with session.lock:
            if (session.status != "running" or session.phone_agent_active or session.cancel.is_set()
                    or session.done or session.issuing in {"terminate", "infeasible"}
                    or len(session.steps) + int(session.issuing is not None) >= session.max_steps):
                raise HTTPException(status_code=409, detail="当前没有可继续接收指令的 Console 模型")
            if version != session.instruction_version:
                raise HTTPException(status_code=409, detail="指令已更新，请核对当前目标后重新发送")
            instruction = text if mode == "replace" else f"{session.instruction}\n{text}"
            if len(instruction) > 4000:
                raise HTTPException(status_code=422, detail="合并后的指令超过 4000 字，请缩短或更换目标")
            if mode == "replace":
                # Preserve the execution log and budget, but not the previous goal's working memory.
                session.context_start = len(session.steps) + int(session.issuing is not None)
            session.instruction = instruction
            session.instruction_version += 1
            session.changed.set()
            session.changed = threading.Event()
            session.touch()
        return session

    def _phone_base_url(self, session: DeviceSession) -> str:
        if session.runtime_backend != "firecracker":
            raise HTTPException(status_code=409, detail="APK Agent currently supports firecracker Device Lab")
        if session.runtime_backend == "firecracker" and not self.require_runtime(session).config.network_enabled:
            raise HTTPException(status_code=409, detail="APK Agent requires sandbox networking")
        host = self.require_runtime(session).phone_agent_host(session.sandbox_id)
        return f"http://{host}:{self.settings.console_port}"

    def _require_online_model(self, version: str) -> None:
        if self.model_service is not None:
            return  # Explicit test injection uses the same in-process service as /phone/infer.
        with connect(self.settings) as connection:
            online = connection.execute(
                "SELECT 1 FROM model_deployments WHERE model_version = %s AND rsi_owner IS NULL AND endpoint IS NOT NULL",
                (version,),
            ).fetchone()
        if online is None:
            raise HTTPException(status_code=503, detail="model is not online on H800")

    def start_phone_agent(self, sandbox_id: str, model_version: str,
                          instruction: str, max_steps: int) -> DeviceSession:
        session = self.get(sandbox_id)
        if session.runtime_backend != "firecracker":
            raise HTTPException(status_code=409, detail="APK Agent currently supports firecracker Device Lab")
        runtime = self.require_runtime(session)
        if not isinstance(runtime, AndroidRuntime):
            raise HTTPException(status_code=409, detail="APK Agent requires an Android runtime")
        with session.lock:
            if session.status == "running":
                raise HTTPException(status_code=409, detail="console agent loop is running; stop it first")
            if session.phone_agent_active:
                raise HTTPException(status_code=409, detail="APK Agent is already running")
            if instruction.strip():
                session.instruction = instruction.strip()
            elif not session.instruction:
                raise HTTPException(status_code=422, detail="instruction is required")
            instruction = session.instruction
        token = self.settings.phone_api_token
        if token is None:
            raise HTTPException(status_code=503, detail="phone API token is not configured")
        self._require_online_model(model_version)
        if not PHONE_AGENT_APK.is_file():
            raise HTTPException(status_code=503, detail="build android-agent debug APK first")
        payload = PHONE_AGENT_APK.read_bytes()
        if len(payload) > 20 * 1024 * 1024:
            raise HTTPException(status_code=503, detail="phone Agent APK exceeds 20 MiB")
        base_url = self._phone_base_url(session)
        try:
            runtime.install_apk(sandbox_id, payload, package_name=PHONE_PACKAGE)
            try:
                runtime.shell(sandbox_id, "appops", "set", PHONE_PACKAGE, "ACCESS_RESTRICTED_SETTINGS", "allow")
            except RuntimeOperationError:
                pass  # Android 11/12 do not have Android 13's restricted-settings appop.
            current = runtime.shell(
                sandbox_id, "settings", "get", "secure", "enabled_accessibility_services"
            ).decode().strip()
            services = PHONE_COMPONENT if current in {"", "null"} else current + ":" + PHONE_COMPONENT
            runtime.shell(sandbox_id, "settings", "put", "secure", "enabled_accessibility_services", services)
            runtime.shell(sandbox_id, "settings", "put", "secure", "accessibility_enabled", "1")
            quote = lambda value: shlex.quote(str(value))
            runtime.shell(
                sandbox_id, "am", "start", "-W", "-n", f"{PHONE_PACKAGE}/.MainActivity",
                "--ez", "phone_provisioned", "true",
                "--ez", "phone_start", "true",
                "--es", "phone_base_url", quote(base_url),
                "--es", "phone_action_url", quote(
                    f"{base_url}/api/v1/devices/{sandbox_id}/phone-agent/action"
                ),
                "--es", "phone_token", quote(token.get_secret_value()),
                "--es", "phone_model", quote(model_version),
                "--es", "phone_instruction", quote(instruction),
                "--ei", "phone_max_steps", str(max_steps),
                timeout=30,
            )
        except RuntimeOperationError as exc:
            raise HTTPException(status_code=503, detail=f"phone Agent provisioning failed: {exc}") from None
        with session.lock:
            session.model_version = model_version
            session.max_steps = max_steps
            session.phone_agent_active = True
            session.error = None
            session.touch()
        return session

    def install_device_apk(self, sandbox_id: str, filename: str, payload: bytes) -> dict[str, Any]:
        session = self.get(sandbox_id)
        if session.status == "running" or session.phone_agent_active:
            raise HTTPException(status_code=409, detail="stop the active agent before installing an APK")
        if not filename or len(filename) > 255 or not filename.lower().endswith(".apk"):
            raise HTTPException(status_code=422, detail="choose an .apk file")
        if not payload:
            raise HTTPException(status_code=422, detail="APK file is empty")
        try:
            with zipfile.ZipFile(io.BytesIO(payload)) as package:
                if "AndroidManifest.xml" not in package.namelist():
                    raise HTTPException(status_code=422, detail="APK has no AndroidManifest.xml")
        except zipfile.BadZipFile:
            raise HTTPException(status_code=422, detail="file is not a valid APK/ZIP package") from None
        runtime = self.require_runtime(session)
        if not isinstance(runtime, AndroidRuntime):
            raise HTTPException(status_code=409, detail="APK installation requires an Android runtime")
        try:
            runtime.install_apk(sandbox_id, payload)
        except RuntimeOperationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from None
        return {
            "sandbox_id": sandbox_id,
            "filename": filename,
            "installed": True,
            "size_bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }

    def execute_phone_action(self, sandbox_id: str, action: dict[str, Any]) -> dict[str, Any]:
        """Redroid cannot inject accessibility gestures; APK actions use the existing ADB runtime."""
        session = self.get(sandbox_id)
        if not session.phone_agent_active:
            raise HTTPException(status_code=409, detail="APK Agent is not running")
        clean = validate_action({key: value for key, value in action.items() if key != "thought"})
        if clean["type"] == "terminate":
            return {"done": True, "reward": {"total": 0.0, "success": False}}
        try:
            return self.require_runtime(session).execute(sandbox_id, clean)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeOperationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    def stop_phone_agent(self, sandbox_id: str) -> DeviceSession:
        session = self.get(sandbox_id)
        if session.phone_agent_active:
            try:
                self.require_runtime(session).shell(
                    sandbox_id, "am", "start", "-W", "-n", f"{PHONE_PACKAGE}/.MainActivity",
                    "--ez", "phone_stop", "true", timeout=30,
                )
            except RuntimeOperationError as exc:
                raise HTTPException(status_code=503, detail=f"could not stop APK Agent: {exc}") from None
            with session.lock:
                session.phone_agent_active = False
                session.touch()
        return session

    def stop_agent(self, sandbox_id: str) -> DeviceSession:
        session = self.get(sandbox_id)
        with session.lock:
            cancel = session.cancel
            cancel.set()
            session.changed.set()
        # A dispatched device action is not reversible. Wait for it, never for model inference.
        with session.dispatch, session.lock:
            if session.cancel is cancel and session.status == "running":
                session.status = "stopped"
                session.touch()
        return session

    def _agent_loop(self, session: DeviceSession, cancel: threading.Event) -> None:
        while not cancel.is_set():
            with session.lock:
                if cancel.is_set():
                    return
                if len(session.history) >= session.max_steps:
                    session.status = "stopped"
                    session.touch()
                    return
                step = len(session.steps) + 1
                changed = session.changed
                version = session.instruction_version
            try:
                with session.dispatch:
                    if cancel.is_set():
                        return
                    self.refresh(session)
                if changed.is_set():
                    continue
                action, model_output = self._policy_step(session, step, changed)
            except Exception as exc:
                with session.lock:
                    if changed.is_set():  # Superseded request, including its errors and retries.
                        continue
                    if isinstance(exc, ModelVersionNotFoundError):
                        session.error = f"模型版本 {exc} 不在模型服务中，请先在资源页把它上线到 H800"
                    elif isinstance(exc, ModelUnavailableError):
                        session.error = f"模型服务不可用（{exc}）；请先在资源页把该版本上线到 H800"
                    else:
                        session.error = str(exc)[:500]
                    session.status = "error"
                    session.touch()
                return
            with session.dispatch:
                with session.lock:
                    if changed.is_set() or cancel.is_set():
                        continue
                    if action is None:
                        session.status = "error"
                        session.error = model_output["invalid"]
                        session.steps.append({"step": step, "action": None, "done": False,
                                              "source": "model", "invalid": True,
                                              "raw_output": model_output.get("raw_output")})
                        session.frames.append(None)
                        session.touch()
                        return
                    # Commit point: later instructions can only affect the next action.
                    session.issuing = action["type"]
                try:
                    result = self.act(session, action, "model", model_output={**model_output, "instruction_version": version})
                except Exception as exc:
                    with session.lock:
                        session.issuing = None
                        session.status = "error"
                        session.error = str(exc)[:500]
                        session.touch()
                    return
            if result.get("done"):
                cancel.wait(UI_SETTLE_SECONDS)
                with session.dispatch:
                    if cancel.is_set():
                        return
                    try:
                        self.refresh(session)
                    except RuntimeOperationError:
                        pass
                    finally:
                        with session.lock:
                            session.status = "stopped"
                            session.touch()
                return
            changed.wait(AGENT_STEP_INTERVAL)

    def _policy_step(self, session: DeviceSession, step: int,
                     changed: threading.Event) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        with session.lock:
            image_uri = session.image_uri
            if not image_uri:
                raise RuntimeOperationError("no screenshot for this sandbox")
            history = session.history[session.context_start:][-MAX_HISTORY:]
            memory = next((s['memory_after'] for s in reversed(session.steps[session.context_start:]) if 'memory_after' in s), {})
            instruction = session.instruction
            model_version = session.model_version or ""
            temperature = session.temperature
        request = InferenceRequest(
            request_id=f"lab-{session.sandbox_id}-{step}-{uuid.uuid4().hex[:8]}",
            model_version=model_version,
            instruction=instruction,
            image_uri=_data_uri(image_uri or ""),
            history=history, memory=memory, action_space=session.action_space,
            temperature=temperature,
            timeout_ms=int(self.settings.model_request_timeout_seconds * 1000),
        )
        for remaining in range(INVALID_OUTPUT_RETRIES, -1, -1):
            try:
                future = session.inference.submit(self._infer, request, changed)
                while not future.done():
                    if changed.is_set():
                        future.cancel()
                        raise InterruptedError("instruction superseded")
                    wait([future], timeout=0.1)
                response = future.result()
            except InvalidActionOutputError as exc:
                if remaining == 0:
                    return None, {"invalid": f"模型输出非法：{str(exc)[:200]}", "raw_output": exc.raw_output}
                output_format = exc.output_format or format_for(session.action_space, thought=False)
                request = request.model_copy(update={"hint": retry_hint(exc.raw_output, output_format)})
                continue
            action = dict(response.action)
            state = {}
            if response.output_format == wm.FORMAT:
                delta = action.pop('memory_update')
                state = dict(memory_update=delta, memory_after=wm.apply(memory, delta))
            # A thought-action-v1 reply carries its reasoning; act() records it on the history (the
            # serving prompt a trained checkpoint expects) but never hands it to the runtime.
            return action, {**state, "raw_output": response.raw_output[:2000],
                            "model_version": response.model_version, "latency_ms": response.latency_ms}
        raise AssertionError("unreachable")

    def _infer(self, request: InferenceRequest, changed: threading.Event) -> InferenceResponse:
        deadline = time.monotonic() + UNAVAILABLE_WAIT_SECONDS
        while not changed.is_set():
            try:
                return (self.model_service or self._deployment(request.model_version)).infer(request)
            except ModelUnavailableError:
                if time.monotonic() >= deadline:
                    raise
                changed.wait(1.0)
        raise InterruptedError("instruction superseded")

    def _deployment(self, version: str) -> ModelService:
        with connect(self.settings) as connection:
            row = connection.execute(
                "SELECT endpoint, token FROM model_deployments WHERE model_version = %s AND rsi_owner IS NULL AND endpoint IS NOT NULL",
                (version,),
            ).fetchone()
        if row is None:
            raise ModelUnavailableError(f"{version} is not online on H800")
        return HttpModelService(row["endpoint"], self.settings.model_request_timeout_seconds, row["token"])


class DeviceCreateRequest(BaseModel):
    # Module level: with PEP 563 annotations, FastAPI only resolves models from module globals.
    sandbox_id: str = Field(default="", max_length=64)
    runtime_backend: RuntimeBackend | None = None
    task_type: str = Field(min_length=1, max_length=64)
    app_image: str = Field(default="", max_length=190)
    instruction: str = Field(default="", max_length=4000)


class DeviceActionRequest(BaseModel):
    action: dict[str, Any]


class DeviceRecordingRequest(BaseModel):
    instruction: str = Field(default="", max_length=4000)


class DeviceInstructionRequest(BaseModel):
    instruction: str = Field(min_length=1, max_length=4000)
    mode: Literal["append", "replace"] = "append"
    version: int = Field(ge=1)


class DeviceAgentRequest(BaseModel):
    model_version: str = Field(min_length=1, max_length=190)
    instruction: str = Field(default="", max_length=4000)
    max_steps: int = Field(default=30, ge=1, le=100)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


def add_device_routes(app: FastAPI, lab: DeviceLab) -> None:
    # Lab sandboxes have no DB row, so server.py's shutdown cleanup cannot see them; without this
    # a platform restart would leave the firecracker processes running (they have no parent-death signal).
    app.router.add_event_handler("shutdown", lab.close)

    @app.get("/api/v1/device-recordings")
    def list_device_recordings() -> list[dict[str, Any]]:
        return lab.list_recordings()

    @app.get("/api/v1/device-recordings/{episode}")
    def load_device_recording(episode: str) -> dict[str, Any]:
        return lab.load_recording(episode)

    @app.get("/api/v1/devices/{sandbox_id}/recordings")
    def session_recordings(sandbox_id: str) -> list[dict[str, Any]]:
        return lab.list_recordings(lab.get(sandbox_id).action_space)

    @app.get("/api/v1/devices/{sandbox_id}/recordings/{episode}")
    def session_recording(sandbox_id: str, episode: str) -> dict[str, Any]:
        return lab.load_recording(episode, lab.get(sandbox_id).action_space)

    @app.get("/api/v1/devices")
    def list_devices() -> list[dict[str, Any]]:
        return lab.list()

    @app.post("/api/v1/devices", status_code=201)
    def create_device(request: DeviceCreateRequest) -> dict[str, Any]:
        return lab.create(request.sandbox_id, request.task_type, request.app_image,
                          request.instruction, request.runtime_backend).snapshot()

    @app.get("/api/v1/devices/{sandbox_id}")
    def get_device(sandbox_id: str) -> dict[str, Any]:
        session = lab.get(sandbox_id)
        if session.phone_agent_active:
            try:
                lab.refresh(session)
            except (RuntimeOperationError, InvalidStateError):
                pass  # Keep the last good frame during transient ADB/screencap failures.
        return session.snapshot()

    @app.post("/api/v1/devices/{sandbox_id}/refresh")
    def refresh_device(sandbox_id: str) -> dict[str, Any]:
        session = lab.get(sandbox_id)
        try:
            lab.refresh(session)
        except (RuntimeOperationError, InvalidStateError) as exc:
            raise HTTPException(status_code=503, detail=f"screenshot failed: {exc}") from None
        return session.snapshot()

    @app.get("/api/v1/devices/{sandbox_id}/screen")
    def device_screen(sandbox_id: str) -> Response:
        session = lab.get(sandbox_id)
        with session.lock:
            uri = session.image_uri
        path = local_file(uri or "")
        if path is None or not path.is_file():
            raise HTTPException(status_code=404, detail="no screenshot yet")
        return Response(content=path.read_bytes(), media_type="image/png",
                        headers={"Cache-Control": "no-store"})

    @app.post("/api/v1/devices/{sandbox_id}/action")
    def device_action(sandbox_id: str, request: DeviceActionRequest) -> dict[str, Any]:
        session = lab.get(sandbox_id)
        with session.lock:
            if session.status == "running":
                raise HTTPException(status_code=409, detail="agent loop is running; stop it first")
        try:
            result = lab.act(session, request.action, "user")
        except ValueError as exc:  # invalid action schema
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except (RuntimeOperationError, InvalidStateError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        # Let the UI settle before grabbing the new frame, so a tap shows its result, not the pre-press state.
        time.sleep(UI_SETTLE_SECONDS)
        try:
            lab.refresh(session)
        except RuntimeOperationError:
            pass  # the action worked; a hiccup on the confirmation screenshot is not the caller's failure
        return {"done": bool(result.get("done")), "reward": result.get("reward") or {},
                "screen_hash": session.screen_hash}

    @app.post("/api/v1/devices/{sandbox_id}/steps/{step}/delete")
    def delete_device_step(sandbox_id: str, step: int) -> dict[str, Any]:
        return lab.delete_step(sandbox_id, step).snapshot()

    @app.post("/api/v1/devices/{sandbox_id}/recording")
    def save_recording(sandbox_id: str, request: DeviceRecordingRequest | None = None) -> dict[str, Any]:
        return lab.save_recording(sandbox_id, request.instruction if request else "")

    @app.post("/api/v1/devices/{sandbox_id}/apk")
    def install_device_apk(sandbox_id: str, file: UploadFile = File(...)) -> dict[str, Any]:
        payload = bytearray()
        try:
            while chunk := file.file.read(1024 * 1024):
                if len(payload) + len(chunk) > MAX_APK_BYTES:
                    raise HTTPException(status_code=413, detail="APK exceeds 50 MiB")
                payload.extend(chunk)
        finally:
            file.file.close()
        return lab.install_device_apk(sandbox_id, file.filename or "", bytes(payload))

    @app.post("/api/v1/devices/{sandbox_id}/phone-agent")
    def start_phone_agent(sandbox_id: str, request: DeviceAgentRequest) -> dict[str, Any]:
        return lab.start_phone_agent(
            sandbox_id, request.model_version, request.instruction, request.max_steps
        ).snapshot()

    @app.post("/api/v1/devices/{sandbox_id}/phone-agent/action")
    def execute_phone_action(
        sandbox_id: str, request: DeviceActionRequest, authorization: str | None = Header(default=None)
    ) -> dict[str, Any]:
        token = lab.settings.phone_api_token
        if token is None:
            raise HTTPException(status_code=503, detail="phone API token is not configured")
        expected = f"Bearer {token.get_secret_value()}"
        if authorization is None or not hmac.compare_digest(authorization, expected):
            raise HTTPException(status_code=401, detail="invalid phone API token")
        return lab.execute_phone_action(sandbox_id, request.action)

    @app.post("/api/v1/devices/{sandbox_id}/phone-agent/stop")
    def stop_phone_agent(sandbox_id: str) -> dict[str, Any]:
        return lab.stop_phone_agent(sandbox_id).snapshot()

    @app.post("/api/v1/devices/{sandbox_id}/agent")
    def start_agent(sandbox_id: str, request: DeviceAgentRequest) -> dict[str, Any]:
        return lab.start_agent(sandbox_id, request.model_version, request.instruction,
                               request.max_steps, request.temperature).snapshot()

    @app.post("/api/v1/devices/{sandbox_id}/agent/instruction")
    def update_instruction(sandbox_id: str, request: DeviceInstructionRequest) -> dict[str, Any]:
        return lab.update_instruction(sandbox_id, request.instruction, request.mode, request.version).snapshot()

    @app.get("/api/v1/devices/{sandbox_id}/agent/events")
    async def agent_events(sandbox_id: str) -> StreamingResponse:
        session = lab.get(sandbox_id)

        async def events():
            # Emit only changes. End the stream when the run ends or the sandbox is destroyed.
            revision = -1
            heartbeat = time.monotonic()
            while lab._sessions.get(sandbox_id) is session:
                if revision != session.revision:
                    state = session.snapshot()
                    revision = state["revision"]
                    yield f"data: {json.dumps(state, ensure_ascii=False)}\n\n"
                    if state["status"] != "running":
                        return
                    heartbeat = time.monotonic()
                elif time.monotonic() - heartbeat >= 10:
                    yield ": keepalive\n\n"
                    heartbeat = time.monotonic()
                await asyncio.sleep(0.15)

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    @app.post("/api/v1/devices/{sandbox_id}/agent/stop")
    def stop_agent(sandbox_id: str) -> dict[str, Any]:
        return lab.stop_agent(sandbox_id).snapshot()

    @app.post("/api/v1/devices/{sandbox_id}/destroy")
    def destroy_device(sandbox_id: str) -> dict[str, Any]:
        lab.destroy(sandbox_id)
        return {"sandbox_id": sandbox_id, "destroyed": True}
