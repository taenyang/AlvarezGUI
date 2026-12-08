"""Device lab: an interactive sandbox plus agent loop driven straight from the console.

The platform console normally runs batch episodes through the Redis queue and the consumer.
For hands-on testing that round trip is the wrong shape: the operator wants a live screen,
manual taps and one-command model runs. This module keeps a sandbox in an in-process session
and drives observe/execute directly on the node-local runtime, calling the same model service
and strict policy parser the consumer uses. Sessions die with the process, like every other
runtime handle; acceptable for a lab, and destroy refuses nothing on an already-dead VM.
"""

from __future__ import annotations

import base64
import json
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from alvarezgui.action import validate_action
from alvarezgui.artifacts import local_file, remove_local_screenshot
from alvarezgui.config import Settings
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
from alvarezgui.node_agent.runtime import InvalidStateError, Runtime, RuntimeOperationError
from alvarezgui.policy_output import MAX_HISTORY, retry_hint

# Same path-safe shape the android runtimes require (node_agent/android.py _validate_id).
SANDBOX_ID_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,63}$")
MAX_SESSIONS = 4  # one microVM is 2 vCPU + 2 GB; the lab must not eat the eval capacity
AGENT_STEP_INTERVAL = 1.5  # let the UI settle before the next screenshot, as the teacher loop does
UI_SETTLE_SECONDS = 0.8  # short settle so the frame sent back shows the action's result
INVALID_OUTPUT_RETRIES = 2
UNAVAILABLE_WAIT_SECONDS = 10.0  # a preempted serving pod comes back; a missing one does not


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
    cancel: threading.Event = field(default_factory=threading.Event)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def touch(self) -> None:
        self.updated_at = datetime.now(timezone.utc)

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "sandbox_id": self.sandbox_id,
                "runtime_backend": self.runtime_backend,
                "task_kind": self.task_kind,
                "instruction": self.instruction,
                "model_version": self.model_version,
                "status": self.status,
                "done": self.done,
                "error": self.error,
                "steps": list(self.steps),
                "has_screen": self.image_uri is not None,
                "screen_hash": self.screen_hash,
                "screen": {"width": self.screen[0], "height": self.screen[1]},
                "max_steps": self.max_steps,
                "step_count": len(self.history),
                "saved_to": self.saved_to,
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
        self.model_service = model_service
        self._sessions: dict[str, DeviceSession] = {}
        self._registry_lock = threading.Lock()

    def require_runtime(self) -> Runtime:
        if self.runtime is None:
            raise HTTPException(status_code=409, detail="runtime is owned by a worker node")
        return self.runtime

    def get(self, sandbox_id: str) -> DeviceSession:
        session = self._sessions.get(sandbox_id)
        if session is None:
            raise HTTPException(status_code=404, detail="device session not found")
        return session

    def list(self) -> list[dict[str, Any]]:
        return [session.snapshot() for session in self._sessions.values()]

    def create(self, sandbox_id: str, task_type: str, app_image: str, instruction: str) -> DeviceSession:
        sandbox_id = sandbox_id or f"lab-{uuid.uuid4().hex[:8]}"
        if not SANDBOX_ID_PATTERN.match(sandbox_id):
            raise HTTPException(status_code=422, detail="sandbox_id must start with a letter (letters, digits, ., -, _)")
        runtime = self.require_runtime()
        with self._registry_lock:
            if sandbox_id in self._sessions:
                raise HTTPException(status_code=409, detail="sandbox already has a device session")
            if len(self._sessions) >= MAX_SESSIONS:
                raise HTTPException(status_code=409, detail=f"device lab holds at most {MAX_SESSIONS} sandboxes")
        session = DeviceSession(sandbox_id=sandbox_id, runtime_backend=self.settings.runtime_backend,
                                app_image=app_image)
        try:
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
                initialized = runtime.initialize_task(sandbox_id, task_type, app_image, expect)
            except ValueError as exc:  # UnsupportedAndroidTask and friends are the caller's fault
                self._destroy_quietly(sandbox_id)
                raise HTTPException(status_code=422, detail=f"cannot start task: {exc}") from None
            except Exception as exc:
                self._destroy_quietly(sandbox_id)
                raise HTTPException(status_code=503, detail=f"failed to initialize task: {exc}") from None
            effective = initialized.get("instruction") if isinstance(initialized, dict) else None
            session.instruction = str(effective) if effective else instruction
            session.task_kind = str(initialized.get("task_kind") or task_type) if isinstance(initialized, dict) else task_type
        else:
            session.instruction = instruction
        try:
            self.refresh(session)
        except Exception as exc:
            self._destroy_quietly(sandbox_id)
            raise HTTPException(status_code=503, detail=f"first screenshot failed: {exc}") from None
        with self._registry_lock:
            # Re-check: the id/capacity test above raced any concurrent create (same-node TOCTOU).
            if sandbox_id in self._sessions:
                reason = "sandbox already has a device session"
            elif len(self._sessions) >= MAX_SESSIONS:
                reason = f"device lab holds at most {MAX_SESSIONS} sandboxes"
            else:
                reason = None
                self._sessions[sandbox_id] = session
        if reason:
            self._destroy_quietly(sandbox_id)
            raise HTTPException(status_code=409, detail=reason)
        return session

    def destroy(self, sandbox_id: str) -> None:
        session = self.get(sandbox_id)
        session.cancel.set()
        deadline = time.monotonic() + 5.0
        while session.status == "running" and time.monotonic() < deadline:
            time.sleep(0.1)
        with self._registry_lock:
            self._sessions.pop(sandbox_id, None)
        self._destroy_quietly(sandbox_id)
        with session.lock:
            if session.image_uri:
                remove_local_screenshot(self.settings, session.image_uri)

    def _destroy_quietly(self, sandbox_id: str) -> None:
        try:
            if self.runtime is not None:
                self.runtime.destroy(sandbox_id)
        except Exception:
            pass  # a dead sandbox dies with the node; what the operator sees is the session list

    def refresh(self, session: DeviceSession) -> None:
        observation = self.require_runtime().observe(session.sandbox_id)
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
        thought = action.get("thought") if isinstance(action, dict) else None
        clean = validate_action({key: value for key, value in action.items() if key != "thought"})
        frame = None
        if source == "user":
            # Fresh frame: the training image must be the screen the action actually ran on.
            self.refresh(session)
            path = local_file(session.image_uri or "")
            frame = path.read_bytes() if path is not None and path.is_file() else None
        if session.task_kind == "free" and clean["type"] == "terminate":
            result = {"done": True, "reward": {"total": 0.0, "progress": 0.0, "success": False,
                                               "invalid_action": False, "safety_penalty": 0.0,
                                               "reward_version": "free-v1",
                                               "termination_requested": True,
                                               "reason": clean.get("reason")}}
        else:
            result = self.require_runtime().execute(session.sandbox_id, clean)
        recorded = {**clean, "thought": thought} if isinstance(thought, str) and thought.strip() else clean
        with session.lock:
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

    def save_recording(self, sandbox_id: str) -> dict[str, Any]:
        """Write the manual steps as a teacher trajectory in teach_android_world.py's layout,
        so scripts/build_teacher_dataset.py turns it into SFT rows unchanged."""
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
            instruction, app_image = session.instruction, session.app_image
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        episode = f"console-{sandbox_id}-{stamp}"
        out = Path(self.settings.data_dir) / "teacher-console" / episode
        out.mkdir(parents=True, exist_ok=False)
        rows = []
        for index, (step, frame) in enumerate(zip(steps, frames)):
            image = out / f"{index:03d}.png"
            image.write_bytes(frame)
            action = {key: value for key, value in step["action"].items() if key != "thought"}
            rows.append({
                "id": f"{episode}:{index}", "episode_id": episode,
                "group_id": app_image.split(":")[1] if app_image.count(":") >= 2 else session.task_kind,
                "step_id": index, "image": str(image.resolve()),
                "conversations": [{"role": "user", "content": instruction},
                                  {"role": "assistant", "content": json.dumps(action, separators=(",", ":"))}],
                "reward": step["reward"], "done": step["done"], "app_image": app_image,
                "thought": step["action"].get("thought", ""), "source": "human-console",
            })
        (out / "trajectory.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        with session.lock:
            session.saved_to = str(out)
        return {"path": str(out), "steps": len(rows)}

    def list_recordings(self) -> list[dict[str, Any]]:
        root = Path(self.settings.data_dir) / "teacher-console"
        paths = sorted(root.glob("*/trajectory.jsonl"), key=lambda path: path.parent.name, reverse=True)
        return [{"episode": path.parent.name,
                 "steps": sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())}
                for path in paths]

    def load_recording(self, episode: str) -> dict[str, Any]:
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]*", episode):
            raise HTTPException(status_code=404, detail="recording not found")
        path = Path(self.settings.data_dir) / "teacher-console" / episode / "trajectory.jsonl"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="recording not found")
        actions = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            content = next(message["content"] for message in row["conversations"] if message["role"] == "assistant")
            actions.append(json.loads(content))
        return {"episode": episode, "actions": actions}

    def start_agent(self, sandbox_id: str, model_version: str, instruction: str,
                    max_steps: int, temperature: float) -> DeviceSession:
        session = self.get(sandbox_id)
        with session.lock:
            if session.status == "running":
                raise HTTPException(status_code=409, detail="agent loop is already running")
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
            session.cancel.clear()
            session.status = "running"
        threading.Thread(target=self._agent_loop, args=(session,),
                         name=f"device-lab-{sandbox_id}", daemon=True).start()
        return session

    def stop_agent(self, sandbox_id: str) -> DeviceSession:
        session = self.get(sandbox_id)
        session.cancel.set()
        with session.lock:
            if session.status == "running":
                session.status = "stopped"
            session.touch()
        return session

    def _agent_loop(self, session: DeviceSession) -> None:
        try:
            while not session.cancel.is_set():
                with session.lock:
                    if len(session.history) >= session.max_steps:
                        session.status = "stopped"
                        return
                    step = len(session.steps) + 1
                self.refresh(session)
                if session.cancel.is_set():
                    return
                action, model_output = self._policy_step(session, step)
                if action is None:  # rejected output even after the hinted retries
                    with session.lock:
                        session.status = "error"
                        session.error = model_output["invalid"]
                        session.steps.append({"step": step, "action": None, "done": False,
                                              "source": "model", "invalid": True,
                                              "raw_output": model_output.get("raw_output")})
                        session.frames.append(None)
                        session.touch()
                    return
                if session.cancel.is_set():
                    return
                result = self.act(session, action, "model", model_output=model_output)
                if result.get("done"):
                    session.cancel.wait(UI_SETTLE_SECONDS)
                    try:  # capture the outcome screen (a graded task finishes on this frame)
                        self.refresh(session)
                    except RuntimeOperationError:
                        pass
                    with session.lock:
                        session.status = "stopped"
                        session.touch()
                    return
                session.cancel.wait(AGENT_STEP_INTERVAL)
        except ModelVersionNotFoundError as exc:
            with session.lock:
                session.status = "error"
                session.error = f"模型版本 {exc} 不在模型服务中，请先在资源页把它上线到 H800"
                session.touch()
        except ModelUnavailableError as exc:
            with session.lock:
                session.status = "error"
                session.error = f"模型服务不可用（{exc}）；请先在资源页把该版本上线到 H800"
                session.touch()
        except Exception as exc:
            with session.lock:
                session.status = "error"
                session.error = str(exc)[:500]
                session.touch()

    def _policy_step(self, session: DeviceSession, step: int) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        with session.lock:
            image_uri = session.image_uri
            if not image_uri:
                raise RuntimeOperationError("no screenshot for this sandbox")
            history = list(session.history[-MAX_HISTORY:])
            instruction = session.instruction
            model_version = session.model_version or ""
            temperature = session.temperature
        request = InferenceRequest(
            request_id=f"lab-{session.sandbox_id}-{step}-{uuid.uuid4().hex[:8]}",
            model_version=model_version,
            instruction=instruction,
            image_uri=_data_uri(image_uri or ""),
            history=history,
            temperature=temperature,
            timeout_ms=int(self.settings.model_request_timeout_seconds * 1000),
        )
        for remaining in range(INVALID_OUTPUT_RETRIES, -1, -1):
            try:
                response = self._infer(request)
            except InvalidActionOutputError as exc:
                if remaining == 0:
                    return None, {"invalid": f"模型输出非法：{str(exc)[:200]}", "raw_output": exc.raw_output}
                request = request.model_copy(update={"hint": retry_hint(exc.raw_output, "action-v1")})
                continue
            action = dict(response.action)
            # A thought-action-v1 reply carries its reasoning; act() records it on the history (the
            # serving prompt a trained checkpoint expects) but never hands it to the runtime.
            return action, {"raw_output": response.raw_output[:2000],
                            "model_version": response.model_version, "latency_ms": response.latency_ms}
        raise AssertionError("unreachable")

    def _infer(self, request: InferenceRequest) -> InferenceResponse:
        deadline = time.monotonic() + UNAVAILABLE_WAIT_SECONDS
        while True:
            try:
                return (self.model_service or self._deployment(request.model_version)).infer(request)
            except ModelUnavailableError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(1.0)

    def _deployment(self, version: str) -> ModelService:
        with connect(self.settings) as connection:
            row = connection.execute(
                "SELECT endpoint, token FROM model_deployments WHERE model_version = %s AND endpoint IS NOT NULL",
                (version,),
            ).fetchone()
        if row is None:
            raise ModelUnavailableError(f"{version} is not online on H800")
        return HttpModelService(row["endpoint"], self.settings.model_request_timeout_seconds, row["token"])


class DeviceCreateRequest(BaseModel):
    # Module level: with PEP 563 annotations, FastAPI only resolves models from module globals.
    sandbox_id: str = Field(default="", max_length=64)
    task_type: str = Field(min_length=1, max_length=64)
    app_image: str = Field(default="", max_length=190)
    instruction: str = Field(default="", max_length=4000)


class DeviceActionRequest(BaseModel):
    action: dict[str, Any]


class DeviceAgentRequest(BaseModel):
    model_version: str = Field(min_length=1, max_length=190)
    instruction: str = Field(default="", max_length=4000)
    max_steps: int = Field(default=30, ge=1, le=100)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


def add_device_routes(app: FastAPI, lab: DeviceLab) -> None:
    # Lab sandboxes have no DB row, so server.py's shutdown cleanup cannot see them; without this
    # a platform restart would leave the firecracker processes running (they have no parent-death signal).
    def destroy_lab_sandboxes() -> None:
        for sandbox_id in list(lab._sessions):
            try:
                lab.destroy(sandbox_id)
            except Exception:
                pass

    app.router.add_event_handler("shutdown", destroy_lab_sandboxes)

    @app.get("/api/v1/device-recordings")
    def list_device_recordings() -> list[dict[str, Any]]:
        return lab.list_recordings()

    @app.get("/api/v1/device-recordings/{episode}")
    def load_device_recording(episode: str) -> dict[str, Any]:
        return lab.load_recording(episode)

    @app.get("/api/v1/devices")
    def list_devices() -> list[dict[str, Any]]:
        return lab.list()

    @app.post("/api/v1/devices", status_code=201)
    def create_device(request: DeviceCreateRequest) -> dict[str, Any]:
        return lab.create(request.sandbox_id, request.task_type, request.app_image,
                          request.instruction).snapshot()

    @app.get("/api/v1/devices/{sandbox_id}")
    def get_device(sandbox_id: str) -> dict[str, Any]:
        return lab.get(sandbox_id).snapshot()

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
    def save_recording(sandbox_id: str) -> dict[str, Any]:
        return lab.save_recording(sandbox_id)

    @app.post("/api/v1/devices/{sandbox_id}/agent")
    def start_agent(sandbox_id: str, request: DeviceAgentRequest) -> dict[str, Any]:
        return lab.start_agent(sandbox_id, request.model_version, request.instruction,
                               request.max_steps, request.temperature).snapshot()

    @app.post("/api/v1/devices/{sandbox_id}/agent/stop")
    def stop_agent(sandbox_id: str) -> dict[str, Any]:
        return lab.stop_agent(sandbox_id).snapshot()

    @app.post("/api/v1/devices/{sandbox_id}/destroy")
    def destroy_device(sandbox_id: str) -> dict[str, Any]:
        lab.destroy(sandbox_id)
        return {"sandbox_id": sandbox_id, "destroyed": True}
