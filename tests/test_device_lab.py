"""Device lab: in-memory sessions need no PostgreSQL, so exercise the routes on a bare app."""

import asyncio
import json
import struct
import tempfile
import threading
import time
import unittest
import zlib
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

from fastapi import FastAPI

from alvarezgui.config import Settings
from alvarezgui.device_lab import DeviceLab, add_device_routes
from alvarezgui.model import InferenceRequest, InferenceResponse
from alvarezgui.node_agent.runtime import InvalidStateError, RuntimeOperationError, Sandbox, SandboxState, Health


def png(width: int = 720, height: int = 1280) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(b"\x00" * (width * 3))) + chunk(b"IEND", b""))


class FakeRuntime:
    """Screenshot-producing runtime with permissive actions; mirrors the Android runtime's shapes."""

    def __init__(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory(prefix="alvarez-lab-test-")
        self.dir = Path(self.tempdir.name)
        self.sandboxes: dict[str, Sandbox] = {}
        self.actions: list[dict[str, Any]] = []
        self.frame = 0
        self.task_kind: str | None = None
        self.reject_terminate = True  # like AndroidRuntime for an uninitialized task

    def create(self, sandbox_id: str) -> Sandbox:
        if sandbox_id in self.sandboxes:
            raise InvalidStateError(f"sandbox already exists: {sandbox_id}")
        sandbox = Sandbox(sandbox_id, SandboxState.READY, None)
        self.sandboxes[sandbox_id] = sandbox
        return sandbox

    def initialize_task(self, sandbox_id: str, task_type: str, app_image: str, instruction: str) -> dict[str, Any]:
        if task_type == "bad":
            raise ValueError(f"no offline Android task oracle for task_type={task_type!r}")
        self.task_kind = task_type
        return {"task_kind": task_type, "instruction": "read-back goal" if task_type == "android_world" else instruction}

    def destroy(self, sandbox_id: str) -> Sandbox:
        return self.sandboxes.pop(sandbox_id)

    def observe(self, sandbox_id: str) -> dict[str, Any]:
        self.frame += 1
        path = self.dir / f"frame-{self.frame}.png"
        path.write_bytes(png())
        return {"sandbox_id": sandbox_id, "image_uri": path.as_uri(), "screen_hash": f"h{self.frame}",
                "screen_width": 720, "screen_height": 1280}

    def execute(self, sandbox_id: str, action: dict[str, Any]) -> dict[str, Any]:
        if action["type"] == "terminate" and self.task_kind is None and self.reject_terminate:
            raise RuntimeOperationError("Android task was not initialized")
        self.actions.append(action)
        done = action["type"] == "terminate"
        return {"done": done, "reward": {"total": 1.0 if done else 0.0, "success": done}}

    def health(self, sandbox_id: str) -> Health:
        return Health(sandbox_id, SandboxState.READY, True)


class ScriptedModel:
    def __init__(self, replies: list[dict[str, Any]]) -> None:
        self.replies = replies
        self.requests: list[InferenceRequest] = []

    def infer(self, request: InferenceRequest) -> InferenceResponse:
        self.requests.append(request)
        raw = json.dumps(self.replies[len(self.requests) - 1], ensure_ascii=False)
        action = dict(self.replies[len(self.requests) - 1])
        return InferenceResponse(request_id=request.request_id, action=action, raw_output=raw,
                                 model_version=request.model_version, latency_ms=1)


def app_for(lab: DeviceLab) -> FastAPI:
    app = FastAPI()
    add_device_routes(app, lab)
    return app


def call(app: FastAPI, method: str, path: str, body: dict | None = None) -> tuple[int, Any]:
    async def run() -> tuple[int, Any]:
        payload = json.dumps(body).encode() if body is not None else b""
        messages: list[dict] = []

        async def receive() -> dict:
            return {"type": "http.request", "body": payload, "more_body": False}

        async def send(message: dict) -> None:
            messages.append(message)

        await app({"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
                   "method": method, "scheme": "http", "path": path, "raw_path": path.encode(),
                   "query_string": b"", "headers": [(b"content-type", b"application/json")],
                   "client": ("test", 1), "server": ("test", 80)}, receive, send)
        raw = b"".join(m.get("body", b"") for m in messages if m["type"] == "http.response.body")
        status = next(m["status"] for m in messages if m["type"] == "http.response.start")
        return status, (json.loads(raw) if raw and b"json" in b"".join(
            v for k, v in next(m["headers"] for m in messages if m["type"] == "http.response.start")
            if k == b"content-type") else raw)

    return asyncio.run(run())


class DeviceLabTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = Settings(postgres_password="postgres", minio_root_password="minio-password", runtime_backend="emulator")
        self.runtime = FakeRuntime()
        self.model = ScriptedModel([
            {"type": "tap", "x": 10, "y": 20},
            {"thought": "type it", "type": "text", "text": "hi"},
            {"type": "terminate", "reason": "done"},
        ])
        self.lab = DeviceLab(self.settings, self.runtime, self.model)

    def tearDown(self) -> None:
        self.runtime.tempdir.cleanup()

    def wait_agent(self, lab: DeviceLab, sandbox_id: str) -> dict[str, Any]:
        for _ in range(200):
            time.sleep(0.05)
            if lab.get(sandbox_id).status != "running":
                break
        return lab.get(sandbox_id).snapshot()

    def test_create_free_session_takes_first_frame(self) -> None:
        session = self.lab.create("labA", "free", "", "do things")
        self.assertEqual(session.task_kind, "free")
        self.assertEqual(session.status, "idle")
        self.assertIsNotNone(session.image_uri)
        self.assertEqual(session.screen, (720, 1280))

    def test_default_phone_uses_isolated_emulator_and_firecracker_is_selectable(self):
        settings = self.settings.model_copy(update={"runtime_backend": "firecracker", "data_dir": self.runtime.dir,
            "emulator_elastic": True, "emulator_golden_reset": True, "emulator_template_dir": self.runtime.dir})
        lab = DeviceLab(settings, self.runtime)
        app = app_for(lab)
        emulator = Mock()
        emulator.observe.side_effect = self.runtime.observe
        with patch("alvarezgui.device_lab.runtime_from_settings", return_value=emulator) as factory:
            for sid, body in [("defaultPhone", {"task_type": "free"}),
                              ("smsPhone", {"task_type": "android_world", "app_image": "android_world:SimpleSmsSend:1"})]:
                status, created = call(app, "POST", "/api/v1/devices", dict(body, sandbox_id=sid))
                self.assertEqual(status, 201, created)
                self.assertEqual(created["runtime_backend"], "emulator")
            factory.assert_called_once()
            config = factory.call_args.args[0]
            self.assertEqual((config.runtime_backend, config.emulator_min_warm, config.emulator_idle_seconds),
                             ("emulator", 0, 0))
            emulator.pool.start.assert_called_once_with(f"{settings.node_id}-device-lab")
            self.assertFalse(self.runtime.sandboxes)
            self.assertEqual(call(app, "POST", "/api/v1/devices/defaultPhone/phone-agent", {"model_version": "m"})[0], 409)
            phone = lab.create("manual", "free", "", "", "firecracker")
            self.assertEqual(phone.runtime_backend, "firecracker")
            self.assertEqual(set(self.runtime.sandboxes), {"manual"})
            lab.close()
            emulator.pool.close.assert_called_once()
            self.assertEqual(emulator.destroy.call_count, 2)
            self.assertFalse(self.runtime.sandboxes)

    def test_missing_emulator_does_not_silently_start_firecracker(self):
        settings = self.settings.model_copy(update={"runtime_backend": "firecracker", "data_dir": self.runtime.dir})
        app = app_for(DeviceLab(settings, self.runtime))
        self.assertEqual(call(app, "POST", "/api/v1/devices", {"task_type": "free"})[0], 409)
        self.assertFalse(self.runtime.sandboxes)

    def test_phone_and_desktop_sessions_route_independently(self) -> None:
        desktop = FakeRuntime()
        self.addCleanup(desktop.tempdir.cleanup)
        app = app_for(self.lab)
        self.lab.create("phone", "free", "", "")
        with patch.object(self.lab, "_start_extra_runtime", return_value=desktop) as start:
            status, created = call(app, "POST", "/api/v1/devices", {
                "sandbox_id": "pc", "runtime_backend": "osworld", "task_type": "free", "instruction": "open a window",
            })
            self.assertEqual(status, 201, created)
            self.assertEqual(created["runtime_backend"], "osworld")
            self.assertEqual(set(desktop.sandboxes), {"pc"})
            self.assertEqual(set(self.runtime.sandboxes), {"phone"})
            self.assertEqual(call(app, "GET", "/api/v1/devices/pc/screen")[0], 200)
            hotkey = {"type": "hotkey", "keys": ["ctrl", "n"]}
            with patch("alvarezgui.device_lab.UI_SETTLE_SECONDS", 0):
                self.assertEqual(call(app, "POST", "/api/v1/devices/pc/action", {"action": hotkey})[0], 200)
            self.assertEqual(desktop.actions, [hotkey])
            self.assertEqual(self.runtime.actions, [])
            self.assertEqual(call(app, "POST", "/api/v1/devices/pc/action", {"action": {"type": "home"}})[0], 422)
            self.assertEqual(call(app, "POST", "/api/v1/devices/phone/action", {"action": hotkey})[0], 422)
            self.model.replies = [{"type": "infeasible"}]
            with patch("alvarezgui.device_lab.UI_SETTLE_SECONDS", 0):
                self.lab.start_agent("pc", "m1", "", 4, 0.0)
                self.assertTrue(self.wait_agent(self.lab, "pc")["done"])
            self.assertEqual(self.model.requests[0].action_space, "desktop")
            self.assertEqual(call(app, "POST", "/api/v1/devices/pc/destroy")[0], 200)
            self.assertFalse(desktop.sandboxes)
            self.assertEqual(set(self.runtime.sandboxes), {"phone"})
            start.assert_called_once()

    def test_desktop_boot_failure_releases_id_without_touching_phone_runtime(self) -> None:
        desktop = FakeRuntime()
        self.addCleanup(desktop.tempdir.cleanup)
        app = app_for(self.lab)
        body = {"sandbox_id": "pc", "runtime_backend": "osworld", "task_type": "android_world"}
        self.assertEqual(call(app, "POST", "/api/v1/devices", body)[0], 422)
        body.update(task_type="osworld", app_image="osworld:os/task")
        with patch.object(self.lab, "_start_extra_runtime", return_value=desktop), \
             patch.object(desktop, "observe", side_effect=RuntimeOperationError("no screen")):
            self.assertEqual(call(app, "POST", "/api/v1/devices", body)[0], 503)
        self.assertEqual(desktop.task_kind, "osworld")
        self.assertFalse(desktop.sandboxes)
        self.assertEqual(self.runtime.frame, 0)
        self.lab.create("pc", "free", "", "")
        self.assertIn("pc", self.runtime.sandboxes)

    def test_native_desktop_worker_uses_its_existing_runtime(self) -> None:
        lab = DeviceLab(self.settings.model_copy(update={"runtime_backend": "osworld"}), self.runtime)
        session = lab.create("native", "free", "", "")
        lab.act(session, {"type": "double_click", "x": 123, "y": 456}, "user")
        self.assertEqual(self.runtime.actions[0]["type"], "double_click")
        lab.destroy("native")

    def test_create_generates_id_when_blank(self) -> None:
        status, created = call(app_for(self.lab), "POST", "/api/v1/devices",
                               {"sandbox_id": "", "task_type": "free"})
        self.assertEqual(status, 201)
        self.assertRegex(created["sandbox_id"], r"^lab-[0-9a-f]{8}$")

    def test_create_validates_id_and_task(self) -> None:
        with self.assertRaises(Exception) as bad:
            self.lab.create("1nope", "free", "", "x")
        self.assertEqual(bad.exception.status_code, 422)
        with self.assertRaises(Exception) as unknown:
            self.lab.create("labB", "bad", "img", "x")
        self.assertEqual(unknown.exception.status_code, 422)
        self.assertEqual(self.lab.list(), [])  # the half-started sandbox left no session behind
        self.assertNotIn("labB", self.runtime.sandboxes)  # and no sandbox leaked

    def test_duplicate_id_conflicts(self) -> None:
        self.lab.create("labC", "free", "", "x")
        with self.assertRaises(Exception) as again:
            self.lab.create("labC", "free", "", "x")
        self.assertEqual(again.exception.status_code, 409)

    def test_android_world_instruction_is_read_back(self) -> None:
        lab = DeviceLab(self.settings.model_copy(update={"runtime_backend": "firecracker"}), self.runtime)
        session = lab.create("labD", "android_world", "android_world:MarkorCreateNote:3", "")
        self.assertEqual(session.instruction, "read-back goal")

    def test_manual_action_records_history(self) -> None:
        self.lab.create("labE", "free", "", "x")
        self.lab.act(self.lab.get("labE"), {"type": "back"}, "user")
        snapshot = self.lab.get("labE").snapshot()
        self.assertEqual(len(snapshot["steps"]), 1)
        self.assertEqual(self.runtime.actions[-1], {"type": "back"})

    def test_delete_step_updates_history_frames_and_done(self) -> None:
        self.lab.create("labDelete", "free", "", "x")
        session = self.lab.get("labDelete")
        for action in ({"type": "back"}, {"type": "home"}, {"type": "terminate", "reason": "done"}):
            self.lab.act(session, action, "user")
        expected_frames = [session.frames[0], session.frames[2]]
        app = app_for(self.lab)
        status, snapshot = call(app, "POST", "/api/v1/devices/labDelete/steps/2/delete")
        self.assertEqual(status, 200)
        self.assertEqual([row["step"] for row in snapshot["steps"]], [1, 2])
        self.assertEqual([row["action"]["type"] for row in snapshot["steps"]], ["back", "terminate"])
        self.assertEqual([action["type"] for action in session.history], ["back", "terminate"])
        self.assertEqual(session.frames, expected_frames)
        self.assertTrue(snapshot["done"])
        status, snapshot = call(app, "POST", "/api/v1/devices/labDelete/steps/2/delete")
        self.assertEqual(status, 200)
        self.assertFalse(snapshot["done"])
        self.assertEqual(call(app, "POST", "/api/v1/devices/labDelete/steps/2/delete")[0], 404)

    def test_free_terminate_ends_without_touching_runtime(self) -> None:
        self.lab.create("labF", "free", "", "x")
        result = self.lab.act(self.lab.get("labF"), {"type": "terminate", "reason": "done"}, "user")
        self.assertTrue(result["done"])
        self.assertEqual(self.runtime.actions, [])  # free mode never sends terminate to the device

    def test_agent_loop_feeds_history_with_thought_to_model(self) -> None:
        self.lab.create("labG", "free", "", "goal text")
        self.lab.start_agent("labG", "m1", "do it", 30, 0.0)
        snapshot = self.wait_agent(self.lab, "labG")
        self.assertEqual(snapshot["status"], "stopped", snapshot["error"])
        self.assertTrue(snapshot["done"])
        self.assertEqual(len(snapshot["steps"]), 3)
        self.assertEqual(self.model.requests[2].history[1]["thought"], "type it")  # thought rides in history
        self.assertEqual(self.model.requests[0].instruction, "do it")
        self.assertTrue(self.model.requests[0].image_uri.startswith("data:image/png;base64,"))
        # the executed text action reached the device without the thought key
        self.assertEqual(self.runtime.actions[1], {"type": "text", "text": "hi"})

    def test_live_instruction_interrupts_inference_and_keeps_single_budget(self):
        for mode in ("append", "replace"):
            with self.subTest(mode=mode), patch("alvarezgui.device_lab.AGENT_STEP_INTERVAL", 0):
                original = ScriptedModel([{"type": "tap", "x": 20, "y": 30}, {"type": "home"}, {"type": "back"}])
                waiting, release = threading.Event(), threading.Event()
                def infer(req):
                    response = original.infer(req)
                    if len(original.requests) == 2:
                        waiting.set()
                        release.wait(5)
                    return response
                self.runtime.actions.clear()
                lab = DeviceLab(self.settings, self.runtime, Mock(infer=infer))
                app = app_for(lab)
                path = "/api/v1/devices/live/agent"
                session = lab.create("live", "free", "", "")
                try:
                    status, first = call(app, "POST", path, {"model_version": "m1", "instruction": "打开设置", "max_steps": 2})
                    self.assertEqual(status, 200)
                    self.assertTrue(waiting.wait(2))
                    body = {"instruction": " 查看蓝牙 ", "mode": mode, "version": first["instruction_version"]}
                    self.assertEqual(call(app, "POST", path + "/instruction", dict(body, instruction="  "))[0], 422)
                    self.assertEqual(call(app, "POST", path + "/instruction", dict(body, version=9))[0], 409)
                    status, updated = call(app, "POST", path + "/instruction", body)
                    self.assertEqual(status, 200, updated)
                    self.assertEqual(updated["instruction_version"], 2)
                    self.assertEqual(updated["max_steps"], 2)
                    # The replacement must finish even before the stale inference returns.
                    result = self.wait_agent(lab, "live")
                    self.assertFalse(release.is_set())
                    self.assertEqual(result["status"], "stopped")
                    self.assertEqual([s["instruction_version"] for s in result["steps"]], [1, 2])
                    self.assertEqual(original.requests[-1].instruction, "打开设置\n查看蓝牙" if mode == "append" else "查看蓝牙")
                    self.assertEqual(original.requests[-1].history, original.replies[:1] if mode == "append" else [])
                    self.assertEqual(call(app, "POST", path + "/instruction", dict(body, version=2))[0], 409)
                finally:
                    release.set()
                    session.inference.shutdown(wait=True)
                    lab.destroy("live")
                self.assertEqual(self.runtime.actions, [original.replies[0], original.replies[2]])

    def test_instruction_during_device_action_and_event_stream(self):
        async def check():
            lab = self.lab
            session = lab.create("stream", "free", "", "")
            start, release = threading.Event(), threading.Event()
            execute = self.runtime.execute
            def block_first(sandbox_id, action):
                start.set()
                release.wait(4)
                return execute(sandbox_id, action)
            self.runtime.execute = block_first
            endpoint = next(r.endpoint for r in app_for(lab).routes if r.path.endswith("/agent/events"))
            self.model.replies = [{"type": "back"}, {"type": "terminate", "reason": "done"}]
            lab.start_agent("stream", "m1", "first", 2, 0)
            try:
                self.assertTrue(start.wait(2))
                stream = await endpoint("stream")
                self.assertEqual(stream.media_type, "text/event-stream")
                events = stream.body_iterator
                first = json.loads((await anext(events)).removeprefix("data: "))
                lab.update_instruction("stream", "second", "replace", first["instruction_version"])
                second = json.loads((await anext(events)).removeprefix("data: "))
                self.assertEqual(second["instruction"], "second")
                self.assertGreater(second["revision"], first["revision"])
                release.set()
                self.assertTrue(self.wait_agent(lab, "stream")["done"])
                end = json.loads((await anext(events)).removeprefix("data: "))
                self.assertEqual(end["status"], "stopped")
                self.assertEqual(self.model.requests[-1].history, [])
                self.assertEqual([s["instruction_version"] for s in end["steps"]], [1, 2])
                with self.assertRaises(StopAsyncIteration):
                    await anext(events)
            finally:
                release.set()
                lab.destroy(session.sandbox_id)
        with patch("alvarezgui.device_lab.UI_SETTLE_SECONDS", 0):
            asyncio.run(check())

    def test_stop_restart_ignores_late_failure_and_rejects_long_append(self):
        entered, release = threading.Event(), threading.Event()
        def infer(req):
            if req.instruction == "old":
                entered.set()
                release.wait(5)
                raise RuntimeOperationError("obsolete")
            return ScriptedModel([{"type": "terminate"}]).infer(req)
        lab = DeviceLab(self.settings, self.runtime, Mock(infer=infer))
        session = lab.create("restart", "free", "", "")
        with patch("alvarezgui.device_lab.UI_SETTLE_SECONDS", 0):
            lab.start_agent("restart", "m", "old", 5, 0)
            try:
                self.assertTrue(entered.wait(2))
                app = app_for(lab)
                status, _ = call(app, "POST", "/api/v1/devices/restart/agent/instruction",
                                 {"instruction": "a" * 4000, "version": 1})
                self.assertEqual(status, 422)
                self.assertEqual(session.instruction, "old")
                lab.stop_agent("restart")
                lab.start_agent("restart", "m", "new", 5, 0)
                self.assertTrue(self.wait_agent(lab, "restart")["done"])
            finally:
                release.set()
                session.inference.shutdown(wait=True)
            self.assertIsNone(session.error)
            self.assertEqual(len(session.steps), 1)
            self.assertEqual(session.steps[0]["instruction_version"], 2)
            lab.destroy("restart")

    def test_manual_recording_saves_teacher_trajectory(self) -> None:
        import importlib.util
        self.settings.data_dir = Path(tempfile.mkdtemp(prefix="alvarez-lab-rec-"))
        app = app_for(self.lab)
        self.lab.settings.runtime_backend = "firecracker"
        self.lab.create("labR", "android_world", "android_world:MarkorCreateNote:3", "")
        self.assertEqual(call(app, "POST", "/api/v1/devices/labR/recording")[0], 409)  # nothing yet
        self.lab.act(self.lab.get("labR"), {"type": "tap", "x": 5, "y": 6}, "user")
        self.assertEqual(call(app, "POST", "/api/v1/devices/labR/recording")[0], 409)  # no terminate
        self.lab.act(self.lab.get("labR"), {"type": "terminate", "reason": "done"}, "user")
        status, saved = call(app, "POST", "/api/v1/devices/labR/recording")
        self.assertEqual(status, 200, saved)
        spec = importlib.util.spec_from_file_location("btd", Path(__file__).parents[1] / "scripts/build_teacher_dataset.py")
        btd = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(btd)
        rows, _, report = btd.build(btd.load(Path(saved["path"]).parent), 8, False)
        self.assertEqual((report["episodes"], len(rows)), (1, 2))
        self.assertEqual(rows[0]["group_id"], "MarkorCreateNote")
        self.assertTrue(Path(rows[0]["image"]).read_bytes().startswith(b"\x89PNG"))

    def test_saved_recording_can_be_listed_and_loaded_from_server(self) -> None:
        self.settings.data_dir = Path(tempfile.mkdtemp(prefix="alvarez-lab-replay-"))
        self.lab.create("labReplay", "free", "", "goal")
        session = self.lab.get("labReplay")
        self.lab.act(session, {"type": "back"}, "user")
        self.lab.act(session, {"type": "terminate", "reason": "done"}, "user")
        saved = self.lab.save_recording("labReplay")
        episode = Path(saved["path"]).name
        app = app_for(self.lab)
        self.assertEqual(call(app, "GET", "/api/v1/device-recordings"),
                         (200, [{"episode": episode, "steps": 2}]))
        status, recording = call(app, "GET", f"/api/v1/device-recordings/{episode}")
        self.assertEqual(status, 200)
        self.assertEqual(recording["actions"],
                         [{"type": "back"}, {"type": "terminate", "reason": "done"}])
        self.assertEqual(call(app, "GET", "/api/v1/device-recordings/missing")[0], 404)

    def test_desktop_recording_saves_frames_and_replays_only_on_desktop(self) -> None:
        from alvarezgui.policy_training import load_dataset, validate_rows

        self.settings.data_dir = self.runtime.dir
        desktop = FakeRuntime()
        self.addCleanup(desktop.tempdir.cleanup)
        app = app_for(self.lab)
        self.lab.create("phone", "free", "", "")
        with patch.object(self.lab, "_start_extra_runtime", return_value=desktop):
            session = self.lab.create("pc", "free", "", "", "osworld")
        self.assertEqual(session.snapshot()["recording_space"], "desktop")
        actions = [{"type": "right_click", "x": 50, "y": 70}, {"type": "hotkey", "keys": ["esc"]},
                   {"type": "scroll", "x": 500, "y": 500, "dy": 3}, {"type": "terminate", "reason": "done"}]
        for action in actions[:-1]:
            self.lab.act(session, action, "user")
        pc = "/api/v1/devices/pc"
        self.assertEqual(call(app, "POST", pc + "/recording")[0], 409)
        self.lab.act(session, actions[-1], "user")
        status, saved = call(app, "POST", pc + "/recording", {"instruction": "操作桌面菜单"})
        self.assertEqual(status, 200, saved)
        folder = Path(saved["path"])
        self.assertEqual(folder.parent.name, "teacher-console-desktop")
        rows = load_dataset(folder / "trajectory.jsonl")
        self.assertEqual(validate_rows(rows, "desktop-action-v1", "sft"), (False, 16))
        self.assertEqual(rows[-1]["history"], actions[:-1])
        self.assertEqual(rows[0]["instruction"], "操作桌面菜单")
        self.assertEqual([Path(row["image"]).read_bytes() for row in rows], [png()] * 4)
        self.assertEqual(call(app, "GET", pc + "/recordings"), (200, [{"episode": folder.name, "steps": 4}]))
        for path in ("/api/v1/device-recordings", "/api/v1/devices/phone/recordings"):
            self.assertEqual(call(app, "GET", path), (200, []))
            self.assertEqual(call(app, "GET", path + "/" + folder.name)[0], 404)
        self.lab.destroy("pc")
        self.lab.create("newpc", "free", "", "", "osworld")
        pc = "/api/v1/devices/newpc"
        status, loaded = call(app, "GET", pc + "/recordings/" + folder.name)
        self.assertEqual(status, 200)
        self.assertEqual(loaded["actions"], actions)
        with patch("alvarezgui.device_lab.UI_SETTLE_SECONDS", 0):
            for action in loaded["actions"]:
                status, result = call(app, "POST", pc + "/action", {"action": action})
                self.assertEqual(status, 200, result)
        self.assertEqual(desktop.actions, actions[:-1] * 2)
        self.assertTrue(result["done"])

    def test_recording_refuses_model_steps(self) -> None:
        self.lab.create("labS", "free", "", "x")
        self.lab.start_agent("labS", "m1", "do it", 30, 0.0)
        self.wait_agent(self.lab, "labS")
        with self.assertRaises(Exception) as refused:
            self.lab.save_recording("labS")
        self.assertEqual(refused.exception.status_code, 409)

    def test_agent_respects_max_steps(self) -> None:
        looping = ScriptedModel([{"type": "wait", "duration_ms": 1}] * 2 + [{"type": "wait", "duration_ms": 1}])
        lab = DeviceLab(self.settings, self.runtime, looping)
        lab.create("labH", "free", "", "x")
        lab.start_agent("labH", "m1", "loop", 2, 0.0)
        snapshot = self.wait_agent(lab, "labH")
        self.assertEqual(snapshot["status"], "stopped")
        self.assertEqual(len(snapshot["steps"]), 2)
        self.assertFalse(snapshot["done"])

    def test_destroy_removes_session_and_sandbox(self) -> None:
        self.lab.create("labI", "free", "", "x")
        self.lab.destroy("labI")
        self.assertEqual(self.lab.list(), [])
        self.assertNotIn("labI", self.runtime.sandboxes)

    def test_routes(self) -> None:
        app = app_for(self.lab)
        self.assertEqual(call(app, "GET", "/api/v1/devices")[0], 200)
        status, created = call(app, "POST", "/api/v1/devices",
                               {"sandbox_id": "labR", "task_type": "free"})
        self.assertEqual(status, 201)
        self.assertEqual(created["sandbox_id"], "labR")
        self.assertEqual(created["instruction"], "")
        status, _ = call(app, "POST", "/api/v1/devices/labR/action", {"action": {"type": "tap", "x": 5, "y": 5}})
        self.assertEqual(status, 200)
        status, _ = call(app, "POST", "/api/v1/devices/labR/action", {"action": {"type": "nope"}})
        self.assertEqual(status, 422)
        status, _ = call(app, "GET", "/api/v1/devices/labR/screen")
        self.assertEqual(status, 200)
        status, _ = call(app, "GET", "/api/v1/devices/labR")
        self.assertEqual(status, 200)
        self.assertEqual(call(app, "GET", "/api/v1/devices/missing")[0], 404)
        status, _ = call(app, "POST", "/api/v1/devices/labR/destroy")
        self.assertEqual(status, 200)


if __name__ == "__main__":
    unittest.main()
