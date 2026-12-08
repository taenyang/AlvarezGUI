"""Device lab: in-memory sessions need no PostgreSQL, so exercise the routes on a bare app."""

import asyncio
import json
import struct
import time
import unittest
import zlib
from pathlib import Path
from typing import Any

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
        import tempfile
        self.dir = Path(tempfile.mkdtemp(prefix="alvarez-lab-test-"))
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
        self.settings = Settings(postgres_password="postgres", minio_root_password="minio-password")
        self.runtime = FakeRuntime()
        self.model = ScriptedModel([
            {"type": "tap", "x": 10, "y": 20},
            {"thought": "type it", "type": "text", "text": "hi"},
            {"type": "terminate", "reason": "done"},
        ])
        self.lab = DeviceLab(self.settings, self.runtime, self.model)

    def tearDown(self) -> None:
        for frame in self.runtime.dir.glob("frame-*.png"):
            frame.unlink(missing_ok=True)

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
        session = self.lab.create("labD", "android_world", "android_world:MarkorCreateNote:3", "")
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

    def test_manual_recording_saves_teacher_trajectory(self) -> None:
        import importlib.util
        import tempfile
        self.settings.data_dir = Path(tempfile.mkdtemp(prefix="alvarez-lab-rec-"))
        app = app_for(self.lab)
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
        import tempfile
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
