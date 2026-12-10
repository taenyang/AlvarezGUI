import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi import HTTPException

from alvarezgui.config import Settings
from alvarezgui.device_lab import DeviceLab, DeviceSession
from alvarezgui.node_agent.android import AndroidRuntime
from alvarezgui.model import FakeModelService
from test_device_lab import app_for, call
from test_console import call as raw_call
from test_tasks_api import request as api_request
from alvarezgui.node_agent.runtime import RuntimeOperationError

TOKEN = "phone-device-test-token-32-characters"


def settings(token=TOKEN):
    return Settings(
        postgres_password="postgres", minio_root_password="minio-secret", phone_api_token=token
    )


class FakeAndroidRuntime(AndroidRuntime):
    def __init__(self):
        self.config = SimpleNamespace(network_enabled=True, network_host_ip="192.168.100.1")
        self.calls = []
        self.installed = None

    def install_apk(self, sandbox_id, payload, package_name=None):
        self.installed = (sandbox_id, payload)

    def shell(self, sandbox_id, *args, timeout=None):
        self.calls.append((sandbox_id, args, timeout))
        if args == ("settings", "get", "secure", "enabled_accessibility_services"):
            return b"null\n"
        return b""

    def execute(self, sandbox_id, action):
        self.calls.append((sandbox_id, ("execute", action), None))
        return {"done": False, "reward": {"total": 0.0, "success": False}}


def upload(app, filename, payload):
    boundary = "alvarez-test-boundary"
    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            'Content-Type: application/octet-stream\r\n\r\n').encode() + payload + f'\r\n--{boundary}--\r\n'.encode()
    status, _, response = raw_call(app, "POST", "/api/v1/devices/lab-one/apk", body,
                                   {"Content-Type": f"multipart/form-data; boundary={boundary}"})
    return status, json.loads(response)


class DevicePhoneAgentTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.apk = Path(self.temp.name) / "phone.apk"
        self.apk.write_bytes(b"test-apk")
        self.patch = patch("alvarezgui.device_lab.PHONE_AGENT_APK", self.apk)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.runtime = FakeAndroidRuntime()
        self.lab = DeviceLab(settings(), self.runtime)
        self.lab._require_online_model = MagicMock()
        self.lab._sessions["lab-one"] = DeviceSession(
            sandbox_id="lab-one", runtime_backend="firecracker", instruction="open settings"
        )

    def test_provisioning_injects_token_only_into_device_command(self):
        snapshot = self.lab.start_phone_agent("lab-one", "model-v1", "", 25).snapshot()
        self.assertTrue(snapshot["phone_agent_active"])
        self.assertEqual(self.runtime.installed, ("lab-one", b"test-apk"))
        commands = [call[1] for call in self.runtime.calls]
        start = next(args for args in commands if "phone_start" in args)
        joined = " ".join(start)
        self.assertIn(TOKEN, joined)
        self.assertIn("http://192.168.100.1:8600", joined)
        self.assertNotIn(TOKEN, json.dumps(snapshot))
        self.assertEqual(snapshot["steps"], [])
        stopped = self.lab.stop_phone_agent("lab-one").snapshot()
        self.assertFalse(stopped["phone_agent_active"])
        self.assertIn("phone_stop", self.runtime.calls[-1][1])
        self.assertNotIn(TOKEN, " ".join(self.runtime.calls[-1][1]))

    def test_docker_uses_host_gateway(self):
        self.runtime.config.fixture_host = "host.docker.internal"
        self.lab._sessions["lab-one"].runtime_backend = "docker"
        self.lab.start_phone_agent("lab-one", "model-v1", "do it", 10)
        start = next(call[1] for call in self.runtime.calls if "phone_start" in call[1])
        self.assertIn("http://host.docker.internal:8600", " ".join(start))

    def test_missing_token_and_mode_conflicts_are_rejected(self):
        self.lab.settings = settings(None)
        with self.assertRaises(HTTPException) as missing:
            self.lab.start_phone_agent("lab-one", "model-v1", "", 10)
        self.assertEqual(missing.exception.status_code, 503)
        session = self.lab._sessions["lab-one"]
        session.phone_agent_active = True
        with self.assertRaises(HTTPException) as manual:
            self.lab.act(session, {"type": "home"}, "user")
        with self.assertRaises(HTTPException) as console:
            self.lab.start_agent("lab-one", "model-v1", "", 10, 0)
        self.assertEqual(manual.exception.status_code, 409)
        self.assertEqual(console.exception.status_code, 409)

    def test_generic_apk_upload_validates_and_installs_package(self):
        app = app_for(self.lab)
        self.assertEqual(upload(app, "bad.apk", b"not-a-zip")[0], 422)
        self.assertEqual(upload(app, "bad.txt", b"not-a-zip")[0], 422)
        package = io.BytesIO()
        with zipfile.ZipFile(package, "w") as archive:
            archive.writestr("AndroidManifest.xml", b"binary manifest")
        payload = package.getvalue()
        status, response = upload(app, "demo.apk", payload)
        self.assertEqual(status, 200, response)
        self.assertTrue(response["installed"])
        self.assertEqual(response["size_bytes"], len(payload))
        self.assertEqual(self.runtime.installed, ("lab-one", payload))

    def test_generic_apk_upload_is_blocked_while_agent_is_active(self):
        self.lab._sessions["lab-one"].phone_agent_active = True
        status, _ = upload(app_for(self.lab), "demo.apk", b"anything")
        self.assertEqual(status, 409)

    def test_delegated_action_uses_phone_token_and_is_not_recorded(self):
        session = self.lab._sessions["lab-one"]
        session.phone_agent_active = True
        path = "/api/v1/devices/lab-one/phone-agent/action"
        action = {"action": {"type": "tap", "x": 100, "y": 200, "thought": "omit me"}}
        status, _ = api_request(app_for(self.lab), "POST", path, action)
        self.assertEqual(status, 401)
        status, result = api_request(
            app_for(self.lab), "POST", path, action, {"Authorization": f"Bearer {TOKEN}"}
        )
        self.assertEqual(status, 200)
        self.assertEqual(session.steps, [])
        self.assertEqual(self.runtime.calls[-1][1], ("execute", {"type": "tap", "x": 100, "y": 200}))

    def test_phone_mode_polling_refreshes_the_live_frame(self):
        session = self.lab._sessions["lab-one"]
        session.phone_agent_active = True
        self.lab.refresh = MagicMock()
        status, _ = call(app_for(self.lab), "GET", "/api/v1/devices/lab-one")
        self.assertEqual(status, 200)
        self.lab.refresh.assert_called_once_with(session)
        session.phone_agent_active = False
        self.lab.refresh.reset_mock()
        call(app_for(self.lab), "GET", "/api/v1/devices/lab-one")
        self.lab.refresh.assert_not_called()

    def test_firecracker_uses_guest_nat_gateway(self):
        from alvarezgui.node_agent.firecracker import FirecrackerAndroidRuntime
        runtime = FirecrackerAndroidRuntime.__new__(FirecrackerAndroidRuntime)
        runtime.config = SimpleNamespace(network_enabled=True, network_host_ip="192.168.100.1")
        self.assertEqual(runtime.phone_agent_host("sandbox"), "192.168.250.1")

    def test_injected_model_service_needs_no_database_deployment(self):
        lab = DeviceLab(settings(), self.runtime, model_service=FakeModelService())
        lab._require_online_model("test-only-model")

    def test_signature_change_reinstalls_debug_package(self):
        runtime = AndroidRuntime(SimpleNamespace(api_timeout=1))
        runtime._adb_run = MagicMock(side_effect=[
            SimpleNamespace(returncode=0, stdout=b"", stderr=b""),
            SimpleNamespace(returncode=0, stdout=b"9\n", stderr=b""),
            SimpleNamespace(returncode=1, stdout=b"Failure [INSTALL_FAILED_UPDATE_INCOMPATIBLE]", stderr=b""),
            SimpleNamespace(returncode=0, stdout=b"Success\n", stderr=b""),
            SimpleNamespace(returncode=0, stdout=b"Success\n", stderr=b""),
            SimpleNamespace(returncode=0, stdout=b"", stderr=b""),
        ])
        runtime.install_apk("sandbox", b"apk-bytes", package_name="com.alvarezgui.phone")
        calls = runtime._adb_run.call_args_list
        self.assertEqual(calls[3].args[1], ["shell", "pm", "uninstall", "com.alvarezgui.phone"])
        self.assertEqual(calls[4].args[1], ["shell", "pm", "install", "-r", "/data/local/tmp/alvarez-phone-agent.apk"])

    def test_shell_prepends_adb_shell_subcommand(self):
        runtime = AndroidRuntime(SimpleNamespace(api_timeout=1))
        runtime._adb = MagicMock(return_value=b"ok")
        self.assertEqual(runtime.shell("sandbox", "settings", "get", "secure"), b"ok")
        self.assertEqual(runtime._adb.call_args.args[1:4], ("shell", "settings", "get"))

    def test_apk_install_streams_bytes_to_package_manager(self):
        runtime = AndroidRuntime(SimpleNamespace(api_timeout=1))
        runtime._adb_run = MagicMock(side_effect=[
            SimpleNamespace(returncode=0, stdout=b"", stderr=b""),
            SimpleNamespace(returncode=0, stdout=b"9\n", stderr=b""),
            SimpleNamespace(returncode=0, stdout=b"Success\n", stderr=b""),
            SimpleNamespace(returncode=0, stdout=b"", stderr=b""),
        ])
        runtime.install_apk("sandbox", b"apk-bytes")
        calls = runtime._adb_run.call_args_list
        self.assertEqual(calls[0].args[1], ["shell", "cat > /data/local/tmp/alvarez-phone-agent.apk"])
        self.assertEqual(calls[0].kwargs["input"], b"apk-bytes")
        self.assertEqual(calls[2].args[1], ["shell", "pm", "install", "-r", "/data/local/tmp/alvarez-phone-agent.apk"])
        self.assertEqual(calls[3].args[1], ["shell", "rm", "-f", "/data/local/tmp/alvarez-phone-agent.apk"])
        runtime._adb_run = MagicMock(side_effect=[
            SimpleNamespace(returncode=0, stdout=b"", stderr=b""),
            SimpleNamespace(returncode=0, stdout=b"0\n", stderr=b""),
            SimpleNamespace(returncode=0, stdout=b"", stderr=b""),
            SimpleNamespace(returncode=0, stdout=b"", stderr=b""),
            SimpleNamespace(returncode=0, stdout=b"", stderr=b""),
            SimpleNamespace(returncode=0, stdout=b"9\n", stderr=b""),
            SimpleNamespace(returncode=0, stdout=b"Success\n", stderr=b""),
            SimpleNamespace(returncode=0, stdout=b"", stderr=b""),
        ])
        runtime.install_apk("sandbox", b"apk-bytes")
        self.assertTrue(any("base64 -d" in call.args[1][1] for call in runtime._adb_run.call_args_list))
        runtime._adb_run = MagicMock(return_value=SimpleNamespace(returncode=1, stdout=b"", stderr=b"denied"))
        with self.assertRaises(RuntimeOperationError):
            runtime.install_apk("sandbox", b"apk-bytes")


if __name__ == "__main__":
    unittest.main()
