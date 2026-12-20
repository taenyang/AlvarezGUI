import unittest
from unittest.mock import MagicMock, patch

from alvarezgui.app import PHONE_INFER_PATH, create_app
from alvarezgui.config import Settings
from alvarezgui.model import FakeModelService, InferenceResponse
from test_tasks_api import request

TOKEN = "phone-test-token-32-bytes-long!!"


def settings(token=TOKEN):
    return Settings(
        postgres_password="postgres",
        minio_root_password="minio-secret",
        console_password="console-admin-password",
        phone_api_token=token,
    )


def body(**updates):
    value = {
        "request_id": "phone-step-1",
        "model_version": "phone-v1",
        "instruction": "Open settings",
        "image_uri": "data:image/jpeg;base64,AA==",
        "history": [],
        "temperature": 0,
        "timeout_ms": 120000,
    }
    value.update(updates)
    return value


class PhoneApiTest(unittest.TestCase):
    def auth(self, token=TOKEN):
        return {"Authorization": f"Bearer {token}"}

    def test_phone_token_is_separate_from_console_password(self):
        app = create_app(settings(), model_service=FakeModelService({"phone-v1"}))
        self.assertEqual(request(app, "POST", PHONE_INFER_PATH, body())[0], 401)
        self.assertEqual(
            request(app, "POST", PHONE_INFER_PATH, body(), self.auth("console-admin-password"))[0], 401
        )
        status, response = request(app, "POST", PHONE_INFER_PATH, body(), self.auth())
        self.assertEqual(status, 200)
        self.assertEqual(response["request_id"], "phone-step-1")
        self.assertEqual(response["action"]["type"], "terminate")

    def test_phone_memory_is_not_an_executable_field(self):
        service = MagicMock()
        service.infer.return_value = InferenceResponse(
            request_id='phone-step-1', model_version='phone-v1', latency_ms=1,
            action=dict(thought='Go.', type='home', memory_update={'set': {'count': '2'}}),
            raw_output='{}', output_format='thought-memory-action-v2')
        app = create_app(settings(), model_service=service)
        status, result = request(app, 'POST', PHONE_INFER_PATH, body(memory={'count': '1'}), self.auth())
        self.assertEqual(status, 200)
        self.assertEqual(result['memory_after'], {'count': '2'})
        self.assertEqual(result['action'], {'thought': 'Go.', 'type': 'home'})
        self.assertEqual(service.infer.call_args.args[0].memory, {'count': '1'})
        self.assertEqual(request(app, 'POST', PHONE_INFER_PATH, body(memory={'bad key': 'x'}), self.auth())[0], 422)

    def test_unconfigured_phone_api_is_closed(self):
        app = create_app(settings(None), model_service=FakeModelService({"phone-v1"}))
        self.assertEqual(request(app, "POST", PHONE_INFER_PATH, body(), self.auth())[0], 503)

    def test_phone_image_cannot_make_the_server_fetch_a_url(self):
        app = create_app(settings(), model_service=FakeModelService({"phone-v1"}))
        for uri in ("file:///etc/passwd", "http://127.0.0.1:8000/private"):
            self.assertEqual(
                request(app, "POST", PHONE_INFER_PATH, body(image_uri=uri), self.auth())[0], 422
            )

    def test_online_model_endpoint_and_internal_token_stay_on_the_server(self):
        app = create_app(settings())
        connection = MagicMock()
        connection.execute.return_value.fetchone.return_value = {
            "endpoint": "http://h800.internal:8000", "token": "h800-secret"
        }
        inference = InferenceResponse(
            request_id="phone-step-1", action={"type": "home"}, raw_output='{"type":"home"}',
            model_version="phone-v1", latency_ms=1,
        )
        with patch("alvarezgui.app.connect") as connect, \
                patch("alvarezgui.app.HttpModelService") as http_service:
            connect.return_value.__enter__.return_value = connection
            http_service.return_value.infer.return_value = inference
            status, response = request(app, "POST", PHONE_INFER_PATH, body(), self.auth())
        self.assertEqual(status, 200)
        self.assertEqual(response["action"], {"type": "home"})
        http_service.assert_called_once_with("http://h800.internal:8000", 30.0, "h800-secret")
        self.assertNotIn("h800-secret", str(response))


if __name__ == "__main__":
    unittest.main()
