import base64
import json
import threading
from urllib.request import Request, urlopen
import unittest
from unittest.mock import Mock, patch

from alvarezgui.app import MAC_INFER_PATH, MAC_MODELS_PATH, PHONE_INFER_PATH, create_app
from alvarezgui.config import Settings
from alvarezgui.model import InferenceResponse
from test_server import PNG
from test_tasks_api import request


class MacApiTest(unittest.TestCase):
    def setUp(self):
        self.token = 'mac-test-only-' + 'x' * 32
        self.headers = {'Authorization': 'Bearer ' + self.token}
        self.settings = Settings(_env_file=None, postgres_password='test', minio_root_password='test-only',
                                 console_password='test-console-password', phone_api_token='p' * 32,
                                 mac_api_token=self.token)
        self.service = Mock()
        self.reply = InferenceResponse(request_id='step-1', model_version='desktop', latency_ms=2,
                                       output_format='desktop-thought-action-v1', raw_output='not public',
                                       action={'type': 'hotkey', 'keys': ['cmd', 's'], 'thought': 'save'})
        self.service.infer.return_value = self.reply
        self.app = create_app(self.settings, model_service=self.service)
        self.body = dict(request_id='step-1', model_version='desktop', instruction='Save the document',
                         image_uri='data:image/png;base64,' + base64.b64encode(PNG).decode(),
                         history=[dict(type='right_click', x=300, y=350)])

    def post(self, **changes):
        return request(self.app, 'POST', MAC_INFER_PATH, {**self.body, **changes}, self.headers)

    def test_mac_token_has_no_console_or_phone_access(self):
        for token in ('test-console-password', 'p' * 32, ''):
            status, _ = request(self.app, 'POST', MAC_INFER_PATH, self.body, {'Authorization': 'Bearer ' + token})
            self.assertEqual(status, 401)
        self.assertEqual(request(self.app, 'POST', PHONE_INFER_PATH, self.body, self.headers)[0], 401)
        self.assertEqual(request(self.app, 'GET', '/api/v1/devices', headers=self.headers)[0], 401)
        self.settings.mac_api_token = None
        self.assertEqual(self.post()[0], 503)
        self.service.infer.assert_not_called()

    def test_model_picker_only_returns_version_names_and_checks_mac_auth(self):
        with patch('alvarezgui.app.connect') as db:
            for key in ('', 'p' * 32, 'test-console-password'):
                status, _ = request(self.app, 'GET', MAC_MODELS_PATH, headers={'Authorization': 'Bearer ' + key})
                self.assertEqual(status, 401)
            db.assert_not_called()
            execute = db.return_value.__enter__.return_value.execute
            execute.return_value.fetchall.return_value = [dict(version='office', endpoint='private', token='secret')]
            self.assertEqual(request(self.app, 'GET', MAC_MODELS_PATH, headers=self.headers),
                             (200, {'models': ['office']}))
            query = execute.call_args.args[0]
            for condition in ('d.rsi_owner IS NULL', 'd.error IS NULL', 'd.endpoint IS NOT NULL',
                              "m.status <> 'RETIRED'", 'desktop-action-v1', 'desktop-thought-action-v1'):
                self.assertIn(condition, query)
            execute.return_value.fetchall.return_value = []
            self.assertEqual(request(self.app, 'GET', MAC_MODELS_PATH, headers=self.headers), (200, {'models': []}))
            self.settings.mac_api_token = None
            self.assertEqual(request(self.app, 'GET', MAC_MODELS_PATH, headers=self.headers)[0], 503)

    def test_direct_protocol_health_and_desktop_inference_without_platform(self):
        from alvarezgui.model_service import _Handler, _ModelServer

        with _ModelServer(('127.0.0.1', 0), _Handler) as server:
            server.service = self.service
            server.token = 'test-direct-only'
            self.service.health.return_value = {'loaded_versions': ['desktop']}
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f'http://127.0.0.1:{server.server_port}'
                headers = {'Authorization': 'Bearer test-direct-only', 'Content-Type': 'application/json'}
                with urlopen(Request(base + '/health', headers=headers), timeout=5) as response:
                    self.assertEqual(json.load(response)['loaded_versions'], ['desktop'])
                payload = json.dumps(dict(self.body, action_space='desktop', timeout_ms=120000)).encode()
                req = Request(base + '/internal/v1/model/infer', headers=headers, data=payload)
                with urlopen(req, timeout=5) as response:
                    result = json.load(response)
                self.assertEqual(self.service.infer.call_args.args[0].action_space, 'desktop')
                self.assertEqual((result['request_id'], result['model_version'], result['output_format']),
                                 ('step-1', 'desktop', 'desktop-thought-action-v1'))
                self.assertEqual(result['action']['keys'], ['cmd', 's'])
            finally:
                server.shutdown()
                thread.join(timeout=5)

    def test_one_desktop_action_without_internal_data(self):
        status, payload = self.post()
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload, {'request_id': 'step-1', 'action': {'type': 'hotkey', 'keys': ['cmd', 's']},
                                   'latency_ms': 2})
        req = self.service.infer.call_args.args[0]
        self.assertEqual((req.action_space, req.history), ('desktop', self.body['history']))
        self.assertFalse(req.trace_rollout)

    def test_rejects_non_images_and_wrong_action_space(self):
        for fields in [dict(image_uri='file:///tmp/local'), dict(image_uri='https://example.invalid/image'),
                       dict(image_uri='data:image/png;base64,aW52YWxpZA=='), dict(image_uri='data:image/png;base64,?'),
                       dict(action_space='android'), dict(history=[{'type':'home'}]), dict(trace_rollout=True)]:
            self.assertEqual(self.post(**fields)[0], 422, fields)
        self.service.infer.assert_not_called()
        for fields in [dict(action={'type':'home'}), dict(action={'type':'tap', 'x':1000, 'y':0}),
                       dict(output_format='action-v1'), dict(request_id='wrong'), dict(model_version='wrong')]:
            self.service.infer.return_value = self.reply.model_copy(update=fields)
            self.assertEqual(self.post()[0], 502, fields)

    def test_resolves_public_deployment_without_leaking_its_token(self):
        self.app = create_app(self.settings)
        with patch('alvarezgui.app.connect') as db, patch('alvarezgui.app.HttpModelService') as service:
            execute = db.return_value.__enter__.return_value.execute
            execute.return_value.fetchone.return_value = None
            self.assertEqual(self.post()[0], 503)
            self.assertIn('rsi_owner IS NULL', execute.call_args.args[0])
            execute.return_value.fetchone.return_value = {'endpoint':'http://internal', 'token':'secret-only-in-test'}
            service.return_value.infer.return_value = self.reply
            status, payload = self.post()
            self.assertEqual(status, 200)
            self.assertNotIn('secret-only-in-test', str(payload))
            self.assertNotIn('http://internal', str(payload))
