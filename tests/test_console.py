import asyncio
import hashlib
import io
import json
import shutil
import subprocess
import tempfile
import unittest
import uuid
import zipfile
import zlib
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from unittest.mock import MagicMock, patch
from urllib.parse import urlencode

import redis
from pydantic import SecretStr, ValidationError

from alvarezgui.app import create_app
from alvarezgui.auth import MAX_FAILURES, SESSION_COOKIE, ConsoleAuth
from testdb import test_settings
from alvarezgui.console_store import ConsoleStore, EvaluationRequest, screenshot_path, summarize_trials, trial_outcome
from alvarezgui.consumer import Consumer
from alvarezgui.db import connect
from alvarezgui.model_service import PolicyModelService
from alvarezgui.model import FakeModelService, InferenceRequest, ModelVersionNotFoundError
from runtime_stub import StubRuntime
from alvarezgui.registry import DatasetRequest, ModelVersionRequest, RegistryStore, TrainingConfig, TrainingRunRequest
from alvarezgui.scheduler import Scheduler
from alvarezgui.task_store import TaskCreateRequest, TaskStore
from alvarezgui.training_agent import (
    TrainingAgent, checkpoint_retained, episode_advantages, round_tasks, rollout_metrics, step_advantages,
    stuck_steps, train_options,
)

PASSWORD = "test-console-password"


async def _call(app: Any, method: str, path: str, body: bytes = b"", headers: dict[str, str] | None = None):
    path, _, query = path.partition("?")
    raw_headers = [(name.lower().encode(), value.encode()) for name, value in (headers or {}).items()]
    messages: list[dict] = []

    sent = False

    async def receive() -> dict:
        nonlocal sent
        if sent:
            await asyncio.Event().wait()  # Streaming responses listen for disconnect; never send one.
        sent = True
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message: dict) -> None:
        messages.append(message)

    await app(
        {
            "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method,
            "scheme": "http", "path": path, "raw_path": path.encode(), "query_string": query.encode(),
            "headers": raw_headers, "client": ("10.0.0.9", 1234), "server": ("test", 8600),
        },
        receive,
        send,
    )
    start = next(m for m in messages if m["type"] == "http.response.start")
    payload = b"".join(m.get("body", b"") for m in messages if m["type"] == "http.response.body")
    return start["status"], {k.decode(): v.decode() for k, v in start["headers"]}, payload


def call(app: Any, method: str, path: str, body: Any = None, headers: dict[str, str] | None = None):
    headers = dict(headers or {})
    if body is not None and not isinstance(body, bytes):
        body = json.dumps(body).encode()
        headers.setdefault("Content-Type", "application/json")
    return asyncio.run(_call(app, method, path, body or b"", headers))


def bearer(**extra: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {PASSWORD}", **extra}


class ConsoleAuthTest(unittest.TestCase):
    def test_session_signing_expiry_and_rate_limit(self) -> None:
        auth = ConsoleAuth(PASSWORD)
        cookie = auth.issue_session(now=1000)
        self.assertTrue(auth.session_ok(cookie, now=1001))
        self.assertFalse(auth.session_ok(cookie, now=1000 + 13 * 3600))
        expires, signature = cookie.split(".")
        self.assertFalse(auth.session_ok(f"{int(expires) + 999}.{signature}", now=1001))
        self.assertFalse(ConsoleAuth(PASSWORD).session_ok(cookie, now=1001))
        self.assertTrue(auth.bearer_ok(f"Bearer {PASSWORD}"))
        self.assertFalse(auth.bearer_ok(f"Basic {PASSWORD}"))
        for _ in range(MAX_FAILURES):
            self.assertFalse(auth.login("1.2.3.4", "wrong", now=2000))
        self.assertIsNone(auth.login("1.2.3.4", PASSWORD, now=2001))
        self.assertTrue(auth.login("5.6.7.8", PASSWORD, now=2001))
        self.assertTrue(auth.login("1.2.3.4", PASSWORD, now=2000 + 301))


class ConsoleApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.settings = test_settings(console_password=SecretStr(PASSWORD))
        cls.redis = redis.Redis(host=cls.settings.redis_host, port=cls.settings.redis_port, decode_responses=True)

    def setUp(self) -> None:
        with connect(self.settings) as connection:
            connection.execute("TRUNCATE sandbox_leases, episodes, tasks, evaluations, nodes CASCADE")
            connection.execute("TRUNCATE training_metrics, training_runs, training_recipes, datasets, model_versions CASCADE")
            store = RegistryStore(connection)
            for version in ("base-v1", "grpo-v1"):
                store.register_model(ModelVersionRequest(version=version, base_model="MiniCPM-V", status="READY"))
        self.stream = f"alvarez:test:{uuid.uuid4().hex}"
        self.group = f"group-{uuid.uuid4().hex}"
        self.app = create_app(self.settings)

    def tearDown(self) -> None:
        self.redis.delete(self.stream)

    def test_versioned_sft_recipes_are_portable_and_pinned(self):
        endpoint = "/api/v1/training/recipes"
        name = "课程-" + uuid.uuid4().hex
        config = dict(learning_rate=5e-5, epochs=2, seed=42, finetuning_method="lora",
                      train_merger_mlp=True, output_format="thought-action-v1",
                      sft_plan=dict(schedule="cosine", warmup_ratio=.05, sampling="curriculum",
                                    stages=[dict(percent=50, mix={"basic": 100}), dict(percent=50, mix={"basic": 100})]))
        def save(settings, expected):
            status, _, raw = call(self.app, "POST", endpoint, dict(name=name, config=settings), bearer())
            self.assertEqual(status, expected, raw)
            return json.loads(raw)

        for invalid in ({"eval_baseline": "base-v1"}, {"model_name": "wrong"}, {"eval_trials": 0},
                        {"shuffle": False}, {"finetuning_method": "full"}, {"seed": -1}):
            save({**config, **invalid}, 422)
        first = save(config, 201)
        second = save(dict(config, epochs=3), 201)
        self.assertEqual([first["version"], second["version"]], [1, 2])
        recipes = json.loads(call(self.app, "GET", endpoint, headers=bearer())[2])
        self.assertEqual([r for r in recipes if r["name"] == name], [second, first])
        ref = dict(name=name, version=1)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "train.jsonl"
            row = dict(episode_id="toy:1", group_id="toy", step_id=0, output_format="thought-action-v1", conversations=[
                dict(role="user", content="next"), dict(role="assistant", content='{"thought":"Go back","type":"back"}')])
            source.write_text(''.join(json.dumps(dict(row, id=str(i))) + '\n' for i in range(8)))
            with connect(self.settings) as db:
                RegistryStore(db).register_dataset(DatasetRequest(dataset_version="toy", source=source.as_uri(),
                    schema_version="android-sft-v1", sample_count=8))
            body = dict(algorithm="sft", base_model="base-v1", dataset_version="toy", environment_version="env",
                        reward_version="reward", config=dict(config, recipe=ref, eval_baseline="grpo-v1", eval_set="android_world-eval"))
            def submit(path, expected):
                status, _, raw = call(self.app, "POST", "/api/v1/training/" + path, body, bearer(**{"Idempotency-Key": name}))
                self.assertEqual(status, expected, raw)
                return json.loads(raw)
            for route in ("preview", "runs"):
                ref["version"] = 2
                submit(route, 409)
                ref["version"] = 3
                submit(route, 404)
                ref["version"] = 1
            self.assertEqual(submit("preview", 200)["updates"], 16)
            run = submit("runs", 201)
            self.assertEqual(submit("runs", 200)["run_id"], run["run_id"])
            self.assertEqual(run["config"]["recipe"], ref)
            self.assertEqual(run["config"]["sft_plan"], first["config"]["sft_plan"])
            self.assertEqual(run["config"]["eval_baseline"], "grpo-v1")
            with connect(self.settings) as db:
                store = RegistryStore(db)
                self.assertEqual(store._model_references("grpo-v1", None)["pending_eval_baselines"], 1)
                db.execute("UPDATE training_runs SET status = 'SUCCEEDED' WHERE run_id = %s", (run["run_id"],))
                self.assertEqual(store._model_references("grpo-v1", None)["pending_eval_baselines"], 1)
                ConsoleStore(db).create_evaluation(EvaluationRequest(
                    run_id=run["run_id"], model_versions=["grpo-v1", "base-v1"], trials_per_task=1,
                    tasks=[{"task_type": "shopping", "app_image": "android-shop-v1"}]), run["run_id"] + ":auto-eval")
                refs = store._model_references("grpo-v1", None)
                self.assertNotIn("pending_eval_baselines", refs)
                self.assertEqual(refs["evaluations"], 1)

    def test_rsi_frames_read_only_and_build_without_approval(self) -> None:
        round_id = "rsi_" + uuid.uuid4().hex[:16]
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(self.settings.model_copy(update={"data_dir": Path(tmp)}))
            work = Path(tmp, "rsi", round_id)
            episode = work / "recording" / "claude-opus-5-5" / "TaskA-7"
            episode.mkdir(parents=True)
            (episode / "000.png").write_bytes(b"\x89PNG frame")
            outside = Path(tmp, "secret.png")
            outside.write_bytes(b"secret")
            goal = "Edit the note.\nFirst line.\nSecond line.\n\nLast line."
            instruction = goal + "\nTap/swipe coordinates are normalized 0..999 over the whole screenshot."
            rows = [{"episode_id": "TaskA:7", "step_id": 0, "image": str(episode / "000.png"), "thought": "t0",
                     "conversations": [{"role": "user", "content": instruction}, {"role": "assistant", "content": "{}"}]},
                    {"episode_id": "TaskA:7", "step_id": 1, "image": str(outside), "thought": "t1",
                     "conversations": [{"role": "user", "content": "i"}, {"role": "assistant", "content": "{}"}]}]
            from alvarezgui.rsi_review import save_evidence
            import hashlib
            rows[0].update(memory={'progress': 'Open'}, memory_update={'progress': 'Saved'})
            (episode / "trajectory.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
            with connect(self.settings) as connection:
                connection.execute("INSERT INTO rsi_rounds (round_id, base_version, status) VALUES (%s, 'base-v1', 'REVIEWED')",
                                   (round_id,))
            try:
                base = f"/api/v1/rsi/rounds/{round_id}"
                status, _, body = call(app, "GET", f"{base}/episodes/TaskA:7", headers=bearer())
                self.assertEqual((status, [s["thought"] for s in json.loads(body)]), (200, ["t0", "t1"]))
                self.assertEqual(json.loads(body)[0]["instruction"], goal)
                self.assertEqual(call(app, "GET", f"{base}/episodes/TaskA:7/frames/0", headers=bearer())[2], b"\x89PNG frame")
                # A trajectory row pointing outside the round's recording is not served.
                self.assertEqual(call(app, "GET", f"{base}/episodes/TaskA:7/frames/1", headers=bearer())[0], 404)
                self.assertEqual(call(app, "POST", f"{base}/episodes/TaskA:7/checked", {}, bearer())[0], 404)
                self.assertEqual(call(app, "POST", f"{base}/start?step=review", headers=bearer())[0], 422)
                self.assertEqual(json.loads(body)[0]['memory_update'], {'progress': 'Saved'})
                self.assertNotIn('visual_review', json.loads(body)[0])
                rows[1]['image'] = rows[0]['image']
                (episode / 'trajectory.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
                key = save_evidence(work / 'visual-review', rows, [hashlib.sha256(b'\x89PNG frame').hexdigest()] * 2,
                                    [{'id': 0, 'label': 'memory_error', 'evidence': 'Not confirmed on screen'}])
                progress = {'episodes': {'TaskA:7': {'evidence_sha256': key}}}
                with connect(self.settings) as connection:
                    connection.execute('UPDATE rsi_rounds SET diagnosis=%s WHERE round_id=%s',
                                       (json.dumps({'visual_progress': progress}), round_id))
                result = json.loads(call(app, 'GET', f'{base}/episodes/TaskA:7', headers=bearer())[2])
                self.assertEqual(result[0]['visual_review']['label'], 'memory_error')
                self.assertEqual(result[0]['visual_review']['evidence'], 'Not confirmed on screen')
                self.assertNotIn('visual_review', result[1])
                (episode / '000.png').write_bytes(b'changed frame')
                changed = json.loads(call(app, 'GET', f'{base}/episodes/TaskA:7', headers=bearer())[2])
                self.assertNotIn('visual_review', changed[0])
                with patch("alvarezgui.app.subprocess.Popen") as popen, patch("alvarezgui.rsi.RsiStore.champion", return_value={"version": "base-v1"}):
                    popen.return_value.pid = 6789
                    self.assertEqual(call(app, "POST", f"{base}/start?step=build", headers=bearer())[0], 200)
                    self.assertEqual(popen.call_args.args[0][-2:], ["--from", "build"])
            finally:
                with connect(self.settings) as connection:
                    connection.execute("DELETE FROM rsi_rounds WHERE round_id = %s", (round_id,))

    def test_rsi_strategy_preview_save_and_freeze(self):
        from alvarezgui.rsi import EVAL_TASKS, RsiStore
        from alvarezgui.rsi_replay import ReplayPool
        url = '/api/v1/rsi/strategies'
        def request(path, body=None, code=200):
            status, _, payload = call(self.app, 'GET' if body is None else 'POST', path, body, bearer())
            self.assertEqual(status, code, payload)
            return json.loads(payload)
        catalog = request(url)
        self.assertEqual(catalog['gate']['max_dropped_task_rate'], 0)
        self.assertEqual(catalog['defaults']['primary'], 'gpt-6.3-astra')
        self.assertFalse(catalog['defaults']['same_state'])
        self.assertFalse(catalog['defaults']['memory_rebuild'])
        self.assertEqual(catalog['training']['output_format'], 'android-tool-v7')
        # Exercise the legacy same-state workflow with its original training defaults.
        from alvarezgui.rsi_strategy import DEFAULT_TRAINING, Strategy
        training = DEFAULT_TRAINING.model_copy(update={'output_format': 'thought-memory-action-v2'})
        for bad in [dict(workers=9), dict(p0=3), dict(failed_seeds=2), dict(attempts_per_seed=True),
                    dict(gate={}), dict(primary='unknown'), dict(primary='claude-opus-5-5'), dict(replay_fraction=0)]:
            request(url, dict(name='invalid', config=bad), 422)
        request(url, dict(name='missing', config=dict(recipe=dict(name='nonexistent', version=77))), 404)
        config = dict(catalog['defaults'], p2=3, workers=2, replay_fraction=.32, memory_rebuild=False, same_state=False)
        recipe = request('/api/v1/training/recipes', dict(name='test-策略', config=dict(training.model_dump(), epochs=2)), 201)
        config['recipe'] = dict(name=recipe['name'], version=recipe['version'])
        first = request(url, dict(name='分级', config=config), 201)
        second = request(url, dict(name='分级', config=dict(config, p2=2)), 201)
        self.assertGreater(second['version'], first['version'])
        self.assertEqual(request(url)['versions'][:2], [second, first])
        with connect(self.settings) as db:
            ev, _ = ConsoleStore(db).create_evaluation(EvaluationRequest(model_versions=['base-v1'],
                tasks=[next(t for t in EVAL_TASKS if 'VlcCreatePlaylist:' in t['app_image'])], trials_per_task=4,
                step_budget='official'), 'strategy')
            db.execute("UPDATE tasks SET status='FAILED' WHERE eval_id=%s", (ev['eval_id'],))
            db.execute("UPDATE episodes SET status='FAILED', result=jsonb_build_object('final_reward',jsonb_build_object('success',false)) "
                       "WHERE task_id IN (SELECT task_id FROM tasks WHERE eval_id=%s)", (ev['eval_id'],))
            before = len(RsiStore(db).list())
        source = dict(base_version='base-v1', prev_eval_id=ev['eval_id'])
        rounds = '/api/v1/rsi/rounds'
        pool = ReplayPool(episodes={'VlcCreatePlaylist:5': [{}]}, holdout={'Task:7'})
        with patch('alvarezgui.rsi_strategy.base_dataset', return_value=('fixture', [])), \
                patch('alvarezgui.rsi_strategy.load_pool', return_value=pool), patch('alvarezgui.app.subprocess.Popen') as proc:
            request(url + '/preview', dict(source, config=catalog['defaults']), 422)
            with patch('alvarezgui.rsi_strategy.DEFAULT_TRAINING', training):
                auto = request(url + '/preview', dict(source, config=Strategy().model_dump()))
            self.assertEqual(auto['recipe_inputs']['trials'], 4)
            self.assertIsNone(auto['recipe_inputs']['previous'])
            new_round = dict(source, strategy_version=0, auto_diagnose=False, preview_digest=auto['digest'])
            with patch('alvarezgui.rsi_strategy.DEFAULT_TRAINING', training):
                with patch.object(RsiStore, 'protection_history', return_value={'earlier': {'T': -2}}):
                    request(rounds, new_round, 422)
                row = request(rounds, new_round, 201)
            try:
                self.assertEqual(row['diagnosis']['recipe_inputs'], auto['recipe_inputs'])
                self.assertNotIn('auto_recipe', row['diagnosis'])
                self.assertTrue(row['diagnosis']['same_state'])
                rid = row['round_id']
                row['targets'][0]['gap'] = 'recover from scrolling'
                with connect(self.settings) as db:
                    RsiStore(db).update(rid, targets=row['targets'])
                start = rounds + '/' + rid + '/start?step=record'
                request(start, {}, 409)
                request(start + '&student=online', {}, 409)
                with tempfile.TemporaryDirectory() as tmp, patch.object(
                        self, 'app', create_app(self.settings.model_copy(update={'data_dir': Path(tmp)}))):
                    proc.return_value.pid = 12345
                    request(start + '&student=auto', {})
                    self.assertEqual(proc.call_args.args[0][-2:], ['--student', 'auto'])
                    proc.reset_mock()
            finally:
                with connect(self.settings) as db:
                    db.execute('DELETE FROM rsi_rounds WHERE round_id=%s', (row['round_id'],))
            plan = request(url + '/preview', dict(source, config=config))
            self.assertNotIn('recipe_inputs', plan)
            self.assertEqual((plan['planned'], plan['targets'][0]['priority'], plan['holdout']), (3, 'P2', 1))
            self.assertEqual(len(request(rounds)), before)
            body = dict(source, strategy_version=first['version'], auto_diagnose=False, preview_digest=plan['digest'])
            request(rounds, dict(body, strategy_version=second['version']), 422)
            request(rounds, dict(body, preview_digest=None), 422)
            request(rounds, dict(body, same_state=True), 422)
            row = request(rounds, body, 201)
            try:
                proc.assert_not_called()
                self.assertEqual(row['diagnosis']['strategy']['config'], config)
                self.assertFalse(row['diagnosis']['same_state'])
                self.assertEqual(row['diagnosis']['recipe']['config']['epochs'], 2)
                self.assertEqual(row['targets'][0]['seeds'], 3)
                self.assertEqual(row['diagnosis']['strategy']['version'], first['version'])
            finally:
                with connect(self.settings) as db:
                    db.execute('DELETE FROM rsi_rounds WHERE round_id=%s', (row['round_id'],))

    def test_legacy_home_patch_experiment_keeps_teacher_only_recording(self):
        from alvarezgui import working_memory as wm
        from alvarezgui.rsi import EVAL_TASKS, RsiStore, check_round_contract
        base = 'sft-qwen36-v41-patch-home-open-app-final-merged'
        with tempfile.TemporaryDirectory() as tmp, connect(self.settings) as db, \
                patch('alvarezgui.h800_launcher.cfs_checkpoint', return_value=Path(tmp)):
            cfg = dict(output_format=wm.FORMAT, history_steps=16, memory_profile=wm.PATCH)
            Path(tmp, 'policy_config.json').write_text(json.dumps(cfg))
            RegistryStore(db).register_model(ModelVersionRequest(version=base, base_model='source', status='READY', metrics=cfg))
            store = RsiStore(db)
            self.assertEqual(store.champion(), dict(version='sft-qwen36-v7-android-1230-final-merged',
                                                    round_id=None, eval_id=None))
            ev, _ = ConsoleStore(db).create_evaluation(EvaluationRequest(model_versions=[base],
                tasks=EVAL_TASKS[:1], trials_per_task=4, step_budget='official', home_open_app_versions=[base]), 'native')
            db.execute("UPDATE tasks SET status='FAILED' WHERE eval_id=%s", (ev['eval_id'],))
            db.execute("UPDATE episodes SET status='FAILED', result=jsonb_build_object('final_reward',jsonb_build_object('success',false)) "
                       "WHERE task_id IN (SELECT task_id FROM tasks WHERE eval_id=%s)", (ev['eval_id'],))
            row = store.create(base, ev['eval_id'])
            try:
                self.assertEqual(row['diagnosis']['memory_profile'], wm.PATCH)
                self.assertTrue(row['diagnosis']['eval_home_open_app'])
                self.assertFalse(row['diagnosis']['same_state'])
                self.assertNotIn('eval_memory_compat', row['diagnosis'])
                check_round_contract(db, row)
            finally:
                db.execute('DELETE FROM rsi_rounds WHERE round_id=%s', (row['round_id'],))

    def test_rsi_legacy_compat_round_pins_policy_and_rejects_strict_candidate(self):
        from alvarezgui.rsi import EVAL_TASKS, POLICY, RsiStore, check_round_contract
        from alvarezgui import working_memory as wm
        base = 'sft-clean-memory-v3.1-compat-merged'
        self.assertEqual(POLICY['initial_champion'], 'sft-qwen36-v7-android-1230-final-merged')
        with tempfile.TemporaryDirectory() as tmp, connect(self.settings) as db, \
                patch('alvarezgui.h800_launcher.cfs_checkpoint', return_value=Path(tmp)):
            # Pre-v22 alias has no memory_profile in registry metrics.
            cfg = dict(output_format=wm.FORMAT, history_steps=16, memory_profile=wm.GATED,
                       eval_memory_compat='flat-set-v1')
            path = Path(tmp, 'policy_config.json')
            path.write_text(json.dumps(cfg))
            RegistryStore(db).register_model(ModelVersionRequest(version=base, base_model='source', status='READY',
                metrics=dict(output_format=wm.FORMAT, eval_memory_compat='flat-set-v1')))
            store = RsiStore(db)
            self.assertEqual(store.champion(), dict(version=POLICY['initial_champion'], round_id=None, eval_id=None))
            ev, _ = ConsoleStore(db).create_evaluation(EvaluationRequest(model_versions=[base],
                tasks=EVAL_TASKS[:1], trials_per_task=4, step_budget='official'), 'pin')
            db.execute("UPDATE tasks SET status='FAILED' WHERE eval_id=%s", (ev['eval_id'],))
            db.execute("UPDATE episodes SET status='FAILED', result=jsonb_build_object('final_reward',jsonb_build_object('success',false)) "
                       "WHERE task_id IN (SELECT task_id FROM tasks WHERE eval_id=%s)", (ev['eval_id'],))
            row = store.create(base, ev['eval_id'])
            try:
                pin = row['diagnosis']
                self.assertTrue(pin['same_state'])
                self.assertEqual(pin['champion']['version'], POLICY['initial_champion'])
                self.assertEqual(row['base_version'], base)
                self.assertEqual((pin['memory_profile'], pin['eval_memory_compat']), (wm.GATED, 'flat-set-v1'))
                check_round_contract(db, row)
                row['model_version'] = 'grpo-v1'
                with self.assertRaisesRegex(ValueError, '兼容模式'):
                    check_round_contract(db, row, paired=True)
                path.write_text(json.dumps(dict(cfg, history_steps=8)))
                with self.assertRaisesRegex(ValueError, 'incompatible memory'):
                    check_round_contract(db, row)
            finally:
                db.execute('DELETE FROM rsi_rounds WHERE round_id=%s', (row['round_id'],))

    def test_rsi_invalid_pair_reruns_then_promotes_only_once(self) -> None:
        from alvarezgui.rsi import EVAL_TASKS, GATE3, POLICY
        rid = "rsi_" + uuid.uuid4().hex[:16]
        url = f"/api/v1/rsi/rounds/{rid}"
        def post(step):
            status, _, payload = call(self.app, "POST", f"{url}/{step}", headers=bearer())
            return status, json.loads(payload)

        with connect(self.settings) as db:
            db.execute("INSERT INTO rsi_rounds (round_id, base_version, model_version, status, eval_id) "
                       "VALUES (%s, 'base-v1', 'grpo-v1', 'EVALUATING', 'missing')", (rid,))
        try:
            with patch.dict(POLICY, initial_champion="base-v1"):
                status, invalid = post("verdict")
                self.assertEqual((status, invalid["status"]), (200, "EVALUATING"))
                self.assertTrue(invalid["decision"]["invalid"])
                status, rerun = post("reevaluate")
                self.assertEqual(status, 200, rerun)
                self.assertEqual(rerun["diagnosis"]["invalid_evaluations"][0]["eval_id"], "missing")
                self.assertEqual(post("reevaluate")[0], 409)
                self.assertEqual(post("verdict")[0], 409)
                self.assertFalse(json.loads(call(self.app, "GET", url, headers=bearer())[2])["evaluation_finished"])
                with connect(self.settings) as db:
                    result = db.execute("UPDATE tasks SET status = CASE WHEN policy_version = 'grpo-v1' "
                                        "THEN 'SUCCEEDED' ELSE 'FAILED' END WHERE eval_id = %s", (rerun["eval_id"],))
                    self.assertEqual(result.rowcount, 2 * len(EVAL_TASKS) * GATE3["eval_trials"])
                    db.execute("UPDATE episodes e SET status = t.status, result = jsonb_build_object('final_reward', "
                               "jsonb_build_object('success', t.status = 'SUCCEEDED')) FROM tasks t "
                               "WHERE e.task_id = t.task_id AND t.eval_id = %s", (rerun["eval_id"],))
                    db.execute("UPDATE tasks SET status = 'CANCELED' WHERE eval_id = %s AND app_image = %s AND seed = 0",
                               (rerun["eval_id"], EVAL_TASKS[0]["app_image"]))
                self.assertTrue(json.loads(call(self.app, "GET", url, headers=bearer())[2])["evaluation_finished"])
                status, suspended = post('verdict')
                self.assertTrue(suspended['decision']['invalid'])
                self.assertEqual(suspended['status'], 'EVALUATING')
                self.assertEqual(post('verdict?infra_checked=true')[0], 409)
                # Only a complete pair can advance, even after operator review.
                with connect(self.settings) as db:
                    db.execute('UPDATE tasks t SET status = e.status FROM episodes e '
                               'WHERE t.task_id = e.task_id AND t.eval_id = %s', (rerun['eval_id'],))
                status, final = post('verdict')
                self.assertEqual((status, final["status"]), (200, "PROMOTED"), final["decision"]["reasons"])
                self.assertEqual(final["decision"]["tasks"]["compared"], len(EVAL_TASKS))
                self.assertEqual(post("verdict")[0], 409)
                champion = json.loads(call(self.app, "GET", "/api/v1/rsi/champion", headers=bearer())[2])
                self.assertEqual(champion["version"], "grpo-v1")
                self.assertEqual(call(self.app, "DELETE", url, headers=bearer())[0], 409)
                # A non-champion base is allowed and becomes an experiment round: the verdict never promotes it.
                name = "续训-" + uuid.uuid4().hex
                body = {"base_version": "base-v1", "prev_eval_id": rerun["eval_id"], "auto_diagnose": False,
                        "same_state": True, "recipe": {"name": name, "version": 1}}
                self.assertEqual(call(self.app, "POST", "/api/v1/rsi/rounds", body, bearer())[0], 404)
                endpoint = "/api/v1/training/recipes"
                call(self.app, "POST", endpoint, dict(name=name, config={}), bearer())
                self.assertEqual(call(self.app, "POST", "/api/v1/rsi/rounds", body, bearer())[0], 422)
                config = dict(finetuning_method="lora", train_merger_mlp=True, output_format="thought-action-v1",
                              sft_plan=dict(schedule="linear", sampling="adaptive",
                                            stages=[dict(percent=100, multipliers={"hard": 1.4})]), seed=42)
                call(self.app, "POST", endpoint, dict(name=name, config=config), bearer())
                body["recipe"]["version"] = 2
                # The patched initial champion requires V7. Only a legacy experiment can use this recipe.
                status, _, payload = call(self.app, "POST", "/api/v1/rsi/rounds", body, bearer())
                self.assertEqual(status, 422, payload)
                self.assertIn('Android V7', json.loads(payload)['detail'])
                with patch.dict(POLICY, initial_champion='sft-qwen36-v7-android-1230-final-merged'):
                    status, _, payload = call(self.app, "POST", "/api/v1/rsi/rounds", body, bearer())
                self.assertEqual(status, 201, payload)
                self.assertTrue(json.loads(payload)["diagnosis"]["same_state"])
                snapshot = json.loads(payload)["diagnosis"]["recipe"]
                self.assertEqual(snapshot["version"], 2)
                self.assertEqual(snapshot["config"]["sft_plan"]["schedule"], "linear")
                self.assertEqual(snapshot["config"]["sft_plan"]["stages"][0]["multipliers"], {"hard": 1.4})
                extra = json.loads(payload)["round_id"]
                with connect(self.settings) as db:
                    db.execute("DELETE FROM rsi_rounds WHERE round_id = %s", (extra,))
        finally:
            with connect(self.settings) as db:
                db.execute("DELETE FROM rsi_rounds WHERE round_id = %s", (rid,))

    def test_rsi_old_recheck_is_not_an_infrastructure_override(self):
        from alvarezgui.rsi import EVAL_TASKS, POLICY
        rid = "rsi_" + uuid.uuid4().hex[:16]
        url = f"/api/v1/rsi/rounds/{rid}"
        target = EVAL_TASKS[0]["app_image"].split(":")[1]
        old = EVAL_TASKS[-1]["app_image"]
        def post(step):
            status, _, payload = call(self.app, "POST", f"{url}/{step}", headers=bearer())
            self.assertEqual(status, 200, payload)
            return json.loads(payload)

        with connect(self.settings) as db:
            db.execute("INSERT INTO rsi_rounds (round_id, base_version, model_version, status, eval_id, targets, diagnosis) "
                       "VALUES (%s, 'base-v1', 'grpo-v1', 'EVALUATING', 'missing', %s, %s)",
                       (rid, json.dumps([{"task": target}]), json.dumps({"stage_versions": {"gate3": 10}})))
        try:
            with patch.dict(POLICY, initial_champion="base-v1"):
                post("verdict")
                for attempt in range(2):
                    pair = post("reevaluate")
                    with connect(self.settings) as db:
                        db.execute("UPDATE tasks SET status = CASE WHEN (policy_version = 'grpo-v1') <> (app_image = %s) "
                                   "THEN 'SUCCEEDED' ELSE 'FAILED' END WHERE eval_id = %s", (old, pair["eval_id"]))
                        db.execute("UPDATE episodes e SET status = t.status, result = jsonb_build_object('final_reward', "
                                   "jsonb_build_object('success', t.status = 'SUCCEEDED')) FROM tasks t "
                                   "WHERE e.task_id = t.task_id AND t.eval_id = %s", (pair["eval_id"],))
                    result = post("verdict")
                    self.assertEqual(result["decision"]["old_recheck"], attempt == 0)
                    self.assertFalse(result["decision"]["invalid"] or result["decision"]["promote"])
                    self.assertEqual(result["status"], "EVALUATING" if attempt == 0 else "ROLLED_BACK")
                    self.assertEqual(len(result["diagnosis"]["invalid_evaluations"]), 1)
                self.assertEqual(result["diagnosis"]["old_recheck"]["old_losses"], [old.split(":")[1]])
        finally:
            with connect(self.settings) as db:
                db.execute("DELETE FROM rsi_rounds WHERE round_id = %s", (rid,))

    def test_task_creation_shares_model_version_read_lock(self) -> None:
        request = TaskCreateRequest(task_type="shopping", instruction="i", app_image="android-shop-v1",
                                    policy_version="base-v1", max_steps=1)
        with connect(self.settings) as held, connect(self.settings) as contender:
            held.execute("BEGIN")
            contender.execute("SET statement_timeout = 1000")
            contender.execute("BEGIN")
            TaskStore(held).create_task(request, f"held-{uuid.uuid4()}")
            # FOR UPDATE deadlocks concurrent eval + rollout creation; FOR SHARE must let both proceed.
            TaskStore(contender).create_task(request, f"contender-{uuid.uuid4()}")
            held.rollback()
            contender.rollback()

    def drain(self) -> None:
        """Run scheduler + consumer until no task is left queued (fake runtime terminates immediately).

        Every trial waits for an H800 endpoint, so this publishes one for each evaluation and run and
        answers it with the fake model."""
        scheduler = Scheduler(self.settings, self.redis, stream=self.stream, group=self.group, max_active=1)
        consumer = Consumer(
            self.settings, StubRuntime(), self.redis, consumer_name="test", stream=self.stream,
            group=self.group, claim_idle_ms=0, model_service=FakeModelService(),
        )
        with patch("alvarezgui.consumer.HttpModelService", lambda *args: FakeModelService()):
            for _ in range(50):
                with connect(self.settings) as connection:
                    for table in ("evaluations", "training_runs"):
                        connection.execute(f"UPDATE {table} SET model_endpoint = 'http://fake:1', "
                                           "model_token = 't' WHERE model_endpoint IS NULL")
                dispatched = scheduler.run_once()
                consumer.run_once()
                if dispatched is None:
                    with connect(self.settings) as connection:
                        if connection.execute("SELECT 1 FROM tasks WHERE status = 'QUEUED'").fetchone() is None:
                            return
        self.fail("tasks did not drain")

    def test_login_flow_protects_console_and_api(self) -> None:
        status, headers, _ = call(self.app, "GET", "/console/")
        self.assertEqual((status, headers["location"]), (303, "/console/login"))
        self.assertEqual(call(self.app, "GET", "/api/v1/overview")[0], 401)

    def test_run_versions_register_as_checkpoints_and_promotion_switches_the_model(self) -> None:
        register = lambda body: call(self.app, "POST", "/internal/v1/model-versions",
                                     {"base_model": "base-v1", **body}, bearer())
        for round_number in range(3):
            self.assertEqual(register({"version": f"g-r{round_number}", "run_id": "run_x",
                                       "checkpoint_uri": f"file:///c/run_x/round-{round_number}"})[0], 200)
        promote = lambda version: call(self.app, "POST", f"/api/v1/model-versions/{version}/promote", headers=bearer())
        kinds = lambda: {m["version"]: m["kind"] for m in json.loads(call(
            self.app, "GET", "/api/v1/catalog", headers=bearer())[2])["model_versions"]}
        self.assertEqual(kinds(), {"base-v1": "model", "grpo-v1": "model",
                                   "g-r0": "checkpoint", "g-r1": "checkpoint", "g-r2": "checkpoint"})
        self.assertEqual(promote("g-r2")[0], 200)
        self.assertEqual(promote("g-r0")[0], 200)
        self.assertEqual(promote("g-r0")[0], 200)  # idempotent
        self.assertEqual({v: k for v, k in kinds().items() if v.startswith("g-")},
                         {"g-r0": "model", "g-r1": "checkpoint", "g-r2": "checkpoint"})
        with connect(self.settings) as connection:
            connection.execute(
                """INSERT INTO training_runs (run_id, algorithm, base_model, environment_version, reward_version,
                       config, status, metrics, checkpoint_uri, idempotency_key, request_fingerprint)
                   VALUES ('run_x', 'grpo', 'base-v1', 'env', 'reward', '{}', 'SUCCEEDED',
                           '{"model_version": "g-r0", "loss": 0.5}', 'file:///c/run_x/round-0', 'promote-key', %s)""",
                ("1" * 64,))
        self.assertEqual(promote("g-r1")[0], 200)
        run = json.loads(call(self.app, "GET", "/api/v1/training/runs/run_x", headers=bearer())[2])
        self.assertEqual((run["metrics"], run["checkpoint_uri"]),
                         ({"model_version": "g-r1", "loss": 0.5}, "file:///c/run_x/round-1"))
        # The previous output is now an ordinary checkpoint: deleting it does not touch the run.
        with connect(self.settings) as connection:
            deleted = RegistryStore(connection).delete_model_version("g-r0", None, checkpoint_cleanup=lambda _: False)
        self.assertTrue(deleted["deleted"])
        status, _, body = promote("base-v1")
        self.assertEqual((status, json.loads(body)["detail"]["code"]), (409, "NOT_A_RUN_CHECKPOINT"))
        self.assertEqual(promote("missing")[0], 404)
        self.assertEqual(call(self.app, "DELETE", "/api/v1/model-versions/grpo-v1")[0], 401)
        self.assertEqual(call(self.app, "POST", "/internal/v1/training/claim")[0], 401)
        self.assertEqual(call(self.app, "GET", "/console/login")[0], 200)
        # Login page assets must load without a session (e.g. stale cookie after restart).
        self.assertEqual(call(self.app, "GET", "/console/static/theme.js")[0], 200)
        self.assertEqual(call(self.app, "GET", "/console/static/app.js")[0], 303)

        form = {"Content-Type": "application/x-www-form-urlencoded"}
        status, headers, _ = call(self.app, "POST", "/console/login", urlencode({"password": "nope"}).encode(), form)
        self.assertEqual(headers["location"], "/console/login?error=1")
        status, headers, _ = call(self.app, "POST", "/console/login", urlencode({"password": PASSWORD}).encode(), form)
        self.assertEqual((status, headers["location"]), (303, "/console/"))
        cookie = headers["set-cookie"]
        self.assertIn("HttpOnly", cookie)
        session = cookie.split(";")[0]
        self.assertTrue(session.startswith(f"{SESSION_COOKIE}="))
        self.assertEqual(call(self.app, "GET", "/console/", headers={"Cookie": session})[0], 200)
        self.assertEqual(call(self.app, "GET", "/console/static/app.js", headers={"Cookie": session})[0], 200)
        self.assertEqual(call(self.app, "GET", "/console/readme")[0], 303)
        status, _, readme = call(self.app, "GET", "/console/readme", headers={"Cookie": session})
        self.assertEqual((status, readme.startswith("# AlvarezGUI".encode())), (200, True))
        self.assertEqual(call(self.app, "GET", "/console/docs/images/aw-v8-delete-events-step00.png", headers={"Cookie": session})[0], 200)
        self.assertEqual(call(self.app, "GET", "/console/docs/images/..%2F..%2FREADME.md", headers={"Cookie": session})[0], 404)
        self.assertEqual(call(self.app, "GET", "/api/v1/overview", headers={"Cookie": session})[0], 200)
        self.assertEqual(call(self.app, "GET", "/api/v1/overview", headers=bearer())[0], 200)

    def test_evaluation_runs_every_model_with_same_seeds_and_summarizes(self) -> None:
        body = {
            "model_versions": ["base-v1", "grpo-v1"],
            "tasks": [{"task_type": "shopping", "app_image": "android-shop-v1"}],
            "name": "shopping baseline",
            "trials_per_task": 3,
            "max_steps": 2,
            "seed": 7,
        }
        status, _, payload = call(self.app, "POST", "/api/v1/evaluations", body, bearer(**{"Idempotency-Key": "ev-1"}))
        self.assertEqual(status, 201)
        created = json.loads(payload)
        self.assertEqual(created["name"], "shopping baseline")
        eval_id = created["eval_id"]
        replay = call(self.app, "POST", "/api/v1/evaluations", body, bearer(**{"Idempotency-Key": "ev-1"}))
        self.assertEqual((replay[0], json.loads(replay[2])["eval_id"]), (200, eval_id))
        conflict = call(self.app, "POST", "/api/v1/evaluations", {**body, "seed": 8}, bearer(**{"Idempotency-Key": "ev-1"}))
        self.assertEqual(conflict[0], 409)
        missing = call(self.app, "POST", "/api/v1/evaluations", {**body, "model_versions": ["nope"]},
                       bearer(**{"Idempotency-Key": "ev-2"}))
        self.assertEqual(missing[0], 404)

        with connect(self.settings) as connection:
            rows = connection.execute(
                "SELECT policy_version, seed, instruction, priority FROM tasks WHERE eval_id = %s ORDER BY policy_version, seed",
                (eval_id,),
            ).fetchall()
        self.assertEqual([(r["policy_version"], r["seed"]) for r in rows],
                         [("base-v1", 7), ("base-v1", 8), ("base-v1", 9), ("grpo-v1", 7), ("grpo-v1", 8), ("grpo-v1", 9)])
        self.assertIn("Buy the Blue Widget", rows[0]["instruction"])
        listed = json.loads(call(self.app, "GET", "/api/v1/evaluations", headers=bearer())[2])
        listed_evaluation = next(item for item in listed if item["eval_id"] == eval_id)
        self.assertEqual((listed_evaluation["name"], listed_evaluation["runtime_backend"]), ("shopping baseline", "firecracker"))

        self.drain()
        _, _, payload = call(self.app, "GET", f"/api/v1/evaluations/{eval_id}", headers=bearer())
        evaluation = json.loads(payload)
        self.assertEqual((evaluation["name"], evaluation["runtime_backend"]), ("shopping baseline", "firecracker"))
        self.assertEqual(evaluation["status"], "FINISHED")
        for summary in evaluation["summary"]:
            self.assertEqual((summary["scored"], summary["successes"], summary["success_rate"]), (3, 3, 1.0))
            self.assertEqual(summary["format_rate"], 1.0)
            self.assertEqual((summary["tasks_scored"], summary["tasks_passed"], summary["pass_at_k"]), (1, 1, 1.0))

        # An infrastructure error is rerun with the same seed and counts once, by its last attempt.
        retry = lambda: json.loads(call(self.app, "POST", f"/api/v1/evaluations/{eval_id}/retry", headers=bearer())[2])
        self.assertEqual(retry()["retried_trials"], 0)
        with connect(self.settings) as connection:
            failed = connection.execute(
                "SELECT task_id FROM tasks WHERE eval_id = %s AND policy_version = 'base-v1' AND seed = 8", (eval_id,)
            ).fetchone()["task_id"]
            connection.execute("UPDATE tasks SET status = 'FAILED', updated_at = CURRENT_TIMESTAMP WHERE task_id = %s",
                               (failed,))
            connection.execute("UPDATE episodes SET result = %s WHERE task_id = %s",
                               (json.dumps({"error": "H800 model service was unavailable for 1800s"}), failed))
            self.assertEqual(len(ConsoleStore(connection).retry_errored_trials()), 0)  # First backoff is pending.
            connection.execute("UPDATE tasks SET updated_at = CURRENT_TIMESTAMP - interval '20 minutes' WHERE task_id = %s",
                               (failed,))
            circuit = ConsoleStore(connection)
            circuit._infrastructure_circuit_open = MagicMock(return_value=True)
            self.assertEqual(circuit.retry_errored_trials(), [])  # A shared outage pauses automatic retries.
            self.assertEqual(len(ConsoleStore(connection).retry_errored_trials()), 1)  # Due after backoff.
        self.assertEqual(retry()["retried_trials"], 0)  # The rerun is still queued.
        rerun = json.loads(call(self.app, "GET", f"/api/v1/evaluations/{eval_id}", headers=bearer())[2])
        self.assertEqual(rerun["status"], "RUNNING")
        self.assertEqual(rerun["summary"][0]["trials"], 3)
        self.assertEqual([(t["seed"], t["attempts"]) for t in rerun["trials"] if t["policy_version"] == "base-v1"],
                         [(7, 1), (8, 2), (9, 1)])
        # The scheduler stops at six attempts; an explicit console retry can still recover a persistent error.
        with connect(self.settings) as connection:
            for automatic_retries in (1, 1, 1, 1, 0):
                failed = connection.execute(
                    """SELECT task_id FROM tasks WHERE eval_id = %s AND policy_version = 'base-v1' AND seed = 8
                       ORDER BY created_at DESC LIMIT 1""", (eval_id,),
                ).fetchone()["task_id"]
                connection.execute("UPDATE tasks SET status = 'FAILED', updated_at = CURRENT_TIMESTAMP WHERE task_id = %s",
                                   (failed,))
                connection.execute("UPDATE episodes SET result = %s WHERE task_id = %s",
                                   (json.dumps({"error": "sandbox network unavailable"}), failed))
                connection.execute("UPDATE tasks SET updated_at = CURRENT_TIMESTAMP - interval '20 minutes' WHERE task_id = %s",
                                   (failed,))
                self.assertEqual(len(ConsoleStore(connection).retry_errored_trials()), automatic_retries)
                connection.commit()  # Production retries arrive in separate transactions with fresh timestamps.
        self.assertEqual(retry()["retried_trials"], 1)
        self.drain()
        rerun = json.loads(call(self.app, "GET", f"/api/v1/evaluations/{eval_id}", headers=bearer())[2])
        self.assertEqual([(t["seed"], t["attempts"]) for t in rerun["trials"] if t["policy_version"] == "base-v1"],
                         [(7, 1), (8, 7), (9, 1)])
        self.assertEqual((rerun["status"], rerun["summary"][0]["successes"], rerun["summary"][0]["scored"]),
                         ("FINISHED", 3, 3))
        # A trial canceled because its model pod died is rerun by an explicit retry; a user cancellation is not.
        with connect(self.settings) as connection:
            for seed, reason in ((7, "h800_model_service_failed: sglang exited with status -9"), (9, "evaluation_canceled")):
                connection.execute(
                    """UPDATE episodes SET status = 'CANCELED', cancel_reason = %s WHERE task_id =
                       (SELECT task_id FROM tasks WHERE eval_id = %s AND policy_version = 'grpo-v1' AND seed = %s)""",
                    (reason, eval_id, seed))
                connection.execute("UPDATE tasks SET status = 'CANCELED' WHERE eval_id = %s AND policy_version = 'grpo-v1'"
                                   " AND seed = %s", (eval_id, seed))
            self.assertEqual(ConsoleStore(connection).retry_errored_trials(), [])  # The sweep leaves cancellations.
            connection.commit()
        self.assertEqual(retry()["retried_trials"], 1)
        self.drain()
        rerun = json.loads(call(self.app, "GET", f"/api/v1/evaluations/{eval_id}", headers=bearer())[2])
        self.assertEqual([(t["seed"], t["attempts"], t["outcome"]) for t in rerun["trials"] if t["policy_version"] == "grpo-v1"],
                         [(7, 2, "success"), (8, 1, "success"), (9, 1, "canceled")])
        listed = json.loads(call(self.app, "GET", "/api/v1/evaluations", headers=bearer())[2])
        self.assertEqual(next(e for e in listed if e["eval_id"] == eval_id)["trials"], 6)
        episode_id = evaluation["trials"][0]["episode_id"]
        _, _, payload = call(self.app, "GET", f"/api/v1/episodes/{episode_id}", headers=bearer())
        episode = json.loads(payload)
        self.assertEqual(episode["outcome"], "success")
        self.assertEqual(episode["steps"][0]["model_output"]["model_version"], episode["policy_version"])
        self.assertNotIn("image_uri", json.dumps(episode))

    def test_training_run_runtime_backend_survives_claim(self) -> None:
        run_body = {
            "algorithm": "grpo",
            "base_model": "base-v1",
            "environment_version": "android-firecracker-v1",
            "reward_version": "android-task-v1",
            "runtime_backend": "firecracker",
            "config": {"tasks": [{"task_type": "shopping", "app_image": "android-shop-v1"}]},
        }
        status, _, payload = call(
            self.app,
            "POST",
            "/api/v1/training/runs",
            run_body,
            bearer(**{"Idempotency-Key": "firecracker-run"}),
        )
        self.assertEqual(status, 201)
        run = json.loads(payload)
        self.assertEqual(run["runtime_backend"], "firecracker")
        claimed = json.loads(call(self.app, "POST", "/internal/v1/training/claim", headers=bearer())[2])["run"]
        self.assertEqual(claimed["runtime_backend"], "firecracker")

    def test_h800_runs_run_concurrently(self) -> None:
        with connect(self.settings) as connection:
            RegistryStore(connection).register_dataset(DatasetRequest(
                dataset_version="data-v1", source="file:///data.jsonl", schema_version="android-sft-v1", sample_count=1))
        body = {"algorithm": "sft", "base_model": "base-v1", "dataset_version": "data-v1",
                "environment_version": "env", "reward_version": "reward", "config": {"accelerator": "h800"}}
        ids = []
        for key in ("h800-a", "h800-b"):
            status, _, payload = call(self.app, "POST", "/api/v1/training/runs", body, bearer(**{"Idempotency-Key": key}))
            self.assertEqual(status, 201)
            ids.append(json.loads(payload)["run_id"])
        # run_<algorithm>_<data>_<UTC+8 time>; a second run in the same second takes the next free second.
        for run_id in ids:
            self.assertRegex(run_id, r"^run_sft_data-v1_\d{8}-\d{6}$")
        self.assertNotEqual(*ids)
        retired = {**body, "config": {"accelerator": "4090"}}
        self.assertEqual(call(self.app, "POST", "/api/v1/training/runs", retired, bearer(**{"Idempotency-Key": "4090"}))[0], 422)
        default = {**body, "config": {}}
        self.assertEqual(call(self.app, "POST", "/api/v1/training/runs", default, bearer(**{"Idempotency-Key": "h800-c"}))[0], 201)
        claim = lambda: json.loads(call(self.app, "POST", "/internal/v1/training/claim", headers=bearer())[2])["run"]
        self.assertEqual([claim()["config"]["accelerator"] for _ in range(3)], ["h800"] * 3)
        self.assertIsNone(claim())
        grpo = {**body, "algorithm": "grpo"}
        self.assertEqual(call(self.app, "POST", "/api/v1/training/runs", grpo, bearer(**{"Idempotency-Key": "grpo"}))[0], 201)
        self.assertEqual(claim()["algorithm"], "grpo")

    def test_dataset_rows_images_and_task_details_are_browsable(self) -> None:
        png = b"\x89PNG\r\n\x1a\n" + b"".join(
            len(data).to_bytes(4, "big") + kind + data + zlib.crc32(kind + data).to_bytes(4, "big")
            for kind, data in ((b"IHDR", b"\x00\x00\x00\x01\x00\x00\x00\x01\x08\x00\x00\x00\x00"), (b"IDAT", b"x"), (b"IEND", b"")))
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "0.png").write_bytes(png)
            rows = [{"id": f"r{i}", "image": f"{tmp}/0.png", "conversations": []} for i in range(3)]
            (Path(tmp) / "train.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            with connect(self.settings) as connection:
                RegistryStore(connection).register_dataset(DatasetRequest(
                    dataset_version="view-v1", source=Path(tmp, "train.jsonl").as_uri(),
                    schema_version="android-sft-v1", sample_count=3))
            page = json.loads(call(self.app, "GET", "/api/v1/datasets/view-v1/rows?offset=1&limit=5", headers=bearer())[2])
            self.assertEqual((page["total"], [r["id"] for r in page["rows"]], page["rows"][0]["index"]), (3, ["r1", "r2"], 1))
            status, _, payload = call(self.app, "GET", "/api/v1/datasets/view-v1/rows/2/image", headers=bearer())
            self.assertEqual((status, payload), (200, png))
            self.assertEqual(call(self.app, "GET", "/api/v1/datasets/view-v1/rows/3/image", headers=bearer())[0], 404)
            self.assertEqual(call(self.app, "GET", "/api/v1/datasets/view-v1/qc", headers=bearer())[0], 404)
            migration = {"dataset_version": "view-v1", "base": {"dataset_version": None}, "rows": 3,
                         "replay_rows": 0, "trajectory": {"schema_version": "gui-trajectory-v2"},
                         "audit": {"copies": 0}}
            (Path(tmp) / "migration.json").write_text(json.dumps(migration))
            report = json.loads(call(self.app, "GET", "/api/v1/datasets/view-v1/qc", headers=bearer())[2])
            self.assertEqual(report["trajectory"], migration["trajectory"])
            (Path(tmp) / "qc.json").write_text(json.dumps({"policy_version": "p1", "added": []}))
            qc = json.loads(call(self.app, "GET", "/api/v1/datasets/view-v1/qc", headers=bearer())[2])
            self.assertEqual(qc["migration_audit"], migration["audit"])
            self.assertEqual(qc["policy_version"], "p1")
        self.assertEqual(call(self.app, "GET", "/api/v1/teacher-data-policy", headers=bearer())[0], 404)
        self.assertEqual(call(self.app, "GET", "/api/v1/datasets/missing/rows", headers=bearer())[0], 404)
        task_set = json.loads(call(self.app, "GET", "/api/v1/task-sets/android_world-eval", headers=bearer())[2])
        self.assertEqual(len(task_set["tasks"]), 116)
        self.assertTrue(all(task["task_type"] == "android_world" for task in task_set["tasks"]))

    def test_osworld_v21_pair_waits_for_last_accepted_image_and_retries_idempotently(self):
        from alvarezgui.console_store import NodeHeartbeat
        from alvarezgui.node_agent import osworld_v2_tasks as v21

        path = f'/api/v1/task-sets/{v21.SET_NAME}'
        status, _, raw = call(self.app, 'GET', path, headers=bearer())
        self.assertEqual(status, 200)
        tasks = json.loads(raw)['tasks']
        self.assertEqual([t['app_image'] for t in tasks], list(v21.IMAGES))
        self.assertTrue(all(t['images'] == [] for t in tasks))
        body = dict(model_versions=['base-v1', 'grpo-v1'], tasks=v21.TASK_SET['tasks'],
                    seed=1000000, output_format='desktop-tool-v7')
        headers = bearer(**{'Idempotency-Key': 'v21-pair'})

        def beat(lane, images):
            with connect(self.settings) as db:
                ConsoleStore(db).heartbeat_node('v21-' + lane, NodeHeartbeat(
                    role='docker', capacity={'sandboxes': 1}, resources=dict(
                        runtime_backend='osworld', osworld_release=v21.COMMIT,
                        osworld_v21_lane=lane, osworld_images=sorted(images))))

        # Even if an offline worker advertises all images it cannot fill an online gap.
        beat('offline', v21.IMAGES)
        beat('online', v21.ONLINE - {v21.PREFIX + '011'})
        status, _, raw = call(self.app, 'POST', '/api/v1/evaluations', body, headers)
        self.assertEqual(status, 409, raw)
        self.assertIn(' 1 题', json.loads(raw)['detail'])
        with connect(self.settings) as db:
            for table in ('evaluations', 'tasks', 'episodes'):
                self.assertIsNone(db.execute(f'SELECT 1 FROM {table} LIMIT 1').fetchone())
        beat('online', v21.ONLINE)
        status, _, raw = call(self.app, 'POST', '/api/v1/evaluations', body, headers)
        self.assertEqual(status, 201, raw)
        eid = json.loads(raw)['eval_id']
        status, _, raw = call(self.app, 'POST', '/api/v1/evaluations', body, headers)
        self.assertEqual(status, 200, raw)
        self.assertEqual(json.loads(raw)['eval_id'], eid)
        with connect(self.settings) as db:
            trials = db.execute('SELECT policy_version, app_image, max_steps, seed FROM tasks WHERE eval_id=%s',
                                (eid,)).fetchall()
        self.assertCountEqual([(t['policy_version'], t['app_image'], t['max_steps'], t['seed']) for t in trials],
                              [(v, i, 200, 1000000) for v in body['model_versions'] for i in v21.IMAGES])

    def test_task_set_detail_shows_task_images_through_the_control_plane(self) -> None:
        from alvarezgui.node_agent.android_tasks import TASK_SETS

        with tempfile.TemporaryDirectory() as tmp:
            tasks = Path(tmp, "tasks", "domain")
            tasks.mkdir(parents=True)
            (tasks / "task1.json").write_text(json.dumps({
                "instruction": "Set the image to Palette-Based.",
                "config": [{"type": "download", "parameters": {"files": [
                    {"url": "https://huggingface.co/x/computer.png", "path": "/home/user/computer.png"},
                    {"url": "https://huggingface.co/x/notes.txt", "path": "/home/user/notes.txt"}]}}],
                "evaluator": {"func": "exact_match", "result": "a", "expected": "b"}}))
            # Same variable the runtime reads (osworld_tasks.tasks_dir), so the console shows what runs.
            env = patch.dict("os.environ", {"ALVAREZ_OSWORLD_TASKS_DIR": str(tasks.parent)})
            env.start()
            self.addCleanup(env.stop)
            app = create_app(self.settings.model_copy(update={"data_dir": Path(tmp, "data")}))
            TASK_SETS["osworld-images-test"] = {"label": "图", "purpose": "eval", "tasks": [
                {"task_type": "osworld", "app_image": "osworld:domain/task1"}]}
            self.addCleanup(TASK_SETS.pop, "osworld-images-test", None)
            detail = json.loads(call(app, "GET", "/api/v1/task-sets/osworld-images-test", headers=bearer())[2])
            self.assertEqual(detail["tasks"][0]["instruction"], "Set the image to Palette-Based.")
            self.assertEqual(detail["tasks"][0]["images"], ["https://huggingface.co/x/computer.png"])

            png = b"\x89PNG\r\n\x1a\n"
            response = MagicMock()
            response.__enter__.return_value.read.return_value = png
            opener = MagicMock()
            opener.open.return_value = response
            with patch("alvarezgui.app.build_opener", return_value=opener):
                status, headers, payload = call(
                    app, "GET", "/api/v1/task-sets/osworld-images-test/tasks/0/images/0", headers=bearer())
            self.assertEqual((status, payload, headers["content-type"]), (200, png, "image/png"))
            opener.open.assert_called_once_with("https://huggingface.co/x/computer.png", timeout=30)
            # Cached: a second request is served without touching the network.
            opener.open.reset_mock()
            self.assertEqual(call(app, "GET", "/api/v1/task-sets/osworld-images-test/tasks/0/images/0",
                                  headers=bearer())[0], 200)
            opener.open.assert_not_called()
            self.assertEqual(call(app, "GET", "/api/v1/task-sets/osworld-images-test/tasks/1/images/0",
                                  headers=bearer())[0], 404)
            self.assertEqual(call(app, "GET", "/api/v1/task-sets/osworld-images-test/tasks/0/images/1",
                                  headers=bearer())[0], 404)

    def test_dataset_and_task_set_download_upload_delete_round_trip(self) -> None:
        def multipart(fields: dict[str, str], filename: str, payload: bytes):
            boundary = uuid.uuid4().hex
            parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
                     for k, v in fields.items()]
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
                         f"Content-Type: application/octet-stream\r\n\r\n".encode() + payload + b"\r\n")
            return b"".join(parts) + f"--{boundary}--\r\n".encode(), bearer(**{
                "Content-Type": f"multipart/form-data; boundary={boundary}"})

        with tempfile.TemporaryDirectory() as tmp, patch("alvarezgui.app.DATASET_ROOT", Path(tmp, "datasets")):
            app = create_app(self.settings.model_copy(update={"data_dir": Path(tmp)}))
            png = b"\x89PNG\r\n\x1a\n" + b"".join(
                len(data).to_bytes(4, "big") + kind + data + zlib.crc32(kind + data).to_bytes(4, "big")
                for kind, data in ((b"IHDR", b"\x00\x00\x00\x01\x00\x00\x00\x01\x08\x00\x00\x00\x00"),
                                   (b"IDAT", b"x"), (b"IEND", b"")))
            (Path(tmp) / "a.png").write_bytes(png)
            rows = [{"id": f"r{i}", "episode_id": "e", "group_id": "g", "step_id": i, "image": f"{tmp}/a.png",
                     "conversations": [{"role": "user", "content": "<image>\nDo the next action."},
                                       {"role": "assistant", "content": '{"type":"back"}'}],
                     "reward": {"total": 1.0}, "done": i == 1} for i in range(2)]
            (Path(tmp) / "src.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            with connect(self.settings) as connection:
                RegistryStore(connection).register_dataset(DatasetRequest(
                    dataset_version="src-v1", source=Path(tmp, "src.jsonl").as_uri(), schema_version="s", sample_count=2))
            status, _, archive = call(app, "GET", "/api/v1/datasets/src-v1/download", headers=bearer())
            with zipfile.ZipFile(io.BytesIO(archive)) as zipped:  # The shared image is stored once.
                self.assertEqual((status, sorted(zipped.namelist()), zipped.read("images/0.png")),
                                 (200, ["images/0.png", "rows.jsonl"], png))
            status, _, _ = call(app, "POST", "/api/v1/datasets/upload",
                                *multipart({"dataset_version": "../escape"}, "d.zip", archive))
            self.assertEqual(status, 422)
            body, headers = multipart({"dataset_version": "copy-v1", "schema_version": "s"}, "d.zip", archive)
            status, _, result = call(app, "POST", "/api/v1/datasets/upload", body, headers)
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(result)["schema_version"], "s")
            self.assertEqual(json.loads(result)["output_format"], "action-v1")
            self.assertEqual(call(app, "POST", "/api/v1/datasets/upload", body, headers)[0], 409)
            thought = [{**row, "output_format": "thought-action-v1",
                        "conversations": [row["conversations"][0], {"role": "assistant",
                            "content": '{"thought":"Go back","type":"back"}'}]} for row in rows]
            body, headers = multipart({"dataset_version": "thought-v1"}, "thought.jsonl",
                                      "".join(json.dumps(row) + "\n" for row in thought).encode())
            status, _, result = call(app, "POST", "/api/v1/datasets/upload", body, headers)
            self.assertEqual(status, 200, result)
            datasets = {d["dataset_version"]: d for d in json.loads(
                call(app, "GET", "/api/v1/catalog", headers=bearer())[2])["datasets"]}
            self.assertEqual(datasets["thought-v1"]["schema_version"], "android-sft-v1")
            self.assertEqual(datasets["thought-v1"]["output_format"], "thought-action-v1")
            self.assertIsNone(datasets["src-v1"]["output_format"])
            page = json.loads(call(app, "GET", "/api/v1/datasets/copy-v1/rows", headers=bearer())[2])
            image = Path(tmp, "datasets/copy-v1/images/0.png")
            self.assertEqual(([r["image"] for r in page["rows"]], image.read_bytes()), ([str(image)] * 2, png))
            # Rows are checked with the trainer's rules before anything is registered.
            broken = [{**rows[0], "conversations": []}, {k: v for k, v in rows[1].items() if k != "reward"}]
            body, headers = multipart({"dataset_version": "broken-v1"}, "d.jsonl",
                                      "".join(json.dumps(r) + "\n" for r in broken).encode())
            status, _, payload = call(app, "POST", "/api/v1/datasets/upload", body, headers)
            detail = json.loads(payload)["detail"]
            self.assertEqual((status, "line 1: final turns" in detail, "line 2: missing reward" in detail), (422, True, True))
            self.assertFalse(Path(tmp, "datasets/broken-v1").exists())
            leak = [{**rows[0], "app_image": "android_world:MarkorCreateFolder:1000000"}]
            body, headers = multipart({"dataset_version": "leak-v1"}, "d.jsonl", (json.dumps(leak[0]) + "\n").encode())
            self.assertIn("evaluation seed", json.loads(call(app, "POST", "/api/v1/datasets/upload", body, headers)[2])["detail"])
            self.assertEqual(call(app, "DELETE", "/api/v1/datasets/copy-v1", headers=bearer())[0], 200)
            self.assertFalse(Path(tmp, "datasets/copy-v1").exists())
            self.assertEqual(call(app, "DELETE", "/api/v1/datasets/src-v1", headers=bearer())[0], 200)
            self.assertTrue(Path(tmp, "src.jsonl").exists())  # Not an upload: its files stay.

            status, _, exported = call(app, "GET", "/api/v1/task-sets/android_world-eval/download", headers=bearer())
            self.assertEqual((status, len(json.loads(exported)["tasks"])), (200, 116))
            body, headers = multipart({"name": "mine", "label": "my set", "purpose": "eval"}, "t.json", exported)
            self.assertEqual(call(app, "POST", "/api/v1/task-sets/upload", body, headers)[0], 200)
            sets = {s["name"]: s for s in json.loads(call(app, "GET", "/api/v1/catalog", headers=bearer())[2])["task_sets"]}
            self.assertEqual((len(sets["mine"]["tasks"]), sets["mine"]["custom"]), (116, True))
            self.assertTrue(Path(tmp, "task-sets/mine.json").is_file())  # Reloaded by create_app after a restart.
            bad, headers = multipart({"name": "bad", "label": "x", "purpose": "eval"}, "t.json",
                                     b'[{"task_type": "nope", "app_image": "nope"}]')
            self.assertEqual(call(app, "POST", "/api/v1/task-sets/upload", bad, headers)[0], 422)
            # A new seed is a new task of the same kind; seeds must match the purpose's range.
            leak, headers = multipart({"name": "leak", "label": "x", "purpose": "train"}, "t.json",
                                      b'[{"task_type": "android_world", "app_image": "android_world:MarkorCreateFolder:1000000"}]')
            self.assertEqual(call(app, "POST", "/api/v1/task-sets/upload", leak, headers)[0], 422)
            fresh, headers = multipart({"name": "fresh", "label": "x", "purpose": "train"}, "t.json",
                                       b'[{"task_type": "android_world", "app_image": "android_world:MarkorCreateFolder:7"}]')
            self.assertEqual(call(app, "POST", "/api/v1/task-sets/upload", fresh, headers)[0], 200)
            detail = json.loads(call(app, "GET", "/api/v1/task-sets/fresh", headers=bearer())[2])
            self.assertIn("folder_7", detail["tasks"][0]["instruction"])
            self.assertEqual(call(app, "DELETE", "/api/v1/task-sets/fresh", headers=bearer())[0], 200)
            self.assertEqual(call(app, "DELETE", "/api/v1/task-sets/android_world-eval", headers=bearer())[0], 409)
            self.assertEqual(call(app, "DELETE", "/api/v1/task-sets/mine", headers=bearer())[0], 200)
            self.assertFalse(Path(tmp, "task-sets/mine.json").exists())

    def test_adapters_are_managed_but_cannot_start_training_evaluation_or_rsi(self) -> None:
        with connect(self.settings) as connection:
            store = RegistryStore(connection)
            store.register_dataset(DatasetRequest(
                dataset_version="data-v1", source="file:///data.jsonl", schema_version="android-sft-v1", sample_count=1))
            store.register_model(ModelVersionRequest(version="lora-v1", base_model="base-v1",
                                                     checkpoint_uri="file:///models/adapter",
                                                     metrics={"finetuning_method": "lora"}))
        catalog = json.loads(call(self.app, "GET", "/api/v1/catalog", headers=bearer())[2])
        self.assertEqual({m["version"]: m["adapter"] for m in catalog["model_versions"]},
                         {"base-v1": False, "grpo-v1": False, "lora-v1": True})
        self.assertEqual(len(next(s for s in catalog["task_sets"] if s["name"] == "android_world-train")["tasks"]), 95)
        tasks = [{"task_type": "shopping", "app_image": "android-shop-v1"}]
        create = lambda body, key: call(self.app, "POST", "/api/v1/training/runs", {
            "environment_version": "env", "reward_version": "reward", **body}, bearer(**{"Idempotency-Key": key}))
        for key, body in (("grpo", {"algorithm": "grpo", "base_model": "lora-v1", "config": {"tasks": tasks}}),
                          ("full-sft", {"algorithm": "sft", "base_model": "lora-v1", "dataset_version": "data-v1"})):
            with self.subTest(key):
                status, _, payload = create(body, key)
                self.assertEqual(status, 422)
                self.assertIn(body["base_model"], json.loads(payload)["detail"])
        with connect(self.settings) as connection:
            self.assertEqual(connection.execute("SELECT count(*) AS n FROM training_runs").fetchone()["n"], 0)
        lora_sft = {"algorithm": "sft", "base_model": "lora-v1", "dataset_version": "data-v1",
                    "config": {"finetuning_method": "lora"}}
        self.assertEqual(create(lora_sft, "lora-sft")[0], 422)
        with connect(self.settings) as connection:
            RegistryStore(connection).register_model(ModelVersionRequest(
                version="full-v1", base_model="lora-v1", checkpoint_uri="file:///models/full",
                metrics={"merged_from": "lora-v1"}))
        merged = dict(lora_sft, base_model="full-v1")
        self.assertEqual(create(dict(merged, config={"eval_baseline": "lora-v1"}), "baseline")[0], 422)
        merged["config"] = {"finetuning_method": "lora", "eval_baseline": "full-v1"}
        status, _, payload = create(merged, "merged-sft")
        self.assertEqual(status, 201)
        self.assertNotIn("continuation_adapter", json.loads(payload))
        claimed = json.loads(call(self.app, "POST", "/internal/v1/training/claim", headers=bearer())[2])["run"]
        self.assertEqual(claimed["base_model"], "full-v1")
        self.assertEqual(claimed["config"]["eval_baseline"], "full-v1")
        self.assertEqual(claimed["base_model_checkpoint_uri"], "file:///models/full")
        self.assertEqual(claimed["continuation_adapter"], {"version": "lora-v1", "checkpoint_uri": "file:///models/adapter"})
        for versions in (["lora-v1"], ["full-v1", "lora-v1"]):
            status, _, payload = call(self.app, "POST", "/api/v1/evaluations",
                                      {"model_versions": versions, "tasks": tasks},
                                      bearer(**{"Idempotency-Key": "adapter-eval"}))
            self.assertEqual(status, 422)
            self.assertIn("lora-v1", json.loads(payload)["detail"])
        with connect(self.settings) as connection:
            self.assertEqual(connection.execute("SELECT count(*) AS n FROM evaluations").fetchone()["n"], 0)
            self.assertEqual(connection.execute("SELECT count(*) AS n FROM training_runs").fetchone()["n"], 1)
        status, _, payload = call(self.app, "POST", "/api/v1/evaluations",
                                  {"model_versions": ["full-v1"], "tasks": tasks, "step_budget": "official",
                                   "trials_per_task": 4}, bearer(**{"Idempotency-Key": "full-eval"}))
        self.assertEqual(status, 201)
        eval_id = json.loads(payload)["eval_id"]
        # Simulate an old evaluation that used an adapter before this restriction was introduced.
        with connect(self.settings) as connection:
            connection.execute("UPDATE evaluations SET model_versions = %s::jsonb WHERE eval_id = %s",
                               (json.dumps(["lora-v1"]), eval_id))
            connection.execute("UPDATE tasks SET policy_version = 'lora-v1', status = 'FAILED' WHERE eval_id = %s",
                               (eval_id,))
            self.assertEqual(ConsoleStore(connection).retry_errored_trials(eval_id), [])
        status, _, payload = call(self.app, "POST", "/api/v1/rsi/rounds",
                                  {"base_version": "lora-v1", "prev_eval_id": eval_id, "auto_diagnose": False}, bearer())
        self.assertEqual(status, 422)
        self.assertIn("lora-v1", json.loads(payload)["detail"])

    def test_training_claim_only_resolves_lora_sft_and_fails_closed_on_missing_source(self) -> None:
        with connect(self.settings) as db:
            store = RegistryStore(db)
            store.register_dataset(DatasetRequest(dataset_version="data", source="file:///data.jsonl",
                                                  schema_version="android-sft-v1", sample_count=1))
            store.register_model(ModelVersionRequest(version="source", base_model="base-v1",
                                                     checkpoint_uri="file:///models/source",
                                                     metrics={"finetuning_method": "lora"}))
            store.register_model(ModelVersionRequest(version="custom", base_model="source",
                                                     metrics={"merged_from": "source"}))
            def submit(key, base, method):
                return store.create_training_run(TrainingRunRequest(
                    algorithm="sft", base_model=base, dataset_version="data", environment_version="env",
                    reward_version="reward", config=TrainingConfig(finetuning_method=method)), key)[0]

            submit("fresh", "base-v1", "lora")
            self.assertIsNone(store.claim_next_training_run().get("continuation_adapter"))
            submit("full", "custom", "full")
            self.assertIsNone(store.claim_next_training_run().get("continuation_adapter"))
            queued = submit("queued", "custom", "lora")
            db.execute("UPDATE model_versions SET status = 'RETIRED' WHERE version = 'source'")
            self.assertIsNone(store.claim_next_training_run())
            self.assertEqual(store.get_training_run(queued["run_id"])["status"], "FAILED")
            from alvarezgui.registry import IncompatibleBaseModelError
            with self.assertRaisesRegex(IncompatibleBaseModelError, "source"):
                submit("unavailable", "custom", "lora")

    def test_merge_queues_an_h800_job_for_the_launcher(self) -> None:
        memory = dict(output_format='thought-memory-action-v2', memory_profile='structured-v3', eval_memory_compat='flat-set-v1')
        with connect(self.settings) as connection:
            RegistryStore(connection).register_model(ModelVersionRequest(
                version="lora-v1", base_model="base-v1", status="READY",
                metrics={**memory, "finetuning_method": "lora", "visual_views": "full", "loss": 0.1}))
        merge = lambda version, target=None: call(self.app, "POST", f"/api/v1/model-versions/{version}/merge",
                                                  {"target_version": target}, bearer())
        with tempfile.TemporaryDirectory() as directory, patch("alvarezgui.app.CFS_ROOT", Path(directory)):
            for version, target, code in (("base-v1", None, "NOT_ADAPTER"), ("lora-v1", "grpo-v1", "MODEL_EXISTS")):
                status, _, payload = merge(version, target)
                self.assertEqual((status, json.loads(payload)["detail"]["code"]), (409, code))
            self.assertEqual(merge("lora-v1", "../escape")[0], 422)
            status, _, payload = merge("lora-v1")
            self.assertEqual((status, json.loads(payload)["version"]), (202, "lora-v1-merged"))
            request = json.loads(Path(directory, "alvarez-merges/lora-v1-merged/request.json").read_text())
            self.assertEqual(request, {"version": "lora-v1", "target": "lora-v1-merged",
                                       "metrics": {**memory, "visual_views": "full", "merged_from": "lora-v1"}})
            status, _, payload = merge("lora-v1")
            self.assertEqual((status, json.loads(payload)["detail"]["code"]), (409, "MERGE_PENDING"))

    def test_catalog_exposes_configured_docker_runtime_for_training(self) -> None:
        settings = self.settings.model_copy(update={"runtime_backend": "emulator"})
        catalog = json.loads(call(create_app(settings), "GET", "/api/v1/catalog", headers=bearer())[2])
        self.assertIn("adaptive", catalog["sft_sampling_modes"])
        self.assertEqual(catalog["runtime_backend"], "emulator")
        self.assertEqual(catalog["runtime_backends"], ["emulator"])

    def test_docker_training_run_is_persisted_and_claimable(self) -> None:
        run_body = {
            "algorithm": "grpo",
            "base_model": "base-v1",
            "environment_version": "android-docker-v1",
            "reward_version": "android-task-v1",
            "runtime_backend": "emulator",
            "config": {"tasks": [{"task_type": "shopping", "app_image": "android-shop-v1"}]},
        }
        status, _, payload = call(
            self.app,
            "POST",
            "/api/v1/training/runs",
            run_body,
            bearer(**{"Idempotency-Key": "docker-run"}),
        )
        self.assertEqual(status, 201)
        run = json.loads(payload)
        self.assertEqual(run["runtime_backend"], "emulator")
        claimed = json.loads(call(self.app, "POST", "/internal/v1/training/claim", headers=bearer())[2])["run"]
        self.assertEqual((claimed["run_id"], claimed["runtime_backend"]), (run["run_id"], "emulator"))

    def test_fake_runtime_requests_are_rejected(self) -> None:
        run_body = {
            "algorithm": "grpo",
            "base_model": "base-v1",
            "environment_version": "android-fake-v1",
            "reward_version": "android-task-v1",
            "runtime_backend": "fake",
            "config": {"tasks": [{"task_type": "shopping", "app_image": "android-shop-v1"}]},
        }
        self.assertEqual(
            call(self.app, "POST", "/api/v1/training/runs", run_body,
                 bearer(**{"Idempotency-Key": "fake-run"}))[0],
            422,
        )
        evaluation = {
            "model_versions": ["base-v1"],
            "tasks": [{"task_type": "shopping", "app_image": "android-shop-v1"}],
            "runtime_backend": "fake",
        }
        self.assertEqual(
            call(self.app, "POST", "/api/v1/evaluations", evaluation,
                 bearer(**{"Idempotency-Key": "fake-evaluation"}))[0],
            422,
        )

    def test_legacy_evaluation_fingerprint_replays_after_runtime_field_addition(self) -> None:
        body = {
            "model_versions": ["base-v1"],
            "tasks": [{"task_type": "shopping", "app_image": "android-shop-v1"}],
        }
        status, _, payload = call(
            self.app, "POST", "/api/v1/evaluations", body,
            bearer(**{"Idempotency-Key": "legacy-evaluation"}),
        )
        self.assertEqual(status, 201)
        evaluation = EvaluationRequest(**body).model_dump(mode="json")
        evaluation.pop("runtime_backend")
        evaluation.pop("accelerator")
        evaluation.pop("output_format")
        evaluation.pop("step_budget")  # added 12-16; a legacy request never carried it
        evaluation.pop("home_open_app_versions")
        legacy_fingerprint = hashlib.sha256(json.dumps(evaluation, sort_keys=True).encode()).hexdigest()
        eval_id = json.loads(payload)["eval_id"]
        with connect(self.settings) as connection:
            connection.execute(
                "UPDATE evaluations SET request_fingerprint = %s WHERE eval_id = %s",
                (legacy_fingerprint, eval_id),
            )
        replay = call(
            self.app, "POST", "/api/v1/evaluations", body,
            bearer(**{"Idempotency-Key": "legacy-evaluation"}),
        )
        self.assertEqual((replay[0], json.loads(replay[2])["eval_id"]), (200, eval_id))

    def test_historical_fake_run_is_readable_but_cannot_create_work(self) -> None:
        run_id = "run_historical_fake"
        with connect(self.settings) as connection:
            connection.execute(
                """
                INSERT INTO training_runs (
                    run_id, algorithm, base_model, dataset_version, environment_version,
                    reward_version, runtime_backend, config, status, idempotency_key,
                    request_fingerprint
                ) VALUES (%s, 'grpo', 'base-v1', NULL, 'android-fake-v1', 'android-task-v1',
                          'fake', %s, 'SUCCEEDED', %s, %s)
                """,
                (run_id, json.dumps({"tasks": [{"task_type": "shopping", "app_image": "android-shop-v1"}]}),
                 "historical-fake-key", "0" * 64),
            )
        status, _, payload = call(self.app, "GET", f"/api/v1/training/runs/{run_id}", headers=bearer())
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(payload)["runtime_backend"], "fake")
        rollout = {
            "round": 0,
            "policy_version": "grpo-v1",
            "group_size": 2,
            "max_steps": 1,
            "temperature": 0,
            "groups": [{"group_id": "historical", "task": {"task_type": "shopping", "app_image": "android-shop-v1"}}],
        }
        self.assertEqual(
            call(self.app, "POST", f"/internal/v1/training/runs/{run_id}/rollouts", rollout, headers=bearer())[0],
            409,
        )
        evaluation = {
            "model_versions": ["base-v1"],
            "tasks": [{"task_type": "shopping", "app_image": "android-shop-v1"}],
            "run_id": run_id,
        }
        self.assertEqual(
            call(self.app, "POST", "/api/v1/evaluations", evaluation,
                 bearer(**{"Idempotency-Key": "historical-fake-evaluation"}))[0],
            409,
        )

    def test_android_world_home_arm_is_persisted_and_retried(self):
        from alvarezgui.task_store import AW_HOME_GROUP

        body = {"model_versions": ["base-v1", "grpo-v1"], "home_open_app_versions": ["grpo-v1"],
                "tasks": [{"task_type": "android_world", "app_image": "android_world:SimpleSmsSend:1000000"}]}
        with connect(self.settings) as db:
            store = ConsoleStore(db)
            ev, _ = store.create_evaluation(EvaluationRequest(**body), "ac")
            trials = store.get_evaluation(ev["eval_id"])["trials"]
            for trial in trials:
                ctx = TaskStore(db).get_execution_context(trial["task_id"], trial["episode_id"])
                self.assertEqual(ctx["group_id"], AW_HOME_GROUP if ctx["policy_version"] == "grpo-v1" else None)
            db.execute("UPDATE tasks SET status='FAILED' WHERE eval_id=%s", (ev["eval_id"],))
            self.assertEqual(len(store.retry_errored_trials(ev["eval_id"])), 2)
            rows = db.execute("SELECT policy_version,group_id FROM tasks WHERE eval_id=%s AND status='QUEUED'",
                              (ev["eval_id"],)).fetchall()
            self.assertEqual({r['policy_version']: r['group_id'] for r in rows},
                             {'base-v1': None, 'grpo-v1': AW_HOME_GROUP})

    def test_android_world_evaluation_routes_each_trial_in_one_request(self) -> None:
        from collections import Counter
        from alvarezgui.node_agent.android_world_tasks import DOCKER_TASKS, TASK_SETS, official_max_steps

        body = {"model_versions": ["base-v1", "grpo-v1"], "tasks": TASK_SETS["android_world-eval"]["tasks"],
                "trials_per_task": 2, "step_budget": "official"}
        headers = bearer(**{"Idempotency-Key": "mixed-eval"})
        url = "/api/v1/evaluations"
        status, _, payload = call(self.app, "POST", url, body, headers)
        self.assertEqual(status, 201, payload)
        created = json.loads(payload)
        self.assertEqual(created["runtime_backend"], "mixed")
        status, _, replay = call(self.app, "POST", url, {**body, "runtime_backend": "auto"}, headers)
        self.assertEqual((status, json.loads(replay)), (200, created))
        listed = json.loads(call(self.app, "GET", url, headers=bearer())[2])[0]
        self.assertEqual((listed["runtime_backend"], listed["trials"]), ("mixed", 464))
        detail = json.loads(call(self.app, "GET", f"{url}/{created['eval_id']}", headers=bearer())[2])
        self.assertEqual(detail["runtime_backend"], "mixed")
        self.assertEqual(Counter(t["requested_runtime_backend"] for t in detail["trials"]),
                         {"firecracker": 408, "emulator": 56})
        with connect(self.settings) as db:
            rows = db.execute("SELECT app_image, runtime_backend, max_steps FROM tasks WHERE eval_id = %s",
                              (created["eval_id"],)).fetchall()
        for row in rows:
            name = row["app_image"].split(":")[1]
            self.assertEqual(row["runtime_backend"], "emulator" if name in DOCKER_TASKS else "firecracker")
            self.assertEqual(row["max_steps"], official_max_steps(name))

    def test_run_linked_evaluation_routes_independently_of_rollout_backend(self) -> None:
        run = {"algorithm": "grpo", "base_model": "base-v1", "environment_version": "env", "reward_version": "rw",
               "runtime_backend": "firecracker", "config": {"train_set": "android_world-train", "tasks_per_round": 4,
                                                            "eval_set": "android_world-eval"}}
        status, _, payload = call(self.app, "POST", "/api/v1/training/runs", run, bearer(**{"Idempotency-Key": "run"}))
        self.assertEqual(status, 201, payload)
        run = json.loads(payload)
        # Legacy agents send the training backend. Neither it nor the stored run may override the device task.
        body = {"model_versions": ["base-v1"], "run_id": run["run_id"], "runtime_backend": run["runtime_backend"],
                "tasks": run["config"]["eval_tasks"]}
        status, _, payload = call(self.app, "POST", "/api/v1/evaluations", body, bearer(**{"Idempotency-Key": "auto"}))
        self.assertEqual(status, 201, payload)
        with connect(self.settings) as db:
            rows = db.execute("SELECT runtime_backend, count(*) AS n FROM tasks WHERE eval_id = %s GROUP BY runtime_backend",
                              (json.loads(payload)["eval_id"],)).fetchall()
        self.assertEqual({r["runtime_backend"]: r["n"] for r in rows}, {"firecracker": 102, "emulator": 14})

    def test_evaluation_runtime_backend_is_persisted_on_trials(self) -> None:
        body = {
            "name": "shopping docker check",
            "model_versions": ["base-v1"],
            "tasks": [{"task_type": "shopping", "app_image": "android-shop-v1"}],
            "runtime_backend": "emulator",
        }
        status, _, payload = call(
            self.app,
            "POST",
            "/api/v1/evaluations",
            body,
            bearer(**{"Idempotency-Key": "firecracker-evaluation"}),
        )
        self.assertEqual(status, 201)
        eval_id = json.loads(payload)["eval_id"]
        with connect(self.settings) as connection:
            row = connection.execute(
                "SELECT runtime_backend FROM tasks WHERE eval_id = %s",
                (eval_id,),
            ).fetchone()
        self.assertEqual((json.loads(payload)["name"], row["runtime_backend"]), ("shopping docker check", "emulator"))

    def test_h800_evaluation_waits_for_published_endpoint_and_uses_it(self) -> None:
        body = {"model_versions": ["base-v1"], "tasks": [{"task_type": "shopping", "app_image": "android-shop-v1"}],
                "trials_per_task": 2, "accelerator": "h800"}
        eval_id = json.loads(call(self.app, "POST", "/api/v1/evaluations", body, bearer(**{"Idempotency-Key": "h1"}))[2])["eval_id"]
        retired = {**body, "accelerator": "4090"}
        self.assertEqual(call(self.app, "POST", "/api/v1/evaluations", retired, bearer(**{"Idempotency-Key": "h2"}))[0], 422)
        self.assertEqual(call(self.app, "GET", "/internal/v1/evaluations/h800")[0], 401)
        listed = json.loads(call(self.app, "GET", "/internal/v1/evaluations/h800", headers=bearer())[2])
        # output_format None: each model serves the format it was trained on (a collection run sets it).
        self.assertEqual(listed, [{"eval_id": eval_id, "model_versions": ["base-v1"], "model_endpoint": None,
                                   "output_format": None, "model_endpoints": {}, "active_versions": ["base-v1"]}])
        detail = json.loads(call(self.app, "GET", f"/api/v1/evaluations/{eval_id}", headers=bearer())[2])
        self.assertEqual((detail["accelerator"], detail["model_ready"]), ("h800", False))
        self.assertNotIn("model_token", detail)

        # Nothing is dispatched until the launcher publishes an endpoint.
        with connect(self.settings) as connection:
            self.assertIsNone(TaskStore(connection).claim_next_queued())

        for bad in ({"endpoint": "http://10.0.0.5:4321"}, {"endpoint": "file:///etc", "token": "t" * 32},
                    {"endpoint": "http://h:1/x?y", "token": "t" * 32}):
            with self.subTest(bad=bad):
                self.assertEqual(call(self.app, "PUT", f"/internal/v1/evaluations/{eval_id}/model-endpoint",
                                      bad, bearer())[0], 422)
        endpoint = {"endpoint": "http://10.0.0.5:4321", "token": "t" * 32}
        self.assertEqual(call(self.app, "PUT", "/internal/v1/evaluations/eval_missing/model-endpoint",
                              endpoint, bearer())[0], 404)
        self.assertEqual(call(self.app, "PUT", f"/internal/v1/evaluations/{eval_id}/model-endpoint",
                              endpoint, bearer())[0], 200)
        with connect(self.settings) as connection:
            store = TaskStore(connection)
            row = store.claim_next_queued()
            context = store.get_execution_context(row["task_id"], row["episode_id"])
        self.assertEqual((context["model_endpoint"], context["model_token"]), ("http://10.0.0.5:4321", "t" * 32))

        consumer = Consumer(self.settings.model_copy(update={"model_backend": "http"}), MagicMock(), self.redis,
                            consumer_name="test", stream=self.stream, group=self.group, claim_idle_ms=0)
        with patch("alvarezgui.consumer.HttpModelService") as remote, \
                patch.object(TaskStore, "mark_waiting_model", return_value=True), \
                patch.object(TaskStore, "heartbeat_lease", return_value=True), \
                patch.object(TaskStore, "validate_lease", return_value={}), \
                patch.object(TaskStore, "mark_running_after_model", return_value=True):
            remote.return_value.infer.return_value = FakeModelService().infer(InferenceRequest(
                request_id="r", model_version="base-v1", instruction="i", image_uri="memory://x"))
            consumer._next_action({**context, "current_step": 0}, {"image_uri": "memory://s"}, "s", "lease")
            remote.assert_called_once_with("http://10.0.0.5:4321", self.settings.model_request_timeout_seconds,
                                           "t" * 32)
            with self.assertRaisesRegex(Exception, "not online on H800"):
                consumer._next_action({**context, "current_step": 0, "model_endpoint": None},
                                      {"image_uri": "memory://s"}, "s", "lease")

        self.assertEqual(call(self.app, "PUT", f"/internal/v1/evaluations/{eval_id}/model-endpoint",
                              {"endpoint": None, "token": None}, bearer())[0], 200)
        status, _, payload = call(self.app, "POST", f"/internal/v1/evaluations/{eval_id}/serving-failed",
                                  {"message": "CUDA error"}, bearer())
        self.assertEqual((status, json.loads(payload)["canceled_trials"]), (200, 2))
        listed = json.loads(call(self.app, "GET", "/internal/v1/evaluations/h800", headers=bearer())[2])
        self.assertEqual(listed, [])
        with connect(self.settings) as connection:
            reasons = {r["cancel_reason"] for r in connection.execute(
                "SELECT cancel_reason FROM episodes JOIN tasks USING (task_id) WHERE eval_id = %s", (eval_id,)).fetchall()}
        self.assertEqual(reasons, {"h800_model_service_failed: CUDA error"})

    def test_h800_evaluation_model_starts_once_its_own_pod_is_published(self) -> None:
        """One pod per model: each version's trials wait for that version's endpoint only and use its token."""
        body = {"model_versions": ["base-v1", "grpo-v1"], "trials_per_task": 1, "accelerator": "h800",
                "tasks": [{"task_type": "shopping", "app_image": "android-shop-v1"}]}
        eval_id = json.loads(call(self.app, "POST", "/api/v1/evaluations", body, bearer(**{"Idempotency-Key": "pm"}))[2])["eval_id"]
        publish = lambda version, endpoint, token: call(
            self.app, "PUT", f"/internal/v1/evaluations/{eval_id}/version-endpoint",
            {"model_version": version, "endpoint": endpoint, "token": token}, bearer())
        self.assertEqual(publish("not-in-this-evaluation", "http://10.0.0.5:1", "t" * 32)[0], 404)
        self.assertEqual(publish("grpo-v1", "http://10.0.0.6:2", "c" * 32)[0], 200)
        detail = json.loads(call(self.app, "GET", f"/api/v1/evaluations/{eval_id}", headers=bearer())[2])
        self.assertEqual((detail["model_ready"], detail["ready_models"]), (False, ["grpo-v1"]))
        listed = json.loads(call(self.app, "GET", "/internal/v1/evaluations/h800", headers=bearer())[2])
        self.assertEqual(listed[0]["model_endpoints"], {"grpo-v1": "http://10.0.0.6:2"})
        with connect(self.settings) as connection:
            store = TaskStore(connection)
            row = store.claim_next_queued()
            self.assertIsNotNone(row)
            context = store.get_execution_context(row["task_id"], row["episode_id"])
            self.assertIsNone(store.claim_next_queued())  # base-v1's pod is not published yet.
        self.assertEqual((context["policy_version"], context["model_endpoint"], context["model_token"]),
                         ("grpo-v1", "http://10.0.0.6:2", "c" * 32))
        self.assertEqual(publish("base-v1", "http://10.0.0.5:1", "b" * 32)[0], 200)
        detail = json.loads(call(self.app, "GET", f"/api/v1/evaluations/{eval_id}", headers=bearer())[2])
        self.assertTrue(detail["model_ready"])
        with connect(self.settings) as connection:
            store = TaskStore(connection)
            row = store.claim_next_queued()
            context = store.get_execution_context(row["task_id"], row["episode_id"])
        self.assertEqual((context["policy_version"], context["model_endpoint"], context["model_token"]),
                         ("base-v1", "http://10.0.0.5:1", "b" * 32))
        self.assertEqual(publish("base-v1", None, None)[0], 200)  # Withdrawn: base-v1 waits again.
        listed = json.loads(call(self.app, "GET", "/internal/v1/evaluations/h800", headers=bearer())[2])
        self.assertEqual(listed[0]["model_endpoints"], {"grpo-v1": "http://10.0.0.6:2"})

    def test_h800_training_rollouts_wait_for_the_runs_published_policy_service(self) -> None:
        run_body = {
            "algorithm": "grpo", "base_model": "base-v1", "environment_version": "env", "reward_version": "r",
            "config": {"tasks": [{"task_type": "shopping", "app_image": "android-shop-v1"}], "group_size": 2,
                       "accelerator": "h800"},
        }
        run_id = json.loads(call(self.app, "POST", "/api/v1/training/runs", run_body,
                                 bearer(**{"Idempotency-Key": "h800-run"}))[2])["run_id"]
        claimed = json.loads(call(self.app, "POST", "/internal/v1/training/claim", headers=bearer())[2])
        self.assertEqual(claimed["run"]["run_id"], run_id)
        rollout = {"round": 0, "policy_version": "base-v1", "group_size": 2, "max_steps": 2, "temperature": 1.0,
                   "groups": [{"group_id": "r0-t0", "task": {"task_type": "shopping", "app_image": "android-shop-v1"}}]}
        self.assertEqual(call(self.app, "POST", f"/internal/v1/training/runs/{run_id}/rollouts", rollout, bearer())[0], 200)
        with connect(self.settings) as connection:
            self.assertIsNone(TaskStore(connection).claim_next_queued())  # No H800 policy service yet.

        endpoint = {"endpoint": "http://10.0.0.6:4321", "token": "t" * 32}
        self.assertEqual(call(self.app, "PUT", "/internal/v1/training/runs/run_missing/model-endpoint",
                              endpoint, bearer())[0], 404)
        self.assertEqual(call(self.app, "PUT", f"/internal/v1/training/runs/{run_id}/model-endpoint",
                              endpoint, bearer())[0], 200)
        with connect(self.settings) as connection:
            store = TaskStore(connection)
            row = store.claim_next_queued()
            context = store.get_execution_context(row["task_id"], row["episode_id"])
        self.assertEqual((context["model_endpoint"], context["model_token"]),
                         ("http://10.0.0.6:4321", "t" * 32))
        self.assertEqual(call(self.app, "PUT", f"/internal/v1/training/runs/{run_id}/model-endpoint",
                              {"endpoint": None, "token": None}, bearer())[0], 200)
        with connect(self.settings) as connection:
            self.assertIsNone(TaskStore(connection).claim_next_queued())  # Withdrawn: the other rollout waits.

    def test_rollout_refill_slots_have_fresh_seeds_and_idempotency_keys(self) -> None:
        run_body = {
            "algorithm": "grpo", "base_model": "base-v1", "environment_version": "env", "reward_version": "r",
            "config": {"tasks": [{"task_type": "shopping", "app_image": "android-shop-v1"}], "group_size": 2},
        }
        run_id = json.loads(call(self.app, "POST", "/api/v1/training/runs", run_body,
                                 bearer(**{"Idempotency-Key": "refill-run"}))[2])["run_id"]
        call(self.app, "POST", "/internal/v1/training/claim", headers=bearer())
        rollout = {"round": 0, "slot_offset": 8, "policy_version": "base-v1", "group_size": 2,
                   "max_steps": 2, "temperature": 1.0, "seed": 100,
                   "groups": [{"group_id": "r0-t0", "task": {"task_type": "shopping", "app_image": "android-shop-v1"}}]}
        status, _, payload = call(self.app, "POST", f"/internal/v1/training/runs/{run_id}/rollouts", rollout, bearer())
        self.assertEqual(status, 200, payload)
        with connect(self.settings) as connection:
            rows = connection.execute("SELECT seed, idempotency_key FROM tasks ORDER BY seed").fetchall()
        self.assertEqual([row["seed"] for row in rows], [108, 109])
        self.assertTrue([row["idempotency_key"].endswith(":8") for row in rows][0])
        self.assertTrue(rows[1]["idempotency_key"].endswith(":9"))

    def test_rsi_student_deployment_is_owned_until_release(self):
        from alvarezgui.rsi_correction import deployment, recording_student, wait_student
        rid = 'rsi_' + uuid.uuid4().hex[:16]
        with connect(self.settings) as runner, connect(self.settings) as control:
            runner.autocommit = control.autocommit = True
            runner.execute('SELECT pg_advisory_lock(hashtext(%s))', (rid,))
            store = RegistryStore(control)
            def ready():
                store.set_deployment_endpoint('base-v1', 'http://student:1', 's' * 32, None, rsi_owner=rid)
            def service():
                return recording_student(runner, 'base-v1', rid, auto=True, check_active=ready)
            with self.assertRaisesRegex(SystemExit, 'pause'):
                with service():
                    self.assertEqual(store.list_deployments()[0]['rsi_owner'], rid)
                    self.assertFalse(store.list_model_versions()[0]['h800_endpoint'])
                    with self.assertRaisesRegex(ValueError, '另一轮'):
                        with recording_student(control, 'base-v1', 'other', auto=True, check_active=lambda: None):
                            self.fail('must not share a temporary deployment')
                    raise SystemExit('pause')
            self.assertFalse(store.list_deployments())
            with service() as owner:
                self.assertEqual(owner, rid)
                self.assertEqual(call(self.app, 'POST', '/api/v1/model-versions/base-v1/online', headers=bearer())[0], 409)
                self.assertFalse(store.withdraw_deployment('base-v1'))
                self.assertFalse(store.set_deployment_endpoint('base-v1', None, None, 'late public report'))
                self.assertFalse(store.set_deployment_endpoint('base-v1', None, None, 'other', rsi_owner='other'))
                self.assertIsNotNone(deployment(runner, 'base-v1', owner=rid))
                for other in ('other', None):
                    with self.assertRaises(ValueError):
                        deployment(runner, 'base-v1', owner=other)
            store.request_deployment('base-v1')
            store.set_deployment_endpoint('base-v1', 'http://public:1', 'p' * 32, None)
            with service() as owner:
                self.assertIsNone(owner)
                self.assertIsNotNone(deployment(runner, 'base-v1'))
                with self.assertRaises(ValueError):
                    wait_student(runner, 'base-v1', rid, check_active=lambda: None)
            self.assertTrue(store.withdraw_deployment('base-v1'))
            with patch('alvarezgui.rsi_correction.time.monotonic', side_effect=[0, 1201]):
                with self.assertRaisesRegex(ValueError, '未就绪'):
                    with recording_student(runner, 'base-v1', rid, auto=True, check_active=lambda: None):
                        self.fail('must not start before readiness')
            self.assertFalse(store.list_deployments())
            runner.execute("INSERT INTO model_deployments (model_version, rsi_owner) VALUES ('base-v1', %s)", (rid,))
            runner.close()  # unexpected process exit, no finally
            self.assertFalse(store.list_deployments())

    def test_rsi_timeout_streak_respects_exact_json_and_contiguous_steps(self):
        from alvarezgui.rsi import EVAL_TASKS, fetch_trials
        with connect(self.settings) as db:
            ev, _ = ConsoleStore(db).create_evaluation(EvaluationRequest(model_versions=['base-v1'],
                tasks=EVAL_TASKS[:1], trials_per_task=1, step_budget='official'), 'streak')
            eid = ev['eval_id']
            row = db.execute("UPDATE tasks SET status='FAILED' WHERE eval_id=%s RETURNING task_id,max_steps", (eid,)).fetchone()
            episode = db.execute("UPDATE episodes SET status='FAILED', result=jsonb_build_object('error','maximum task steps exceeded') "
                                 "WHERE task_id=%s RETURNING episode_id", (row['task_id'],)).fetchone()['episode_id']
            db.execute("""INSERT INTO steps (episode_id, step_id, observation, action, reward, done)
                SELECT %s,i,'{}',jsonb_build_object('type','wait','thought',i=4),'{}',false
                FROM generate_series(0,%s::int-1) AS i""", (episode, row['max_steps']))
            def read():
                return fetch_trials(db, eid, official=True, repeats=True)[0]
            self.assertEqual(read()['max_repeat'], row['max_steps'] - 5)
            db.execute('DELETE FROM steps WHERE episode_id=%s AND step_id=4', (episode,))
            self.assertNotIn('max_repeat', read())

    def test_eval_compat_never_falls_back_to_strict_resident(self):
        with connect(self.settings) as db:
            registry = RegistryStore(db)
            db.execute("UPDATE model_versions SET metrics = jsonb_build_object('eval_memory_compat', 'flat-set-v1') "
                       "WHERE version='base-v1'")
            registry.request_deployment('base-v1')
            registry.set_deployment_endpoint('base-v1', 'http://resident:1', 's' * 32, None)
            self.assertEqual(registry.list_deployments()[0]['eval_memory_compat'], 'flat-set-v1')
            console = ConsoleStore(db)
            ev, _ = console.create_evaluation(EvaluationRequest(model_versions=['base-v1'], trials_per_task=1,
                tasks=[dict(task_type='shopping', app_image='android-shop-v1')], accelerator='h800'), 'compat')
            tasks = TaskStore(db)
            self.assertIsNone(tasks.claim_next_queued())
            eid = ev['eval_id']
            self.assertEqual(console.get_evaluation(eid)['ready_models'], [])
            console.set_version_endpoint(eid, 'base-v1', 'http://eval:1', 'e' * 32)
            trial = tasks.claim_next_queued()
            context = lambda: tasks.get_execution_context(trial['task_id'], trial['episode_id'])
            self.assertEqual(context()['model_endpoint'], 'http://eval:1')
            console.set_version_endpoint(eid, 'base-v1', None, None)
            self.assertIsNone(context()['model_endpoint'])
            self.assertIsNone(context()['model_token'])

    def test_public_deployment_only_serves_standalone_tasks(self) -> None:
        online = lambda version: call(self.app, "POST", f"/api/v1/model-versions/{version}/online", headers=bearer())
        self.assertEqual(online("base-v1")[0], 200)
        self.assertEqual(online("missing")[0], 404)
        listed = json.loads(call(self.app, "GET", "/internal/v1/deployments/h800", headers=bearer())[2])
        self.assertEqual([(row["model_version"], row["endpoint"]) for row in listed], [("base-v1", None)])
        versions = {m["version"]: m for m in json.loads(
            call(self.app, "GET", "/api/v1/catalog", headers=bearer())[2])["model_versions"]}
        self.assertTrue(versions["base-v1"]["h800_requested_at"])
        self.assertIsNone(versions["grpo-v1"]["h800_requested_at"])

        # Nobody can claim an H800 trial of the version until its pod answers.
        body = {"model_versions": ["base-v1"], "trials_per_task": 1, "accelerator": "h800",
                "tasks": [{"task_type": "shopping", "app_image": "android-shop-v1"}]}
        eval_id = json.loads(call(self.app, "POST", "/api/v1/evaluations", body, bearer(**{"Idempotency-Key": "dep"}))[2])["eval_id"]
        with connect(self.settings) as connection:
            self.assertIsNone(TaskStore(connection).claim_next_queued())

        for bad in ({"endpoint": "http://10.0.0.7:4321"}, {"endpoint": "file:///etc", "token": "t" * 32}):
            with self.subTest(bad=bad):
                self.assertEqual(call(self.app, "PUT", "/internal/v1/deployments/base-v1/endpoint", bad, bearer())[0], 422)
        self.assertEqual(call(self.app, "PUT", "/internal/v1/deployments/grpo-v1/endpoint",
                              {"endpoint": "http://10.0.0.7:4321", "token": "t" * 32}, bearer())[0], 404)
        self.assertEqual(call(self.app, "PUT", "/internal/v1/deployments/base-v1/endpoint",
                              {"endpoint": "http://10.0.0.7:4321", "token": "d" * 32}, bearer())[0], 200)
        detail = json.loads(call(self.app, "GET", f"/api/v1/evaluations/{eval_id}", headers=bearer())[2])
        self.assertEqual((detail['model_ready'], detail['ready_models']), (False, []))
        with connect(self.settings) as connection:
            store = TaskStore(connection)
            self.assertIsNone(store.claim_next_queued())
            request = TaskCreateRequest(task_type='shopping', instruction='test', app_image='android-shop-v1',
                                        policy_version='base-v1', max_steps=1)
            with self.assertRaisesRegex(ValueError, 'both'):
                store.create_task(request, 'ambiguous', {'eval_id': eval_id, 'run_id': 'run_other'})
            store.create_task(request, 'public')
            row = store.claim_next_queued()
            context = store.get_execution_context(row['task_id'], row['episode_id'])
            self.assertIsNone(context['eval_id'])
            self.assertIsNone(context['run_id'])
        self.assertEqual((context["model_endpoint"], context["model_token"]),
                         ("http://10.0.0.7:4321", "d" * 32))

        # Withdrawing the public service cannot change evaluation readiness.
        self.assertEqual(call(self.app, "POST", "/api/v1/model-versions/base-v1/offline",
                              headers=bearer())[0], 200)
        self.assertEqual(call(self.app, "POST", "/api/v1/model-versions/base-v1/offline",
                              headers=bearer())[0], 404)
        self.assertEqual(json.loads(call(self.app, "GET", "/internal/v1/deployments/h800", headers=bearer())[2]), [])
        with connect(self.settings) as connection:
            self.assertIsNone(TaskStore(connection).claim_next_queued())  # The remaining trials wait again.
        detail = json.loads(call(self.app, "GET", f"/api/v1/evaluations/{eval_id}", headers=bearer())[2])
        self.assertEqual((detail["model_ready"], detail["ready_models"]), (False, []))

    def test_all_rollouts_require_run_endpoint_even_after_claim(self):
        task_spec = dict(task_type='shopping', app_image='android-shop-v1')
        body = dict(algorithm='dr_grpo', base_model='base-v1', environment_version='env', reward_version='r',
                    config=dict(tasks=[task_spec], route_replay=True, temperature=1, group_size=2))
        status, _, raw = call(self.app, 'POST', '/api/v1/training/runs', body, bearer(**{'Idempotency-Key': 'r3'}))
        self.assertEqual(status, 201, raw)
        rid = json.loads(raw)['run_id']
        call(self.app, 'POST', '/internal/v1/training/claim', headers=bearer())
        rollout = dict(round=0, policy_version='base-v1', group_size=2, max_steps=2, temperature=1.,
                       groups=[dict(group_id='r0-t0', task=task_spec)])
        self.assertEqual(call(self.app, 'POST', f'/internal/v1/training/runs/{rid}/rollouts', rollout, bearer())[0], 200)
        with connect(self.settings) as db:
            store = TaskStore(db)
            db.execute("INSERT INTO model_deployments (model_version, endpoint, token) VALUES ('base-v1','http://shared:1',%s)", ('s'*32,))
            self.assertIsNone(store.claim_next_queued())
            db.execute("UPDATE training_runs SET model_endpoint='http://run:1', model_token=%s WHERE run_id=%s", ('r'*32, rid))
            task = store.claim_next_queued()
            def context():
                return store.get_execution_context(task['task_id'], task['episode_id'])
            self.assertEqual(context()['model_endpoint'], 'http://run:1')
            db.execute('UPDATE training_runs SET model_endpoint=NULL, model_token=NULL WHERE run_id=%s', (rid,))
            for config in ({'route_replay': True}, {'rollout_trace_sidecar': True}, {}):
                db.execute('UPDATE training_runs SET config=%s::jsonb WHERE run_id=%s', (json.dumps(config), rid))
                self.assertIsNone(store.claim_next_queued())
                self.assertIsNone(context()['model_endpoint'])
                self.assertIsNone(context()['model_token'])
            db.execute("UPDATE training_runs SET model_endpoint='http://replacement:1', model_token=%s WHERE run_id=%s", ('n'*32, rid))
            self.assertEqual(context()['model_endpoint'], 'http://replacement:1')
            self.assertEqual(context()['model_token'], 'n'*32)
            self.assertIsNotNone(store.claim_next_queued())

    def test_training_agent_protocol_rollouts_metrics_cancel(self) -> None:
        run_body = {
            "algorithm": "grpo", "base_model": "base-v1", "environment_version": "env", "reward_version": "r",
            "config": {"tasks": [{"task_type": "shopping", "app_image": "android-shop-v1"}], "group_size": 2},
        }
        status, _, payload = call(self.app, "POST", "/api/v1/training/runs", run_body, bearer(**{"Idempotency-Key": "run"}))
        self.assertEqual(status, 201)
        run_id = json.loads(payload)["run_id"]
        bad = {**run_body, "config": {**run_body["config"], "output_dir": "/etc"}}
        self.assertEqual(call(self.app, "POST", "/api/v1/training/runs", bad, bearer(**{"Idempotency-Key": "bad"}))[0], 422)

        claimed = json.loads(call(self.app, "POST", "/internal/v1/training/claim", headers=bearer())[2])["run"]
        self.assertEqual((claimed["run_id"], claimed["status"]), (run_id, "RUNNING"))

        rollout = {"round": 0, "policy_version": "base-v1", "group_size": 2, "max_steps": 2, "temperature": 1.0,
                   "groups": [{"group_id": "r0-t0", "task": {"task_type": "shopping", "app_image": "android-shop-v1"}}]}
        self.assertEqual(call(self.app, "POST", f"/internal/v1/training/runs/{run_id}/rollouts", rollout, bearer())[0], 200)
        self.assertEqual(call(self.app, "POST", f"/internal/v1/training/runs/{run_id}/rollouts", rollout, bearer())[0], 200)
        self.drain()
        state = json.loads(call(self.app, "GET", f"/internal/v1/training/runs/{run_id}/rollouts?round=0", headers=bearer())[2])
        self.assertEqual(len(state["tasks"]), 2)
        self.assertEqual({t["outcome"] for t in state["tasks"]}, {"success"})
        self.assertEqual(state["tasks"][0]["step_records"][0]["model_output"]["raw_output"],
                         '{"type":"terminate","reason":"fake_model"}')
        full = json.loads(call(self.app, "GET", f"/api/v1/training/runs/{run_id}/rollouts", headers=bearer())[2])
        lite = json.loads(call(self.app, "GET", f"/api/v1/training/runs/{run_id}/rollouts?actions_only=true",
                               headers=bearer())[2])
        self.assertEqual([{k: v for k, v in r.items() if k != "step_records"} for r in lite],
                         [{k: v for k, v in r.items() if k != "step_records"} for r in full])
        self.assertEqual([r["step_records"] for r in lite],
                         [[{"step_id": s["step_id"], "action": s["action"]} for s in r["step_records"]] for r in full])
        self.assertGreater(full[0]["model_steps"], 0)

        points = {"points": [{"name": "train/loss", "step": 1, "value": 0.5}, {"name": "train/loss", "step": 2, "value": 0.4}]}
        call(self.app, "POST", f"/internal/v1/training/runs/{run_id}/metrics", points, bearer())
        call(self.app, "POST", f"/internal/v1/training/runs/{run_id}/metrics",
             {"points": [{"name": "train/loss", "step": 2, "value": 0.3}]}, bearer())
        nan = call(self.app, "POST", f"/internal/v1/training/runs/{run_id}/metrics",
                   b'{"points":[{"name":"x","step":0,"value":NaN}]}', bearer(**{"Content-Type": "application/json"}))
        self.assertEqual(nan[0], 422)
        series = json.loads(call(self.app, "GET", f"/api/v1/training/runs/{run_id}/metrics", headers=bearer())[2])["series"]
        self.assertEqual(series["train/loss"], [[1, 0.5], [2, 0.3]])
        call(self.app, "POST", f"/internal/v1/training/runs/{run_id}/metrics",
             {"points": [{"name": "train/loss", "step": step, "value": float(step)} for step in range(3, 7)]}, bearer())
        sampled = json.loads(call(self.app, "GET", f"/api/v1/training/runs/{run_id}/metrics?max_points=3",
                                  headers=bearer())[2])["series"]["train/loss"]
        self.assertEqual(sampled, [[2, 0.4], [4, 3.5], [6, 5.5]])  # steps 1-2, 3-4, 5-6 averaged
        call(self.app, 'POST', f'/internal/v1/training/runs/{run_id}/metrics',
             {'points': [{'name': 'train/eta_seconds', 'step': i, 'value': 6-i} for i in range(1, 7)]}, bearer())
        eta = json.loads(call(self.app, 'GET', f'/api/v1/training/runs/{run_id}/metrics?max_points=3',
                              headers=bearer())[2])['series']['train/eta_seconds']
        self.assertEqual(eta, [[2, 4], [4, 2], [6, 0]])
        call(self.app, "POST", f"/internal/v1/training/runs/{run_id}/logs", {"lines": ["hello"]}, bearer())

        # Runtime errors are rerun with the same seed; policy outcomes are not.
        retry = lambda: json.loads(call(self.app, "POST", f"/internal/v1/training/runs/{run_id}/rollouts/retry",
                                        {"round": 0, "max_attempts": 3}, bearer())[2])["tasks"]
        self.assertEqual(retry(), [])
        with connect(self.settings) as connection:
            first, second = connection.execute(
                "SELECT task_id FROM tasks WHERE run_id = %s AND round = 0 ORDER BY seed", (run_id,)).fetchall()
            connection.execute("UPDATE tasks SET status = 'FAILED' WHERE task_id = ANY(%s)",
                               ([first["task_id"], second["task_id"]],))
            connection.execute("UPDATE episodes SET result = %s WHERE task_id = %s",
                               (json.dumps({"error": "screenshot upload failed: ClientError"}), first["task_id"]))
            connection.execute("UPDATE episodes SET result = %s WHERE task_id = %s",
                               (json.dumps({"error": "maximum task steps exceeded"}), second["task_id"]))
            connection.execute("UPDATE tasks SET updated_at = CURRENT_TIMESTAMP - interval '20 minutes' WHERE task_id = %s",
                               (first["task_id"],))
        retried = retry()
        self.assertEqual(len(retried), 1)
        self.assertEqual(retry(), [])  # The rerun is still queued.
        rollouts = lambda: json.loads(call(self.app, "GET", f"/internal/v1/training/runs/{run_id}/rollouts?round=0",
                                           headers=bearer())[2])["tasks"]
        state = rollouts()
        self.assertEqual([(t["seed"], t["attempts"], t["outcome"]) for t in state],
                         [(0, 2, "queued"), (1, 1, "max_steps")])
        for _ in range(2):  # Attempts 2 and 3 hit runtime errors too.
            with connect(self.settings) as connection:
                connection.execute("UPDATE tasks SET status = 'FAILED' WHERE task_id = %s", (retried[0]["task_id"],))
                connection.execute("UPDATE episodes SET result = %s WHERE task_id = %s",
                                   (json.dumps({"error": "sandbox is unhealthy"}), retried[0]["task_id"]))
                connection.execute("UPDATE tasks SET updated_at = CURRENT_TIMESTAMP - interval '20 minutes' WHERE task_id = %s",
                                   (retried[0]["task_id"],))
            retried = retry()
        self.assertEqual(retried, [])  # Three attempts used up.
        self.assertEqual([(t["attempts"], t["outcome"]) for t in rollouts()], [(3, "error"), (1, "max_steps")])
        with connect(self.settings) as connection:
            seeds = connection.execute("SELECT seed FROM tasks WHERE run_id = %s AND round = 0", (run_id,)).fetchall()
        self.assertEqual(sorted(r["seed"] for r in seeds), [0, 0, 0, 1])

        call(self.app, "POST", f"/internal/v1/training/runs/{run_id}/rollouts", {**rollout, "round": 1}, bearer())
        status, _, payload = call(self.app, "POST", f"/api/v1/training/runs/{run_id}/cancel", headers=bearer())
        self.assertEqual((status, json.loads(payload)["status"]), (200, "CANCELED"))
        with connect(self.settings) as connection:
            statuses = {r["status"] for r in connection.execute(
                "SELECT status FROM tasks WHERE run_id = %s AND round = 1", (run_id,)).fetchall()}
        self.assertEqual(statuses, {"CANCELED"})
        metric_reply = json.loads(call(self.app, "POST", f"/internal/v1/training/runs/{run_id}/metrics", points, bearer())[2])
        self.assertEqual(metric_reply["status"], "CANCELED")
        finish = json.loads(call(self.app, "POST", f"/internal/v1/training/runs/{run_id}/finish",
                                 {"succeeded": True}, bearer())[2])
        self.assertEqual((finish["updated"], finish["status"]), (False, "CANCELED"))
        run = json.loads(call(self.app, "GET", f"/api/v1/training/runs/{run_id}", headers=bearer())[2])
        self.assertIn("hello", run["log_tail"])

    def test_cancel_and_delete_evaluation(self) -> None:
        body = {"model_versions": ["base-v1"], "tasks": [{"task_type": "shopping", "app_image": "android-shop-v1"}],
                "trials_per_task": 2}
        eval_id = json.loads(call(self.app, "POST", "/api/v1/evaluations", body, bearer(**{"Idempotency-Key": "c1"}))[2])["eval_id"]
        self.assertEqual(call(self.app, "DELETE", f"/api/v1/evaluations/{eval_id}", headers=bearer())[0], 409)
        status, _, payload = call(self.app, "POST", f"/api/v1/evaluations/{eval_id}/cancel", headers=bearer())
        self.assertEqual((status, json.loads(payload)["canceled_trials"]), (200, 2))
        self.assertEqual(call(self.app, "POST", f"/api/v1/evaluations/{eval_id}/cancel", headers=bearer())[0], 409)
        evaluation = json.loads(call(self.app, "GET", f"/api/v1/evaluations/{eval_id}", headers=bearer())[2])
        self.assertEqual(evaluation["status"], "CANCELED")
        self.assertEqual(call(self.app, "DELETE", f"/api/v1/evaluations/{eval_id}", headers=bearer())[0], 200)
        self.assertEqual(call(self.app, "GET", f"/api/v1/evaluations/{eval_id}", headers=bearer())[0], 404)
        self.assertEqual(call(self.app, "DELETE", f"/api/v1/evaluations/{eval_id}", headers=bearer())[0], 404)
        with connect(self.settings) as connection:
            self.assertEqual(connection.execute(
                "SELECT count(*) AS n FROM tasks WHERE eval_id = %s", (eval_id,)).fetchone()["n"], 0)

    def test_delete_model_cleans_managed_checkpoint_and_catalog(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model-v1"
            checkpoint.mkdir()
            (checkpoint / "config.json").write_text("{}")
            with connect(self.settings) as connection:
                RegistryStore(connection).register_model(ModelVersionRequest(
                    version="model-v1", base_model="MiniCPM-V", checkpoint_uri=checkpoint.as_uri(), status="READY"
                ))
            app = create_app(self.settings.model_copy(update={"checkpoint_cleanup_root": root}))
            status, _, payload = call(app, "DELETE", "/api/v1/model-versions/model-v1", headers=bearer())
            self.assertEqual((status, json.loads(payload)), (200, {
                "version": "model-v1", "deleted": True, "checkpoint_deleted": True
            }))
            self.assertFalse(checkpoint.exists())
            with connect(self.settings) as connection:
                self.assertIsNone(connection.execute(
                    "SELECT 1 FROM model_versions WHERE version = 'model-v1'"
                ).fetchone())
            catalog = json.loads(call(app, "GET", "/api/v1/catalog", headers=bearer())[2])
            self.assertNotIn("model-v1", {model["version"] for model in catalog["model_versions"]})

    def test_delete_model_cleans_cfs_checkpoint_without_managed_root(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory, "alvarez-checkpoints/run_cfs/final")
            checkpoint.mkdir(parents=True)
            with connect(self.settings) as connection:
                RegistryStore(connection).register_model(ModelVersionRequest(
                    version="cfs-v1", base_model="MiniCPM-V", checkpoint_uri=checkpoint.as_uri(), status="READY"
                ))
            app = create_app(self.settings.model_copy(update={"checkpoint_cleanup_root": None}))
            with patch("alvarezgui.app.cfs_checkpoint", return_value=checkpoint):
                status, _, payload = call(app, "DELETE", "/api/v1/model-versions/cfs-v1", headers=bearer())
            self.assertEqual((status, json.loads(payload)), (200, {
                "version": "cfs-v1", "deleted": True, "checkpoint_deleted": True
            }))
            self.assertFalse(checkpoint.exists())

    def test_delete_model_rejects_references_and_unmanaged_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "used-v1"
            checkpoint.mkdir()
            with connect(self.settings) as connection:
                RegistryStore(connection).register_model(ModelVersionRequest(
                    version="used-v1", base_model="MiniCPM-V", checkpoint_uri=checkpoint.as_uri(), status="READY"
                ))
            run_body = {
                "algorithm": "grpo", "base_model": "used-v1", "environment_version": "env",
                "reward_version": "reward", "config": {"tasks": [{
                    "task_type": "shopping", "app_image": "android-shop-v1"
                }]},
            }
            run_status, _, _ = call(
                self.app, "POST", "/api/v1/training/runs", run_body,
                bearer(**{"Idempotency-Key": "model-reference"}),
            )
            self.assertEqual(run_status, 201)
            app = create_app(self.settings.model_copy(update={"checkpoint_cleanup_root": root}))
            status, _, payload = call(app, "DELETE", "/api/v1/model-versions/used-v1", headers=bearer())
            body = json.loads(payload)
            self.assertEqual(status, 409)
            self.assertEqual(body["detail"]["code"], "MODEL_IN_USE")
            self.assertTrue(checkpoint.exists())
            with connect(self.settings) as connection:
                self.assertIsNotNone(connection.execute(
                    "SELECT 1 FROM model_versions WHERE version = 'used-v1'"
                ).fetchone())

            with connect(self.settings) as connection:
                RegistryStore(connection).register_model(ModelVersionRequest(
                    version="external-v1", base_model="MiniCPM-V",
                    checkpoint_uri="file:///home/alvarez-models/external", status="READY"
                ))
            status, _, payload = call(app, "DELETE", "/api/v1/model-versions/external-v1", headers=bearer())
            self.assertEqual(status, 409)
            self.assertEqual(json.loads(payload)["detail"]["code"], "CHECKPOINT_UNMANAGED")

    def test_delete_model_can_cascade_finished_training_run_after_confirmation(self) -> None:
        run_id = "run_cascade_model"
        with connect(self.settings) as connection:
            RegistryStore(connection).register_model(ModelVersionRequest(
                version="cascade-v1", base_model="MiniCPM-V", status="READY"
            ))
            connection.execute(
                """
                INSERT INTO training_runs (
                    run_id, algorithm, base_model, dataset_version, environment_version,
                    reward_version, runtime_backend, config, status, idempotency_key,
                    request_fingerprint
                ) VALUES (%s, 'grpo', 'cascade-v1', NULL, 'env', 'reward', 'firecracker', %s,
                          'SUCCEEDED', %s, %s)
                """,
                (run_id, json.dumps({"tasks": []}), "cascade-key", "1" * 64),
            )
            connection.execute(
                """
                INSERT INTO tasks (
                    task_id, task_type, instruction, app_image, policy_version, max_steps,
                    priority, status, run_id, round, group_id, idempotency_key, request_fingerprint
                ) VALUES ('task_cascade_model', 'shopping', 'buy', 'android-shop-v1',
                          'cascade-v1', 1, 0, 'SUCCEEDED', %s, 0, 'g', 'task-cascade-key', %s)
                """,
                (run_id, "2" * 64),
            )
            connection.execute(
                """
                INSERT INTO episodes (episode_id, task_id, environment_version, status, result)
                VALUES ('episode_cascade_model', 'task_cascade_model', 'env', 'SUCCEEDED', %s)
                """,
                (json.dumps({"ok": True}),),
            )
            connection.execute(
                """
                INSERT INTO steps (episode_id, step_id, observation, action, reward, done)
                VALUES ('episode_cascade_model', 0, %s, %s, %s, true)
                """,
                (json.dumps({}), json.dumps({"type": "terminate", "reason": "done"}), json.dumps({"total": 1})),
            )
            connection.execute(
                "INSERT INTO training_metrics (run_id, name, step, value) VALUES (%s, 'loss', 0, 0.5)",
                (run_id,),
            )

        first = call(self.app, "DELETE", "/api/v1/model-versions/cascade-v1", headers=bearer())
        self.assertEqual(first[0], 409)
        detail = json.loads(first[2])["detail"]
        self.assertEqual(detail["code"], "MODEL_IN_USE")
        self.assertEqual(detail["training_run_ids"], [run_id])

        deleted = call(
            self.app,
            "DELETE",
            "/api/v1/model-versions/cascade-v1?cascade_training_runs=true",
            headers=bearer(),
        )
        self.assertEqual(deleted[0], 200, deleted[2])
        with connect(self.settings) as connection:
            counts = connection.execute(
                """
                SELECT
                    (SELECT count(*) FROM model_versions WHERE version = 'cascade-v1') AS model,
                    (SELECT count(*) FROM training_runs WHERE run_id = %s) AS run,
                    (SELECT count(*) FROM tasks WHERE run_id = %s) AS tasks,
                    (SELECT count(*) FROM episodes WHERE task_id = 'task_cascade_model') AS episodes,
                    (SELECT count(*) FROM steps WHERE episode_id = 'episode_cascade_model') AS steps,
                    (SELECT count(*) FROM training_metrics WHERE run_id = %s) AS metrics
                """,
                (run_id, run_id, run_id),
            ).fetchone()
        self.assertEqual(dict(counts), {"model": 0, "run": 0, "tasks": 0, "episodes": 0, "steps": 0, "metrics": 0})

    def test_delete_model_cascade_removes_finished_standalone_tasks(self) -> None:
        with connect(self.settings) as connection:
            RegistryStore(connection).register_model(ModelVersionRequest(
                version="standalone-v1", base_model="MiniCPM-V", status="READY"
            ))
            for index in range(2):
                connection.execute(
                    """
                    INSERT INTO tasks (
                        task_id, task_type, instruction, app_image, policy_version, max_steps,
                        priority, status, round, group_id, idempotency_key, request_fingerprint
                    ) VALUES (%s, 'shopping', 'buy', 'android-shop-v1', 'standalone-v1',
                              1, 0, 'SUCCEEDED', 0, 'standalone', %s, %s)
                    """,
                    (f"task_standalone_{index}", f"standalone-key-{index}", str(index) * 64),
                )

        first = call(self.app, "DELETE", "/api/v1/model-versions/standalone-v1", headers=bearer())
        self.assertEqual(first[0], 409)
        self.assertEqual(json.loads(first[2])["detail"]["references"], {"tasks": 2})
        deleted = call(
            self.app,
            "DELETE",
            "/api/v1/model-versions/standalone-v1?cascade_training_runs=true",
            headers=bearer(),
        )
        self.assertEqual(deleted[0], 200, deleted[2])
        with connect(self.settings) as connection:
            self.assertEqual(connection.execute(
                "SELECT count(*) AS n FROM tasks WHERE policy_version = 'standalone-v1'"
            ).fetchone()["n"], 0)
            self.assertIsNone(connection.execute(
                "SELECT 1 FROM model_versions WHERE version = 'standalone-v1'"
            ).fetchone())

    def test_delete_model_cascade_rejects_active_work_and_deletes_related_evaluation(self) -> None:
        run_body = {
            "algorithm": "grpo", "base_model": "base-v1", "environment_version": "env",
            "reward_version": "reward", "config": {"tasks": [{
                "task_type": "shopping", "app_image": "android-shop-v1"
            }]},
        }
        run_id = json.loads(call(
            self.app, "POST", "/api/v1/training/runs", run_body,
            bearer(**{"Idempotency-Key": "active-model-reference"}),
        )[2])["run_id"]
        response = call(
            self.app, "DELETE", "/api/v1/model-versions/base-v1?cascade_training_runs=true",
            headers=bearer(),
        )
        self.assertEqual(response[0], 409)
        self.assertEqual(json.loads(response[2])["detail"]["training_run_ids"], [run_id])
        with connect(self.settings) as connection:
            self.assertIsNotNone(connection.execute(
                "SELECT 1 FROM training_runs WHERE run_id = %s", (run_id,)
            ).fetchone())
        self.assertEqual(
            call(self.app, "POST", f"/api/v1/training/runs/{run_id}/cancel", headers=bearer())[0],
            200,
        )
        with connect(self.settings) as connection:
            connection.execute(
                """
                INSERT INTO tasks (
                    task_id, task_type, instruction, app_image, policy_version, max_steps,
                    priority, status, run_id, round, group_id, idempotency_key, request_fingerprint
                ) VALUES ('active_cascade_task', 'shopping', 'buy', 'android-shop-v1',
                          'base-v1', 1, 0, 'RUNNING_ENV', %s, 0, 'g2', 'active-cascade-key', %s)
                """,
                (run_id, "3" * 64),
            )
        response = call(
            self.app, "DELETE", "/api/v1/model-versions/base-v1?cascade_training_runs=true",
            headers=bearer(),
        )
        self.assertEqual(response[0], 409)
        with connect(self.settings) as connection:
            connection.execute("DELETE FROM tasks WHERE task_id = 'active_cascade_task'")

        evaluation = {
            "model_versions": ["base-v1"],
            "tasks": [{"task_type": "shopping", "app_image": "android-shop-v1"}],
            "trials_per_task": 1,
        }
        evaluation_response = call(
            self.app, "POST", "/api/v1/evaluations", evaluation,
            bearer(**{"Idempotency-Key": "model-reference-evaluation"}),
        )
        self.assertEqual(evaluation_response[0], 201)
        eval_id = json.loads(evaluation_response[2])["eval_id"]
        self.drain()
        response = call(self.app, "DELETE", "/api/v1/model-versions/base-v1", headers=bearer())
        self.assertEqual(response[0], 409)
        detail = json.loads(response[2])["detail"]
        self.assertEqual(detail["code"], "MODEL_IN_USE")
        self.assertEqual(detail["evaluation_ids"], [eval_id])
        response = call(
            self.app, "DELETE", "/api/v1/model-versions/base-v1?cascade_training_runs=true",
            headers=bearer(),
        )
        self.assertEqual(response[0], 200, response[2])
        with connect(self.settings) as connection:
            self.assertIsNone(connection.execute(
                "SELECT 1 FROM model_versions WHERE version = 'base-v1'"
            ).fetchone())
            self.assertIsNone(connection.execute(
                "SELECT 1 FROM training_runs WHERE run_id = %s", (run_id,)
            ).fetchone())
            self.assertIsNone(connection.execute(
                "SELECT 1 FROM evaluations WHERE eval_id = %s", (eval_id,)
            ).fetchone())

    def test_delete_shared_checkpoint_alias_preserves_the_weights(self) -> None:
        cleanup = MagicMock(return_value=True)
        with connect(self.settings) as connection:
            connection.execute("UPDATE model_versions SET checkpoint_uri = 'file:///tmp/shared-checkpoint'")
            RegistryStore(connection).register_model(ModelVersionRequest(
                version="shared-alias", base_model="base-v1", checkpoint_uri="file:///tmp/shared-checkpoint"))
            result = RegistryStore(connection).delete_model_version("shared-alias", None, checkpoint_cleanup=cleanup)
            self.assertEqual(result, {"version": "shared-alias", "deleted": True, "checkpoint_deleted": False})
            self.assertIsNotNone(connection.execute(
                "SELECT 1 FROM model_versions WHERE version = 'base-v1'").fetchone())
        cleanup.assert_not_called()

    def test_delete_shared_alias_api_preserves_the_checkpoint_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            shared = Path(directory)
            marker = shared / "weights.safetensors"
            marker.write_bytes(b"weights")
            uri = shared.as_uri()
            with connect(self.settings) as connection:
                connection.execute("UPDATE model_versions SET checkpoint_uri = %s WHERE version = 'base-v1'", (uri,))
                RegistryStore(connection).register_model(ModelVersionRequest(
                    version="shared-api-alias", base_model="base-v1", checkpoint_uri=uri))
            with patch("alvarezgui.app.cfs_checkpoint", return_value=shared):
                response = call(self.app, "DELETE", "/api/v1/model-versions/shared-api-alias", headers=bearer())
            self.assertEqual(response[0], 200, response[2])
            self.assertEqual(json.loads(response[2])["checkpoint_deleted"], False)
            self.assertEqual(marker.read_bytes(), b"weights")

    def test_protected_base_model_cannot_be_deleted(self) -> None:
        with connect(self.settings) as connection:
            for version, base in (("minicpm-v-4.7-1b", "MiniCPM-V"), ("qwen3-vl-8b-instruct", "Qwen3-VL")):
                RegistryStore(connection).register_model(ModelVersionRequest(
                    version=version, base_model=base, status="READY"))
        catalog = json.loads(call(self.app, "GET", "/api/v1/catalog", headers=bearer())[2])
        self.assertEqual({m["version"]: m["protected"] for m in catalog["model_versions"]},
                         {"base-v1": False, "grpo-v1": False, "minicpm-v-4.7-1b": True, "qwen3-vl-8b-instruct": True})
        for version in ("minicpm-v-4.7-1b", "qwen3-vl-8b-instruct"):
            for query in ("", "?cascade_training_runs=true"):
                status, _, payload = call(self.app, "DELETE", f"/api/v1/model-versions/{version}{query}", headers=bearer())
                self.assertEqual((status, json.loads(payload)["detail"]["code"]), (409, "MODEL_PROTECTED"))
            self.assertEqual(json.loads(call(self.app, "GET", f"/internal/v1/model-versions/{version}",
                                             headers=bearer())[2])["status"], "READY")

    def test_delete_model_without_checkpoint_is_idempotent(self) -> None:
        status, _, payload = call(self.app, "DELETE", "/api/v1/model-versions/grpo-v1", headers=bearer())
        self.assertEqual((status, json.loads(payload)), (200, {
            "version": "grpo-v1", "deleted": True, "checkpoint_deleted": False
        }))
        self.assertEqual(call(self.app, "DELETE", "/api/v1/model-versions/grpo-v1", headers=bearer())[0], 404)
        run = {
            "algorithm": "grpo", "base_model": "grpo-v1", "environment_version": "env",
            "reward_version": "reward", "config": {"tasks": [{
                "task_type": "shopping", "app_image": "android-shop-v1"
            }]},
        }
        self.assertEqual(call(
            self.app, "POST", "/api/v1/training/runs", run,
            bearer(**{"Idempotency-Key": "retired-run"}),
        )[0], 404)
        evaluation = {
            "model_versions": ["grpo-v1"],
            "tasks": [{"task_type": "shopping", "app_image": "android-shop-v1"}],
            "trials_per_task": 1,
        }
        self.assertEqual(call(
            self.app, "POST", "/api/v1/evaluations", evaluation,
            bearer(**{"Idempotency-Key": "retired-evaluation"}),
        )[0], 404)
    def test_delete_model_cleanup_failure_leaves_retryable_retired_row(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "retry-v1"
            checkpoint.mkdir()
            with connect(self.settings) as connection:
                RegistryStore(connection).register_model(ModelVersionRequest(
                    version="retry-v1", base_model="MiniCPM-V", checkpoint_uri=checkpoint.as_uri(), status="READY"
                ))
            app = create_app(self.settings.model_copy(update={"checkpoint_cleanup_root": root}))
            with patch("alvarezgui.registry.shutil.rmtree", side_effect=OSError("busy")):
                status, _, payload = call(app, "DELETE", "/api/v1/model-versions/retry-v1", headers=bearer())
            self.assertEqual(status, 503)
            self.assertEqual(json.loads(payload)["detail"]["code"], "CHECKPOINT_CLEANUP_FAILED")
            with connect(self.settings) as connection:
                self.assertEqual(connection.execute(
                    "SELECT status FROM model_versions WHERE version = 'retry-v1'"
                ).fetchone()["status"], "RETIRED")
            catalog = json.loads(call(app, "GET", "/api/v1/catalog", headers=bearer())[2])
            self.assertIn("retry-v1", {model["version"] for model in catalog["model_versions"]})
            task = {
                "task_type": "shopping", "instruction": "buy", "app_image": "android-shop-v1",
                "policy_version": "retry-v1", "max_steps": 1, "runtime_backend": "firecracker",
            }
            self.assertEqual(call(
                app, "POST", "/api/v1/tasks", task,
                bearer(**{"Idempotency-Key": "retired-task"}),
            )[0], 409)
            status, _, _ = call(app, "DELETE", "/api/v1/model-versions/retry-v1", headers=bearer())
            self.assertEqual(status, 200)
            self.assertFalse(checkpoint.exists())

    def test_delete_model_rejects_symlinked_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outside = root.parent / f"outside-{uuid.uuid4().hex}"
            outside.mkdir()
            link = root / "link-v1"
            link.symlink_to(outside, target_is_directory=True)
            try:
                with connect(self.settings) as connection:
                    RegistryStore(connection).register_model(ModelVersionRequest(
                        version="link-v1", base_model="MiniCPM-V", checkpoint_uri=link.as_uri(), status="READY"
                    ))
                app = create_app(self.settings.model_copy(update={"checkpoint_cleanup_root": root}))
                status, _, payload = call(app, "DELETE", "/api/v1/model-versions/link-v1", headers=bearer())
                self.assertEqual(status, 409)
                self.assertEqual(json.loads(payload)["detail"]["code"], "CHECKPOINT_UNMANAGED")
                self.assertTrue(outside.exists())
            finally:
                outside.rmdir()

    def test_delete_training_run_keeps_models_and_evaluations(self) -> None:
        run_body = {"algorithm": "grpo", "base_model": "base-v1", "environment_version": "env", "reward_version": "r",
                    "config": {"tasks": [{"task_type": "shopping", "app_image": "android-shop-v1"}]}}
        run_id = json.loads(call(self.app, "POST", "/api/v1/training/runs", run_body, bearer(**{"Idempotency-Key": "d1"}))[2])["run_id"]
        self.assertEqual(call(self.app, "DELETE", f"/api/v1/training/runs/{run_id}", headers=bearer())[0], 409)
        call(self.app, "POST", "/internal/v1/training/claim", headers=bearer())
        rollout = {"round": 0, "policy_version": "base-v1", "group_size": 2, "max_steps": 1, "temperature": 1.0,
                   "groups": [{"group_id": "g", "task": {"task_type": "shopping", "app_image": "android-shop-v1"}}]}
        call(self.app, "POST", f"/internal/v1/training/runs/{run_id}/rollouts", rollout, bearer())
        call(self.app, "POST", f"/internal/v1/training/runs/{run_id}/metrics",
             {"points": [{"name": "train/loss", "step": 1, "value": 1.0}]}, bearer())
        eval_body = {"model_versions": ["grpo-v1"], "tasks": [rollout["groups"][0]["task"]],
                     "run_id": run_id}
        eval_id = json.loads(call(self.app, "POST", "/api/v1/evaluations", eval_body, bearer(**{"Idempotency-Key": "d2"}))[2])["eval_id"]
        call(self.app, "POST", f"/api/v1/training/runs/{run_id}/cancel", headers=bearer())
        status, _, payload = call(self.app, "DELETE", f"/api/v1/training/runs/{run_id}", headers=bearer())
        self.assertEqual(status, 200, payload)
        self.assertEqual(call(self.app, "GET", f"/api/v1/training/runs/{run_id}", headers=bearer())[0], 404)
        with connect(self.settings) as connection:
            counts = connection.execute(
                """
                SELECT (SELECT count(*) FROM tasks WHERE run_id = %s) AS tasks,
                       (SELECT count(*) FROM training_metrics WHERE run_id = %s) AS metrics,
                       (SELECT run_id FROM evaluations WHERE eval_id = %s) AS eval_run,
                       (SELECT count(*) FROM model_versions WHERE version = 'grpo-v1') AS models
                """,
                (run_id, run_id, eval_id),
            ).fetchone()
        self.assertEqual(dict(counts), {"tasks": 0, "metrics": 0, "eval_run": None, "models": 1})

    def test_scheduler_respects_capacity(self) -> None:
        with connect(self.settings) as connection:
            ConsoleStore(connection).create_evaluation(
                EvaluationRequest(model_versions=["base-v1"], tasks=[{"task_type": "shopping", "app_image": "android-shop-v1"}],
                                  trials_per_task=2), "cap")
            connection.execute("UPDATE evaluations SET model_endpoint = 'http://fake:1', model_token = 't'")
        scheduler = Scheduler(self.settings, self.redis, stream=self.stream, group=self.group, max_active=1)
        self.assertIsNotNone(scheduler.run_once())
        self.assertIsNone(scheduler.run_once())

    def test_node_concurrency_limits_are_set_in_console_within_reported_ceiling(self) -> None:
        beat = {"role": "docker", "capacity": {"sandboxes": 4, "max_sandboxes": 7}, "resources": {}}
        reply = json.loads(call(self.app, "POST", "/internal/v1/nodes/d1/heartbeat", beat, bearer())[2])
        self.assertEqual(reply["capacity"]["sandboxes"], 4)
        path = "/api/v1/nodes/d1/limits"
        self.assertEqual(call(self.app, "PUT", path, {"sandboxes": 6})[0], 401)
        for bad in ({"sandboxes": 8}, {"sandboxes": 0}, {"sandboxes": "6"}, {"gpus": 1}, {}):
            with self.subTest(bad=bad):
                self.assertEqual(call(self.app, "PUT", path, bad, bearer())[0], 422)
        self.assertEqual(call(self.app, "PUT", "/api/v1/nodes/nope/limits", {"sandboxes": 1}, bearer())[0], 404)
        status, _, payload = call(self.app, "PUT", path, {"sandboxes": 6}, bearer())
        self.assertEqual((status, json.loads(payload)["capacity"]["sandboxes"]), (200, 6))
        # The node keeps reporting its own default; the console value wins and reaches the node via the reply.
        reply = json.loads(call(self.app, "POST", "/internal/v1/nodes/d1/heartbeat", beat, bearer())[2])
        self.assertEqual(reply["capacity"], {"sandboxes": 6, "max_sandboxes": 7})
        overview = json.loads(call(self.app, "GET", "/api/v1/overview", headers=bearer())[2])
        self.assertEqual(overview["nodes"][0]["capacity"]["sandboxes"], 6)
        # A node restarted with a smaller ceiling caps the stored value instead of exceeding it.
        reply = json.loads(call(self.app, "POST", "/internal/v1/nodes/d1/heartbeat",
                                {**beat, "capacity": {"sandboxes": 2, "max_sandboxes": 3}}, bearer())[2])
        self.assertEqual(reply["capacity"]["sandboxes"], 3)

    def test_gpu_pool_limits_persist_and_zero_does_not_disable_other_limits(self):
        from alvarezgui.h800_pool import PodPool
        capacity = dict(PodPool(None, '2', '', '').capacity(), cluster=2, max_cluster=2)
        beat = dict(role='gpu', capacity=capacity, resources={'accelerator': 'h800', 'pod_pool': {}})
        heartbeat = '/internal/v1/nodes/h800-k8s/heartbeat'
        path = '/api/v1/nodes/h800-k8s/limits'
        self.assertEqual(call(self.app, 'POST', heartbeat, beat, bearer())[0], 200)
        self.assertEqual(call(self.app, 'PUT', path, {'pool_2g': 2})[0], 401)
        for invalid in [{'pool_2g': -1}, {'pool_2g': 9}, {'pool_2g': True}, {'pool_3g': 1}, {'cluster': 0}]:
            self.assertEqual(call(self.app, 'PUT', path, invalid, bearer())[0], 422)
        for count in [3, 0]:
            values = dict(pool_1g=0, pool_2g=count, pool_4g=0, pool_8g=0)
            self.assertEqual(call(self.app, 'PUT', path, values, bearer())[0], 200)
            effective = json.loads(call(self.app, 'POST', heartbeat, beat, bearer())[2])['capacity']
            self.assertEqual(effective, {**capacity, **values})
            overview = json.loads(call(self.app, 'GET', '/api/v1/overview', headers=bearer())[2])
            self.assertEqual(overview['nodes'][0]['capacity'], effective)

    def test_node_heartbeat_and_overview(self) -> None:
        beat = {"role": "gpu", "capacity": {"gpus": 1}, "resources": {"gpus": []}, "heartbeat_interval_seconds": 10}
        self.assertEqual(call(self.app, "POST", "/internal/v1/nodes/gpu-1/heartbeat", beat, bearer())[0], 200)
        overview = json.loads(call(self.app, "GET", "/api/v1/overview", headers=bearer())[2])
        self.assertEqual([(n["node_id"], n["status"]) for n in overview["nodes"]], [("gpu-1", "READY")])
        self.assertNotIn("sandboxes", overview)  # Fetched per node, only when expanded.
        status, _, payload = call(self.app, "GET", "/api/v1/sandboxes?node_id=gpu-1", headers=bearer())
        self.assertEqual((status, json.loads(payload)), (200, []))
        with connect(self.settings) as connection:
            connection.execute("UPDATE nodes SET last_heartbeat_at = CURRENT_TIMESTAMP - INTERVAL '1 minute'")
        overview = json.loads(call(self.app, "GET", "/api/v1/overview", headers=bearer())[2])
        self.assertEqual(overview["nodes"][0]["status"], "UNREACHABLE")


class ConsolePureTest(unittest.TestCase):
    def test_sft_preview_and_admission_share_validation_without_queueing(self):
        from alvarezgui.config import Settings
        with tempfile.TemporaryDirectory() as tmp, patch('alvarezgui.app.get_db', side_effect=lambda _: iter([MagicMock()])), \
                patch('alvarezgui.app.RegistryStore') as store:
            app = create_app(Settings(data_dir=Path(tmp), console_password=SecretStr(PASSWORD)))
            source = Path(tmp) / 'train.jsonl'
            row = dict(episode_id='toy:1', group_id='toy', step_id=0, conversations=[
                dict(role='user', content='next'), dict(role='assistant', content='{"type":"back"}')])
            source.write_text(''.join(json.dumps(dict(row, id=str(i))) + '\n' for i in range(7)))
            store.return_value.list_datasets.return_value = [dict(dataset_version='toy', source=source.as_uri())]
            body = dict(algorithm='sft', base_model='m', dataset_version='toy', environment_version='env',
                        reward_version='reward', config=dict(epochs=2, gradient_accumulation=4, sft_plan=dict(schedule='cosine')))
            status, _, raw = call(app, 'POST', '/api/v1/training/preview', body, bearer())
            self.assertEqual(status, 200, raw)
            self.assertEqual(json.loads(raw)['updates'], 4)
            body['config']['sft_plan'].update(sampling='adaptive', stages=[
                dict(percent=50, multipliers={'basic': 1.5}), dict(percent=50, multipliers={'hard': 2})])
            status, _, raw = call(app, 'POST', '/api/v1/training/preview', body, bearer())
            self.assertEqual(status, 200, raw)
            self.assertEqual([s['counts'] for s in json.loads(raw)['stages']], [{'basic': 7}, {'basic': 7}])
            body['config']['sft_plan']['correction_weight'] = 2
            for path in ('preview', 'runs'):
                status, _, raw = call(app, 'POST', '/api/v1/training/' + path, body, bearer(**{'Idempotency-Key': 'test'}))
                self.assertEqual(status, 422, raw)
                self.assertIn('correction', json.loads(raw)['detail'])
            store.return_value.create_training_run.assert_not_called()
    def test_step_seed_varies_per_step_and_trial(self) -> None:
        from alvarezgui.consumer import _step_seed

        seeds = {_step_seed(trial, step) for trial in range(5) for step in range(50)}
        self.assertEqual(len(seeds), 250)
        self.assertIsNone(_step_seed(None, 3))

    def test_automatic_evaluation_does_not_pin_rollout_backend(self) -> None:
        for backend in ("emulator", "firecracker", None):
            with self.subTest(backend=backend):
                cp = MagicMock()
                cp.call.side_effect = lambda method, path, *args: (
                    {"model_versions": []} if path == "/api/v1/catalog" else {"eval_id": "eval-test", "adapter": False})
                agent = TrainingAgent(cp, work_root=Path("/tmp"))
                run = {"run_id": "run-sft", "algorithm": "sft", "base_model": "base-v1",
                       "config": {"eval_trials": 2, "max_steps": 10, "eval_tasks": [
                           {"task_type": "android_world", "app_image": "android_world:MarkorCreateFolder:1000000"}]}}
                if backend is not None:
                    run["runtime_backend"] = backend
                agent.publish(run, "sft-final")
                evaluation = next(call for call in cp.call.call_args_list if call.args[1] == "/api/v1/evaluations")
                self.assertEqual(evaluation.args[2]["runtime_backend"], "auto")
                self.assertEqual(evaluation.args[2]["model_versions"], ["sft-final"])  # base not re-evaluated
                self.assertEqual(evaluation.args[2]["tasks"], run["config"]["eval_tasks"])
                self.assertEqual(evaluation.args[2]["accelerator"], "h800")

    def test_online_retention_keeps_latest_and_periodic_rounds(self) -> None:
        cp = MagicMock()
        agent = TrainingAgent(cp, work_root=Path('/tmp'))
        run = {'run_id': 'run_x', 'config': {'checkpoint_every': 5}}
        uri = 'file:///cfs/alvarez-checkpoints/run_x/round-'
        versions = [{'run_id': 'run_x', 'version': f'g-r{n}', 'checkpoint_uri': uri + str(n),
                     'kind': 'checkpoint', 'status': 'REGISTERED'} for n in range(19)]
        versions.extend([dict(versions[0], version='other-run', run_id='run_y'),
                         dict(versions[0], version='promoted', kind='model'),
                         dict(versions[0], version='other-dir', checkpoint_uri='file:///other/round-0')])
        deleted = []

        def call(method, path, *args):
            if path == '/api/v1/catalog':
                return {'model_versions': versions}
            if method == 'DELETE':
                deleted.append(path.split('/')[-1])
            return {}

        cp.call.side_effect = call
        agent.prune_checkpoints(run, 'g-r17', online_uri=uri + '16')  # Mismatched registration.
        self.assertEqual(deleted, [])
        agent.prune_checkpoints(run, 'g-r17', online_uri=uri + '17')
        self.assertEqual(deleted, [f'g-r{n}' for n in range(17) if n not in (4, 9, 14)])
        deleted.clear()
        run['config']['checkpoint_every'] = None
        agent.prune_checkpoints(run, 'g-r18', online_uri=uri + '18')
        self.assertEqual(deleted, [f'g-r{n}' for n in range(18)])

    def test_publish_promotes_prunes_outside_retention_and_evaluates(self) -> None:
        uri = lambda name: f"file:///home/alvarez-checkpoints/run_x/{name}"
        self.assertTrue(checkpoint_retained(uri("final"), None))
        self.assertTrue(checkpoint_retained(uri("round-4"), 5))  # round-4 is the 5th round
        self.assertFalse(checkpoint_retained(uri("round-5"), 5))
        self.assertFalse(checkpoint_retained(uri("round-4"), None))
        self.assertTrue(checkpoint_retained(uri("epoch-4"), 2))
        self.assertFalse(checkpoint_retained(uri("epoch-3"), 2))
        self.assertTrue(checkpoint_retained("file:///home/alvarez-checkpoints/merged/m", 2))
        versions = [{"version": f"g-r{n}", "run_id": "run_x", "status": "REGISTERED", "checkpoint_uri": uri(f"round-{n}")}
                    for n in range(6)]
        versions.append({"version": "other-r0", "run_id": "run_y", "status": "REGISTERED", "checkpoint_uri": uri("round-0")})
        deleted = []

        def call(method, path, body=None, headers=None):
            if path == "/api/v1/catalog":
                return {"model_versions": versions}
            if path.startswith("/internal/v1/model-versions/"):
                return {"adapter": False}
            if not path.startswith("/api/v1/model-versions/"):
                return {"eval_id": "e"}
            if method == "DELETE":
                deleted.append(path.split("/")[4])
            return {}

        cp = MagicMock()
        cp.call.side_effect = call
        agent = TrainingAgent(cp, work_root=Path("/tmp"))
        agent.publish({"run_id": "run_x", "base_model": "b", "config": {
            "checkpoint_every": 2, "eval_trials": 1, "max_steps": 1,
            "eval_tasks": [{"task_type": "shopping", "app_image": "android-shop-v1"}]}}, "g-r5")
        self.assertEqual(cp.call.call_args_list[0].args[:2], ("POST", "/api/v1/model-versions/g-r5/promote"))
        # Every 2nd round stays (r1, r3) and the model r5 stays.
        self.assertEqual(deleted, ["g-r0", "g-r2", "g-r4"])
        paths = [c.args[1] for c in cp.call.call_args_list]
        self.assertGreater(paths.index("/api/v1/evaluations"), paths.index("/api/v1/model-versions/g-r4"))

    def test_publish_merges_an_adapter_once_and_defers_its_evaluation(self) -> None:
        run = {"run_id": "run_x", "base_model": "b", "config": {
            "eval_trials": 1, "max_steps": 1, "eval_tasks": [{"task_type": "shopping", "app_image": "android-shop-v1"}]}}

        def call(method, path, body=None, headers=None):
            if path.startswith("/internal/v1/model-versions/"):
                return {"adapter": True}
            if path == "/api/v1/catalog":
                return {"model_versions": []}
            return {}

        with tempfile.TemporaryDirectory() as directory:
            cp = MagicMock()
            cp.call.side_effect = call
            agent = TrainingAgent(cp, work_root=Path(directory))
            agent.publish(run, "m-final")
            merge = next(c for c in cp.call.call_args_list if c.args[1] == "/api/v1/model-versions/m-final/merge")
            self.assertEqual(merge.args[2], {"target_version": "m-final-merged"})
            paths = [c.args[1] for c in cp.call.call_args_list]
            self.assertNotIn("/api/v1/evaluations", paths)  # the merged version does not exist yet
            pending = json.loads((Path(directory) / "run_x" / "auto-eval.json").read_text())
            self.assertEqual(pending["body"]["model_versions"], ["m-final-merged"])
            self.assertEqual(pending["idempotency_key"], "run_x:auto-eval")
            long_version = "m" * 100 + "-final"
            self.assertEqual(agent.merge_once(run, long_version), "run_x-merged")

    def test_publish_evaluates_full_weights_without_merging(self) -> None:
        run = {"run_id": "run_x", "base_model": "b", "config": {
            "eval_trials": 1, "max_steps": 1, "eval_tasks": [{"task_type": "shopping", "app_image": "android-shop-v1"}]}}

        def call(method, path, body=None, headers=None):
            if path.startswith("/internal/v1/model-versions/"):
                return {"adapter": False}
            if path == "/api/v1/catalog":
                return {"model_versions": []}
            return {"eval_id": "e"}

        with tempfile.TemporaryDirectory() as directory:
            cp = MagicMock()
            cp.call.side_effect = call
            agent = TrainingAgent(cp, work_root=Path(directory))
            agent.publish(run, "m-final")
            paths = [c.args[1] for c in cp.call.call_args_list]
            self.assertFalse([p for p in paths if p.endswith("/merge")])
            evaluation = next(c for c in cp.call.call_args_list if c.args[1] == "/api/v1/evaluations")
            self.assertEqual(evaluation.args[2]["model_versions"], ["m-final"])
            self.assertFalse((Path(directory) / "run_x" / "auto-eval.json").exists())

    def test_merge_failure_retries_publication_without_evaluating_the_adapter(self) -> None:
        run = {"run_id": "run_x", "base_model": "b", "config": {
            "eval_trials": 1, "max_steps": 1, "eval_tasks": [{"task_type": "shopping", "app_image": "android-shop-v1"}]}}

        def call(method, path, body=None, headers=None):
            if path.startswith("/internal/v1/model-versions/"):
                return {"adapter": True}
            if path.endswith("/merge"):
                raise HTTPError("http://cp", 500, "boom", None, None)
            if path == "/api/v1/catalog":
                return {"model_versions": []}
            return {"eval_id": "e"}

        with tempfile.TemporaryDirectory() as directory:
            cp = MagicMock()
            cp.call.side_effect = call
            agent = TrainingAgent(cp, work_root=Path(directory))
            with self.assertRaises(HTTPError):
                agent.publish(run, "m-final")
            self.assertNotIn("/api/v1/evaluations", [c.args[1] for c in cp.call.call_args_list])
            self.assertFalse((Path(directory) / "run_x" / "auto-eval.json").exists())

    def test_register_epochs_registers_epoch_models_in_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for epoch in (10, 2, 4):
                (root / f"epoch-{epoch}").mkdir()
                (root / f"epoch-{epoch}/config.json").write_text("{}")
                (root / f"epoch-{epoch}/metrics.json").write_text(json.dumps({"epoch": epoch}))
            (root / ".epoch-6.incomplete").mkdir()
            (root / "final").mkdir()
            cp = MagicMock()
            agent = TrainingAgent(cp, work_root=root)
            agent.register_epochs({"run_id": "run_x", "base_model": "b", "config": {"model_name": "m"}}, root)
            bodies = [c.args[2] for c in cp.call.call_args_list if c.args[1] == "/internal/v1/model-versions"]
            self.assertEqual([b["version"] for b in bodies], ["m-e2", "m-e4", "m-e10"])
            self.assertEqual({b["run_id"] for b in bodies}, {"run_x"})
            self.assertEqual(bodies[0]["metrics"], {"epoch": 2})

    def test_finished_rollouts_waits_for_runtime_error_retries(self) -> None:
        done = [{"outcome": "success", "attempts": 1}, {"outcome": "error", "attempts": 1}]
        retries = iter([[{"task_id": "t"}], []])
        cp = MagicMock()
        cp.call.side_effect = lambda method, path, body=None: (
            {"status": "RUNNING", "tasks": done} if method == "GET"
            else {"tasks": next(retries)} if path.endswith("/retry") else {})
        agent = TrainingAgent(cp, work_root=Path("/tmp"))
        run = {"run_id": "run_x"}
        self.assertIsNone(agent.finished_rollouts(run, 2))  # Retry queued: keep waiting.
        retry_call = next(c for c in cp.call.call_args_list if c.args[0] == "POST" and c.args[1].endswith("/retry"))
        self.assertEqual(retry_call.args[2], {"round": 2, "max_attempts": 6})
        self.assertEqual(agent.finished_rollouts(run, 2), done)  # Attempts used up: train without it.
        self.assertEqual(rollout_metrics([{**r, "reward_total": 1.0, "steps": 1, "group_id": "g"} for r in done]
                                         + [{"outcome": "success", "attempts": 3, "reward_total": 0.0, "steps": 1,
                                             "group_id": "g"}])["rollout/retries"], 2.0)

    def test_rollout_retry_backoff_keeps_round_waiting(self) -> None:
        tasks = [{"episode_id": "e", "group_id": "g", "outcome": "error", "reward_total": 0.0,
                  "steps": 0, "attempts": 1}]
        cp = MagicMock()
        cp.call.side_effect = lambda method, path, body=None: (
            {"status": "RUNNING", "tasks": tasks} if method == "GET"
            else {"tasks": [], "deferred": 1} if path.endswith("/retry") else {})
        agent = TrainingAgent(cp, work_root=Path("/tmp"))
        self.assertIsNone(agent.finished_rollouts({"run_id": "run_x"}, 0))

    def test_zero_variance_groups_get_bounded_refills_with_fresh_slots(self) -> None:
        state = {"tasks": [
            {"episode_id": f"e{i}", "policy_version": "p", "task_type": "shopping", "app_image": "android-shop-v1",
             "instruction": "i", "group_id": "g", "outcome": "unsuccessful", "reward_total": 0.0, "attempts": 1}
            for i in range(2)
        ]}
        cp = MagicMock()
        cp.call.side_effect = lambda method, path, body=None: (
            {"status": "RUNNING", "tasks": state["tasks"]} if method == "GET" else {"tasks": []})
        agent = TrainingAgent(cp, work_root=Path("/tmp"))
        run = {"run_id": "run_x", "config": {"group_size": 2, "mixed_group_resamples": 1, "max_steps": 3,
                                             "temperature": 1.0, "seed": 7}}
        self.assertIsNone(agent.finished_rollouts(run, 0))
        refill = next(c for c in cp.call.call_args_list
                      if c.args[0] == "POST" and c.args[1].endswith("/rollouts"))
        self.assertEqual(refill.args[2]["slot_offset"], 2)
        self.assertEqual(refill.args[2]["seed"], 7)
        state["tasks"] += [{**state["tasks"][0], "episode_id": "e2", "outcome": "success", "reward_total": 1.0},
                           {**state["tasks"][0], "episode_id": "e3"}]
        self.assertEqual(len(agent.finished_rollouts(run, 0)), 4)  # Mixed after refill: train all 4.
        for task in state["tasks"]:
            task["outcome"], task["reward_total"] = "unsuccessful", 0.0
        self.assertEqual(len(agent.finished_rollouts(run, 0)), 4)  # Still zero, but the budget is exhausted.
        self.assertEqual(sum(c.args[0] == "POST" and c.args[1].endswith("/rollouts")
                             for c in cp.call.call_args_list), 1)

    def test_invalid_output_is_penalized_and_its_step_trains(self) -> None:
        from alvarezgui.training_agent import INVALID_OUTPUT_REWARD

        step = lambda i, raw, **extra: {"step_id": i, "done": False, "observation": {},
                                        "model_output": {"raw_output": raw, **extra}}
        tasks = [
            {"episode_id": "ok", "group_id": "g", "outcome": "success", "reward_total": 1.0, "instruction": "i",
             "step_records": [step(0, '{"type":"tap","x":300,"y":600}')]},
            {"episode_id": "bad", "group_id": "g", "outcome": "invalid_output", "reward_total": 0.0, "instruction": "i",
             "step_records": [step(0, '{"type":"tap","x":300,"y":600}'),
                              step(1, '{"type":"tap","x":400,800}', invalid=True), step(2, None, invalid=True)]},
        ]
        cp = MagicMock()
        cp.call.return_value = {"status": "RUNNING", "tasks": tasks}
        agent = TrainingAgent(cp, work_root=Path("/tmp"))
        rollouts = agent.finished_rollouts({"run_id": "run_x"}, 0)
        self.assertEqual([r["reward_total"] for r in rollouts], [1.0, INVALID_OUTPUT_REWARD])
        rows = agent.rows({"run_id": "run_x", "algorithm": "dr_grpo", "config": {"max_steps": 20}}, 0, rollouts)
        by_id = {row["id"]: row for row in rows}
        # The rejected output trains with the episode's negative advantage; an output with no text is skipped.
        self.assertEqual(sorted(by_id), ["bad-step-0", "bad-step-1", "ok-step-0"])
        self.assertTrue(by_id["bad-step-1"]["invalid_output"])
        self.assertNotIn("invalid_output", by_id["bad-step-0"])
        self.assertLess(by_id["bad-step-1"]["advantage"], 0)
        self.assertGreater(by_id["ok-step-0"]["advantage"], 0)
        # Every kept row's screenshot is downloaded (in parallel) to the path the row names.
        self.assertEqual(sorted((c.args[0], str(c.args[1])) for c in cp.download.call_args_list),
                         sorted((f"/api/v1/episodes/{row['episode_id']}/steps/{row['step_id']}/screenshot", row["image"])
                                for row in rows))
        cp.download.side_effect = OSError("gone")
        with self.assertRaises(OSError):  # A failed download fails the round instead of training without its image.
            agent.rows({"run_id": "run_x", "algorithm": "dr_grpo", "config": {"max_steps": 20}}, 0, rollouts)
        cp.call.return_value = {"status": "RUNNING", "tasks": [{**t, "reward_total": 0.0} for t in tasks]}
        custom = agent.finished_rollouts({"run_id": "run_x", "config": {"invalid_output_reward": -0.5}}, 0)
        self.assertEqual(custom[1]["reward_total"], -0.5)

    def test_round_tasks_cover_pool_before_repeating(self) -> None:
        pool = [{"task_type": "android_world", "app_image": f"android_world:MarkorCreateFolder:{i}"} for i in range(5)]
        config = {"tasks": pool, "tasks_per_round": 2, "seed": 7}
        rounds = [round_tasks(config, number) for number in range(5)]
        self.assertEqual(rounds, [round_tasks(config, number) for number in range(5)])  # resumable
        self.assertTrue(all(len(tasks) == 2 for tasks in rounds))
        picks = [task["app_image"] for tasks in rounds for task in tasks]
        self.assertEqual(sorted(picks[:5]), sorted(t["app_image"] for t in pool))
        self.assertEqual(sorted(picks[5:10]), sorted(t["app_image"] for t in pool))
        self.assertEqual(round_tasks({"tasks": pool}, 3), pool)  # legacy runs: whole pool every round

    def test_task_sets_expand_into_training_and_evaluation_tasks(self) -> None:
        config = TrainingConfig(train_set="android_world-train", eval_set="android_world-eval", tasks_per_round=4)
        self.assertEqual((len(config.tasks), len(config.eval_tasks)), (95, 116))
        self.assertTrue(all(t.app_image.endswith(":1000000") for t in config.eval_tasks))
        # No task or trial ceiling.
        EvaluationRequest(model_versions=[f"v{i}" for i in range(6)],
                          tasks=[t.model_dump() for t in config.eval_tasks], trials_per_task=50)
        # A stored, already-expanded config can be submitted again.
        TrainingConfig(**config.model_dump())
        for bad, message in (
            ({"train_set": "android_world-train", "eval_set": "android_world-eval"}, "tasks_per_round is required"),
            ({"train_set": "nope"}, "unknown task set"),
            ({"eval_set": "android_world-eval-easy"}, "unknown task set"),
            ({"eval_set": "osworld-eval"}, "unknown task set"),
            ({"train_set": "android_world-eval"}, "not a training set"),
            ({"eval_set": "android_world-train"}, "not an evaluation set"),
            ({"eval_set": "android_world-eval", "eval_tasks": [{"task_type": "shopping", "app_image": "android-shop-v1"}]},
             "conflicts"),
        ):
            with self.subTest(bad), self.assertRaisesRegex(ValidationError, message):
                TrainingConfig(**bad)
        cp = MagicMock()
        cp.call.return_value = {"eval_id": "eval-test"}
        agent = TrainingAgent(cp, work_root=Path("/tmp"))
        agent.queue_evaluation({"run_id": "r", "base_model": "b", "config": config.model_dump(mode="json")}, "v")
        evaluation = next(call for call in cp.call.call_args_list if call.args[1] == "/api/v1/evaluations")
        self.assertEqual(evaluation.args[2]["tasks"], config.model_dump(mode="json")["eval_tasks"])
        self.assertEqual(evaluation.args[2]["accelerator"], "h800")
        self.assertEqual(evaluation.args[2]["model_versions"], ["v"])
        # Without an evaluation set the run is not evaluated on its training pool.
        cp.reset_mock()
        pool_only = TrainingConfig(train_set="android_world-train", tasks_per_round=4)
        agent.queue_evaluation({"run_id": "r", "base_model": "b", "config": pool_only.model_dump(mode="json")}, "v")
        self.assertFalse([c for c in cp.call.call_args_list if c.args[1] == "/api/v1/evaluations"])

    def test_named_training_artifact_version(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "config.json").write_text("{}", encoding="utf-8")
            control_plane = MagicMock()
            agent = TrainingAgent(control_plane, work_root=output / "work")
            version = agent.register(
                {"run_id": "run_random", "base_model": "base-v1", "config": {"model_name": "mobile-grpo"}},
                output,
                {},
                "r0",
            )
            self.assertEqual(version, "mobile-grpo-r0")
            register_call = next(
                call for call in control_plane.call.call_args_list
                if call.args[1] == "/internal/v1/model-versions"
            )
            self.assertEqual(register_call.args[2]["version"], "mobile-grpo-r0")

    def test_trial_outcome(self) -> None:
        self.assertEqual(trial_outcome("SUCCEEDED", {}), "success")
        self.assertEqual(trial_outcome("FAILED", {"final_reward": {"total": 0}}), "unsuccessful")
        self.assertEqual(trial_outcome("FAILED", {"error": "model service returned HTTP 422"}), "error")
        self.assertEqual(trial_outcome("FAILED", {"error": "model service returned HTTP 422: invalid thought-action-v1 output"}), "invalid_output")
        self.assertEqual(trial_outcome("FAILED", {"error": "maximum task steps exceeded"}), "max_steps")
        self.assertEqual(trial_outcome("FAILED", {"error": "sandbox lease expired"}), "error")
        self.assertEqual(trial_outcome("WAITING_MODEL", None), "running")

    def test_trial_summary_excludes_infrastructure_errors(self) -> None:
        trials = [
            {"outcome": outcome, "task_type": "android_world", "app_image": app_image,
             "model_steps": 1, "latencies_ms": [10], "reward_total": reward, "steps": 1}
            for outcome, app_image, reward in (("success", "a", 1), ("error", "a", 0), ("error", "b", 0))
        ]
        summary = summarize_trials(trials)
        self.assertEqual((summary["trials"], summary["finished"], summary["scored"]), (3, 3, 1))
        self.assertEqual((summary["successes"], summary["success_rate"]), (1, 1.0))
        self.assertEqual((summary["tasks_scored"], summary["tasks_passed"], summary["pass_at_k"]), (1, 1, 1.0))
        self.assertEqual(summary["outcomes"]["error"], 2)

    def test_osworld_coverage_and_raw_scores_do_not_drop_missing_trials(self) -> None:
        trials = [dict(task_type='osworld', app_image=f'osworld:app/{i}', outcome=outcome,
                       reward_total=reward, graded=graded, model_steps=1, steps=1, latencies_ms=[])
                  for i, (outcome, reward, graded) in enumerate([
                      ('success', 1, True), ('unsuccessful', 0.5, True), ('unsuccessful', 0, True),
                      ('invalid_output', 0, False), ('error', 0, False), ('canceled', 0, False)])]
        trials[1]['termination_reason'] = 'max_steps'
        summary = summarize_trials(trials)
        self.assertEqual((summary['graded'], summary['trials'], summary['graded_at_limit']), (3, 6, 1))
        self.assertEqual(summary['grading_coverage'], 0.5)
        self.assertEqual(summary['mean_graded_reward'], 0.5)
        self.assertEqual(summary['mean_all_reward'], 0.25)
        self.assertEqual(summary['mean_reward'], 1.5 / 4)
        self.assertIsNone(summarize_trials(trials[3:])['mean_graded_reward'])
        trials[-1]['outcome'] = 'queued'
        self.assertIsNone(summarize_trials(trials)['mean_all_reward'])

    def test_screenshot_path_stays_inside_roots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp, "runs")
            root.mkdir()
            inside = root / "a.png"
            inside.write_bytes(b"png")
            outside = Path(tmp, "secret.png")
            outside.write_bytes(b"x")
            Path(root, "link.png").symlink_to(outside)
            self.assertEqual(screenshot_path(inside.as_uri(), [root]), inside.resolve())
            self.assertIsNone(screenshot_path(outside.as_uri(), [root]))
            self.assertIsNone(screenshot_path(f"file://{root}/../secret.png", [root]))
            self.assertIsNone(screenshot_path((root / "link.png").as_uri(), [root]))
            self.assertIsNone(screenshot_path("http://example.com/a.png", [root]))

    def test_lora_configuration_and_agent_forwarding(self) -> None:
        config = TrainingConfig(finetuning_method="lora", seed=42,
                                train_merger_mlp=True, batch_size=4,
                                cache_preprocessed=True, gradient_checkpointing=False, shuffle=True)
        request = dict(algorithm="sft", base_model="base", dataset_version="data",
                       environment_version="env", reward_version="reward", config=config)
        self.assertEqual(TrainingRunRequest(**request).config.output_format, "action-v1")
        with self.assertRaises(ValidationError):
            TrainingConfig(output_format="unsupported-v1")
        self.assertTrue(TrainingConfig().shuffle)  # SFT reshuffles by default
        policy = dict(request, algorithm="grpo", dataset_version=None,
                      config=TrainingConfig(train_set="android_world-train", tasks_per_round=4))
        self.assertFalse(TrainingRunRequest(**policy).config.shuffle)  # policy runs keep rollout order
        with self.assertRaisesRegex(ValidationError, "shuffling"):
            TrainingRunRequest(**{**policy, "config": TrainingConfig(train_set="android_world-train",
                                                                    tasks_per_round=4, shuffle=True)})
        for algorithm in ("grpo", "gigpo"):
            with self.assertRaises(ValidationError):
                TrainingRunRequest(**{**request, "algorithm": algorithm})
            policy_lora = TrainingRunRequest(**{**request, "algorithm": algorithm, "dataset_version": None,
                                                "config": TrainingConfig(finetuning_method="lora", train_set="android_world-train",
                                                                         tasks_per_round=4, eval_set="android_world-eval")})
            self.assertEqual(policy_lora.config.finetuning_method, "lora")
            fast = TrainingConfig(train_set="android_world-train", tasks_per_round=4, eval_set="android_world-eval",
                                  batch_size=4, cache_preprocessed=True, gradient_checkpointing=False)
            self.assertEqual(TrainingRunRequest(**{**request, "algorithm": algorithm, "dataset_version": None,
                                                   "config": fast}).config.batch_size, 4)
        with self.assertRaisesRegex(ValidationError, "requires LoRA"):
            TrainingRunRequest(**{**request, "config": config.model_copy(update={"finetuning_method": "full"})})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            agent = TrainingAgent(MagicMock(), work_root=root)
            options = train_options(config.model_dump(), "sft")  # What run_pod hands policy_training.train.
            self.assertEqual(options["finetuning_method"], "lora")
            self.assertEqual(options["output_format"], "action-v1")
            self.assertEqual(options["seed"], 42)
            self.assertTrue(options["train_merger_mlp"])
            self.assertEqual(options["batch_size"], 4)
            self.assertTrue(options["cache_preprocessed"])
            self.assertFalse(options["gradient_checkpointing"])
            self.assertTrue(options["shuffle"])
            (root / "adapter_config.json").write_text("{}")
            self.assertEqual(agent.register({"run_id": "r", "base_model": "base"}, root, {}, "final"), "r-final")
            registered = next(c.args[2] for c in agent.cp.call.call_args_list if c.args[1] == "/internal/v1/model-versions")
            self.assertEqual(registered["metrics"]["finetuning_method"], "lora")

    @unittest.skipUnless(shutil.which("node"), "Node is required to check the data page")
    def test_data_page_loads_both_registries_from_catalog_only(self):
        source = Path(__file__, "../../src/alvarezgui/console/app.js").resolve().read_text()
        script = source[source.index("async function dataPage()"):source.index("async function qcReport(")] + """
const assert = require('node:assert/strict');
const urls = [], view = {replaceChildren(...children) {this.children = children;}};
const api = async url => {urls.push(url); return {datasets: [], task_sets: []};};
const h = (...params) => params, pageHeading = h, table = h;
dataPage().then(() => {
  assert.deepEqual(urls, ['/api/v1/catalog']);
  assert.deepEqual(view.children.filter(c => c[0] === 'h3').map(c => c[2]), ['离线轨迹数据集', '题目集']);
});
"""
        subprocess.run(["node", "-e", script], check=True)

    @unittest.skipUnless(shutil.which("node"), "Node is required to check console table interactions")
    def test_table_previews_keep_row_actions_controls_and_full_values(self):
        source = Path(__file__, "../../src/alvarezgui/console/app.js").resolve().read_text()
        script = source[source.index("function cellPreview"):source.index("function poll(")] + """
const assert = require('node:assert/strict');
class Node { addEventListener() {} }
class HTMLImageElement extends Node {}
const h = (tag, attrs, ...items) => Object.assign(new Node(), {tag, ...attrs, children: items.flat(Infinity).filter(v => v != null)});
let opened, clicks = 0;
const detailDialog = label => ({content: {replaceChildren: node => { opened = [label, node]; }}});
const row = {id: 'task', count: 0, notes: 'a long note'};
const action = () => clicks++;
const click = node => node.onclick({stopPropagation() {}});
const preview = tableCell({label:'notes', key:'notes'}, row, action, false).children[0];
preview.clientWidth = preview.scrollWidth = 80;
click(preview);
assert.equal(clicks, 1);
preview.scrollWidth = 100;
click(preview);
assert.equal(clicks, 1);
assert.equal(opened[1].children[0], row.notes);
const zero = tableCell({label:'count', key:'count', detail: r => `total: ${r.count}`}, row).children[0];
assert.equal(zero.children[0], 0);
click(zero);
assert.equal(opened[1].children[0], 'total: 0');
const control = h('select', {});
const grid = table([{label:'action', render: () => control}], [row], {onClick: action, expand: () => 'detail', footer: 'upload'});
const [, body, footer] = grid.children[0].children;
const [normal, expanded] = body.children;
assert.equal(normal.children[0].children[0], control);
normal.onclick({target: {closest: () => control}});
assert.equal(clicks, 1);
assert.equal(expanded.class, 'expanded');
assert.equal(footer.tag, 'tfoot');
"""
        subprocess.run(["node", "-e", script], check=True)

    @unittest.skipUnless(shutil.which('node'), 'Node is required for RSI confirmation tests')
    def test_rsi_student_confirmation_applies_to_start_resume_and_retry(self):
        source = Path(__file__, '../../src/alvarezgui/console/app.js').resolve().read_text()
        script = source[source.index('const RSI_NEXT ='):source.index('function rsiStep(')]
        script += source[source.index('function rsiActions('):source.index('function rsiCounts(')] + """
const assert = require('node:assert/strict');
const h = (tag,attrs,...children) => children.flat();
const actionButton = (label, question, click) => ({label, question, click, dataset:{}});
const api = path => path;
for (const status of ['DIAGNOSED','PAUSED','FAILED']) {
  for (const [same_state,record,query] of [[true,12,'&student=auto'],[true,11,'&student=online'],[false,12,'']]) {
    const [button] = rsiActions({round_id:'r',status,diagnosis:{same_state,stage_versions:{record}}});
    assert.equal(button.click(), '/api/v1/rsi/rounds/r/start?step=record'+query);
    assert.equal(button.question.includes('学生提议'), same_state);
    assert.equal(button.question.includes('临时 H800'), query === '&student=auto');
  }
}
"""
        subprocess.run(['node', '-e', script], check=True)

    @unittest.skipUnless(shutil.which("node"), "Node is required to check RSI workflow steps")
    def test_rsi_flow_tracks_seven_steps_and_distinguishes_pending_verdict(self):
        source = Path(__file__, "../../src/alvarezgui/console/app.js").resolve().read_text()
        script = source[source.index("const RSI_STEPS"):source.index("async function rsiPage")] + r"""
const assert = require('node:assert/strict');
const h = (tag, attrs, ...items) => ({tag, ...attrs, children:items.flat(Infinity)});
assert.deepEqual(RSI_STEPS.map(s => s[0]),Array.from('一二三四五六七',n=>`第${n}步`));
assert.equal(RSI_STEPS[3][1], '自动质量审核');
assert.equal(rsiStep(),1);
for (const [status, step] of Object.entries({DIAGNOSING:2, DIAGNOSED:2, RECORDING:3, PAUSED:3, RECORDED:4,
  REVIEWING:4, REVIEWED:4, BUILDING:5, BUILT:5, SUBMITTED:5, EVALUATING:6})) {
  const steps = rsiFlow({status,diagnosis:{visual_progress:{finished:true}}}).children[0].children;
  assert.equal(steps.filter(s=>s.class==='done').length,step-1);
  assert.equal(steps[step-1]['aria-current'],'step');
}
assert.equal(rsiStep({status:'EVALUATING',evaluation_finished:true}),7);
assert.equal(rsiStep({status:'EVALUATING',evaluation_finished:true,decision:{invalid:true}}),6);
assert.equal(rsiStep({status:'EVALUATING',evaluation_finished:true,decision:{old_recheck:true}}),6);
for (const status of ['PROMOTED','ROLLED_BACK']) {
  assert(rsiFlow({status,diagnosis:{review_sha256:'hash'}}).children[0].children.every(s=>s.class==='done'));
  assert.notEqual(rsiFlow({status}).children[0].children[3].class, 'done');
}
for (const status of ['FAILED','CANCELED']) {
  assert(rsiFlow({status}).children[0].children.every(s=>!s['aria-current'] && !s.class));
}
"""
        subprocess.run(["node", "-e", script], check=True)

    @unittest.skipUnless(shutil.which('node'), 'Node is required for RSI audit UI tests')
    def test_rsi_audit_totals_and_missing_review(self):
        source = Path(__file__, '../../src/alvarezgui/console/app.js').resolve().read_text()
        script = source[source.index('const RSI_AUDIT_LABELS'):source.index('function rsiSummary(')]
        script += source[source.index('function auditStep('):source.index('async function rsiEpisodeDialog(')] + r'''
const assert = require('node:assert/strict');
const h = (tag,attrs,...items) => ({tag,...attrs,children:items.flat(Infinity)});
const p = {teacher:'teacher', total:6, processed:4, current:{episode_id:'e4',completed:40,total:42},episodes:{
  e1:{steps:4,issues:{}},e2:{steps:3,issues:{wrong:1,memory_error:1}},e3:{steps:2,issues:{wrong:1}}}};
assert.deepEqual(rsiAuditStats(p),{passed:1,isolated:2,reviewed:3,skipped:1,pending:2,issues:{wrong:2,memory_error:1}});
const body = JSON.stringify(rsiAudit({status:'REVIEWING',diagnosis:{visual_progress:p}}));
assert(body.includes('33.3%')); assert(body.includes('记忆错误 1')); assert(body.includes('40 / 42 步'));
assert(!body.includes('button'));
assert.match(JSON.stringify(rsiAudit({status:'FAILED',diagnosis:{visual_progress:p}})),/审核中断/);
assert.match(JSON.stringify(rsiAudit({status:'PROMOTED',dataset_version:'old'})),/无自动审核记录/);
assert.match(JSON.stringify(auditOutcome(p,'e2')),/隔离/);
assert.equal(auditOutcome(p,'e5'),'暂无结果');
assert.equal(auditOutcome({...p,finished:true},'e5'),'未送审');
assert.match(JSON.stringify(auditStep({visual_review:{label:'memory_error',evidence:'not on screen'}},true)),/not on screen/);
assert.equal(auditStep({actor:'student'},true),null);
'''
        subprocess.run(['node', '-e', script], check=True)

    @unittest.skipUnless(shutil.which("node"), "Node is required to check RSI recipe choices")
    def test_rsi_hides_incompatible_recipes_without_deleting_them(self):
        source = Path(__file__, "../../src/alvarezgui/console/app.js").resolve().read_text()
        script = source[source.index("function rsiCompatible"):source.index("function settingsGroup")]
        script += source[source.index("function rsiRecipeChoices"):source.index("function rsiForm")] + """
const assert = require('node:assert/strict');
const cfg = {finetuning_method:'lora', train_merger_mlp:true, output_format:'android-tool-v7'};
const current = {name:'memory',config:cfg};
const old = {name:'RSI自适应续训',config:{...cfg,output_format:'thought-action-v1'}};
const recipes = [old,current,{config:{...cfg, sft_plan:{correction_weight:2}}},{config:{...cfg,train_merger_mlp:false}}];
assert.deepEqual(rsiRecipeChoices(recipes,{metrics:cfg}),[current]);
assert.deepEqual(rsiRecipeChoices(recipes,{metrics:old.config}),[]);
assert.equal(recipes.length,4);
"""
        subprocess.run(["node", "-e", script], check=True)

    @unittest.skipUnless(shutil.which("node"), "Node is required to check RSI counts")
    def test_rsi_counts_separate_environment_retries_and_teacher_attempts(self):
        source = Path(__file__, "../../src/alvarezgui/console/app.js").resolve().read_text()
        script = source[source.index("function rsiCounts"):source.index("function rsiTargets")] + """
const assert = require('node:assert/strict');
const log = [{infra: true}, {infra: true, retry: true}, {infra: false, retry: true}, {infra: false}];
const result = rsiCounts({seeds: 2, rec: {solved:[5], failed_seeds:[3], attempt_log:log}});
assert.deepEqual(result, {success:'1/2', attempts:2, failed:'1/3', retries:2});
assert.equal(rsiCounts({seeds:2}).attempts, '–');
"""
        subprocess.run(["node", "-e", script], check=True)

    @unittest.skipUnless(shutil.which("node"), "Node is required to check model filtering")
    def test_experiment_model_choices_exclude_adapters_including_checkpoints(self) -> None:
        source = Path(__file__, "../../src/alvarezgui/console/app.js").resolve().read_text()
        start = source.index("function fullWeightModels")
        end = source.index("function modelOptions", start)
        javascript = source[start:end] + """
const assert = require('node:assert/strict');
const models = [
  {version:'full', kind:'model', adapter:false},
  {version:'epoch', kind:'checkpoint', adapter:false},
  {version:'retired', status:'RETIRED', adapter:false},
  {version:'unmerged', kind:'model', adapter:true},
  {version:'partial', kind:'checkpoint', adapter:true},
];
assert.deepEqual(fullWeightModels(models).map(m => m.version), ['full', 'epoch']);
"""
        subprocess.run(["node", "-e", javascript], check=True)
        self.assertEqual(source.count("fullWeightModels(catalog.model_versions)"), 2)
        self.assertIn("fullWeightModels(models)", source[source.index("function rsiForm"):source.index("async function rsiDetailPage")])

    @unittest.skipUnless(shutil.which("node"), "Node is required to check console node grouping")
    def test_nodes_group_by_role_and_runtime(self) -> None:
        source = Path(__file__, "../../src/alvarezgui/console/app.js").resolve().read_text()
        start = source.index("function nodeGroups")
        end = source.index("const CONCURRENCY", start)
        javascript = source[start:end] + """
const assert = require('node:assert/strict');
const node = (node_id, role, runtime_backend) => ({ node_id, role, resources: { runtime_backend } });
const nodes = [
  node('fc-1', 'microvm', 'firecracker'),
  node('osworld-1', 'docker', 'osworld'),
  node('fc-2', 'microvm', 'firecracker'),
  node('emulator-1', 'docker', 'emulator'),
  node('gpu-1', 'gpu', null),
];
assert.deepEqual([...nodeGroups(nodes)].map(([key, rows]) => [key, rows.map((n) => n.node_id)]), [
  ['microvm:firecracker', ['fc-1', 'fc-2']],
  ['docker:osworld', ['osworld-1']],
  ['docker:emulator', ['emulator-1']],
  ['gpu:unknown', ['gpu-1']],
]);
"""
        subprocess.run([shutil.which("node"), "-e", javascript], check=True, capture_output=True, text=True)

    def test_device_catalog_separates_local_devices_from_queue_backends(self):
        from alvarezgui.config import Settings
        with patch("alvarezgui.app.get_db", side_effect=lambda _: iter([MagicMock()])), \
             patch("alvarezgui.app.RegistryStore") as store:
            store.return_value.list_model_versions.return_value = []
            store.return_value.list_datasets.return_value = []
            settings = Settings(runtime_backend="firecracker", scheduler_backends="firecracker",
                                console_password=SecretStr(PASSWORD))
            runtime = MagicMock()
            runtime.capabilities.return_value = {}
            app = create_app(settings, runtime)
            catalog = json.loads(call(app, "GET", "/api/v1/catalog", headers=bearer())[2])
            self.assertEqual(catalog["device_backends"], ["emulator", "firecracker", "osworld"])
            self.assertEqual(catalog["runtime_backends"], ["firecracker"])
            catalog = json.loads(call(create_app(settings), "GET", "/api/v1/catalog", headers=bearer())[2])
            self.assertEqual(catalog["device_backends"], [])

    @unittest.skipUnless(shutil.which("node"), "Node is required to check device forms")
    def test_device_forms_start_closed_and_survive_list_refresh(self):
        source = Path(__file__, "../../src/alvarezgui/console/app.js").resolve().read_text()
        script = source[source.index("function deviceCreateForm"):source.index("function deviceScreenUrl")] + """
const assert = require('node:assert/strict');
const h = (tag, attrs, ...children) => ({tag, children, ...attrs, classList:{add(){}}, addEventListener(){},
  value:tag==='select' ? children.find(c=>c?.tag==='option').value : attrs?.value || '', append(...nodes){this.children.push(...nodes)},
  replaceChildren(...nodes){this.children=nodes}});
const field=(name, control)=>h(name, {}, control), pageHeading=h, view=h('main'), location={};
const catalog={runtime_backend:'firecracker', device_backends:['emulator','firecracker','osworld']};
let render, body;
const poll = fn => {render=fn; return fn()};
const api = async (url, options) => {
  if (options) {body=JSON.parse(options.body); return {sandbox_id:'pc'}}
  return url==='/api/v1/catalog' ? catalog : [];
};
devicesPage().then(async () => {
  const root=view.children[1], [phone, pc]=root.children;
  assert.deepEqual([phone,pc].map(d=>[d.tag,d.children[0].children[0],!!d.open]),
    [['details','启动一台手机',false], ['details','启动一台电脑',false]]);
  pc.open=true;
  await render();
  assert.equal(root.children[1],pc);
  assert.ok(pc.open);
  const form=phone.children[1].children[0], desktop=pc.children[1].children[0];
  const fields = f => f.children.filter(c => c && c.children[0]?.tag && ['input','select','textarea'].includes(c.children[0].tag)).map(c => c.tag);
  assert.deepEqual(fields(form), ['Sandbox ID','运行时']);
  assert.deepEqual(fields(desktop), ['Sandbox ID']);
  await form.onsubmit({preventDefault(){}});
  assert.deepEqual(body, {sandbox_id:'', task_type:'free', runtime_backend:'emulator'});
  const runtime=form.children.find(c=>c.tag==='运行时').children[0];
  runtime.value='firecracker';
  await form.onsubmit({preventDefault(){}});
  assert.equal(body.runtime_backend,'firecracker');
  await desktop.onsubmit({preventDefault(){}});
  assert.deepEqual(body, {sandbox_id:'', task_type:'free', runtime_backend:'osworld'});
  assert.equal(location.hash,'#/devices/pc');
});
"""
        subprocess.run(["node", "-e", script], check=True)

    @unittest.skipUnless(shutil.which("node"), "Node is required to check voice input")
    def test_device_dictation_keeps_transcripts_in_the_draft(self):
        source = Path(__file__, "../../src/alvarezgui/console/app.js").resolve().read_text()
        script = source[source.index("function deviceDictation"):source.index("async function deviceDetailPage")] + """
const assert = require('node:assert/strict');
const h = (tag, attrs, textContent) => ({...attrs, textContent, setAttribute(k,v){this[k]=v},
  addEventListener(event, callback){this[event]=callback}});
let mic, inputs=0;
const input = {value:'打开', maxLength:20, dispatchEvent(e){assert.equal(e.type, 'input');inputs++}};
const window = {isSecureContext:false, webkitSpeechRecognition:class {
  start(){mic=this} stop(){this.onend()} abort(){this.aborted=true;this.onend()}
  say(text,final){this.onresult({resultIndex:0,results:[Object.assign([{transcript:text}],{isFinal:final})]})}
}};
assert.ok(deviceDictation(input).button.disabled);
window.isSecureContext=true;
const voice=deviceDictation(input);
voice.button.click();
assert.equal(mic.lang,'zh-CN');
mic.say('设',false); assert.equal(input.value,'打开');
mic.say('设置',true); assert.equal(input.value,'打开设置'); assert.equal(inputs,1);
voice.abort(); assert.ok(mic.aborted);
mic.say('不应录入',true); assert.equal(input.value,'打开设置');
voice.button.click(); mic.onerror({error:'not-allowed'});
assert.match(voice.hint.textContent,/麦克风/);
assert.equal(voice.button.textContent,'语音输入');
delete window.webkitSpeechRecognition;
assert.ok(deviceDictation(input).button.disabled);
"""
        subprocess.run(["node", "-e", script], check=True)

    @unittest.skipUnless(shutil.which("node"), "Node is required to check device model choices")
    def test_device_models_require_a_public_online_endpoint(self) -> None:
        source = Path(__file__, "../../src/alvarezgui/console/app.js").resolve().read_text()
        start = source.index("function onlineDeviceModels")
        end = source.index("async function deviceDetailPage", start)
        javascript = source[start:end] + """
const assert = require('node:assert/strict');
const unavailable = [
  {version:'final', adapter:true, h800_endpoint:null},
  {version:'loading', h800_requested_at:'now'},
  {version:'failed', h800_error:'load failed', h800_endpoint:'http://old'},
  {version:'retired', status:'RETIRED', h800_endpoint:'http://old'},
];
const merged = {version:'final-merged', status:'REGISTERED', h800_endpoint:'http://ready'};
assert.deepEqual(onlineDeviceModels(unavailable), []);
assert.deepEqual(onlineDeviceModels([...unavailable, merged]), [merged]);
const adapter = {version:'online-lora', adapter:true, h800_endpoint:'http://lora'};
const checkpoint = {version:'epoch', kind:'checkpoint', h800_endpoint:'http://epoch'};
assert.deepEqual(onlineDeviceModels([adapter, checkpoint]), [adapter, checkpoint]);
"""
        subprocess.run(["node", "-e", javascript], check=True)

    @unittest.skipUnless(shutil.which("node"), "Node is required to check console gestures")
    def test_device_screen_gestures_match_model_actions(self) -> None:
        source = Path(__file__, "../../src/alvarezgui/console/app.js").resolve().read_text()
        start = source.index("function screenToAction")
        end = source.index("async function deviceDetailPage", start)
        javascript = source[start:end] + """
const assert = require('node:assert/strict');
const img = { getBoundingClientRect: () => ({ left: 0, top: 0, width: 100, height: 200 }) };
assert.deepEqual(screenToAction(img, 10, 20, 10, 20, 499),
                 { type: 'swipe', x1: 100, y1: 100, x2: 100, y2: 100, duration_ms: 100 });
assert.deepEqual(screenToAction(img, 10, 20, 10, 20, 500),
                 { type: 'long_press', x: 100, y: 100, duration_ms: 500 });
assert.deepEqual(screenToAction(img, 10, 20, 10, 20, 20000),
                 { type: 'long_press', x: 100, y: 100, duration_ms: 10000 });
assert.deepEqual(screenToAction(img, 10, 20, 80, 180, 1000),
                 { type: 'swipe', x1: 100, y1: 100, x2: 800, y2: 900, duration_ms: 300 });
assert.deepEqual(screenToAction(img, 10, 20, 10, 20, 600, true), { type: 'tap', x: 100, y: 100 });
assert.deepEqual(screenToAction(img, 10, 20, 80, 180, 600, true),
                 { type: 'swipe', x1: 100, y1: 100, x2: 800, y2: 900, duration_ms: 300 });
"""
        subprocess.run([shutil.which("node"), "-e", javascript], check=True, capture_output=True, text=True)

    @unittest.skipUnless(shutil.which("node"), "Node is required to check RSI recipe presets")
    def test_rsi_recommended_recipe_is_complete_and_separate_from_default(self):
        from alvarezgui.registry import SFTRecipeConfig
        from scripts.rsi_round import RECIPE

        source = Path(__file__, "../../src/alvarezgui/console/app.js").resolve().read_text()
        script = source[source.index("const RSI_DEFAULT_TRAINING"):source.index("function settingsGroup")]
        script += "console.log(JSON.stringify([RSI_DEFAULT_TRAINING, rsiAdaptiveConfig()]));"
        default, recommended = json.loads(subprocess.check_output(["node", "-e", script], text=True))
        self.assertEqual(default, TrainingConfig(**RECIPE).model_dump(include=set(SFTRecipeConfig.model_fields)))
        self.assertEqual(set(recommended), set(SFTRecipeConfig.model_fields))
        config = SFTRecipeConfig.model_validate(recommended)
        self.assertTrue(config.rsi_compatible)
        self.assertEqual((config.learning_rate, config.epochs, config.batch_size, config.gradient_accumulation),
                         (2e-5, 1, 1, 32))
        self.assertEqual(config.max_grad_norm, 1)
        self.assertIsNone(config.checkpoint_every)
        self.assertTrue(config.shuffle and config.gradient_checkpointing and config.cache_preprocessed)
        self.assertEqual((config.seed, config.resume_every_updates), (0, 10))
        plan = config.sft_plan
        self.assertEqual((plan.sampling, plan.schedule, plan.warmup_ratio, plan.min_lr_ratio),
                         ("adaptive", "cosine", .05, .1))
        self.assertTrue(plan.cover_all)
        self.assertIsNone(plan.max_exposure)
        self.assertIsNone(plan.correction_weight)
        self.assertEqual([s.percent for s in plan.stages], [40, 40, 20])

    @unittest.skipUnless(shutil.which("node"), "Node is required to check the Console k3 chart")
    def test_training_k3_chart(self) -> None:
        source = Path(__file__, "../../src/alvarezgui/console/app.js").resolve().read_text()
        javascript = """
const assert = require('node:assert/strict');
const fmt = {};
const h = (tag, attrs, ...children) => ({tag, children});
const lineChart = (title, points, options) => ({ title, points, options, append() {} });
""" + source[source.index('const formatK3'):source.index('const ALGORITHM_LABELS')] + source[
            source.index('function k3Chart'):source.index('async function runDetailPage')] + """
const run = {algorithm:'grpo', config:{ temperature:1 }, metrics:{}};
const sft = {algorithm:'sft', config:{}};
assert.equal(sftMonitorNote(run, {}), null);
assert.equal(sftMonitorNote(sft, {}), null);
assert.match(JSON.stringify(sftMonitorNote(sft, {'train/loss': [[1,0.5]]})), /旧版训练/);
const notes = JSON.stringify(sftMonitorNote(sft, {'train/loss': [[1,0.5]], 'train/loss_smooth': [[1,0.5]]}));
for (const message of ['GPU 采样', '新增 / 回放', '未启用梯度裁剪']) assert.ok(notes.includes(message));
assert.equal(METRIC_LABELS['train/grad_clip_rate'][2](.25), '25.0%');
assert.equal(METRIC_LABELS['train/eta_seconds'][2](0), '0 秒');
assert.equal(k3Chart(run, null, false), null);
assert.equal(k3Chart({...run, algorithm:'sft'}, null, true), null);
assert.equal(k3Chart({...run, config:{temperature:0.5}}, null, true), null);
assert.match(k3Chart(run, null, true).options.empty, /复算/);
const points = [[0, 0.006693111], [1, 0.00123069]];
const chart = k3Chart(run, points, true);
assert.equal(chart.options.xLabel, 'round');
assert.deepEqual(chart.points, points);
assert.equal(chart.options.format(points[1][1]), '0.001231');
assert.equal(chart.options.format(0), '0.000000');
assert.notEqual(chart.options.format(1e-8), '0.000000');
assert.match(JSON.stringify(k3Chart({...run,metrics:{parity_k3:0.0012}}, null, false)), /0.001200/);
"""
        subprocess.run([shutil.which('node'), '-e', javascript], check=True, capture_output=True, text=True)

    @unittest.skipUnless(shutil.which('node'), 'Node is required to check sampling controls')
    def test_sampling_budget_and_round_monitor(self):
        source = Path(__file__, '../../src/alvarezgui/console/app.js').resolve().read_text()
        javascript = """
const assert = require('node:assert/strict');
const h = (tag, attrs, ...children) => ({tag, children});
const table = (columns, rows) => rows.map(row => Object.fromEntries(columns.map(
  c => [c.label, c.render ? c.render(row) : row[c.key]])));
const fmt = {num: x => x};
""" + source[source.index('function samplingBudget'):source.index('function runForm')] + source[
            source.index('function samplingPanel'):source.index('function k3Chart')] + """
assert.match(samplingBudget(8, 8, 1, true), /首轮 64 条.*16–64.*128 条/);
assert.match(samplingBudget(3, 3, 0, true), /零成功 3 条/);
assert.match(samplingBudget(3, 8, 0, false), /24 条/);
const run = {algorithm:'grpo', config:{adaptive_group_size:true}};
assert.equal(samplingPanel({...run, algorithm:'sft'}, {}, true), null);
assert.equal(samplingPanel({...run, dataset_version:'offline'}, {}, true), null);
assert.match(JSON.stringify(samplingPanel(run, {}, true)), /等待首轮/);
const series = {'sampling/slots':[[0,4],[2,8]], 'sampling/savings':[[0,.5],[2,-.25]],
                'sampling/train_step_rate':[[2,0]]};
const rows = samplingPanel(run, series, false)[1].children[0];
assert.equal(rows[0]['轮次'], 2);
assert.equal(rows[0]['节省率'], '-25.0%');
assert.equal(rows[0]['入训步占比'], '0.0%');
assert.equal(rows[1]['入训步占比'], '–');
assert.equal(rows[1]['实际采样'], 4);
"""
        subprocess.run([shutil.which('node'), '-e', javascript], check=True, capture_output=True, text=True)

    @unittest.skipUnless(shutil.which("node"), "Node is required to check the console form wiring")
    def test_training_form_optimizer_and_protocol_knob_wiring(self) -> None:
        source = Path(__file__, "../../src/alvarezgui/console/app.js").resolve().read_text()
        start = source.index("const SHARED_KNOBS")
        end = source.index("// Shown next", start)
        javascript = source[start:end] + """
const assert = require('node:assert/strict');
for (const [algorithm, keys] of Object.entries(ALGORITHM_KNOBS))
  assert.equal(keys.filter((key) => key === 'max_grad_norm').length, 1, algorithm);
assert(ALGORITHM_KNOBS.sft.includes('output_format'));
assert(ALGORITHM_KNOBS.sft.includes('shuffle'));
assert(ALGORITHM_KNOBS.sft.includes('resume_every_updates'));
assert(!ALGORITHM_KNOBS.sft.includes('max_steps'));
assert(!ALGORITHM_KNOBS.sft.includes('route_replay'));
assert(!ALGORITHM_KNOBS.sft.includes('adaptive_group_size'));
assert(ALGORITHM_KNOBS.grpo.includes('route_replay'));
assert(ALGORITHM_KNOBS.grpo.includes('max_steps'));
for (const algorithm of ['grpo', 'dapo', 'dr_grpo', 'gigpo']) {
  assert(ALGORITHM_KNOBS[algorithm].includes('adaptive_group_size'));
  assert(!ALGORITHM_KNOBS[algorithm].includes('output_format'));  // Inherited from the rollout checkpoint.
  assert(!ALGORITHM_KNOBS[algorithm].includes('shuffle'));       // Rollout order is intentional.
  assert(!ALGORITHM_KNOBS[algorithm].includes('resume_every_updates'));  // The trainer only resumes SFT.
}
"""
        subprocess.run([shutil.which("node"), "-e", javascript], check=True, capture_output=True, text=True)
        self.assertIn('knob("max_grad_norm"', source)
        self.assertIn('knob("output_format"', source)
        self.assertIn('knob("shuffle"', source)
        self.assertIn('knob("resume_every_updates"', source)

    def test_remote_sandbox_health_is_not_reported_as_unhealthy(self) -> None:
        source = Path(__file__, "../../src/alvarezgui/console/app.js").resolve().read_text()
        self.assertIn('s.healthy === false ? h("span", { class: "error-text" }, " 不健康") : ""', source)

    def test_guide_opens_as_closable_floating_dialog(self) -> None:
        root = Path(__file__, "../../src/alvarezgui/console").resolve()
        page = (root / "index.html").read_text()
        self.assertIn('class="guide-fab"', page)
        self.assertIn('<dialog class="guide-dialog"', page)
        self.assertIn('method="dialog"', page)
        self.assertNotIn('data-nav="guide"', page)
        self.assertIn('data-guide-back', page)
        self.assertIn("guideDialog.showModal()", (root / "app.js").read_text())

    def test_guide_serves_readme_articles_only_after_login(self) -> None:
        import re
        from alvarezgui.app import GUIDE_ARTICLES, REPO_DIR
        from alvarezgui.config import Settings

        app = create_app(Settings(_env_file=None, postgres_password="test", minio_root_password="test-only",
                                  console_password=PASSWORD))
        readme = call(app, "GET", "/console/readme", headers=bearer())[2].decode()
        for excluded in ("历史分析", "工程与实验记录", "WORKLOG.md", "IMPLEMENTATION_PLAN.md"):
            self.assertNotIn(excluded, readme)
        entries = re.findall(r"\]\((docs/[^)#]+\.md)\)", readme.split("## 相关文档")[1])
        self.assertCountEqual(entries, ["docs/sandbox.md", "docs/worker-runtime.md", "docs/osworld.md", "docs/sft.md", "docs/rl.md", "docs/rsi.md"])
        self.assertEqual(GUIDE_ARTICLES, {*entries, "android-agent/README.md", "mac-agent/README.md"})
        for name in sorted(GUIDE_ARTICLES):
            with self.subTest(name=name):
                url = f"/console/guide/{name}"
                self.assertEqual(call(app, "GET", url)[0], 303)
                status, headers, body = call(app, "GET", url, headers=bearer())
                self.assertEqual(status, 200)
                self.assertIn("text/markdown", headers["content-type"])
                self.assertEqual(body, (REPO_DIR / name).read_bytes())
        for name in ("WORKLOG.md", "docs/../README.md", "docs/clean-joint-plan.json", "docs/missing.md"):
            self.assertEqual(call(app, "GET", f"/console/guide/{name}", headers=bearer())[0], 404)

    def test_training_config_whitelist(self) -> None:
        with self.assertRaises(ValidationError):
            TrainingConfig.model_validate({"base_model_path": "/root"})
        with self.assertRaises(ValidationError):
            TrainingConfig.model_validate({"tasks": [{"task_type": "shell", "app_image": "x"}]})
        with self.assertRaises(ValidationError):
            TrainingConfig.model_validate({"model_name": "../checkpoint"})
        self.assertEqual(TrainingConfig(model_name="mobile-grpo").model_name, "mobile-grpo")
        self.assertEqual(TrainingConfig(credit_assignment="local").credit_assignment, "local")
        self.assertEqual(TrainingConfig().learning_rate, 1e-6)

    def test_gigpo_requires_a_dataset_or_online_tasks(self) -> None:
        request = {
            "algorithm": "gigpo",
            "base_model": "base-v1",
            "environment_version": "env",
            "reward_version": "reward",
        }
        with self.assertRaises(ValidationError):
            TrainingRunRequest.model_validate(request)
        valid = TrainingRunRequest.model_validate({
            **request,
            "config": {"tasks": [{"task_type": "shopping", "app_image": "android-shop-v1"}]},
        })
        self.assertEqual(valid.algorithm, "gigpo")

    def test_episode_advantages_skip_errors_and_zero_variance(self) -> None:
        rollouts = [
            {"episode_id": "a", "group_id": "g", "outcome": "success", "reward_total": 1.0, "steps": 1},
            {"episode_id": "b", "group_id": "g", "outcome": "unsuccessful", "reward_total": 0.0, "steps": 2},
            {"episode_id": "c", "group_id": "g", "outcome": "error", "reward_total": 0.0, "steps": 0},
            {"episode_id": "d", "group_id": "h", "outcome": "success", "reward_total": 1.0, "steps": 1},
            {"episode_id": "e", "group_id": "h", "outcome": "success", "reward_total": 1.0, "steps": 1},
        ]
        advantages = episode_advantages(rollouts)
        self.assertEqual((advantages["a"], advantages["b"]), (1.0, -1.0))
        self.assertNotIn("c", advantages)
        self.assertEqual((advantages["d"], advantages["e"]), (0.0, 0.0))
        metrics = rollout_metrics(rollouts)
        self.assertEqual((metrics["rollout/zero_variance_groups"], metrics["rollout/errors"]), (1.0, 1.0))
        self.assertEqual(metrics["rollout/success_rate"], 0.75)
        self.assertNotIn("rollout/entropy", metrics)  # Older model services report no entropy.
        rollouts[0]["step_records"] = [{"model_output": {"entropy": 0.5}}, {"model_output": {"entropy": None}}]
        rollouts[1]["step_records"] = [{"model_output": {"entropy": 0.1}}, {"model_output": None}]
        rollouts[2]["step_records"] = [{"model_output": {"entropy": 9.0}}]  # error rollouts are not scored
        self.assertAlmostEqual(rollout_metrics(rollouts)["rollout/entropy"], 0.3)

    def test_wholly_unsuccessful_group_never_reinforces_failure(self) -> None:
        step = {"step_id": 0, "model_output": {"raw_output": "{}"}, "observation": {}}
        failed = {"episode_id": "failed", "group_id": "g", "outcome": "unsuccessful", "reward_total": 0.0,
                  "task_type": "shopping", "app_image": "android-shop-v1", "instruction": "i",
                  "policy_version": "p", "attempts": 1, "step_records": [step]}
        invalid = {**failed, "episode_id": "invalid", "outcome": "invalid_output", "reward_total": -0.2}
        grpo = step_advantages([failed, invalid], "grpo", 3)
        self.assertEqual(grpo[("failed", 0)][0], 0.0)  # 0 > -0.2 must not teach this failed trajectory.
        self.assertLess(grpo[("invalid", 0)][0], 0.0)
        self.assertEqual(step_advantages([failed, invalid], "dapo", 3), {})

        cp = MagicMock()
        agent = TrainingAgent(cp, work_root=Path("/tmp"))
        run = {"run_id": "run_x", "config": {"group_size": 2, "mixed_group_resamples": 1,
                                             "max_steps": 3, "temperature": 1.0, "seed": 0}}
        self.assertTrue(agent.refill_zero_variance_groups(run, 0, [failed, invalid]))
        refill = next(c for c in cp.call.call_args_list if c.args[1].endswith("/rollouts"))
        self.assertEqual(refill.args[2]["slot_offset"], 2)

    def test_stuck_penalty_trains_only_verified_repeats_and_never_punishes_success(self) -> None:
        def step(step_id, screen="same", action="tap"):
            return {"step_id": step_id, "observation": {"screen_hash": screen}, "done": False,
                    "action": {"type": action, "x": 1, "y": 2, "thought": f"attempt {step_id}"},
                    "model_output": {"raw_output": "{}"}}

        failed = {"episode_id": "bad", "group_id": "g", "outcome": "unsuccessful", "reward_total": 0.0, "steps": 4,
                  "step_records": [step(0), step(1), step(2), step(3, screen="changed")]}
        succeeded = {**failed, "episode_id": "ok", "outcome": "success", "reward_total": 1.0}
        self.assertEqual(stuck_steps(failed), {2})
        advantages = step_advantages([failed, succeeded], "grpo", 4, {"stuck_penalty": -0.05})
        self.assertAlmostEqual(advantages[("bad", 2)][0], -1.05)
        self.assertEqual(advantages[("bad", 0)][0], -1.0)
        self.assertEqual(advantages[("ok", 2)][0], 1.0)
        metrics = rollout_metrics([failed, succeeded])
        self.assertEqual(metrics["rollout/stuck_episode_rate"], 1.0)  # Detection is reported even for successes.
        self.assertEqual(metrics["rollout/adjacent_repeat_rate"], 1.0)

    def test_local_credit_assignment_keeps_only_causal_steps(self) -> None:
        def step(step_id, screen, action="tap", invalid=False):
            return {"step_id": step_id, "observation": {"screen_hash": screen},
                    "action": {"type": action}, "model_output": {"raw_output": "{}", "invalid": invalid}}

        success = {"episode_id": "ok", "group_id": "g", "outcome": "success", "reward_total": 1.0,
                   "step_records": [step(0, "same"), step(1, "same"), step(2, "same"), step(3, "next")]}
        failed = {"episode_id": "bad", "group_id": "g", "outcome": "unsuccessful", "reward_total": 0.0,
                  "step_records": [step(0, "a"), step(1, "b", "terminate")]}
        invalid = {"episode_id": "invalid", "group_id": "h", "outcome": "invalid_output", "reward_total": -0.2,
                   "step_records": [step(0, "a"), step(1, "b", invalid=True)]}
        overlong = {"episode_id": "long", "group_id": "h", "outcome": "max_steps", "reward_total": 0.0,
                    "step_records": [step(0, "same"), step(1, "same"), step(2, "same")]}
        advantages = step_advantages([success, failed, invalid, overlong], "dapo", 4,
                                     {"credit_assignment": "local", "stuck_penalty": -0.05})
        self.assertEqual({key for key in advantages if key[0] == "ok"}, {("ok", 0), ("ok", 1), ("ok", 3)})
        self.assertEqual({key for key in advantages if key[0] == "bad"}, {("bad", 1)})
        self.assertEqual({key for key in advantages if key[0] == "invalid"}, {("invalid", 1)})
        self.assertEqual({key for key in advantages if key[0] == "long"}, {("long", 2)})
        self.assertEqual(advantages[("bad", 1)][0], -0.2)
        self.assertEqual(advantages[("invalid", 1)][0], -0.2)
        self.assertEqual(advantages[("long", 2)][0], -0.05)
        self.assertTrue(all(advantages[key][0] == 1.0 for key in {("ok", 0), ("ok", 1), ("ok", 3)}))
        self.assertTrue(all(weight == 1 / 6 for _, weight in advantages.values()))

    def test_step_advantages_per_algorithm(self) -> None:
        def step(step_id, screen):
            return {"step_id": step_id, "model_output": {"raw_output": "{}"},
                    "observation": {"ui_text": [screen]}}

        # Group g: a wins in 2 steps; b revisits a's first state, wanders and hits max_steps (3).
        # Group h: both fail, so its advantages are zero. A setup step without model output never trains.
        rollouts = [
            {"episode_id": "a", "group_id": "g", "outcome": "success", "reward_total": 1.0,
             "step_records": [step(0, "S0"), step(1, "S1")]},
            {"episode_id": "b", "group_id": "g", "outcome": "max_steps", "reward_total": 0.0,
             "step_records": [{"step_id": 0, "model_output": None}, step(1, "S0"), step(2, "S2"), step(3, "S3")]},
            {"episode_id": "c", "group_id": "h", "outcome": "unsuccessful", "reward_total": 0.0,
             "step_records": [step(0, "S9")]},
            {"episode_id": "d", "group_id": "h", "outcome": "unsuccessful", "reward_total": 0.0,
             "step_records": [step(0, "S9")]},
            {"episode_id": "e", "group_id": "g", "outcome": "error", "reward_total": 0.0,
             "step_records": [step(0, "S0")]},
        ]

        grpo = step_advantages(rollouts, "grpo", max_steps=3)
        self.assertNotIn(("e", 0), grpo)  # runtime errors are not scored
        self.assertNotIn(("b", 0), grpo)  # no model output
        self.assertEqual(grpo[("a", 0)], (1.0, 1 / (2 * 4)))  # (r - mean) / std; 1/|o_i| per rollout, 4 rollouts
        self.assertEqual(grpo[("b", 3)], (-1.0, 1 / (3 * 4)))
        self.assertEqual(grpo[("c", 0)][0], 0.0)
        self.assertAlmostEqual(sum(weight for _, weight in grpo.values()), 1.0)  # every rollout weighs 1/4

        dr = step_advantages(rollouts, "dr_grpo", max_steps=3)
        self.assertEqual(dr[("a", 0)], (0.5, 1 / (3 * 4)))  # r - mean, constant max_steps for every rollout
        self.assertEqual(dr[("b", 1)], (-0.5, 1 / (3 * 4)))

        dapo = step_advantages(rollouts, "dapo", max_steps=3)
        # Dynamic sampling drops zero-variance group h; overlong filtering masks b, but b stays in the baseline.
        self.assertEqual(set(dapo), {("a", 0), ("a", 1)})
        self.assertEqual(dapo[("a", 0)], (1.0, 1 / 2))

        gigpo = step_advantages(rollouts, "gigpo", max_steps=3)
        # Anchor S0 holds a step 0 (return 0.95^1 * 1) and b step 1 (return 0): A_S = +-0.475.
        self.assertAlmostEqual(gigpo[("a", 0)][0], 0.5 + 0.475)
        self.assertAlmostEqual(gigpo[("b", 1)][0], -0.5 - 0.475)
        self.assertAlmostEqual(gigpo[("a", 1)][0], 0.5)  # singleton anchor: episode advantage only
        self.assertAlmostEqual(gigpo[("b", 2)][0], -0.5)
        self.assertEqual(gigpo[("a", 0)][1], 1 / 7)  # mean over the round's 7 trainable steps
        self.assertEqual(gigpo[("c", 0)][0], 0.0)  # c and d share S9 with equal returns

        self.assertEqual(step_advantages([], "grpo", 3), {})
        with self.assertRaises(ValueError):
            step_advantages(rollouts, "ppo", 3)

        # Components override a preset one at a time (config None keeps the preset, as above).
        no_std = step_advantages(rollouts, "grpo", 3, {"advantage_std": False})
        self.assertEqual(no_std[("a", 0)][0], 0.5)  # r - mean
        dropped = step_advantages(rollouts, "grpo", 3, {"drop_zero_variance_groups": True})
        self.assertNotIn(("c", 0), dropped)  # group h removed before the 1/|o_i| rollout count
        self.assertEqual(dropped[("a", 0)], (1.0, 1 / (2 * 2)))
        masked = step_advantages(rollouts, "grpo", 3, {"overlong": "mask"})
        self.assertNotIn(("b", 1), masked)
        self.assertEqual(masked[("a", 0)][0], 1.0)  # b still in the baseline
        penalized = step_advantages(rollouts, "dr_grpo", 3, {"overlong": "penalty", "overlong_penalty": -0.5})
        self.assertEqual(penalized[("a", 0)][0], 0.75)  # mean of 1 and -0.5
        self.assertEqual(penalized[("b", 1)][0], -0.75)
        constant = step_advantages(rollouts, "dr_grpo", 3, {"loss_normalization_constant": 10})
        self.assertEqual(constant[("a", 0)][1], 1 / (10 * 4))
        batch = step_advantages(rollouts, "grpo", 3, {"loss_normalization": "batch_steps"})
        self.assertEqual(batch[("a", 0)][1], 1 / 7)
        no_step = step_advantages(rollouts, "gigpo", 3, {"step_advantage_omega": 0})
        self.assertAlmostEqual(no_step[("a", 0)][0], 0.5)
        gamma = step_advantages(rollouts, "gigpo", 3, {"step_advantage_gamma": 0.5})
        self.assertAlmostEqual(gamma[("a", 0)][0], 0.5 + 0.25)  # A_S = 0.5^1 * 1 / 2
        grpo_with_step = step_advantages(rollouts, "grpo", 3, {"step_advantage_omega": 1.0})
        self.assertAlmostEqual(grpo_with_step[("a", 0)][0], 1.0 + 0.475)

    def test_train_options_apply_the_clip_preset(self) -> None:
        from alvarezgui.training_agent import train_options

        config = {"learning_rate": 1e-6, "epochs": 1, "gradient_accumulation": 1, "clip_epsilon": 0.2,
                  "group_size": 8}
        self.assertEqual(train_options(config, "dapo")["clip_epsilon_high"], 0.28)
        self.assertIsNone(train_options(config, "grpo")["clip_epsilon_high"])
        self.assertIsNone(train_options(config, "grpo")["max_grad_norm"])
        self.assertEqual(train_options({**config, "max_grad_norm": 8.0}, "gigpo")["max_grad_norm"], 8.0)
        self.assertEqual(train_options({**config, "clip_epsilon_high": 0.4}, "grpo")["clip_epsilon_high"], 0.4)
        self.assertEqual(train_options({**config, "clip_epsilon_high": 0.4}, "dapo")["clip_epsilon_high"], 0.4)

    def test_model_service_loads_on_demand_and_evicts_lru(self) -> None:
        loads: list[str] = []

        class Torch:
            class cuda:
                @staticmethod
                def is_available() -> bool:
                    return False

        def loader(path: str):
            loads.append(path)
            return object(), object(), Torch

        def resolver(version: str) -> str:
            if version == "missing":
                raise ModelVersionNotFoundError(version)
            return f"/ckpt/{version}"

        service = PolicyModelService(resolver, max_loaded=2, loader=loader)
        service._generate = lambda model, processor, messages, request: ('{"type":"back"}', None)

        def infer(version: str) -> None:
            with patch("alvarezgui.model_service._read_image", return_value=object()):
                service.infer(InferenceRequest(request_id="r", model_version=version, instruction="go", image_uri="data:,"))

        for version in ("a", "b", "a", "c", "b"):
            infer(version)
        self.assertEqual(loads, ["/ckpt/a", "/ckpt/b", "/ckpt/c", "/ckpt/b"])
        self.assertEqual(list(service.models), ["c", "b"])
        with self.assertRaises(ModelVersionNotFoundError):
            infer("missing")
        self.assertEqual(service.health()["requests"], 5)
        self.assertEqual(service.unload_all(), ["c", "b"])

    def _history_rollout(self, episode_id: str, reward: float, outcome: str, steps: int) -> dict:
        records = []
        for index in range(steps):
            records.append({
                "step_id": index, "done": index == steps - 1,
                "action": {"type": "tap", "x": index, "y": index + 1, "thought": f"think {index}"},
                "observation": {"foreground_package": f"com.app.{index}"},
                "model_output": {"raw_output": json.dumps({"thought": f"think {index}", "type": "tap",
                                                            "x": index, "y": index + 1})},
            })
        return {"episode_id": episode_id, "group_id": "g", "instruction": "Do it.", "reward_total": reward,
                "outcome": outcome, "step_records": records}

    def test_rollout_rows_reproduce_history_prompt_for_history_checkpoints(self) -> None:
        from alvarezgui.policy_training import _validate_protocol
        from alvarezgui.policy_output import policy_instruction

        for outcomes in (False, True):
            with self.subTest(history_outcomes=outcomes), tempfile.TemporaryDirectory() as directory:
                base = Path(directory)
                (base / "policy_config.json").write_text(json.dumps({
                    "output_format": "thought-action-v1", "history_steps": 2, "history_outcomes": outcomes}))
                cp = MagicMock()
                agent = TrainingAgent(cp, work_root=base)
                run = {"run_id": "run_x", "algorithm": "grpo", "base_model": str(base),
                       "config": {"max_steps": 50, "output_format": "thought-action-v1", "group_size": 2}}
                rollouts = [self._history_rollout("e1", 1.0, "success", 3),
                            self._history_rollout("e2", 0.0, "unsuccessful", 1)]
                rows = agent.rows(run, 0, rollouts)
                by_step = {row["step_id"]: row for row in rows if row["episode_id"] == "e1"}
                self.assertEqual(set(by_step), {0, 1, 2})
                for row in rows:
                    self.assertEqual(row["history_steps"], 2)
                    self.assertEqual(row["output_format"], "thought-action-v1")
                    _validate_protocol(row, "thought-action-v1", history_outcomes=outcomes)
                # First step has no history; later steps carry the window of prior actions with their thoughts.
                self.assertEqual(by_step[0]["history"], [])
                self.assertNotIn("Previous actions", by_step[0]["conversations"][0]["content"])
                self.assertEqual([a["thought"] for a in by_step[2]["history"]], ["think 0", "think 1"])
                self.assertIn("Previous actions", by_step[2]["conversations"][0]["content"])
                self.assertEqual(by_step[2]["conversations"][0]["content"], policy_instruction(
                    "Do it.", "thought-action-v1", by_step[2]["history"], history_outcomes=outcomes))
                # Outcome annotations appear only for history_outcomes checkpoints, and never on the
                # newest action in a step's history (its outcome was not observed when serving asked).
                last_history = by_step[2]["history"][-1]
                if outcomes:
                    self.assertEqual(by_step[2]["history"][0]["foreground"], "com.app.1")
                    self.assertNotIn("foreground", last_history)
                    self.assertIn("-> com.app.1", by_step[2]["conversations"][0]["content"])
                else:
                    self.assertTrue(all("foreground" not in a for a in by_step[2]["history"]))
                    self.assertNotIn("com.app", by_step[2]["conversations"][0]["content"])


if __name__ == "__main__":
    unittest.main()
