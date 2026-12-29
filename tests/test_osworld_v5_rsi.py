import fcntl
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from alvarezgui import osworld_rsi as ow, osworld_v5_rsi as v5, working_memory as wm
from alvarezgui.config import Settings
from alvarezgui.app import create_app
from scripts import osworld_rsi as common, osworld_v5_controller as ctrl, osworld_v5_round as pipeline
from test_console import call


def test_gimp_title_adapter_is_scoped_to_photo_report(tmp_path):
    tasks = pipeline.wave.catalog('multi_apps')
    worker = pipeline.recording_worker(9680, tasks)
    cap = pipeline.ot.Capture(Mock(), 'probe', tmp_path)
    case = tasks.Case('photo-report', 0)
    with patch.object(pipeline.rules, 'perform') as perform:
        worker.perform(case, cap, tmp_path, 'teacher', None)
        adapted = perform.call_args.args[2]
        assert adapted.r is cap.r and adapted.sid == 'probe'
        with patch.object(pipeline.ot.Capture, 'launch') as launch:
            args = ['gimp', '/home/user/Desktop/Sorrel.png']
            adapted.launch(args, 'Sorrel.png', 4)
            launch.assert_called_once_with(args, '[Sorrel] (imported)', 4)
            adapted.launch(['libreoffice', 'Brief.docx'], 'Brief.docx', 4)
            launch.assert_called_with(['libreoffice', 'Brief.docx'], 'Brief.docx', 4)
        worker.perform(tasks.Case('pdf-ledger', 0), cap, tmp_path, 'teacher', None)
        assert perform.call_args.args[2] is cap


def test_failed_clone_does_not_hide_accepted_siblings():
    failed, accepted = Future(), Future()
    failed.set_exception(RuntimeError('window not ready'))
    accepted.set_result({'status': 'accepted'})
    refresh = Mock(return_value=([], []))
    with pytest.raises(RuntimeError, match='window not ready'):
        pipeline.drain([failed, accepted], refresh)
    refresh.assert_called_once_with()


def test_status_preserves_separate_round_counts_and_operator_stop(tmp_path):
    parent, refill = v5.folders(tmp_path, 'impress')
    ow.save(parent/'progress.json', dict(attempts=9, accepted=5, rows=36, missing={'type-pair': 3}))
    ow.save(refill/'progress.json', dict(attempts=1, parent_accepted=5, accepted=1, rows=8, missing={'type-pair': 2}))
    state = v5.status(tmp_path)
    assert (state['accepted'], state['rows'], state['target']) == (6, 44, 100)
    assert not state['ready'] and state['round'] is None
    assert next(w for w in state['waves'] if w['key']=='impress')['missing'] == {'type-pair': 2}
    (refill/'STOP').touch()
    v5.pause(tmp_path)
    assert v5.status(tmp_path)['paused']
    v5.resume(tmp_path)
    assert not v5.status(tmp_path)['paused'] and (refill/'STOP').exists()
    assert not (tmp_path/'rsi-osworld'/ow.RELEASE).exists()


def test_v5_source_never_becomes_memory_control():
    state = dict(training_base='shared', diagnostic_model='old-v4', base='control', candidate='new', run_id='r')
    left, right = [ctrl.request(common, 'train', state, v) for v in ctrl.ARMS]
    assert left['base_model'] == right['base_model'] == 'shared'
    assert left['dataset_version'] != right['dataset_version']
    for body in [left, right]:
        assert body['config'].pop('model_name') and not body['config']['eval_trials']
    assert left['config'] == right['config'] and right['config']['output_format'] == wm.DESKTOP_FORMAT
    pair = ctrl.request(common, 'evaluate', state)
    assert pair['output_format'] == wm.DESKTOP_FORMAT and pair['model_versions'] == ['control', 'new']
    assert len(pair['tasks']) == 347 and pair['max_steps'] == 50 and pair['seed'] == pair['temperature'] == 0
    assert common.request('evaluate', state)['output_format'] == ow.qc.FORMAT


def test_new_waves_freeze_and_do_not_consume_holdouts(tmp_path):
    seen = set()
    for name in v5.NEW:
        root = v5.folders(tmp_path, name)[-1]
        root.mkdir()
        tasks, _ = pipeline.prepare(tmp_path, name, None, create=True)
        pipeline.prepare(tmp_path, name, None)
        assert sum(tasks.SKILLS.values()) == v5.QUOTAS[name]
        assert not seen.intersection(tasks.SKILLS)
        seen.update(tasks.SKILLS)
        plan = ow.read(root/'plan.json')
        assert plan['holdout'] not in plan['train_seeds']
        assert len(plan['cases']) == 7*len(tasks.SKILLS)
    assert len(seen) == 17


def test_selection_uses_diagnosis_and_shared_policy():
    order = v5.priority({'domains':[{'domain':'libreoffice_impress','needs':{'completion': 4, 'recovery': 8}}]})
    assert order[:2] == ['impress', 'recovery']
    assert pipeline.check_policy()['teachers'] == [pipeline.ot.PRIMARY, pipeline.ot.BACKUP]
    assert sum(pipeline.check_policy()['quotas'].values()) == 100


def test_approval_cannot_be_inferred_from_self_reported_preview(tmp_path):
    ow.save(tmp_path/'manifest.json', {'dataset_version': v5.VERSION, 'complete': True})
    with pytest.raises(ValueError, match='unapproved'):
        v5.verify_release(v5.VERSION, tmp_path)
    with pytest.raises(ValueError, match='100 complete'):
        ow.save(v5.work(tmp_path)/'round.json', dict(status='DIAGNOSED', contract=v5.contract(),
                task_digest=ow.qc.digest(ow.task_set())))
        ctrl.run(SimpleNamespace(stage='build'), SimpleNamespace(data_dir=tmp_path), common, v5.work(tmp_path))


def test_memory_gate_recomputes_state_and_rejects_protocol_drift():
    db = Mock()
    output = dict(output_format=wm.DESKTOP_FORMAT, model_version='m', raw_output='{"memory":{"progress":"ok"}}',
                  memory_after={'progress':'ok'}, memory_update={'set':{'progress':'ok'}})
    row = dict(evidence=True, version='m', episode_id='e', steps=1, state='ok')
    for update, valid in [({}, True), ({'output_format': ow.qc.FORMAT}, False), ({'memory_after': {}}, False),
                          ({'model_version':'different'}, False), ({'raw_output':'{}'}, False)]:
        db.execute.return_value.fetchall.return_value = [dict(episode_id='e', step_id=0, model_output=dict(output, **update))]
        trial = row.copy()
        ow.check_memory_evidence(db, [trial])
        assert trial['evidence'] is valid


def test_control_api_locks_and_never_submits_training(tmp_path):
    app = create_app(Settings(_env_file=None, data_dir=tmp_path, postgres_password='test', minio_root_password='test-only',
                              console_password=None))
    api = '/api/v1/rsi/osworld/v5'
    with patch('alvarezgui.app.subprocess.Popen') as spawn:
        spawn.return_value.pid = 4321
        assert call(app, 'GET', api)[0] == 200
        assert call(app, 'POST', api+'/train')[0] == 422
        assert call(app, 'POST', api+'/record')[0] == 409
        ow.save(v5.work(tmp_path)/'round.json', {'status':'DIAGNOSED'})
        assert call(app, 'POST', api+'/pause')[0] == 200
        assert call(app, 'POST', api+'/record')[0] == 409
        with (v5.work(tmp_path)/'lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            assert call(app, 'POST', api+'/resume')[0] == 409
        spawn.assert_not_called()
        assert call(app, 'POST', api+'/resume?wave=impress&jobs=2&attempts=3')[0] == 200
        assert '--release=v5' in spawn.call_args.args[0] and '--wave=impress' in spawn.call_args.args[0]
        assert spawn.call_args.kwargs['pass_fds']
