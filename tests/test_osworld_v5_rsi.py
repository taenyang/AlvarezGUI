from concurrent.futures import Future
from unittest.mock import Mock, patch

import pytest
from alvarezgui import osworld_rsi as ow, osworld_v5_rsi as v5
from scripts import osworld_v5_round as pipeline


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


def test_selection_uses_diagnosis_and_shared_policy():
    order = v5.priority({'domains':[{'domain':'libreoffice_impress','needs':{'completion': 4, 'recovery': 8}}]})
    assert order[:2] == ['impress', 'recovery']
    assert pipeline.check_policy()['teachers'] == [pipeline.ot.PRIMARY, pipeline.ot.BACKUP]
    assert sum(pipeline.check_policy()['quotas'].values()) == 100


def test_approval_cannot_be_inferred_from_self_reported_preview(tmp_path):
    ow.save(tmp_path/'manifest.json', {'dataset_version': v5.VERSION, 'complete': True})
    with pytest.raises(ValueError, match='unapproved'):
        v5.verify_release(v5.VERSION, tmp_path)
