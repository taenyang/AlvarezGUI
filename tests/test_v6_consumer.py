"""No DB or sandbox required: exercise V6 history and strict consumer metadata boundaries."""
import base64
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest

from alvarezgui import transition as tr, native_tools as nt
from alvarezgui.consumer import Consumer
from alvarezgui.model import InferenceResponse, InvalidActionOutputError
from alvarezgui.node_agent.runtime import RuntimeOperationError
from alvarezgui.task_store import TaskStateConflictError, TaskStore


def prediction(app, first=False):
    return dict(app=app, target=dict(role='button', name='Save'), expected_effect='Saved',
                previous_outcome='unknown' if first else 'success', observed_target='unknown' if first else 'File')


def step(i, fmt=tr.ANDROID):
    return dict(step_id=i, action=dict(type='tap', x=i, y=5, thought='Click.', foreground='private.package'),
                image_uri=f's3://screens/{i}.png', transition=prediction(f'app{i}', i == 0), output_format=fmt,
                invalid=None, invalid_action=False, done=False)


def store_with(rows):
    db = MagicMock()
    db.execute.return_value.fetchall.return_value = rows
    return TaskStore(db)


@pytest.mark.parametrize('index', [0, 1, 2, 3, 16, 20])
def test_v6_committed_window_and_frame_alignment(index):
    start = max(0, index-16)
    rows = [step(i) for i in range(start, index)]
    store = store_with(rows)
    history, frames = store.transition_history('current-episode', index, tr.ANDROID)
    assert [a['x'] for a in history] == list(range(start, index))
    assert [a['transition']['app'] for a in history] == [f'app{i}' for i in range(start, index)]
    assert 'private.package' not in str(history)
    assert frames == [f's3://screens/{i}.png' for i in range(max(0,index-2),index)]
    if not index:
        store.connection.execute.assert_not_called()
    else:
        sql, params = store.connection.execute.call_args.args
        assert 'episode_id = %s' in sql and 'step_id < %s' in sql
        assert params == ('current-episode', start, index)
        assert 'transition' not in rows[-1]['action']


@pytest.mark.parametrize('bad', [dict(step_id=3), dict(step_id=0), dict(invalid=True), dict(done=True),
                                  dict(invalid_action=True), dict(output_format=tr.DESKTOP), dict(image_uri=None),
                                  dict(action={'type':'terminate'}), dict(transition=None)])
def test_v6_refuses_invalid_prior_decision(bad):
    with pytest.raises((TaskStateConflictError, ValueError)):
        store_with([step(0), dict(step(1), **bad)]).transition_history('episode', 2, tr.ANDROID)


def test_v6_incomplete_or_reordered_history_never_shifts_markers():
    for rows in ([step(0)], [step(1),step(0)], [step(0),step(2)]):
        with pytest.raises(TaskStateConflictError):
            store_with(rows).transition_history('e', 2, tr.ANDROID)


def worker_for(fmt, index=3):
    worker = Consumer.__new__(Consumer)
    worker.runtime = Mock()
    worker.wait_mode = 'pause'
    worker.lease_ttl = None
    worker.settings = SimpleNamespace(osworld_eval_timing='reference', model_request_timeout_seconds=15)
    store = store_with([step(i,fmt) for i in range(index)])
    def service(req):
        return InferenceResponse(request_id=req.request_id, model_version=req.model_version, latency_ms=1,
                                 raw_output='{}', output_format=fmt, action={
                                     'type':'enter', 'thought':'Commit.', 'transition':prediction('Editor',index==0),
                                     'memory_update':{'set':{'progress':'Updated'}}})
    worker.model_service = Mock(infer=Mock(side_effect=service))
    worker._store_call = Mock(side_effect=lambda name,*args: store.transition_history(*args)
                              if name=='transition_history' else True)
    context = dict(task_id='t', episode_id='ep', current_step=index, policy_version='v6', output_format=fmt,
                   task_type='osworld' if fmt in (tr.DESKTOP,nt.DESKTOP) else 'android_world', eval_id='ev', instruction='Save.',
                   memory={'progress':'Pending'} if index else {})
    return worker, context


@pytest.mark.parametrize('fmt', nt.VISUAL)
@pytest.mark.parametrize('index', [0,1,3])
def test_v6_requests_raw_frames_and_never_executes_predictions(fmt,index):
    worker,ctx = worker_for(fmt,index)
    with patch('alvarezgui.consumer.get_artifact', side_effect=lambda settings,uri: uri.encode()):
        action, output = worker._next_action(ctx,dict(image_uri='memory://now', ui_tree_uri='hidden'), 's','l')
    req = worker.model_service.infer.call_args.args[0]
    assert req.ui_tree_uri is None and req.action_space == ('desktop' if fmt in (tr.DESKTOP,nt.DESKTOP) else 'android')
    assert [base64.b64decode(x.split(',')[1]).decode() for x in req.history_image_uris] == [
        f's3://screens/{i}.png' for i in range(max(0,index-2),index)]
    assert req.image_uri == 'memory://now' and len(req.history)==index
    assert action == {'type':'enter','thought':'Commit.'}
    assert output['memory_after'] == {'progress':'Updated'} and req.memory == ctx['memory']
    assert output['transition'] == prediction('Editor',index==0)
    if index:
        assert (output['app_before'],output['app_after']) == (f'app{index-1}', 'Editor')
    else:
        assert 'app_before' not in output and 'app_after' not in output
    assert worker.runtime.pause.call_count == int(fmt in (tr.ANDROID,nt.ANDROID))


def test_v21_desktop_does_not_send_grader_or_probe_data_to_model():
    from alvarezgui.model_service import serving_input
    from alvarezgui.node_agent.osworld_v2 import OsworldV21Runtime
    from alvarezgui.working_memory import PATCH

    worker, context = worker_for(nt.DESKTOP, 0)
    worker.runtime = Mock(spec=OsworldV21Runtime)
    context.update(status='RUNNING_ENV', max_steps=2, app_image='osworld:v2_1/054',
                   instruction='PRIVATE_PREVIOUS_PHASE', memory={'progress': 'PRIVATE_OLD_MEMORY'},
                   hint='PRIVATE_HINT', evaluator='PRIVATE_RULE')
    worker.runtime.observe.return_value = dict(
        image_uri='memory://current', phase_start=0, phase_instruction='Choose a file.',
        user_dialogue=[], ui_tree_uri='PRIVATE_DOM', reward='PRIVATE_GRADE',
        checks={'solution': 'PRIVATE_PROBE'}, foreground_package='PRIVATE_PACKAGE')
    worker.runtime.execute.return_value = {'done': True, 'reward': {'total': 0.75, 'details': 'PRIVATE_SCORE'}}
    calls = worker._store_call.side_effect
    worker._store_call.side_effect = lambda name, *args: context if name == 'get_execution_context' else calls(name, *args)
    worker._run_episode('t', 'ep', 's', 'l')
    worker.model_service.infer.assert_called_once()
    request = worker.model_service.infer.call_args.args[0]
    assert request.instruction == 'Choose a file.' and not request.history and not request.memory
    assert request.allow_ask_user and not request.allow_open_app and request.ui_tree_uri is None
    assert 'PRIVATE_' not in request.model_dump_json() and 'osworld:v2_1' not in request.model_dump_json()
    request.hint = 'PRIVATE_HINT'
    prompt, _ = serving_input(request, nt.DESKTOP, evaluation=True, history_steps=16,
                              history_outcomes=True, memory_profile=PATCH, max_tokens=None)
    assert 'PRIVATE_' not in prompt and 'ask_user' in prompt
    worker.runtime.execute.assert_called_once_with('s', {'type': 'enter', 'thought': 'Commit.'})


def test_v6_mismatch_fails_closed():
    worker,ctx = worker_for(tr.DESKTOP,0)
    with pytest.raises(RuntimeOperationError):
        worker._next_action(dict(ctx,task_type='android_world'),dict(image_uri='memory://now'),'s','l')
    worker.model_service.infer.assert_not_called()


def test_v6_runtime_refusal_never_commits_a_prediction_or_memory():
    worker,ctx = worker_for(tr.ANDROID,0)
    worker.runtime.observe.return_value = {'image_uri':'memory://now'}
    worker.runtime.execute.return_value = {'reward':{'invalid_action':True},'done':False}
    ctx.update(status='RUNNING_ENV',max_steps=10)
    calls = worker._store_call.side_effect
    worker._store_call.side_effect = lambda name,*args: ctx if name=='get_execution_context' else calls(name,*args)
    with pytest.raises(InvalidActionOutputError):
        worker._run_episode('t','ep','s','l')
    output = next(c.args[9] for c in worker._store_call.call_args_list if c.args[0]=='record_step')
    assert output['invalid'] and not {'transition','memory_after','memory_update'} & output.keys()
    assert worker.runtime.execute.call_args.args[1] == {'type':'enter','thought':'Commit.'}
