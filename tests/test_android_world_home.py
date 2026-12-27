import json
import subprocess
from unittest.mock import Mock, patch

import pytest

from alvarezgui import working_memory as wm
from alvarezgui.action import validate_action
from alvarezgui.console_store import EvaluationRequest
from alvarezgui.consumer import home_open_app
from alvarezgui.model import InferenceRequest, InvalidActionOutputError
from alvarezgui.model_service import parse_served_action
from alvarezgui.node_agent.docker_emulator import DockerEmulatorConfig, DockerEmulatorRuntime
from alvarezgui.policy_output import policy_instruction
from alvarezgui.task_store import AW_HOME_GROUP


OPEN = {'type': 'open_app', 'app_name': 'Simple SMS Messenger'}


def test_only_selected_android_world_eval_can_open_apps():
    ctx = dict(group_id=AW_HOME_GROUP, eval_id='eval', task_type='android_world')
    assert home_open_app(ctx)
    for override in [dict(group_id=None), dict(eval_id=None), dict(run_id='rl'), dict(task_type='osworld')]:
        assert not home_open_app({**ctx, **override})
    spec = dict(model_versions=['A', 'C'], tasks=[dict(task_type='android_world',
                app_image='android_world:SimpleSmsSend:1000000')])
    assert EvaluationRequest(**spec).home_open_app_versions == []
    assert EvaluationRequest(**spec, home_open_app_versions=['C']).home_open_app_versions == ['C']
    with pytest.raises(ValueError):
        EvaluationRequest(**spec, home_open_app_versions=['B'])
    with pytest.raises(ValueError):
        validate_action(OPEN)
    with pytest.raises(ValueError):
        validate_action(OPEN, 'desktop', allow_open_app=True)
    for name in ('', ' ', '--help', 'x; date', 'x\n', 'x & y', '$(cmd)', 'x|y', 'x'*129):
        with pytest.raises(ValueError):
            validate_action(dict(OPEN, app_name=name), allow_open_app=True)


def test_v4_open_app_is_visible_in_prompt_and_replayed_history():
    req = InferenceRequest(request_id='r', model_version='v4', image_uri='fake://screen', instruction='Send SMS')
    raw = json.dumps(dict(OPEN, thought='Open messages.', memory={}))
    tok = Mock()
    tok.encode.return_value = []
    assert 'open_app' not in policy_instruction('Send SMS', wm.FORMAT, memory_profile=wm.PATCH)
    with pytest.raises(InvalidActionOutputError):
        parse_served_action(raw, wm.FORMAT, req, wm.PATCH, tok)
    req.allow_open_app = True
    action, _ = parse_served_action(raw, wm.FORMAT, req, wm.PATCH, tok)
    assert action.pop('memory_update') == {}
    prompt = policy_instruction('Send SMS', wm.FORMAT, [action], memory_profile=wm.PATCH, allow_open_app=True)
    assert 'open_app(app_name)' in prompt and 'Simple SMS Messenger' in prompt


def test_home_emulator_reset_and_one_nonterminal_action(tmp_path):
    rt = DockerEmulatorRuntime(DockerEmulatorConfig(binary='docker', state_dir=tmp_path))
    rt._request = Mock(side_effect=lambda method, path, **kw: (
        {'goal': 'Send SMS'} if path == '/task/goal' else {'status': 'success'}))
    rt._docker = Mock(return_value=subprocess.CompletedProcess([], 0, b'1\n', b''))
    rt._set_screen = Mock()
    rt._adb = Mock(return_value=b'1\n')
    rt._foreground_package = Mock(return_value='com.google.android.apps.nexuslauncher')
    with patch('time.sleep'):
        rt.create('s')
        rt.initialize_task('s', 'android_world', 'android_world:SimpleSmsSend:1000000', '', home_open_app=True)
        assert rt._adb.call_count == 1  # boot check only, no monkey launch
        reset = rt._request.call_args
        assert reset.args == ('POST', '/reset') and reset.kwargs['params'] == {'go_home': True}
        assert not rt.execute('s', OPEN)['done']
        call = rt._request.call_args
        assert call.args == ('POST', '/execute_action')
        assert call.kwargs['json'] == {'action_type': 'open_app', 'app_name': 'Simple SMS Messenger'}
        assert call.kwargs['base_url'] == reset.kwargs['base_url']
        rt.destroy('s')


def test_home_mode_does_not_preselect_stopwatch_or_preload_browser():
    pytest.importorskip('android_world')
    from alvarezgui.node_agent import android_world_env as aw

    env = Mock()
    with aw.fixture_directory(home_open_app=True), patch.object(aw, '_original_clock_paused_initialize'), \
            patch.object(aw, '_original_browser_initialize'), patch.object(aw.adb_utils, 'launch_app') as launch, \
            patch.object(aw.adb_utils, 'grant_permissions'), patch.object(aw.adb_utils, 'issue_generic_request'), \
            patch.object(aw, 'open_browser_page') as page:
        aw.clock_tasks.ClockStopWatchPausedVerify({}).initialize_task(env)
        maze = aw.browser_tasks.BrowserMaze({'browser_task_seed': 1})
        maze.initialize_task(env)
        assert maze.goal.startswith('Open WebView Shell')
        launch.assert_not_called()
        page.assert_not_called()
    assert aw.browser_tasks.BrowserMaze({'browser_task_seed': 1}).goal.startswith('task.html is open')
