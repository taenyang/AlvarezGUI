"""No teacher, network or runtime calls: synthetic data for the native recorder."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from alvarezgui.model import InferenceRequest
from scripts import record_v7_native as rec


def request(platform='android',home=True):
    return InferenceRequest(request_id='step',model_version='teacher',instruction='Start stopwatch',
                            action_space=platform,image_uri='memory://frame',allow_open_app=home)


def call(name='open_app',**args):
    meta=dict(observation=dict(app='Home',previous_outcome='unknown',observed_target='unknown'),
              memory={'subgoal':'Start stopwatch'},thought='Open Clock.',
              intent=dict(target=dict(role='icon',name='Clock'),expected_effect='Clock opens.'))
    return dict(type='function',function=dict(name=name,arguments=json.dumps(dict(decision=meta,**args))))


def test_tool_call_separates_metadata_and_retains_raw_response():
    original=call(app_name='Clock')
    tok=Mock(encode=Mock(return_value=SimpleNamespace(ids=[1])))
    item=rec.decode(original,request(),tok)
    assert item['action']==dict(type='open_app',app_name='Clock')
    assert item['memory_after']=={'subgoal':'Start stopwatch'}
    assert item['turn']['tool_calls'][0]['function']['arguments']=={'app_name':'Clock'}
    assert 'decision' in json.loads(item['call']['function']['arguments'])
    for bad in (call('tap',x='200',y=300),call('tap',x=200),call('home',extra=2),call('finish')):
        with pytest.raises(ValueError):rec.decode(bad,request(),tok)
    with pytest.raises(ValueError):rec.decode(original,request(home=False),tok)
    with pytest.raises(rec.ot.Rejected):
        rec.decode(call('hotkey',keys=['ctrl','alt','t']),request('desktop',False),tok)


def test_skill_counts_and_noop_isolation(monkeypatch):
    import sys
    # The standalone recorder loads the gateway module from scripts/. No real gateway in tests.
    monkeypatch.setitem(sys.modules, 'teacher_bench', SimpleNamespace())
    desktop=rec.desktop_catalog()
    assert len(desktop)==128 and len({name.split('/')[0] for name in desktop})==10
    assert all(len({c.seed for c in group})==3 for group in desktop.values())
    assert all(f'{c.domain}/{c.skill}'==skill for skill,group in desktop.items() for c in group)
    order=rec.ordered_skills('desktop',desktop)
    assert len(set(order))==len(order)==128 and order[0]=='os/mkdir'
    for task in rec.aw.NOOP_EVAL_TASKS:
        with pytest.raises(ValueError,match='not trainable'):
            rec.android(task,713,None,None,None)
    for seed in (200,1000000,-1):
        with pytest.raises(ValueError,match='not trainable'):
            rec.android('ClockStopWatchRunning',seed,None,None,None)


def test_tool_schemas_do_not_change_student_protocol():
    tools=rec.tools(rec.nt.ANDROID,True,False)
    assert all('decision' in t['function']['parameters']['required'] for t in tools)
    assert all('decision' not in t['function']['parameters']['properties']
               for t in rec.nt.definitions(rec.nt.ANDROID,True,False))
    assert 'open_app' not in [t['function']['name'] for t in rec.tools(rec.nt.DESKTOP,False,False)]
