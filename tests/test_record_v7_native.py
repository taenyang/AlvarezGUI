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


def test_native_responses_contract():
    original=call(app_name='Clock')
    definitions=rec.tools(rec.nt.ANDROID,True,False)
    item=dict(type='function_call',**original['function'])
    post=Mock(return_value=dict(status='completed',output=[dict(type='reasoning'),item]))
    parts=[('image','abc'),('text','goal')]
    assert rec.response_calls(post,'teacher',definitions,parts)==[original]
    path,body=post.call_args.args
    assert path=='/v1/responses' and not body['store'] and 'reasoning' not in body
    assert not body['parallel_tool_calls'] and body['tool_choice']=='required'
    assert body['input'][0]['content']==[dict(type='input_image',image_url='data:image/jpeg;base64,abc'),
                                         dict(type='input_text',text='goal')]
    assert all(t['type']=='function' and 'decision' in t['parameters']['required'] for t in body['tools'])
    post.return_value['status']='incomplete'
    with pytest.raises(ValueError,match='incomplete'):
        rec.response_calls(post,'teacher',definitions,parts)


def test_retry_preserves_seed_and_resume_skips_accepted(tmp_path,monkeypatch):
    monkeypatch.setattr(rec,'ROOT',tmp_path)
    monkeypatch.setattr(rec.v5.batch,'allowed',lambda:True)
    monkeypatch.setattr(rec.time,'sleep',lambda _:None)
    check=Mock()
    monkeypatch.setattr(rec,'verify_accepted',check)
    attempts=[]
    def record(name,skill,trial,pool,config,tok,folder,model):
        attempts.append((trial,model))
        result=dict(skill=skill,platform=name,trial=trial,seed=pool[skill][trial//2],teacher=model,
                    accepted=len(attempts)==3,stage='record',infra=len(attempts)==1,error='GatewayError')
        rec.save(folder/'result.json',result)
        return result
    monkeypatch.setattr(rec,'record_one',record)
    args=('android','task',0,[2,1,0],{'task':[1,2,3]},None,None)
    assert rec.record_skill(*args)=='accepted'
    assert rec.record_skill(*args)=='accepted'
    primary,backup=rec.pilot.TEACHERS
    assert attempts==[(3,primary),(3,backup),(4,primary)]
    check.assert_called_once()


def test_infrastructure_outage_pauses_without_gap(tmp_path,monkeypatch):
    monkeypatch.setattr(rec,'ROOT',tmp_path)
    monkeypatch.setattr(rec.v5.batch,'allowed',lambda:True)
    monkeypatch.setattr(rec.time,'sleep',lambda _:None)
    record=Mock(return_value=dict(accepted=False,infra=True,stage='record',error='GatewayError'))
    monkeypatch.setattr(rec,'record_one',record)
    assert rec.record_skill('android','task',0,[0,0,0],{'task':[1,2,3]},None,None)=='blocked'
    assert [x.args[2] for x in record.call_args_list]==[0]*rec.INFRA_LIMIT


def test_worker_does_not_stop_on_quality_gaps(tmp_path,monkeypatch):
    monkeypatch.setattr(rec,'ROOT',tmp_path)
    order=['old','gap','a','b','c','d']
    prior=dict(accepted={'android':{'old':{}}},gaps={'android':['gap']},used={'android':{'gap':[1,1,1]}})
    binding=dict(prior=prior,order={'android':order})
    record=Mock(side_effect=['gap']*3+['accepted','gap'])
    monkeypatch.setattr(rec,'record_skill',record)
    assert rec.worker('android',binding,order,None,None)
    assert [x.args[1] for x in record.call_args_list]==['a','b','c','d','gap']
    assert record.call_args.args[3]==[1,1,1]
    assert rec.read(tmp_path/'android.json')['counts']=={'accepted':2,'gap':4}
