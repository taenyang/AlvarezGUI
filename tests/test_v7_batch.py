"""Synthetic-only tests for authorized scope, visual cache and decision adjudication."""
from unittest.mock import Mock
import json

import pytest

from scripts import annotate_v7_batch as batch
from tests.test_build_v6_dataset import Tokens, episode
from tests.test_pilot_v7_decisions import fixture


def test_scope_blocks_excluded_episodes_before_teacher(tmp_path, monkeypatch):
    monkeypatch.setattr(batch,'LIMITS',{'desktop':(1,4)})
    good = list(episode(tmp_path, 'good'))
    excluded = [list(episode(tmp_path, eid)) for eid in batch.EXCLUDED]
    assert batch.scope('desktop',[good,*excluded]) == [good]
    with pytest.raises(ValueError):
        batch.scope('desktop',[good,good,*excluded])
    send = Mock()
    for ep in excluded:
        with pytest.raises(ValueError,match='isolated'):
            batch.process(ep,'desktop',{},{},Tokens(),tmp_path,send)
    send.assert_not_called()


def teacher(models, parts, parser):
    data = json.loads(parts[1][1])
    if 'field' in data:
        if 'proposal' in data:
            value = dict(verdict='supported',frames=[data['current_step']],reason='Supported by screenshot')
        else:
            value = dict(remaining=[],satisfied=['The new file is visible.'])
    elif 'proposal' in data:
        value = {'keep':True}
        assert 'unresolved redraws' in parts[0][1]
    else:
        value = batch.b.weak_label('',data['current'])
    return models[0],parser(json.dumps(value))


@pytest.mark.parametrize('android,hole',[(True,False),(False,True),(True,True)])
def test_full_replay_hidden_history_and_idempotent_resume(tmp_path,monkeypatch,android,hole):
    monkeypatch.setattr(batch,'OUT',tmp_path/'out')
    ep=list(episode(tmp_path,android=android,hole=hole))
    for step in ep:
        if step.row:
            step.row['source']='derived-open-app' if android and not step.index else 'demo'
    name='android' if android else 'desktop'
    send=Mock(side_effect=teacher)
    args=(ep,name,{},{},Tokens(),tmp_path/'results',send)
    result,rows=batch.process(*args)
    assert result['status']=='reviewed' and len(rows)==4-int(hole)
    assert send.call_count==2*len(rows)+3
    assert rows[-1]['conversations'][-1]['tool_calls'][0]['function']['name']=='finish'
    if hole:
        assert rows[1]['step_id']==2 and rows[1]['history_images'][-1]==str(ep[1].image)
    assert batch.process(*args)==(result,rows)
    assert send.call_count==2*len(rows)+3


def test_historical_veto_never_reasked(tmp_path):
    ep=list(episode(tmp_path))
    ctx=dict(current=ep[0].action,previous=[],unknown_previous=True)
    key=batch.old_key(ctx,[ep[0].checksum])
    send=Mock()
    result,rows=batch.process(ep,'desktop',{key:{'request':key,'review':{'keep':False}}},{},Tokens(),tmp_path,send)
    assert result==dict(status='visual_rejected',step=0,request=key) and not rows
    send.assert_not_called()


@pytest.mark.parametrize('second_verdict,expected', [('supported','supported'),('incorrect','revision_held')])
def test_unanimous_refusal_dispute_permits_one_revision_only(tmp_path,second_verdict,expected):
    rows=fixture(tmp_path)
    calls=[]
    def respond(models,parts,parser):
        data=json.loads(parts[1][1]); calls.append(data)
        n=len(calls)
        if n==1:
            value={'reject':'Cannot confirm.'}
        elif n==4:
            value={'satisfied':['File now visible.'],'remaining':[]}
        else:
            verdict = 'incorrect' if n<4 else ('supported' if n==5 else second_verdict)
            value=dict(verdict=verdict,frames=[3],reason='Check title.')
        return models[0],parser(json.dumps(value))
    for _ in range(2):
        record=batch.decide(rows,'verification',tmp_path/'reviews',respond)
        assert record['status']==expected and not batch.gate.eligible(record)
    assert len(calls)==6 and (tmp_path/'reviews'/'initial.json').exists()
    assert calls[4]['frame_steps']==[0,1,2,3] and calls[5]['frame_steps']==[1,2,3]


def test_stability_is_strictly_source_only(tmp_path):
    rows=fixture(tmp_path)
    def respond(models,parts,parser):
        data=json.loads(parts[1][1]); assert data['frame_steps']==[1]
        assert 'history' not in data and 'action_to_check' not in data
        return models[0],parser('{"state":"unstable","reason":"Stale preview"}')
    result=batch.gate.stability(rows[:2],dict(findings='Blank area'),tmp_path/'check',respond)
    assert result['value']['state']=='unstable'
    with pytest.raises(ValueError):
        batch.gate.parse_stability('{"state":"stable","state":"unstable","reason":"test"}')
