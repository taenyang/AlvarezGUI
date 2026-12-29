"""Synthetic V7 dual-view audit tests. Do not send images to the gateway."""
import copy
import json
from unittest.mock import Mock

import pytest

from scripts import dual_v7_pilot as dual
from tests.test_build_v6_dataset import Tokens, episode


def fixture(tmp_path):
    def label(context, frames):
        return dual.pilot.TEACHERS[0], dual.b.weak_label('', context['current'])
    def approve(context, frames, value):
        return dict(model=dual.pilot.REVIEWER, prompt=dual.b.digest(dual.b.AUDIT), keep=True)
    rows = dual.b.convert(episode(tmp_path, 'e'), dual.b.tr.DESKTOP, Tokens(),
                          cache=tmp_path/'visual', call=label, review=approve)
    for row in rows:
        row['source'] = 'synthetic-test'
    return rows


def test_scope_and_noncausal_prefix_fail_closed(tmp_path):
    rows = fixture(tmp_path)
    with pytest.raises(ValueError,match='ten pinned'):
        dual.select('desktop',rows,[])
    with pytest.raises(ValueError,match='mixed or noncausal'):
        dual.frames(rows[1:],'student')
    broken = [dict(rows[0],episode_id='another'),*rows[1:]]
    with pytest.raises(ValueError,match='mixed or noncausal'):
        dual.frames(broken,'history')
    assert dual.frames(rows,'student') == [1,2,3]
    assert dual.frames(rows,'history') == [0,1,2,3]
    assert dual.pixels(dict(type='tap',x=46,y=70),(1920,1080)) == {'x':88,'y':76}
    data = dual.evidence(rows,'student','verification')
    wire = json.loads(dual.payload(rows,'student',data,'test')[1][1])
    assert not {'reward','done','episode_id','image','app_image','transition_annotation'} & wire.keys()
    assert wire['geometry'][1]['normalized'] == {'x':128,'y':122}
    assert wire['geometry'][1]['screen_pixels'] == {'x':3,'y':4}
    assert wire['action_to_check'] == {'type':'finish'}


def fake(models, parts, parser):
    data=json.loads(parts[1][1])
    assert len(data['frame_steps']) == sum(t=='image' for t,_ in parts)
    if 'proposal' in data:
        response=dict(verdict='supported',frames=[data['current_step']],reason='Supported by supplied screen.')
    else:
        assert 'patch_to_check' not in data and 'observation_to_check' not in data
        if data['field']=='memory':
            response=dict(findings='Original red box is at the top.')
        elif data['field']=='wait':
            response=dict(outcome='unknown',basis='Unchanged, no failure indication.')
        else:
            response=dict(satisfied=['The new title is visible.'],remaining=[])
    return models[0],parser(json.dumps(response))


def test_source_repair_is_causal_and_replayed_before_review(tmp_path,monkeypatch):
    rows=fixture(tmp_path)
    original=copy.deepcopy(rows)
    monkeypatch.setattr(dual,'MEMORY_SOURCE',('e',1))
    ask=Mock(side_effect=fake)
    result,preview=dual.evaluate(rows,dual.nt.DESKTOP,tmp_path/'cache',Tokens(),ask)
    assert rows==original and result['passed'] and len(preview)==4
    assert ask.call_count==5
    for call in ask.call_args_list[:2]:
        data=json.loads(call.args[1][1][1])
        assert data['frame_steps']==[1] and data['memory_before']=={}
        assert not {'action_to_check','history','observation_to_check','patch_to_check'} & data.keys()
        assert list(data['geometry'][0])==['frame','original_size','sent_size']
    assert 'findings' not in preview[1]['memory']
    for step in (2,3):
        assert preview[step]['memory']['findings']=='Original red box is at the top.'
        assert 'Original red box' in preview[step]['conversations'][0]['content']
    with pytest.raises(ValueError,match='incomplete'):
        dual.review.require_reviewed(preview)
    assert dual.evaluate(rows,dual.nt.DESKTOP,tmp_path/'cache',Tokens(),ask)[0]==result
    assert ask.call_count==5


def test_wait_relabel_rebuilds_history_without_changing_original(tmp_path):
    rows=fixture(tmp_path)
    action=dual.nt.target(rows[1]);action.pop('text')
    transition = action.pop('transition')
    action.update(type='wait',duration_ms=400,transition=transition)
    rows[1]['conversations'][1]['content']=dual.b.compact(action)
    prior=dual.nt.target(rows[2]);prior['transition']['previous_outcome']='no_effect'
    rows[2]['conversations'][1]['content']=dual.b.compact(prior)
    rows=dual.replay(rows,{})
    old=copy.deepcopy(rows)
    result,preview=dual.evaluate(rows,dual.nt.DESKTOP,tmp_path/'cache',Tokens(),fake)
    assert rows==old and result['passed']
    assert [ev['kind'] for ev in result['events']]==['wait','verification']
    assert preview[3]['history'][-1]['transition']['previous_outcome']=='unknown'
    assert 'recovery' not in dual.nt.target(preview[2])
    assert preview[2]['original_transition_annotation']==old[2]['transition_annotation']
    assert preview[2]['transition_annotation']!=old[2]['transition_annotation']


def test_memory_gap_is_not_a_positive_and_cannot_be_retried(tmp_path):
    rows=fixture(tmp_path)
    def gap(models,parts,parser):
        data=json.loads(parts[1][1])
        if 'proposal' in data and 'Student view:' in parts[0][1]:
            return models[0],parser(json.dumps(dict(verdict='missing',frames=[3],reason='Missing original layout.')))
        return fake(models,parts,parser)
    ask=Mock(side_effect=gap)
    for _ in range(2):
        result,preview=dual.evaluate(rows,dual.nt.DESKTOP,tmp_path/'cache',Tokens(),ask)
        assert not preview and result['reasons']==['memory_gap']
    assert ask.call_count==3
    with pytest.raises(ValueError):
        dual.parse('{"verdict":"supported","frames":[0,3],"reason":"test"}', 'verification',{},[1,2,3],True)
