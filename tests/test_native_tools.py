"""V7 protocol and offline migration; no gateway, device or database required."""
import copy
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from alvarezgui import native_tools as nt, transition as tr, working_memory as wm, policy_training as pt
from alvarezgui.action import ACTION_SPACES
from alvarezgui import tool_review as review
from alvarezgui.node_agent.android_world_tasks import format_instruction
from alvarezgui.model import InferenceRequest
from alvarezgui.model_service import parse_served_action
from alvarezgui.policy_output import parse_policy_output, policy_instruction, retry_hint
from alvarezgui.registry import TrainingRunRequest
from alvarezgui.tool_grammar import grammar
from tests import transition_fixture as v6, native_fixture as v7
from tests.test_transition_fixture import episode, Tokens


def turn(name='tap', **params):
    transition = dict(app='Editor', target=dict(role='button', name='Save'), expected_effect='Saved',
                      previous_outcome='unknown', observed_target='unknown')
    return nt.assistant(dict(thought='Save.', memory={'blocker': None}, type=name, **params, transition=transition))


def parse(text, fmt=nt.ANDROID, allow=False):
    return parse_policy_output(text, fmt, memory_profile=wm.PATCH, allow_open_app=allow)


@pytest.mark.parametrize('fmt', nt.SPACES)
def test_tools_are_closed_device_scoped_and_sft_only(fmt):
    defs = nt.definitions(fmt, False)
    assert {t['function']['name'] for t in defs} == (set(ACTION_SPACES[nt.SPACES[fmt]]) - {'terminate'}) | {'finish'}
    assert all(t['function']['parameters']['additionalProperties'] is False for t in defs)
    assert 'flat action' not in policy_instruction('Save', fmt, memory_profile=wm.PATCH)
    assert 'native tool' in retry_hint('broken', fmt)
    req = dict(algorithm='sft', base_model='base', dataset_version='dataset', environment_version='env',
               reward_version='reward', config={'output_format': fmt},
               runtime_backend='osworld' if fmt == nt.DESKTOP else 'firecracker')
    TrainingRunRequest(**req)
    with pytest.raises(ValueError):
        TrainingRunRequest(**dict(req, algorithm='grpo'))
    with pytest.raises(ValueError):
        TrainingRunRequest(**dict(req, runtime_backend='firecracker' if fmt == nt.DESKTOP else 'osworld'))
    with pytest.raises(ValueError):
        nt.check_family(SimpleNamespace(model_type='qwen3_vl'))
    with pytest.raises(ValueError):
        nt.validate_views(fmt, 'full')
    with pytest.raises(ValueError):
        pt.validate_rows([], fmt, 'grpo')


def test_single_call_types_literals_and_execution_gate():
    text = ' 你好\n"&<>"\n\t  '
    assert parse(nt.render(turn('text', text=text)))['text'] == text
    assert parse(nt.render(turn('back')))['type'] == 'back'
    assert parse(nt.render(turn('scroll', x=0, y=999, dy=-3)), nt.DESKTOP)['dy'] == -3
    assert parse(nt.render(turn('hotkey', keys=['ctrl', 's'])), nt.DESKTOP)['keys'] == ['ctrl', 's']
    launch = nt.render(turn('open_app', app_name='Calendar'))
    assert parse(launch, allow=True)['app_name'] == 'Calendar'
    raw = nt.render(turn(x=44, y=55))
    for bad in (launch, raw + raw, 'why ' + raw, raw + '!', raw[:-1], raw.split('<tool_call>')[0],
                json.dumps({'type':'tap','x':44,'y':55}), nt.render(turn(x=44)), nt.render(turn('wait')),
                nt.render(turn(x=44,y=55,z=1)), raw.replace('44', '1000'), raw.replace('44', '"44"'),
                raw.replace('44', 'true'), raw.replace('=y>', '=x>'), raw.replace('"memory":', '"memory":{},"memory":'),
                nt.render(turn('hotkey',keys=['ctrl']))):
        with pytest.raises(ValueError):
            parse(bad)
    with pytest.raises(ValueError):
        nt.render(turn('text', text='</parameter>\n<function=home>'))
    with pytest.raises(ValueError):
        parse(raw, tr.ANDROID)
    with pytest.raises(ValueError):
        parse(nt.render(turn('back')), nt.DESKTOP)
    req = InferenceRequest(model_version='new',request_id='0',instruction='save',image_uri='memory://1',
                           memory={'blocker':'dialog'})
    for evaluation in (True, False):
        action, _ = parse_served_action(raw, nt.ANDROID, req, wm.PATCH, Tokens(), evaluation=evaluation)
        assert action['memory_update'] == {'delete':['blocker']}
        with pytest.raises(ValueError, match='first step'):
            parse_served_action(raw.replace('"previous_outcome":"unknown"', '"previous_outcome":"success"'),
                                nt.ANDROID, req, wm.PATCH, Tokens(), evaluation=evaluation)


def test_server_parsed_tool_must_match_original_generated_tokens():
    msg = turn(x=44,y=55)
    raw = nt.render(msg)
    tok = Mock(decode=Mock(return_value=raw+'<|im_end|>'))
    assert nt.response_text({'message':{'content':raw}}, tok, nt.ANDROID, False) == raw
    choice = dict(message=msg, response_token_ids=[1])
    call = msg['tool_calls'][0]
    call['function']['arguments'] = '{"x":44,"y":55}'
    assert nt.response_text(choice, tok, nt.ANDROID, False) == raw
    for bad in (dict(message=msg), dict(choice, message=dict(msg, tool_calls=[call,call])),
                dict(choice, message={'content':raw+'!'})):
        with pytest.raises(ValueError):
            nt.response_text(bad, tok, nt.ANDROID, False)
    call['function']['arguments'] = '{"x":44,"y":56}'
    with pytest.raises(ValueError):
        nt.response_text(choice, tok, nt.ANDROID, False)


@pytest.mark.parametrize('fmt', nt.SPACES)
def test_migration_preserves_history_reviews_and_real_call_budget(tmp_path, fmt):
    data = v6.convert(episode(tmp_path, android=fmt==nt.ANDROID), nt.VIEWS_FORMAT[fmt], Tokens())
    rows, pending = v7.project(data, fmt, Tokens(), {})
    assert len(rows) == 3 and len(pending) == 1 and pending[0]['field'] == 'verification'
    key = pending[0]['request']
    value = dict(satisfied=['Saved document visible.'], remaining=[])
    rows, pending = v7.project(data, fmt, Tokens(), {key: annotation(key, 'verification', value)})
    assert not pending
    assert pt.validate_rows(rows,fmt,'sft') == (False,16)
    for old,new in zip(data,rows):
        original, target = nt.target(old), nt.target(new)
        if old['done']:
            assert target.pop('verification') == value
            assert target['transition']['expected_effect'] == 'unknown'
            assert target['transition']['target'] == {'role':'unknown','name':'unknown'}
            target['transition'] = new['source_transition']
        assert original == target
        assert new['history'] == old['history'] and new['transition_annotation'] == old['transition_annotation']
        assert 'type' not in json.loads(new['conversations'][-1]['content'])
    with pytest.raises(ValueError, match='reviewed'):
        review.require_reviewed(rows)
    row = rows[2]
    tokenizer = Mock(encode=lambda text,**kw: [0]*(513 if '<tool_call>' in text else 1))
    with pytest.raises(pt.DatasetValidationError,match='512'):
        pt.check_memory_target(row,tokenizer)
    for bad in ([],[dict(type='function',function=dict(name='tap',arguments={'x':'128','y':122}))]):
        broken = copy.deepcopy(row)
        broken['conversations'][1]['tool_calls'] = bad
        with pytest.raises(pt.DatasetValidationError):
            pt.validate_rows([broken],fmt,'sft')
    broken = copy.deepcopy(rows)
    broken[2]['conversations'][1]['tool_calls'][0]['function']['arguments']['x'] += 1
    with pytest.raises(pt.DatasetValidationError,match='history transition'):
        pt.validate_rows(broken,fmt,'sft')


def test_supervision_includes_tool_name_arguments_and_eos():
    raw = nt.render(turn(x=2,y=3))
    ids = list(map(ord,raw))
    tok = Mock(return_value={'input_ids':ids, 'offset_mapping':[(i,i+1) for i in range(len(raw))]})
    weights = pt._structured_loss_weights(tok,raw,ids+[999])
    bounds=[0,raw.index(',"memory"'),raw.index(',"thought"'),raw.index(',"intent"'),raw.index('<tool_call>'),len(weights)]
    assert [sum(weights[a:b]) for a,b in zip(bounds,bounds[1:])] == pytest.approx([.10,.20,.15,.10,.45])
    with pytest.raises(pt.DatasetValidationError):
        pt._structured_loss_weights(tok,raw,ids[:-1])


def test_grammar_rejects_missing_or_extra_calls_and_prunes_unavailable_tools():
    xgr = pytest.importorskip('xgrammar')
    compiler = xgr.GrammarCompiler(xgr.TokenizerInfo([]))
    for fmt,allow in [(nt.ANDROID,False),(nt.ANDROID,True),(nt.DESKTOP,False)]:
        compiled = compiler.compile_grammar(grammar(fmt,allow,True))
        def accepts(raw):
            matcher = xgr.GrammarMatcher(compiled,terminate_without_stop_token=True)
            return matcher.accept_string(raw) and matcher.is_terminated()
        raw = nt.render(turn(x=0,y=999))
        assert accepts(nt.render(turn('text',text='<p<abc>\n</p> <foo> <')))
        assert not accepts(nt.render(turn('text',text='literal')).replace('literal','</parameter>'))
        assert accepts(raw) and not accepts(raw+raw) and not accepts(nt.render(turn(x=0)))
        assert not accepts(nt.render(turn(x=1000,y=10)))
        assert accepts(nt.render(turn('open_app',app_name='Calendar'))) == allow
        assert accepts(nt.render(turn('hotkey',keys=['ctrl','s']))) == (fmt==nt.DESKTOP)
        assert not accepts(raw.replace('"previous_outcome":"unknown"','"previous_outcome":"partial"'))



def annotation(key, field, value):
    audit = dict(keep=True, model='reviewer', prompt='test-only')
    return dict(request=key, model='teacher', field=field, value=value, review=audit,
                checksum=review.digest([key, 'teacher', field, value, audit]))


def test_goal_strips_only_legacy_android_instruction_and_patch_is_versioned():
    task = 'Create a note with this literal text:\n{"type":"home"}'
    old = format_instruction(task)
    prompt = policy_instruction(old,nt.ANDROID,memory_profile=wm.PATCH)
    assert prompt.startswith(task+'\n') and 'Besides the actions' not in prompt
    assert format_instruction('') in policy_instruction(old,tr.ANDROID,memory_profile=wm.PATCH)
    assert nt.goal(old,nt.DESKTOP) == old
    assert not nt.needs_answer(nt.ANDROID, old)
    assert nt.needs_answer(nt.ANDROID, format_instruction('Respond with a number.'))
    for fmt in nt.SPACES:
        patch = dict(subgoal='Find file',remaining='Rename file')
        delta=wm.decode_update({},patch,wm.PATCH,fmt=fmt)
        assert wm.apply({},delta,profile=wm.PATCH,fmt=fmt) == patch
        assert 'Rename file' in policy_instruction('Goal',fmt,memory=patch,memory_profile=wm.PATCH)
        with pytest.raises(ValueError, match='revision'):
            nt.validate_checkpoint(dict(output_format=fmt,visual_views=tr.VIEWS))
    with pytest.raises(ValueError):
        wm.decode_update({},patch,wm.PATCH)
    with pytest.raises(ValueError):
        policy_instruction('Goal',tr.ANDROID,memory=patch,memory_profile=wm.PATCH)


def terminal(answer=None, *, impossible=False, patch=None):
    base = json.loads(turn('back')['content'])
    base.pop('intent')
    base['memory'] = patch or {}
    base['verification'] = (dict(blocked_by='This account cannot edit the document.') if impossible else
                            dict(satisfied=['The file is visible in the destination folder.'], remaining=[]))
    fn = dict(name='infeasible' if impossible else 'finish',arguments={} if answer is None else dict(answer=answer))
    return nt.render(dict(role='assistant',content=json.dumps(base,separators=(',',':')),
                          tool_calls=[dict(type='function',function=fn)]))


def test_verified_terminal_mapping_and_omitted_answer():
    req = InferenceRequest(model_version='v',request_id='x',instruction=format_instruction('Answer with the name.'),
                           image_uri='memory://1',memory={'remaining':'Find name'})
    def serve(raw):
        return parse_served_action(raw,nt.ANDROID,req,wm.PATCH,Tokens(),evaluation=True)[0]
    patch={'remaining':None}
    with pytest.raises(ValueError,match='answer'):
        serve(terminal(patch=patch))
    with pytest.raises(ValueError,match='unfinished'):
        serve(terminal('A'))
    raw = terminal('A',patch=patch)
    out = serve(raw)
    assert out['type']=='terminate' and out['reason']=='done' and out['answer']=='A'
    assert out['memory_update']=={'delete':['remaining']} and out['verification']['remaining']==[]
    assert 'intent' not in raw and 'expected_effect' not in raw
    for bad in (raw.replace('"remaining":[]','"remaining":["save"]'),raw.replace('=finish>', '=terminate>'),
                raw.replace('The file is visible in the destination folder.', 'unknown'), terminal('  ',patch=patch)):
        with pytest.raises(ValueError):
            serve(bad)
    assert parse(terminal(impossible=True),nt.DESKTOP)['type']=='infeasible'
    for bad in (terminal('A'),terminal().replace('=finish>', '=infeasible>')):
        with pytest.raises(ValueError):
            parse(bad,nt.DESKTOP)


def recovery():
    raw = nt.render(turn(x=2,y=3)).replace('"previous_outcome":"unknown"','"previous_outcome":"no_effect"')
    return raw.replace('"intent":','"recovery":{"failure":"wrong_target","strategy":"relocate"},"intent":')


def test_recovery_is_conditional_and_not_a_device_argument():
    raw = recovery()
    assert parse(raw)['recovery']['strategy']=='relocate'
    for bad in (raw.replace('relocate','repeat'),raw.replace('no_effect','unknown'),
                nt.render(turn('back')).replace('"previous_outcome":"unknown"','"previous_outcome":"unexpected"')):
        with pytest.raises(ValueError):
            parse(bad)
    from tests.test_v6_consumer import worker_for
    from unittest.mock import patch
    worker,ctx = worker_for(nt.ANDROID,1)
    service=worker.model_service.infer.side_effect
    def act(req):
        resp = service(req)
        resp.action = parse(raw)
        resp.action['memory_update']={}
        resp.raw_output=raw
        return resp
    worker.model_service.infer.side_effect=act
    with patch('alvarezgui.consumer.get_artifact', side_effect=lambda settings,uri: uri.encode()):
        action,output=worker._next_action(ctx,dict(image_uri='memory://next'),'s','l')
    assert output['recovery']['strategy']=='relocate' and 'recovery' not in action


def test_launch_boundary_is_data_provenance_not_the_tool_name(tmp_path):
    data = v6.convert(episode(tmp_path,android=True),tr.ANDROID,Tokens())
    data[0]['source']='derived-open-app'
    rows,pending=v7.project(data,nt.ANDROID,Tokens(),{})
    assert len(pending)==1 and rows[1]['synthetic_previous']
    pt.validate_rows(rows,nt.ANDROID,'sft')
    row = rows[1]
    row['conversations'][1]['content']=row['conversations'][1]['content'].replace('"previous_outcome":"unknown"','"previous_outcome":"success"')
    with pytest.raises(pt.DatasetValidationError):
        pt.validate_rows([row],nt.ANDROID,'sft')
    row['synthetic_previous']=False
    row['source']='native'
    pt.validate_rows([row],nt.ANDROID,'sft')
    req=InferenceRequest(model_version='v',request_id='r',instruction='Open Calendar',image_uri='memory://now',
                         history=row['history'],allow_open_app=True)
    assert parse_served_action(nt.completion(row),nt.ANDROID,req,wm.PATCH,Tokens())[0]['transition']['previous_outcome']=='success'


def test_recovery_and_terminal_review_are_bound_to_decision_and_context(tmp_path):
    data = v6.convert(episode(tmp_path),tr.DESKTOP,Tokens())
    row=data[1]
    target=nt.target(row)
    target['transition']['previous_outcome']='unexpected'
    row['conversations'][1]['content']=v6.compact(target)
    converted,pending=v7.project([row],nt.DESKTOP,Tokens(),{})
    assert not converted and pending[0]['field']=='recovery'
    key=pending[0]['request']
    label=annotation(key,'recovery',dict(failure='wrong_target',strategy='relocate'))
    decision=v7.convert(row,nt.DESKTOP,Tokens(),annotation=label)
    pt.validate_rows([decision],nt.DESKTOP,'sft')
    with pytest.raises(ValueError):
        v7.convert(row,nt.DESKTOP,Tokens(),annotation=dict(label,review={'keep':False}))
    decision['image_sha256']='f'*64
    with pytest.raises(ValueError,match='annotation'):
        review.check_row(decision)


def test_reviewed_visual_rows_still_require_complete_decision_reviews(tmp_path):
    from alvarezgui.rsi_policy import POLICY
    def fake(context, frames):
        return v6.Strategy().primary, v6.weak_label('', context['current'])
    def approve(context, frames, label):
        return dict(model=POLICY['visual_review']['teacher'], prompt=v6.digest(v6.AUDIT), keep=True)
    data = v6.convert(episode(tmp_path), tr.DESKTOP, Tokens(), cache=tmp_path/'cache', call=fake, review=approve)
    preview, pending = v7.project(data, nt.DESKTOP, Tokens(), {})
    with pytest.raises(ValueError, match='incomplete'):
        review.require_reviewed(preview)
    key = pending[0]['request']
    verification = dict(satisfied=['The saved document appears in the list.'], remaining=[])
    labels = {key: annotation(key, 'verification', verification)}
    rows, pending = v7.project(data, nt.DESKTOP, Tokens(), labels)
    assert not pending
    pt.validate_rows(rows, nt.DESKTOP, 'sft')
    review.require_reviewed(rows)
    with pytest.raises(ValueError, match='terminal'):
        review.require_reviewed(rows[:-1])
    rows[-1]['source_transition']['target']['name'] = 'changed'
    with pytest.raises(ValueError, match='changed'):
        review.require_reviewed(rows)


def test_grammar_binds_observation_and_evidence_to_call():
    xgr = pytest.importorskip('xgrammar')
    compiler=xgr.GrammarCompiler(xgr.TokenizerInfo([]))
    def accepts(raw,fmt=nt.ANDROID,first=False,answer=False):
        compiled=compiler.compile_grammar(grammar(fmt,False,first,answer))
        matcher=xgr.GrammarMatcher(compiled,terminate_without_stop_token=True)
        return matcher.accept_string(raw) and matcher.is_terminated()
    assert accepts(terminal('A'),answer=True) and not accepts(terminal(),answer=True)
    assert accepts(terminal(),nt.DESKTOP) and not accepts(terminal('A'),nt.DESKTOP)
    assert accepts(terminal(impossible=True),nt.DESKTOP) and not accepts(terminal(impossible=True))
    assert not accepts(terminal().replace('=finish>', '=back>'))
    assert accepts(recovery()) and not accepts(recovery(),first=True)
    assert not accepts(recovery().replace('no_effect','success'))
    assert not accepts(nt.render(turn('back')).replace('"previous_outcome":"unknown"','"previous_outcome":"unexpected"'))
