import base64
import io
import json
from types import SimpleNamespace
from unittest.mock import Mock

from PIL import Image
import pytest
from tokenizers import Tokenizer, models

from alvarezgui import policy_training as train, transition as tr, working_memory as wm, native_tools as nt
from alvarezgui.model import InferenceRequest
from alvarezgui.model_service import PolicyModelService, parse_served_action
from alvarezgui.policy_output import policy_instruction, parse_policy_output
from alvarezgui.sglang_adapter import SglangService
from scripts.v7_baseline import evaluation


def label():
    return dict(app='Editor', target=dict(role='button', name='Save'), expected_effect='Save dialog opens',
                previous_outcome='unknown', observed_target='unknown')


@pytest.mark.parametrize('fmt', nt.VISUAL)
@pytest.mark.parametrize('n',[0,1,2])
def test_v6_real_frames_and_prompts_match_training_hf_sglang(tmp_path,fmt,n):
    android = fmt in (tr.ANDROID,nt.ANDROID)
    size = (720,1600) if android else (1280,720)
    paths = []
    for i in range(n+1):
        path = tmp_path/f'frame-{i}.png'
        Image.new('RGB',size,(45*i,40,0)).save(path)
        paths.append(path)
    history = [dict(type='tap',x=500,y=500,thought='Press.',transition=label()) for _ in range(n)]
    req = InferenceRequest(request_id='r',model_version='v',instruction='Save',history=history,
        history_image_uris=[x.as_uri() for x in paths[:-1]],image_uri=paths[-1].as_uri(),
        action_space='android' if android else 'desktop',allow_open_app=android)
    tok = Tokenizer(models.WordLevel({'[UNK]':0},unk_token='[UNK]'))
    tok.save(str(tmp_path/'tokenizer.json'))
    (tmp_path/'config.json').write_text(json.dumps(dict(model_type='qwen3_5_moe')))
    (tmp_path/'policy_config.json').write_text(json.dumps(dict(output_format=fmt, memory_profile=wm.PATCH,
        coordinate_space='normalized-1000',history_steps=16,visual_views=tr.VIEWS,max_tokens=512,
        **(dict(tool_revision=nt.REVISION) if fmt in nt.SPACES else {}))))
    prompt=policy_instruction('Save',fmt,history,memory_profile=wm.PATCH,allow_open_app=android)
    raw=json.dumps(dict(thought='Save.',memory={},type='enter',transition=label()),separators=(',',':'))
    row=dict(output_format=fmt,instruction='Save',history=history,image=str(paths[-1]),history_images=list(map(str,paths[:-1])),
             conversations=[dict(role='user',content=prompt),dict(role='assistant',content=raw)])
    if fmt in nt.SPACES:
        row['allow_open_app'] = android
        row['conversations'][-1] = nt.assistant(json.loads(raw))
        raw = nt.completion(row)
    processor=SimpleNamespace(tokenizer=tok,apply_chat_template=Mock(return_value=SimpleNamespace(input_ids=SimpleNamespace(shape=(1,3)))))
    train._prepare(processor,row,family=train.QWEN3_5_MOE)
    content=processor.apply_chat_template.call_args.args[0][0]['content']
    service=PolicyModelService(lambda _:str(tmp_path),loader=lambda _:(object(),processor,None),evaluation=True)
    service._generate=Mock(return_value=(raw,0.1))
    assert service.infer(req).action['transition'] == label()
    hf=service._generate.call_args.args[2][0]['content']
    sg=SglangService('v',str(tmp_path),'http://unused',evaluation=True).body(req)
    parts=sg['messages'][0]['content']
    if fmt in nt.SPACES:
        assert sg['tools'] == processor.apply_chat_template.call_args.kwargs['tools'] == nt.definitions(fmt,android)
        assert processor.apply_chat_template.call_args.args[0][1]['tool_calls'] == row['conversations'][1]['tool_calls']
        assert sg['ebnf'] and not sg['parallel_tool_calls'] and sg['return_token_ids']
    else:
        assert 'tools' not in sg and 'ebnf' not in sg
    assert len(content)==len(hf)==len(parts)==n+2
    assert content[-1]['text']==hf[-1]['text']==parts[-1]['text']==prompt
    assert service._generate.call_args.args[3].max_tokens==sg['max_tokens']==512
    for i in range(n+1):
        img=Image.open(io.BytesIO(base64.b64decode(parts[i]['image_url']['url'].split(',')[1])))
        assert img.tobytes()==content[i]['image'].tobytes()==hf[i]['image'].tobytes()
        assert img.getpixel((0,0))==(45*i,40,0)
        if i==n:
            assert img.size==size and img.tobytes()==Image.open(paths[-1]).tobytes()
        else:
            assert max(img.size)==640 and len(img.getcolors())>1


def test_v6_evidence_is_causal_and_typed():
    req=InferenceRequest(request_id='r',model_version='v',instruction='x',image_uri='memory://x')
    for field in [dict(previous_outcome='success'),dict(observed_target='Save'),dict(previous_outcome='ok'),
                  dict(target={'role':'magic','name':'thing'}),dict(reward=1)]:
        raw=json.dumps(dict(thought='Go.',memory={},type='enter',transition=dict(label(),**field)))
        with pytest.raises(ValueError):
            parse_served_action(raw,tr.ANDROID,req,wm.PATCH,None,evaluation=True)
    with pytest.raises(ValueError):
        parse_policy_output(json.dumps(dict(thought='Go.',memory={},type='home',transition=label())),
                            tr.DESKTOP,memory_profile=wm.PATCH)
    with pytest.raises(ValueError):
        tr.views(None,[{'type':'enter'}],[],None)
    with pytest.raises(ValueError):
        tr.validate_views(tr.ANDROID,'full')
    with pytest.raises(ValueError):
        tr.validate_views(wm.FORMAT,tr.VIEWS)


def test_v7_baseline_is_one_pair_per_platform():
    for platform in ('android','desktop'):
        q=evaluation(platform)
        assert q['output_format'] == platform+'-tool-v7' and q['temperature']==q['seed']==0
        assert q['model_versions']==['qwen3.6-35b-a3b',f'sft-qwen36-v7-{platform}-1230-final-merged']
        if platform=='android':
            assert q['step_budget']=='official' and len(q['tasks'])==116 and q['trials_per_task']==4
            assert q['home_open_app_versions']==q['model_versions']
        else:
            assert q['step_budget']=='fixed' and len(q['tasks'])==347 and q['max_steps']==50
            assert q['trials_per_task']==1 and not q['home_open_app_versions']
