"""Frozen teacher-side controls: unstable evidence veto and one revision, never auto-promote a rejection."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values
from alvarezgui import native_tools as nt, tool_review as review
from alvarezgui.osworld_quality import require
from alvarezgui.osworld_rsi import read, save

if __package__:
    from . import dual_v7_pilot as dual
else:
    import dual_v7_pilot as dual

pilot, b = dual.pilot, dual.b
ROOT = b.VAR / 'v7-full-1230'
GATE = ROOT / 'controls'
CONTROL_PINS = {
    0:'234362b354187597c0ae0d514af2ff88c21f0bb369f8f19d6d8296c436406260',
    3:'5a6168e3f2e44f3237fc2b5f83d0caba51aee4efbaf4c50055455e42502610c6',
    5:'41be46b9fd9c5f55c951455c20e0f3dee72b2c05974da4cf25267bdc1240352a',
}
STABILITY = '''Visible now does NOT mean stable. Check for partial rendering, loading, redraw artifacts,
unpainted tiles, missing elements, stale previews, canvas/thumbnail conflicts and inconsistent geometry.
Do not treat transient blank or checkerboard regions as real background/transparency. Do not infer exact
pixel measurements or permanent absence from incomplete rendering. If in doubt, reject the disputed fact.
Never treat absence of screen change during a wait as proof of failure.'''
CHECK = '''Does the proposed memory describe only stable, directly supported facts AS OF THE CURRENT FRAME?
Compare the main content to the layer preview and earlier frames if available. If there is a possible
rendering conflict or an unverified claim in the proposed memory, use uncertain or unstable, NOT stable.
Return only {"state":"stable|uncertain|unstable","reason":"concrete visual reason"}.'''
REVISE = '''This is the single permitted reconsideration of a declined label. Independently inspect the
original student-visible evidence again. For save tasks look for changes of the modified marker on the
save icon, title and status bar, not just a keypress. Do not assume any prior judgment is correct. If
even one required condition lacks evidence return a rejection. Do not mention the review in the label.'''


def checked(path, expected):
    return json.loads(b.checked(path,expected),object_pairs_hook=b.unique)


def binding():
    base=checked(dual.OUT/'binding.json','bb8d6f8645149c8de6318169fc11daef9d5a5294408fb651134745bc6eab8588')
    require(base['revision']==nt.REVISION and base['teachers']==list(pilot.TEACHERS)
            and base['reviewer']==pilot.REVIEWER and base['pins']==pilot.PINS,'pilot policy changed')
    for module in (dual,pilot,dual.v7):
        path=Path(module.__file__)
        require(base['scripts'][path.name]==b.sha(path.read_bytes()),'changed pilot code')
    return base


def configure():
    old=checked(dual.ROOT/'visual/full-reviewed/binding.json',
                '43a6a5783116cd9b079a0521746555436a5233c6eb22ee86142be2c5b6e7b0cd')
    cfg=dotenv_values(b.VAR/'platform.env')
    url=urlsplit(cfg.get('TEACHER_GATEWAY') or '')
    require(url.hostname==old['gateway_host'] and url.hostname.endswith(('.baidu.com','.baidu-int.com','.internal'))
            and url.scheme in ('http','https') and not url.username and cfg.get('TEACHER_API_KEY'), 'unapproved gateway')
    for key in ('TEACHER_GATEWAY','TEACHER_API_KEY'):
        os.environ[key]=cfg[key]


def ask(models,parts,parser):
    if (ROOT/'STOP').exists():
        raise InterruptedError('stopped')
    return pilot.gateway(models,parts,parser)


def eligible(event):
    # The original reviewers judged the *refusal*. Both must explicitly disagree with it.
    return (event['kind'] in ('verification','recovery') and 'reject' in event['proposal']['value']
            and event['status']=='contradiction' and set(event['checks'])=={'student','history'}
            and all(c['value']['verdict']=='incorrect' for c in event['checks'].values())
            and 'prior' not in event)


def parse_stability(text):
    obj=json.loads(text,object_pairs_hook=b.unique)
    require(isinstance(obj,dict) and set(obj)=={'state','reason'} and obj['state'] in ('stable','uncertain','unstable')
            and isinstance(obj['reason'],str) and 0<len(obj['reason'].strip())<=1000,'bad stability result')
    return obj


def request(prefix,folder,stage,view,kind,instructions,proposal,parser,models,send):
    data=dual.evidence(prefix,view,kind)
    if proposal is not None:
        data['proposal']=proposal
    else:
        data.pop('patch_to_check',None)
        data.pop('observation_to_check',None)
    prompt='\n'.join((dual.COMMON,dual.VIEWS[view],STABILITY,instructions))
    key=review.digest([nt.REVISION,stage,view,prompt,data,[prefix[i]['image_sha256'] for i in data['frame_steps']]])
    model,value=pilot.cached(folder/(stage+'.json'),key,models,lambda:dual.payload(prefix,view,data,prompt),parser,send)
    return dict(model=model,value=value,key=key)


def stability(prefix,proposal,folder,send):
    # Source view cannot see a later frame, a proposed action, or the end of the task.
    return request(prefix,folder,'stability','source','memory',CHECK,proposal,parse_stability,(pilot.REVIEWER,),send)


def revise(prefix,event,folder,send):
    require(eligible(event) and event['step']==prefix[-1]['step_id'],'ineligible or already revised')
    target=nt.target(prefix[-1]); kind=event['kind']
    require(review.required_field(target)==kind,'wrong decision type')
    proposal=request(prefix,folder,'revision','student',kind,REVISE+'\n'+dual.LABEL,None,
                     lambda text:pilot.parse(text,target),pilot.TEACHERS,send)
    checks={}
    if 'reject' not in proposal['value']:
        for view in ('history','student'):
            indices=dual.frames(prefix,view)
            checks[view]=request(prefix,folder,'revision-'+view,view,kind,dual.AUDIT,proposal['value'],
                                 lambda text:dual.parse(text,kind,target,indices,True),(pilot.REVIEWER,),send)
    passed=len(checks)==2 and all(c['value']['verdict']=='supported' for c in checks.values())
    return dict(step=event['step'],kind=kind,status='supported' if passed else 'revision_held',
                proposal=proposal,checks=checks,prior=review.digest(event))


def controls():
    plan=binding()
    groups=dual.plan()['desktop']
    pinned={i:checked(dual.OUT/'desktop'/str(i)/'result.json',pin) for i,pin in CONTROL_PINS.items()}
    for i,record in pinned.items():
        require(record['episode']==groups[i][0]['episode_id']==plan['selection']['desktop'][i]
                and not record['passed'],'wrong control episode')
    require(not eligible(pinned[0]['events'][-1]) and not eligible(pinned[3]['events'][-1])
            and eligible(pinned[5]['events'][-1]),'control eligibility drift')
    return groups,pinned


def binding_record():
    return dict(script=b.sha(Path(__file__).read_bytes()),pins={str(i):p for i,p in CONTROL_PINS.items()},
                models=list(pilot.TEACHERS),reviewer=pilot.REVIEWER,revision=nt.REVISION)


def validate_gate(result):
    require(result['binding']==binding_record() and result['blocked_archive'] is True
            and result['birch']['value']['state'] in ('unstable','uncertain')
            and result['impress']['status']=='supported' and 'reject' not in result['impress']['proposal']['value']
            and set(result['impress']['checks'])=={'history','student'}
            and all(c['value']['verdict']=='supported' for c in result['impress']['checks'].values()),
            'quality controls not passed; no batch allowed')


def run(online):
    os.umask(0o077)
    GATE.mkdir(parents=True,mode=0o700,exist_ok=True)
    with (GATE/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        groups,pinned=controls()
        plan=GATE/'binding.json'
        if plan.exists():
            require(read(plan)==binding_record(),'changed control plan')
        else:
            require(set(GATE.iterdir())=={GATE/'lock'},'unbound controls')
            save(plan,binding_record())
        if online:
            configure()
        def cached_only(*args):
            raise ValueError('control not cached')
        send=ask if online else cached_only
        memory=pinned[3]['events'][0]
        require(memory['kind']=='memory' and memory['step']==1,'wrong memory control')
        birch=stability(groups[3][:2],memory['proposal']['value'],GATE/'birch',send)
        impress=revise(groups[5],pinned[5]['events'][-1],GATE/'impress',send)
        result=dict(binding=binding_record(),blocked_archive=True,birch=birch,impress=impress)
        path=GATE/'result.json'
        if path.exists():
            require(read(path)==result,'changed control result')
        else:
            save(path,result)
        print('Birch',birch['value']['state'],'Impress',impress['status'],'Chrome held')
        validate_gate(result)
        return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--teacher',action='store_true')
    run(parser.parse_args().teacher)
