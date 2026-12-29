"""Frozen Android/desktop V7 annotation only. Default: offline preflight, never publish or train."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
from pathlib import Path
import threading
import time

from alvarezgui import native_tools as nt, tool_review as review, working_memory as wm
from alvarezgui.osworld_quality import require
from alvarezgui.osworld_rsi import read, save
from alvarezgui.policy_output import policy_instruction
from alvarezgui.policy_training import validate_rows, check_memory_target

if __package__:
    from . import v7_quality_gate as gate
else:
    import v7_quality_gate as gate

b, pilot, dual, ROOT = gate.b, gate.pilot, gate.dual, gate.ROOT
OUT = ROOT/'batch'
EXCLUDED = frozenset(('owtrain:chrome-archive:0', 'owtrain:gimp-vertical:1', 'owtrain:libreoffice_impress-retitle:5'))
LIMITS = {'android':(436,5422), 'desktop':(360,3213)}
LEGACY = {'android':'df50a7b1f9b2369296b05e25b7d4d62b1f7912d9cc6cf02e7d77070f6d783c4b',
          'desktop':'a6bd63c78c7c303ce19ee7972a70ae21f194bcb99674ba9bdfd8100c825dbb01'}
PREVIEWS = {'android':'196b16de55543b20c76c5883cc19ee6ad9ceab07dfcb4a7c5c07851b9927d5aa',
            'desktop':'67bf1854f8718a9016b7bb2d34a3189f2b9cbef8ec8fc0a2912b87a18da0c1d8'}
INITIAL = {'android':'7096c31ca71ffaed0996be30d3c06c2f5fd91623635a7e2c6650aee7e3b83364',
           'desktop':'e5afa1d52f782d6286b28c426c0e000ac6bdbb628bf08a8a0b623db87b183009'}
BATCH = 24
LOCKS = [threading.Lock() for _ in range(128)]
VISUAL = b.PROMPT + '\n' + gate.STABILITY + '''\nUse normalized coordinates with supplied pixel equivalents.
After wait use unknown if indeterminate, pending only for visible ongoing progress; no_effect requires
positive failure evidence. A change of approach alone does not establish failure.'''
AUDIT = b.AUDIT + '\n' + gate.STABILITY + '''\nAlso verify that the proposed memory patch does not record
unresolved redraws, plans or unsupported claims as confirmed facts. Null means deletion. Do not use the
patch as proof. A transient blank area or stale thumbnail cannot justify a permanent fact. A wait alone
with no visible response is not a failed interaction. Use only the supplied pre-action evidence.'''
INFEASIBLE = '''For infeasible require direct visible evidence of impossibility, not delay, uncertainty or
an unsuccessful attempt. Return {"blocked_by":"specific visible obstacle"} or {"reject":"evidence gap"}.'''


def authorized_scope():
    # This authorization is narrower than the original gate: the three controls NEVER enter the queue.
    result = gate.checked(gate.GATE/'result.json','fbb6233727057800e5609c44d26ccdd0e09e3896d9e3513954b7a82edeb10812')
    require(result['binding']==gate.binding_record() and result['blocked_archive'] is True
            and result['birch']['value']['state']=='unstable' and result['impress']['status']=='revision_held',
            'expected isolated controls')
    selection = gate.binding()['selection']['desktop']
    require({selection[i] for i in gate.CONTROL_PINS}==EXCLUDED,'wrong exclusions')


def scope(name, eps):
    excluded = EXCLUDED if name=='desktop' else set()
    ids = [ep[0].episode for ep in eps]
    require(len(set(ids))==len(ids) and excluded<=set(ids),'duplicate or missing control')
    kept = [ep for ep in eps if ep[0].episode not in excluded]
    require((len(kept),sum(s.row is not None for ep in kept for s in ep))==LIMITS[name], 'source count drift')
    return kept


def legacy(name):
    paths = list((dual.ROOT/'visual'/('host-v2-'+name)/'annotations').glob('*.json'))
    require(review.digest({f.stem:b.sha(f.read_bytes()) for f in paths})==LEGACY[name],'legacy cache changed')
    records={}
    for path in paths:
        entry=read(path)
        key=path.stem
        audit=entry['review']
        require(entry['request']==key and entry['model'] in pilot.TEACHERS
                and entry['checksum']==review.digest([key,entry['model'],entry['value'],audit])
                and audit['model']==pilot.REVIEWER and audit['prompt']==review.digest(b.AUDIT)
                and type(audit['keep']) is bool,'invalid historical verdict')
        records[key]=entry
    return records


def old_key(data, hashes):
    return review.digest(dict(prompt=b.PROMPT,audit=b.AUDIT,context=data,images=hashes,teachers=list(pilot.TEACHERS)))


def annotation(key, model, value, audit_prompt, keep):
    audit=dict(model=pilot.REVIEWER,prompt=audit_prompt,keep=keep)
    return dict(request=key,model=model,value=value,review=audit,checksum=review.digest([key,model,value,audit]))


def visual(prefix, previous, row, old, folder, send):
    action={k:v for k,v in nt.target(row).items() if k!='memory'}
    first=not previous or previous[-1]['type']=='open_app'
    ctx=dict(current=action,previous=previous[-b.tr.FRAMES:],unknown_previous=first)
    hashes=[*row['history_image_sha256'],row['image_sha256']]
    prior=old.get(old_key(ctx,hashes))
    if prior is not None:
        return prior
    data=dict(ctx,frame_steps=list(range(len(prefix)-len(hashes),len(prefix))),current_step=row['step_id'])
    patch=nt.target(row)['memory']
    key=review.digest([VISUAL,AUDIT,data,hashes,patch,pilot.TEACHERS,pilot.REVIEWER])
    cache=folder/key
    def label(raw):
        value=b.tr.validate(json.loads(raw,object_pairs_hook=b.unique),first=first)
        require(all(x.isascii() for x in (value['app'],value['target']['name'],value['expected_effect'],value['observed_target'])),
                'expected English labels')
        return value
    def verdict(raw):
        obj=json.loads(raw,object_pairs_hook=b.unique)
        require(isinstance(obj,dict) and set(obj)=={'keep'} and type(obj['keep']) is bool,'invalid visual audit')
        return obj
    with LOCKS[int(key[:4],16)%len(LOCKS)]:
        model,value=pilot.cached(cache/'proposal.json',key,pilot.TEACHERS,
            lambda:dual.payload(prefix,'student',data,VISUAL),label,send)
        audit_data=dict(data,proposal=value,memory_patch=patch)
        _,decision=pilot.cached(cache/'audit.json',review.digest([key,model,value]),(pilot.REVIEWER,),
            lambda:dual.payload(prefix,'history',audit_data,AUDIT),verdict,send)
    return annotation(key,model,value,review.digest(AUDIT),decision['keep'])


def decide(prefix, kind, folder, send):
    target=nt.target(prefix[-1])
    instruction=INFEASIBLE if target['type']=='infeasible' else dual.LABEL
    proposal=gate.request(prefix,folder,'proposal','student',kind,instruction,None,
                          lambda text:pilot.parse(text,target),pilot.TEACHERS,send)
    checks={}
    for view in ('student','history'):
        indices=dual.frames(prefix,view)
        prompt=dual.AUDIT+'\nThe proposed patch, observation and label are not evidence. '
        if 'reject' in proposal['value']:
            prompt+='Judge the REFUSAL: supported if justified; incorrect ONLY if all requirements are visibly met.'
        if target['type']=='infeasible':
            prompt+=' Infeasible requires a visible impossibility, not an unsuccessful attempt.'
        checks[view]=gate.request(prefix,folder,'audit-'+view,view,kind,prompt,proposal['value'],
                                lambda text:dual.parse(text,kind,target,indices,True),(pilot.REVIEWER,),send)
    verdicts=[x['value']['verdict'] for x in checks.values()]
    if 'reject' in proposal['value']:
        status='contradiction' if verdicts==['incorrect','incorrect'] else 'declined'
    elif verdicts==['supported','supported']:
        status='supported'
    elif verdicts==['missing','supported']:
        status='memory_gap'
    elif 'incorrect' in verdicts:
        status='action_review'
    else:
        status='evidence_gap'
    record=dict(step=prefix[-1]['step_id'],kind=kind,status=status,proposal=proposal,checks=checks)
    save(folder/'initial.json',record)
    if gate.eligible(record) and target['type']!='infeasible':
        record=gate.revise(prefix,record,folder,send)
        save(folder/'reconsideration.json',record)
    return record


def hidden(step,fmt):
    # Context-only frames must occupy their real step indices for evidence selection. Never supervise them.
    return dict(episode_id=step.episode,step_id=step.index,source='history-only',output_format=fmt,
                image=str(step.image),image_sha256=step.checksum,
                conversations=[dict(content=b.compact(dict(step.action,memory=step.patch)))])


def process(ep,name,old,initial,tok,folder,send):
    fmt=nt.ANDROID if name=='android' else nt.DESKTOP
    eid=ep[0].episode
    require(eid not in EXCLUDED,'isolated episode')
    by_step={row['step_id']:row for row in b.convert(ep,nt.VIEWS_FORMAT[fmt],tok)}
    prefix,history,rows,labels=[],[],[],{}
    for step in ep:
        if (ROOT/'STOP').exists():
            raise InterruptedError
        i=step.index
        if step.row is None:
            prefix.append(hidden(step,nt.VIEWS_FORMAT[fmt]))
            history=(history+[step.action])[-wm.WINDOW:]
            continue
        source=by_step[i]
        action=dict(step.action,memory=step.patch)
        row=dict(source,history=history,conversations=[dict(content=b.compact(action))])
        prefix.append(row)
        entry=visual(prefix,history,row,old,OUT/name/'visual',send)
        if not entry['review']['keep']:
            return dict(status='visual_rejected',step=i,request=entry['request']),[]
        fields=b.tr.validate(entry['value'],first=not i or history[-1]['type']=='open_app')
        target=dict(thought=action['thought'],memory=step.patch,**{k:v for k,v in step.action.items() if k!='thought'},
                    transition=fields)
        prompt=policy_instruction(row['instruction'],row['output_format'],history,memory=row['memory'],
                                 memory_profile=wm.PATCH,allow_open_app=row.get('allow_open_app',False))
        row['conversations']=[dict(role='user',content=prompt),dict(role='assistant',content=b.compact(target))]
        row['transition_annotation']=dict(source='teacher',**{k:v for k,v in entry.items() if k!='value'})
        if history and history[-1]['type']=='wait':
            event=dual.adjudicate(prefix,'wait',folder/f'{i}-wait',send)
            if event['status']!='supported':
                return dict(status='wait_'+event['status'],step=i),[]
            if event['proposal']['value']['outcome']!=fields['previous_outcome']:
                # A changed observation invalidates later bindings. Isolate instead of rewriting a reviewed trajectory.
                return dict(status='wait_conflict',step=i),[]
        field=review.required_field(target)
        if field:
            synthetic = i>0 and ep[i-1].row is not None and ep[i-1].row.get('source')=='derived-open-app'
            new,t=dual.v7.prepare(row,fmt,synthetic)
            key=review.evidence_key(new,t)
            if key in initial:
                # Reuse the proposal. Pilot 1's full-size recent frames were neither the
                # marked student view nor the source-aware historical view of pilot 2.
                label=initial[key]
                review.validate_annotation(label,key,field,label['value'])
                checks={}
                for view in ('student','history'):
                    indices=dual.frames(prefix,view)
                    checks[view]=gate.request(prefix,folder/f'{i}-{field}','prior-'+view,view,field,dual.AUDIT,label['value'],
                        lambda text:dual.parse(text,field,t,indices,True),(pilot.REVIEWER,),send)
                if any(c['value']['verdict']!='supported' for c in checks.values()):
                    return dict(status='prior_review_gap',step=i),[]
                label={**label,'dual_checks':checks}
            else:
                event=decide(prefix,field,folder/f'{i}-{field}',send)
                if event['status']!='supported':
                    return dict(status=event['status'],step=i),[]
                model,value=event['proposal']['model'],event['proposal']['value']
                audit=dict(model=pilot.REVIEWER,prompt=review.digest(event['checks']),keep=True)
                label=dict(request=key,model=model,field=field,value=value,review=audit,
                           checksum=review.digest([key,model,field,value,audit]))
            labels[key]=label
        rows.append(row)
        history=(history+[dict(step.action,transition=fields)])[-wm.WINDOW:]
    validate_rows(rows,nt.VIEWS_FORMAT[fmt],'sft')
    b.tr.require_reviewed(rows)
    projected,pending=dual.v7.project(rows,fmt,tok,labels)
    require(not pending and len(projected)==len(by_step),'incomplete projection')
    verify(projected,fmt,tok)
    return dict(status='reviewed'),projected


def verify(rows,fmt,tok):
    validate_rows(rows,fmt,'sft')
    review.require_reviewed(rows)
    b.tr.verify_hashes(rows)
    for row in rows:
        check_memory_target(row,tok)


def prepare(tok):
    authorized_scope()
    old,initial,prior={}, {}, {}
    groups={}
    for name in LIMITS:
        old[name]=legacy(name)
        first=gate.checked(dual.ROOT/'decisions'/name/'accepted.json',INITIAL[name])
        initial[name]={item['request']:item for item in first}
        groups[name]=scope(name,pilot.visual.load(name))
        # Re-validate the entire local source, including history-only images, before the first request.
        fmt=nt.ANDROID if name=='android' else nt.DESKTOP
        for ep in groups[name]:
            b.convert(ep,nt.VIEWS_FORMAT[fmt],tok)
        source_ids={ep[0].episode for ep in groups[name]}
        previous=defaultdict(list)
        for row in gate.checked(dual.OUT/name/'preview.json',PREVIEWS[name]):
            require(row.pop('pending_decisions',None) is True and row['episode_id'] in source_ids,'bad prior row')
            previous[row['episode_id']].append(row)
        for eid,rows in previous.items():
            verify(rows,fmt,tok)
            prior[name,eid]=rows
    require(len(prior)==17,'pilot reuse mismatch')
    return groups,old,initial,prior


def jobs(groups):
    return [(name,i,eps[i]) for i in range(max(map(len,groups.values())))
            for name,eps in groups.items() if i<len(eps)]


def run(online):
    OUT.mkdir(parents=True,mode=0o700,exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        tok=b.Tokenizer.from_file(str(b.TOKENIZER))
        groups,old,initial,prior=prepare(tok)
        queue=jobs(groups)
        plan=dict(excluded=sorted(EXCLUDED),revision=nt.REVISION,limits={k:list(v) for k,v in LIMITS.items()},
                  models=list(pilot.TEACHERS),reviewer=pilot.REVIEWER,source_cache=LEGACY,prior=PREVIEWS,
                  episodes={n:[ep[0].episode for ep in eps] for n,eps in groups.items()},
                  sources={Path(path).name:b.sha(Path(path).read_bytes()) for path in
                           (__file__,gate.__file__,dual.__file__,dual.v7.__file__,pilot.__file__,b.__file__,
                            b.tr.__file__,wm.__file__,nt.__file__,review.__file__)})
        bind=OUT/'binding.json'
        if bind.exists():
            require(read(bind)==plan,'changed batch plan')
        else:
            require(set(OUT.iterdir())=={OUT/'lock'},'unbound batch directory')
            save(bind,plan)
        print('verified',LIMITS,'reusing',len(prior),'excluded',plan['excluded'],flush=True)
        if not online:
            return
        gate.configure()
        results={}
        def report(state):
            stats={}
            for name,eps in groups.items():
                done=[r for (p,_),r in results.items() if p==name]
                stats[name]=dict(total=len(eps),processed=len(done),outcomes=Counter(r['status'] for r in done),
                                 verified_rows=sum(r['rows'] for r in done))
            save(OUT/'progress.json',dict(stage=state,updated=time.time(),platforms=stats,excluded=plan['excluded']))
        def work(name,i,ep):
            eid=ep[0].episode
            require(eid not in EXCLUDED and plan['episodes'][name][i]==eid,'unapproved request')
            folder=OUT/name/'episodes'/str(i)
            path=folder/'result.json'
            if path.exists():
                record=read(path)
                require(record['episode']==eid and record['checksum']==review.digest(record['result']),'changed episode result')
                result=record['result']
                if result['rows']:
                    b.checked(folder/'preview.json',result['preview_sha256'])
                return result
            try:
                if (name,eid) in prior:
                    result,rows=dict(status='pilot_reused'),prior[name,eid]
                else:
                    result,rows=process(ep,name,old[name],initial[name],tok,folder,gate.ask)
            except (InterruptedError,ConnectionError):
                return dict(status='unavailable',rows=0)
            except ValueError as exc:
                if 'exceeds' not in str(exc):
                    raise
                result,rows=dict(status='budget_exceeded'),[]
            result['rows']=len(rows)
            if rows:
                save(folder/'preview.json',[dict(r,pending_decisions=True) for r in rows])
                result['preview_sha256']=b.sha((folder/'preview.json').read_bytes())
            save(path,dict(episode=eid,result=result,checksum=review.digest(result)))
            return result
        report('running')
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                for start in range(0,len(queue),BATCH):
                    if (ROOT/'STOP').exists():
                        break
                    tasks={pool.submit(work,*job):job[:2] for job in queue[start:start+BATCH]}
                    for future in as_completed(tasks):
                        results[tasks[future]]=future.result()
                        report('running')
                    if sum(results[key]['status']=='unavailable' for key in tasks.values())>=4:
                        break
        except BaseException:
            report('failed')
            raise
        complete=len(results)==len(queue) and all(r['status']!='unavailable' for r in results.values())
        report('review_finished' if complete else 'paused')
        print(read(OUT/'progress.json'),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--teacher',action='store_true',help='process the pinned 436 + 360, no publication')
    os.umask(0o077)
    run(parser.parse_args().teacher)
