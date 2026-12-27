"""Bounded, resumable OSWorld teacher collection and offline review-verified SFT export."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
from pathlib import Path
import queue
import shutil
import tempfile
import time
import uuid

from alvarezgui.config import Settings
from alvarezgui.db import connect
from alvarezgui.policy_output import policy_instruction
from alvarezgui.policy_training import validate_rows
from alvarezgui.rsi_review import episode_evidence
from alvarezgui.node_agent import osworld_tasks as ow

if __package__:
    from . import osworld_teacher as ot
else:
    import osworld_teacher as ot

VERSION = 'osworld-teacher-clean-v1'
SEEDS = (0, 1, 2, 3, 4, 5)
HOLDOUT = 7
MAX_PER_SKILL = 2


def tasks():
    # Interleave domains instead of consuming the budget on the first few apps.
    for index in range(max(map(len, ot.SKILLS.values()))):
        for domain, skills in ot.SKILLS.items():
            if index < len(skills):
                yield domain, skills[index]


def plan(config):
    official = set(ow.no_drive_tasks()) | ow.DRIVE_TASKS
    if len(official) != 368:
        raise ValueError('unexpected evaluation catalog')
    reserved = {ow.instruction(*item.split('/'), directory=config.tasks_dir).strip().casefold() for item in official}
    cases = [ot.Case(d, k, seed) for d, k in tasks() for seed in (*SEEDS, HOLDOUT)]
    goals = {c.goal.strip().casefold() for c in cases}
    if len(goals) != len(cases) or goals & reserved:
        raise ValueError('duplicate or evaluation prompt')
    return dict(version=VERSION, primary=ot.PRIMARY, fallback=ot.BACKUP, reviewer=ot.REVIEWER,
                action_prompt=ot.digest(ot.TEACH), review_prompt=ot.digest(ot.REVIEW),
                output_format=ot.FMT, holdout_seed=HOLDOUT, train_seeds=list(SEEDS), quota=MAX_PER_SKILL,
                eval_count=len(official), eval_digest=ot.digest(sorted(official)),
                cases=[dict(domain=c.domain, skill=c.skill, seed=c.seed, goal=c.goal, limit=c.limit) for c in cases],
                sources={f.name:ot.sha(f.read_bytes()) for f in [Path(ot.__file__), Path(ot.__file__).with_name('osworld_teacher_tasks.py')]})


def verify(root, folder, case, tok):
    meta = ot.read(folder/'case.json')
    if (meta['domain'], meta['skill'], meta['seed'], meta['goal'], meta['budget']) != (
            case.domain, case.skill, case.seed, case.goal, case.limit):
        raise ValueError('case binding')
    cleanup = ot.read(folder/'cleanup.json')
    if cleanup['sid'] != meta['sid'] or not cleanup['removed']:
        raise ValueError('cleanup missing')
    rows = ot.validate(case, folder, tok)
    review = ot.read(folder/'review.json')
    verdict = ot.parse_verdict(ot.compact({'steps':review['steps']}), list(range(len(rows))))
    if (review['reviewer'] != ot.REVIEWER or review['prompt_sha256'] != ot.digest(ot.REVIEW)
            or not all(x['label'] in ot.ACCEPT for x in verdict['steps'])
            or episode_evidence(root, rows, review['evidence']) != ot.evidence_map(verdict['steps'])
            or rows[0]['teacher'] != meta['model']):
        raise ValueError('incomplete visual audit')
    return rows, review


def state(root):
    events = [ot.read(f) for f in sorted((root/'recording').glob('attempt-*/event.json'))]
    accepted = [e for e in events if e['status']=='accepted']
    return events, accepted


def progress(root):
    events, accepted = state(root)
    counts = Counter(e['name'] for e in accepted)
    report = dict(target=len(list(tasks()))*MAX_PER_SKILL, attempts=len(events), accepted=len(accepted),
                  skills=len(counts), domains=dict(Counter(e['domain'] for e in accepted)),
                  complete_skills=sum(n==MAX_PER_SKILL for n in counts.values()),
                  rows=sum(x['steps'] for x in accepted), results=dict(Counter(x['status'] for x in events)),
                  reasons=dict(Counter(x.get('reason','') for x in events if x['status']!='accepted')),
                  missing=[f'{d}-{k}' for d,k in tasks() if not counts[f'{d}-{k}']], updated=time.time())
    ot.save(root/'progress.json', report)
    return report


def choose(events, d, k):
    past = [x for x in events if x['domain']==d and x['skill']==k]
    succeeded = {x['seed'] for x in past if x['status']=='accepted'}
    if len(succeeded) >= MAX_PER_SKILL:
        return None
    for seed in SEEDS:
        if seed in succeeded:
            continue
        errors = [x for x in past if x['seed']==seed]
        if len(errors) < 2:
            return ot.Case(d,k,seed), ot.PRIMARY if not errors else ot.BACKUP
    return None


def allowed():
    if os.getloadavg()[0] > 78:
        return False
    cfg = Settings(_env_file=('.env','var/platform.env'))
    if cfg.postgres_host != '10.41.51.215':
        raise RuntimeError('unexpected DB')
    with connect(cfg) as db:
        db.read_only=True
        return not db.execute("SELECT 1 FROM tasks WHERE status IN ('QUEUED','ALLOCATING','RUNNING_ENV','WAITING_MODEL') LIMIT 1").fetchone()


def attempt(root, config, tok, case, model, slots):
    slot = slots.get()
    try:
        if (root/'STOP').exists() or not allowed():
            return None
        folder = root/'recording'/('attempt-'+uuid.uuid4().hex)
        obj = dict(domain=case.domain, skill=case.skill, seed=case.seed, name=case.name, model=model,
                   folder=folder.name, started=time.time())
        try:
            result = ot.record(root,case,folder,slot,config,tok,model)
            rows, review = verify(root,folder,case,tok)
            if len(rows)!=result['steps'] or review['evidence']!=result['evidence']:
                raise ValueError('stale verdict')
            obj.update(result, status='accepted')
        except ot.Rejected as exc:
            obj.update(status='rejected',reason=str(exc)[:160])
        except ot.Unavailable as exc:
            obj.update(status='unavailable',reason=str(exc)[:100])
        except Exception as exc:
            import traceback
            trace=traceback.extract_tb(exc.__traceback__)[-1]
            obj.update(status='error',reason=f'{type(exc).__name__}:{Path(trace.filename).name}:{trace.lineno}')
        obj['ended']=time.time()
        ot.save(folder/'event.json',obj)
        print(case.name,case.seed,model,obj['status'],obj.get('reason',obj.get('steps')),flush=True)
        return obj
    finally:
        slots.put(slot)


def collect(root,config,tok,jobs):
    if __package__:
        from .bench_osworld import preflight
    else:
        from bench_osworld import preflight
    preflight(9520,jobs,config.memory)
    slots=queue.Queue()
    for i in range(jobs):slots.put(i)
    with ThreadPoolExecutor(jobs) as pool:
        while not (root/'STOP').exists():
            events, accepted = state(root)
            counts=Counter(x['name'] for x in accepted)
            choices=[v for d,k in tasks() if (v:=choose(events,d,k)) is not None]
            if not choices:break
            if not allowed():
                time.sleep(30);continue
            # Breadth first: at most one attempt per skill per pass, rare domains first.
            choices.sort(key=lambda v:counts[v[0].name])
            futures=[pool.submit(attempt,root,config,tok,c,m,slots) for c,m in choices]
            for future in as_completed(futures):
                future.result();progress(root)
    return progress(root)


def export(root, dest, config, tok):
    if dest.exists() or ot.read(root/'plan.json')!=plan(config):
        raise ValueError('new destination and matching plan required')
    _, accepted=state(root)
    if not accepted:raise ValueError('no reviewed examples')
    seen=set();seeds=defaultdict(set);rows=[];episodes=[];steps=[];evidence={};samples=[]
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        out=Path(tmp)/dest.name;images=out/'images';images.mkdir(parents=True)
        for event in sorted(accepted,key=lambda e:(e['name'],e['seed'])):
            case=ot.Case(event['domain'],event['skill'],event['seed'])
            if (case.domain,case.skill) not in set(tasks()) or case.seed not in SEEDS or case.seed in seeds[case.name]:
                raise ValueError('unplanned or duplicate task')
            folder=root/'recording'/event['folder']
            if folder.resolve().parent!=(root/'recording').resolve():raise ValueError('invalid attempt')
            seq, audit=verify(root,folder,case,tok)
            signature=ot.digest([[r['instruction'],r['input_sha256'],r['action']] for r in seq])
            if signature!=event['fingerprint'] or signature in seen or audit['evidence']!=event['evidence']:
                raise ValueError('duplicate or altered trajectory')
            seen.add(signature);seeds[case.name].add(case.seed)
            if len(seeds[case.name])>MAX_PER_SKILL:raise ValueError('quota')
            eid=f'owtrain:{case.name}:{case.seed}'
            episodes.append(dict(episode_id=eid, domain=case.domain, skill=case.skill, seed=case.seed, goal=case.goal,
                                 fingerprint=signature, steps=len(seq), teacher=event['teacher'], budget=case.limit,
                                 initial=ot.read(folder/'initial.json'), final=ot.read(folder/'terminal.json'),
                                 evidence=audit['evidence'], recording=folder.name))
            evidence[eid]=dict(audit=audit,source=ot.read(root/'visual-review'/f"evidence-{audit['evidence']}.json"))
            history=[]
            for i,r in enumerate(seq):
                name=r['input_sha256']+'.png';file=images/name
                if not file.exists():shutil.copyfile(r['image'],file)
                target={'thought':r['thought'],**r['action']}
                rid=f'{eid}:{i}'
                row=dict(id=rid,episode_id=eid,group_id=case.name,step_id=i,task_type='osworld',
                         runtime_backend='osworld',app_image=f'osworld_train:{case.domain}/{case.skill}/{case.seed}',
                         screen='1920x1080',source='visual-desktop-teacher',image=str(dest.resolve()/'images'/name),
                         image_sha256=r['input_sha256'],instruction=case.goal,history=history,history_steps=16,
                         output_format=ot.FMT,thought=r['thought'],done=r['done'],reward=r['reward'],
                         conversations=[dict(role='user',content=policy_instruction(case.goal,ot.FMT,history)),
                                        dict(role='assistant',content=ot.compact(target))])
                executed = r['execution_sha256']+'.png'
                if executed != name and not (images/executed).exists():
                    shutil.copyfile(folder/f'{i:03d}-execution.png', images/executed)
                rows.append(row)
                steps.append({**r,'image':'images/'+name,'episode_id':eid,'id':rid,'execution_image':'images/'+executed})
                samples.append(dict(sample_id=rid,step_uid=rid,role='new_demo',weight=1,review=audit['steps'][i]['label']))
                history=(history+[target])[-16:]
        validate_rows(rows,ot.FMT,'sft')
        for name,items in [('episodes',episodes),('steps',steps),('train',rows),('sampling',samples)]:
            (out/(name+'.jsonl')).write_text(''.join(ot.compact(x)+'\n' for x in items))
        ot.save(out/'evidence.json',evidence)
        hold=[x for x in read_plan(root) if x['seed']==HOLDOUT]
        (out/'holdout.jsonl').write_text(''.join(ot.compact(x)+'\n' for x in hold))
        qc=dict(reviewer=ot.REVIEWER,review_prompt=ot.digest(ot.REVIEW),labels=dict(Counter(x['review'] for x in samples)),
                task_variants={k:sorted(v) for k,v in seeds.items()},holdout_type='reserved task specifications only',
                complete=len(seeds)==50 and len(episodes)==100,derived_pilot_rows=0,official_test_rows=0,
                grading='original task state checks with upstream exact_match',memory='teacher context and review evidence only')
        qc.update(dataset_version=dest.name, policy_version='desktop-visual-v1', rows=len(rows),
                  base=dict(dataset_version=None, rows=0), replay_rows=0, episodes=len(episodes),
                  added=[dict(episode_id=x['episode_id'], rows=x['steps'], teacher=x['teacher'],
                              gate1='keep',gate2='keep',round='desktop-v1') for x in episodes],
                  visual_review=dict(teacher=ot.REVIEWER,episodes={e['episode_id']:e['evidence'] for e in episodes}),
                  dropped=[dict(episode_id=e['folder'],reason=e['reason']) for e in state(root)[0]
                           if e['status']!='accepted'])
        ot.save(out/'qc.json',qc)
        shutil.copyfile(root/'plan.json',out/'plan.json')
        (out/'corrections.jsonl').touch()
        report=dict(dataset_version=dest.name,schema_version='desktop-sft-v1',output_format=ot.FMT,
                    sample_count=len(rows),episodes=len(episodes),skills=len(seeds),domains=dict(Counter(x['domain'] for x in episodes)),
                    sha256={f.name:ot.sha(f.read_bytes()) for f in out.iterdir() if f.is_file()})
        ot.save(out/'manifest.json',report);out.rename(dest)
    return report


def read_plan(root):
    return ot.read(root/'plan.json')['cases']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('--jobs',type=int,choices=range(1,9),default=6)
    parser.add_argument('--export',type=Path)
    args=parser.parse_args();os.umask(0o077)
    root=args.work.resolve();root.mkdir(parents=True,exist_ok=True)
    if args.export:
        config = Settings(_env_file=('.env','var/osworld.env'))
        from types import SimpleNamespace
        print(export(root,args.export,SimpleNamespace(tasks_dir=config.osworld_tasks_dir),
                     ot.Tokenizer.from_file(str(ot.TOK))))
        return
    config,tok=ot.setup();approved=plan(config)
    with (root/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (root/'plan.json').exists():
            if ot.read(root/'plan.json')!=approved:raise ValueError('changed plan, refusing resume')
        else:ot.save(root/'plan.json',approved)
        progress(root)
        report=collect(root,config,tok,args.jobs);print(report,flush=True)
        if report['accepted'] and not (root/'STOP').exists():
            dest=root/'candidate'/VERSION
            if not dest.exists():print(export(root,dest,config,tok),flush=True)


if __name__=='__main__':main()
