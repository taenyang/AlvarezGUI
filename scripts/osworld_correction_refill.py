"""Fill the correction quota from untouched V5 training variants, never from the evaluation or holdouts."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
import fcntl
import json
import os
from pathlib import Path
import uuid

if __package__:
    from . import osworld_correction50 as first
else:
    import osworld_correction50 as first

student, ot, require, v5 = first.student, first.ot, first.require, first.v5
pipeline = student.pipeline
WAVES = ('calc', 'impress', 'file_menu', 'multi_apps', 'verification')
EXCLUDE = {'reopen-copy', 'type-pair'}  # prior setup/serialization problems; never reinterpret failed examples
RETRY = ('\nReturn exactly one JSON object with no markdown, comments or surrounding prose. '
         'Allowed shapes: {"decision":"accept"}, {"decision":"uncertain"}, or '
         '{"decision":"correct","error_type":"wrong_target","evidence":"visible contradiction"}. '
         'Use a listed error type. Do not change your decision merely because of a formatting retry.')


def decide(model, case, png, history, proposal):
    import teacher_bench
    prompt = first.JUDGE + '\n' + ot.compact(dict(task=case.goal, previous=history[-16:],
                                                  remaining=case.limit-len(history), proposed=proposal))
    for i in range(3):
        try:
            raw, _ = teacher_bench.ask(model, prompt if not i else prompt+RETRY, png)
        except (RuntimeError, KeyError, TypeError, IndexError) as exc:
            raise ot.Unavailable('teacher gateway') from exc
        try:
            vote = json.loads(raw, object_pairs_hook=ot.unique_keys)
            student.check_vote(vote)
            return vote
        except (ValueError, TypeError):
            continue
    raise ot.Rejected('invalid intervention verdict')


def unused(data, state):
    root = v5.work(data)
    require(state.get('bundle') and state.get('manifests', {}).get(v5.VERSION), 'missing V5 candidate')
    bundle = root/'candidates'/state['bundle']/v5.VERSION
    require(ot.sha((bundle/'manifest.json').read_bytes()) == state['manifests'][v5.VERSION], 'changed parent')
    data_blob = (bundle/'train.jsonl').read_bytes()
    require(ot.sha(data_blob) == ot.read(bundle/'manifest.json')['sha256']['train.jsonl'], 'changed training set')
    reserved = {r['instruction'].strip().casefold() for r in map(json.loads, data_blob.splitlines())}
    for path in (root/'adaptive').glob('*/skills.json'):
        for group in ot.read(path)['skills']:
            reserved.update(x['goal'].strip().casefold() for x in group['cases'])
    choices, sources = {}, {}
    for name in WAVES:
        tasks = pipeline.wave.catalog(name)
        paths = v5.folders(data,name)
        used = set()
        codes = []
        for folder in paths:
            events, _ = pipeline.wave.pilot.batch.state(folder)
            require(len(events) == len(list((folder/'recording').glob('attempt-*'))), 'unfinished parent')
            used.update((e['case']['skill'],e['case']['seed']) for e in events)
            if (folder/'plan.json').exists():
                plan = ot.read(folder/'plan.json')
                require(plan['train_seeds'] == list(pipeline.wave.TRAIN) and plan['holdout'] == 6
                        and plan['sources'][Path(tasks.__file__).name] == ot.sha(Path(tasks.__file__).read_bytes()),
                        'changed task catalog')
                codes.append(plan)
        require(len(codes) == 1, 'ambiguous parent catalog')
        sources[name] = ot.digest(codes[0])
        for spec in codes[0]['cases']:
            case = tasks.Case(**spec['case'])
            if (case.seed not in pipeline.wave.TRAIN or case.skill in EXCLUDE or case.prefix or case.recovery
                    or (case.skill,case.seed) in used or case.goal.strip().casefold() in reserved):
                continue
            require(spec['key']==case.key and spec['goal']==case.goal and spec['limit']==case.limit
                    and spec['terminal']==ot.digest([case.expected('initial'),case.expected('final')]), 'case drift')
            require(case.key not in choices, 'duplicate task')
            choices[case.key] = case
            reserved.add(case.goal.strip().casefold())
    return choices, sources


def freeze(root, state, prior, parent_events, cases, sources):
    n = sum(e['status']=='accepted' for e in parent_events)
    require(not any(e['status']=='pending_review' for e in parent_events), 'finish previous reviews')
    require(0 < first.TARGET-n <= len(cases), 'invalid refill quota')
    plan = dict(source=state['source'],student=state['diagnostic_model'],version='correction-refill-1',
                parent=ot.digest(parent_events), parent_binding=ot.digest(ot.read(prior/'binding.json')),
                manifests=state['manifests'], target=first.TARGET-n, policy=v5.contract(),
                cases=sorted(cases), catalogs=sources, retry=ot.digest(RETRY),
                script=ot.sha(Path(__file__).read_bytes()))
    if (root/'plan.json').exists():
        require(ot.read(root/'plan.json')==plan, 'changed refill or parent')
    else:
        require(not (root/'recording').exists(), 'missing refill plan')
        ot.save(root/'plan.json',plan)
    return plan


def choose(cases, events, slots, target):
    # An accepted student stop is not a correction. Do not rerun that same solved path for a new label.
    done = {e['key'] for e in events if e.get('reason')=='student finished without intervention'}
    failures = Counter(e['key'] for e in events if e['status']=='rejected')
    infra = Counter(e['key'] for e in events if e['status'] in ('error','unavailable'))
    accepted = [e['key'] for e in events if e['status']=='accepted']
    require(len(set(accepted)) == len(accepted) <= target, 'duplicate or excess handoff')
    counts = Counter(cases[k].skill for k in accepted)
    done.update(accepted)
    blocked = {cases[e['key']].skill for e in events if e['status']=='pending_review'}
    pending = {}
    for key,case in cases.items():
        if key in done or failures[key]>=2 or infra[key]>=2 or case.skill in blocked:
            continue
        pending.setdefault(case.skill,case)
    order = sorted(pending.values(),key=lambda c:(counts[c.skill], failures[c.key], c.seed))
    return [(c,ot.BACKUP if failures[c.key] else ot.PRIMARY) for c in order[:min(slots,target-len(accepted))]]


def snapshot(root, plan, cases, tok, cache):
    events, targets = [], []
    for folder in sorted((root/'recording').glob('attempt-*')):
        event=ot.read(folder/'event.json')
        require(event['folder']==folder.name and event['key'] in cases, 'unknown attempt')
        events.append(event)
        if event['status']!='accepted':
            continue
        key=ot.digest(event)
        if key not in cache:
            rows, prefix=student.verify(root,folder,cases[event['key']],tok,plan['student'])
            require(event['handoff']==prefix and event['targets']==len(rows) and
                    event['model']==ot.read(folder/'case.json')['model'], 'stale handoff')
            cache[key]=rows
        targets.extend(cache[key])
    if targets:
        first.validate_rows(targets,first.wm.DESKTOP_FORMAT,'sft')
    accepted=[e for e in events if e['status']=='accepted']
    next_one=choose(cases,events,1,plan['target'])
    info=dict(preview=True,attempts=len(events),accepted=len(accepted),target=plan['target'],targets=len(targets),
              skills=len({c.skill for c in cases.values()}),student_steps=sum(e['handoff'] for e in accepted),
              later_handoffs=sum(e['handoff']>0 for e in accepted),pending_reviews=sum(e['status']=='pending_review' for e in events),
              failures=Counter(e.get('reason',e['status']) for e in events if e['status']!='accepted'),
              by_domain=Counter(cases[e['key']].domain for e in accepted),exhausted=not next_one and len(accepted)<plan['target'])
    ot.save(root/'preview.json',dict(progress=info,targets=targets))
    ot.save(root/'progress.json',info)
    print(ot.compact(info),flush=True)
    return events


def attempt(root,plan,case,model,cfg,tok,infer,port):
    folder=root/'recording'/('attempt-'+uuid.uuid4().hex)
    folder.mkdir(parents=True)
    event=dict(key=case.key,model=model,folder=folder.name,status='error')
    worker=student.rules.runner(port)
    try:
        with worker.desktop(root,folder,cfg) as cap:
            cap=pipeline.DesktopCapture(cap.r,cap.sid,folder)
            ot.save(folder/'case.json',dict(key=case.key,sid=cap.sid,student=plan['student'],model=model))
            student.perform(worker,case,cap,folder,model,tok,plan['student'],infer,decide=decide)
        first.base.finish(root,folder,event,case,plan['student'],tok)
    except ot.Rejected as exc:
        event.update(status='rejected',reason=str(exc))
    except ot.Unavailable as exc:
        event.update(status='pending_review' if str(exc)=='review unavailable' else 'unavailable',reason=str(exc))
    except RuntimeError as exc:
        if not str(exc).startswith('window not ready:'):
            raise
        event.update(status='unavailable',reason='window not ready')
    finally:
        ot.save(folder/'event.json',event)
    return event


def audited(data,tok,*,create=False):
    state=ot.read(v5.work(data)/'round.json')
    prior=v5.work(data)/'adaptive/0050'
    original=ot.read(prior/'skills.json')
    require(original['source']==state['source'] and original['student']==state['diagnostic_model']
            and first.binding(original)==ot.read(prior/'binding.json'),'wrong parent lineage')
    parent_events=first.snapshot(prior,original,first.candidates(original),tok,{})
    root=prior/'refill'
    if not create and not (root/'plan.json').exists():
        return None,None,None,None
    cases,sources=unused(data,state)
    plan=freeze(root,state,prior,parent_events,cases,sources)
    events=snapshot(root,plan,cases,tok,{})
    return root,plan,cases,events


def main(argv):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempts',type=int,default=0)
    parser.add_argument('--jobs',type=int,choices=range(1,5),default=4)
    parser.add_argument('--student',choices=['auto'])
    args=parser.parse_args(argv)
    require(0<=args.attempts<=180 and bool(args.attempts)==(args.student=='auto'),'explicit --student auto required')
    os.umask(0o077)
    settings=first.Settings(_env_file=('.env','var/platform.env'))
    require((settings.postgres_host,settings.postgres_port)==('10.41.51.215',15432),'unexpected DB')
    data=settings.data_dir.resolve()
    parent=v5.work(data)/'adaptive'
    with (parent/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        tok=ot.Tokenizer.from_file(str(ot.TOK))
        root,plan,cases,events=audited(data,tok,create=True)
        def active():
            require(not any((p/'STOP').exists() for p in (root,root.parent,v5.work(data))), 'paused')
        if not args.attempts:
            return
        active()
        cfg,tok=ot.setup()
        for event in events:
            if event['status']!='pending_review':
                continue
            folder=root/'recording'/event['folder']
            try:
                first.base.finish(root,folder,event,cases[event['key']],plan['student'],tok)
            except ot.Rejected as exc:
                event.update(status='rejected',reason=str(exc))
            ot.save(folder/'event.json',event)
        cache={}
        events=snapshot(root,plan,cases,tok,cache)
        if not choose(cases,events,1,plan['target']):
            return
        pilot=pipeline.wave.pilot
        require(pilot.batch.allowed(),'desktop busy')
        pilot.preflight(first.PORT,args.jobs,cfg.memory)
        budget=args.attempts
        with first.connect(settings) as db:
            db.autocommit=True
            path=first.base.preflight(db,plan['student'])
            with student.private_student(db,plan['student'],active) as (owner,infer):
                first.base.verify_service(db,plan['student'],owner,path)
                ot.save(root/'lease.json',dict(owner=owner,version=plan['student'],verified=True))
                with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                    while budget and pilot.batch.allowed():
                        active()
                        work=choose(cases,events,min(args.jobs,budget),plan['target'])
                        if not work:
                            break
                        jobs=[pool.submit(attempt,root,plan,c,m,cfg,tok,infer,first.PORT+3*i) for i,(c,m) in enumerate(work)]
                        budget-=len(work)
                        wait(jobs)
                        events=snapshot(root,plan,cases,tok,cache)
                        if any(job.result().get('reason') in ('student unavailable','cleanup failed','desktop busy or stopped') for job in jobs):
                            break
        snapshot(root,plan,cases,tok,{})
