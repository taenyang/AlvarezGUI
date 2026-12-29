"""Bounded follow-up: independent real student interventions, never part of the fixed V5 quota."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
from itertools import combinations
import json
import os
from pathlib import Path
import re
import uuid

from alvarezgui import osworld_v5_rsi as v5, osworld_rsi as ow, working_memory as wm
from alvarezgui.config import Settings
from alvarezgui.db import connect
from alvarezgui.policy_training import validate_rows

if __package__:
    from . import osworld_adaptive as base, osworld_transfer_skills as compiler
else:
    import osworld_adaptive as base
    import osworld_transfer_skills as compiler

student, ot, require = base.student, base.ot, base.require
TARGET = 50
MAX_PER_SKILL = 4
PORT = 9740
JUDGE = ('All actions use normalized 0..999 coordinates, not pixels. For the 1920x1080 image inspect '
         'pixel (round(x*1.92),round(y*1.08)) including drag endpoints. Points within the same '
         'control are equivalent. If unclear, use uncertain.\n' + student.JUDGE)


def tags(domain, goal):
    return [k for k in compiler.OPS[domain] if re.search(compiler.TAGS[k], goal, re.I)]


def tally(counts, domain, goal):
    keys = tags(domain, goal)
    counts.update(keys)
    counts.update(a+'+'+b for a, b in combinations(keys, 2))


def discover(data, state, settings, root):
    with connect(settings) as db:
        db.read_only = True
        rows = ow.trials(db, state['source'], settings.osworld_tasks_dir)
    failed, trained = defaultdict(Counter), defaultdict(Counter)
    for row in rows:
        domain = row['domain']
        if (domain not in compiler.OPS or row['version'] != state['diagnostic_model'] or not row['evidence']
                or row['official_infeasible'] or row['state'] in ('infra','ok','invalid_output')):
            continue
        goal = ow.ow.instruction(*ow.ow.parse_app_image(row['task']), directory=settings.osworld_tasks_dir)
        tally(failed[domain], domain, goal)
    reserved, _ = base.discovery.inventory(data, settings.osworld_tasks_dir)
    parent = base.CFS_ROOT/'alvarez-data'/student.pipeline.qc.V4
    for ep in map(json.loads, (parent/'episodes.jsonl').open()):
        if ep['domain'] in compiler.OPS:
            tally(trained[ep['domain']], ep['domain'], ep['goal'])
    for f in data.glob('ow-teacher-v5-*/preview.json'):
        unique = {r['episode_id']:r for r in ot.read(f)['targets']}
        for r in unique.values():
            domain = r['app_image'].split(':')[1].split('/')[0]
            if domain in compiler.OPS:
                tally(trained[domain], domain, r['instruction'])
    for f in (v5.work(data)/'adaptive').glob('*/skills.json'):
        reserved.update(x['goal'].casefold() for group in ot.read(f)['skills'] for x in group['cases'])
    groups = []
    for domain, ops in compiler.OPS.items():
        choices = []
        for a, b in combinations(ops, 2):
            count, coverage = failed[domain], trained[domain]
            if not count[a] or not count[b]:
                continue
            pair = a+'+'+b
            score = (count[a]/(1+coverage[a])+count[b]/(1+coverage[b])+2*count[pair])/(1+coverage[pair])
            choices.append(dict(operations=[a,b], failures=[count[a],count[b]], cooccurrence=count[pair],
                                training_hits=[coverage[a],coverage[b]], training_pair_hits=coverage[pair],score=round(score,4)))
        choices.sort(key=lambda x:-x['score'])
        require(len(choices)>=5, 'insufficient supported combinations: '+domain)
        # Teacher selects the first practice pair, then diversify deterministically across operations.
        model, picked = base.discovery.select(domain, choices[:5])
        require(picked in [x['operations'] for x in choices[:5]], 'unapproved skill selection')
        uses = Counter()
        for index in range(min(8,len(choices))):
            item = next(x for x in choices if x['operations']==picked) if not index else min(
                choices, key=lambda x:(sum(uses[k] for k in x['operations']), -x['score']))
            choices.remove(item)
            uses.update(item['operations'])
            variants = []
            for seed in range(7):
                case = compiler.Case(domain, item['operations'], seed)
                compiler.self_check(case)
                require(case.goal.casefold() not in reserved, 'duplicate goal')
                reserved.add(case.goal.casefold())
                variants.append(spec(case))
            groups.append(dict(domain=domain, skill=case.skill, selected_by=model if not index else 'coverage',
                               rank=index, cases=variants, **item))
    plan = dict(version='transfer-50-v1', target=TARGET, student=state['diagnostic_model'], source=state['source'],
                skills=groups, coverage=trained, failures=failed)
    ot.save(root/'skills.json', plan)
    return plan


def spec(case):
    return dict(key=case.key, seed=case.seed, goal=case.goal, limit=case.limit,
                split='holdout' if case.seed == 6 else 'train', asset=ot.sha(case.fixture()),
                reference=ot.sha(case.workbook()) if case.domain == compiler.MULTI else None,
                terminal=ot.digest(case.expected('final')))


def binding(plan):
    modules = (compiler, compiler.office, base, base.discovery, student, student.rules, student.pipeline,
               student.pipeline.wave.pilot, ot)
    paths = [Path(m.__file__) for m in modules] + [Path(__file__)]
    return dict(plan=ot.digest(plan), sources={p.name:ot.sha(p.read_bytes()) for p in paths},
                prompts=ot.digest([JUDGE,student.REVIEW,student.rules.TEACH]), policy=v5.contract(),
                max_per_skill=MAX_PER_SKILL, target=TARGET, student_format=ot.FMT, profile=wm.PATCH)


def candidates(plan):
    result, seen = {}, set()
    for group in sorted(plan['skills'], key=lambda x:x['rank']):
        require(len(group['cases']) == 7, 'missing generated variant')
        for seed, item in enumerate(group['cases']):
            case = compiler.Case(group['domain'], group['operations'], seed)
            require(case.skill == group['skill'] and spec(case) == item and case.goal not in seen, 'generated variant drift')
            seen.add(case.goal)
            if seed in student.pipeline.wave.TRAIN:
                result[case.key] = case
    return result


def control(root, cfg, case, port):
    worker = student.rules.runner(port)
    folder = root/'checks'/uuid.uuid4().hex
    folder.mkdir(parents=True)
    with worker.desktop(root, folder, cfg) as cap:
        case.setup(cap, folder)
        frame = ot.snapshot(cap)
        require(case.observe_state(cap) == case.expected('initial'), 'unexpected initial state')
        for i, done in enumerate([case.operations[:1],case.operations[1:],case.operations]):
            name = f'Probe{i}'+Path(case.filename).suffix
            case.upload(cap, folder, done, name)
            state = case.observe_state(cap, name)
            require(state is not None and state != case.expected('initial') and
                    (state == case.expected('final')) == (i == 2), 'guest controls failed')
    return dict(key=case.key, screen=ot.sha(frame), cleanup=ot.read(folder/'cleanup.json'))


def choose(cases, events, slots):
    solved, charged, blocked, infra = set(), Counter(), set(), Counter()
    counts = Counter()
    for e in events:
        case = cases[e['key']]
        if e['status'] == 'accepted':
            require(case.key not in solved, 'duplicate accepted case')
            solved.add(case.key)
            counts[case.skill] += 1
        elif e['status'] == 'rejected':
            charged[case.key] += 1
        elif e['status'] in ('error','unavailable'):
            infra[case.key] += 1
        elif e['status'] == 'pending_review':
            blocked.add(case.skill)
        else:
            raise ValueError('unknown recording state')
    require(len(solved)<=TARGET and all(n<=MAX_PER_SKILL for n in counts.values()), 'correction quota exceeded')
    pending = {}
    for case in cases.values():
        if (case.skill in blocked or counts[case.skill]>=MAX_PER_SKILL or case.key in solved
                or charged[case.key]>=2 or infra[case.key]>=2):
            continue
        pending.setdefault(case.skill, case)
    ordered = sorted(pending.values(), key=lambda c:(counts[c.skill],c.seed,charged[c.key]))
    return [(c, ot.BACKUP if charged[c.key] else ot.PRIMARY) for c in ordered[:min(slots,TARGET-len(solved))]]


def snapshot(root, plan, cases, tok, cache):
    events, targets = [], []
    for folder in sorted((root/'recording').glob('attempt-*')):
        require((folder/'event.json').is_file(), 'unfinished attempt')
        e = ot.read(folder/'event.json')
        require(e['folder'] == folder.name and e['key'] in cases, 'unexpected recording')
        events.append(e)
        if e['status'] != 'accepted':
            continue
        digest = ot.digest(e)
        if digest not in cache:
            rows, prefix = student.verify(root,folder,cases[e['key']],tok,plan['student'])
            require(prefix == e['handoff'] and len(rows) == e['targets'] and
                    e['model'] == ot.read(folder/'case.json')['model'], 'mismatched correction')
            cache[digest] = rows
        targets.extend(cache[digest])
    if targets:
        validate_rows(targets,wm.DESKTOP_FORMAT,'sft')
    completed = [e for e in events if e['status']=='accepted']
    pending = choose(cases, events, 1)
    progress = dict(preview=True, target=TARGET, skills=len(plan['skills']), attempts=len(events), accepted=len(completed),
                    targets=len(targets), student_steps=sum(e['handoff'] for e in completed),
                    later_handoffs=sum(e['handoff']>0 for e in completed),
                    by_domain=Counter(cases[e['key']].domain for e in completed),
                    failures=Counter(e.get('reason',e['status']) for e in events if e['status']!='accepted'),
                    pending_reviews=sum(e['status']=='pending_review' for e in events),
                    exhausted=not pending and len(completed)<TARGET)
    ot.save(root/'preview.json',dict(progress=progress,targets=targets))
    ot.save(root/'progress.json',progress)
    print(ot.compact(progress),flush=True)
    return events


def attempt(root, plan, case, model, cfg, tok, infer, port):
    folder = root/'recording'/('attempt-'+uuid.uuid4().hex)
    folder.mkdir(parents=True)
    event = dict(folder=folder.name,key=case.key,model=model,status='error')
    version = plan['student']
    worker = student.rules.runner(port)
    try:
        with worker.desktop(root,folder,cfg) as cap:
            ot.save(folder/'case.json',dict(key=case.key,sid=cap.sid,student=version,model=model))
            student.perform(worker,case,cap,folder,model,tok,version,infer)
        base.finish(root,folder,event,case,version,tok)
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
        print(ot.compact(event),flush=True)
    return event


def record(root, plan, cases, cfg, tok, settings, jobs, budget):
    def active():
        require(not (root/'STOP').exists() and not (v5.work(settings.data_dir)/'STOP').exists(), 'paused')
    cache = {}
    events = snapshot(root,plan,cases,tok,cache)
    for e in events:
        if e['status']=='pending_review':
            active()
            folder = root/'recording'/e['folder']
            try:
                base.finish(root,folder,e,cases[e['key']],plan['student'],tok)
            except ot.Rejected as exc:
                e.update(status='rejected',reason=str(exc))
            ot.save(folder/'event.json',e)
    events = snapshot(root,plan,cases,tok,cache)
    if not choose(cases, events, 1):
        return
    pilot = student.pipeline.wave.pilot
    active()
    require(pilot.batch.allowed(), 'desktop busy')
    pilot.preflight(PORT,jobs,cfg.memory)
    version = plan['student']
    with connect(settings) as db:
        db.autocommit = True
        path = base.preflight(db,version)
        with student.private_student(db, version, active) as (owner, infer):
            base.verify_service(db,version,owner,path)
            ot.save(root/'lease.json',dict(owner=owner,version=version,verified=True))
            with ThreadPoolExecutor(max_workers=jobs) as pool:
                while budget and pilot.batch.allowed():
                    active()
                    choices = choose(cases,events,min(jobs,budget))
                    if not choices:
                        break
                    futures = [pool.submit(attempt,root,plan,c,m,cfg,tok,infer,PORT+3*i) for i,(c,m) in enumerate(choices)]
                    budget -= len(choices)
                    try:
                        results = [future.result() for future in futures]
                    finally:
                        for future in futures:
                            future.exception()
                        events = snapshot(root,plan,cases,tok,cache)
                    if any(e.get('reason') in ('student unavailable','cleanup failed','desktop busy or stopped') for e in results):
                        break
    snapshot(root,plan,cases,tok,{})


def main(argv):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['discover','check','record','preview'])
    parser.add_argument('--jobs',type=int,choices=range(1,5),default=3)
    parser.add_argument('--attempts',type=int,default=12)
    parser.add_argument('--student',choices=['auto'])
    args=parser.parse_args(argv)
    require((args.stage=='record') == (args.student=='auto') and 1<=args.attempts<=200, 'record needs explicit --student auto and 1..200 attempts')
    os.umask(0o077)
    settings=Settings(_env_file=('.env','var/platform.env'))
    require((settings.postgres_host,settings.postgres_port)==('10.41.51.215',15432),'unexpected DB')
    data=settings.data_dir.resolve()
    state=ot.read(v5.work(data)/'round.json')
    require(state['contract']==student.pipeline.check_policy(),'policy changed')
    root=v5.work(data)/'adaptive'/'0050'
    root.mkdir(parents=True,exist_ok=True)
    with (root.parent/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        student.JUDGE=JUDGE
        if args.stage=='preview':
            cfg,tok=None,ot.Tokenizer.from_file(str(ot.TOK))
        else:
            require(not (root/'STOP').exists() and not (root.parent.parent/'STOP').exists(), 'paused')
            cfg,tok=ot.setup()
        if args.stage=='discover':
            require(not (root/'skills.json').exists() and not (root/'recording').exists(),'immutable discovery plan')
            plan=discover(data,state,settings,root)
            ot.save(root/'binding.json',binding(plan))
            print('compiled',len(plan['skills']),'skills')
            return
        plan=ot.read(root/'skills.json')
        require(plan['source']==state['source'] and plan['student']==state['diagnostic_model']
                and binding(plan)==ot.read(root/'binding.json'),'changed plan or sources')
        cases=candidates(plan)
        if args.stage=='check':
            checks=ot.read(root/'controls.json') if (root/'controls.json').exists() else dict(plan=ot.digest(plan),checks={})
            require(checks['plan']==ot.digest(plan),'stale controls')
            todo=[case for case in cases.values() if case.seed==0 and case.skill not in checks['checks']]
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                for i in range(0,len(todo),args.jobs):
                    require(not (root.parent.parent/'STOP').exists(),'paused')
                    work=todo[i:i+args.jobs]
                    futures=[pool.submit(control,root,cfg,case,PORT+3*j) for j,case in enumerate(work)]
                    for case,future in zip(work,futures):
                        checks['checks'][case.skill]=future.result()
                        ot.save(root/'controls.json',checks)
            print('verified',len(checks['checks']),'guest controls')
        elif args.stage=='record':
            checks=ot.read(root/'controls.json')
            require(checks['plan']==ot.digest(plan) and set(checks['checks'])=={case.skill for case in cases.values()}
                    and all(x['cleanup']['removed'] for x in checks['checks'].values()),'missing guest controls')
            record(root,plan,cases,cfg,tok,settings,args.jobs,args.attempts)
        else:
            snapshot(root,plan,cases,tok,{})
