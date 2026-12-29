"""Separate, bounded OSWorld RSI skill-discovery and same-state intervention batches."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
from urllib.parse import quote
import uuid

from alvarezgui import osworld_v5_rsi as v5, working_memory as wm
from alvarezgui.config import Settings
from alvarezgui.db import connect
from alvarezgui.h800_launcher import CFS_ROOT, cfs_checkpoint
from alvarezgui.registry import RegistryStore
from alvarezgui.policy_training import validate_rows

if __package__:
    from . import osworld_discovery as discovery
else:
    import osworld_discovery as discovery

compiler, student = discovery.compiler, discovery.student
ot, require = student.ot, student.require


def candidates(plan):
    result = {}
    for group in plan['skills']:
        spec = discovery.compile_skill(group['domain'], group['operations'], set())
        require(all(group[k] == v for k, v in spec.items()), 'changed generated fixture')
        for item in group['cases']:
            if item['split'] == 'train':
                case = compiler.Case(group['domain'], group['operations'], item['seed'])
                require(case.key not in result, 'duplicate training candidate')
                result[case.key] = case
    return result


def bind(root, plan):
    path = root/'binding.json'
    sources = [Path(m.__file__) for m in (compiler, discovery, student, student.rules, student.pipeline,
                                        student.pipeline.wave.pilot, ot)] + [Path(__file__)]
    contract = dict(plan=ot.digest(plan), sources={p.name: ot.sha(p.read_bytes()) for p in sources},
                    prompts=ot.digest([student.JUDGE, student.REVIEW, student.rules.TEACH]),
                    policy=v5.contract(), profile=wm.PATCH, student_format=ot.FMT)
    if path.exists():
        require(ot.read(path) == contract, 'changed experiment; start a new batch')
    else:
        require(not (root/'recording').exists(), 'unbound attempts')
        ot.save(path, contract)


def validate_guest(root, config, cases):
    """Fresh per-skill VM, no teacher or model. Validate guest file transport and positive/negative controls."""
    worker = student.rules.runner(student.PORT)
    report = {}
    for case in cases.values():
        if case.skill in report:
            continue
        folder = root/'checks'/uuid.uuid4().hex
        folder.mkdir(parents=True)
        with worker.desktop(root, folder, config) as cap:
            case.setup(cap, folder)
            screen = ot.snapshot(cap)
            require(case.observe_state(cap) == case.expected('initial'), 'wrong guest initial state')
            for ops in [case.operations[:1], case.operations[1:], case.operations]:
                local = folder/'control.bin'
                local.write_bytes(case.fixture(ops))
                cap.r._upload(cap.sid, compiler.ROOT + case.filename, local)
                actual = case.observe_state(cap)
                require(actual is not None and (actual == case.expected('final')) == (ops == case.operations),
                        'guest control not discriminating')
        report[case.skill] = dict(case=case.key, screen=ot.sha(screen), cleanup=ot.read(folder/'cleanup.json'))
    return report


def preflight(db, version):
    model = RegistryStore(db).get_model_version(version)
    require(model and not model['adapter'] and model['metrics']['output_format'] == ot.FMT, 'wrong V4 student')
    path = cfs_checkpoint(model['checkpoint_uri'], CFS_ROOT)
    require(path and path.is_dir(), 'missing student checkpoint')
    cfg = ot.read(path/'policy_config.json')
    require(cfg['output_format'] == ot.FMT and cfg['history_steps'] == 16 and cfg['max_tokens'] == 256
            and cfg['coordinate_space'] == 'normalized-1000' and not cfg.get('memory_profile'), 'student policy drift')
    return path


def verify_service(db, version, owner, path):
    folder = CFS_ROOT/'alvarez-deployments'/quote(version, safe='')
    require((folder/'rsi-owner').read_text() == owner, 'deployment ownership mismatch')
    spec = ot.read(folder/'spec.json')
    require(set(spec['models']) == {version} and Path(spec['models'][version]['path']) == path
            and not spec.get('public_deployment'), 'wrong student service')
    package = Path(__file__).resolve().parents[1]/'src/alvarezgui'
    for name in ('policy_output', 'action', 'model', 'model_service', 'working_memory', 'sglang_adapter'):
        file = name+'.py'
        require((folder/'src/alvarezgui'/file).read_bytes() == (package/file).read_bytes(), 'student code drift: '+name)
    row = db.execute('SELECT endpoint, token FROM model_deployments WHERE model_version=%s AND rsi_owner=%s',
                     (version, owner)).fetchone()
    require(row and row['endpoint'] and student.shared.student_healthy(row), 'private service not ready')


def preview(root, plan, cases, tok):
    events, targets, seen = [], [], set()
    for folder in sorted((root/'recording').glob('attempt-*')):
        require((folder/'event.json').is_file(), 'unfinished attempt')
        event = ot.read(folder/'event.json')
        require(event['folder'] == folder.name and event['key'] in cases, 'wrong recording')
        events.append(event)
        if event['status'] != 'accepted':
            continue
        case = cases[event['key']]
        require(case.key not in seen, 'duplicate correction')
        seen.add(case.key)
        rows, prefix = student.verify(root, folder, case, tok, plan['student'])
        require(event['handoff'] == prefix and event['targets'] == len(rows), 'changed supervision')
        targets.extend(rows)
    if targets:
        validate_rows(targets, wm.DESKTOP_FORMAT, 'sft')
    progress = dict(preview=True, attempts=len(events), accepted=len(seen), skills=len(plan['skills']),
                    targets=len(targets), student_steps=sum(e.get('handoff', 0) for e in events if e['status']=='accepted'),
                    pending_reviews=sum(e['status']=='pending_review' for e in events))
    ot.save(root/'preview.json', dict(progress=progress, targets=targets))
    ot.save(root/'progress.json', progress)
    print(ot.compact(progress), flush=True)
    return events


def choose(cases, events):
    failures, success = {}, set()
    for e in events:
        key = e['key']
        if e['status'] == 'accepted':
            success.add(cases[key].skill)
        elif e['status'] == 'rejected':
            failures[key] = failures.get(key, 0) + 1
        elif e['status'] == 'pending_review':
            raise ValueError('pending review; recheck first')
    # Try each skill before repeating one. Never send the same case to the same teacher twice.
    for retry in (0, 1):
        for seed in student.pipeline.wave.TRAIN:
            for case in cases.values():
                if (case.seed == seed and case.skill not in success and failures.get(case.key, 0) == retry
                        and all(failures.get(compiler.Case(case.domain, case.operations, s).key, 0) == 2 for s in range(seed))):
                    return case, (ot.PRIMARY, ot.BACKUP)[retry]
    return None


def finish(root, folder, event, case, version, tok):
    rows = list(map(json.loads, (folder/'steps.jsonl').read_bytes().splitlines()))
    if not (folder/'review.json').exists():
        student.review(student.rules.runner(student.PORT), root, folder, rows)
    targets, handoff = student.verify(root, folder, case, tok, version)
    event.update(status='accepted', handoff=handoff, targets=len(targets))
    event.pop('reason', None)


def batch(root, plan, cases, cfg, tok, settings, attempts):
    version = plan['student']
    worker = student.rules.runner(student.PORT)
    def active():
        require(not (root/'STOP').exists() and not (v5.work(settings.data_dir)/'STOP').exists(), 'paused')
    events = preview(root, plan, cases, tok)
    for e in events:
        if e['status'] == 'pending_review':
            active()
            folder = root/'recording'/e['folder']
            try:
                finish(root, folder, e, cases[e['key']], version, tok)
            except ot.Rejected as exc:
                e.update(status='rejected', reason=str(exc))
            ot.save(folder/'event.json', e)
    events = preview(root, plan, cases, tok)
    if not choose(cases, events):
        return
    active()
    require(student.pipeline.wave.pilot.batch.allowed(), 'desktop busy')
    student.pipeline.wave.pilot.preflight(student.PORT, 1, cfg.memory)
    with connect(settings) as db:
        db.autocommit = True
        path = preflight(db, version)
        with student.private_student(db, version, active) as (owner, infer):
            verify_service(db, version, owner, path)
            ot.save(root/'lease.json', dict(owner=owner, version=version, verified=True))
            for _ in range(attempts):
                active()
                pending = choose(cases, events)
                if not pending or not student.pipeline.wave.pilot.batch.allowed():
                    break
                case, model = pending
                folder = root/'recording'/('attempt-'+uuid.uuid4().hex)
                folder.mkdir(parents=True)
                event = dict(folder=folder.name, key=case.key, model=model, status='error')
                try:
                    with worker.desktop(root, folder, cfg) as cap:
                        ot.save(folder/'case.json', dict(key=case.key, sid=cap.sid, student=version, model=model))
                        student.perform(worker, case, cap, folder, model, tok, version, infer)
                    finish(root, folder, event, case, version, tok)
                except ot.Rejected as exc:
                    event.update(status='rejected', reason=str(exc))
                except ot.Unavailable as exc:
                    status = 'pending_review' if str(exc) == 'review unavailable' else 'unavailable'
                    event.update(status=status, reason=str(exc))
                finally:
                    ot.save(folder/'event.json', event)
                    print(ot.compact(event), flush=True)
                events = preview(root, plan, cases, tok)
                if event['status'] not in ('accepted','rejected'):
                    break


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['discover','check','record','preview'])
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--attempts', type=int, default=2)
    parser.add_argument('--student', choices=['auto'])
    args = parser.parse_args(argv)
    require(1 <= args.batch <= 9999 and 1 <= args.attempts <= 24, 'invalid limits')
    require((args.stage=='record') == (args.student=='auto'), 'recording needs explicit --student auto')
    os.umask(0o077)
    settings = Settings(_env_file=('.env','var/platform.env'))
    require((settings.postgres_host, settings.postgres_port)==('10.41.51.215',15432), 'unexpected DB')
    data = settings.data_dir.resolve()
    state = ot.read(v5.work(data)/'round.json')
    require(state['contract'] == student.pipeline.check_policy(), 'stale diagnostic policy')
    root = v5.work(data)/'adaptive'/f'{args.batch:04d}'
    root.mkdir(parents=True, exist_ok=True)
    with (root.parent/'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == 'preview':
            cfg, tok = None, ot.Tokenizer.from_file(str(ot.TOK))
        else:
            require(not (root/'STOP').exists() and not (v5.work(data)/'STOP').exists(), 'paused')
            cfg, tok = ot.setup()
        if args.stage == 'discover':
            with connect(settings) as db:
                db.read_only = True
                plan = discovery.discover(root, data, state, db, cfg.tasks_dir)
            bind(root, plan)
            print([skill['skill'] for skill in plan['skills']])
            return
        plan = ot.read(root/'skills.json')
        require((root/'binding.json').is_file() and plan['student'] == state['diagnostic_model']
                and plan['source'] == state['source'], 'wrong diagnostic lineage')
        bind(root, plan)
        cases = candidates(plan)
        if args.stage == 'check':
            checks = validate_guest(root, cfg, cases)
            ot.save(root/'controls.json', dict(plan=ot.digest(plan), checks=checks))
            print('verified guest fixtures', sorted(checks))
        elif args.stage == 'record':
            controls = ot.read(root/'controls.json')
            require(controls['plan'] == ot.digest(plan) and set(controls['checks']) == {c.skill for c in cases.values()}
                    and all(x['cleanup']['removed'] for x in controls['checks'].values()), 'missing guest controls')
            batch(root, plan, cases, cfg, tok, settings, args.attempts)
        else:
            preview(root, plan, cases, tok)


if __name__ == '__main__':
    main()
