"""Resumable V5 specialist waves. Only local reviewed previews; no dataset registration."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import fcntl
import importlib
import importlib.util
import json
import os
from pathlib import Path

from alvarezgui import osworld_quality as qc
from alvarezgui.h800_launcher import to_cfs
from alvarezgui.policy_training import validate_rows

if __package__:
    from . import collect_osworld_v5 as pilot
else:
    import collect_osworld_v5 as pilot

ot = pilot.ot
PARENT = Path('var/ow-teacher-v5-pilot-1229')
PARENT_SHA = 'fe8565867a08d053041b2190fc1caf1427206c55879b4d50d969e28fe187b8e2'
TRAIN = tuple(range(6))
HOLDOUT = 6
WAVES = {'recovery': (23, 9620), 'calc': (18, 9640), 'impress': (15, 9660)}
REVIEW = ot.REVIEW + '''
If there are context_only actions, these are deliberate, reversible errors, not targets. Check the
visible error or lack of progress against the next frame. The FIRST supervised action must address
that specific slip (including switching navigation after an ineffective scroll). Label that action
recovery only if justified by the screenshots. Reject unclear or ineffective recovery. Verify the
requested result and preservation constraints. No context_only actions means an ordinary task.'''


def grade(case, rows):
    n = len(case.prefix)
    if not n + 2 <= len(rows) <= case.limit or bool(n) != case.recovery:
        raise ot.Rejected('bad length or prefix')
    initial, final = case.expected('initial'), case.expected('final')
    if initial == final or any(r['state'] != initial for r in rows[:n+1]):
        raise ot.Rejected('already done or prefix changed file')
    if n:
        case.check_prefix(Path(rows[0]['image']), Path(rows[n]['image']))
    if rows[-1]['action'] != {'type': 'terminate', 'reason': 'done'} or rows[-1]['state'] != final:
        raise ot.Rejected('wrong terminal action or state')
    return dict(total=1., success=True, metric='v5-wave-exact', termination_reason='terminate')


def runner(port):
    # The pilot source is itself part of a frozen plan. Use a private instance per slot;
    # never patch a live import, weaken pilot verification, or share a worker's port.
    spec = importlib.util.spec_from_file_location(pilot.__name__, pilot.__file__)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    worker.PORT = port
    worker.REVIEW = REVIEW
    worker.grade = grade
    return worker


def catalog(name):
    return importlib.import_module((__package__ + '.' if __package__ else '') + 'osworld_v5_' + name)


def freeze(root, config, wave, tasks):
    parent = PARENT / 'plan.json'
    qc.require(ot.sha(parent.read_bytes()) == PARENT_SHA, 'unexpected V5 pilot')
    prior = ot.read(parent)
    for name, digest in prior['sources'].items():
        src = Path(qc.__file__) if name == 'osworld_quality.py' else Path(__file__).with_name(name)
        qc.require(ot.sha(src.read_bytes()) == digest, 'pilot source changed: ' + name)
    base = to_cfs('/home/alvarez-datasets/' + qc.V4)
    raw = (base / 'manifest.json').read_bytes()
    qc.require(ot.sha(raw) == prior['parent'], 'V4 parent changed')
    official = set(ot.ow.no_drive_tasks()) | ot.ow.DRIVE_TASKS
    qc.require(len(official) == 368, 'evaluation catalog changed')
    reserved = {ot.ow.instruction(*x.split('/'), directory=config.tasks_dir).strip().casefold() for x in official}
    reserved.update(x['goal'].strip().casefold() for x in prior['cases'])
    for name in ('episodes.jsonl', 'holdout.jsonl'):
        blob = (base / name).read_bytes()
        qc.require(ot.sha(blob) == json.loads(raw)['sha256'][name], 'changed V4 data')
        reserved.update(x['goal'].strip().casefold() for x in map(json.loads, blob.splitlines()))
    cases = [tasks.Case(k, seed) for k in tasks.SKILLS for seed in (*TRAIN, HOLDOUT)]
    goals = {c.goal.strip().casefold() for c in cases}
    qc.require(len(goals) == len(cases) == len({c.key for c in cases}) and not goals & reserved, 'duplicate goal')
    qc.require(sum(tasks.SKILLS.values()) == WAVES[wave][0], 'unexpected quota')
    specs = []
    for c in cases:
        a, b = c.expected('initial'), c.expected('final')
        qc.require(a != b and json.loads(ot.compact([a, b])) == [a, b] and c.recovery == (wave == 'recovery')
                   and c.recovery == bool(c.prefix) and 2 <= c.limit <= 32, 'invalid fixture: ' + c.key)
        specs.append(dict(case=asdict(c), key=c.key, goal=c.goal, prefix=c.prefix, limit=c.limit,
                          terminal=ot.digest([a, b])))
    paths = [Path(p) for p in (__file__, tasks.__file__, pilot.__file__, pilot.fixtures.__file__)]
    plan = dict(version='osworld-teacher-v5-' + wave, preview=True, pilot=PARENT_SHA, quota=tasks.SKILLS,
                sources={p.name: ot.sha(p.read_bytes()) for p in paths}, train_seeds=list(TRAIN), holdout=HOLDOUT,
                protocol=ot.FMT, teachers=[ot.PRIMARY, ot.BACKUP], reviewer=ot.REVIEWER,
                prompts=ot.digest([pilot.TEACH, REVIEW]), cases=specs)
    path = root / 'plan.json'
    if path.exists():
        qc.require(ot.read(path) == plan, 'changed frozen plan; use a new workspace')
    else:
        qc.require(not (root / 'recording').exists(), 'recordings without plan')
        ot.save(path, plan)
    return plan


def choices(tasks, events):
    counts, failures, seen, blocked = Counter(), Counter(), set(), set()
    for e in events:
        c = tasks.Case(**e['case'])
        qc.require(c.seed in TRAIN and c.skill in tasks.SKILLS, 'unknown case or holdout')
        if e['status'] == 'accepted':
            qc.require(c.key not in seen, 'duplicate acceptance')
            seen.add(c.key)
            counts[c.skill] += 1
        elif e['status'] == 'rejected' or e.get('reason') == 'teacher gateway':
            failures[c.key] += 1
        elif e.get('reason') == 'review unavailable':
            blocked.add(c.skill)
    result = []
    for skill, quota in tasks.SKILLS.items():
        qc.require(counts[skill] <= quota, 'quota exceeded')
        if counts[skill] == quota or skill in blocked:
            continue
        for seed in TRAIN:
            c = tasks.Case(skill, seed)
            if c.key not in seen and failures[c.key] < 2:
                result.append((c, ot.PRIMARY if not failures[c.key] else ot.BACKUP))
                break
    return sorted(result, key=lambda x: (counts[x[0].skill], x[0].seed, failures[x[0].key]))


def snapshot(root, tasks, tok, worker, cache):
    events, accepted = pilot.batch.state(root)
    folders = set((root / 'recording').glob('attempt-*'))
    qc.require(len(folders) == len(events) and all(e['folder'] == p.name for p, e in zip(sorted(folders), events)),
               'unfinished or misbound attempt')
    pending = choices(tasks, events)
    samples, counts = [], Counter()
    for e in accepted:
        folder = root / 'recording' / e['folder']
        case = tasks.Case(**e['case'])
        key = ot.digest(e)
        if key not in cache:
            rows, audit = worker.verify(root, folder, case, tok)
            qc.require(e['evidence'] == audit['evidence'] and rows[-1]['teacher'] == e['model'], 'changed audit')
            cache[key] = worker.targets(case, rows, audit)
        qc.require(len(cache[key]) == e['targets'], 'target count')
        samples.extend(cache[key])
        counts[case.skill] += 1
    remaining = {k: n-counts[k] for k, n in tasks.SKILLS.items() if counts[k] < n}
    reviews = [e for e in events if e.get('reason') == 'review unavailable']
    report = dict(preview=True, target=sum(tasks.SKILLS.values()), attempts=len(events), accepted=len(accepted),
                  rows=len(samples), masked_steps=sum(len(tasks.Case(**e['case']).prefix) for e in accepted),
                  missing=remaining, failures=Counter(e.get('reason') for e in events if e['status'] != 'accepted'),
                  pending_reviews=len(reviews), complete=not remaining and not reviews)
    if samples:
        validate_rows([s[0] for s in samples], ot.FMT, 'sft')
    ot.save(root / 'preview.json', dict(progress=report, targets=[s[0] for s in samples], sampling=[s[1] for s in samples]))
    ot.save(root / 'progress.json', report)
    print(ot.compact(report), flush=True)
    return pending, reviews


def run(root, config, tok, wave, jobs, attempts):
    tasks = catalog(wave)
    freeze(root, config, wave, tasks)
    base = WAVES[wave][1]
    workers = [runner(base + 3*i) for i in range(jobs)]
    cache = {}
    pending, reviews = snapshot(root, tasks, tok, workers[0], cache)
    if not attempts or (root / 'STOP').exists():
        return
    for event in reviews:
        workers[0].retry_review(root, event, tok)
    if reviews:
        pending, reviews = snapshot(root, tasks, tok, workers[0], cache)
    pilot.preflight(base, jobs, config.memory)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        while pending and attempts and not (root / 'STOP').exists() and pilot.batch.allowed():
            work = pending[:min(jobs, attempts)]
            futures = [pool.submit(w.attempt, root, config, tok, c, m) for w, (c, m) in zip(workers, work)]
            results = [f.result() for f in as_completed(futures)]
            attempts -= len(work)
            pending, reviews = snapshot(root, tasks, tok, workers[0], cache)
            if any(e['status'] == 'unavailable' and e['reason'] != 'teacher gateway' for e in results):
                break
    snapshot(root, tasks, tok, workers[0], {})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wave', choices=WAVES)
    parser.add_argument('--attempts', type=int, choices=range(0, 101), default=0)
    parser.add_argument('--jobs', type=int, choices=range(1, 7), default=3)
    parser.add_argument('--batch', default='01')
    args = parser.parse_args()
    qc.require(args.batch.isalnum(), 'invalid batch')
    os.umask(0o077)
    root = Path('var', f'ow-teacher-v5-{args.wave}-{args.batch}').resolve()
    qc.require(root.parent == Path('var').resolve(), 'unexpected workspace')
    root.mkdir(exist_ok=True)
    with (root / 'lock').open('a') as lock, (root.parent / f'ow-teacher-v5-{args.wave}.lock').open('a') as slot:
        for f in (lock, slot):
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(root, *ot.setup(), args.wave, args.jobs, args.attempts)


if __name__ == '__main__':
    main()
