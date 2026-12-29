"""Apply revised V5 recording rules to outstanding slots only; never rewrite a parent wave."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path

if __package__:
    from . import audit_osworld_v5 as audit, osworld_v5_rules as rules
else:
    import audit_osworld_v5 as audit
    import osworld_v5_rules as rules

wave, ot = rules.wave, rules.ot
require = wave.qc.require


def bind(parent, root, name, tok):
    # Revalidate original frames, reviews and targets under the original protocol only.
    report = audit.audit({'pilot': wave.PARENT.resolve(), name: parent}, tok)['waves'][name]
    events, _ = wave.pilot.batch.state(parent)
    require(not report['pending_reviews'], 'resolve original reviews first')
    plan = ot.read(parent / 'plan.json')
    require(plan['teachers'] == [ot.PRIMARY, ot.BACKUP] and plan['reviewer'] == ot.REVIEWER,
            'changed teacher configuration')
    tasks = wave.catalog(name)
    require(len(plan['cases']) == len(tasks.SKILLS) * (len(wave.TRAIN) + 1), 'incomplete fixture plan')
    expected = {(skill, seed) for skill in tasks.SKILLS for seed in (*wave.TRAIN, wave.HOLDOUT)}
    for spec in plan['cases']:
        case = tasks.Case(**spec['case'])
        require((case.skill, case.seed) in expected and spec['key'] == case.key and spec['goal'] == case.goal
                and spec['prefix'] == case.prefix and spec['limit'] == case.limit
                and spec['terminal'] == ot.digest([case.expected('initial'), case.expected('final')]),
                'changed fixture plan')
        expected.remove((case.skill, case.seed))
    binding = dict(parent=ot.digest(plan), events=ot.digest(events), parent_counts=report,
                   prompts=ot.digest([rules.TEACH, rules.REVIEW]),
                   sources={p.name: ot.sha(p.read_bytes()) for p in map(Path, (__file__, rules.__file__, audit.__file__))})
    path = root / 'binding.json'
    if path.exists():
        require(ot.read(path) == binding, 'changed parent or rules; do not mix batches')
    else:
        require(not (root / 'recording').exists(), 'missing refill binding')
        ot.save(path, binding)
    return events


def snapshot(root, tasks, tok, worker, prior):
    events, accepted = wave.pilot.batch.state(root)
    folders = sorted((root / 'recording').glob('attempt-*'))
    require([p.name for p in folders] == [e['folder'] for e in events], 'unresolved refill attempt')
    pending, missing, exhausted, paused = rules.schedule(tasks, prior, events)
    samples = []
    for e in accepted:
        samples.extend(audit.trace(worker, root, tasks.Case(**e['case']), e, tok))
    if samples:
        wave.validate_rows([r for r, _ in samples], ot.FMT, 'sft')
    reviews = [e for e in events if e.get('reason') == 'review unavailable']
    progress = dict(preview=True, attempts=len(events), accepted=len(accepted), rows=len(samples),
                    parent_accepted=sum(e['status'] == 'accepted' for e in prior), missing=missing,
                    exhausted=exhausted, paused=paused, pending_reviews=len(reviews),
                    failures=Counter(e.get('reason') for e in events if e['status'] != 'accepted'),
                    complete=not missing and not reviews)
    ot.save(root / 'preview.json', dict(progress=progress, targets=[r for r, _ in samples],
                                        sampling=[s for _, s in samples]))
    ot.save(root / 'progress.json', progress)
    print(ot.compact(progress), flush=True)
    return pending, reviews


def collect(root, parent, name, config, tok, jobs, attempts):
    tasks = wave.catalog(name)
    prior = bind(parent, root, name, tok)
    base = wave.WAVES[name][1]
    workers = [rules.runner(base + i*3) for i in range(jobs)]
    # The frozen pilot retry function reconstructs cases through its module-local catalog.
    for worker in workers:
        worker.fixtures = tasks
    pending, reviews = snapshot(root, tasks, tok, workers[0], prior)
    if not attempts or (root / 'STOP').exists():
        return
    for event in reviews:
        if (root / 'STOP').exists():
            return
        workers[0].retry_review(root, event, tok)
    if reviews:
        pending, reviews = snapshot(root, tasks, tok, workers[0], prior)
    wave.pilot.preflight(base, jobs, config.memory)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        while pending and attempts and not (root / 'STOP').exists() and wave.pilot.batch.allowed():
            work = pending[:min(jobs, attempts)]
            futures = [pool.submit(w.attempt, root, config, tok, c, model) for w, (c, model) in zip(workers, work)]
            results = [f.result() for f in futures]
            attempts -= len(work)
            pending, reviews = snapshot(root, tasks, tok, workers[0], prior)
            if any(e['status'] == 'unavailable' and e['reason'] not in
                   ('unstable input', 'teacher gateway', 'review unavailable') for e in results):
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wave', choices=wave.WAVES)
    parser.add_argument('--attempts', type=int, choices=range(41), default=0)
    parser.add_argument('--jobs', type=int, choices=range(1, 7), default=3)
    args = parser.parse_args()
    os.umask(0o077)
    base = Path('var').resolve()
    stem = 'ow-teacher-v5-' + args.wave
    parent, root = base / (stem + '-01'), base / (stem + '-rules02')
    root.mkdir(exist_ok=True)
    with (base / (stem + '.lock')).open('a') as slot, (parent / 'lock').open() as old, \
            (wave.PARENT / 'lock').open() as pilot, (root / 'lock').open('a') as lock:
        for f in (slot, lock, old, pilot):
            mode = fcntl.LOCK_SH if f in (old, pilot) else fcntl.LOCK_EX
            fcntl.flock(f, mode | fcntl.LOCK_NB)
        config, tok = ot.setup() if args.attempts else (None, ot.Tokenizer.from_file(str(ot.TOK)))
        collect(root, parent, args.wave, config, tok, args.jobs, args.attempts)


if __name__ == '__main__':
    main()
