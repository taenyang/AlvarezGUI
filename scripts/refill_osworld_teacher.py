"""Bounded single-line input revision for the four V2 editor tasks. No changes to the original batch."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import queue

from alvarezgui import osworld_quality as qc
if __package__:
    from . import collect_osworld_teacher as batch
    from .bench_osworld import preflight
else:
    import collect_osworld_teacher as batch
    from bench_osworld import preflight

ot = batch.ot
SUBDIR = 'single-line-01'
TARGETS = ('update-manifest', 'clean-roster', 'invoice', 'variance')
GUIDANCE = '''
Desktop text input is keystrokes, not paste. Each text action must contain only ONE line of
printable ASCII (1-180 characters), no newline, carriage return, tab or other control characters.
Use separate enter actions for line breaks or to commit a cell. For existing documents, prefer
focused edits, editor commands and selections over replacing the whole document. In spreadsheets
use individual formulas or standard GUI fill operations, not a multiline block. Never run code.'''


def revision(plan):
    qc.check_plan(plan)
    qc.require(ot.digest(ot.TEACH) == plan['action_prompt'] and ot.digest(ot.REVIEW) == plan['review_prompt'],
               'teacher prompt changed')
    return dict(parent=qc.PLAN_SHA, revision=SUBDIR, skills=list(TARGETS), guidance=GUIDANCE,
                action_prompt=ot.digest(ot.TEACH+GUIDANCE), review_prompt=plan['review_prompt'],
                source=ot.sha(Path(__file__).read_bytes()))


def choices(plan, base, events):
    # New protocol revision has an independent retry budget. Never repeat a passed seed.
    for skill in TARGETS:
        domain = next(c['domain'] for c in plan['cases'] if c['skill'] == skill)
        successes = {e['seed']: e['steps'] for e in [*base, *events] if e['skill'] == skill
                     and e['status'] == 'accepted' and e['steps'] <= qc.LIMITS[skill]}
        if len(successes) >= plan['quota'] and sum(sorted(successes.values())[:plan['quota']]) <= qc.ROW_CAP:
            continue
        for seed in plan['train_seeds']:
            if seed in successes:
                continue
            tried = [e for e in events if e['skill'] == skill and e['seed'] == seed]
            if len(tried) < 2:
                yield batch.v2.Case(domain, skill, seed), ot.BACKUP if tried else ot.PRIMARY
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--jobs', type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    os.umask(0o077)
    root = args.root.resolve()
    work = root/SUBDIR
    with (root/'lock').open('r') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = ot.read(root/'plan.json')
        config, tok = ot.setup()
        qc.require(batch.plan(config, batch.V2) == plan and (root/'STOP').exists(), 'parent not frozen')
        spec = revision(plan)
        if (work/'plan.json').exists():
            qc.require(ot.read(work/'plan.json') == spec, 'refill revision mismatch')
        else:
            ot.save(work/'plan.json', spec)
        original, base = batch.state(root)
        qc.require(not any(qc.classify_failure(e) == 'review_pending' for e in original), 'parent review pending')
        qc.require(all((f.parent/'event.json').exists() for f in (root/'recording').glob('attempt-*/case.json')),
                   'parent still has unfinished attempts')
        preflight(9520, args.jobs, config.memory)
        slots = queue.Queue()
        for slot in range(args.jobs):
            slots.put(slot)
        # Process-local only; use the original parser, terminal tests, reviewer and verifier.
        ot.TEACH += GUIDANCE
        with ThreadPoolExecutor(args.jobs) as pool:
            while not (work/'STOP').exists():
                events, accepted = batch.state(work)
                todo = list(choices(plan, base, events))
                summary = dict(attempts=len(events), accepted=len(accepted),
                               by_skill=dict(Counter(e['skill'] for e in accepted)),
                               remaining_skills=[case.skill for case, _ in todo])
                ot.save(work/'progress.json', summary)
                print(summary, flush=True)
                if not todo or not batch.allowed() or any(qc.classify_failure(e) == 'review_pending' for e in events):
                    break
                futures = [pool.submit(batch.attempt, work, config, tok, case, model, slots) for case, model in todo]
                if not any([future.result() for future in futures]):
                    break


if __name__ == '__main__':
    main()
