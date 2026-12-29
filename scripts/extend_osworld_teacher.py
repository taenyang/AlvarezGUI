"""Collect only missing editor variants, without changing the frozen V2 batch or its first refill."""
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
    from . import refill_osworld_teacher as refill
else:
    import refill_osworld_teacher as refill

batch, ot = refill.batch, refill.ot
TEAMS = ('Alder', 'Willow', 'Birch', 'Poplar', 'Spruce', 'Oak', 'Beech', 'Cypress')
FIRST = len(batch.v2.TEAMS)
TARGETS = {'invoice': 'libreoffice_calc', 'clean-roster': 'vs_code', 'update-manifest': 'vs_code'}
GUIDANCE = refill.GUIDANCE + '''
Use the visible caret, selections and save indicator. If the editor already has focus, do not click
just to focus it. Never use Ctrl+Enter (also not with Shift). For a short plain text list it is OK
to select all and retype the final lines one at a time, using a separate enter between lines.
Report only observed progress in memory; avoid speculative counts. In Calc use relative references
and check the cell address. If typing individual formulas commit with Enter before moving on.
After a save, handle a visible format dialog if needed. Once the edits are correct and the modified
indicator clears without a dialog or error, terminate; do not wait or repeat Save for reassurance.'''


class Case(batch.v2.Case):
    def __post_init__(self):
        if TARGETS.get(self.skill) != self.domain or not FIRST <= self.seed < FIRST + len(TEAMS):
            raise ValueError('unplanned extension case')

    @property
    def tag(self):
        return TEAMS[self.seed - FIRST]

    def workbook(self):
        # Keep prices positive for the new seed range. Same layout and formula checks.
        wb = super().workbook()
        for row in range(2, 6):
            wb.active[f'C{row}'] = 11 + 2*(row-2) + self.seed
        return wb


def revision(plan):
    qc.check_plan(plan)
    qc.require(ot.digest(refill.revision(plan)) == qc.REFILL_SHA, 'changed first refill')
    cases = [Case(domain, skill, seed) for skill, domain in TARGETS.items()
             for seed in range(FIRST, FIRST + len(TEAMS))]
    return dict(parent=qc.PLAN_SHA, refill=qc.REFILL_SHA, revision=qc.EXTENSION,
                source=ot.sha(Path(__file__).read_bytes()), guidance=GUIDANCE,
                action_prompt=ot.digest(ot.TEACH + GUIDANCE), review_prompt=plan['review_prompt'],
                cases=[dict(domain=c.domain, skill=c.skill, seed=c.seed, goal=c.goal, limit=c.limit) for c in cases])


def choices(plan, spec, accepted, events):
    tried = Counter((e['skill'], e['seed']) for e in events)
    for skill in TARGETS:
        passed = {e['seed'] for e in accepted if e['skill'] == skill}
        left = plan['quota'] - len(passed)
        for c in spec['cases']:
            if left <= 0:
                break
            n = tried[skill, c['seed']]
            if c['skill'] == skill and c['seed'] not in passed and n < 2:
                yield Case(c['domain'], skill, c['seed']), ot.BACKUP if n else ot.PRIMARY
                left -= 1


def run(root, jobs):
    if __package__:
        from . import quality_osworld_teacher as gate
    else:
        import quality_osworld_teacher as gate
    config, tok = ot.setup()
    plan = ot.read(root/'plan.json')
    qc.require((root/'STOP').exists() and batch.plan(config, batch.V2) == plan, 'parent not frozen')
    qc.require(ot.read(root/qc.REFILL/'plan.json') == refill.revision(plan), 'first refill mismatch')
    spec = revision(plan)
    qc.extension_cases(plan, spec)
    official = set(batch.ow.no_drive_tasks()) | batch.ow.DRIVE_TASKS
    reserved = {batch.ow.instruction(*t.split('/'), directory=config.tasks_dir).strip().casefold() for t in official}
    qc.require(not reserved.intersection(c['goal'].strip().casefold() for c in spec['cases']), 'evaluation overlap')
    work = root/qc.EXTENSION
    if work.exists():
        qc.require(not work.is_symlink() and ot.read(work/'plan.json') == spec, 'extension mismatch')
    else:
        ot.save(work/'plan.json', spec)
    refill.preflight(9520, jobs, config.memory)
    slots = queue.Queue()
    for i in range(jobs):
        slots.put(i)
    ot.TEACH += GUIDANCE
    with ThreadPoolExecutor(jobs) as pool:
        while not (work/'STOP').exists():
            _, records, report = gate.gather(root, tok, retry=True)
            qc.require(not report['unfinished'] and not report['pending_reviews'], 'unfinished or pending reviews')
            events, _ = batch.state(work)
            accepted = [dict(skill=c.skill, seed=c.seed) for c, *_ in records]
            counts = Counter(e['skill'] for e in accepted)
            gaps = {k: plan['quota']-counts[k] for k in qc.LIMITS if counts[k] < plan['quota']}
            todo = list(choices(plan, spec, accepted, events))[:jobs]
            status = dict(attempts=len(events), combined_accepted=len(records), missing_variants=gaps,
                          next_cases=[(c.skill, c.seed) for c, _ in todo])
            ot.save(work/'progress.json', status)
            print(status, flush=True)
            if not gaps:
                return
            qc.require(todo, 'extension retry budget exhausted')
            qc.require(batch.allowed(), 'shared host busy')
            futures = [pool.submit(batch.attempt, work, config, tok, c, model, slots) for c, model in todo]
            results = [f.result() for f in futures]
            qc.require(any(results) and all(not e or e['status'] != 'error' for e in results), 'collection interrupted')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--jobs', type=int, choices=range(1, 7), default=3)
    args = parser.parse_args()
    os.umask(0o077)
    with (args.root/'lock').open('r') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.root.resolve(), args.jobs)
