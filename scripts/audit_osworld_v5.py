"""Read-only V5 aggregate audit. Reconstruct targets from evidence; never concatenate previews."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
import json
from pathlib import Path

from alvarezgui.osworld_quality import require
from alvarezgui.policy_training import validate_rows

if __package__:
    from . import collect_osworld_v5_wave as wave
else:
    import collect_osworld_v5_wave as wave

pilot = wave.pilot
ot = wave.ot


def claim(cases, goals, name):
    for c in cases:
        goal = c['goal'].strip().casefold()
        require(goals.setdefault(goal, name) == name, 'goal reused across waves')


def trace(worker, root, case, event, tok):
    folder = root / 'recording' / event['folder']
    require(folder.parent == root / 'recording' and folder.name.startswith('attempt-'), 'bad recording path')
    rows, audit = worker.verify(root, folder, case, tok)
    samples = worker.targets(case, rows, audit)
    require(len(samples) == event['targets'] and event['model'] == rows[-1]['teacher']
            and event['evidence'] == audit['evidence'], 'changed recording event')
    ids = list(range(len(case.prefix), len(rows)))
    require([s['id'] for s in audit['steps']] == ids and [r['step_id'] for r, _ in samples] == ids,
            'wrong supervised interval')
    history = []
    for i, r in enumerate(rows):
        if i < len(case.prefix):
            history.append(r['action'])
        else:
            row, sample = samples[i-len(case.prefix)]
            answer = dict(thought=r['thought'], **r['action'])
            require(row['history'] == history[-16:] and sample['sample_id'] == row['id']
                    and json.loads(row['conversations'][-1]['content']) == answer, 'history/target mismatch')
            history.append(answer)
    return samples


def audit(roots, tok):
    stats, goals, seen, actions, patterns = {}, {}, set(), Counter(), set()
    all_rows = []
    for name, root in roots.items():
        plan = ot.read(root / 'plan.json')
        if name == 'pilot':
            require(ot.sha((root / 'plan.json').read_bytes()) == wave.PARENT_SHA, 'unexpected pilot')
            worker = pilot
        else:
            tasks = wave.catalog(name)
            worker = wave.runner(wave.WAVES[name][1])
            require(plan['pilot'] == wave.PARENT_SHA and plan['quota'] == tasks.SKILLS
                    and plan['version'] == 'osworld-teacher-v5-' + name
                    and plan['train_seeds'] == list(wave.TRAIN) and plan['holdout'] == wave.HOLDOUT,
                    'inconsistent wave plan')
        for key, digest in plan['sources'].items():
            src = Path(wave.qc.__file__) if key == 'osworld_quality.py' else Path(__file__).with_name(key)
            require(ot.sha(src.read_bytes()) == digest, 'changed recording dependency: ' + key)
        require(plan['prompts'] == ot.digest([worker.TEACH, worker.REVIEW]), 'changed prompts')
        claim(plan['cases'], goals, name)
        events, accepted = pilot.batch.state(root)
        dirs = sorted((root / 'recording').glob('attempt-*'))
        require(len(dirs) == len(events) and all(d.name == e['folder'] for d, e in zip(dirs, events)),
                'unfinished or misbound attempt')
        if name == 'pilot':
            selected, pending = pilot.selection(events)
            require(not pending and len(selected) == 10, 'incomplete pilot')
            quota = 10
        else:
            wave.choices(tasks, events)
            selected = [(tasks.Case(**e['case']), e) for e in accepted]
            quota = sum(tasks.SKILLS.values())
        targets, sampling = [], []
        counts = Counter()
        masked = 0
        for case, event in selected:
            require(case.key not in seen and case.seed in plan['train_seeds'], 'duplicate or holdout')
            seen.add(case.key)
            matches = [x for x in plan['cases'] if x.get('case', {k: x.get(k) for k in event['case']}) == event['case']]
            require(len(matches) == 1 and matches[0]['goal'] == case.goal and matches[0]['prefix'] == case.prefix,
                    'case not in plan')
            if name != 'pilot':
                require(matches[0]['terminal'] == ot.digest([case.expected('initial'), case.expected('final')]),
                        'terminal condition changed')
            items = trace(worker, root, case, event, tok)
            counts[case.skill] += 1
            masked += len(case.prefix)
            pattern = tuple(s['skills'][-1] for _, s in items)
            patterns.add(pattern)
            actions.update(pattern)
            targets.extend(r for r, _ in items)
            sampling.extend(s for _, s in items)
        preview = ot.read(root / 'preview.json')
        require(preview['targets'] == targets and preview['sampling'] == sampling, 'preview drift')
        all_rows.extend(targets)
        stats[name] = dict(attempts=len(events), accepted=len(selected), target=quota, rows=len(targets),
                           masked_steps=masked, skills=counts, pending_reviews=sum(e.get('reason') == 'review unavailable' for e in events))
    require(len({r['id'] for r in all_rows}) == len(all_rows), 'duplicate supervision')
    validate_rows(all_rows, ot.FMT, 'sft')
    return dict(preview=True, waves=stats, episodes=len(seen), rows=len(all_rows), actions=actions,
                action_patterns=len(patterns), masked_steps=sum(v['masked_steps'] for v in stats.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('waves', nargs='+', choices=sorted(wave.WAVES))
    args = parser.parse_args()
    require(len(set(args.waves)) == len(args.waves), 'duplicate wave')
    roots = {'pilot': wave.PARENT.resolve(), **{w: Path('var', 'ow-teacher-v5-' + w + '-01').resolve() for w in args.waves}}
    with ExitStack() as stack:
        for root in roots.values():
            lock = stack.enter_context((root / 'lock').open())
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        print(json.dumps(audit(roots, ot.Tokenizer.from_file(str(ot.TOK))), indent=2))


if __name__ == '__main__':
    main()
