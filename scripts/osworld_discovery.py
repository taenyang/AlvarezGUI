"""Discover composable office skills from aggregate failure features, never from copied examples."""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import re

from alvarezgui import osworld_rsi as desktop, osworld_quality as qc
from alvarezgui.h800_launcher import to_cfs

if __package__:
    from . import osworld_skill_compiler as compiler, osworld_student as student
else:
    import osworld_skill_compiler as compiler
    import osworld_student as student

require, ot = qc.require, student.ot
TAGS = {'sum-units': r'\b(sum|total|totals|subtotal)\b', 'average-cost': r'\b(average|mean)\b',
        'bold-headers': r'\b(bold|headings?|headers?)\b', 'rename-sheet': r'\b(rename|named|sheet name)\b',
        'update-status': r'\b(replace|change|update|fill)\b', 'center-title': r'\b(center|centre|centered|title)\b',
        'bold-caption': r'\b(bold|caption)\b', 'italic-owner': r'\b(italic|italics|italicize)\b',
        'right-footer': r'\b(right|align|alignment|footer)\b', 'replace-status': r'\b(edit|replace|change|text)\b'}
PROMPT = '''Select a new practice workflow from the allowed operation pairs. Input contains only counts,
not instructions. Prefer high failure counts and scarce demonstrations, then varied workflows. Choose
one listed pair exactly. Output only {"operations":["first-id","second-id"]}. No code or free text.'''


def features(domain, goal):
    return [op for op in compiler.OPS[domain] if re.search(TAGS[op], goal, re.I)]


def aggregate(rows, version, directory):
    result = defaultdict(Counter)
    for r in rows:
        if (r['version'] != version or r['domain'] not in compiler.OPS or not r['evidence']
                or r['official_infeasible'] or r['state'] in ('ok', 'infra', 'invalid_output')):
            continue
        d = r['domain']
        # Task text is read locally and immediately reduced to a fixed vocabulary.
        goal = desktop.ow.instruction(*desktop.ow.parse_app_image(r['task']), directory=directory)
        tags = features(d, goal)
        result[d]['failed'] += 1
        result[d].update(tags)
        for a, b in combinations(tags, 2):
            result[d][a + '+' + b] += 1
        if r.get('max_pair_visits', 0) >= 5 or r.get('max_stuck', 0) >= 3:
            result[d]['repeat'] += 1
    return result


def inventory(data, directory):
    reserved, coverage = set(), defaultdict(Counter)
    official = set(ot.ow.no_drive_tasks()) | ot.ow.DRIVE_TASKS
    require(len(official) == 368, 'unexpected official task set')
    for key in official:
        reserved.add(ot.ow.instruction(*key.split('/'), directory=directory).strip().casefold())
    parent = to_cfs('/home/alvarez-datasets/' + qc.V4)
    raw = (parent/'manifest.json').read_bytes()
    require(ot.sha(raw) == student.pipeline.v5.PARENT, 'V4 release changed')
    def add(d, goal):
        if d in compiler.OPS:
            tags = features(d, goal)
            coverage[d].update(tags)
            coverage[d].update(a+'+'+b for a, b in combinations(tags, 2))
        reserved.add(goal.strip().casefold())
    for name in ('episodes.jsonl', 'holdout.jsonl'):
        blob = (parent/name).read_bytes()
        require(ot.sha(blob) == json.loads(raw)['sha256'][name], 'changed parent catalog')
        for item in map(json.loads, blob.splitlines()):
            if name == 'holdout.jsonl':
                reserved.add(item['goal'].strip().casefold())
            else:
                add(item['domain'], item['goal'])
    for path in sorted(data.glob('ow-teacher-v5-*/plan.json')):
        plan = ot.read(path)
        for item in plan['cases']:
            reserved.add(item['goal'].strip().casefold())
    for path in sorted(data.glob('ow-teacher-v5-*/preview.json')):
        seen = set()
        for row in ot.read(path)['targets']:
            if row['episode_id'] not in seen:
                add(row['app_image'].split(':')[1].split('/')[0], row['instruction'])
                seen.add(row['episode_id'])
    return reserved, coverage


def rankings(domain, counts, coverage, used):
    result = []
    for a, b in combinations(compiler.OPS[domain], 2):
        case = compiler.Case(domain, (a, b), 0)
        key = a+'+'+b
        if case.skill in used or not (counts[a] and counts[b]):
            continue
        score = (counts[a]/(1+coverage[a]) + counts[b]/(1+coverage[b]) + 2*counts[key])/(1+coverage[key])
        result.append(dict(operations=[a,b], failures=[counts[a],counts[b]], cooccurrence=counts[key],
                           training_hits=[coverage[a],coverage[b]], training_pair_hits=coverage[key], score=round(score, 4)))
    return sorted(result, key=lambda x: (-x['score'], x['operations']))


def select(domain, choices):
    import rsi_round as rr
    allowed = [x['operations'] for x in choices]
    def parse(raw):
        out = json.loads(raw, object_pairs_hook=ot.unique_keys)
        if not isinstance(out, dict) or set(out) != {'operations'} or out['operations'] not in allowed:
            raise ValueError('unapproved operation pair')
        return out
    parts = [('text', PROMPT), ('text', ot.compact(dict(domain=domain, choices=choices)))]
    model, obj, _ = rr.ask_models((ot.PRIMARY, ot.BACKUP), lambda m: rr.to_content(m, parts), parse)
    if not obj:
        raise ot.Unavailable('skill selection unavailable')
    return model, obj['operations']


def compile_skill(domain, ops, reserved):
    cases = []
    for seed in range(compiler.HOLDOUT+1):
        case = compiler.Case(domain, ops, seed)
        compiler.self_check(case)
        key = case.goal.strip().casefold()
        require(key not in reserved, 'duplicate or evaluation prompt')
        reserved.add(key)
        cases.append(dict(key=case.key, seed=seed, goal=case.goal, limit=case.limit,
                          split='holdout' if seed == compiler.HOLDOUT else 'train',
                          asset=ot.sha(case.fixture()), terminal=ot.digest(case.expected('final'))))
    return dict(domain=domain, operations=list(case.operations), skill=case.skill, cases=cases)


def discover(root, data, state, db, directory, choose=select):
    rows = desktop.trials(db, state['source'], directory)
    counts = aggregate(rows, state['diagnostic_model'], directory)
    reserved, coverage = inventory(data, directory)
    used = set()
    for path in sorted(root.parent.glob('*/skills.json')):
        for skill in ot.read(path)['skills']:
            used.add(skill['skill'])
            reserved.update(x['goal'].strip().casefold() for x in skill['cases'])
    skills = []
    for d in sorted(compiler.OPS):
        candidates = rankings(d, counts[d], coverage[d], used)
        if not candidates:
            continue
        model, ops = choose(d, candidates[:5])
        require(ops in [c['operations'] for c in candidates[:5]], 'unknown skill selection')
        new = compile_skill(d, ops, reserved)
        new.update(teacher=model, candidates=candidates[:5])
        skills.append(new)
    require(skills, 'no new supported combinations; extend operators, not duplicate exercises')
    plan = dict(source=state['source'], student=state['diagnostic_model'], version='desktop-discovery-1',
                skills=skills, counts=counts, compiler=ot.sha(Path(compiler.__file__).read_bytes()),
                prompt=ot.digest(PROMPT), coverage=coverage)
    require(not (root/'skills.json').exists(), 'immutable skill registry')
    ot.save(root/'skills.json', plan)
    return plan
