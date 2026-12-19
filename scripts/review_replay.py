"""Build a local, non-training review index for the archived V2 champion lineage.

Run with PYTHONPATH=scripts:src .venv/bin/python scripts/review_replay.py --out var/review-001
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

from alvarezgui.node_agent.android_world_tasks import TASK_SETS, official_max_steps, parse_app_image
from alvarezgui.rsi_policy import palette_selection
from alvarezgui.trajectory import TrajectoryDataset, jsonl
from audit_teacher_episodes import MAX_REPEAT
from rsi_replay import load_pool


# These are search hints, not labels of correctness or training targets.
SKILLS = {
    'rename': r'\brenam(?:e|ing)\b',
    'text_selection': r'\bselect all\b|\btext selection\b',
    'clipboard': r'\b(?:copy|paste|clipboard|cut)\b',
    'cursor_positioning': r'\b(?:cursor|caret|insertion point)\b',
    'confirm_or_save': r'\b(?:confirm|save|apply)\b',
    'loading': r'\b(?:loading|spinner|load)\b',
    'date_selection': r'\b(?:date|tomorrow|next week|yesterday|calendar)\b',
    'file_selection': r'\b(?:file|filename|folder)\b|\.(?:md|txt)\b',
}


def inspect_steps(steps, task, root):
    """Keep actual order: a skipped error interrupts a run of identical targets."""
    repeated = set()
    for _, run in groupby(steps, key=lambda s: s['decision']['action']):
        group = list(run)
        if len(group) >= MAX_REPEAT:
            repeated.update(s['step_id'] for s in group)
    result = []
    for i, step in enumerate(steps):
        act = step['decision']['action']['type']
        tags = [act]
        flags = []
        target = step['supervision']['eligible']
        if target:
            thought = step['decision']['thought']
            tags += [name for name, pattern in SKILLS.items() if re.search(pattern, thought, re.I)]
            if i and steps[i - 1]['supervision']['kind'] == 'mistake':
                tags.append('after_mistake')
            if step['step_id'] in repeated:
                flags.append('repeated_action')
            if act not in ('wait', 'terminate') and step['outcome'].get('screen_changed') is False:
                if task == 'BrowserDraw' and palette_selection(
                        task, (root / step['observation']['path']).read_bytes(), step['decision']['action']):
                    tags.append('palette_selection')
                else:
                    flags.append('no_visual_change')
                    if task.startswith('Markor') and act == 'enter':
                        tags.append('line_break')
        result.append({'step_uid': step['step_uid'], 'step_id': step['step_id'], 'actor': step['actor'],
                       'kind': step['supervision']['kind'], 'target': target, 'skills': tags, 'flags': flags,
                       'image': step['observation']['path'], 'action': step['decision']['action']})
    return result


def route_key(task, steps):
    # Same task, same action sequence and coarse spatial targets; deliberately
    # ignore literal input and timing. Not proof of equivalent instructions.
    route = []
    for step in steps:
        action = step['decision']['action']
        route.append([action['type'], *[action[k] // 50 for k in ('x', 'y', 'x1', 'y1', 'x2', 'y2') if k in action]])
    return hashlib.sha256(json.dumps([task, route]).encode()).hexdigest()[:20]


def inspect_pool(root, base):
    rows = [json.loads(line) for line in (root / base / 'train.jsonl').read_bytes().splitlines()]
    pool = load_pool(root, base, rows)
    records, details, manifests = {}, {}, {}
    for name in pool.lineage:
        directory = root / name
        data = TrajectoryDataset.load(directory)
        data.verify_images(root)
        manifests[name] = hashlib.sha256((directory / 'manifest.json').read_bytes()).hexdigest()
        audit = json.loads((directory / 'audit-v2.json').read_bytes())['episodes']
        groups = defaultdict(list)
        for step in data.steps:
            groups[step['episode_uid']].append(step)
        for ep in data.episodes:
            eid = ep['legacy_episode_id']
            if pool.sources.get(eid) != name:
                continue
            task = ep['task_name']
            steps = sorted(groups[ep['episode_uid']], key=lambda s: s['step_id'])
            n = len(steps)
            if eid in records or not n or [s['step_id'] for s in steps] != list(range(ep['step_count'])):
                raise ValueError(f'{name}/{eid}: duplicate or incomplete V2 timeline')
            targets = [s['step_id'] for s in steps if s['supervision']['eligible']]
            if eid in pool.episodes and targets != [r['step_id'] for r in pool.episodes[eid]]:
                raise ValueError(f'{name}/{eid}: replay and V2 target IDs differ')
            limit = official_max_steps(task)
            review = audit[eid]
            details[eid] = inspect_steps(steps, task, root)
            records[eid] = dict(episode_id=eid, episode_uid=ep['episode_uid'], source=name, task=task,
                                seed=ep['task_seed'], executed=n, targets=len(targets), budget=limit, slack=limit - n,
                                shortest_in_task=pool.shortest.get(task), route=route_key(task, steps),
                                prior_status=review['status'], prior_alerts=review['audit'],
                                exclusion=pool.rejected.get(eid), replayable=eid in pool.episodes)
    if records.keys() != pool.sources.keys():
        raise ValueError('missing V2 sources')
    return records, details, manifests


def triage(records, details):
    eligible = [r for r in records.values() if r['replayable']]
    routes = Counter(r['route'] for r in eligible)
    tasks = Counter(r['task'] for r in eligible)
    for eid, row in records.items():
        flags = Counter(f for step in details[eid] for f in step['flags'])
        row['step_flags'] = dict(flags)
        row['route_count_in_pool'] = routes[row['route']]
        row['task_count_in_pool'] = tasks[row['task']]
        if not row['replayable']:
            grade = 'D'
        elif flags or row['slack'] <= 0:
            grade = 'C'
        elif row['prior_status'] == 'review' or routes[row['route']] > 1 or row['slack'] == 1:
            grade = 'B'
        else:
            grade = 'A'
        row['grade'] = grade
    only_review = sorted(set(tasks) - {r['task'] for r in eligible if r['grade'] == 'A'})
    universe = {parse_app_image(t['app_image'])[0] for t in TASK_SETS['android_world-train']['tasks']}
    return dict(sources=len(records), eligible=len(eligible), targets=sum(r['targets'] for r in eligible),
                grades=dict(Counter(r['grade'] for r in records.values())), tasks=len(tasks),
                missing_tasks=sorted(universe - set(tasks)), no_grade_a=only_review,
                prior_review=Counter(r['grade'] for r in records.values() if r['prior_status'] == 'review'),
                repeated_routes=sum(n > 1 for n in routes.values()),
                skill_targets=Counter(tag for r in eligible for s in details[r['episode_id']] if s['target']
                                      for tag in s['skills']),
                step_flags=Counter(f for r in eligible for s in details[r['episode_id']] for f in s['flags']))


def review_page(root, records, details):
    yield '<!doctype html><meta charset="utf-8"><title>主池复核</title><h1>历史轨迹复核</h1>'
    yield '<p>只读。D 已排除，C 优先看步骤，B 比较路径，A 未触发当前提示。标签不是人工结论。点击步骤打开原图。</p>'
    groups = defaultdict(list)
    for row in records.values():
        if row['replayable']:
            groups[row['route']].append(row['episode_id'])
    ordered = sorted(records.values(), key=lambda r: (r['prior_status'] != 'review', 'DCBA'.index(r['grade']),
                                                       r['task_count_in_pool'], r['episode_id']))
    for row in ordered:
        eid = row['episode_id']
        yield (f'<details id="{html.escape(eid)}"><summary>{row["grade"]} · {html.escape(eid)} · '
               f'{row["executed"]}/{row["budget"]} 步 · {row["targets"]} 目标 · '
               f'{html.escape(str(row["exclusion"] or row["step_flags"] or row["prior_status"]))}</summary>')
        yield html.escape('；'.join(row['prior_alerts']))
        for peer in groups[row['route']]:
            if peer != eid:
                yield f' <a href="#{html.escape(peer)}">对照 {html.escape(peer)}</a>'
        yield '<ol start="0">'
        for s in details[eid]:
            url = (root / s['image']).resolve().as_uri()
            label = f"{s['kind']} · {s['action']} · {', '.join(s['skills'])}"
            yield (f'<li><a href="{html.escape(url)}" target="_blank" rel="noopener">{html.escape(label)}</a> '
                   f'<strong>{html.escape(", ".join(s["flags"]))}</strong></li>')
        yield '</ol></details>'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/home/alvarez-datasets'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    if out.is_relative_to(root) or out.exists():
        parser.error('use a new directory outside the dataset root')
    records, details, manifests = inspect_pool(root, 'teacher-v16-cont')
    summary = dict(schema='legacy-replay-review-v1', manifests=manifests, **triage(records, details))
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    (out / 'quality.jsonl').write_text(jsonl(list(records.values())))
    (out / 'skills.jsonl').write_text(jsonl([dict(episode_id=eid, **s) for eid, steps in details.items() for s in steps]))
    (out / 'review.html').write_text('\n'.join(review_page(root, records, details)))
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
