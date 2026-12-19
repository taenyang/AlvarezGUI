"""Join completed visual audits locally. Suggestions only, never training weights."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from html import escape

from alvarezgui.trajectory import jsonl
from review_visual import DATA, ROOT, MODEL, LABELS, cohort, save
from rsi_replay import load_pool


def join(jobs, verdicts, grade):
    indexed = {v['step_uid']: v for v in verdicts}
    if len(indexed) != len(verdicts):
        raise ValueError('duplicate step')
    rows = []
    for meta, _, steps in jobs:
        for step in steps:
            uid = step['step_uid']
            v = indexed.pop(uid, None)
            target = step['supervision']['eligible']
            if (not v or meta['grade'] != grade or v['target'] != target or v['id'] != step['step_id']
                    or v['episode_id'] != meta['episode_id'] or v['label'] not in (LABELS if target else {'history'})):
                raise ValueError('source disagreement: ' + uid)
            rows.append(dict(grade=grade, source=meta['source'], task=meta['task'], step_uid=uid,
                             episode_id=meta['episode_id'], step_id=v['id'], label=v['label'], evidence=v['evidence'],
                             action_type=step['decision']['action']['type'], image_id=step['observation']['image_id']))
    if indexed:
        raise ValueError('unmatched reviews')
    return rows


def summarize(rows):
    if len({s['step_uid'] for s in rows}) != len(rows):
        raise ValueError('overlapping cohorts')
    attention = [s for s in rows if s['label'] in ('wrong', 'redundant', 'uncertain')]
    per_task = defaultdict(Counter)
    for s in rows:
        per_task[s['task']][s['label']] += 1
    summary = dict(model=MODEL, episodes=len({s['episode_id'] for s in rows}), tasks=len(per_task),
                   labels=Counter(s['label'] for s in rows), targets=sum(s['label'] != 'history' for s in rows),
                   attention=len(attention), affected_episodes=len({s['episode_id'] for s in attention}),
                   attention_by_task=Counter(s['task'] for s in attention), by_task=dict(per_task))
    return summary, attention


def check_pool(rows, pool):
    """The full audit covers exactly the current replay targets, not skipped historical steps."""
    expected = {(eid, pool.sources[eid], r['step_id'])
                for eid, targets in pool.episodes.items() for r in targets}
    actual = [(r['episode_id'], r['source'], r['step_id']) for r in rows if r['label'] != 'history']
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError('reviewed targets do not match the live replay pool')


def audit_waits(jobs, rows):
    """Describe, never discard, wait targets. The clock itself may be relevant."""
    from PIL import Image, ImageChops
    by_uid = {r['step_uid']: r for r in rows}
    counts = defaultdict(Counter)
    for _, _, steps in jobs:
        for before, after in zip(steps, steps[1:]):
            row = by_uid[before['step_uid']]
            if row['action_type'] != 'wait' or row['label'] == 'history':
                continue
            with Image.open(DATA / before['observation']['path']) as a, Image.open(DATA / after['observation']['path']) as b:
                if a.size != (1080, 2400) or a.size != b.size or a.mode != b.mode or a.mode not in ('RGB', 'RGBA'):
                    change = 'unknown'
                else:
                    rect = ImageChops.difference(a, b).getbbox(alpha_only=False)
                    if not rect:
                        change = 'identical'
                    elif rect[0] >= 30 and rect[1] >= 14 and rect[2] <= 119 and rect[3] <= 49:
                        change = 'clock_only'
                    else:
                        change = 'other_change'
            row['wait_frame_change'] = change
            counts[change][row['label']] += 1
    return dict(counts)


def attention_page(jobs, rows):
    """One local queue for checking disputed steps without losing adjacent recovery actions."""
    verdicts = {s['step_uid']: s for s in rows}
    groups = []
    for meta, goal, steps in jobs:
        labels = [verdicts[s['step_uid']] for s in steps]
        indices = [i for i, v in enumerate(labels) if v['label'] in ('wrong', 'redundant', 'uncertain')]
        if not indices:
            continue
        eid = meta['episode_id']
        title = f"{meta['grade']} · {eid} · {len(indices)} 步待核"
        lines = [f'<details><summary>{escape(title)}</summary><p>{escape(goal)}</p>']
        context = sorted({i + k for i in indices for k in (-1, 0, 1) if 0 <= i + k < len(steps)})
        for i in context:
            s, v = steps[i], labels[i]
            url = (DATA / s['observation']['path']).resolve().as_uri()
            label = escape(v['label'])
            action = escape(str(s['decision']['action']))
            style = ' class="flag"' if i in indices else ''
            lines.append(f'<p{style}><a href="{escape(url)}" target="_blank" rel="noopener">第 {i} 步原图</a> '
                         f'<b>{label}</b> {action}<br>{escape(s["decision"]["thought"])}<br>{escape(v["evidence"])}</p>')
        groups.append((-len(indices), eid, '\n'.join(lines) + '</details>'))
    return ('<!doctype html><meta charset="utf-8"><title>主池争议复核</title>'
            '<style>body{max-width:980px;margin:auto;overflow-wrap:anywhere}summary{cursor:pointer;padding:6px}'
            '.flag{background:#fff1cf}p{padding:8px}</style><h1>主池争议复核</h1>'
            '<p>橙色标注为教师建议复查的目标，其余为相邻上下文。步号从 0 开始，原图是该动作执行前的画面。'
            'wrong 也可能仅涉及文字说明。未变更监督资格。</p>' + '\n'.join(x[-1] for x in sorted(groups)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true', help='include grade A; require exact replay coverage')
    grades = 'ABC' if parser.parse_args().full else 'BC'
    rows, jobs = [], []
    for grade in grades:
        path = ROOT / f'var/visual-v16-{grade.lower()}-20261219'
        summary = json.loads((path / 'summary.json').read_bytes())
        data = [json.loads(line) for line in (path / 'steps.jsonl').read_bytes().splitlines()]
        if summary['model'] != MODEL or Counter(x['label'] for x in data) != summary['labels']:
            raise ValueError('inconsistent visual audit: ' + grade)
        batch = cohort(grade)
        rows.extend(join(batch, data, grade))
        jobs.extend(batch)
    summary, attention = summarize(rows)
    if grades == 'ABC':
        base = 'teacher-v16-cont'
        train = (DATA / base / 'train.jsonl').read_bytes().splitlines()
        check_pool(rows, load_pool(DATA, base, [json.loads(line) for line in train]))
        summary['by_grade'] = {grade: Counter(s['label'] for s in rows if s['grade'] == grade) for grade in grades}
        summary['waits_by_frame_change'] = audit_waits(jobs, rows)
    out = ROOT / f'var/visual-v16-{grades.lower()}-20261219'
    out.mkdir(mode=0o700, exist_ok=True)
    if grades == 'ABC':
        save(out / 'steps.jsonl', jsonl(rows))
        save(out / 'attention.html', attention_page(jobs, rows))
    save(out / 'attention.jsonl', jsonl(attention))
    save(out / 'summary.json', json.dumps(summary, ensure_ascii=False, indent=2))
    print({k: v for k, v in summary.items() if k != 'by_task'})


if __name__ == '__main__':
    main()
