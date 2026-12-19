"""Build an offline, advisory plan for the reviewed v16 pool. No training export or network."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from alvarezgui.teacher_capture import note_flags
from alvarezgui.trajectory import jsonl
from review_summary import check_pool
from review_visual import DATA, ROOT, cohort
from rsi_replay import load_pool

AUDIT = ROOT / 'var/visual-v16-abc-20261219/steps.jsonl'
AUDIT_SHA = '6e93597ed125633066b24c1ac4061757b0f6702518d566ceb48428c068cdc7c0'
MODES = {'full': (True, True), 'action_only': (True, False), 'history_only': (False, False),
         'pending': (None, None)}


def load_decisions(items):
    decisions = {}
    for item in items:
        uid = item['step_uid']
        if uid in decisions or item['mode'] not in MODES or item['mode'] == 'pending':
            raise ValueError(f'duplicate or invalid adjudication: {uid}')
        for field in ('reviewer', 'reason', 'binding'):
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise ValueError(f'missing {field}: {uid}')
        decisions[uid] = item
    return decisions


def plan_steps(jobs, audit, decisions):
    reviews = {v['step_uid']: v for v in audit}
    if len(reviews) != len(audit):
        raise ValueError('duplicate review')
    overrides = dict(decisions)
    results = []
    for meta, goal, steps in jobs:
        for step in steps:
            uid = step['step_uid']
            review = reviews.pop(uid, None)
            target = step['supervision']['eligible']
            decision = step['decision']
            if (not review or review['episode_id'] != meta['episode_id'] or review['source'] != meta['source']
                    or review['step_id'] != step['step_id'] or review['image_id'] != step['observation']['image_id']
                    or review['action_type'] != decision['action']['type'] or (review['label'] == 'history') != (not target)):
                raise ValueError(f'archive and review disagree: {uid}')
            binding = hashlib.sha256(json.dumps([goal, review, decision], sort_keys=True).encode()).hexdigest()
            flags = note_flags(decision['thought'], decision['action'])
            if not target:
                mode = 'history_only'
            elif review['label'] in ('keep', 'recovery') and 'wait_action_conflict' not in flags:
                mode = 'full'
            else:
                mode = 'pending'
            original_mode = mode
            change = overrides.pop(uid, None)
            if change:
                if not target or change['binding'] != binding:
                    raise ValueError(f'ineligible or stale adjudication: {uid}')
                mode = change['mode']
            action, thought = MODES[mode]
            results.append({**review, 'binding': binding, 'flags': flags, 'original_target': target,
                            'history_visible': True, 'initial_mode': original_mode, 'mode': mode,
                            'action_supervision': action, 'thought_supervision': thought,
                            'adjudication': {k: change[k] for k in ('reviewer', 'reason')} if change else None})
    if reviews or overrides:
        raise ValueError('unmatched review or adjudication')
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='new directory under var/')
    parser.add_argument('--decisions', type=Path, help='optional reviewed decisions JSONL')
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to((ROOT / 'var').resolve()) or out.exists():
        parser.error('use a new directory under var/')
    raw = AUDIT.read_bytes()
    if hashlib.sha256(raw).hexdigest() != AUDIT_SHA:
        raise ValueError('unexpected audit snapshot')
    audit = [json.loads(line) for line in raw.splitlines()]
    base = 'teacher-v16-cont'
    train = (DATA / base / 'train.jsonl').read_bytes().splitlines()
    check_pool(audit, load_pool(DATA, base, [json.loads(line) for line in train]))
    jobs = [job for grade in 'ABC' for job in cohort(grade)]
    decisions = load_decisions(map(json.loads, args.decisions.read_bytes().splitlines()) if args.decisions else [])
    rows = plan_steps(jobs, audit, decisions)
    pending = [row for row in rows if row['mode'] == 'pending']
    summary = dict(schema='v16-supervision-plan-v1', advisory_only=True, audit_sha256=AUDIT_SHA,
                   steps=len(rows), original_targets=sum(r['original_target'] for r in rows),
                   modes=Counter(r['mode'] for r in rows), adjudications=len(decisions),
                   flags=Counter(f for r in rows for f in r['flags']),
                   pending_episodes=len({r['episode_id'] for r in pending}),
                   pending_terminal=sum(r['action_type'] == 'terminate' for r in pending))
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    (out / 'supervision.jsonl').write_text(jsonl(rows))
    (out / 'pending.jsonl').write_text(jsonl(pending))
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
