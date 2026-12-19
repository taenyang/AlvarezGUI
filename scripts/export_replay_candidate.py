"""Local-only v16 adjudication and V2 replay candidate. Never registers or launches a run."""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from collections import Counter
from copy import deepcopy
from pathlib import Path

from PIL import Image, ImageChops

from alvarezgui.node_agent.android_world_tasks import official_max_steps, validate_teacher_action
from alvarezgui.policy_training import load_dataset
from alvarezgui.trajectory import FORMAT, TrajectoryDataset, jsonl
from review_summary import check_pool
from review_visual import DATA, ROOT, cohort
from rsi_replay import load_pool
from supervision_plan import AUDIT, AUDIT_SHA, load_decisions, plan_steps

BASE = 'teacher-v16-cont'
BLIND = ROOT / 'var/blind-v16-20261219'
PLAN = ROOT / 'var/supervision-v16-blind-20261219/supervision.jsonl'
PLAN_SHA = 'b010b52d438509686661df87c96bafb6f26844b5c0a4c5afa3ba8743cefe5f5a'
BLIND_SHA = 'bc5a489e74db925ddf7174a384722f57cb86b48726f052cb5571ad1b45ca30ce'
DECISIONS_SHA = 'b7d98c5646f058eadc373bceeaf4484e8807763bb09b6b5c105e19a19b583f14'
POLICY = 'local-replay-v1'


def snapshot(path, sha):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f'changed source: {path.name}')
    return list(map(json.loads, raw.splitlines()))


def check_success(meta, goal, steps):
    eid = meta['episode_id']
    task = meta['task']
    if (not steps or len(steps) > official_max_steps(task) or
            [s['step_id'] for s in steps] != list(range(len(steps)))):
        raise ValueError(f'incomplete or over budget: {eid}')
    for i, step in enumerate(steps):
        terminal = i == len(steps) - 1
        action = validate_teacher_action(step['decision']['action'], goal)
        if step['outcome']['done'] is not terminal or (action['type'] == 'terminate') != terminal:
            raise ValueError(f'inconsistent termination: {eid}')
    reward = steps[-1]['outcome']['reward']
    if (not steps[-1]['supervision']['eligible'] or reward.get('success') is not True
            or reward.get('termination_requested') is not True or reward.get('invalid_action') is not False
            or reward.get('android_world_task') != task or reward.get('task_kind') != 'android_world'
            or reward.get('reward_version') != 'android-world-v1' or reward.get('total') != 1
            or reward.get('safety_penalty') != 0):
        raise ValueError(f'unverified official termination: {eid}')


def frame_change(before, after):
    with Image.open(DATA / before['observation']['path']) as a, Image.open(DATA / after['observation']['path']) as b:
        if a.size != (1080, 2400) or b.size != a.size or a.mode != b.mode or a.mode not in ('RGB', 'RGBA'):
            return 'unknown'
        rect = ImageChops.difference(a, b).getbbox(alpha_only=False)
        if not rect:
            return 'identical'
        if rect[0] >= 30 and rect[1] >= 14 and rect[2] <= 119 and rect[3] <= 49:
            return 'clock_only'
        return 'other_change'


def local_rule(row, second, steps):
    """Apply only to previously pending targets in a verified complete trajectory."""
    if row['mode'] != 'pending' or not row['original_target']:
        raise ValueError('not pending')
    i = row['step_id']
    step = steps[i]
    action = step['decision']['action']
    if second['id'] != i or action['type'] != row['action_type']:
        raise ValueError('evidence mismatch')
    if action['type'] == 'terminate':
        if (i == len(steps) - 1 and second['action'] == second['necessary'] == 'yes'
                and second['recovery'] == 'no'):
            return 'action_only', 'official_success_and_supported_termination'
        return 'pending', 'termination_needs_review'
    if action['type'] == 'wait':
        change = frame_change(step, steps[i + 1])
        if change != row.get('wait_frame_change'):
            raise ValueError('wait evidence changed')
        # No repaint alone is not proof. Do not decide disputed background work,
        # recovery waits, or uncertain visual evidence by pixel similarity alone.
        if (change in ('identical', 'clock_only') and row['label'] in ('wrong', 'redundant')
                and second['necessary'] == second['recovery'] == 'no'
                and second['action'] != 'unknown' and second['note'] != 'unknown'
                and steps[i + 1]['decision']['action']['type'] not in ('wait', 'terminate')):
            return 'history_only', 'disputed_wait_no_visible_progress_' + change
        return 'pending', 'inconclusive_wait_' + change
    return 'pending', 'no_decisive_rule'


def resolve(jobs, audit, prior, decisions, comparisons):
    if plan_steps(jobs, audit, decisions) != prior:
        raise ValueError('prior plan cannot be reproduced')
    by_uid = {r['step_uid']: r for r in prior}
    blind = {r['step_uid']: r for r in comparisons}
    if len(blind) != len(comparisons) or blind.keys() != {r['step_uid'] for r in prior if r['initial_mode'] == 'pending'}:
        raise ValueError('blind coverage mismatch')
    updated = dict(decisions)
    evidence = []
    for meta, goal, steps in jobs:
        check_success(meta, goal, steps)
        for step in steps:
            uid = step['step_uid']
            row = by_uid[uid]
            if row['mode'] != 'pending':
                continue
            result = blind[uid]
            if result['mode'] != 'pending' or result['episode_id'] != meta['episode_id'] or result['first'] != row['label']:
                raise ValueError('blind verdict mismatch')
            mode, reason = local_rule(row, result['second'], steps)
            evidence.append(dict(step_uid=uid, episode_id=row['episode_id'], step_id=row['step_id'],
                                 action_type=row['action_type'], mode=mode, reason=reason))
            if mode != 'pending':
                updated[uid] = dict(step_uid=uid, binding=row['binding'], mode=mode, reviewer=POLICY, reason=reason)
    return plan_steps(jobs, audit, updated), list(updated.values()), evidence


def project(dataset, plan):
    """Keep the timeline intact; pending final actions quarantine the whole episode."""
    indexed = {row['step_uid']: row for row in plan}
    if (len(indexed) != len(plan) or len(dataset.steps) != len(plan)
            or set(indexed) != {s['step_uid'] for s in dataset.steps}):
        raise ValueError('step coverage mismatch')
    held = set()
    for s in dataset.steps:
        row = indexed[s['step_uid']]
        if (row['mode'] not in ('full', 'action_only', 'pending', 'history_only') or
                row['original_target'] != s['supervision']['eligible'] or
                (not row['original_target'] and row['mode'] != 'history_only')):
            raise ValueError('invalid supervision')
        if s['outcome']['done'] and row['mode'] not in ('full', 'action_only'):
            held.add(s['episode_uid'])
    result = TrajectoryDataset(episodes=[deepcopy(ep) for ep in dataset.episodes if ep['episode_uid'] not in held])
    for src in dataset.steps:
        if src['episode_uid'] in held:
            continue
        s = deepcopy(src)
        result.steps.append(s)
        mode = indexed[s['step_uid']]['mode']
        if mode in ('pending', 'history_only'):
            if s['supervision']['eligible']:
                s['supervision'] = dict(eligible=False, kind='history_only')
                s.pop('legacy_id', None)
            continue
        sample = dict(sample_id=s['legacy_id'], step_uid=s['step_uid'], role='replay', weight=1, weight_reason='default')
        if mode == 'action_only':
            sample['sft_supervision'] = mode
        result.sampling.append(sample)
    return result, [e['legacy_episode_id'] for e in dataset.episodes if e['episode_uid'] in held]


def read_source(jobs, pool):
    dataset = TrajectoryDataset()
    selected = {m['episode_uid']: m for m, _, _ in jobs}
    for name in pool.lineage:
        archive = TrajectoryDataset.load(DATA / name)
        archive.verify_images(DATA)
        for ep in archive.episodes:
            meta = selected.get(ep['episode_uid'])
            if meta and meta['source'] == name:
                if ep['legacy_episode_id'] != meta['episode_id'] or ep['step_budget'] != official_max_steps(meta['task']):
                    raise ValueError('source episode mismatch')
                dataset.episodes.append(ep)
    dataset.steps = [s for _, _, steps in jobs for s in steps]
    dataset.sampling = [dict(sample_id=s['legacy_id'], step_uid=s['step_uid'], role='replay', weight=1,
                             weight_reason='default') for s in dataset.steps if s['supervision']['eligible']]
    original = {r['id']: r for group in pool.episodes.values() for r in group}
    for row in dataset.export(DATA):
        # The assistant JSON is authoritative for the legacy redundant thought column.
        old = original.pop(row['id'])
        if row != {**old, 'thought': json.loads(old['conversations'][-1]['content'])['thought']}:
            raise ValueError('source export drift: ' + row['id'])
    if original:
        raise ValueError('missing original targets')
    return dataset


def write_candidate(out, source, plan, decisions, evidence):
    candidate, held = project(source, plan)
    tasks = {ep['task_name'] for ep in source.episodes}
    covered = {ep['task_name'] for ep in candidate.episodes}
    if covered != tasks:
        raise ValueError(f'candidate would lose task coverage: {sorted(tasks - covered)}')
    expected = {s['step_uid']: s for s in plan if s['mode'] in ('full', 'action_only') and s['episode_id'] not in held}
    if {s['step_uid'] for s in candidate.sampling} != expected.keys():
        raise ValueError('target selection mismatch')
    summary = dict(policy=POLICY, candidate_only=True, input_plan_sha256=PLAN_SHA, blind_sha256=BLIND_SHA,
                   pool_steps=len(plan), modes=Counter(r['mode'] for r in plan), rules=Counter(e['reason'] for e in evidence),
                   held_episodes=held, held_steps=sum(r['episode_id'] in held for r in plan),
                   pending_episodes=len({r['episode_id'] for r in plan if r['mode'] == 'pending'}),
                   tasks=len(covered), episodes=len(candidate.episodes), steps=len(candidate.steps), targets=len(expected),
                   supervision=Counter(s['mode'] for s in expected.values()),
                   by_task=Counter(r['task'] for r in expected.values()))
    # Stage with the final basename so manifest verification and relative paths
    # work before publication; train.jsonl references the final absolute root.
    with tempfile.TemporaryDirectory(dir=out.parent, prefix='.replay-') as tmp:
        stage = Path(tmp) / out.name
        stage.mkdir(mode=0o700)
        (stage / 'images').mkdir()
        copied = set()
        for s in candidate.steps:
            obs = s['observation']
            digest = obs['image_id'].removeprefix('sha256:')
            if digest not in copied:
                data = (DATA / obs['path']).read_bytes()
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError('source image changed')
                (stage / 'images' / (digest + '.png')).write_bytes(data)
                copied.add(digest)
            obs['path'] = f'{out.name}/images/{digest}.png'
        summary['unique_images'] = len(copied)
        exported = candidate.export(out.parent)
        qc = dict(dataset_version=out.name, policy_version=POLICY, round_id=None, candidate_only=True,
                  base=dict(model=None, dataset_version=BASE), output_format=FORMAT, schema_version='android-sft-v1',
                  rows=len(exported), source_dataset=BASE)
        files = candidate.files(qc, exported)
        files['qc.json'] = json.dumps(qc, indent=2)
        files['supervision.jsonl'] = jsonl(plan)
        files['decisions.jsonl'] = jsonl(decisions)
        files['adjudication.jsonl'] = jsonl(evidence)
        files['pending.jsonl'] = jsonl([r for r in plan if r['mode'] == 'pending'])
        files['summary.json'] = json.dumps(summary, indent=2)
        for name, text in files.items():
            (stage / name).write_text(text)
        restored = TrajectoryDataset.load(stage)
        restored.verify_images(stage.parent)
        if restored.export(out.parent) != list(map(json.loads, (stage / 'train.jsonl').read_bytes().splitlines())):
            raise ValueError('candidate round trip mismatch')
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        stage.rename(out)
    if load_dataset(out / 'train.jsonl') != exported:
        raise ValueError('final training rows differ')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path, help='new local directory directly under var/')
    args = parser.parse_args()
    out = args.out.resolve()
    if out.parent != (ROOT / 'var').resolve() or out.exists() or args.out.is_symlink():
        parser.error('use a new local directory directly under var/')
    audit = snapshot(AUDIT, AUDIT_SHA)
    prior = snapshot(PLAN, PLAN_SHA)
    decisions = load_decisions(snapshot(BLIND / 'decisions.jsonl', DECISIONS_SHA))
    comparisons = snapshot(BLIND / 'comparison.jsonl', BLIND_SHA)
    pool = load_pool(DATA, BASE, list(map(json.loads, (DATA / BASE / 'train.jsonl').open())))
    check_pool(audit, pool)
    jobs = [job for grade in 'ABC' for job in cohort(grade)]
    source = read_source(jobs, pool)
    plan, decisions, evidence = resolve(jobs, audit, prior, decisions, comparisons)
    summary = write_candidate(out, source, plan, decisions, evidence)
    print(json.dumps({k: v for k, v in summary.items() if k != 'by_task'}, indent=2))


if __name__ == '__main__':
    main()
