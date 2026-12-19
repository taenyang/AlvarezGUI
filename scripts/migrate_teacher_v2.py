"""Backfill read-only V2 archives for the five pre-v17 Android SFT releases.

Default: audit and round-trip only. --publish adds sidecars on the controller and CFS;
never rewrites the training export, QC or registration. Run from the repository root.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from alvarezgui.action import validate_action
from alvarezgui.h800_launcher import CFS_ROOT
from alvarezgui.node_agent.android_world_tasks import DOCKER_TASKS, NOOP_EVAL_TASKS, TASK_SETS
from alvarezgui.policy_training import validate_rows
from alvarezgui.trajectory import FORMAT, TrajectoryDataset, _observation, assemble
from audit_teacher_episodes import audit
from rsi_replay import load_pool

VERSIONS = ('teacher-v8-thought', 'teacher-v15-cont', 'teacher-v16-cont',
            'teacher-rsi-e6ee012a', 'teacher-rsi-9fc5c0ac')
DATA = Path('/home/alvarez-datasets')
CFS = CFS_ROOT / 'alvarez-data'
VAR = ROOT / 'var'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rows_of(data):
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def originals(rows):
    """Collapse only documented replicas whose entire non-ID content is identical."""
    by_id = {r['id']: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError('duplicate sample id')
    unique = []
    for row in rows:
        eid = row['episode_id'].split('#')[0]
        key = f"{eid}:{row['step_id']}"
        src = by_id.get(key)
        if not src or src['episode_id'] != eid:
            raise ValueError(f'missing original: {key}')
        if not row['id'].startswith(key):
            raise ValueError(f'conflicting copy: {row["id"]}')
        suffix = row['id'].removeprefix(key)
        if not suffix:
            unique.append(row)
        elif (not re.fullmatch(r'(?:~dup|#r)[1-9]\d*', suffix) or
              row['episode_id'] != eid + (suffix if suffix.startswith('#') else '') or
              {**row, 'id': key, 'episode_id': eid} != src):
            raise ValueError(f'conflicting copy: {row["id"]}')
    return unique


def raw_trace(eid, info, steps):
    """Match by recorded identity, instruction, executed actions and every surviving screenshot."""
    name = eid.replace(':', '-')
    roots = [VAR / key for key in ('teacher-opus', 'teacher', 'teacher-v7-recovery', 'recoveries-pilot-hard')]
    if info.get('round_id'):
        roots = [VAR / 'rsi' / info['round_id'] / 'recording' / 'gpt-6.3-astra']
    for root in roots:
        path = root / name / 'trajectory.jsonl'
        if not path.is_file():
            continue
        raw = rows_of(path.read_bytes())
        if len(raw) < len(steps):
            continue
        for i, step in enumerate(steps):
            r = raw[i]
            frame = Path(r['image']).resolve()
            if (r['step_id'] != i or r['episode_id'] != eid or r['app_image'] != info['app_image'] or
                    r['conversations'][0]['content'] != info['instruction'] or
                    not frame.is_relative_to(VAR) or not frame.is_file()):
                break
            obs = step['observation']
            if obs and 'sha256:' + sha(frame.read_bytes()) != obs['image_id']:
                break
            if step['decision']:
                action = validate_action(json.loads(r['conversations'][-1]['content']))
                target = validate_action(step['decision']['action'])
                # v5/v7 normalized free-form termination reasons. No subsequent action depends on them.
                if action['type'] == 'terminate' and target['type'] == 'terminate':
                    action['reason'] = target['reason']
                if action != target:
                    break
        else:
            return raw
    return []


def restore(ep, steps, info, version, root, assets):
    """Restore omitted frames for analysis only. Never add targets, even for old recovery windows."""
    if all(step['observation'] for step in steps):
        return 0
    raw = raw_trace(ep['legacy_episode_id'], info, steps)
    if not raw:
        return 0
    student_path = Path(raw[0]['image']).parent / 'student-steps.jsonl'
    student = {r['step_id']: r for r in rows_of(student_path.read_bytes())} if student_path.is_file() else {}
    restored = 0
    for step, r in zip(steps, raw):
        if step['observation']:
            continue
        obs = _observation(r['image'], root, version, new=True, dry_run=True)
        obs['path'] = f"{version}/history-images/{obs['image_id'][7:]}.png"
        obs['foreground'] = r.get('foreground_package')
        assets[obs['path']] = Path(r['image'])
        step['observation'] = obs
        step['outcome'].update(done=r['done'], reward=r['reward'])
        act = json.loads(r['conversations'][-1]['content'])
        prior = student.get(step['step_id'])
        if prior and json.loads(prior['conversations'][-1]['content']) == act:
            step['actor'] = 'student'
            step['supervision']['kind'] = 'student_prefix'
        elif r.get('mistake'):
            step['actor'] = 'teacher' if not student else 'unknown'
            step['supervision']['kind'] = 'mistake'
        if not step['decision']:
            step['decision'] = {'thought': r.get('thought', ''), 'action': act}
        restored += 1
    for step, following in zip(steps, steps[1:]):
        step['outcome']['screen_changed'] = step['observation']['image_id'] != following['observation']['image_id']
    return restored


def convert(version, data, original_qc, origins, pool, root=DATA):
    rows = rows_of(data)
    validate_rows(rows, FORMAT, algorithm='sft')
    unique = originals(rows)
    old = json.loads(original_qc) if original_qc else {}
    base = dict(old.get('base', {}))
    base.setdefault('model', old.get('continues'))
    base.setdefault('dataset_version', None)
    qc = {'dataset_version': version, 'policy_version': old.get('policy_version'), 'round_id': old.get('round_id'),
          'base': base, 'source_round': old.get('source_round'), 'rows': len(rows),
          'original_qc_sha256': sha(original_qc) if original_qc else None,
          'replay_pool': {'selected': {}}, 'added': [], 'corrections': {}}
    added = {a['episode_id']: a for a in old.get('added', [])}
    new_ids = set(added) | set(old.get('kept_r7', []))
    if version == VERSIONS[0]:
        new_ids = {r['episode_id'] for r in unique}
    local_origins = dict(origins)
    for row in unique:
        eid = row['episode_id']
        if eid in new_ids:
            item = added.get(eid, {})
            local_origins[eid] = {'dataset': version, 'round': item.get('round'), 'teacher': item.get('teacher'),
                                  'policy_version': qc['policy_version'], 'lane': item.get('lane'),
                                  'round_id': old.get('round_id'), 'app_image': row['app_image'],
                                  'instruction': row['instruction']}
        origin = local_origins[eid]['dataset']
        if old.get('replay_pool', {}).get('selected', {}).get(eid, origin) != origin:
            raise ValueError(f'unexpected ancestor: {eid}')
        qc['replay_pool']['selected'][eid] = origin
    if version in VERSIONS[:3]:
        origins.update(local_origins)  # never allow an experimental branch to become a parent
    dataset = assemble({}, {}, unique, qc, local_origins, root, dry_run=True)
    dataset.legacy_archive = True
    index = {sample['sample_id']: sample for sample in dataset.sampling}
    dataset.sampling = []
    repaired = 0
    for row in rows:
        eid = row['episode_id'].split('#')[0]
        key = f"{eid}:{row['step_id']}"
        sample = dict(index[key], sample_id=row['id'], role='new_demo' if eid in new_ids else 'replay')
        if key != row['id']:
            sample['copy_kind'] = 'episode' if '#r' in row['id'] else 'step'
        if row['thought'] != json.loads(row['conversations'][-1]['content'])['thought']:
            sample['original_thought'] = row['thought']
            repaired += 1
        dataset.sampling.append(sample)
    groups = defaultdict(list)
    for step in dataset.steps:
        groups[step['episode_uid']].append(step)
    assets, details = {}, {}
    metrics = Counter()
    by_episode = defaultdict(list)
    for row in unique:
        by_episode[row['episode_id']].append({**row, 'thought': json.loads(row['conversations'][-1]['content'])['thought']})
    flags = audit({eid: sorted(rs, key=lambda r: r['step_id']) for eid, rs in by_episode.items()}, check_median=False)
    for ep in dataset.episodes:
        eid = ep['legacy_episode_id']
        info = local_origins[eid]
        steps = groups[ep['episode_uid']]
        metrics['restored_frames'] += restore(ep, steps, info, version, root, assets)
        task = ep['task_name']
        ep['task_family'] = 'device' if task in DOCKER_TASKS else 'noop' if task in NOOP_EVAL_TASKS else 'operation'
        ep['provenance']['recording_round'] = (old.get('source_round') or info.get('round_id') or info.get('round')) if eid in new_ids else info.get('round')
        if info.get('round_id') and eid in new_ids:
            ep['provenance']['collection_mode'] = 'teacher_recording'
        issues = []
        if ep['outcome']['termination_reason'] == 'recovery_window':
            ep['outcome'].update(success=None, total_reward=None)
            issues.append('nonterminal_window')
        if eid != f"{task}:{ep['task_seed']}":
            issues.append('recovery_seed_alias')
        if ep['step_count'] > ep['step_budget']:
            issues.append('over_official_budget')
        if any(not s['observation'] for s in steps):
            issues.append('missing_history_frame')
        if flags[eid]['verdict'] != 'keep':
            issues.append('audit_' + flags[eid]['verdict'])
        if version in VERSIONS[3:] and eid in new_ids:
            status = 'experiment_only'
        elif eid not in pool.episodes:
            status = 'excluded'
        elif issues:
            status = 'review'
        else:
            status = 'retain'
        metrics[status] += 1
        metrics.update(issues)
        details[eid] = {'status': status, 'issues': issues, 'audit': flags[eid]['issues'],
                        'pool_rejection': pool.rejected.get(eid), 'source': info['dataset']}
    metrics['unresolved_frames'] = sum(not s['observation'] for s in dataset.steps)
    metrics['stale_thought_rows'] = repaired
    metrics['unique_targets'] = len(unique)
    metrics['copies'] = len(rows) - len(unique)
    metrics['task_types'] = len({r['group_id'] for r in rows})
    check_rows(dataset, root, rows)
    files = dataset.files(qc, rows, original_export=data)
    qc.pop('replay_pool')  # Never substitute an archive inventory for the actual training selection.
    qc['audit'] = dict(metrics)
    qc['episodes'] = len(dataset.episodes)
    qc['new_rows'] = sum(s['role'] == 'new_demo' for s in dataset.sampling)
    qc['replay_rows'] = len(rows) - qc['new_rows']
    qc['migration_version'] = 1
    files['audit-v2.json'] = json.dumps({'counts': dict(metrics), 'episodes': details}, ensure_ascii=False, indent=2)
    qc['audit_sha256'] = sha(files['audit-v2.json'].encode())
    files['migration.json'] = json.dumps(qc, ensure_ascii=False, indent=2)
    return files, assets, qc


def check_rows(dataset, root, expected):
    actual = dataset.export(root, restore_legacy_metadata=True)
    for i, (a, b) in enumerate(zip(expected, actual, strict=True)):
        if a != b:
            raise ValueError(f"{a['id']} row {i}: export drift: {[k for k in a.keys() | b.keys() if a.get(k) != b.get(k)]}")


def add_only(path, data, publish):
    if path.is_symlink():
        raise ValueError(f'unexpected symlink: {path}')
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f'refusing to overwrite {path}')
        return
    if not publish:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # Make the completed file visible at once; an existing target must never be replaced.
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fchmod(tmp.fileno(), 0o644)
        os.link(tmp.name, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publish', action='store_true', help='write verified, additive files only')
    args = parser.parse_args()
    pool = load_pool(DATA, VERSIONS[2], rows_of((DATA / VERSIONS[2] / 'train.jsonl').read_bytes()))
    origins, plans = {}, {}
    for version in VERSIONS:
        path = DATA / version
        data = (path / 'train.jsonl').read_bytes()
        old = (path / 'qc.json').read_bytes() if (path / 'qc.json').exists() else None
        files, assets, qc = convert(version, data, old, origins, pool)
        plans[version] = (files, assets, data, old)
        print(version, qc['trajectory'], qc['audit'], flush=True)
    print('champion pool', len(pool.episodes), 'excluded', Counter(pool.rejected.values()))
    print('missing', sorted({r['app_image'].split(':')[1] for r in TASK_SETS['android_world-train']['tasks']} - set(pool.shortest)))
    for publish in ([False, True] if args.publish else [False]):
        for version, (files, assets, data, old) in plans.items():
            for root in (DATA, CFS):
                directory = root / version
                qc_path = directory / 'qc.json'
                if ((directory / 'train.jsonl').read_bytes() != data or
                        (qc_path.read_bytes() if qc_path.exists() else None) != old):
                    raise ValueError(f'original files differ: {directory}')
                for name, src in assets.items():
                    content = src.read_bytes()
                    if sha(content) != Path(name).stem:
                        raise ValueError(f'raw image changed: {src}')
                    add_only(root / name, content, publish)
                for name, text in files.items():  # migration.json last: the commit marker
                    add_only(directory / name, text.encode(), publish)
                if publish:
                    dataset = TrajectoryDataset.load(directory)
                    check_rows(dataset, DATA, rows_of(data))
                    dataset.verify_images(root)
                    print('verified', directory, flush=True)
    print('published and verified' if args.publish else 'dry run only')


if __name__ == '__main__':
    main()
