"""Android V7 RSI: preserve the exact reviewed turns, native history and evidence.

Pool keys are Task:seed for the existing quota planner. The rows themselves keep
android:Task:seed; renaming an episode would invalidate decision-v1 evidence.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path

from alvarezgui import native_tools as nt, rsi_audit, tool_review, transition as tr, working_memory as wm
from alvarezgui.node_agent.android_world_tasks import (
    NOOP_EVAL_TASKS, TRAIN_SEEDS, official_max_steps, parse_app_image, runtime_for_task,
)
from alvarezgui.policy_training import validate_rows
from alvarezgui.rsi_policy import POLICY, excluded_seed

ROOT = 'v7-native-android-decision-v1-1230'
ROOT_MANIFEST = '2f23504662ba208b6490e6f7eff276b52b6ca99225d33ecc3b1cdeb3731ce8ce'
SELECTION = 'native-android-v7'
CONTRACT = dict(memory_profile=wm.PATCH, tool_revision=nt.REVISION, visual_views=tr.VIEWS)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_pair(connection, eval_id, version, *, peer=None, trials_per_task=4, audits=None):
    """A single complete same-start request; an unrelated old score cannot select targets."""
    from alvarezgui.rsi import EVAL_IMAGES
    from alvarezgui.task_store import AW_HOME_GROUP

    spec = connection.execute('''SELECT model_versions, trials_per_task, step_budget, temperature,
        seeds, task_set, output_format FROM evaluations WHERE eval_id=%s''', (eval_id,)).fetchone()
    if (not spec or spec['step_budget'] != 'official' or spec['temperature'] != 0
            or spec['output_format'] not in (None, nt.ANDROID) or spec['trials_per_task'] != trials_per_task
            or spec['seeds'] != list(range(trials_per_task)) or len(spec['task_set']) != len(EVAL_IMAGES)
            or {t['app_image'] for t in spec['task_set'] if t['task_type'] == 'android_world'
                and not t.get('instruction')} != EVAL_IMAGES):
        raise ValueError('V7 需要同一场完整 AndroidWorld 正式评测、官方预算、温度 0 和固定 trial')
    if peer is None:
        peer = POLICY['reference_model']
        if version != POLICY['initial_champion']:
            parent = connection.execute('''SELECT base_version FROM rsi_rounds WHERE model_version=%s
                AND eval_id=%s AND status='PROMOTED' ''', (version, eval_id)).fetchone()
            if not parent:
                raise ValueError('需选择已晋级 V7 的同场验收评测')
            peer = parent['base_version']
    if (version == peer or len(spec['model_versions']) != 2 or set(spec['model_versions']) != {version, peer}):
        raise ValueError('V7 评测模型组合不匹配；首轮仅允许原始基座与 Android V7')
    groups = connection.execute('''SELECT policy_version, group_id,
        bool_and(status IN ('SUCCEEDED','FAILED') AND app_image=ANY(%s) AND seed=ANY(%s)
                 AND task_type='android_world' AND temperature=0) AS finished,
        count(DISTINCT (app_image,seed)) AS slots FROM tasks WHERE eval_id=%s
        GROUP BY policy_version, group_id''', (sorted(EVAL_IMAGES), spec['seeds'], eval_id)).fetchall()
    if (len(groups) != 2 or {g['policy_version'] for g in groups} != {version, peer}
            or not all(g['finished'] and g['group_id'] == AW_HOME_GROUP and
                       g['slots'] == trials_per_task * len(EVAL_IMAGES) for g in groups)):
        raise ValueError('V7 评测未结束、题次不完整或两端并非相同 Home + OpenApp 起点')
    verified = rsi_audit.evidence(connection, eval_id, nt.ANDROID, spec['model_versions'])
    if audits is not None:
        audits.update(verified)
    return spec['model_versions']


def validate_rows_native(rows: list[dict], *, verify_images=True) -> dict[str, list[dict]]:
    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('empty or duplicate native RSI rows')
    validate_rows(rows, nt.ANDROID, 'sft')
    tool_review.require_reviewed(rows)
    groups = defaultdict(list)
    for row in rows:
        parsed = parse_app_image(row.get('app_image', ''))
        if not parsed:
            raise ValueError('missing native training identity')
        task, seed = parsed
        eid = f'{task}:{seed}'
        backend = runtime_for_task(task)
        if (task in NOOP_EVAL_TASKS or seed not in TRAIN_SEEDS or excluded_seed(seed)
                or eid in POLICY['reserved_holdout'] or row['episode_id'] != 'android:' + eid
                or row.get('runtime_backend', backend) != backend or row.get('allow_open_app') is not (backend == 'firecracker')
                or row.get('source') != 'native-v7-teacher' or row.get('synthetic_previous')
                or row.get('source_transition') is not None or row.get('sft_supervision', 'full') != 'full'):
            raise ValueError(f'ineligible native RSI identity or protocol: {eid}')
        annotation = row['transition_annotation']
        review = annotation['review']
        if (review.get('native_request') != annotation['request'] or not review.get('reason')
                or review.get('native_checksum') != tool_review.digest([
                    annotation['request'], review['model'], dict(keep=True, reason=review['reason'])])
                or ('decision_annotation' in row and row['decision_annotation']['review'] != review)):
            raise ValueError(f'missing or inconsistent native review: {eid}')
        groups[eid].append(row)
    for eid, group in groups.items():
        group.sort(key=lambda r: r['step_id'])
        if (len(group) > official_max_steps(eid.rsplit(':', 1)[0])
                or not group[-1]['done'] or not group[-1]['reward']['success']
                or any(r['done'] for r in group[:-1]) or len({r['instruction'] for r in group}) != 1):
            raise ValueError(f'incomplete or over-budget native episode: {eid}')
        for i, row in enumerate(group):
            if row['step_id'] != i or row['history_images'] != [r['image'] for r in group[max(0, i-tr.FRAMES):i]]:
                raise ValueError(f'broken native history: {eid}')
    if verify_images:
        tr.verify_hashes(rows)
    return dict(groups)


def release(directory, rows, expected):
    if sha(directory / 'manifest.json') != expected:
        raise ValueError('unrecognized V7 RSI manifest')
    meta = json.loads((directory / 'manifest.json').read_bytes())
    data = (directory / 'train.jsonl').read_bytes()
    files = meta['sha256']
    digest = files if directory.name == ROOT else files['train.jsonl']
    if (meta['dataset_version'] != directory.name or meta['platform'] != 'android'
            or meta['output_format'] != nt.ANDROID or any(meta.get(k) != v for k, v in CONTRACT.items())
            or meta.get('complete') is not True or meta.get('reviewed') is not True or meta['mode'] != 'teacher'
            or meta['sample_count'] != len(rows) or hashlib.sha256(data).hexdigest() != digest
            or list(map(json.loads, data.splitlines())) != rows):
        raise ValueError('V7 RSI source does not match the reviewed manifest')
    groups = validate_rows_native(rows)
    if directory.name == ROOT:
        return groups, None
    for f in ('qc.json', 'sampling.jsonl'):
        if sha(directory / f) != files[f]:
            raise ValueError(f'V7 RSI {f} changed')
    qc = json.loads((directory / 'qc.json').read_bytes())
    if (qc.get('selection') != SELECTION or qc.get('dataset_version') != directory.name
            or qc.get('audit_revision') != rsi_audit.REVISION or not qc.get('source_eval')
            or qc.get('output_format') != nt.ANDROID or (qc.get('gate3') or {}).get('promote') is False):
        raise ValueError('untrusted V7 RSI ancestry')
    added = {f"{item['task']}:{item['seed']}" for item in qc['added']}
    selected = set(qc['replay_pool']['selected'])
    if (not added or len(added) != len(qc['added']) or added & selected or set(groups) != added | selected
            or qc['new_rows'] != sum(len(groups[e]) for e in added)):
        raise ValueError('V7 new/replay episode manifest mismatch')
    return {e: groups[e] for e in sorted(added)}, qc['base']


def load_native_pool(root, name, rows, manifest_sha256):
    from alvarezgui.rsi_replay import ReplayPool
    pool = ReplayPool(holdout=set(POLICY['reserved_holdout']))
    while True:
        if not name or Path(name).name != name or name in ('.', '..') or name in pool.lineage:
            raise ValueError('invalid native RSI ancestry')
        if pool.lineage:
            rows = list(map(json.loads, (root / name / 'train.jsonl').read_bytes().splitlines()))
        pool.lineage.append(name)
        if name == ROOT:
            if manifest_sha256 not in (None, ROOT_MANIFEST):
                raise ValueError('unexpected native root binding')
            manifest_sha256 = ROOT_MANIFEST
        if not manifest_sha256:
            raise ValueError('missing native RSI round binding')
        groups, parent = release(root / name, rows, manifest_sha256)
        if pool.reserved.intersection(groups):
            raise ValueError('duplicate or held-out native RSI episode')
        for eid, group in groups.items():
            task = eid.rsplit(':', 1)[0]
            pool.tasks.add(task)
            pool.episodes[eid] = group
            pool.sources[eid] = name
            pool.shortest[task] = min(pool.shortest.get(task, len(group)), len(group))
        if not parent:
            return pool
        name, manifest_sha256 = parent['dataset_version'], parent['manifest_sha256']


def source_binding(connection, version, name):
    if version == POLICY['initial_champion'] and name == ROOT:
        return ROOT_MANIFEST
    row = connection.execute("""SELECT diagnosis->>'review_sha256' AS digest FROM rsi_rounds
        WHERE model_version=%s AND dataset_version=%s AND status='PROMOTED'""", (version, name)).fetchone()
    if name == ROOT or not row or not row['digest']:
        raise ValueError('cannot verify V7 origin: expected initial champion or promoted native RSI dataset')
    return row['digest']
