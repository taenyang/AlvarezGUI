"""Prepare a diagnosed v23 round with verified clean recordings. No teacher, GPU or training.

    .venv/bin/python scripts/rsi_reuse.py TARGET_ROUND SOURCE_ROUND [--apply]

Preview by default. --apply checkpoints a PAUSED round; review it before resuming recording.
"""
import argparse
import hashlib
import json
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from rsi_round import ASSEMBLE, CFS, Round, intervention_slots, raw_examples, validate_recording
from alvarezgui.trajectory import TrajectoryDataset, assemble, jsonl


def prepare(rnd, source_id, *, apply=False):
    row = rnd.row
    if not row or not re.fullmatch(r'rsi_[0-9a-f]{16}', rnd.round_id):
        raise ValueError('目标轮次不存在')
    if apply and rnd.dry_run:
        raise ValueError('dry-run cannot write a reuse checkpoint')
    if (row['status'] != 'DIAGNOSED' or row['recording'] or row['run_id'] or row['dataset_version']
            or row['diagnosis'].get('source_round') or not row['diagnosis'].get('same_state')
            or row['diagnosis']['stage_versions']['record'] != 12
            or not row['targets'] or any(not (t.get('gap') or '').strip() for t in row['targets'])):
        raise ValueError('需已完成诊断、未开始录制的 v23 同状态轮次')
    validate_recording(rnd.connection, row, auto_student=True)
    source = rnd.store.get(source_id)
    if (not source or source['status'] not in ('ROLLED_BACK', 'PROMOTED') or source['base_version'] != row['base_version']
            or not re.fullmatch(r'rsi_[0-9a-f]{16}', source_id)
            or source['dataset_version'] != 'teacher-rsi-' + source_id[4:12]):
        raise ValueError('来源必须是同一底座的已裁决 RSI 轮次')
    folder = CFS / source['dataset_version']
    qc = json.loads((folder / 'qc.json').read_bytes())
    if (qc['round_id'] != source_id or qc.get('source_round') or qc.get('selection') != 'raw-v1'
            or qc['base']['model'] != row['base_version'] or qc['base']['dataset_version'] != rnd.base_dataset()[0]
            or qc['output_format'] != rnd.output_format or qc.get('memory_profile') != rnd.memory_profile
            or qc.get('eval_memory_compat') != row['diagnosis'].get('eval_memory_compat')):
        raise ValueError('请选择原始录制轮；底座、回放根及协议必须一致')
    dataset = TrajectoryDataset.load(folder)
    root = (rnd.work.parent / source_id / 'recording').resolve()
    quotas = {}
    live = 0
    for t in row['targets']:
        direct = t['seeds'] - t.get('recovery_count', int(bool(t.get('recovery'))))
        slots = intervention_slots(row['diagnosis'], t, direct)
        live += len(slots)
        quotas[t['task']] = direct - len(slots)
    raw, info = {}, {}
    for item in qc['added']:
        eid, task, seed = item['episode_id'], item['task'], str(item['seed'])
        if not quotas.get(task) or item['lane'] != 'clean' or item.get('reused_from') or eid in qc['corrections']:
            continue
        teacher = item['teacher']
        state = source['recording'][task]
        if (eid != f'{task}:{seed}' or eid in raw or not seed.isdigit() or teacher not in rnd.teachers
                or int(seed) not in state['solved'] or state['seed_teacher'][seed] != teacher or state['seed_lane'][seed] != 'clean'):
            raise ValueError(f'{eid}: inconsistent teacher or recording identity')
        path = (root / teacher.replace('/', '_') / f'{task}-{seed}' / 'trajectory.jsonl').resolve()
        if not path.is_relative_to(root):
            raise ValueError(f'{eid}: outside source recording')
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        for step in rows:
            image = Path(step['image'])
            if (not step.get('episode_uid') or step['episode_uid'] != item['episode_uid'] or 'intervention' in step or not step.get('capture')
                    or image.resolve().parent != path.parent or image.with_suffix('.execution.png').resolve().parent != path.parent):
                raise ValueError(f'{eid}: not a bound, original teacher episode')
        raw[eid], info[eid] = rows, item
    kept, dropped = raw_examples(raw, rnd.replay_pool().reserved, set(quotas), plans=row['targets'],
                                 settings=rnd.choices or ASSEMBLE)
    selected = {}
    for eid in sorted(kept, key=lambda k: (bool(info[k]['mistakes']), len(kept[k]), k)):
        task = info[eid]['task']
        if quotas[task]:
            selected[eid] = kept[eid]
            quotas[task] -= 1
    if not selected:
        raise ValueError('无可复用的普通示范')
    # Reconstruct the original V2 records from raw captures, including unsupervised mistakes.
    # No replay rows, derived views or corrections are imported from the source dataset.
    combined = [dict(step, source=info[eid]['source']) for eid in selected for step in selected[eid]]
    rebuilt = assemble(raw, selected, combined, {**qc, 'replay_pool': {'selected': {}}}, {}, folder.parent, dry_run=True)
    uids = {info[eid]['episode_uid'] for eid in selected}
    if (len(uids) != len(selected) or rebuilt.episodes != [e for e in dataset.episodes if e['episode_uid'] in uids]
            or rebuilt.steps != [s for s in dataset.steps if s['episode_uid'] in uids]):
        raise ValueError('原始示范与已发布的 V2 轨迹不一致')
    report = dict(round_id=source_id, dataset_version=folder.name, manifest_sha256=qc['trajectory']['manifest_sha256'],
                  episodes=len(selected), tasks=len({info[k]['task'] for k in selected}), rows=len(combined),
                  clean_remaining=sum(quotas.values()), intervention_slots=live, excluded=dict(Counter(dropped.values())))
    if apply:
        checkpoint(rnd, raw, selected, info, report)
    return report


def checkpoint(rnd, raw, selected, info, report):
    progress = {}
    dest = rnd.work / 'recording'
    rnd.work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=rnd.work) as tmp:
        staging = Path(tmp) / 'recording'
        for eid in selected:
            item = info[eid]
            task, seed, teacher = item['task'], item['seed'], item['teacher']
            subdir = Path(teacher.replace('/', '_')) / f'{task}-{seed}'
            target = staging / subdir
            target.mkdir(parents=True)
            copies = []
            for step in raw[eid]:
                image = Path(step['image'])
                name = f"{step['step_id']:03d}.png"
                shutil.copyfile(image, target / name)
                if step['capture']['match'] != 'exact':
                    shutil.copyfile(image.with_suffix('.execution.png'), (target / name).with_suffix('.execution.png'))
                copies.append(dict(step, image=str(dest / subdir / name)))
            data = jsonl(copies).encode()
            (target / 'trajectory.jsonl').write_bytes(data)
            state = progress.setdefault(task, dict(solved=[], failed_seeds=[], teachers={}, seed_lane={},
                                                    seed_teacher={}, reused={}))
            state['solved'].append(seed)
            state['seed_lane'][str(seed)] = 'clean'
            state['seed_teacher'][str(seed)] = teacher
            state['reused'][str(seed)] = hashlib.sha256(data).hexdigest()
            state['teachers'][teacher] = state['teachers'].get(teacher, 0) + 1
        with rnd.connection.transaction():
            current = rnd.store.get(rnd.round_id, lock=True)
            if current != rnd.row or dest.exists():
                raise ValueError('轮次或录制目录已变更，停止导入')
            (staging / 'PAUSE').touch()
            rnd.store.update(rnd.round_id, status='PAUSED', recording=progress,
                             diagnosis={**current['diagnosis'], 'clean_reuse': report},
                             note=f"已复用 {len(selected)} 条普通示范，待确认后恢复录制；同状态名额未扣减")
            staging.rename(dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target')
    parser.add_argument('source')
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    rnd = Round(args.target, dry_run=not args.apply)
    with rnd.connection:
        if not rnd.connection.execute('SELECT pg_try_advisory_lock(hashtext(%s)) AS ok', (args.target,)).fetchone()['ok']:
            raise SystemExit('轮次正在执行，请等待诊断结束')
        rnd.row = rnd.store.get(args.target)
        print(json.dumps(prepare(rnd, args.source, apply=args.apply), ensure_ascii=False, indent=2))
