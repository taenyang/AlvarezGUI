"""Offline only: validate AndroidWorld device ledgers, assemble local device and joint V2 candidates."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
from html import escape
import json
from pathlib import Path
import shutil
import tempfile

from alvarezgui.config import canonical_backend
from alvarezgui.node_agent.android_world_tasks import DOCKER_TASKS, official_max_steps
from alvarezgui.policy_training import load_dataset, validate_rows
from alvarezgui.rsi_policy import POLICY
from alvarezgui.sft_plan import make_plan
from alvarezgui.trajectory import FORMAT, TrajectoryDataset, assemble
from build_teacher_dataset import load
from review_replay import inspect_steps, route_key
from rsi_quality import _validate, raw_examples
from rsi_replay import ReplayPool, load_pool
from alvarezgui.skill_buckets import family, bucket

ROOT = Path(__file__).resolve().parents[1]
BASE = Path('/home/alvarez-datasets/teacher-clean-skills-v1')
TEACHER = 'gpt-6.3-astra'


def read_ledgers(directories, historical):
    raw, records, logs, usage = {}, {}, [], Counter()
    for directory in directories:
        plan = json.loads((directory / 'plan.json').read_bytes())
        if not plan.keys() <= DOCKER_TASKS:
            raise ValueError('non-device task in pilot')
        for task, seeds in plan.items():
            ledger = directory / task / 'audit.jsonl'
            if not ledger.exists():
                continue
            for item in map(json.loads, ledger.read_bytes().splitlines()):
                seed = item['seed']
                work = (directory / task / item['work']).resolve(strict=True)
                if (work.parent != directory / task or task != item['task'] or seed not in seeds):
                    raise ValueError('unexpected attempt identity')
                eid = f'{task}:{seed}'
                result = work / 'results.jsonl'
                if result.is_file():
                    stats = json.loads(result.read_bytes().splitlines()[-1])
                    if (stats['task'], stats['seed'], stats['model'], canonical_backend(stats['runtime_backend'])) != (task, seed, TEACHER, 'emulator'):
                        raise ValueError('unexpected recorder metadata')
                    for entry in stats['usage']:
                        usage.update({k: v for k, v in entry.items() if type(v) is int})
                else:
                    stats = {}
                logs.append(dict(task=task, seed=seed, accepted=item['accepted'], end=item['end'],
                                 work=item['work'], reject=item.get('reject'), stale=item['stale']))
                if not item['accepted']:
                    continue
                if (eid in raw or item['infra'] or item['end'] != 'done' or not stats.get('solved')
                        or any(stats[k] for k in ('invalid_actions', 'action_failed', 'thought_truncated'))):
                    raise ValueError(f'inconsistent attempt: {eid}')
                rows = load(work / TEACHER)[eid]
                targets, digest = _validate(eid, rows)
                if (len(rows) != stats['steps'] or len(rows) != item['steps'] or len(targets) != item['targets']
                        or digest.hex() != item['digest'] or rows[-1]['reward']['total'] != 1
                        or any('intervention' in r for r in rows)
                        or any(not Path(r['image']).resolve().is_relative_to(work) for r in rows)):
                    raise ValueError(f'failed independent readback: {eid}')
                raw[eid] = rows
                records[eid] = dict(task=task, seed=seed, episode_id=eid, attempt=item['work'],
                                    steps=len(rows), targets=len(targets), budget=official_max_steps(task),
                                    mistakes=[x['step_id'] for x in rows if x.get('mistake')],
                                    teacher=TEACHER, lane='clean', runtime_backend='emulator', student_prefix_steps=0)
    if not raw:
        raise ValueError('no admitted trajectories')
    chosen, dropped = raw_examples(raw, historical, set(DOCKER_TASKS))
    if dropped:
        raise ValueError(f'RSI rejected trajectories: {dropped}')
    return raw, chosen, records, logs, usage


def label_device(ds, records, root):
    groups = defaultdict(list)
    for s in ds.steps:
        groups[s['episode_uid']].append(s)
    by_uid = {s['step_uid']: s for s in ds.sampling}
    for ep in ds.episodes:
        task = ep['task_name']
        steps = groups[ep['episode_uid']]
        record = records[ep['legacy_episode_id']]
        record.update(route=route_key(task, steps), goal_sha256=hashlib.sha256(ep['goal'].encode()).hexdigest(),
                      flags=[], actions=[s['decision']['action']['type'] for s in steps])
        if canonical_backend(ep['runtime_backend']) != 'emulator' or not ep['outcome']['success']:
            raise ValueError('missing official device grade')
        for step, hint in zip(steps, inspect_steps(steps, task, root), strict=True):
            if not hint['target']:
                continue
            sample = by_uid[step['step_uid']]
            tags = {family(task), *hint['skills']}
            category, reason = bucket(task, hint['action'], tags, hint['kind'] == 'recovery')
            if category == 'correction' or sample['weight'] != 1:
                raise ValueError('unexpected intervention weighting')
            sample.update(sft_bucket=category, curriculum=dict(skills=sorted(tags), reason=reason))
            flags = list(hint['flags'])
            if hint['action']['type'] == 'wait' and step['outcome']['screen_changed'] is False:
                flags.append('unchanged_wait')
            if flags:
                record['flags'].append(dict(step_id=hint['step_id'], flags=flags))


def render(ds, records, raw):
    page = ['''<!doctype html><meta charset="utf-8"><title>设备示范复核</title>
<style>body{font:16px system-ui;max-width:1100px;margin:auto;padding:20px;color:#213549;background:#fafbfd}summary{cursor:pointer;padding:12px;background:white;border:1px solid #ced9df;border-radius:6px;margin:10px auto}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px}article{background:white;padding:10px;border:1px solid #dbe4ea;overflow-wrap:anywhere;border-radius:6px}img{width:100%;max-width:260px}.check{background:#fff1d5}</style>
<h1>设备示范 · 本地候选</h1><p>仅供本机复核，含模拟数据。图片为动作前画面，黄色为历史步或程序提醒。未经过独立视觉审核。</p>''']
    for ep in ds.episodes:
        eid = ep['legacy_episode_id']
        record = records[eid]
        flags = {x['step_id']: x['flags'] for x in record['flags']}
        page.append(f'<details><summary>{escape(eid)} · {record["steps"]}/{record["budget"]} 步 · {record["targets"]} 目标</summary><p>{escape(ep["goal"])}</p><section>')
        for s in raw[eid]:
            i = s['step_id']
            label = '仅历史' if s.get('mistake') else ', '.join(flags.get(i, []))
            css = 'check' if label else 'ok'
            path = Path(s['image']).resolve(strict=True)
            src = escape(path.as_uri())
            page.append(f'<article class="{css}">#{i} {escape(label)} · {escape(s["capture"]["match"])}<br>'
                        f'<a href="{src}"><img src="{src}" loading="lazy"></a><p>{escape(s["thought"])}</p>'
                        f'<code>{escape(s["conversations"][-1]["content"])}</code>')
            if s['capture']['match'] != 'exact':
                path = path.with_suffix('.execution.png').resolve(strict=True)
                page.append(f'<p><a href="{escape(path.as_uri())}">执行前对照</a></p>')
            page.append('</article>')
        page.append('</section></details>')
    return '\n'.join(page)


def save(ds, folder, qc, final_root):
    rows = ds.export(final_root)
    validate_rows(rows, FORMAT, 'sft')
    qc['rows'] = len(rows)
    files = ds.files(qc, rows)
    files['qc.json'] = json.dumps(qc, ensure_ascii=False, indent=2)
    for name, text in files.items():
        (folder/name).write_text(text)
    reloaded = TrajectoryDataset.load(folder)
    reloaded.verify_images(folder.parent)
    if reloaded.export(final_root) != list(map(json.loads, (folder/'train.jsonl').read_bytes().splitlines())):
        raise ValueError('training export drift')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='new local directory directly under var/')
    parser.add_argument('ledgers', type=Path, nargs='+')
    args = parser.parse_args()
    out = args.out.absolute()
    if out.parent != ROOT/'var' or out.exists() or out.is_symlink():
        parser.error('choose an unused direct child of var/')
    base = TrajectoryDataset.load(BASE)
    base.verify_images(BASE.parent)
    old = base.export(BASE.parent)
    if old != load_dataset(BASE/'train.jsonl'):
        raise ValueError('historical projection changed')
    pool = load_pool(BASE.parent, BASE.name, old)
    raw, chosen, records, logs, usage = read_ledgers([p.resolve(strict=True) for p in args.ledgers], pool.sources)
    extras = [dict(r, source='gpt-teacher') for rows in chosen.values() for r in rows]
    with tempfile.TemporaryDirectory(dir=out.parent, prefix='.device-build-') as temp:
        stage = Path(temp)/out.name
        stage.mkdir(mode=0o700)
        qc = dict(dataset_version='devices', round_id='device-pilot', policy_version=POLICY['version'],
                  base=dict(model=None, dataset_version=None), selection='raw-v1', added=list(records.values()),
                  corrections={}, replay_pool={'selected':{}}, output_format=FORMAT, candidate_only=True)
        devices = assemble(raw, chosen, extras, qc, {}, stage)
        label_device(devices, records, stage)
        new = save(devices, stage/'devices', qc, out)
        for a,b in zip(extras,new,strict=True):
            if any(a.get(k)!=b.get(k) for k in ('id','history','conversations','reward','runtime_backend','done')):
                raise ValueError('device projection changed')
        staged = [{**row, 'image': str(stage / Path(row['image']).relative_to(out))} for row in new]
        check = ReplayPool()
        check.add('devices', staged, qc)
        if check.episodes.keys() != raw.keys():
            raise ValueError(check.rejected)
        merged = deepcopy(base)
        folder = stage/'mixed'
        folder.mkdir()
        shutil.copytree(BASE/'images', folder/'images')
        for s in merged.steps:
            obs = s['observation']; obs['path'] = str(Path('mixed') / Path(obs['path']).relative_to(BASE.name))
        more = deepcopy(devices)
        for s in more.steps:
            obs = s['observation'];name = Path(obs['path']).name
            src = stage/obs['path'];dst = folder/'images'/name
            if dst.exists() and src.read_bytes() != dst.read_bytes():
                raise ValueError('image conflict')
            if not dst.exists():shutil.copyfile(src,dst)
            obs['path'] = str(Path('mixed')/'images'/name)
        merged.episodes.extend(more.episodes); merged.steps.extend(more.steps); merged.sampling.extend(more.sampling)
        mixed_qc = dict(qc, dataset_version='mixed', base=dict(model=None, dataset_version=BASE.name), replay_rows=len(old),
                        replay_pool={'selected':pool.sources, 'lineage':pool.lineage, 'eligible':len(pool.episodes),
                                     'tasks':len(pool.shortest), 'missing_tasks':[], 'excluded':{}})
        rows = save(merged,folder,mixed_qc,out)
        for a,b in zip(old+new,rows,strict=True):
            if b != dict(a, image=str(out/'mixed/images'/Path(a['image']).name)):
                raise ValueError('mixed dataset drift')
        config = json.loads((ROOT/'docs/clean-joint-skills.json').read_bytes())
        preview = make_plan(rows, config, epochs=3, batch_size=1, gradient_accumulation=32, seed=42,
                            shuffle=True, learning_rate=5e-5).summary
        summary = dict(teacher=TEACHER, device_episodes=len(raw), device_steps=len(devices.steps), device_targets=len(new),
                       devices=Counter(x['task']for x in records.values()), by_task=Counter(r['group_id']for r in new),
                       distinct_goals=len({x['goal_sha256']for x in records.values()}), roles=Counter(s['sft_bucket']for s in devices.sampling),
                       captures=Counter(x['capture']['match'] for ss in raw.values() for x in ss),
                       attempts=Counter(x['end']for x in logs), rejected=[x for x in logs if not x['accepted']], usage=usage,
                       episodes=list(records.values()), mixed_episodes=len(merged.episodes), mixed_targets=len(rows),
                       mixed_tasks=len({r['group_id']for r in rows}), preview=preview)
        (stage/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
        (stage/'review.html').write_text(render(devices,records,raw))
        if out.exists() or out.is_symlink():raise FileExistsError(out)
        stage.rename(out)
    for sub, expected in [('devices',new),('mixed',rows)]:
        if load_dataset(out/sub/'train.jsonl')!=expected:raise ValueError('final readback failed')
    print({k:v for k,v in summary.items() if k not in ('episodes','preview','rejected')})


if __name__=='__main__':main()
