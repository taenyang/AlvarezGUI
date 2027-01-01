"""Native Android RSI recorder/assembler. Never convert a legacy teacher trajectory."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import random
import shutil
import tempfile
import uuid

from alvarezgui import native_tools as nt, rsi_audit, rsi_native as native
from alvarezgui.node_agent.android_world_tasks import runtime_for_task, TRAIN_SEEDS, NOOP_EVAL_TASKS
from alvarezgui.policy_training import check_memory_target
from alvarezgui.registry import ANDROID_SFT_SCHEMA, DatasetRequest, RegistryStore
from alvarezgui.rsi_policy import ASSEMBLE, POLICY, excluded_seed
from alvarezgui.rsi_recipe import generate_recipe


def _line(data):
    return json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n'


def prepare(rnd, checkpoint):
    from tokenizers import Tokenizer
    import record_v7_native as recorder
    if not checkpoint or not (checkpoint / 'tokenizer.json').is_file():
        raise ValueError('V7 录制缺少所选底座分词器')
    if not set(rnd.teachers) <= set(recorder.pilot.TEACHERS):
        raise ValueError('V7 录制教师未获批准')
    # One process per round. Never change the status of the original recording campaign.
    recorder.ROOT = rnd.work / 'recording'
    rnd.native_tokenizer = Tokenizer.from_file(str(checkpoint / 'tokenizer.json'))


def attempt(rnd, task, seed, out, rules, trial, retry):
    if (seed not in TRAIN_SEEDS or excluded_seed(seed) or task in NOOP_EVAL_TASKS
            or f'{task}:{seed}' in rnd.replay_pool().reserved):
        raise ValueError('V7 录制不能复用留出、评测或历史 seed')
    if rnd.dry_run:
        return dict(task=task, seed=seed, end='dry_run', solved=True, model=rnd.teachers[0])
    import record_v7_native as recorder
    folder = out / 'attempts' / f'{task}-{seed}-{uuid.uuid4().hex}'
    # Per-seed attempt and fresh-sandbox retry are independent; infrastructure cannot consume a seed.
    teacher = rnd.teachers[retry % len(rnd.teachers)]
    if not rules:
        raise ValueError('missing native teacher guidance')
    meta = recorder.record_one('android', task, trial, {task: [seed] * 3}, None, rnd.native_tokenizer,
                               folder, teacher, guidance=rules)
    if meta.get('guidance_sha256') != rsi_audit.fingerprint(rules):
        raise ValueError('native guidance binding changed')
    result = dict(task=task, seed=seed, attempt=folder.name, model=teacher, solved=meta['accepted'])
    if not meta['accepted']:
        if meta.get('fatal'):
            raise RuntimeError(f"V7 recorder failed: {meta['error']}")
        end = 'rejected'
        if meta.get('infra'):
            # Gateway outages must pause, never retire the seed as a broken sandbox.
            end = 'gateway_failed' if meta['error'] in ('GatewayError', 'ConnectionError') else 'recorder_failed'
        return dict(result, end=end, error=meta.get('error'))
    recorder.verify_accepted(folder, meta, rnd.native_tokenizer)
    # Console-only playback projection. Never read this file as training evidence.
    preview = out / 'native' / f'{task}-{seed}'
    preview.mkdir(parents=True, exist_ok=True)
    tmp = preview / '.trajectory.tmp'
    with tmp.open('w') as stream:
        for row in map(json.loads, (folder / 'native.jsonl').read_bytes().splitlines()):
            decision = json.loads(row['turn']['content'])
            stream.write(_line(dict(episode_id=f'{task}:{seed}', instruction=row['instruction'], image=row['image'],
                step_id=row['step_id'], thought=row['thought'], memory=row['memory'], memory_update=decision['memory'],
                conversations=[dict(role='assistant', content=nt.render(row['turn']))])))
    tmp.replace(preview / 'trajectory.jsonl')
    return dict(result, end='solved', digest=meta['digest'], guidance_sha256=meta['guidance_sha256'])


def _collect(rnd, dest, settings):
    from v7_native_export import export_episode
    from rsi_guidance import seed_plan
    targets = {t['task']: t for t in rnd.row['targets']}
    pool = rnd.replay_pool()
    folder = (rnd.work / 'recording/attempts').resolve()

    def signature(rows):
        return tuple((r['instruction'], r['image_sha256'], nt.completion(r)) for r in rows)

    seen = {signature(rows) for rows in pool.episodes.values()}
    new, added, dropped = [], [], []
    for task, state in sorted(rnd.row['recording'].items()):
        if task not in targets or state['runtime_backend'] != runtime_for_task(task):
            raise ValueError('V7 录制任务或环境与本轮不符')
        count = 0
        allowed, preview = seed_plan(targets[task], state['solved']) if state['solved'] else ([], {})
        for seed in state['solved']:
            eid = f'{task}:{seed}'
            if preview.get('required') and seed not in allowed:
                dropped.append(dict(episode_id=eid, reason='training subtype mismatch'))
                continue
            record = state['native'][str(seed)]
            source = (folder / record['attempt']).resolve()
            if source.parent != folder or eid in pool.reserved:
                raise ValueError('V7 轨迹来源越界或重复')
            meta = json.loads((source / 'result.json').read_bytes())
            if (meta['platform'] != 'android' or meta['skill'] != task or meta['seed'] != seed
                    or meta['accepted'] is not True or meta['digest'] != record['digest']
                    or meta.get('guidance_sha256') != record['guidance_sha256']
                    or record['guidance_sha256'] != rsi_audit.fingerprint(rnd.teacher_rules(targets[task])['rules'])
                    or meta['teacher'] != state['seed_teacher'][str(seed)] or meta['teacher'] not in rnd.teachers):
                raise ValueError('V7 已验收原始录制发生变化')
            if count + meta['steps'] > settings['max_new_rows_per_task']:
                dropped.append(dict(episode_id=eid, reason='whole episode exceeds per-task cap'))
                continue
            # Export must operate solely on the original, already accepted teacher reviews.
            if any(not (source / 'review' / f'{i}.json').is_file() for i in range(meta['steps'])):
                raise ValueError('missing native review cache; not authorized to re-label')
            episode = export_episode(source, meta, dest, rnd.native_tokenizer)
            if len(episode) != meta['steps'] or set(native.validate_rows_native(episode)) != {eid}:
                raise ValueError('V7 新增训练样本与原生录制不一致')
            raw = list(map(json.loads, (source / 'native.jsonl').read_bytes().splitlines()))
            for i, (x, row) in enumerate(zip(raw, episode, strict=True)):
                if (x['step_id'] != i or x['context_only'] or row['step_id'] != i
                        or row['conversations'][-1] != x['turn'] or row['history'] != x['history']
                        or row['image_sha256'] != x['input_sha256'] or row['memory'] != x['memory']):
                    raise ValueError('V7 录制导出改变审核决策')
            key = signature(episode)
            if key in seen:
                dropped.append(dict(episode_id=eid, reason='exact duplicate demonstration'))
                continue
            seen.add(key)
            new.extend(episode)
            count += len(episode)
            added.append(dict(episode_id=eid, task=task, seed=seed, rows=len(episode), teacher=meta['teacher'],
                              digest=meta['digest'], guidance_sha256=meta['guidance_sha256'],
                              runtime_backend=state['runtime_backend'], lane='clean',
                              source=episode[0]['source'], round=rnd.round_id, mistakes=[]))
    if not new:
        raise ValueError('没有通过原生 V7 逐步审核的完整轨迹')
    return new, added, dropped


def _relocate(rows, dest, published):
    """Deduplicate only image bytes. Decision checksums are path-independent, not ID-independent."""
    images = dest / 'frames'
    images.mkdir()
    copied = set()
    for row in rows:
        relocated = []
        for path, digest in zip([*row['history_images'], row['image']],
                                [*row['history_image_sha256'], row['image_sha256']], strict=True):
            name = digest + '.png'
            if digest not in copied:
                shutil.copyfile(path, images / name)
                if native.sha(images / name) != digest:
                    raise ValueError('V7 screenshot changed during assembly')
                copied.add(digest)
            relocated.append(str(published / 'images' / name))
        row['history_images'], row['image'] = relocated[:-1], relocated[-1]
    # Only newly exported staging files; never touch source episodes.
    if (dest / 'images').exists():
        shutil.rmtree(dest / 'images')
    images.rename(dest / 'images')


def _publish(staging, target):
    # Idempotent retries may reuse only an identical complete release; never overwrite another round.
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=target.parent, prefix='.rsi-v7-') as tmp:
            staged = Path(tmp) / target.name
            shutil.copytree(staging, staged)
            if target.exists():
                raise FileExistsError(target)
            staged.rename(target)
    for f in ('manifest.json', 'train.jsonl', 'sampling.jsonl', 'qc.json'):
        if native.sha(staging / f) != native.sha(target / f):
            raise ValueError('V7 已发布数据与本轮不同，拒绝覆盖')


def build(rnd, data_root, cfs_root):
    if rnd.dry_run:
        print('DRY native V7: no teacher, publication or training')
        return
    from alvarezgui.rsi import validate_recording
    validate_recording(rnd.connection, rnd.row)
    from alvarezgui.h800_launcher import cfs_checkpoint
    model = RegistryStore(rnd.connection).get_model_version(rnd.row['base_version'])
    prepare(rnd, cfs_checkpoint(model['checkpoint_uri']))
    rnd.set(status='REVIEWING', note='复核 V7 原生工具调用、逐步审核证据与全部历史帧')
    base_name, _ = rnd.base_dataset()
    pool = rnd.replay_pool()
    settings = rnd.choices or ASSEMBLE
    version = 'rsi-v7-android-' + rnd.round_id.removeprefix('rsi_')
    dest = cfs_root / version
    diagnosis = dict(rnd.row['diagnosis'])
    with tempfile.TemporaryDirectory(dir=rnd.work, prefix='native-build-') as tmp:
        staging = Path(tmp)
        new, added, dropped = _collect(rnd, staging, settings)
        covered = {e['task'] for e in added}
        targets = {t['task'] for t in rnd.row['targets']}
        coverage = rnd.check_partial_coverage(covered)
        rnd.set(status='BUILDING', note='V7 新增轨迹与同协议原始回放组装')
        replay, report = pool.sample(rnd.round_id, history=diagnosis.get('protection_history'), targets=targets,
                                     new_rows=len(new), settings=settings)
        if not replay:
            raise ValueError('V7 回放池为空')
        rows = new + replay
        for r in rows:
            check_memory_target(r, rnd.native_tokenizer)
        random.Random(0).shuffle(rows)
        _relocate(rows, staging, dest)
        native.validate_rows_native(rows, verify_images=False)
        new_ids = {r['id'] for r in new}
        samples = [dict(sample_id=r['id'], step_uid=r['id'], role='new_demo' if r['id'] in new_ids else 'replay')
                   for r in rows]
        reviewers = {r['transition_annotation']['review']['model'] for r in new}
        if reviewers != {POLICY['visual_review']['teacher']}:
            raise ValueError('V7 录制复审人不符合本轮政策')
        qc = dict(dataset_version=version, round_id=rnd.round_id, selection=native.SELECTION, output_format=nt.ANDROID,
                  schema_version=ANDROID_SFT_SCHEMA, max_new_rows_per_task=settings['max_new_rows_per_task'],
                  visual_review=dict(teacher=next(iter(reviewers)), episodes={e['episode_id']: e['digest'] for e in added}),
                  policy_version=POLICY['version'], stage_versions=POLICY['stage_versions'], strategy=rnd.strategy,
                  source_eval=rnd.row['prev_eval_id'], audit_revision=rsi_audit.REVISION,
                  base=dict(model=rnd.row['base_version'], dataset_version=base_name, rows=len(replay),
                            manifest_sha256=native.sha(cfs_root / base_name / 'manifest.json')),
                  episodes=len(added), rows=len(rows), new_rows=len(new), replay_rows=len(replay),
                  added=added, dropped=dropped, replay_pool=report, replay_fraction=settings['replay_fraction'],
                  uncovered_targets=sorted(targets-covered), partial_coverage=coverage,
                  new_rows_by_task=dict(Counter(t['task'] for t in added for _ in range(t['rows']))),
                  new_episodes_by_task=dict(Counter(t['task'] for t in added)), gate3=None, **native.CONTRACT)
        if not diagnosis.get('recipe'):
            auto = generate_recipe(diagnosis['recipe_inputs'], rows, len(new))
            if diagnosis.get('auto_recipe') not in (None, auto):
                raise ValueError('V7 自动配方与已冻结计划不一致')
            diagnosis['auto_recipe'] = qc['auto_recipe'] = auto
        (staging / 'train.jsonl').write_text(''.join(map(_line, rows)))
        (staging / 'sampling.jsonl').write_text(''.join(map(_line, samples)))
        (staging / 'qc.json').write_text(_line(qc))
        manifest = dict(dataset_version=version, platform='android', file='train.jsonl', mode='teacher', reviewed=True,
                        complete=True, sample_count=len(rows), output_format=nt.ANDROID, **native.CONTRACT,
                        sha256={k: native.sha(staging/k) for k in ('train.jsonl', 'sampling.jsonl', 'qc.json')})
        (staging / 'manifest.json').write_text(_line(manifest))
        diagnosis['review_sha256'] = native.sha(staging / 'manifest.json')
        rnd.refresh()
        _publish(staging, dest)
        native.release(dest, rows, diagnosis['review_sha256'])
        _publish(staging, data_root / version)
        for img in (staging / 'images').glob('*.png'):
            if native.sha(data_root / version / 'images' / img.name) != img.stem:
                raise ValueError('local V7 release image mismatch')
        request = DatasetRequest(dataset_version=version, source=(data_root / version / 'train.jsonl').as_uri(),
                                 schema_version=ANDROID_SFT_SCHEMA, output_format=nt.ANDROID, sample_count=len(rows))
        with rnd.connection.transaction():
            store = RegistryStore(rnd.connection)
            prior = next((r for r in store.list_datasets() if r['dataset_version'] == version), None)
            if not prior:
                store.register_dataset(request)
            elif any(prior[k] != v for k, v in request.model_dump().items()):
                raise ValueError('V7 数据集注册已存在且不同')
            rnd.set(status='BUILT', dataset_version=version, diagnosis=diagnosis, note=None)


def verify_training(rnd, qc, directory, local):
    for f in ('manifest.json', 'train.jsonl', 'sampling.jsonl', 'qc.json'):
        if native.sha(local / f) != native.sha(directory / f):
            raise ValueError('local and CFS V7 releases differ')
    rows = list(map(json.loads, (directory / 'train.jsonl').read_bytes().splitlines()))
    expected = rnd.row['diagnosis'].get('review_sha256')
    if (not expected or qc['selection'] != native.SELECTION or qc.get('audit_revision') != rsi_audit.REVISION
            or qc.get('source_eval') != rnd.row['prev_eval_id']):
        raise ValueError('missing native V7 review binding')
    _, parent = native.release(directory, rows, expected)
    name, _ = rnd.base_dataset()
    if (parent['dataset_version'] != name or parent['manifest_sha256'] !=
            native.source_binding(rnd.connection, rnd.row['base_version'], name)):
        raise ValueError('native RSI base release changed')
