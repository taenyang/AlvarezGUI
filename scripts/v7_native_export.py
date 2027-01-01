"""Offline native teacher export shared by both RSI lanes. No label generation."""
import json
from pathlib import Path

from alvarezgui import native_tools as nt, policy_training as training, tool_review, transition as tr, working_memory as wm
from alvarezgui.osworld_quality import require
from alvarezgui.policy_output import policy_instruction

if __package__:
    from . import record_v7_native as recorder
else:
    import record_v7_native as recorder


def export_episode(folder: Path, meta: dict, dest: Path, tok) -> list[dict]:
    folder = folder.resolve()
    b = recorder.pilot
    platform, skill, seed = meta['platform'], meta['skill'], meta['seed']
    fmt = {'android': nt.ANDROID, 'desktop': nt.DESKTOP}[platform]
    require(meta['accepted'] is True and meta['teacher'] in b.TEACHERS and
            json.loads((folder/'result.json').read_bytes(), object_pairs_hook=b.unique) == meta,
            'not an accepted native recording')
    if platform == 'android':
        aw = recorder.aw
        require(skill in aw.SUPPORTED_TASKS and skill not in aw.NOOP_EVAL_TASKS and seed in aw.TRAIN_SEEDS
                and not recorder.excluded_seed(seed) and f'{skill}:{seed}' not in recorder.POLICY['reserved_holdout']
                and meta['steps'] <= aw.official_max_steps(skill), 'reserved Android recording')
    data = [json.loads(line, object_pairs_hook=b.unique) for line in (folder/'native.jsonl').read_bytes().splitlines()]
    require(data and len(data) == meta['steps'] and b.digest(data) == meta['digest'], 'native recording changed')
    episode = f'{platform}:{skill}:{seed}'
    frames, history, rows, hashes = [], [], [], []
    memory = {}
    for i, x in enumerate(data):
        frame = folder/f'{i:03d}.png'
        require(x['step_id'] == i and Path(x['image']).resolve() == frame and x['instruction'] == data[0]['instruction']
                and x['memory'] == memory and type(x['context_only']) is bool, 'invalid native frame or memory chain')
        b.checked(frame, x['input_sha256'])
        if platform == 'desktop':
            actual = folder/f'{i:03d}-execution.png'
            b.checked(actual if actual.exists() else frame, x['execution_sha256'])
        if x['context_only']:
            require(platform == 'desktop' and not rows and not x['done'] and not x['memory_after'], 'invalid context')
            history.append(x['action'])
        else:
            require(x['history'] == history[-wm.WINDOW:] and x['teacher'] == meta['teacher'] and x['output_format'] == fmt
                    and x['allow_open_app'] == (platform == 'android' and recorder.aw.runtime_for_task(skill) == 'firecracker'),
                    'changed teacher, action space or history')
            history.append(dict(x['action'], thought=x['thought'], transition=x['transition']))
            rows.append(i)
        memory = x['memory_after']
    # Require the original cached verdict for every action. Rebuild the review key from the
    # exact visible frames, history, metadata and decision, never invoking a teacher on a miss.
    recorder.verify_accepted(folder, meta, tok)
    images = dest.resolve()/'images'/meta['digest']
    images.mkdir(parents=True, exist_ok=True)
    targets = []
    for i, x in enumerate(data):
        image = images/f'{i:03d}.png'
        blob = b.checked(folder/image.name, x['input_sha256'])
        if image.exists():
            require(not image.is_symlink() and image.read_bytes() == blob, 'conflicting native image')
        else:
            with image.open('xb') as out:
                out.write(blob)
        past, digests = frames[-tr.FRAMES:], hashes[-tr.FRAMES:]
        frames.append(str(image))
        hashes.append(x['input_sha256'])
        if x['context_only']:
            continue
        raw = (folder/'review'/f'{i}.json').read_bytes()
        verdict = json.loads(raw, object_pairs_hook=b.unique)
        request, model = verdict['key'], x['teacher']
        require(verdict['model'] == b.REVIEWER and verdict['value']['keep'] is True and
                verdict['checksum'] == b.digest([request, verdict['model'], verdict['value']]), 'bad native review')
        prompt = policy_instruction(x['instruction'], fmt, x['history'], memory=x['memory'], memory_profile=wm.PATCH,
                                    allow_open_app=x['allow_open_app'])
        row = dict(id=f'{episode}:{i}', episode_id=episode, group_id=episode, step_id=i, source='native-v7-teacher',
                   image=str(image), image_sha256=hashes[-1], history_images=past, history_image_sha256=digests,
                   visual_views=tr.VIEWS, output_format=fmt, tool_revision=nt.REVISION, instruction=x['instruction'],
                   memory_profile=wm.PATCH, memory=x['memory'], history_steps=wm.WINDOW, history=x['history'],
                   allow_open_app=x['allow_open_app'], done=x['done'],
                   reward=dict(total=x['reward']['total'], success=x['reward']['success']),
                   conversations=[dict(role='user', content=prompt), x['turn']])
        if platform == 'android':
            row['app_image'] = f'android_world:{skill}:{seed}'
        target = nt.target(row)
        require(target['transition'] == x['transition'], 'changed teacher transition')
        audit = dict(model=verdict['model'], prompt=b.digest(recorder.AUDIT), keep=True, reason=verdict['value']['reason'],
                     native_request=request, native_checksum=verdict['checksum'], review_sha256=b.sha(raw))
        row['transition_annotation'] = dict(source='teacher', request=request, model=model, review=audit,
            checksum=b.digest([request, model, target['transition'], audit]))
        field = tool_review.required_field(target)
        if field:
            key, value = tool_review.evidence_key(row, target), target[field]
            row['decision_annotation'] = dict(request=key, model=model, review=audit, field=field, value=value,
                                              checksum=b.digest([key, model, field, value, audit]))
        training.check_memory_target(row, tok)
        targets.append(row)
    require(targets and targets[-1]['done'], 'missing native terminal')
    training.validate_rows(targets, fmt, 'sft')
    tool_review.require_reviewed(targets)
    tr.verify_hashes(targets)
    return targets
