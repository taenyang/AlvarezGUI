"""Read-only dual-platform V6/V7 baseline preflight. No deployment, training or evaluation submission."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

from alvarezgui import transition as tr, working_memory as wm, native_tools as nt, tool_review
from alvarezgui.console_store import EvaluationRequest
from alvarezgui.model import InferenceRequest
from alvarezgui.model_service import serving_input, parse_served_action
from alvarezgui.osworld_rsi import task_set, save
from alvarezgui.policy_training import validate_rows
from alvarezgui.rsi import EVAL_TASKS


def evaluation(platform, control, candidate, version='V6'):
    if platform not in ('android', 'desktop') or control == candidate:
        raise ValueError('expected a platform and two distinct merged model versions')
    android = platform == 'android'
    models = [control, candidate]
    tasks = EVAL_TASKS if android else task_set()
    if len(tasks) != (116 if android else 347) or len({r['app_image'] for r in tasks}) != len(tasks):
        raise ValueError('task catalog drift')
    body = dict(name=f'{version} full · {platform} · paired system baseline', model_versions=models,
                home_open_app_versions=models if android else [], tasks=tasks,
                trials_per_task=4 if android else 1, max_steps=5 if android else 50,
                step_budget='official' if android else 'fixed', temperature=0., seed=0,
                accelerator='h800', runtime_backend='auto' if android else 'osworld', output_format=None)
    EvaluationRequest.model_validate(body)
    return body


def replay(directory, platform, tokenizer):
    manifest = json.loads((directory/'manifest.json').read_bytes())
    fmt = manifest['output_format']
    legacy = tr.ANDROID if platform == 'android' else tr.DESKTOP
    if manifest['platform'] != platform or nt.VIEWS_FORMAT.get(fmt, fmt) != legacy or manifest.get('limit') is not None:
        raise ValueError('wrong or incomplete source')
    if fmt in nt.SPACES and (manifest.get('tool_revision') != nt.REVISION or manifest.get('complete') is not True):
        raise ValueError('incomplete or obsolete V7 candidate')
    if manifest['file'] not in ('targets.jsonl', 'train.jsonl'):
        raise ValueError('unexpected candidate file')
    raw = (directory/manifest['file']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest['sha256']:
        raise ValueError('candidate changed')
    rows = list(map(json.loads, raw.splitlines()))
    if len(rows) != manifest['sample_count']:
        raise ValueError('row count mismatch')
    validate_rows(rows, fmt, 'sft')
    if fmt in nt.SPACES:
        tool_review.require_reviewed(rows)
    tr.verify_hashes(rows)
    sizes, outcomes, frames = [], Counter(), Counter()
    for row in rows:
        # JSONB can reorder keys; replay the canonical wire history after a sorted round trip.
        history = json.loads(json.dumps(row['history'], sort_keys=True))
        request = InferenceRequest(request_id=row['id'], model_version='offline', instruction=row['instruction'],
                                   image_uri=Path(row['image']).as_uri(), memory=row['memory'], history=history,
                                   history_image_uris=[Path(p).as_uri() for p in row['history_images']],
                                   action_space=platform, allow_open_app=row.get('allow_open_app',False))
        prompt, budget = serving_input(request, fmt, evaluation=True, history_steps=16, history_outcomes=False,
                                       memory_profile=wm.PATCH, max_tokens=tr.OUTPUT_TOKENS)
        if prompt != row['conversations'][0]['content'] or budget != tr.OUTPUT_TOKENS:
            raise ValueError(f"{row['id']}: training/serving mismatch")
        answer = nt.completion(row)
        action, _ = parse_served_action(answer,fmt,request,wm.PATCH,tokenizer,evaluation=True)
        outcomes[action['transition']['previous_outcome']] += 1
        frames[len(request.history_image_uris)] += 1
        sizes.append(len(tokenizer.encode(answer, add_special_tokens=False).ids))
    return dict(kind='offline protocol replay, not model performance', format=fmt, rows=len(rows),
                episodes=len({r['episode_id'] for r in rows}), visual_history=frames,
                annotation=manifest['mode'], reviewed=manifest['reviewed'], outcomes=outcomes,
                max_reply_tokens=max(sizes), reply_budget=tr.OUTPUT_TOKENS, source=manifest['source_manifest'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--android', type=Path, required=True)
    parser.add_argument('--desktop', type=Path, required=True)
    parser.add_argument('--dest', type=Path, required=True)
    args=parser.parse_args()
    if Path('var').resolve() not in args.dest.resolve().parents or args.dest.exists():
        parser.error('use a new directory under var/')
    tokenizer=Tokenizer.from_file('/ainf-cfs/yangtianze/alvarez-models/Qwen3.6-35B-A3B/tokenizer.json')
    result={platform:replay(getattr(args,platform),platform,tokenizer) for platform in ('android','desktop')}
    versions = {'V7' if r['format'] in nt.SPACES else 'V6' for r in result.values()}
    if len(versions) != 1:
        parser.error('expected the same candidate protocol on both platforms')
    version = versions.pop()
    for platform,control in [('android','sft-qwen36-v41-patch-home-open-app-final-merged'),
                             ('desktop','sft-osworld-v4-office-100-final-merged')]:
        request=evaluation(platform, control, f'REPLACE-WITH-{platform}-{version}-MERGED', version)
        save(args.dest/f'{platform}-draft.json', request)
    save(args.dest/'offline.json',result)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    main()
