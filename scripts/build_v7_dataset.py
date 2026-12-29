"""Convert a frozen V6 visual dataset to native Qwen V7 turns. Offline, no new teacher calls."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

from tokenizers import Tokenizer

from alvarezgui import native_tools as nt, transition as tr, working_memory as wm, tool_review as review
from alvarezgui.policy_output import parse_policy_output, policy_instruction
from alvarezgui.policy_training import check_memory_target, validate_rows


def prepare(row, fmt, synthetic_previous=False):
    if row['output_format'] != nt.VIEWS_FORMAT[fmt]:
        raise ValueError('wrong source action space')
    instruction = nt.goal(row['instruction'], fmt)
    prompt = policy_instruction(instruction, fmt, row['history'], memory=row['memory'], memory_profile=wm.PATCH,
                                allow_open_app=row.get('allow_open_app', False))
    new = dict(row, output_format=fmt, instruction=instruction, tool_revision=nt.REVISION,
               synthetic_previous=synthetic_previous, conversations=[dict(role='user', content=prompt)])
    target = nt.target(row)
    if synthetic_previous:
        tr.validate(target['transition'], first=True)
    if target['type'] in nt.TERMINAL:
        new['source_transition'] = target['transition']
        target['transition'] = dict(target['transition'], target={'role':'unknown','name':'unknown'},
                                    expected_effect='unknown')
    return new, target


def convert(row, fmt, tokenizer, *, synthetic_previous=False, annotation=None):
    new, target = prepare(row, fmt, synthetic_previous)
    return _complete(row, new, target, tokenizer, annotation)


def _complete(row, new, target, tokenizer, annotation):
    fmt = new['output_format']
    field = review.required_field(target)
    if field:
        key = review.evidence_key(new, target)
        value = (annotation or {}).get('value')
        review.validate_annotation(annotation, key, field, value)
        target[field] = value
        new['decision_annotation'] = annotation
    new['conversations'].append(nt.assistant(target))
    opts = dict(memory_profile=wm.PATCH, allow_open_app=row.get('allow_open_app', False))
    before = parse_policy_output(nt.completion(row), row['output_format'], **opts)
    after = parse_policy_output(nt.completion(new), fmt, **opts)
    if field:
        after.pop(field)
    if 'source_transition' in new:
        before['transition'] = target['transition']
    if after != before:
        raise ValueError(f"{row['id']}: native tool conversion changed the decision")
    check_memory_target(new, tokenizer)
    return new


def project(rows, fmt, tokenizer, annotations):
    launches = {(r['episode_id'], r['step_id']) for r in rows if r.get('source') == 'derived-open-app'}
    converted, pending = [], []
    available = dict(annotations)
    for row in rows:
        synthetic = (row['episode_id'], row['step_id']-1) in launches
        new, target = prepare(row, fmt, synthetic)
        field = review.required_field(target)
        annotation = None
        if field:
            key = review.evidence_key(new, target)
            if key not in available:
                # This is a local work index, not a teacher prompt or a fabricated SFT target.
                pending.append(dict(id=row['id'], episode_id=row['episode_id'], step_id=row['step_id'],
                                    request=key, field=field, tool='finish' if target['type']=='terminate' else target['type'],
                                    synthetic_previous=synthetic))
                continue
            annotation = available.pop(key)
        converted.append(_complete(row, new, target, tokenizer, annotation))
    if available:
        raise ValueError('unmatched decision annotations')
    if pending:
        for row in converted:
            row['pending_decisions'] = True  # travels with uploaded JSONL even without its manifest
    return converted, pending


def build(source, dest, tokenizer, annotations=None):
    meta = json.loads((source / 'manifest.json').read_bytes())
    fmt = {'android': nt.ANDROID, 'desktop': nt.DESKTOP}[meta['platform']]
    if (meta['output_format'] != nt.VIEWS_FORMAT[fmt] or meta.get('limit') is not None
            or meta.get('complete') is False or meta['file'] not in ('targets.jsonl', 'train.jsonl')
            or meta['mode'] not in ('teacher', 'weak') or meta['reviewed'] is not (meta['mode'] == 'teacher')):
        raise ValueError('expected a complete V6 source')
    blob = (source / meta['file']).read_bytes()
    if hashlib.sha256(blob).hexdigest() != meta['sha256']:
        raise ValueError('V6 source digest mismatch')
    rows = list(map(json.loads, blob.splitlines()))
    if not rows or len(rows) != meta['sample_count']:
        raise ValueError('V6 source count mismatch')
    validate_rows(rows, meta['output_format'], 'sft')
    tr.verify_hashes(rows)
    if meta['reviewed']:
        tr.require_reviewed(rows)
    elif any(r['transition_annotation']['source'] != 'weak-preview' for r in rows):
        raise ValueError('mixed preview and teacher annotations')
    converted, pending = project(rows, fmt, tokenizer, annotations or {})
    complete = not pending
    reviewed = complete and meta['reviewed']
    if converted:
        validate_rows(converted, fmt, 'sft')
    if reviewed:
        review.require_reviewed(converted)
    dest.mkdir(parents=True, exist_ok=False)
    name = 'train.jsonl' if reviewed else 'targets.jsonl'
    with (dest/'pending.jsonl').open('x') as out:
        for item in pending:
            out.write(json.dumps(item, ensure_ascii=False)+'\n')
    digest = hashlib.sha256()
    with (dest / name).open('xb') as out:
        for row in converted:
            line = (json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n').encode()
            digest.update(line)
            out.write(line)
    result = dict(meta, file=name, output_format=fmt, tool_revision=nt.REVISION,
                  v6_sha256=meta['sha256'], sha256=digest.hexdigest(), complete=complete, reviewed=reviewed,
                  source_rows=len(rows), sample_count=len(converted), pending=Counter(r['tool'] for r in pending),
                  episodes=len({r['episode_id'] for r in converted}),
                  history_counts=Counter(len(r['history_images']) for r in converted),
                  outcomes=Counter(nt.target(r)['transition']['previous_outcome'] for r in converted),
                  converter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), preview=True)
    (dest / 'manifest.json').write_text(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--dest', required=True, type=Path)
    parser.add_argument('--annotations', type=Path, help='reviewed decision annotations (JSONL keyed by request)')
    args = parser.parse_args()
    os.umask(0o077)
    if Path('var').resolve() not in args.dest.resolve().parents or args.dest.exists():
        parser.error('use a new directory under var/')
    tok = Tokenizer.from_file('/ainf-cfs/yangtianze/alvarez-models/Qwen3.6-35B-A3B/tokenizer.json')
    annotations = {}
    if args.annotations:
        for entry in map(json.loads, args.annotations.read_bytes().splitlines()):
            if entry['request'] in annotations:
                raise ValueError('duplicate decision annotation')
            annotations[entry['request']] = entry
    print(json.dumps(build(args.source, args.dest, tok, annotations)))


if __name__ == '__main__':
    main()
