"""Build paired full-state / sparse-field SFT targets from one frozen v3 trajectory dataset."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from alvarezgui import working_memory as wm
from alvarezgui.policy_output import policy_instruction
from alvarezgui.policy_training import check_memory_target, load_dataset, validate_rows
from alvarezgui.trajectory import TrajectoryDataset, jsonl


def convert(row: dict, profile: str) -> dict:
    user, answer = row['conversations']
    target = wm.v4_target(row['memory'], json.loads(answer['content']), profile)
    prompt = policy_instruction(row['instruction'], wm.FORMAT, row['history'],
                                memory=row['memory'], memory_profile=profile)
    return {**row, 'memory_profile': profile, 'conversations': [
        {**user, 'content': prompt},
        {**answer, 'content': json.dumps(target, ensure_ascii=False, separators=(',', ':'))},
    ]}


def verify(original: list[dict], rows: list[dict], profile: str, tokenizer) -> dict:
    validate_rows(rows, wm.FORMAT, 'sft')
    sizes = []
    for old, row in zip(original, rows, strict=True):
        if convert(old, profile) != row:
            raise ValueError(f"different sample or target: {old['id']}")
        before = old['memory']
        expected = wm.apply(before, json.loads(old['conversations'][-1]['content'])['memory_update'], profile=wm.GATED)
        content = row['conversations'][-1]['content']
        delta = wm.decode_update(before, json.loads(content)['memory'], profile)
        if wm.apply(before, delta) != expected:
            raise ValueError(f"memory mismatch: {old['id']}")
        check_memory_target(row, tokenizer)
        sizes.append(len(tokenizer.encode(content, add_special_tokens=False).ids))
    return dict(rows=len(rows), max_tokens=max(sizes), mean_tokens=sum(sizes) / len(sizes))


def build(source: Path, destination: Path, tokenizer) -> None:
    dataset = TrajectoryDataset.load(source)
    qc = json.loads((source / 'qc.json').read_bytes())
    original = load_dataset(source / 'train.jsonl')
    held = load_dataset(source / 'holdout.jsonl')
    if dataset.memory_profile != wm.GATED or dataset.export(source.parent) != original:
        raise ValueError('expected the original structured-v3 trajectory export')
    if hashlib.sha256((source / 'holdout.jsonl').read_bytes()).hexdigest() != qc['migration']['holdout']['sha256']:
        raise ValueError('holdout checksum mismatch')
    validate_rows(held, wm.FORMAT, 'sft')
    if {r['episode_id'] for r in held} & {r['episode_id'] for r in original}:
        raise ValueError('overlapping train and holdout episodes')
    dataset.legacy_v3 = False
    for profile in wm.V4:
        name = source.name.removesuffix('-v3') + '-' + profile.removeprefix('structured-')
        dataset.memory_profile = profile
        rows = dataset.export(source.parent)
        holdout = [convert(r, profile) for r in held]
        text = jsonl(holdout)
        report = verify(original, rows, profile, tokenizer)
        report['holdout'] = {**verify(held, holdout, profile, tokenizer),
                             'episodes': sorted({r['episode_id'] for r in held}),
                             'sha256': hashlib.sha256(text.encode()).hexdigest()}
        meta = {**qc, 'dataset_version': name, 'memory_profile': profile, 'source_dataset': source.name,
                'base': {**qc['base'], 'dataset_version': source.name}, 'release': profile,
                'selection': 'paired-memory-export', 'migration': report}
        files = dataset.files(meta, rows)
        files['holdout.jsonl'] = text
        files['qc.json'] = json.dumps(meta, ensure_ascii=False, indent=2)
        directory = destination / name
        directory.mkdir(parents=True, exist_ok=False)
        for filename, content in files.items():
            (directory / filename).write_text(content, encoding='utf-8')
        TrajectoryDataset.load(directory)
        print(name, report['rows'], report['max_tokens'], round(report['mean_tokens'], 2), flush=True)


if __name__ == '__main__':
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--tokenizer', required=True, type=Path)
    args = parser.parse_args()
    build(args.source, args.destination, Tokenizer.from_file(str(args.tokenizer)))
