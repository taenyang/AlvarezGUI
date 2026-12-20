"""Build a sibling memory-protocol candidate from a verified Android trajectory dataset.

No model calls, no publication, no updates to the source. Images remain referenced
by their existing content-addressed paths under the common dataset root.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

from alvarezgui import working_memory as wm
from alvarezgui.policy_training import load_dataset, validate_rows
from alvarezgui.rsi_policy import POLICY
from alvarezgui.trajectory import FORMAT, TrajectoryDataset


def convert(source: Path, output: Path, tokenizer_path: Path) -> dict:
    from tokenizers import Tokenizer

    source = source.resolve(strict=True)
    if output.is_symlink() or output.exists() or output.parent.resolve() != source.parent:
        raise ValueError('output must be an unused sibling directory')
    root = source.parent
    data = TrajectoryDataset.load(source)
    if data.output_format != FORMAT or data.legacy_archive:
        raise ValueError('expected canonical thought-action-v1 source')
    original = load_dataset(source / 'train.jsonl')
    if data.export(root) != original:
        raise ValueError('source export does not reproduce canonical decisions')
    data.verify_images(root)
    data.enable_memory()
    rows = data.export(root)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    counts = Counter()
    max_memory = max_completion = 0
    for old, new in zip(original, rows, strict=True):
        content = new['conversations'][-1]['content']
        target = json.loads(content)
        delta = target.pop('memory_update')
        if (target != json.loads(old['conversations'][-1]['content']) or new['history'][-8:] != old['history']
                or any(old.get(k) != new.get(k) for k in ('id', 'episode_id', 'step_id', 'image', 'instruction',
                                                          'reward', 'done', 'sft_bucket', 'sft_weight', 'sft_supervision'))):
            raise ValueError(f"source supervision changed: {old['id']}")
        wm.check_tokens(new['memory'], tokenizer, content)
        wm.check_tokens(wm.apply(new['memory'], delta), tokenizer)
        max_memory = max(max_memory, len(tokenizer.encode(wm.encode(new['memory']), add_special_tokens=False).ids))
        max_completion = max(max_completion, len(tokenizer.encode(content, add_special_tokens=False).ids))
        counts.update(rows=1, nonempty_input=int(bool(new['memory'])), nonempty_update=int(bool(delta)),
                      action_only=int(new.get('sft_supervision') == 'action_only'),
                      longer_history=int(len(new['history']) > 8))
    report = dict(counts, episodes=len(data.episodes), tasks=len({r['group_id'] for r in rows}),
                  max_memory_tokens=max_memory, max_completion_tokens=max_completion,
                  source_manifest_sha256=hashlib.sha256((source / 'manifest.json').read_bytes()).hexdigest(),
                  tokenizer_sha256=hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
                  memory_source='extractive-v1', visual_review=False,
                  visibility_before=wm.visibility_report(original), visibility_after=wm.visibility_report(rows))
    qc = dict(dataset_version=output.name, output_format=wm.FORMAT, schema_version='android-sft-v1',
              policy_version=POLICY['version'], stage_versions=POLICY['stage_versions'],
              round_id=None, source_dataset=source.name, base=dict(model=None, dataset_version=source.name),
              rows=len(rows), selection='memory-bootstrap', candidate_only=True, migration=report,
              added=[], corrections={}, replay_pool={'selected': {}}, episodes=len(data.episodes))
    files = data.files(qc, rows)
    with tempfile.TemporaryDirectory(dir=root, prefix='.memory-') as tmp:
        stage = Path(tmp) / output.name
        stage.mkdir(mode=0o700)
        for name, text in files.items():
            (stage / name).write_text(text, encoding='utf-8')
        (stage / 'qc.json').write_text(json.dumps(qc, ensure_ascii=False, indent=2))
        restored = TrajectoryDataset.load(stage)
        persisted = load_dataset(stage / 'train.jsonl')
        validate_rows(persisted, wm.FORMAT, 'sft')
        if restored.export(root) != persisted or persisted != rows:
            raise ValueError('memory export roundtrip failed')
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage.rename(output)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--tokenizer', type=Path, required=True, help='student tokenizer.json')
    args = parser.parse_args()
    print(json.dumps(convert(args.source, args.output, args.tokenizer), indent=2))
