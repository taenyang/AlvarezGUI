"""Derive an offline desktop Patch SFT view of the frozen V4 office release. No publication."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

from tokenizers import Tokenizer

from alvarezgui import osworld_quality as qc, working_memory as wm
from alvarezgui.policy_output import policy_instruction
from alvarezgui.policy_training import check_memory_target, validate_rows

PARENT = 'dc4c1365888e3511f99368b7a24a00cebf75fa85dd481f35c6c9c5f0fa6662d7'
ROOT = Path('/ainf-cfs/yangtianze')


def derive(rows, steps, tokenizer, *, prefix=()):
    """Use pre-action state, never post-action state, for the current input."""
    states, indices, history, result = {}, {}, {}, []
    if prefix:
        eid = rows[0]['episode_id']
        qc.require(all(r['episode_id'] == eid for r in rows), 'prefix requires a single episode')
        indices[eid], history[eid] = len(prefix), list(prefix[-wm.WINDOW:])
    for row, step in zip(rows, steps, strict=True):
        eid, i = row['episode_id'], row['step_id']
        before = states.get(eid, {})
        past = history.get(eid, [])
        qc.require(row['output_format'] == qc.FORMAT and row['id'] == step['id']
                   and eid == step['episode_id'] and indices.get(eid, 0) == i == step['step_id']
                   and row['image_sha256'] == step['input_sha256'] and row['instruction'] == step['instruction']
                   and row['history'] == past and before == step['memory'], 'misaligned desktop trajectory')
        action = json.loads(row['conversations'][-1]['content'])
        qc.require(action == {'thought': step['thought'], **step['action']}, 'changed teacher decision')
        patch = step['memory_update']
        delta = wm.decode_update(before, patch, wm.PATCH)
        states[eid] = wm.apply(before, delta, profile=wm.PATCH)
        indices[eid] = -1 if row['done'] else i + 1
        history[eid] = (past + [action])[-wm.WINDOW:]
        target = {'thought': step['thought'], 'memory': patch, **step['action']}
        prompt = policy_instruction(row['instruction'], wm.DESKTOP_FORMAT, past,
                                    memory=before, memory_profile=wm.PATCH)
        candidate = dict(row, output_format=wm.DESKTOP_FORMAT, memory_profile=wm.PATCH,
                         memory=before, memory_update=patch, conversations=[
                             dict(role='user', content=prompt),
                             dict(role='assistant', content=json.dumps(target, ensure_ascii=False,
                                                                       separators=(',', ':'), allow_nan=False))])
        check_memory_target(candidate, tokenizer)
        result.append(candidate)
    qc.require(indices and set(indices.values()) == {-1}, 'missing terminal step')
    validate_rows(result, wm.DESKTOP_FORMAT, 'sft')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    dest = args.dest.resolve()
    qc.require(not dest.exists() and Path('var').resolve() in dest.parents, 'new local preview directory required')
    source = ROOT / 'alvarez-data' / qc.V4
    serving = Path('/home/alvarez-datasets') / qc.V4
    raw = (source / 'manifest.json').read_bytes()
    qc.require(qc.sha(raw) == PARENT, 'wrong parent release')
    rows = qc.verify_release(qc.V4, source, image_root=serving)
    blob = (source / 'steps.jsonl').read_bytes()
    qc.require(qc.sha(blob) == json.loads(raw)['sha256']['steps.jsonl'], 'changed teacher evidence')
    tok = Tokenizer.from_file(str(ROOT / 'alvarez-models/Qwen3.6-35B-A3B/tokenizer.json'))
    targets = derive(rows, map(json.loads, blob.splitlines()), tok)
    report = dict(preview=True, parent=PARENT, output_format=wm.DESKTOP_FORMAT, memory_profile=wm.PATCH,
                  episodes=len({r['episode_id'] for r in targets}), rows=len(targets),
                  writes=sum(bool(r['memory_update']) for r in targets),
                  max_tokens=max(len(tok.encode(r['conversations'][-1]['content'], add_special_tokens=False).ids)
                                 for r in targets))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        work = Path(temp) / 'preview'
        work.mkdir()
        with (work / 'targets.jsonl').open('x') as f:
            for row in targets:
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        (work / 'report.json').write_text(json.dumps(report, indent=2))
        work.rename(dest)
    print(report)


if __name__ == '__main__':
    main()
