"""Rebuild the approved desktop V3 union from the two immutable releases. No registration or training."""
from collections import Counter
import json
import os
from pathlib import Path
import tempfile

from alvarezgui import osworld_quality as qc
from alvarezgui.policy_training import validate_rows
from alvarezgui.rsi_review import _source_digest

V1 = 'osworld-teacher-clean-v1-49'
V3 = qc.MERGED
SOURCES = {V1: '6fbd951946fb0fa0136f5643a47d628be771f097c1ad80ed6b78fd5ec7f97760',
           qc.VERSION: '2f96c9c038bebe723cd30a0aa29220de58ca47e1d3a6eb5e1a3cdf2afa26e849'}
ROOT = Path('/home/alvarez-datasets')
require = qc.require


def load_source(folder):
    payload = (folder/'manifest.json').read_bytes()
    require(qc.sha(payload) == SOURCES[folder.name], 'unexpected parent manifest')
    manifest = json.loads(payload)
    data = {}
    for name in qc.FILES:
        raw = (folder/name).read_bytes()
        require(qc.sha(raw) == manifest['sha256'][name], 'parent checksum: '+name)
        data[name] = list(map(json.loads, raw.splitlines())) if name.endswith('.jsonl') else json.loads(raw)
    require(not data['corrections.jsonl'], 'unexpected correction')
    if folder.name == qc.VERSION:
        require(qc.verify(folder) == data['train.jsonl'], 'V2 changed')
    return data


def merge(folder, data, out, merged):
    plan, report = data['plan.json'], data['qc.json']
    version = folder.name
    cases = {(c['domain'], c['skill'], c['seed']): c for c in plan['cases']}
    if version == qc.VERSION:
        cases.update(qc.extension_cases(plan, report['extension']))
    require(data['holdout.jsonl'] == [c for c in plan['cases'] if c['seed'] == plan['holdout_seed']], 'holdout')
    merged['plan.json'][version] = dict(manifest_sha256=SOURCES[version], plan=plan, qc=report)
    merged['holdout.jsonl'].extend(dict(c, source_version=version) for c in data['holdout.jsonl'])
    pos = 0
    for ep in data['episodes.jsonl']:
        eid = ep['episode_id']
        require(eid not in merged['evidence.json'], 'duplicate episode')
        case = cases[ep['domain'], ep['skill'], ep['seed']]
        require(case['goal'] == ep['goal'] and case['limit'] == ep['budget'] and ep['seed'] != plan['holdout_seed']
                and (version != V1 or ep['seed'] in plan['train_seeds']), 'case binding')
        first, last = ep['initial'], ep['final']
        require(not first['success'] and last['success'] and first['total'] == 0 and last['total'] == 1
                and first['actual_sha256'] != first['expected_sha256'] == last['expected_sha256'] == last['actual_sha256']
                and first['metric'] == last['metric'] == 'OSWorld exact_match', 'terminal result')
        seq = data['steps.jsonl'][pos:pos+ep['steps']]
        evidence = data['evidence.json'][eid]
        audit, source = evidence['audit'], evidence['source']
        raw = [{k:v for k,v in s.items() if k not in ('id','episode_id','execution_image')} for s in seq]
        require(2 <= len(seq) == ep['steps'] <= ep['budget'] and audit['steps'] == source['steps']
                and audit['reviewer'] == plan['reviewer'] and audit['prompt_sha256'] == plan['review_prompt']
                and audit['evidence'] == ep['evidence'] == report['visual_review']['episodes'][eid]
                == qc.sha(json.dumps(source, ensure_ascii=False).encode())
                and _source_digest(raw, [s['input_sha256'] for s in seq]) == source['source']
                and qc.digest([[s['instruction'],s['input_sha256'],s['action']] for s in seq]) == ep['fingerprint'], 'audit')
        merged['episodes.jsonl'].append(dict(ep, source_version=version))
        merged['evidence.json'][eid] = evidence
        history = []
        for i, (step, verdict) in enumerate(zip(seq, audit['steps'], strict=True)):
            label = verdict['label']
            require(verdict['id'] == i and label in ('keep','recovery') and step['teacher'] == ep['teacher']
                    and step['episode_id'] == eid and step['step_id'] == i and step['instruction'] == ep['goal']
                    and step['done'] == (i == len(seq)-1) == (step['action']['type'] == 'terminate'), 'step binding')
            row, sample, history = qc.supervised(ep, step, label, history, ROOT/V3)
            original = data['train.jsonl'][pos]
            require(original['image'] == str(folder/step['image']) and row == dict(original, image=row['image'], sft_bucket=row['sft_bucket'])
                    and sample == dict(data['sampling.jsonl'][pos], sft_bucket=row['sft_bucket'], skills=sample['skills']), 'target changed')
            merged['train.jsonl'].append(row)
            merged['sampling.jsonl'].append(dict(sample, source_version=version))
            merged['steps.jsonl'].append(step)
            for field, checksum in [('image','input_sha256'), ('execution_image','execution_sha256')]:
                rel = step[field]
                blob = (folder/rel).read_bytes()
                require(rel == 'images/'+qc.sha(blob)+'.png' and qc.sha(blob) == step[checksum], 'frame checksum')
                if not (out/rel).exists():
                    (out/rel).write_bytes(blob)
            pos += 1
    require(pos == len(data['train.jsonl']) == len(data['sampling.jsonl']) == len(data['steps.jsonl']), 'source count')


def build(dest):
    require(not os.path.lexists(dest), 'destination exists')
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp)/V3
        (out/'images').mkdir(parents=True)
        data = {k: [] if k.endswith('.jsonl') else {} for k in qc.FILES}
        for version in SOURCES:
            merge(ROOT/version, load_source(ROOT/version), out, data)
        rows, eps, samples = data['train.jsonl'], data['episodes.jsonl'], data['sampling.jsonl']
        groups = Counter(r['group_id'] for r in rows)
        goals = {ep['goal'].strip().casefold() for ep in eps}
        require(len(rows) == len({r['id'] for r in rows}) == 1098 and len(groups) == 62
                and len(eps) == len(goals) == len({e['fingerprint'] for e in eps}) == 163
                and not goals.intersection(c['goal'].strip().casefold() for c in data['holdout.jsonl']), 'union or split')
        require(validate_rows(rows, qc.FORMAT, 'sft') == (False, 16), 'protocol')
        parents = {v: {field: data['plan.json'][v]['qc'][field] for field in ('complete','episodes','rows')} for v in SOURCES}
        parents[V1]['missing_skills'] = ['vlc-speed']
        data['qc.json'] = dict(dataset_version=V3, policy_version='desktop-verified-union-1', complete=True,
            scope='exact union of published releases, not full coverage of their original plans', parents=parents,
            rows=len(rows), episodes=len(eps), official_test_rows=0, replay_rows=0, selection='original',
            base=dict(dataset_version=None, rows=0), new_rows_by_task=groups,
            labels=Counter(s['review'] for s in samples), actions=Counter(s['skills'][-1] for s in samples),
            skill_buckets_by_role=dict(new_demo=Counter(s['sft_bucket'] for s in samples)),
            visual_review=dict(teacher=data['plan.json'][V1]['plan']['reviewer'], episodes={e['episode_id']:e['evidence'] for e in eps}),
            added=[dict(episode_id=e['episode_id'],teacher=e['teacher'],rows=e['steps'],round=e['source_version'],thought_rewrites=0) for e in eps])
        def line(x):
            return json.dumps(x, ensure_ascii=False, separators=(',',':'), allow_nan=False)+'\n'
        for name, value in data.items():
            (out/name).write_text(''.join(map(line,value)) if name.endswith('.jsonl') else line(value))
        meta = dict(dataset_version=V3, schema_version='desktop-sft-v1', output_format=qc.FORMAT,
                    sample_count=len(rows), episodes=len(eps), skills=len(groups), parents=SOURCES,
                    domains=Counter(e['domain'] for e in eps),sha256={k:qc.sha((out/k).read_bytes()) for k in sorted(qc.FILES)})
        (out/'manifest.json').write_text(line(meta))
        out.rename(dest)
        print(qc.sha((dest/'manifest.json').read_bytes()), meta)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest', type=Path)
    build(parser.parse_args().dest)
