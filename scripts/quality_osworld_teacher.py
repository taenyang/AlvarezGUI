"""Build a new, reviewed V2 snapshot from immutable OSWorld recording attempts."""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

from alvarezgui import osworld_quality as qc
from alvarezgui.rsi_review import episode_evidence

if __package__:
    from . import collect_osworld_teacher as batch
else:
    import collect_osworld_teacher as batch

ot = batch.ot


def retry_review(root, folder, case, tok, retry):
    """Recover a failed review request only. Never redo a negative visual verdict."""
    meta = ot.read(folder/'case.json')
    cleanup = ot.read(folder/'cleanup.json')
    qc.require(meta['goal'] == case.goal and meta['budget'] == case.limit and cleanup['removed'] is True
               and cleanup['sid'] == meta['sid'] and (meta['domain'], meta['skill'], meta['seed']) ==
               (case.domain, case.skill, case.seed), 'pending review metadata')
    rows = ot.validate(case, folder, tok)
    qc.require(rows[0]['teacher'] == meta['model'], 'pending teacher')
    key = ot.digest([ot.REVIEWER, ot.REVIEW, case.goal, rows])
    cache = root/'visual-review'/('retry-'+key+'.json')
    if cache.exists():
        audit = ot.read(cache)
    elif retry:
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            try:
                ot.review(root, Path(tmp), rows)
            except ot.Unavailable:
                return None
            except ot.Rejected:
                if not (Path(tmp)/'review.json').is_file():
                    raise
            audit = ot.read(Path(tmp)/'review.json')
            ot.save(cache, audit)
    else:
        return None
    verdict = ot.parse_verdict(ot.compact(audit), list(range(len(rows))))
    qc.require(audit['reviewer'] == ot.REVIEWER and audit['prompt_sha256'] == ot.digest(ot.REVIEW)
               and episode_evidence(root, rows, audit['evidence']) == ot.evidence_map(verdict['steps']),
               'stale retry evidence')
    return rows, audit


def attempts(root, plan, report):
    sources = [(root, 'original')]
    refill = root/qc.REFILL
    if refill.exists():
        spec = ot.read(refill/'plan.json')
        qc.require(not refill.is_symlink() and ot.digest(spec) == qc.REFILL_SHA
                   and spec['parent'] == ot.digest(plan)
                   and spec['source'] == ot.sha(Path(__file__).with_name('refill_osworld_teacher.py').read_bytes()),
                   'unexpected refill revision')
        report['refill'] = spec
        sources.append((refill, qc.REFILL))
    extension = root/qc.EXTENSION
    if extension.exists():
        spec = ot.read(extension/'plan.json')
        qc.require('refill' in report and not extension.is_symlink()
                   and spec['source'] == ot.sha(Path(__file__).with_name('extend_osworld_teacher.py').read_bytes()),
                   'unexpected extension source')
        qc.extension_cases(plan, spec)
        report['extension'] = spec
        sources.append((extension, qc.EXTENSION))
    for source, revision in sources:
        for folder in sorted((source/'recording').glob('attempt-*')):
            yield source, revision, folder


def gather(root, tok, retry=False):
    plan = ot.read(root/'plan.json')
    cases = qc.check_plan(plan)
    qc.require(plan['review_prompt'] == ot.digest(ot.REVIEW) and plan['reviewer'] == ot.REVIEWER,
               'stale review protocol')
    for name, expected in plan['sources'].items():
        qc.require(ot.sha(Path(__file__).with_name(name).read_bytes()) == expected, 'source changed: '+name)
    rejected, pending, unfinished, pool, records = {}, [], [], [], {}
    revisions = {}
    for source, revision, folder in attempts(root, plan, revisions):
        name = folder.name
        qc.require(name not in records and name not in rejected, 'duplicate attempt id')
        qc.require(not folder.is_symlink() and re.fullmatch(r'attempt-[0-9a-f]{32}', name), 'attempt path')
        if not (folder/'event.json').is_file():
            unfinished.append(name)
            continue
        e = ot.read(folder/'event.json')
        task = e['domain'], e['skill'], e['seed']
        qc.require(e['folder'] == name and type(e['seed']) is int, 'attempt binding')
        if revision == qc.EXTENSION:
            if __package__:
                from .extend_osworld_teacher import Case
            else:
                from extend_osworld_teacher import Case
            approved = qc.extension_cases(plan, revisions['extension'])
            qc.require(task in approved, 'unplanned extension')
            case = Case(*task)
            qc.require(case.goal == approved[task]['goal'], 'extension goal mismatch')
        else:
            qc.require(task in cases and e['seed'] in plan['train_seeds'], 'attempt binding')
            if revision == qc.REFILL:
                qc.require(e['skill'] in revisions['refill']['skills'], 'unplanned refill')
            case = batch.v2.Case(*task)
        if e['status'] == 'accepted':
            rows, audit = batch.verify(source, folder, case, tok)
            qc.require(e['evidence'] == audit['evidence'] and e['steps'] == len(rows), 'stale event')
        elif qc.classify_failure(e) == 'review_pending':
            result = retry_review(source, folder, case, tok, retry)
            if result is None:
                pending.append(name)
                continue
            rows, audit = result
            if any(v['label'] not in ot.ACCEPT for v in audit['steps']):
                rejected[name] = 'visual_rejection'
                continue
        else:
            rejected[name] = qc.classify_failure(e)
            continue
        fingerprint = ot.digest([[r['instruction'], r['input_sha256'], r['action']] for r in rows])
        if e['status'] == 'accepted':
            qc.require(fingerprint == e['fingerprint'] and e['teacher'] == rows[0]['teacher'], 'event fingerprint')
        path = tuple(r['action']['type'] for r in rows)
        pool.append(dict(domain=case.domain, skill=case.skill, seed=case.seed, steps=len(rows),
                         recording=name, path=path))
        records[name] = (case, rows, audit, fingerprint, source, revision)
    selected, excluded = qc.select(pool, plan['quota'])
    rejected.update(excluded)
    report = dict(**revisions, pending_reviews=pending, unfinished=unfinished, dropped=rejected,
                  failure_counts=dict(Counter(rejected.values())), candidates=len(pool))
    return plan, [records[c['recording']] for c in selected], report


def assemble(root, dest, tok, *, retry=False, preview=False):
    root, dest = root.resolve(), dest.absolute()
    if os.path.lexists(dest):
        raise FileExistsError(dest)
    plan, records, report = gather(root, tok, retry)
    qc.require(records, 'no eligible trajectories')
    episodes, steps, rows, samples, evidence = [], [], [], [], {}
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp)/'snapshot'
        (out/'images').mkdir(parents=True)
        for case, seq, audit, fingerprint, source, revision in records:
            folder = Path(seq[0]['image']).parent
            eid = f'owtrain:{case.name}:{case.seed}'
            key = audit['evidence']
            ep = dict(episode_id=eid, domain=case.domain, skill=case.skill, seed=case.seed, goal=case.goal,
                      fingerprint=fingerprint, steps=len(seq), teacher=seq[0]['teacher'], budget=case.limit,
                      initial=ot.read(folder/'initial.json'), final=ot.read(folder/'terminal.json'),
                      evidence=key, recording=folder.name, revision=revision)
            episodes.append(ep)
            evidence[eid] = dict(audit=audit, source=ot.read(source/'visual-review'/f'evidence-{key}.json'))
            history = []
            for i, (raw, verdict) in enumerate(zip(seq, audit['steps'], strict=True)):
                step = dict(raw, episode_id=eid, id=f'{eid}:{i}', image='images/'+raw['input_sha256']+'.png',
                            execution_image='images/'+raw['execution_sha256']+'.png')
                for field, src in [('image', Path(raw['image'])), ('execution_image', folder/f'{i:03d}-execution.png')]:
                    if not (out/step[field]).exists():
                        shutil.copyfile(src, out/step[field])
                row, sample, history = qc.supervised(ep, step, verdict['label'], history, dest)
                steps.append(step)
                rows.append(row)
                samples.append(sample)
        stats = qc.summary(episodes, samples, plan)
        complete = not (preview or stats['missing_variants'] or report['pending_reviews'] or report['unfinished'])
        report['preview'] = preview
        report.update(stats, complete=complete, dataset_version=qc.VERSION, policy_version=qc.POLICY_VERSION,
                      limits=qc.LIMITS, row_cap=qc.ROW_CAP, holdout_type='reserved task specifications only',
                      official_test_rows=0, replay_rows=0, review_prompt=plan['review_prompt'],
                      visual_review=dict(teacher=plan['reviewer'], episodes={e['episode_id']: e['evidence'] for e in episodes}))
        if not preview and not complete:
            raise ValueError(f"incomplete: {stats['missing_variants']}, pending={len(report['pending_reviews'])}, unfinished={len(report['unfinished'])}")
        holdout = [c for c in plan['cases'] if c['seed'] == plan['holdout_seed']]
        for name, items in [('episodes', episodes), ('train', rows), ('steps', steps), ('sampling', samples),
                            ('holdout', holdout), ('corrections', [])]:
            (out/(name+'.jsonl')).write_text(''.join(ot.compact(x)+'\n' for x in items))
        ot.save(out/'plan.json', plan)
        ot.save(out/'qc.json', report)
        ot.save(out/'evidence.json', evidence)
        ot.save(out/'manifest.json', dict(dataset_version=qc.VERSION, output_format=qc.FORMAT,
                schema_version='desktop-sft-v1', episodes=len(episodes), sample_count=len(rows),
                skills=len(stats['new_rows_by_task']), domains=dict(Counter(e['domain'] for e in episodes)),
                sha256={name: qc.sha((out/name).read_bytes()) for name in sorted(qc.FILES)}))
        qc.verify(out, image_root=dest, complete=not preview)
        out.rename(dest)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('dest', type=Path)
    parser.add_argument('--preview', action='store_true', help='allow incomplete snapshots, even during capture')
    parser.add_argument('--retry-reviews', action='store_true', help='use configured teacher for unavailable reviews only')
    args = parser.parse_args()
    os.umask(0o077)
    with (args.work/'lock').open('r') as lock:
        if not args.preview or args.retry_reviews:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tok = ot.setup()[1] if args.retry_reviews else ot.Tokenizer.from_file(str(ot.TOK))
        report = assemble(args.work, args.dest, tok, retry=args.retry_reviews, preview=args.preview)
        print(json.dumps({k: v for k, v in report.items() if k not in ('visual_review', 'added', 'dropped', 'unfinished')}, indent=2))


if __name__ == '__main__':
    main()
