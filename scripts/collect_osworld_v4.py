"""Collect an isolated, resumable V4 wave, not an official evaluation or a release."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
from pathlib import Path
import queue
import shutil

from alvarezgui import osworld_quality as qc
if __package__:
    from . import collect_osworld_teacher as batch, osworld_teacher_v4 as tasks
    from .bench_osworld import preflight
else:
    import collect_osworld_teacher as batch
    import osworld_teacher_v4 as tasks
    from bench_osworld import preflight

ot = batch.ot
WAVE = batch.Batch('osworld-teacher-v4-office-01', tasks, tuple(range(10)), 10, 5)
BASE = Path('/home/alvarez-datasets') / qc.MERGED
GUIDANCE = '''
Use one printable ASCII line per text action (1-180 characters); never type tabs or newlines.
Use separate enter actions for line breaks or to commit cells. Do not use Ctrl+Enter.
Notice any incorrect starting values and correct only what the task requires. Check focus, caret,
selection and the current window before acting. If an action has no visible effect, do not repeat
it blindly. Use another appropriate UI path or abort. Track remaining requirements and verify
completion from the screen. Do not repeat Save or wait when the modified indicator has cleared.
For a range total use SUM. When asked for a report, substitute visible values for field names.
Never include speculative observations or unverified changes in memory.'''
REVIEW_GUIDANCE = '''
If the initial UI contains a visible error, label an action recovery only when it directly helps
correct that error. Normal navigation or subsequent work is not automatically recovery. Check for
partial completion, wrong focus, stale values and repeated no-effect actions. Never excuse a wrong
teacher action because the original UI was incorrect.'''


def freeze(root, config):
    plan = batch.plan(config, WAVE)
    qc.require(qc.sha((BASE/'manifest.json').read_bytes()) == qc.MERGED_MANIFEST, 'V3 manifest')
    previous = set()
    for name in ('episodes.jsonl', 'holdout.jsonl'):
        raw = (BASE/name).read_bytes()
        qc.require(qc.sha(raw) == ot.read(BASE/'manifest.json')['sha256'][name], 'V3 source changed')
        previous.update(json.loads(line)['goal'].strip().casefold() for line in raw.splitlines())
    qc.require(not previous.intersection(c['goal'].strip().casefold() for c in plan['cases']), 'V3 overlap')
    files = [Path(__file__), Path(__file__).with_name('record_osworld_pilot.py'),
             Path(__file__).with_name('rsi_self_review.py'), Path(__file__).with_name('teacher_bench.py'),
             Path(__file__).with_name('rsi_round.py')]
    binding = dict(parent=qc.MERGED_MANIFEST, plan=ot.digest(plan), recovery=sorted(tasks.RECOVERY),
                   sources={f.name:ot.sha(f.read_bytes()) for f in files})
    for name, obj in [('plan.json', plan), ('binding.json', binding)]:
        if (root/name).exists():
            qc.require(ot.read(root/name) == obj, 'frozen plan or source changed: '+name)
        else:
            qc.require(not (root/'recording').exists(), 'recordings without frozen plan')
            ot.save(root/name, obj)
    return plan


def progress(root):
    events, passed = batch.state(root)
    by_skill = Counter(e['skill'] for e in passed)
    keys = {(e['skill'],e['seed']) for e in passed}
    qc.require(len(keys) == len(passed) and all(e['seed'] in WAVE.seeds for e in events), 'invalid split')
    available, missing = [], {}
    for domain, skill in batch.tasks(WAVE):
        need = WAVE.quota - by_skill[skill]
        qc.require(need >= 0, 'over quota')
        if need:
            missing[skill] = need
            option = batch.choose(events, domain, skill, WAVE)
            if option:
                available.append(option)
    available.sort(key=lambda item: (sum(e['skill']==item[0].skill for e in events), by_skill[item[0].skill]))
    labels = Counter(v['label'] for e in passed for v in ot.read(root/'recording'/e['folder']/'review.json')['steps'])
    pending = [e['folder'] for e in events if e.get('reason') == 'review unavailable']
    unfinished = [f.name for f in (root/'recording').glob('attempt-*') if not (f/'event.json').is_file()]
    report = dict(target=len(list(batch.tasks(WAVE)))*WAVE.quota, accepted=len(passed), attempts=len(events),
                  rows=sum(e['steps'] for e in passed), by_skill=dict(by_skill), missing=missing,
                  exhausted=sorted(set(missing)-{c.skill for c,_ in available}), labels=dict(labels),
                  long_episodes=sum(e['steps']>16 for e in passed), full_history_rows=sum(max(0,e['steps']-16) for e in passed),
                  recovery_scenarios=sum(e['skill'] in tasks.RECOVERY for e in passed),
                  failures=dict(Counter(qc.classify_failure(e) for e in events if e['status']!='accepted')),
                  pending_reviews=pending, unfinished=unfinished, complete=not (missing or pending or unfinished))
    ot.save(root/'progress.json',report)
    return report, available


def retry_reviews(root, tok):
    # Never reinterpret a negative verdict or execute the same GUI sequence again.
    if __package__:
        from .quality_osworld_teacher import retry_review
    else:
        from quality_osworld_teacher import retry_review
    for e in batch.state(root)[0]:
        if e.get('reason') != 'review unavailable':
            continue
        folder = root/'recording'/e['folder']
        qc.require(folder.resolve().parent == (root/'recording').resolve(), 'invalid recording path')
        case = tasks.Case(e['domain'],e['skill'],e['seed'])
        result = retry_review(root,folder,case,tok,True)
        if result is None:
            continue
        rows, audit = result
        if not (folder/'unavailable.json').exists():
            ot.save(folder/'unavailable.json',e)
        ot.save(folder/'review.json',audit)
        bad = [v['label'] for v in audit['steps'] if v['label'] not in ot.ACCEPT]
        if bad:
            e.update(status='rejected',reason='review: '+','.join(bad))
        else:
            batch.verify(root,folder,case,tok)
            e.pop('reason')
            e.update(status='accepted',steps=len(rows),teacher=rows[0]['teacher'],evidence=audit['evidence'],
                     fingerprint=ot.digest([[r['instruction'],r['input_sha256'],r['action']] for r in rows]))
        ot.save(folder/'event.json',e)


def collect(root, config, tok, jobs, remaining):
    preflight(9520, jobs, config.memory)
    slots = queue.Queue()
    for i in range(jobs):
        slots.put(i)
    with ThreadPoolExecutor(jobs) as pool:
        while remaining and not (root/'STOP').exists():
            report, options = progress(root)
            qc.require(not report['unfinished'], 'orphaned attempt; inspect VM cleanup')
            if report['pending_reviews']:
                retry_reviews(root,tok)
                report, options = progress(root)
                qc.require(not report['pending_reviews'], 'review still unavailable; resume later')
            if not options:
                break
            qc.require(shutil.disk_usage(root).free > 40*1024**3, 'insufficient workspace')
            if not batch.allowed():
                print('Shared host busy, draining.', flush=True)
                break
            futures = [pool.submit(batch.attempt, root, config, tok, case, model, slots)
                       for case,model in options[:min(remaining,jobs)]]
            results = []
            for future in as_completed(futures):
                result = future.result()
                if result:
                    remaining -= 1
                    results.append(result)
                progress(root)
            if not results or any(e['status']=='error' for e in results):
                break
            if all(e['status']=='unavailable' for e in results):
                break
    return progress(root)[0]


def main():
    from types import SimpleNamespace
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path)
    ap.add_argument('--jobs', type=int, choices=range(1,9), default=4)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--plan-only', action='store_true')
    mode.add_argument('--max-attempts', type=int)
    mode.add_argument('--preview', type=Path)
    args = ap.parse_args()
    if args.max_attempts is not None and args.max_attempts < 1:
        ap.error('positive attempt budget required')
    os.umask(0o077)
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    ot.TEACH += GUIDANCE
    ot.REVIEW += REVIEW_GUIDANCE
    with (root/'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings = batch.Settings(_env_file=('.env','var/osworld.env'))
        config = SimpleNamespace(tasks_dir=settings.osworld_tasks_dir)
        freeze(root,config)
        report,_ = progress(root)
        if args.max_attempts:
            config,tok = ot.setup()
            freeze(root,config)
            report = collect(root,config,tok,args.jobs,args.max_attempts)
        elif args.preview:
            qc.require(not report['unfinished'] and not report['pending_reviews'], 'unfinished attempts or reviews')
            tok = ot.Tokenizer.from_file(str(ot.TOK))
            dest = args.preview.resolve()
            qc.require(root/'checks' in dest.parents, 'preview must be in workspace checks')
            meta = batch.export(root,dest,config,tok,WAVE)
            qc.require(meta['episodes']==report['accepted'] and meta['sample_count']==report['rows'], 'preview mismatch')
        print(json.dumps(report, ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
