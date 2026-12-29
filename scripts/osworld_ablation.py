"""Build an offline four-arm comparison plan. Never register, deploy or submit jobs."""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path

from alvarezgui import osworld_v5_rsi as v5, osworld_rsi as ow, osworld_quality as qc, working_memory as wm
from alvarezgui.console_store import EvaluationRequest
from alvarezgui.policy_training import validate_rows
from alvarezgui.registry import TrainingRunRequest

if __package__:
    from . import osworld_correction50 as cohort, osworld_rsi as common, osworld_v5_controller as controller
else:
    import osworld_correction50 as cohort
    import osworld_rsi as common
    import osworld_v5_controller as controller

CORRECTED = 'osworld-teacher-v5-memory-correction50'
ARMS = (qc.V4, v5.CONTROL, v5.VERSION, CORRECTED)
CONTRASTS = ('memory_protocol', 'coverage_and_recovery', 'student_corrections')


def design(state):
    body = controller.request(common, 'train', state, v5.VERSION)
    requests = []
    for arm in ARMS:
        cfg = dict(body['config'], model_name='sft-' + arm,
                   output_format=qc.FORMAT if arm == qc.V4 else wm.DESKTOP_FORMAT)
        recipe = dict(body, dataset_version=arm, config=cfg)
        TrainingRunRequest.model_validate(recipe)
        requests.append(recipe)
    # No forced output format: the non-memory arm must use its own checkpoint protocol.
    comparison = dict(model_versions=['merged-'+arm for arm in ARMS], tasks=ow.task_set(),
                      runtime_backend='osworld', accelerator='h800', max_steps=50, trials_per_task=1,
                      seed=0, step_budget='fixed', temperature=0, output_format=None)
    EvaluationRequest.model_validate(comparison)
    return dict(preview=True, training_templates=requests, evaluation_template=comparison,
                contrasts=[dict(effect=effect, base=a, candidate=b) for effect,a,b in zip(CONTRASTS,ARMS,ARMS[1:])],
                notes=['Single request, four distinct merged checkpoints. Replace placeholder names only after lineage checks.',
                       'Memory protocol includes output budget and history projection changes.',
                       'Coverage and correction arms add rows at fixed epochs, not fixed update counts.'])


def rows_for(root, state, version):
    folder = root/'candidates'/state['bundle']/version
    manifest = ow.read(folder/'manifest.json')
    qc.require(qc.sha((folder/'manifest.json').read_bytes()) == state['manifests'][version]
               and manifest['dataset_version'] == version and manifest['output_format'] == wm.DESKTOP_FORMAT,
               'candidate manifest changed')
    blob = (folder/'train.jsonl').read_bytes()
    qc.require(qc.sha(blob) == manifest['sha256']['train.jsonl'], 'changed training rows')
    rows = list(map(json.loads, blob.splitlines()))
    validate_rows(rows, wm.DESKTOP_FORMAT, 'sft')
    return rows


def compare(rows, versions):
    qc.require(len(versions) == len(set(versions)) == 4 and set(versions) == {r['version'] for r in rows},
               'four distinct arms required')
    results = {}
    for effect, base, candidate in zip(CONTRASTS, versions, versions[1:]):
        selected = [r for r in rows if r['version'] in (base, candidate)]
        decision = ow.verdict(selected,base,candidate)
        qc.require(not decision['invalid'], 'incomplete paired evidence')
        results[effect] = {k: decision[k] for k in ('up','down','delta','p')}
        results[effect]['p_bonferroni'] = min(1., decision['p'] * len(CONTRASTS))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--with-corrections',action='store_true')
    args=parser.parse_args()
    root=v5.work(Path('var').resolve())
    state=ow.read(root/'round.json')
    report=design(state)
    if state.get('bundle'):
        control=rows_for(root,state,v5.CONTROL)
        full=rows_for(root,state,v5.VERSION)
        qc.require(len(control)==2484 and len(full)>len(control) and
                   all({k:v for k,v in a.items() if k!='image'} == {k:v for k,v in b.items() if k!='image'}
                       for a,b in zip(control,full)), 'V4-M replay mismatch')
        report['verified_rows']={v5.CONTROL:len(control),v5.VERSION:len(full)}
    if args.with_corrections:
        qc.require(state.get('bundle'), 'missing V5-M candidate')
        directory=root/'adaptive'/'0050'
        with (directory.parent/'lock').open() as lock:
            fcntl.flock(lock,fcntl.LOCK_SH | fcntl.LOCK_NB)
            plan=ow.read(directory/'skills.json')
            qc.require(plan['source']==state['source'] and plan['student']==state['diagnostic_model']
                       and cohort.binding(plan)==ow.read(directory/'binding.json'), 'changed correction lineage')
            events=cohort.snapshot(directory,plan,cohort.candidates(plan),cohort.ot.Tokenizer.from_file(str(cohort.ot.TOK)),{})
            qc.require(sum(e['status']=='accepted' for e in events)==cohort.TARGET
                       and not any(e['status']=='pending_review' for e in events), '50 verified corrections required')
            extra=ow.read(directory/'preview.json')['targets']
            merged=full+extra
            qc.require(len({r['id'] for r in merged})==len(merged), 'duplicate training rows')
            validate_rows(merged,wm.DESKTOP_FORMAT,'sft')
            report['verified_rows'][CORRECTED]=len(merged)
            ow.save(root/'ablation'/'correction-preview.json',dict(preview=True,targets=merged))
    ow.save(root/'ablation'/'design.json', report)
    print(report.get('verified_rows', {}), report['contrasts'])


if __name__=='__main__':
    main()
