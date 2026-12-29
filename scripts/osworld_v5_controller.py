"""V5 stages: isolate V4 diagnostic lineage from matched V4-M / V5-M acceptance."""
from __future__ import annotations

import fcntl
import importlib.util
import os
import time

from alvarezgui import osworld_v5_rsi as v5, osworld_rsi as ow, osworld_quality as qc, working_memory as wm
from alvarezgui.console_store import EvaluationRequest
from alvarezgui.db import connect
from alvarezgui.registry import RegistryStore, TrainingRunRequest
from alvarezgui.rsi_replay import base_training_run
from alvarezgui.training_agent import ControlPlane

if __package__:
    from . import osworld_v5_round as pipeline
else:
    import osworld_v5_round as pipeline

require = qc.require
ARMS = (v5.CONTROL, v5.VERSION)


def assembly_pipeline():
    # Preserve the exact module bound by the three pilot manifests and the live correction cohort.
    if __package__:
        from . import osworld_v5_gap as gap
    else:
        import osworld_v5_gap as gap
    spec = importlib.util.spec_from_file_location(pipeline.__name__, pipeline.__file__)
    combined = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(combined)
    def audited(data, tok):
        yield from pipeline.audited(data, tok)
        yield from gap.audited(data, tok)
    combined.audited = audited
    return combined


def request(common, stage, state, version=None):
    if stage == 'train':
        require(version in ARMS, 'unknown arm')
        body = common.request('train', {'base': state['training_base']})
        body.update(dataset_version=version, reward_version='osworld-teacher-v5')
        body['config'].update(model_name='sft-' + version, output_format=wm.DESKTOP_FORMAT)
        TrainingRunRequest.model_validate(body)
    else:
        require(stage == 'evaluate' and state['base'] != state['candidate'], 'invalid evaluation')
        body = common.request('evaluate', state)
        body.update(output_format=wm.DESKTOP_FORMAT, name='RSI · OSWorld V4-M / V5-M · Reference 50')
        EvaluationRequest.model_validate(body)
    return body


def checked_pair(store, state):
    models = []
    for version in ARMS:
        run = store.get_training_run(state['runs'][version])
        require(run and run['status'] == 'SUCCEEDED' and run['dataset_version'] == version
                and run['base_model'] == state['training_base'] and run['algorithm'] == 'sft'
                and run['config']['output_format'] == wm.DESKTOP_FORMAT, 'wrong or unfinished run')
        adapter = run['metrics']['model_version']
        model = store.get_model_version(adapter + '-merged')
        require(model and model['metrics'].get('merged_from') == adapter
                and model['metrics'].get('output_format') == wm.DESKTOP_FORMAT
                and model['metrics'].get('memory_profile') == wm.PATCH, 'merge or protocol mismatch')
        models.append(adapter + '-merged')
    require(len(set(models)) == 2, 'identical arms')
    store.require_full_weights(models)
    return models


def run(args, settings, common, root):
    data = settings.data_dir.resolve()
    stage = args.stage
    path = root / 'round.json'
    state = ow.read(path) if path.exists() else {}
    def update(status, **fields):
        state.update(status=status, **fields)
        ow.save(path, state)
        print(status, flush=True)
    if stage == 'diagnose':
        require(not state and args.eval_id and args.base, 'new V4 diagnostic source required')
        with connect(settings) as db:
            db.read_only = True
            source = base_training_run(db, args.base)
            require(source and source['status'] == 'SUCCEEDED' and source['dataset_version'] == qc.V4,
                    'expected a successful V4 source')
            store = RegistryStore(db)
            run = store.get_training_run(source['run_id'])
            init = base_training_run(db, run['base_model'])
            require(init and init['dataset_version'] == qc.MERGED and init['status'] == 'SUCCEEDED', 'wrong V3 parent')
            rows = ow.trials(db, args.eval_id, settings.osworld_tasks_dir)
            diagnosis = ow.diagnose(rows, args.base)
            require(not diagnosis['counts'].get('infra') and not diagnosis['incomplete_evidence'], 'incomplete source')
        return update('DIAGNOSED', source=args.eval_id, diagnostic_model=args.base, training_base=run['base_model'],
                      contract=pipeline.check_policy(), task_digest=qc.digest(ow.task_set()), diagnosis=diagnosis,
                      priority=v5.priority(diagnosis), runs={})
    require(state and state['contract'] == pipeline.check_policy() and state['task_digest'] == qc.digest(ow.task_set()),
            'missing or stale V5 round')
    status = state['status']
    if stage == 'advance':
        stage = {'DIAGNOSED': 'build' if v5.status(data)['ready'] else 'record', 'CANDIDATE': 'publish',
                 'BUILT': 'train', 'SUBMITTED': 'evaluate', 'EVALUATING': 'verdict'}.get(status)
        require(stage, 'no automatic transition')
    if stage in ('resume', 'record'):
        require(status == 'DIAGNOSED', 'recording closed')
        if stage == 'resume':
            v5.resume(data)
        return pipeline.record(data, state, args.wave, args.jobs, args.attempts)
    if stage == 'preview':
        dest = root/'checks'/str(time.time_ns())
        report = assembly_pipeline().assemble(data, dest)
        return update(status, preview=dict(report, path=dest.name))
    require(not (root/'STOP').exists(), 'round paused')
    if stage == 'build':
        require(status == 'DIAGNOSED' and v5.status(data)['ready'], 'need 100 complete verified episodes')
        candidate = root/'candidates'/str(time.time_ns())
        manifests = {}
        for arm in ARMS:
            assembly_pipeline().assemble(data, candidate/arm, complete=True, control=arm == v5.CONTROL)
            manifests[arm] = qc.sha((candidate/arm/'manifest.json').read_bytes())
        return update('CANDIDATE', bundle=candidate.name, manifests=manifests)
    require(stage in ('publish', 'train', 'evaluate', 'verdict', 'promote'), 'unsupported stage')
    require(all(v5.APPROVED.get(a) and v5.APPROVED[a] == state.get('manifests', {}).get(a) for a in ARMS),
            'both V5 release digests require independent approval')
    cp = ControlPlane('http://127.0.0.1:' + str(settings.console_port), settings.console_password.get_secret_value(), timeout=180)
    if stage == 'publish':
        require(status == 'CANDIDATE', 'not built')
        with connect(settings) as db:
            db.autocommit = True
            for arm in ARMS:
                digest = common.publish(root/'candidates'/state['bundle']/arm, cp, db, version=arm)
                require(digest == state['manifests'][arm], 'publication mismatch')
        return update('BUILT', dataset=v5.VERSION)
    if stage == 'train':
        require(status == 'BUILT', 'not published')
        with connect(settings) as db:
            store = RegistryStore(db)
            store.require_full_weights([state['training_base']])
            require(store.continuation_adapter(state['training_base']), 'original adapter unavailable')
            datasets = {d['dataset_version']: d for d in store.list_datasets()}
            for arm in ARMS:
                local = common.LOCAL.parent / arm
                require(datasets[arm]['source'] == (local/'train.jsonl').as_uri(), 'wrong registered source')
                for location in (local, common.to_cfs(str(local))):
                    v5.verify_release(arm, location, image_root=local)
        # One request per call. Do not recycle attestations or services between training arms.
        arm = next(a for a in ARMS if a not in state['runs'])
        body = request(common, 'train', state, arm)
        ow.save(root/arm/'train-request.json', body)
        common.preflight(root/arm, 'train', body)
        res = cp.call('POST', '/api/v1/training/runs', body, {'Idempotency-Key': arm + ':train'})
        state['runs'][arm] = res['run_id']
        return update('SUBMITTED' if len(state['runs']) == 2 else 'BUILT')
    require(status == {'evaluate':'SUBMITTED', 'verdict':'EVALUATING', 'promote':'REVIEWED'}[stage], 'wrong stage')
    with connect(settings) as db:
        pair = checked_pair(RegistryStore(db), state)
        if stage == 'evaluate':
            state.update(base=pair[0], candidate=pair[1], run_id=state['runs'][v5.VERSION])
            body = request(common, stage, state)
            ow.save(root/'evaluate-request.json', body)
            common.preflight(root, stage, body)
        else:
            require(pair == [state['base'], state['candidate']] and state['run_id'] == state['runs'][v5.VERSION], 'changed pair')
            rows = ow.trials(db, state['eval_id'], settings.osworld_tasks_dir, pair=pair,
                             run_id=state['run_id'], protocol=wm.DESKTOP_FORMAT)
            decision = ow.verdict(rows, *pair)
            if stage == 'verdict':
                return update('EVALUATING' if decision['invalid'] else 'REVIEWED', decision=decision)
            require(decision['eligible'] and decision == state['decision'] and args.confirm == pair[1],
                    'explicit eligible candidate required')
            return update('PROMOTED', champion=pair[1])
    res = cp.call('POST', '/api/v1/evaluations', body, {'Idempotency-Key': state['run_id'] + ':paired'})
    update('EVALUATING', eval_id=res['eval_id'])


def dispatch(args, settings, common):
    root = v5.work(settings.data_dir.resolve())
    root.mkdir(parents=True, exist_ok=True)
    if args.stage == 'pause':
        return v5.pause(settings.data_dir.resolve())
    fd = os.environ.pop('ALVAREZ_V5_LOCK_FD', None)
    with (os.fdopen(int(fd), 'a') if fd else (root/'lock').open('a')) as lock:
        require(os.path.samestat(os.fstat(lock.fileno()), (root/'lock').stat()), 'unexpected V5 lock')
        os.set_inheritable(lock.fileno(), False)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        step = dict(stage=args.stage, wave=args.wave, started=time.time(), status='running')
        ow.save(root/'last-step.json', step)
        try:
            run(args, settings, common, root)
        except Exception as exc:
            ow.save(root/'last-step.json', dict(step, status='failed', error=type(exc).__name__))
            raise
        ow.save(root/'last-step.json', dict(step, status='finished', ended=time.time()))
