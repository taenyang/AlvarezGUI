import copy
import fcntl
import json
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from alvarezgui.h800_launcher import H800Launcher, deployment_manifest
from alvarezgui.h800_pool import RL_ROLLOUT, RL_TRAINER, PodPool, slots, worker, work_dir


class Cluster:
    def __init__(self):
        self.deployments = {}
        self.pods = {}

    def __call__(self, *args, stdin=None):
        if args[0] == 'apply':
            obj = json.loads(stdin)
            self.deployments[obj['metadata']['name']] = obj
            return ''
        if args[:2] == ('get', 'deployments'):
            return json.dumps({'items': [d for d in self.deployments.values() if 'alvarez-pool' in d['metadata']['labels']]})
        if args[:2] == ('get', 'pods'):
            labels = dict(item.split('=', 1) for item in args[3].split(','))
            matches = [p for p in self.pods.values() if labels.items() <= p['metadata']['labels'].items()]
            if args[-1] == 'name':
                return 'pod/old' if matches else ''
            return json.dumps({'items': matches})
        if args[:3] == ('get', 'deployment', '-l'):
            owner = args[3].split('=', 1)[1]
            return ' '.join(n for n, d in self.deployments.items() if d['metadata']['labels'].get('alvarez-run') == owner)
        if args[:2] == ('get', 'deployment'):
            return args[2] if args[2] in self.deployments else ''
        if args[:3] == ('delete', 'deployment', '-l') and '--cascade=foreground' in args:
            assert '--wait=true' in args
            labels = dict(item.split('=', 1) for item in args[3].split(','))
            name = labels['gpu-be-label']
            assert labels.items() <= self.deployments[name]['metadata']['labels'].items()
            del self.deployments[name]
            if not getattr(self, 'keep_pod', False):
                del self.pods[name]
            return ''
        if args[:2] == ('delete', 'deployment'):
            if args[2] == '-l':
                owner = args[3].split('=')[1]
                for n, obj in list(self.deployments.items()):
                    if obj['metadata']['labels'].get('alvarez-run') == owner:
                        del self.deployments[n]
            else:
                self.deployments.pop(args[2], None)
            return ''
        raise AssertionError(args)


def setup(root, config='2'):
    launch = H800Launcher(MagicMock(), kubectl=['kubectl'], root=root, template='t', pool=config)
    gpu = {'baidu.com/gpu_count_best_effort': '1'}
    launch._template = {'metadata': {'namespace': 'ns'}, 'spec': {'template': {'metadata': {}, 'spec': {
        'priorityClassName': 'system-cluster-critical', 'containers': [
            {'name': 'gpu', 'resources': {'limits': gpu, 'requests': dict(gpu)}}]}}}}
    launch.kube = Cluster()
    launch.pool.reconcile(deployment_manifest)
    for name, obj in launch.kube.deployments.items():
        template = copy.deepcopy(obj['spec']['template'])
        template['metadata']['uid'] = name + '-uid'
        template['status'] = {'phase': 'Running', 'podIP': '10.0.0.8',
                              'conditions': [{'type': 'Ready', 'status': 'True'}],
                              'containerStatuses': [{'restartCount': 3}]}
        launch.kube.pods[name] = template
        report(launch, name)
    launch.pool.reconcile(deployment_manifest)
    return launch


def report(launch, name, job=None, age=0):
    uid = launch.kube.pods[name]['metadata']['uid']
    (launch.pool.directory / name / 'worker.json').write_text(json.dumps(dict(uid=uid, job=job, time=time.time()-age)))


def staged(launch, owner='run_abc', index=None, cards=2):
    path = work_dir(launch.root, dict(owner=owner, index=index))
    path.mkdir(parents=True)
    (path/'spec.json').write_text(json.dumps(dict(cards=cards, index=index, model_version=f'v{index}')))
    (path/'pod.sh').write_text('exec sleep 60\n')
    if index is not None:
        (path/'token').write_text('test')
    return path


def test_heartbeat_resizes_before_dispatch_and_drains_busy_slot(tmp_path):
    launch = setup(tmp_path, '')
    counts = {'pool_2g': 2, 'pool_1g': 1}
    beats = []

    def call(method, path, *args):
        if path.endswith('/heartbeat'):
            beats.append(args[0])
            return {'capacity': counts}
        return {'run': None} if path.endswith('/claim') else []

    launch.cp.call.side_effect = call
    launch.tick()
    assert len(launch.kube.deployments) == 3
    launch.tick()
    assert len(beats[-1]['resources']['pod_pool']) == 3
    assert beats[-1]['capacity']['pool_2g'] == 0
    counts.update(pool_2g=0, pool_1g=0)
    launch.tick()
    assert not launch.kube.deployments
    launch = setup(tmp_path, '2')
    name = launch.apply_deployment('run_abc', staged(launch))
    launch.cp.call.side_effect = call
    launch.tick()
    assert launch.pool.status[name]['draining']
    launch.pool.release('run_abc')
    launch.tick()
    assert not launch.kube.deployments


def test_pool_shape_and_ownership(tmp_path):
    assert slots('') == {}
    assert list(slots('2, 2,1').values()) == [2,2,1]
    with pytest.raises(ValueError):
        slots('3')
    with pytest.raises(ValueError):
        work_dir(tmp_path, dict(owner='run_../escape', index=None))
    launch = setup(tmp_path)
    slot, = launch.pool.desired
    pod = launch.kube.pods[slot]
    assert 'priorityClassName' not in pod['spec'] and not pod['spec']['shareProcessNamespace']
    assert 'alvarez-run' not in pod['metadata']['labels']
    assert Path(pod['spec']['containers'][0]['command'][-1]).exists()
    assert launch.pool.status[slot]['state'] == 'idle'
    work = staged(launch)
    assert launch.apply_deployment('run_abc', work) == slot
    assert launch.apply_deployment('run_abc', work) == slot
    assert launch.apply_deployment('run_other', staged(launch, 'run_other')) != slot
    assert len(launch.kube.deployments) == 2
    assert launch.pool.find('run_other') is None
    # No double launch on restart, including while the lease is waiting for a new pod.
    launch.pool = PodPool(launch, '', launch.pool.image, launch.pool.python)
    launch.kube.pods.clear()
    launch.pool.reconcile(deployment_manifest)
    launch.relay = MagicMock()
    assert not launch.trained('run_abc', work, work)
    assert len(launch.kube.deployments) == 2 and launch.pool.find('run_abc') == slot
    (work/'COMPLETE').touch()
    assert launch.trained('run_abc', work, work)
    assert slot in launch.kube.deployments and not launch.pool.find('run_abc')
    launch.pool.reconcile(deployment_manifest)
    assert slot not in launch.kube.deployments


@pytest.mark.parametrize('case', ['pending', 'stale', 'old_uid', 'wrong_size', 'terminating', 'wrong_image', 'unready'])
def test_never_claim_ineligible_pod(tmp_path, case):
    launch = setup(tmp_path)
    name, = launch.pool.desired
    p = launch.kube.pods[name]
    if case == 'stale': report(launch, name, age=90)
    if case == 'pending': p['status']['phase'] = 'Pending'
    if case == 'unready': p['status']['conditions'][0]['status'] = 'False'
    if case == 'old_uid': p['metadata']['uid'] = 'new'
    if case == 'terminating': p['metadata']['deletionTimestamp'] = 'now'
    if case == 'wrong_image': p['spec']['containers'][0]['image'] = 'old'
    launch.pool.reconcile(deployment_manifest)
    work = staged(launch, cards=1 if case == 'wrong_size' else 2)
    assert launch.apply_deployment('run_abc', work) == 'alvarez-train-abc'
    assert not list(launch.pool.leases())


def test_eval_two_models_and_endpoint_fencing(tmp_path):
    launch = setup(tmp_path, '2,2')
    launch.healthy = MagicMock(return_value=True)
    eid = 'eval_pair'
    a, b = [staged(launch, eid, i) for i in range(2)]
    folder = a.parents[1]
    (folder/'spec.json').write_text('{"pods":"per-model"}')
    evaluation = dict(eval_id=eid, model_versions=['v0', 'v1'], model_endpoints={})
    first, second = [launch.apply_model_pod(eid, m) for m in (a,b)]
    assert first != second and len(launch.kube.deployments) == 2
    (a/'ready.json').write_text('{"port":1234}')
    launch.advance_serving(evaluation, folder)
    launch.healthy.assert_not_called()  # a stale ready.json alone cannot publish
    job = dict(launch.pool.leases())[first]
    report(launch, first, job['id'])
    launch.advance_serving(evaluation, folder)
    launch.healthy.assert_called_once_with('http://10.0.0.8:1234', 'test')
    evaluation['model_endpoints'] = {'v0': 'http://10.0.0.8:1234'}
    launch.kube.pods[first]['metadata']['uid'] = 'replacement'
    launch.pool.reconcile(deployment_manifest)
    launch.advance_serving(evaluation, folder)
    assert launch.cp.call.call_args.args[2]['endpoint'] is None
    evaluation['active_versions'] = ['v1']
    launch.advance_serving(evaluation, folder)
    assert not launch.pool.find(eid, 0) and launch.pool.find(eid, 1) == second
    launch.stop_serving(eid, folder, 'finished')
    assert not list(launch.pool.leases()) and len(launch.kube.deployments) == 2
    launch.pool.reconcile(deployment_manifest, drain=True)
    assert not launch.kube.deployments


def pending_pod(launch, name):
    pod = copy.deepcopy(launch.kube.deployments[name]['spec']['template'])
    pod['status'] = {'phase': 'Pending'}
    launch.kube.pods[name] = pod
    return pod


def test_preempted_sft_moves_only_after_previous_writer_exits(tmp_path):
    launch = setup(tmp_path, '2,2')
    launch.relay = MagicMock()
    work = staged(launch)
    checkpoint = work / 'resume' / 'step-0000003200'
    checkpoint.mkdir(parents=True)
    (checkpoint / 'training_state.json').write_text('{"updates":100}')
    old = launch.apply_deployment('run_abc', work)
    before = dict(launch.pool.leases())
    pending_pod(launch, old)['metadata']['uid'] = 'replacement'
    launch.pool.reconcile(deployment_manifest)
    with (launch.pool.directory / old / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert not launch.trained('run_abc', work, work)
        assert dict(launch.pool.leases()) == before
    assert not launch.trained('run_abc', work, work)
    (target, job), = launch.pool.leases()
    assert (target, job['owner'], job['index']) == ('alvarez-pool-2g-1', 'run_abc', None)
    assert job['id'] != before[old]['id'] and work_dir(launch.root, job) == work
    assert (checkpoint / 'training_state.json').read_text() == '{"updates":100}'
    assert not launch.trained('run_abc', work, work)
    assert dict(launch.pool.leases()) == {target: job}
    assert set(launch.kube.deployments) == {old, target}


def test_pooled_sft_retries_if_target_disappears(tmp_path, monkeypatch):
    launch = setup(tmp_path, '2,2')
    launch.relay = MagicMock()
    work = staged(launch)
    old = launch.apply_deployment('run_abc', work)
    pending_pod(launch, old)['metadata']['uid'] = 'replacement'
    launch.pool.reconcile(deployment_manifest)
    with monkeypatch.context() as patch:
        patch.setattr(launch.pool, 'claim', lambda *args: None)
        assert not launch.trained('run_abc', work, work)
    assert not list(launch.pool.leases()) and len(launch.kube.deployments) == 2
    launch.pool.reconcile(deployment_manifest)
    assert not launch.trained('run_abc', work, work)
    assert launch.pool.find('run_abc') == 'alvarez-pool-2g-1'
    assert len(launch.kube.deployments) == 2


@pytest.mark.parametrize('case', ['running', 'bound', 'starting', 'terminating', 'mismatch', 'stale', 'busy'])
def test_pooled_sft_keeps_lease_without_safe_transfer(tmp_path, case):
    launch = setup(tmp_path, '2,1' if case == 'mismatch' else '2,2')
    launch.relay = MagicMock()
    work = staged(launch)
    slot = launch.apply_deployment('run_abc', work)
    if case != 'running':
        pod = pending_pod(launch, slot)
        pod['metadata']['uid'] = 'replacement'
        if case == 'bound': pod['spec']['nodeName'] = 'allocated'
        if case == 'starting': pod['status']['containerStatuses'] = [{'restartCount': 1}]
        if case == 'terminating': pod['metadata']['deletionTimestamp'] = 'now'
        if case == 'stale': report(launch, 'alvarez-pool-2g-1', age=100)
        if case == 'busy': launch.apply_deployment('run_other', staged(launch, 'run_other'))
    before = dict(launch.pool.leases())
    launch.pool.reconcile(deployment_manifest)
    assert not launch.trained('run_abc', work, work)
    assert dict(launch.pool.leases()) == before


def test_preempted_eval_moves_to_finished_peers_slot(tmp_path):
    launch = setup(tmp_path, '2,2')
    eid = 'eval_pair'
    a, b = [staged(launch, eid, i) for i in range(2)]
    folder = a.parents[1]
    (folder / 'spec.json').write_text('{"pods":"per-model"}')
    first, second = [launch.apply_model_pod(eid, m) for m in (a, b)]
    before = dict(launch.pool.leases())
    report(launch, first, before[first]['id'])
    replacement = pending_pod(launch, second)
    replacement['metadata']['uid'] = 'replacement'
    (b / 'ready.json').write_text('{"port":1234}')
    evaluation = dict(eval_id=eid, model_versions=['v0', 'v1'], active_versions=['v1'])
    launch.pool.reconcile(deployment_manifest)
    launch.advance_serving(evaluation, folder)
    # Finished peer has released its lease, but its worker hasn't recycled yet.
    assert dict(launch.pool.leases()) == {second: before[second]}
    report(launch, first)
    launch.pool.reconcile(deployment_manifest)
    with (launch.pool.directory / second / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        launch.advance_serving(evaluation, folder)
        assert dict(launch.pool.leases()) == {second: before[second]}
        assert (b / 'ready.json').exists()
    launch.advance_serving(evaluation, folder)
    (slot, job), = launch.pool.leases()
    assert (slot, job['owner'], job['index']) == (first, eid, 1)
    assert job['id'] != before[second]['id'] and job['uid'] == before[first]['uid']
    assert not (b / 'ready.json').exists()
    assert set(launch.kube.deployments) == {first, second}
    launch.cp.call.assert_not_called()
    report(launch, first, job['id'])
    (b / 'ready.json').write_text('{"port":4321}')
    launch.healthy = MagicMock(return_value=True)
    launch.advance_serving(evaluation, folder)
    assert launch.cp.call.call_args.args[2]['endpoint'] == 'http://10.0.0.8:4321'


def test_eval_recovers_if_idle_target_disappears_during_transfer(tmp_path, monkeypatch):
    launch = setup(tmp_path, '2,2')
    eid = 'eval_race'
    work = staged(launch, eid, 0)
    folder = work.parents[1]
    (folder / 'spec.json').write_text('{"pods":"per-model"}')
    old = launch.apply_model_pod(eid, work)
    pending_pod(launch, old)['metadata']['uid'] = 'replacement'
    launch.pool.reconcile(deployment_manifest)
    evaluation = dict(eval_id=eid, model_versions=['v0'])
    with monkeypatch.context() as patch:
        patch.setattr(launch.pool, 'claim', lambda *args: None)
        launch.advance_serving(evaluation, folder)
    assert not list(launch.pool.leases()) and len(launch.kube.deployments) == 2
    launch.pool.reconcile(deployment_manifest)
    launch.advance_serving(evaluation, folder)
    assert launch.pool.find(eid, 0) == 'alvarez-pool-2g-1'
    assert len(launch.kube.deployments) == 2


@pytest.mark.parametrize('case', ['loading', 'published', 'terminating', 'mismatch', 'stale'])
def test_eval_pool_failover_keeps_original_lease(tmp_path, case):
    launch = setup(tmp_path, '2,1' if case == 'mismatch' else '2,2')
    eid = 'eval_x'
    work = staged(launch, eid, 0)
    folder = work.parents[1]
    (folder / 'spec.json').write_text('{"pods":"per-model"}')
    slot = launch.apply_model_pod(eid, work)
    before = dict(launch.pool.leases())
    evaluation = dict(eval_id=eid, model_versions=['v0'])
    if case != 'loading':
        pod = pending_pod(launch, slot)
        pod['metadata']['uid'] = 'replacement'
        if case == 'terminating': pod['metadata']['deletionTimestamp'] = 'now'
        if case == 'published': evaluation['model_endpoints'] = {'v0': 'http://old'}
        if case == 'stale': report(launch, 'alvarez-pool-2g-1', age=100)
    launch.pool.reconcile(deployment_manifest)
    launch.advance_serving(evaluation, folder)
    assert dict(launch.pool.leases()) == before
    if case == 'published':
        assert launch.cp.call.call_args.args[2]['endpoint'] is None


def test_pending_eval_moves_only_unbound_model_to_newly_idle_slot(tmp_path):
    launch = setup(tmp_path)
    slot, = launch.pool.desired
    report(launch, slot, age=100)
    eid = 'eval_pair'
    models = [staged(launch, eid, i) for i in range(2)]
    folder = models[0].parents[1]
    (folder / 'spec.json').write_text('{"pods":"per-model"}')
    evaluation = dict(eval_id=eid, model_versions=['v0', 'v1'], model_endpoints={})
    names = [launch.apply_model_pod(eid, work) for work in models]
    pending_pod(launch, names[0])['spec']['nodeName'] = 'pulling-image'
    pending_pod(launch, names[1])
    launch.advance_serving(evaluation, folder)
    assert all(n in launch.kube.deployments for n in names)
    report(launch, slot)
    launch.pool.reconcile(deployment_manifest)
    launch.advance_serving(evaluation, folder)
    assert launch.pool.find(eid, 1) == slot and not launch.pool.find(eid, 0)
    assert set(launch.kube.deployments) == {slot, names[0]}
    launch.advance_serving(evaluation, folder)
    assert len(list(launch.pool.leases())) == 1


@pytest.mark.parametrize('case', ['waiting', 'running', 'deleting', 'bound', 'different_script', 'lingering'])
def test_pending_training_takeover_is_fenced(tmp_path, case):
    launch = setup(tmp_path)
    launch.relay = MagicMock()
    slot, = launch.pool.desired
    report(launch, slot, age=100)
    work = staged(launch)
    name = launch.apply_deployment('run_abc', work)
    pod = pending_pod(launch, name)
    if case == 'running': pod['status']['phase'] = 'Running'
    if case == 'deleting': pod['metadata']['deletionTimestamp'] = 'now'
    if case == 'bound': pod['spec']['nodeName'] = 'node'
    if case == 'different_script': pod['spec']['containers'][0]['command'] = ['other']
    if case == 'lingering': launch.kube.keep_pod = True
    report(launch, slot)
    launch.pool.reconcile(deployment_manifest)
    assert not launch.trained('run_abc', work, work)
    assert (launch.pool.find('run_abc') == slot) == (case == 'waiting')
    assert (name not in launch.kube.deployments) == (case in ('waiting', 'lingering'))
    if case == 'lingering':
        launch.kube.pods[name]['metadata']['deletionTimestamp'] = 'now'
        assert not launch.trained('run_abc', work, work)
        assert not launch.pool.find('run_abc') and name not in launch.kube.deployments
        del launch.kube.pods[name]
        assert not launch.trained('run_abc', work, work)
        assert launch.pool.find('run_abc') == slot


@pytest.mark.parametrize('rsi_owner', [None, 'rsi_' + '1'*16], ids=['manual', 'rsi'])
@pytest.mark.parametrize('fallback', [False, True])
def test_deployment_pool_lease_restart_health_and_cleanup(tmp_path, fallback, rsi_owner):
    launch = setup(tmp_path)
    slot, = launch.pool.desired
    model = tmp_path / 'model'
    model.mkdir()
    (model / 'config.json').write_text('{}')
    with (model / 'model.safetensors').open('wb') as f:
        f.truncate(70_000_000_000)
    launch.serving_model = lambda version: model
    launch.snapshot_source = MagicMock()
    launch.healthy = MagicMock(return_value=True)
    row = dict(model_version='base', rsi_owner=rsi_owner, requested_epoch=1, endpoint=None, error=None)
    rows = [row]
    def call(method, path, body=None):
        if method == 'GET':
            return rows
        assert path == '/internal/v1/deployments/base/endpoint'
        assert body['rsi_owner'] == row['rsi_owner']
        row.update(body)
    launch.cp.call.side_effect = call
    if fallback:
        report(launch, slot, age=90)
    launch.tick_deployments()
    work = launch.deployment_work('base')
    owner = (work / 'pool-owner').read_text()
    spec = json.loads((work / 'spec.json').read_text())
    assert spec.get('public_deployment', False) is (rsi_owner is None)
    if rsi_owner:
        assert (work / 'rsi-owner').read_text() == rsi_owner
        assert owner.startswith(f'eval_{rsi_owner}_')
    else:
        assert not (work / 'rsi-owner').exists()
        assert owner.startswith('eval_manual_')
    if fallback:
        (work / 'rsi-owner').unlink(missing_ok=True)  # legacy student without explicit ownership
        name = launch.deployment_pod_name('base')
        pending_pod(launch, name)
        assert not launch.pool.find(owner, 0)
        report(launch, slot)
        launch.tick_deployments()
    assert launch.pool.find(owner, 0) == slot
    assert list(launch.kube.deployments) == [slot]
    assert not launch.serving_dirs() and not launch.active_dirs()
    job = dict(launch.pool.leases())[slot]
    assert work_dir(tmp_path, job).resolve() == work
    (work / 'ready.json').write_text('{"port":4321}')
    launch.tick_deployments()
    assert not row['endpoint']  # no worker acknowledgement yet
    report(launch, slot, job['id'])
    launch.pool = PodPool(launch, '2', launch.pool.image, launch.pool.python)
    launch.pool.reconcile(deployment_manifest)
    launch.tick_deployments()
    assert row['endpoint'] == 'http://10.0.0.8:4321'
    launch.tick_deployments()
    assert row['rsi_owner'] == rsi_owner
    assert (work / 'rsi-owner').exists() == bool(rsi_owner)
    launch.kube.pods[slot]['metadata']['uid'] = 'replacement'
    launch.pool.reconcile(deployment_manifest)
    launch.tick_deployments()
    assert not row['endpoint'] and len(list(launch.pool.leases())) == 1
    report(launch, slot, job['id'])
    launch.tick_deployments()
    assert row['endpoint']
    rows.clear()
    launch.tick_deployments()
    assert not work.exists() and not launch.deployment_pool_work(owner).is_symlink()
    assert not list(launch.pool.leases()) and list(launch.kube.deployments) == [slot]


@pytest.mark.parametrize('bound', [False, True])
def test_legacy_manual_deployment_only_moves_while_unscheduled(tmp_path, bound):
    launch = setup(tmp_path, '1')
    slot, = launch.pool.desired
    row = dict(model_version='base', requested_epoch=1, endpoint=None, error=None)
    launch.cp.call.return_value = [row]
    work = launch.deployment_work('base')
    work.mkdir(parents=True)
    (work / 'requested.json').write_text('1')
    (work / 'spec.json').write_text('{}')
    (work / 'token').write_text('original')
    (work / 'pod.sh').touch()
    launch.apply_deployment_pod('base', work)
    name = launch.deployment_pod_name('base')
    pod = pending_pod(launch, name)
    if bound:
        pod['spec']['nodeName'] = 'assigned'
    launch.tick_deployments()
    assert (work / 'token').read_text() == 'original'
    assert (name in launch.kube.deployments) == bound
    assert launch.pool.find((work / 'pool-owner').read_text(), 0) == (None if bound else slot)


def test_manual_failure_returns_slot_and_retry_uses_new_lease(tmp_path):
    launch = setup(tmp_path, '1')
    launch.snapshot_source = MagicMock()
    launch.serving_model = lambda version: tmp_path
    row = dict(model_version='base', requested_epoch=1, endpoint=None, error=None)
    launch.cp.call.return_value = [row]
    launch.tick_deployments()
    work = launch.deployment_work('base')
    slot, job = next(launch.pool.leases())
    (work / 'FAILED').write_text('load failed')
    launch.tick_deployments()
    assert not list(launch.pool.leases()) and slot in launch.kube.deployments
    assert not launch.deployment_pool_work(job['owner']).is_symlink()
    assert launch.cp.call.call_args.args[2]['error'] == 'load failed'
    row['requested_epoch'] = 2
    launch.tick_deployments()
    retry = dict(launch.pool.leases())[slot]
    assert retry['owner'] != job['owner'] and retry['id'] != job['id']


def test_cluster_switch_waits_for_student_but_releases_manual_slot(tmp_path):
    launch = setup(tmp_path, '1,1')
    launch.clusters.append(('other', ['k2'], 't2'))
    launch.snapshot_source = MagicMock()
    launch.serving_model = lambda version: tmp_path
    launch.start_deployment('public')
    launch.start_deployment('student', 'rsi_' + 'a'*16)
    launch.switch_cluster(2)
    assert launch.cluster_pending == 'other' and len(list(launch.pool.leases())) == 2
    launch.stop_deployment('student', launch.deployment_work('student'))
    old_pool = launch.pool.directory
    launch.switch_cluster(2)
    assert launch.cluster == 'other' and launch.cluster_pending is None
    assert not launch.deployment_dirs() and not launch.kube.deployments
    assert not list(old_pool.glob('*/lease.json'))


def test_rsi_failed_staging_keeps_ownership_without_slot(tmp_path):
    launch = setup(tmp_path)
    row = dict(model_version='base', rsi_owner='rsi_' + 'a'*16, requested_epoch=2, endpoint=None, error=None)
    def call(method, path, body=None):
        if method == 'GET':
            return [row]
        assert body['rsi_owner'] == row['rsi_owner']
        row.update(body)
    launch.cp.call.side_effect = call
    launch.snapshot_source = MagicMock(side_effect=ValueError('staging error'))
    for _ in range(3):
        launch.tick_deployments()
    launch.snapshot_source.assert_called_once()
    assert 'staging error' in row['error'] and not list(launch.pool.leases())


def stage_rl(launch):
    model = launch.root / 'model'
    model.mkdir()
    (model / 'config.json').write_text('{"model_type":"qwen3_5_moe"}')
    with (model / 'model.safetensors').open('wb') as f:
        f.truncate(70_000_000_000)
    run = dict(run_id='run_abc', algorithm='dr_grpo', base_model='base',
               config=dict(rounds=2, route_replay=True, rollout_trace_sidecar=True))
    folder = launch.runs_root / run['run_id']
    folder.mkdir(parents=True)
    (folder / 'run.json').write_text(json.dumps(run))
    (folder / 'online.json').write_text(json.dumps(dict(round=0, resident=True,
                                                        policy_version='base', policy_path=str(model))))
    launch.healthy = MagicMock(return_value=True)
    launch.agent.finished_rollouts.return_value = None
    assert not launch.advance_online(run, folder)
    return run, folder


def test_rl_resident_pair_replay_restart_and_cancel(tmp_path):
    launch = setup(tmp_path, '2,2')
    run, folder = stage_rl(launch)
    rid, serve = run['run_id'], folder / 'serve'
    roll, train = launch.pool.find(rid, RL_ROLLOUT), launch.pool.find(rid, RL_TRAINER)
    assert {roll, train} == set(launch.pool.desired) == set(launch.kube.deployments)
    leases = dict(launch.pool.leases())
    assert work_dir(tmp_path, leases[train]) == folder
    assert work_dir(tmp_path, leases[roll]) == serve
    spec = json.loads((serve / 'spec.json').read_text())
    assert spec['route_dir'] == str(folder / 'routes') and spec['trace_dir'] == str(folder / 'traces')
    assert '--enable-return-routed-experts' in spec['sglang_args']
    (serve / 'current.json').write_bytes((serve / 'next.json').read_bytes())
    (serve / 'ready.json').write_text('{"port":1234}')
    launch.pool = PodPool(launch, '', launch.pool.image, launch.pool.python)
    launch.pool.reconcile(deployment_manifest)
    assert dict(launch.pool.leases()) == leases  # restart + shrink before first train spec
    launch.advance_online(run, folder)
    launch.healthy.assert_not_called()
    report(launch, roll, leases[roll]['id'])
    launch.advance_online(run, folder)
    launch.healthy.assert_called_once_with('http://10.0.0.8:1234', (serve / 'token').read_text())
    launch.agent.request_rollouts.assert_called_once()
    (serve / 'FAILED').write_text('preempted')
    launch.advance_online(run, folder)
    updated = dict(launch.pool.leases())
    assert updated[roll]['id'] != leases[roll]['id'] and updated[train] == leases[train]
    assert launch.cp.call.call_args.args[2]['endpoint'] is None
    (serve / 'ready.json').write_text('{"port":1234}')
    launch.advance_online(run, folder)
    assert launch.cp.call.call_args.args[2]['endpoint'] is None  # old acknowledgement
    (folder / 'round-0' / 'FAILED').write_text('preempted')
    launch.trained_resident(rid, folder, folder / 'round-0')
    assert dict(launch.pool.leases())[train]['id'] != leases[train]['id']
    launch.cp.call.return_value = {'status': 'CANCELED'}
    launch.advance(folder)
    assert not list(launch.pool.leases()) and set(launch.kube.deployments) == {roll, train}


@pytest.mark.parametrize('role', [RL_ROLLOUT, RL_TRAINER])
def test_rl_pending_takeover_only_when_unbound(tmp_path, role):
    launch = setup(tmp_path, '2,2')
    first, second = launch.pool.desired
    report(launch, second, age=100)
    if role == RL_ROLLOUT:
        report(launch, first, age=100)
    run, folder = stage_rl(launch)
    rid = run['run_id']
    if role == RL_TRAINER:
        assert launch.pool.find(rid, RL_ROLLOUT) == first
    name = launch.worker_name(rid) if role == RL_TRAINER else launch.resident_rollout_name(rid)
    pod = pending_pod(launch, name)
    pod['spec']['nodeName'] = 'already-allocated'
    report(launch, second)
    launch.advance_online(run, folder)
    assert not launch.pool.find(rid, role) and name in launch.kube.deployments
    pod['spec'].pop('nodeName')
    launch.advance_online(run, folder)
    assert launch.pool.find(rid, role) == second and name not in launch.kube.deployments
    launch.advance_online(run, folder)
    assert name not in launch.kube.deployments


def test_rl_old_worker_cannot_take_over_pending_deployments(tmp_path):
    launch = setup(tmp_path)
    slot, = launch.pool.desired
    launch.kube.pods[slot]['spec']['containers'][0]['command'][-1] = '/older/worker.py'
    launch.pool.reconcile(deployment_manifest)
    run, folder = stage_rl(launch)
    rid = run['run_id']
    names = {launch.worker_name(rid), launch.resident_rollout_name(rid)}
    for name in names:
        pending_pod(launch, name)
    launch.advance_online(run, folder)
    assert not list(launch.pool.leases()) and set(launch.kube.deployments) == names | {slot}


def test_rl_worker_dispatch_and_recycle(tmp_path):
    launch = setup(tmp_path, '2,2')
    run, folder = stage_rl(launch)
    rid = run['run_id']
    slot = launch.pool.find(rid, RL_TRAINER)
    (folder / 'worker.sh').write_text('touch "$0.started"\nexec sleep 60\n')
    stop = threading.Event()
    thread = threading.Thread(target=worker, args=(launch.pool.directory / slot, slot+'-uid', stop, .02, tmp_path/'beat'))
    thread.start()
    try:
        assert wait_for(lambda: (folder / 'worker.sh.started').exists())
        launch.stop_resident_rollout(rid, folder)
        assert launch.pool.find(rid, RL_TRAINER) == slot and not launch.pool.find(rid, RL_ROLLOUT)
        launch.pool.restart(slot)
        thread.join(3)
        assert not thread.is_alive() and launch.pool.find(rid, RL_TRAINER) == slot
        (folder / 'DONE').touch()
        launch.pool.reconcile(deployment_manifest)
        assert not list(launch.pool.leases())
    finally:
        stop.set()
        thread.join(3)


def test_pool_worker_runs_staged_script_then_recycles(tmp_path):
    launch = setup(tmp_path)
    name, = launch.pool.desired
    slot = launch.pool.directory / name
    work = staged(launch)
    (work/'pod.sh').write_text('touch "$0.started"\nexec sleep 60\n')
    stop = threading.Event()
    launch.apply_deployment('run_abc', work)
    thread = threading.Thread(target=worker, args=(slot, name+'-uid', stop, .02, tmp_path/'beat'))
    thread.start()
    try:
        assert wait_for(lambda: (work/'pod.sh.started').exists() and (tmp_path/'beat').exists())
        launch.delete_deployment('run_abc')
        thread.join(3)
        assert not thread.is_alive() and not launch.pool._ready(name, None)
        assert name in launch.kube.deployments
        # Only a fresh idle heartbeat after cleanup permits the next assignment.
        report(launch, name)
        assert launch.apply_model_pod('eval_reuse', staged(launch, 'eval_reuse', 0)) == name
    finally:
        stop.set()
        thread.join(3)


def wait_for(predicate):
    for _ in range(100):
        if predicate():
            return True
        time.sleep(.02)
    return False
