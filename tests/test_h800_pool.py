import copy
import json
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from alvarezgui.h800_launcher import H800Launcher, deployment_manifest
from alvarezgui.h800_pool import PodPool, slots, worker, work_dir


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
