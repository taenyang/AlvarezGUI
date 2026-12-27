import hashlib
import json
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from alvarezgui.sft_monitor import PodMonitor, gpu_snapshot, sample_origins


def sampling(directory):
    directory.mkdir(parents=True, exist_ok=True)
    samples = [dict(sample_id=str(i), step_uid=str(step), role=role) for i, (step, role) in enumerate([
        (0, 'new_demo'), (1, 'protected_replay'), (2, 'new_correction'), (3, 'replay'),
        (0, 'memory_rebuild'), (1, 'memory_rebuild')])]
    data = ''.join(json.dumps(s) + '\n' for s in samples).encode()
    (directory / 'sampling.jsonl').write_bytes(data)
    (directory / 'manifest.json').write_text(json.dumps({'sha256': {'sampling.jsonl': hashlib.sha256(data).hexdigest()}}))
    return [dict(id=s['sample_id']) for s in samples]


def test_roles_are_not_teacher_names_and_unverified_sampling_is_omitted(tmp_path):
    assert sample_origins(tmp_path, [{'source': 'teacher'}]) is None
    rows = sampling(tmp_path)
    assert sample_origins(tmp_path, rows) == ['new', 'replay'] * 3
    assert sample_origins(tmp_path, rows[::-1]) is None
    assert sample_origins(tmp_path, rows[:-1]) is None
    (tmp_path / 'sampling.jsonl').write_bytes(b'')
    assert sample_origins(tmp_path, rows) is None


def test_gpu_probe_keeps_only_complete_readings_and_declines_host_gpus():
    with patch('alvarezgui.sft_monitor.subprocess.run') as smi:
        smi.return_value.stdout = '80, 1000\n40, 3000\n'
        assert gpu_snapshot(2) == {'gpu/sft_utilization_percent': 60, 'gpu/sft_memory_used_mib': 4000}
        with pytest.raises(ValueError):
            gpu_snapshot(1)
        smi.return_value.stdout = 'N/A, 0\n40, 3000\n'
        assert gpu_snapshot(2) == {'gpu/sft_memory_used_mib': 3000}
        smi.return_value.stdout = '101, nan\n'
        assert gpu_snapshot(1) == {}
    monitor = PodMonitor(1, 9)
    with patch('alvarezgui.sft_monitor.gpu_snapshot', side_effect=subprocess.TimeoutExpired('probe', 3)), \
         patch.object(monitor.stop, 'wait', return_value=True):
        monitor._sample()
    assert not monitor.gpu


def test_speed_uses_completed_batches_and_restarts_after_resume():
    monitor = PodMonitor(2, 20)
    monitor.gpu.append({'gpu/sft_utilization_percent': 90})
    with patch('alvarezgui.sft_monitor.time.monotonic', side_effect=[100, 102, 105]):
        assert monitor.metrics(13, 4, 10) == {}
        assert monitor.metrics(14, 4, 10) == {'gpu/sft_utilization_percent': 90}
        assert monitor.metrics(18, 4, 10) == {'train/samples_per_second': 2, 'train/eta_seconds': 1}
        assert monitor.metrics(20, 4, 10) == {'train/samples_per_second': 1.2, 'train/eta_seconds': 0}


def test_pod_relays_telemetry_alongside_sample_metrics(tmp_path):
    from alvarezgui.h800_launcher import run_pod
    work = tmp_path / 'alvarez-runs' / 'sft'
    work.mkdir(parents=True)
    rows = sampling(tmp_path / 'alvarez-data' / 'demo')
    config = dict(epochs=1, learning_rate=1e-5, gradient_accumulation=1, clip_epsilon=.2, group_size=4)
    spec = dict(run=dict(run_id='sft', algorithm='sft', config=config), base_model='m', dataset='train.jsonl',
                dataset_source='/home/alvarez-datasets/demo/train.jsonl', output_dir='out', cards=2)
    (work / 'spec.json').write_text(json.dumps(spec))
    def fake_train(*args, **kw):
        assert kw['sft_origins'] == ['new', 'replay'] * 3
        for step in range(1, 7):
            kw['on_step'](step, {'train/loss': .5})
        return {}
    with patch('alvarezgui.policy_training.load_dataset', return_value=rows), \
         patch('alvarezgui.policy_training.train', side_effect=fake_train), \
         patch.object(PodMonitor, '__enter__', lambda self: self.gpu.append({'gpu/sft_utilization_percent': 75}) or self):
        run_pod(work)
    batches = list(map(json.loads, (work / 'metrics.jsonl').read_text().splitlines()))
    assert len(batches) == 6
    assert all(any(p['name'] == 'train/loss' and p['step'] == i for p in b) for i, b in enumerate(batches, 1))
    assert any(p['name'] == 'gpu/sft_utilization_percent' for b in batches for p in b)
    assert any(p['name'] == 'train/eta_seconds' and p['value'] == 0 for p in batches[-1])


@pytest.mark.parametrize('planned', [False, True])
def test_sft_metrics_follow_actual_sample_order_and_optimizer_windows(tmp_path, planned):
    torch = pytest.importorskip('torch')
    accelerate = pytest.importorskip('accelerate')
    from alvarezgui.policy_training import train
    from alvarezgui.sft_plan import BUCKETS
    image = tmp_path / 'image.png'
    image.write_bytes(b'image')
    rows = [dict(id=str(i), group_id='T', episode_id='T:1', step_id=i, image=str(image), reward={'total': 1},
                 sft_bucket=BUCKETS[i % 5], done=True, conversations=[{'role':'user','content':'test'},
                 {'role':'assistant','content':'{"type":"back"}'}]) for i in range(55)]
    origins = ['new' if i % 2 else 'replay' for i in range(len(rows))]
    if planned:
        rows[0]['sft_weight'] = 2.
    class Model(torch.nn.Module):
        config = SimpleNamespace(model_type='minicpmv4_7')
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(()))
        def forward(self, features, use_cache=False):
            y = self.weight * features
            return SimpleNamespace(logits=torch.stack((y, -y)).repeat(1, 2, 1))
    seen, log = [], []
    def batch(_, row, *args, **kw):
        seen.append(int(row['id']))
        return {'features': torch.tensor(float(seen[-1]))}, torch.tensor([[-100, 0]])
    with patch('alvarezgui.policy_training._imports', return_value=(torch,
        lambda **kwargs: accelerate.Accelerator(cpu=True, **kwargs),
        SimpleNamespace(from_pretrained=Mock(return_value=Model())), SimpleNamespace(from_pretrained=Mock()))), \
         patch('alvarezgui.policy_training._masked_batch', side_effect=batch), patch('alvarezgui.policy_training._checkpoint'):
        train('sft', 'unused-model', rows, tmp_path, gradient_accumulation=4, learning_rate=.001,
              sft_plan={'schedule':'cosine'} if planned else None, seed=42, shuffle=True, max_grad_norm=20,
              on_step=lambda step, metrics: log.append(metrics), sft_origins=origins)
    assert seen != list(range(55)) and len(seen) == len(log) == 55
    norms = []
    for i, (index, sample) in enumerate(zip(seen, log, strict=True)):
        assert sample['train/progress'] == (i + 1) / 55
        assert ('train/curriculum_stage' in sample) == planned
        if not planned:
            assert sample['train/loss_weight'] == 1
        loss = sample['train/loss'] / sample['train/loss_weight']
        assert sample['train/loss_source/' + origins[index]] == loss
        assert sample['train/loss_bucket/' + rows[index]['sft_bucket']] == loss
        assert sample['train/loss_smooth'] == pytest.approx(sum(m['train/loss'] for m in log[max(0,i-49):i+1]) / min(50,i+1))
        if 'train/grad_norm' in sample:
            norms.append(sample['train/grad_norm'])
            assert sample['train/grad_clip_rate'] == sum(v > 20 for v in norms) / len(norms)
        else:
            assert 'train/grad_clip_rate' not in sample
        assert sample['train/optimizer_step'] == len(norms)
    assert len(norms) == 14
