"""Historical archives preserve the exact samples but cannot loosen current replay rules."""
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from scripts.migrate_teacher_v2 import VERSIONS, add_only, convert, originals
from alvarezgui.policy_output import policy_instruction
from alvarezgui.trajectory import FORMAT, TrajectoryDataset, jsonl


def legacy_row(root, *, seed=7, alias=None, terminal=True):
    path = root / 'base' / 'image.png'
    path.parent.mkdir(exist_ok=True)
    Image.new('RGB', (10, 10), 'green').save(path)
    task = 'VlcCreatePlaylist'
    eid = f'{task}:{alias or seed}'
    action = {'type': 'terminate', 'reason': 'done'} if terminal else {'type': 'back'}
    return {'id': f'{eid}:0', 'episode_id': eid, 'group_id': task, 'step_id': 0, 'image': str(path),
            'app_image': f'android_world:{task}:{seed}', 'screen': '10x10', 'output_format': FORMAT,
            'instruction': 'Create playlist', 'history': [], 'history_steps': 8, 'thought': 'old text',
            'source': 'agent-teacher' if seed == 200 else 'opus-teacher', 'done': terminal,
            'reward': {'total': int(terminal), 'success': terminal},
            'conversations': [{'role': 'user', 'content': policy_instruction('Create playlist', FORMAT, [])},
                              {'role': 'assistant', 'content': json.dumps({'thought': 'actual target', **action},
                                                                         separators=(',', ':'))}]}


def archive(root, rows):
    version = VERSIONS[0]
    data = jsonl(rows).encode()
    pool = SimpleNamespace(episodes={}, rejected={})
    files, assets, qc = convert(version, data, None, {}, pool, root)
    assert not assets
    assert 'train.jsonl' not in files and 'qc.json' not in files
    folder = root / version
    folder.mkdir()
    (folder / 'train.jsonl').write_bytes(data)
    for name, text in files.items():
        add_only(folder / name, text.encode(), True)
    return folder, qc


def test_legacy_alias_and_replica_roundtrip(tmp_path):
    row = legacy_row(tmp_path, seed=401, alias=1501)
    rows = [dict(row, id=row['id']+'#r1', episode_id=row['episode_id']+'#r1'),
            dict(row, id=row['id']+'~dup1'), row]
    folder, qc = archive(tmp_path, rows)
    assert qc['audit']['unique_targets'] == 1 and qc['audit']['copies'] == 2
    assert qc['audit']['recovery_seed_alias'] == 1
    ds = TrajectoryDataset.load(folder)
    ds.verify_images(tmp_path)
    assert ds.episodes[0]['task_seed'] == 401
    assert ds.export(tmp_path, restore_legacy_metadata=True) == rows
    assert all(r['thought'] == 'actual target' for r in ds.export(tmp_path))
    assert (folder/'train.jsonl').read_bytes() == jsonl(rows).encode()
    with pytest.raises(ValueError, match='replay gates'):
        TrajectoryDataset().inherit(ds, {row['episode_id']})
    with pytest.raises(ValueError, match='refusing to overwrite'):
        add_only(folder/'train.jsonl', b'other', True)
    (folder/'audit-v2.json').write_text('{}')
    with pytest.raises(ValueError, match='audit'):
        TrajectoryDataset.load(folder)


def test_conflicting_replica_or_unverified_seed_fails(tmp_path):
    row = legacy_row(tmp_path)
    with pytest.raises(ValueError, match='conflicting copy'):
        originals([row, dict(row, id=row['id']+'~dup1', thought='other')])
    with pytest.raises(ValueError, match='missing original'):
        originals([dict(row, id=row['id']+'~dup1')])
    with pytest.raises(ValueError, match='training trajectory'):
        archive(tmp_path, [legacy_row(tmp_path, seed=42, alias=1501)])
    with pytest.raises(ValueError, match='evaluation seed'):
        archive(tmp_path, [legacy_row(tmp_path, seed=1000000)])


def test_legacy_window_does_not_claim_success(tmp_path):
    row = legacy_row(tmp_path, seed=200, terminal=False)
    folder, qc = archive(tmp_path, [row])
    ds = TrajectoryDataset.load(folder)
    assert qc['audit']['nonterminal_window'] == 1
    assert ds.episodes[0]['outcome']['success'] is None
    assert ds.export(tmp_path, restore_legacy_metadata=True) == [row]
    ds.legacy_archive = False
    with pytest.raises(ValueError, match='training trajectory'):
        ds.export(tmp_path)
