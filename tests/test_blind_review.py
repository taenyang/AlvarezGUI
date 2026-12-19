import hashlib
import io
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1] / 'scripts'), *sys.path]):
    from scripts import blind_review as blind


def test_blind_allowlist_and_complete_long_context(tmp_path, monkeypatch):
    monkeypatch.setattr(blind, 'DATA', tmp_path)
    buffer = io.BytesIO()
    Image.new('RGB', (9, 20), 'red').save(buffer, 'PNG')
    data = buffer.getvalue()
    (tmp_path / 'a.png').write_bytes(data)
    obs = dict(path='a.png', image_id='sha256:' + hashlib.sha256(data).hexdigest())
    steps = [dict(step_id=i, observation=obs, decision=dict(action={'type': 'back'}, thought=f'note {i}'),
                  supervision={'kind': 'mistake'}, reward=123, evidence='secret_annotation') for i in range(57)]
    parts = blind.parts('goal', steps, [2, 55])
    texts = [t for k, t in parts if k == 'text']
    assert len(parts) - len(texts) == 29
    assert [json.loads(t)['id'] for t in texts[1:]] == list(range(57))
    assert all(set(json.loads(t)) == {'id', 'action', 'note'} for t in texts[1:])
    assert 'secret_annotation' not in str(parts) and 'mistake' not in str(parts)
    assert json.loads(texts[0].splitlines()[-1]) == {'goal': 'goal', 'review_ids': [2, 55]}
    (tmp_path / 'a.png').write_bytes(b'changed')
    with pytest.raises(ValueError, match='frame changed'):
        blind.parts('goal', steps, [2])


def test_parser_and_disagreements_stay_pending():
    good = dict(id=1, action='yes', note='yes', necessary='yes', recovery='no', evidence='screen evidence')
    assert blind.parse(json.dumps({'steps': [good]}), [1]) == [good]
    for items in ([], [good, good], [dict(good, id=True)], [dict(good, id=2)], [dict(good, evidence='')],
                  [dict(good, recovery='other')]):
        with pytest.raises(ValueError):
            blind.parse(json.dumps({'steps': items}), [1])
    for first in ('wrong', 'uncertain', 'redundant'):
        assert blind.mode(first, good) == 'pending'
    assert blind.mode('wrong', dict(good, note='no')) == 'action_only'
    assert blind.mode('wrong', dict(good, action='no', necessary='no')) == 'history_only'
    assert blind.mode('uncertain', dict(good, action='no')) == 'pending'
    assert blind.mode('redundant', dict(good, necessary='no', recovery='yes')) == 'pending'
    assert blind.mode('redundant', dict(good, necessary='no')) == 'history_only'
    assert blind.mode('redundant', dict(good, necessary='no'), terminal=True) == 'pending'
    assert blind.mode('wrong', dict(good, action='no', necessary='no'), terminal=True) == 'pending'
    assert blind.mode('wrong', dict(good, action='no', note='unknown', necessary='no')) == 'pending'
    assert blind.mode('redundant', dict(good, action='no', necessary='no')) == 'pending'


def test_offline_cache_rejects_stale_content(tmp_path, monkeypatch):
    monkeypatch.setattr(blind, 'OUT', tmp_path)
    monkeypatch.setattr(blind, 'parts', lambda *args: [('text', 'goal')])
    job = ('ep_1', 'goal', [], [{'step_id': 0}])
    assert blind.run(job, False) is None
    (tmp_path / 'ep_1.json').write_text(json.dumps(dict(model=blind.MODEL, input_sha256='stale')))
    with pytest.raises(ValueError, match='stale'):
        blind.run(job, False)
