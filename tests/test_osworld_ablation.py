import pytest

from scripts import osworld_ablation as a
from alvarezgui import osworld_v5_rsi as v5, osworld_rsi as ow


def test_legacy_ablation_cannot_use_native_desktop_controller():
    with pytest.raises(ValueError, match='V7 training lineage'):
        a.design({'training_base': 'common-v3'})


def test_three_paired_contrasts_require_full_evidence(monkeypatch):
    monkeypatch.setattr(ow, 'task_set', lambda: [dict(app_image=str(i)) for i in range(10)])
    rows = [dict(task=str(i), version=name, state='ok' if i < j*3 else 'timeout', evidence=True)
            for j,name in enumerate(a.ARMS) for i in range(10)]
    results = a.compare(rows,a.ARMS)
    for effect in a.CONTRASTS:
        assert results[effect]['delta'] == .3 and results[effect]['up'] == 3
        assert results[effect]['p_bonferroni'] == .75
        assert 'eligible' not in results[effect]
    rows[-1]['evidence'] = False
    with pytest.raises(ValueError,match='incomplete'):
        a.compare(rows,a.ARMS)
    with pytest.raises(ValueError):
        a.compare(rows[:-1],a.ARMS)


def test_gap_counts_only_unfilled_parent_slots(tmp_path):
    parent = v5.folders(tmp_path,'verification')[-1]
    ow.save(parent/'progress.json',dict(accepted=4,rows=32,attempts=18,missing={'reopen-copy':2},exhausted=['reopen-copy']))
    gap = tmp_path/'ow-teacher-v5-gap03/verification'
    ow.save(gap/'plan.json',dict(quota={'reopen-copy':2}))
    ow.save(gap/'progress.json',dict(accepted=2,rows=12,attempts=2,missing={},exhausted=[]))
    wave = v5.status(tmp_path)['waves'][-1]
    assert (wave['accepted'],wave['rows'],wave['missing'],wave['blocked']) == (6,44,{},[])
    ow.save(parent/'progress.json',dict(accepted=5,rows=38,attempts=19,missing={'reopen-copy':1}))
    assert '补录父批次变化' in v5.status(tmp_path)['waves'][-1]['blocked']
