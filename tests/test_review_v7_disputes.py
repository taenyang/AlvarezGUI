"""Synthetic inputs only. Never read a pilot screenshot or contact a gateway."""
import json
from unittest.mock import Mock

import pytest

from scripts import review_v7_disputes as audit
from tests.test_build_v6_dataset import Tokens, episode


def sample(tmp_path):
    rows = audit.b.convert(episode(tmp_path), audit.b.tr.DESKTOP, Tokens())
    row, target = audit.pilot.v7.prepare(rows[-1], audit.nt.DESKTOP)
    record = dict(episode=row['episode_id'], step=row['step_id'], field='verification', request='case')
    return record, rows, row, target


def test_blind_views_do_not_expose_verdict_current_patch_or_future(tmp_path):
    case = sample(tmp_path)
    event, rows, row, target = case
    target['thought'] = 'CURRENT_NOTE'
    target['memory']['progress'] = 'CURRENT_PATCH'
    event['status'] = 'PRIVATE_VERDICT'
    row['reward'] = {'total': 'PRIVATE_GRADE'}
    for view, expected in [('history', [0,1,2,3]), ('student', [1,2,3])]:
        data = audit.context(case, view)
        assert data['frame_steps'] == expected
        assert data['proposed_action'] == {'type':'finish'}
        assert data['memory_before'] == row['memory']
        assert all(('thought' in action) == (view=='student') for action in data['history'])
        payload = audit.parts(case, view, 'audit', data)
        assert [x for kind,x in payload if kind=='text' and x.startswith('Frame')] == [f'Frame {i}' for i in expected]
        assert sum(kind=='image' for kind,_ in payload) == len(expected)
        assert not any(key in json.dumps(data) for key in ('CURRENT_NOTE','CURRENT_PATCH','PRIVATE_VERDICT','PRIVATE_GRADE','episode_id'))
    with pytest.raises(ValueError,match='wrong prefix'):
        audit.context((dict(event,step=2),rows,row,target),'history')
    with pytest.raises(ValueError,match='mixed prefix'):
        audit.frame_indices([dict(rows[0],episode_id='wrong'), *rows[1:]], 'history')
    with pytest.raises(ValueError,match='mixed prefix'):
        audit.frame_indices(rows[1:], 'student')
    rows[0]['image_sha256']='a'*64
    with pytest.raises(ValueError,match='checksum'):
        audit.parts(case, 'history', 'audit', audit.context(case,'history'))


def test_memory_source_only_in_teacher_view_and_no_future_frames(tmp_path):
    _, rows, _, _ = sample(tmp_path)
    prefix=rows[:3]+[dict(rows[2],step_id=i) for i in range(3,7)]
    assert audit.frame_indices(prefix,'history') == [0,1,4,5,6]
    assert audit.frame_indices(prefix,'student') == [4,5,6]
    prefix[-1] = dict(prefix[-1],history=[{'type':'wait'}])
    assert audit.frame_indices(prefix,'history') == [4,5,6]
    assert audit.frame_indices(prefix,'student') == [4,5,6]


def test_evidence_rejects_unavailable_frames_and_invalid_verdicts():
    base = dict(decision='supported', frames=[1,2], evidence='Title changed.',gap='none', outcome='unknown')
    assert audit.parse(json.dumps(base), [1,2], True) == base
    for update in (dict(frames=[0,2]), dict(frames=[True,2]), dict(frames=[1]), dict(frames=[2,3]),
                   dict(outcome='failed'), dict(evidence=''), dict(decision='insufficient'), dict(grade=1)):
        with pytest.raises(ValueError):
            audit.parse(json.dumps(dict(base,**update)), [1,2], True)
    with pytest.raises(ValueError):
        audit.parse(json.dumps(base), [1,2], False)


@pytest.mark.parametrize('history,student,expected', [
    ('supported','supported','verification_relabel'), ('supported','insufficient','memory_review'),
    ('insufficient','insufficient','evidence_gap'), ('incorrect','incorrect','rerecord_candidate'),
    ('incorrect','supported','disagreement'), ('insufficient','incorrect','disagreement')])
def test_conservative_routes(history, student, expected):
    verdicts={'history':dict(decision=history),'student':dict(decision=student)}
    assert audit.route(dict(field='verification'),verdicts)==expected
    assert audit.route(dict(field='verification'),{'history':verdicts['history']})=='unavailable'


def test_wait_requires_positive_failure_evidence():
    event=dict(field='recovery')
    for a,b,expected in [('unknown','pending','wait_relabel'),('unknown','unknown','wait_relabel'),
                         ('unexpected','unknown','disagreement'),('no_effect','no_effect','recovery_review')]:
        verdicts={'history':dict(decision='supported',outcome=a),'student':dict(decision='supported',outcome=b)}
        assert audit.route(event,verdicts)==expected


def test_cache_separates_views_and_rejects_drift(tmp_path,monkeypatch):
    case=sample(tmp_path)
    monkeypatch.setattr(audit,'OUT',tmp_path/'review')
    def respond(models,parts,parse):
        return models[0],parse('{"decision":"insufficient","frames":[3],"evidence":"File not visible","gap":"No file"}')
    ask=Mock(side_effect=respond)
    for view in ('student','history','student','history'):
        assert audit.assess(case,view,ask)['decision']=='insufficient'
    assert ask.call_count==2
    case[2]['instruction']='other'
    with pytest.raises(ValueError,match='changed decision cache'):
        audit.assess(case,'student',ask)
    assert ask.call_count==2
