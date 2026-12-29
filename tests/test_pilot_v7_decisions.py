"""Offline V7 pilot: synthetic frames only, no gateway or DB."""
import copy
import json

import pytest

from scripts import pilot_v7_decisions as pilot
from tests.test_build_v6_dataset import Tokens, episode


def fixture(tmp_path, eid='e', android=False):
    fmt = pilot.b.tr.ANDROID if android else pilot.b.tr.DESKTOP
    rows = pilot.b.convert(episode(tmp_path, eid, android=android), fmt, Tokens())
    for row in rows:
        row['source'] = 'derived-open-app' if android and not row['step_id'] else 'synthetic-test'
    return rows


def test_selection_is_bounded_deterministic_and_preserves_recovery_episodes(tmp_path):
    rows = [r for i in range(12) for r in fixture(tmp_path, f'case{i}')]
    step = rows[-2]
    target = pilot.nt.target(step)
    target['transition']['previous_outcome'] = 'unexpected'
    step['conversations'][-1]['content'] = pilot.b.compact(target)
    items = pilot.select(rows, pilot.nt.DESKTOP)
    assert len(items) == 10
    assert [r['episode_id'] for r, _, _ in items[:2]] == ['case11', 'case11']
    assert [pilot.review.required_field(t) for _, _, t in items[:2]] == ['recovery', 'verification']
    assert pilot.select(copy.deepcopy(rows), pilot.nt.DESKTOP) == items
    ctx = pilot.evidence(items[0])
    assert ctx['proposed_action'] == dict(type='tap', x=128, y=122)
    assert not {'reward', 'done', 'app_image', 'episode_id', 'source', 'transition_annotation', 'image'} & ctx.keys()
    assert len(ctx['history']) == 2 and len(pilot.images(items[0][1], True)) == 3
    assert 'reason' not in pilot.evidence(items[1])['proposed_action']
    assert pilot.evidence(items[1])['proposed_action']['type'] == 'finish'


def test_resume_only_reasks_missing_review_and_never_retries_negative(tmp_path):
    item, = pilot.select(fixture(tmp_path), pilot.nt.DESKTOP)
    calls = []
    def ask(models, parts, parser):
        calls.append(parts[0][1])
        assert all(k == 'image' for k, _ in parts[2:])
        if len(calls) == 1:
            return models[0], parser('{"satisfied":["The requested file is visible."],"remaining":[]}')
        if len(calls) == 2:
            raise ConnectionError
        return models[0], parser('{"keep":false,"reason":"Missing evidence"}')
    with pytest.raises(ConnectionError):
        pilot.decide(item,tmp_path,Tokens(),ask)
    for _ in range(2):
        assert pilot.decide(item,tmp_path,Tokens(),ask) == ('rerecord',None)
    assert calls == [pilot.LABEL, pilot.AUDIT, pilot.AUDIT]
    path, = tmp_path.glob('*/audit.json')
    cache = json.loads(path.read_bytes())
    cache['value']['keep'] = True
    path.write_text(json.dumps(cache))
    with pytest.raises(ValueError, match='cache'):
        pilot.decide(item,tmp_path,Tokens(),ask)
    assert len(calls) == 3


def test_positive_decision_validates_and_cannot_move_between_episodes(tmp_path):
    rows = fixture(tmp_path,android=True)
    item, = pilot.select(rows,pilot.nt.ANDROID)
    def ask(models, parts, parser):
        response = ('{"remaining":[],"satisfied":["The requested file is visible."]}' if parts[0][1] == pilot.LABEL
                    else '{"keep":true,"reason":"supported"}')
        return models[0], parser(response)
    status, label = pilot.decide(item,tmp_path,Tokens(),ask)
    assert status == 'accepted'
    converted, pending = pilot.v7.project(rows,pilot.nt.ANDROID,Tokens(),{label['request']:label})
    assert not pending and len(converted) == len(rows)
    assert converted[-1]['decision_annotation']['review']['keep'] is True
    with pytest.raises(ValueError,match='unmatched'):
        pilot.v7.project(fixture(tmp_path,'other',True),pilot.nt.ANDROID,Tokens(),{label['request']:label})


def test_proposal_refusal_is_not_rescued_by_review(tmp_path):
    item, = pilot.select(fixture(tmp_path),pilot.nt.DESKTOP)
    def ask(models, parts, parser):
        response = ('{"reject":"No visible evidence"}' if parts[0][1] == pilot.LABEL else
                    '{"keep":true,"reason":"supported"}')
        return models[0], parser(response)
    assert pilot.decide(item,tmp_path,Tokens(),ask) == ('rerecord',None)
    for raw in ('{"keep":true,"keep":false,"reason":"ok"}', '{"keep":1,"reason":"ok"}'):
        with pytest.raises(ValueError):
            pilot.parse(raw,item[2],True)
    with pytest.raises(ValueError):
        pilot.parse('{"satisfied":[],"remaining":[]}',item[2])
