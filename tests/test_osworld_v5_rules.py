import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import osworld_v5_rules as rules, refill_osworld_v5 as refill


class Tokens:
    def encode(self, text, **kwargs):
        return SimpleNamespace(ids=text.split())


def test_followup_parser_and_prompt_are_isolated():
    worker = rules.runner(9660)
    assert worker.TEACH != rules.wave.pilot.TEACH and worker.REVIEW != rules.wave.REVIEW
    assert worker.ot.PRIMARY == rules.ot.PRIMARY and worker.ot.BACKUP == rules.ot.BACKUP
    assert 'Never submit infeasible' in worker.TEACH and '"type":"infeasible"' not in worker.TEACH
    assert '"thought":"...","memory":{},"type":"tap"' in worker.TEACH
    state = {'progress': 'Saved'}
    def parse(**fields):
        return worker.parse(json.dumps(dict({'thought': 'Enter.', 'type': 'enter', 'memory': {}}, **fields)),
                            state, Tokens())
    assert parse()[2] == state
    assert parse(memory={'progress': None})[2] == {}
    with pytest.raises(ValueError, match='unchanged'):
        parse(memory=state)
    for text in ('a\tb', 'x\ny', 'a\x1bb', 'a'*181, 'https://invalid.example'):
        with pytest.raises(rules.ot.Rejected, match='unsupported input'):
            parse(type='text', text=text)
    with pytest.raises(rules.ot.Rejected, match='infeasible'):
        parse(type='infeasible')
    assert state == {'progress': 'Saved'}


@pytest.mark.parametrize('period', [1, 2, 3])
def test_loop_detection_requires_identical_screen_action_state(period):
    seq = [dict(input_sha256=str(i % period), action={'type': 'tap', 'x': i % period, 'y': 88},
                context_only=False, done=False, state='original') for i in range(4*period)]
    rules.check_loop(seq[:-1])
    with pytest.raises(rules.ot.Rejected, match='loop'):
        rules.check_loop(seq)
    for diff in [dict(state='saved'), dict(input_sha256='new'), dict(context_only=True),
                 dict(action={'type': 'tap', 'x': 999, 'y': 88})]:
        rules.check_loop(seq[:-1] + [dict(seq[-1], **diff)])


def test_fresh_frame_required_before_execution(monkeypatch):
    monkeypatch.setattr(rules.ot, 'stable', lambda a, b, *_: a == b)
    frames = Mock(side_effect=[b'changed', b'changed', b'initial'])
    assert rules.execution_frame(b'initial', None, {}, frames, lambda _: None) == b'initial'
    assert frames.call_count == 3
    frames = Mock(return_value=b'changed')
    assert rules.execution_frame(b'initial', None, {}, frames, lambda _: None) is None
    assert frames.call_count == 7


def test_discard_drifted_proposal_and_memory_without_double_action(tmp_path, monkeypatch):
    worker = rules.runner(9660)
    cap = SimpleNamespace(r=Mock(), sid='sandbox')
    case = SimpleNamespace(prefix=[], limit=3, recovery=False, goal='Save.', setup=Mock(), expected=lambda s: s,
                           observe_state=Mock(side_effect=['initial']*4 + ['final']*2))
    monkeypatch.setattr(rules.ot, 'snapshot', Mock(side_effect=[b'first', b'new', b'final']))
    monkeypatch.setattr(rules, 'execution_frame', Mock(side_effect=[None, b'new', b'final']))
    action = dict(type='enter', thought='Save.')
    done = dict(type='terminate', reason='done', thought='Saved.')
    worker.ask = Mock(side_effect=[('discard', (action, {'progress': 'bad'}, {'progress': 'bad'})),
                                   ('commit', (action, {'progress': 'ok'}, {'progress': 'ok'})),
                                   ('end', (done, {}, {'progress': 'ok'}))])
    worker.execute = Mock()
    rows = worker.perform(case, cap, tmp_path, rules.ot.PRIMARY, Tokens())
    assert [r['raw'] for r in rows] == ['commit', 'end']
    assert rows[0]['memory'] == {} and rows[1]['memory'] == {'progress': 'ok'}
    assert worker.ask.call_args_list[1].args[3] == {}
    worker.execute.assert_called_once_with(cap, {'type': 'enter'})
    assert cap.r.pause.call_count == cap.r.resume.call_count == 3
    assert (tmp_path / 'drift-000-0.png').read_bytes() == b'first'


def event(skill, seed, status='accepted', reason=''):
    return dict(case=dict(skill=skill, seed=seed), status=status, reason=reason)


def test_drift_pauses_only_one_skill_and_uses_new_vm_budget():
    tasks = rules.wave.catalog('impress')
    drift = event('revise-table', 0, 'unavailable', 'unstable input')
    prior = [drift, drift, event('type-pair', 0, 'rejected'), event('photo-layout', 0)]
    pending, missing, exhausted, paused = rules.schedule(tasks, prior, [drift])
    assert not exhausted and not paused and missing['photo-layout'] == 1
    assert (tasks.Case('revise-table', 0), rules.ot.PRIMARY) in pending
    assert (tasks.Case('type-pair', 0), rules.ot.BACKUP) in pending
    pending, _, _, paused = rules.schedule(tasks, prior, [drift, drift, event('type-pair', 0, 'rejected')])
    assert paused == ['revise-table-0'] and all(c.skill != 'revise-table' for c, _ in pending)
    assert (tasks.Case('type-pair', 1), rules.ot.PRIMARY) in pending
    with pytest.raises(ValueError, match='duplicate'):
        rules.schedule(tasks, prior, [event('photo-layout', 0)])
    with pytest.raises(ValueError, match='unplanned'):
        rules.schedule(tasks, prior, [event('photo-layout', 6)])


def test_pending_review_blocks_only_its_skill_and_exhaustion_is_explicit():
    tasks = rules.wave.catalog('calc')
    events = [event('date-offset', i, 'rejected') for i in range(6) for _ in range(2)]
    events.append(event('split-clean', 0, 'unavailable', 'review unavailable'))
    pending, missing, exhausted, paused = rules.schedule(tasks, [], events)
    assert exhausted == ['date-offset'] and not paused and missing['split-clean'] == 2
    assert {c.skill for c, _ in pending} == set(tasks.SKILLS) - {'split-clean', 'date-offset'}


def test_unfinished_attempt_blocks_preview(tmp_path):
    (tmp_path / 'recording/attempt-empty').mkdir(parents=True)
    with pytest.raises(ValueError, match='unresolved'):
        refill.snapshot(tmp_path, rules.wave.catalog('impress'), None, None, [])
