from dataclasses import asdict
from types import SimpleNamespace
import json

from PIL import Image, ImageDraw
import pytest

from scripts import collect_osworld_v5_wave as wave, osworld_v5_recovery as recovery
from alvarezgui.action import validate_action


def event(skill, seed, status, **extra):
    return dict(case=asdict(recovery.Case(skill, seed)), status=status, **extra)


def test_quota_and_retry_no_holdout_or_duplicate():
    assert sum(recovery.SKILLS.values()) == 23
    skill = 'edit-slip'
    def next_one(events):
        return next(((c.seed, model) for c, model in wave.choices(recovery, events) if c.skill == skill), None)
    events = [event(skill, 0, 'rejected')]
    assert next_one(events) == (0, wave.ot.BACKUP)
    events += [event(skill, 0, 'rejected'), event(skill, 1, 'accepted')]
    assert next_one(events) == (2, wave.ot.PRIMARY)
    assert next_one(events + [event(skill, 2, 'unavailable', reason='review unavailable')]) is None
    assert next_one(events + [event(skill, 2, 'accepted')]) is None
    with pytest.raises(ValueError, match='duplicate'):
        next_one(events + [event(skill, 1, 'accepted')])
    with pytest.raises(ValueError, match='holdout'):
        next_one(events + [event(skill, wave.HOLDOUT, 'accepted')])
    assert next_one([event(skill, i, 'rejected') for i in wave.TRAIN for _ in range(2)]) is None


@pytest.mark.parametrize('skill', recovery.SKILLS)
def test_recovery_fixtures_have_distinct_terminal_states(skill):
    goals = set()
    for seed in (*wave.TRAIN, wave.HOLDOUT):
        case = recovery.Case(skill, seed)
        goals.add(case.goal)
        for action in case.prefix:
            assert validate_action(action, 'desktop') == action
        before, after = case.expected('initial'), case.expected('final')
        assert before != after and json.loads(json.dumps(after)) == after
        if case.domain in ('multi_apps', 'libreoffice_calc'):
            assert before['Orders']['A1'] == after['Orders']['A1']
            assert before['Orders'][case.address] != after['Orders'][case.address]
    assert len(goals) == 7


def test_multistep_prefix_and_invalid_stop(tmp_path):
    case = recovery.Case('directory-slip', 0)
    before, after = tmp_path / 'before.png', tmp_path / 'after.png'
    im = Image.new('RGB', (1920, 1080), 'white')
    im.save(before)
    ImageDraw.Draw(im).rectangle((400, 400, 900, 700), fill='gray')
    im.save(after)
    rows = [dict(image=str(before), state=case.expected('initial'), action=a) for a in case.prefix]
    rows += [dict(image=str(after), state=case.expected('initial'), action={'type': 'tap', 'x': 100, 'y': 1}),
             dict(image=str(after), state=case.expected('final'), action={'type': 'terminate', 'reason': 'done'})]
    assert wave.grade(case, rows)['success']
    audit = dict(steps=[dict(id=i, label='recovery' if i == 3 else 'keep', evidence='checked') for i in (3, 4)])
    for i, row in enumerate(rows):
        row.update(step_id=i, context_only=i < 3, thought='Valid note.', input_sha256='a'*64,
                   reward={'total': float(i == 4)}, done=i == 4)
    samples = wave.pilot.targets(case, rows, audit)
    assert [s['step_id'] for s, _ in samples] == [3, 4]
    assert samples[0][0]['history'] == case.prefix
    assert all('Pending/' not in s['conversations'][-1]['content'] for s, _ in samples)
    rows[-1]['action'] = {'type': 'infeasible'}
    with pytest.raises(wave.ot.Rejected):
        wave.grade(case, rows)
    rows[1]['state'] = case.expected('final')
    with pytest.raises(wave.ot.Rejected, match='changed file'):
        wave.grade(case, rows)


def test_direct_skill_and_isolated_workers():
    a, b = wave.runner(9650), wave.runner(9653)
    assert (a.PORT, b.PORT, wave.pilot.PORT) == (9650, 9653, 9571)
    assert a.REVIEW != wave.pilot.REVIEW and a.grade is not wave.pilot.grade
    case = SimpleNamespace(prefix=[], recovery=False, limit=8, expected=lambda s: s)
    rows = [dict(state='initial'), dict(state='final', action=dict(type='terminate', reason='done'))]
    assert a.grade(case, rows)['success']
    rows[-1]['state'] = 'initial'
    with pytest.raises(wave.ot.Rejected, match='terminal'):
        a.grade(case, rows)


def test_recovery_requires_real_change_except_grounded_scroll(tmp_path):
    frame = tmp_path / 'frame.png'
    Image.new('RGB', (1920, 1080), 'white').save(frame)
    for skill in recovery.SKILLS:
        case = recovery.Case(skill, 0)
        if skill == 'scroll-slip':
            case.check_prefix(frame, frame)
        else:
            with pytest.raises(wave.ot.Rejected, match='no visible'):
                case.check_prefix(frame, frame)
