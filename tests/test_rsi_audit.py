"""Synthetic audit-v2 and teacher boundary checks; no database, gateway or device."""
from copy import deepcopy
import json
from types import SimpleNamespace
import sys
from unittest.mock import Mock

import pytest
from PIL import Image

from alvarezgui import native_tools as nt, rsi_audit as audit, osworld_rsi as ow
from scripts import osworld_rsi as desk, record_v7_native as rec, rsi_native, rsi_round as rr
from tests.test_record_v7_native import call


def output(**kw):
    return dict(dict(revision='audit-v2', checks=dict(tool=True, arguments=True, decision=True, memory=True),
                     warnings=[], rejection=None, truncated=False), **kw)


def step(version):
    return dict(policy_version=version, current_step=1, episode_id=version, version=version, fmt=nt.ANDROID,
                step_id=0, action='tap', audit=output(), invalid=None, outcome='unknown', failure=None, unfinished=False)


@pytest.mark.parametrize('change', [dict(audit=None), dict(audit=output(revision='old')), dict(step_id=1),
    dict(current_step=2), dict(version='other'), dict(fmt=nt.DESKTOP), dict(invalid=True),
    dict(audit=output(checks={'tool':True})), dict(audit=output(truncated='yes')),
    dict(audit=output(warnings=['secret'])), dict(action='terminate')])
def test_either_arm_requires_complete_audit(change):
    db = Mock()
    db.execute.return_value.fetchall.return_value = [dict(step('ref'), **change), step('student')]
    with pytest.raises(ValueError, match='audit-v2'):
        audit.evidence(db, 'eval', nt.ANDROID, ['ref', 'student'])


def test_accepted_warning_and_rejected_terminal_are_not_format_failures():
    db = Mock()
    warning = output(warnings=['thought_too_long'])
    warning['checks']['decision'] = False
    reject = output(rejection='terminal', checks={'tool':True, 'terminal':False})
    db.execute.return_value.fetchall.return_value = [dict(step('ref'), audit=warning),
        dict(step('student'), action='terminate', invalid=True, audit=reject)]
    episodes = audit.evidence(db, 'eval', nt.ANDROID, ['ref','student'])
    rows = [dict(state='ok', audit=episodes['ref']), dict(state='invalid_output', audit=episodes['student']),
            dict(state='infra')]
    result = audit.summary(rows)
    assert result['needs'] == result['rejections'] == {'terminal': 1}
    assert result['warnings'] == 1 and result['trials'] == 2
    with pytest.raises(ValueError):
        audit.selected(episodes, dict(version='ref', episode_id='ref', state='invalid_output'))


@pytest.mark.parametrize('reason', ['tool','arguments','decision','memory','terminal','runtime','budget'])
def test_rejection_classification_and_confirmed_truncation(reason):
    row = dict(state='invalid_output', audit=dict(rejection=reason, last_truncated=False))
    assert audit.focus(row) == reason
    row['audit']['last_truncated'] = True
    assert audit.focus(row) == 'truncation'


def test_only_transferable_codes_enter_recording_and_raw_review_is_not_a_rule():
    rnd = rr.Round.__new__(rr.Round)
    target = dict(task='MarkorCreateNote', audit={'revision':'audit-v2'}, gap='SECRET eval answer and goal',
                  focus=['completion','truncation'], skills=['memory'], rules='SECRET literal', recovery_skill='SECRET')
    rules = rnd.teacher_rules(target)['rules']
    assert 'SECRET' not in rules and audit.METHODS['memory'] in rules and audit.METHODS['completion'] in rules
    with pytest.raises(ValueError):
        rnd.teacher_rules(dict(target, skills=['SECRET']))
    assert 'memory' in rr.parse_gap(json.dumps(dict(gap='x'*30, evidence='step 1', skills=['memory'])))['skills']
    with pytest.raises(ValueError):
        rr.parse_gap(json.dumps(dict(gap='x'*30, evidence='step 1', skills=['SECRET'])))


def test_android_native_attempt_passes_guidance_without_signature_fallback(tmp_path, monkeypatch):
    rnd = SimpleNamespace(dry_run=False, teachers=['mock'], native_tokenizer=object(),
                          replay_pool=lambda: SimpleNamespace(reserved=set()))
    rules = audit.guidance(['memory'])
    record = Mock(return_value=dict(accepted=False, error='Rejected', guidance_sha256=audit.fingerprint(rules)))
    monkeypatch.setitem(sys.modules, 'record_v7_native', SimpleNamespace(record_one=record))
    result = rsi_native.attempt(rnd, 'MarkorCreateNote', 42, tmp_path, rules, 0, 0)
    assert result['end'] == 'rejected' and record.call_args.kwargs == {'guidance': rules}
    record.return_value['guidance_sha256'] = 'changed'
    with pytest.raises(ValueError, match='guidance'):
        rsi_native.attempt(rnd, 'MarkorCreateNote', 42, tmp_path, rules, 0, 0)


@pytest.mark.parametrize('fmt', [nt.ANDROID, nt.DESKTOP])
def test_teacher_only_guidance_reaches_actual_prompt(tmp_path, monkeypatch, fmt):
    path = tmp_path/'frame.png'
    Image.new('RGB',(100,100)).save(path)
    monkeypatch.setitem(sys.modules, 'teacher_bench', SimpleNamespace(_post=Mock()))
    monkeypatch.setattr(rec, 'ROOT', tmp_path)
    send = Mock(return_value=[call('tap',x=100,y=100)])
    monkeypatch.setattr(rec, 'response_calls', send)
    tok = SimpleNamespace(encode=lambda *a, **kw: SimpleNamespace(ids=[1]))
    hint = audit.guidance(['planning'])
    row = rec.decide('mock', 'Open clock', [], path, fmt, False, tok, guidance=hint)
    prompt = send.call_args.args[-1][-1][1]
    assert hint in prompt and 'Open clock' in prompt
    assert hint not in json.dumps(row) and row['instruction']=='Open clock'
    assert row['history']==[] and row['memory']=={}


def test_desktop_review_and_fixture_guidance_are_isolated():
    candidate = dict(version=ow.BASE, task='PRIVATE', domain='os', state='timeout', evidence=True,
                     audit=dict(rejection=None, signals={}, unfinished=True))
    rows = [candidate, dict(candidate,version=ow.REFERENCE), dict(candidate,state='infra'),
            dict(candidate,state='ok'),dict(candidate,task='Z',evidence=False)]
    assert desk.review_samples(rows)==[candidate]
    assert desk.review_skills('{"skills":["grounding"]}')==['grounding']
    for raw in ['{"skills":["payload"]}', '{"skills":[],"text":"private"}']:
        with pytest.raises(ValueError):desk.review_skills(raw)
    case = SimpleNamespace(domain='os', skill='directory-slip', limit=10, prefix=['x'])
    diagnosis=dict(domains=[dict(domain='os', needs={'completion':5, 'recovery':2})])
    original=deepcopy(diagnosis)
    focus=desk.practice({'os/directory-slip':[case]}, diagnosis, {'os':{'memory':2}})
    assert focus['os/directory-slip'][:2]==['recovery','memory']
    assert diagnosis==original and 'PRIVATE' not in str(focus)
