"""V7 desktop RSI: no real GPU, database, recorder, deployment or teacher."""
import copy
import fcntl
from dataclasses import dataclass
from unittest.mock import Mock, patch

import pytest

from alvarezgui import native_tools as nt, osworld_rsi as ow, working_memory as wm
from alvarezgui.app import create_app
from alvarezgui.config import Settings
from alvarezgui.policy_output import parse_policy_output
from scripts import osworld_rsi as ctrl
from test_console import call


def decision(i, memory, patch, kind, **fields):
    transition = dict(app='Editor', observed_target='unknown', previous_outcome='no_effect' if i == 1 else 'unknown',
                      target=dict(role='button', name='Save'), expected_effect='Saved')
    raw = nt.render(nt.assistant(dict(type=kind, memory=patch, transition=transition, thought='Save.', **fields)))
    action = parse_policy_output(raw, nt.DESKTOP, memory_profile=wm.PATCH)
    delta = wm.decode_update(memory, action.pop('memory_update'), wm.PATCH, fmt=nt.DESKTOP)
    after = wm.apply(memory, delta, profile=wm.PATCH, fmt=nt.DESKTOP)
    out = dict(output_format=nt.DESKTOP, model_version=ow.BASE, transition=action.pop('transition'),
               raw_output=raw, memory_after=after, memory_update=delta)
    checks = dict(tool=True, arguments=True, decision=True, memory=True)
    if kind in nt.TERMINAL:
        checks['terminal'] = True
    out['v7_audit'] = dict(revision='audit-v2', checks=checks, warnings=[], rejection=None, truncated=False)
    for field in nt.EXTRA:
        if field in action:
            out[field] = action.pop(field)
    return dict(episode_id='episode', step_id=i, action=action, model_output=out)


def test_native_recovery_verification_and_memory_are_replayed():
    memory = dict(subgoal='Save')
    steps = [decision(0, {}, memory, 'tap', x=1, y=2),
             decision(1, memory, {}, 'tap', x=3, y=4, recovery=dict(failure='wrong_target', strategy='relocate')),
             decision(2, memory, dict(subgoal=None), 'terminate', reason='done',
                      verification=dict(satisfied=['The file exists.'], remaining=[]))]
    row = dict(evidence=True, steps=3, state='ok', episode_id='episode', version=ow.BASE, termination='terminate')
    assert ow.native_trace(row, steps) == dict(decisions=3, recovery=1, verification=1, plan_patch=2, memory_patch=2)
    db = Mock()
    for i, field, wrong in [(0, 'memory_after', {}), (0, 'output_format', wm.DESKTOP_FORMAT),
                             (0, 'model_version', ow.REFERENCE), (1, 'recovery', {}), (2, 'verification', {}),
                             (2, 'transition', {}), (1, 'raw_output', '{}'), (1, 'memory_update', {'set': memory})]:
        changed = copy.deepcopy(steps)
        changed[i]['model_output'][field] = wrong
        db.execute.return_value.fetchall.return_value = changed
        trial = row.copy()
        ow.check_native_evidence(db, [trial])
        assert not trial['evidence'] and 'native_counts' not in trial
    steps[0]['action']['x'] = 5
    with pytest.raises(ValueError, match='action mismatch'):
        ow.native_trace(row, steps)


def test_rejected_decision_cannot_commit_state():
    step = dict(step_id=0, action=dict(type='terminate', reason='invalid_output'),
                model_output=dict(raw_output='oops', invalid=True, model_version=ow.BASE, output_format=nt.DESKTOP,
                    v7_audit=dict(revision='audit-v2', checks={'tool':False}, warnings=[], rejection='tool', truncated=False)))
    row = dict(evidence=True, steps=1, version=ow.BASE, state='invalid_output')
    assert ow.native_trace(row, [step]) == {'invalid_output': 1}
    step['model_output']['memory_update'] = {}
    with pytest.raises(ValueError, match='committed'):
        ow.native_trace(row, [step])


@dataclass
class Case:
    domain: str
    skill: str
    seed: int
    limit: int = 15

    @property
    def goal(self):
        return f'{self.domain} / {self.skill} {self.seed}'


def test_recording_plan_excludes_parent_and_official_instances(monkeypatch):
    pool = {f'os/{name}': [Case('os', name, i) for i in [3, 2, 1]] for name in ['one', 'two']}
    parent = [dict(episode_id='desktop:os/one:3')]
    diagnosis = dict(version=ow.BASE, domains=[dict(domain='os', needs={'completion': 2})],
                     comparison=dict(against=ow.REFERENCE, complete=True))
    monkeypatch.setattr(ow.ow, 'instruction', lambda *a, **kw: 'private evaluation goal')
    tasks = ctrl.plan(pool, parent, diagnosis, None)
    assert list(tasks) == ['os/two', 'os/one']
    assert [c.seed for c in tasks['os/one']] == [2, 1, 0]
    assert [c.seed for c in tasks['os/two']] == [3, 2, 1]
    assert 'private evaluation goal' not in str(ctrl.binding(tasks))
    monkeypatch.setattr(ow.ow, 'instruction', lambda *a, **kw: 'OS / ONE 1')
    with pytest.raises(ValueError, match='holdout'):
        ctrl.plan(pool, parent, diagnosis, None)
    diagnosis['comparison']['complete'] = False
    with pytest.raises(ValueError, match='incomplete'):
        ctrl.plan(pool, parent, diagnosis, None)


def test_resume_skips_accepted_and_detects_ambiguous_recordings(tmp_path, monkeypatch):
    rec = Mock()
    monkeypatch.setattr(ctrl, 'configure', lambda rec: (None, None))
    rec.record_skill.return_value = 'gap'
    state = dict(progress={'done': dict(status='accepted', rows=5)}, focus={'second':['completion']})
    pool = {'done': [], 'second': [Case('os', 'second', 3)]}
    ctrl.record(tmp_path, state, pool, rec)
    ctrl.record(tmp_path, state, pool, rec)
    rec.record_skill.assert_called_once_with('desktop', 'second', 1, [0, 0, 0], pool, None, None,
                                             guidance=ctrl.rsi_audit.guidance(['completion']))
    for n in range(2):
        ow.save(tmp_path/'desktop'/'001'/f'attempt-0-{n}'/'result.json',
                dict(skill='second', seed=3, accepted=True, trial=0, platform='desktop'))
    with pytest.raises(ValueError, match='duplicate'):
        ctrl.accepted(tmp_path, 'second', 1, pool['second'])


def test_desktop_control_api_never_submits_or_auto_resumes(tmp_path):
    app = create_app(Settings(_env_file=None, data_dir=tmp_path, postgres_password='test', minio_root_password='test-only',
                              console_password=None))
    api = '/api/v1/rsi/osworld/v7'
    with patch('alvarezgui.app.subprocess.Popen') as spawn:
        spawn.return_value.pid = 4321
        assert call(app, 'GET', api)[0] == 200
        assert call(app, 'GET', '/api/v1/rsi/osworld/v5')[0] == 404
        assert call(app, 'POST', api+'/train')[0] == 422
        assert call(app, 'POST', api+'/diagnose?eval_id=x&base=old')[0] == 422
        assert call(app, 'POST', api+'/record')[0] == 409
        ow.save(ow.work(tmp_path)/'round.json', dict(status='DIAGNOSED', policy=ow.POLICY, base=ow.BASE, selected=['a']))
        assert call(app, 'POST', api+'/pause')[0] == 200
        assert call(app, 'POST', api+'/record')[0] == 409
        with (ow.work(tmp_path)/'lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            assert call(app, 'POST', api+'/resume')[0] == 409
        spawn.assert_not_called()
        assert call(app, 'POST', api+'/resume')[0] == 200
        assert spawn.call_args.args[0][-1] == 'resume' and spawn.call_args.kwargs['pass_fds']


def test_desktop_preview_binds_both_arms_and_blocks_missing_evidence(tmp_path):
    _, parent, _ = ow.campaign(tmp_path)
    rows = [dict(version=v, task='private', domain='chrome', state='ok', evidence=True,
                 episode_id=v, official_infeasible=False,
                 audit=dict(steps=1, warnings=0, truncated=0, rejection=None))
            for v in (ow.BASE, ow.REFERENCE)]
    token = ow.preview(rows, 'eval', parent)['preview_digest']
    assert ow.preview(rows, 'other', parent)['preview_digest'] != token
    rows[1]['episode_id'] = 'replacement'
    assert ow.preview(rows, 'eval', parent)['preview_digest'] != token
    rows[1].update(state='infra', evidence=False)
    result = ow.preview(rows, 'eval', parent)
    assert 'preview_digest' not in result and 'private' not in str(result)
    assert result['comparison']['excluded'] == [dict(domain='chrome', version=ow.REFERENCE, reason='infra', count=1)]


def test_diagnose_rechecks_preview_before_any_teacher_or_recording(tmp_path, monkeypatch):
    root = ow.work(tmp_path)
    rows = [dict(version=v, task='private', domain='os', state='failed_stop', evidence=True,
                 episode_id=v, official_infeasible=False,
                 audit=dict(steps=1, warnings=0, truncated=0, rejection=None, signals={}))
            for v in (ow.BASE, ow.REFERENCE)]
    token = ow.preview(rows, 'eval', ow.campaign(root)[1])['preview_digest']
    args = Mock(stage='diagnose', eval_id='eval', base=ow.BASE, preview_digest='bad')
    monkeypatch.setattr(ow.ow, 'instruction', lambda *a, **kw: 'private evaluation goal')
    with patch.object(ctrl, 'connect'), patch.object(ow, 'source_trials', return_value=rows), \
         patch.object(ctrl, 'recorder') as rec, patch.object(ctrl, 'Tokenizer'), \
         patch.object(ctrl, 'parent_rows', return_value=[]), patch.object(ctrl, 'visual_review') as review:
        with pytest.raises(ValueError, match='stale'):
            ctrl.advance(args, Mock(), root)
        assert not (root/'round.json').exists()
        rec.assert_not_called()
        args.preview_digest = token
        rec.return_value.desktop_catalog.return_value = {'os/one':[Case('os','one',3)]}
        ctrl.advance(args, Mock(), root)
        assert ow.status(tmp_path)['round']['selected'] == ['os/one']
        assert ow.allowed_stages(ow.status(tmp_path)) == ['record', 'review']
        review.assert_not_called()
        rec.return_value.record_skill.assert_not_called()


def test_desktop_stage_confirmation_and_order(tmp_path):
    app = create_app(Settings(_env_file=None, data_dir=tmp_path, postgres_password='test',
                              minio_root_password='test-only', console_password=None))
    api = '/api/v1/rsi/osworld/v7/'
    state = dict(policy=ow.POLICY, base=ow.BASE, status='DIAGNOSED', selected=['s'], progress={})
    path = ow.work(tmp_path)/'round.json'
    with patch('alvarezgui.app.subprocess.Popen') as spawn:
        spawn.return_value.pid = 42
        assert call(app, 'POST', api+f'diagnose?eval_id=e&base={ow.BASE}')[0] == 422
        ow.save(path, state)
        assert call(app, 'POST', api+'review')[0] == 422
        assert call(app, 'POST', api+'review?confirm=review&number=2')[0] == 409
        assert call(app, 'POST', api+'publish?confirm=publish')[0] == 409
        assert call(app, 'POST', api+'train?confirm=train')[0] == 409
        spawn.assert_not_called()
        assert call(app, 'POST', api+'review?confirm=review&number=1')[0] == 200
        assert spawn.call_count == 1 and spawn.call_args.args[0][-1] == 'review'
        state['progress']['s'] = dict(status='accepted', rows=3)
        ow.save(path, state)
        assert call(app, 'POST', api+'review?confirm=review')[0] == 409
        assert call(app, 'POST', api+'publish?confirm=publish')[0] == 409
        assert ow.allowed_stages(ow.status(tmp_path)) == ['preview']
        state['preview'] = dict(rows=5, new_rows=3)
        ow.save(path, state)
        assert ow.allowed_stages(ow.status(tmp_path)) == ['publish']
        for status, stage in [('BUILT','train'), ('SUBMITTED','evaluate'), ('EVALUATING','verdict')]:
            state['status'] = status
            ow.save(path, state)
            assert call(app, 'POST', api+stage)[0] == 422
            assert call(app, 'POST', api+stage+'?confirm='+stage)[0] == 200
            assert spawn.call_args.args[0][-1] == stage
        state.update(status='REVIEWED', decision=dict(eligible=False))
        ow.save(path, state)
        assert call(app, 'POST', api+'adopt?confirm=adopt')[0] == 409
        assert ow.allowed_stages(ow.status(tmp_path)) == ['retain']


@pytest.mark.parametrize('stage', ['retain','adopt'])
def test_desktop_close_round_preserves_evidence_and_pins_parent(tmp_path, monkeypatch, stage):
    root = ow.work(tmp_path)
    settings = Settings(_env_file=None, data_dir=tmp_path, postgres_password='test',
                        minio_root_password='test-only', console_password='fake-password')
    dataset = 'v7-native-desktop-rsi-example'
    data = tmp_path/dataset
    data.mkdir()
    (data/'train.jsonl').write_bytes(b'fixture')
    state = dict(policy=ow.POLICY, status='REVIEWED', base=ow.BASE, source='original',
                 candidate='new-merged', eval_id='pair', run_id='run', dataset=dataset,
                 sha256=ctrl.sha(b'fixture'), audit_revision='audit-v2', parent=ow.PARENT_SHA,
                 task_digest=ctrl.digest(ow.task_set()), decision=dict(invalid=False, eligible=True))
    ow.save(root/'round.json', state)
    monkeypatch.setattr(ctrl, 'to_cfs', lambda path: data)
    with patch.object(ctrl, 'connect'), patch.object(ctrl, 'RegistryStore'), patch.object(ow, 'trials'), \
         patch.object(ow, 'verdict', return_value=state['decision']), patch.object(ctrl, 'ControlPlane') as cp:
        ctrl.advance(Mock(stage=stage), settings, root)
        cp.return_value.call.assert_not_called()
    s = ow.status(tmp_path)
    assert s['round'] is None and s['number'] == 2 and s['history'][0]['eval_id'] == 'pair'
    assert ow.read(root/'round.json') == state
    assert s['base'] == ('new-merged' if stage == 'adopt' else ow.BASE)
    assert s['source_run'] == ('run' if stage == 'adopt' else None)
    assert s['version'] == (dataset if stage == 'adopt' else ow.RELEASE)
    assert ow.campaign(root)[2] == root/'rounds'/'2'
