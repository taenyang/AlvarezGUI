import io
import json
from collections import Counter
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
from PIL import Image

from scripts import osworld_adaptive as a

s, d, c = a.student, a.discovery, a.compiler


class Tokens:
    def encode(self, text, **kwargs):
        return SimpleNamespace(ids=text.split())


def example(seed=0):
    return c.Case(c.CALC, ['sum-units', 'bold-headers'], seed)


def shot(n):
    stream = io.BytesIO()
    Image.new('RGB', (1920, 1080), (n, 40, 0)).save(stream, 'PNG')
    return stream.getvalue()


def test_judge_coordinates_are_versioned_without_changing_prior_batch():
    from scripts.osworld_rsi import adaptive_command
    original = s.JUDGE
    runner = SimpleNamespace(student=s, main=lambda argv: s.JUDGE)
    assert adaptive_command(runner, ['preview', '--batch', '1']) == original
    updated = adaptive_command(runner, ['record', '--batch=2', '--student', 'auto'])
    assert '0 to 999' in updated and '1.92' in updated and '1.08' in updated
    assert s.JUDGE == original


def test_discover_only_aggregate_and_no_duplicate(monkeypatch):
    monkeypatch.setattr(d.desktop.ow, 'instruction', lambda *args, **kw: 'SECRET 99 total and bold header')
    row = dict(domain=c.CALC, version='v', task='osworld:libreoffice_calc/private', evidence=True,
               state='timeout', official_infeasible=False, max_stuck=3)
    result = d.aggregate([row, dict(row, evidence=False), dict(row, state='ok'), dict(row, official_infeasible=True)], 'v', None)
    assert result[c.CALC]['failed'] == result[c.CALC]['repeat'] == 1
    assert 'SECRET' not in str(result) and 'private' not in str(result)
    assert d.rankings(c.CALC, result[c.CALC], Counter(), set())[0]['operations'] == list(example().operations)
    assert not d.rankings(c.CALC, result[c.CALC], Counter(), {example().skill})
    with pytest.raises(ValueError, match='duplicate'):
        d.compile_skill(c.CALC, example().operations, {example().goal.casefold()})


def test_generated_split_and_retry():
    spec = d.compile_skill(c.CALC, example().operations, set())
    cases = a.candidates({'skills': [spec]})
    assert len(cases) == 6 and example(6).key not in cases
    fail = dict(status='rejected', key=example().key)
    assert a.choose(cases, [fail])[1] == s.ot.BACKUP
    assert a.choose(cases, [fail, fail])[0].seed == 1
    assert not a.choose(cases, [dict(fail, status='accepted')])
    spec['cases'][0]['goal'] = 'forged'
    with pytest.raises(ValueError, match='changed'):
        a.candidates({'skills': [spec]})


def test_private_student_does_not_borrow_or_remove_public_deployment(monkeypatch):
    db = MagicMock(autocommit=True)
    store = Mock()
    store.get_model_version.return_value = {'metrics': {'output_format': s.ot.FMT}}
    monkeypatch.setattr(s, 'RegistryStore', lambda _: store)
    def execute(sql, params):
        return Mock(fetchone=lambda: {'ok':True} if 'pg_try_advisory_lock' in sql else None)
    db.execute.side_effect = execute
    with pytest.raises(ValueError, match='never borrow'):
        with s.private_student(db, 'v', lambda: None):
            pytest.fail('unexpected manual deployment')
    assert all('DELETE' not in call.args[0] for call in db.execute.call_args_list)
    assert 'advisory_unlock' in db.execute.call_args.args[0]
    db.reset_mock()
    db.execute.side_effect = lambda sql, args: Mock(fetchone=lambda: {'ok': True, 'rsi_owner': args[-1]})
    monkeypatch.setattr(s.shared, 'wait_student', Mock(side_effect=RuntimeError('load failed')))
    with pytest.raises(RuntimeError, match='load failed'):
        with s.private_student(db, 'v', lambda: None):
            pytest.fail('unexpected usable deployment')
    deleted = [call for call in db.execute.call_args_list if 'DELETE' in call.args[0]]
    assert len(deleted) == 1 and deleted[0].args[1] == db.execute.call_args_list[1].args[1]
    assert 'rsi_owner=%s' in deleted[0].args[0]


def test_student_wire_and_unsafe_actions_are_rejected():
    infer = Mock()
    with pytest.raises(ValueError, match='training seed'):
        s.propose(infer, 'v', example(6), b'x', [])
    infer.assert_not_called()
    infer.return_value = SimpleNamespace(request_id='wrong')
    with pytest.raises(ValueError, match='mismatch'):
        s.propose(infer, 'v', example(), b'x', [])
    with pytest.raises(s.ot.Rejected, match='shortcut'):
        s.validate_student_action(dict(thought='test', type='hotkey', keys=['ctrl','alt','t']), Tokens())
    with pytest.raises(s.ot.Rejected, match='uncertain'):
        s.check_vote({'decision':'uncertain'})
    with pytest.raises(s.ot.Rejected, match='no change'):
        s.replacement(dict(type='enter', thought='Before'), dict(type='enter', thought='After'))


def test_student_prefix_handoff_replay_and_tamper(tmp_path, monkeypatch):
    case = example()
    initial, final = case.expected('initial'), case.expected('final')
    monkeypatch.setattr(c.Case, 'setup', lambda *args: None)
    states = iter([initial]*4 + [final]*2)
    monkeypatch.setattr(c.Case, 'observe_state', lambda *args: next(states))
    snapshots = iter([shot(i) for i in (1,1,2,2,3,3)])
    monkeypatch.setattr(s.ot, 'snapshot', lambda cap: next(snapshots))
    actions = iter([dict(thought='Select.',type='tap',x=100,y=220), dict(thought='Incorrect.',type='tap',x=5,y=7)])
    def infer(req):
        assert req.action_space == 'desktop' and not req.memory
        act = next(actions)
        return SimpleNamespace(model_version='v', request_id=req.request_id, output_format=s.ot.FMT,
                               raw_output=json.dumps(act), action=act)
    votes = iter([dict(decision='accept'),dict(decision='correct',error_type='wrong_target',evidence='Unrelated button.')])
    worker = s.rules.runner(s.PORT)
    worker.execute = Mock()
    replies = iter([dict(thought='Save.',type='hotkey',keys=['ctrl','s'],memory={'progress':'Edited'}),
                    dict(thought='Saved.',type='terminate',reason='done',memory={})])
    def ask(model, case, history, memory, png, tok):
        raw = json.dumps(next(replies))
        return raw, s.rules.parse(raw, memory, tok)
    worker.ask = ask
    folder = tmp_path/'recording/attempt-a'
    folder.mkdir(parents=True)
    model = s.ot.PRIMARY
    rows = s.perform(worker, case, Mock(), folder, model, Tokens(), 'v', infer, lambda *args: next(votes))
    assert [x.args[1]['type'] for x in worker.execute.call_args_list] == ['tap','hotkey']
    assert rows[0]['context_only'] and rows[1]['correction'] and rows[2]['memory'] == {'progress':'Edited'}
    s.ot.save(folder/'case.json',dict(key=case.key,model=model,sid='test',student='v'))
    s.ot.save(folder/'cleanup.json',dict(removed=True,sid='test'))
    def fake_review(root, directory, steps):
        labels = [dict(id=i,label='keep',evidence='visible target') for i in (1,2)]
        key = s.ot.save_evidence(root/'visual-review',steps,[r['input_sha256'] for r in steps],labels)
        s.ot.save(directory/'review.json',dict(steps=labels,reviewer=s.ot.REVIEWER,evidence=key,
                                               prompt_sha256=s.ot.digest(worker.REVIEW)))
    worker.review = fake_review
    s.review(worker,tmp_path,folder,rows)
    targets, prefix = s.verify(tmp_path,folder,case,Tokens(),'v')
    assert prefix == 1 and [r['step_id'] for r in targets] == [1,2]
    assert 'Incorrect' not in str(targets) and 'Unrelated button' not in str(targets)
    assert targets[0]['history'] == [dict(thought='Select.',type='tap',x=100,y=220)]
    assert targets[0]['source'] == 'desktop-same-state-correction'
    rows[1]['proposal']['state_digest']='changed'
    (folder/'steps.jsonl').write_text('\n'.join(map(json.dumps,rows)))
    with pytest.raises(ValueError, match='stale review'):
        s.verify(tmp_path,folder,case,Tokens(),'v')
