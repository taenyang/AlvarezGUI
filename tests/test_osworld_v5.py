from dataclasses import asdict, replace
import json
from types import SimpleNamespace

from PIL import Image, ImageDraw
import pytest

from scripts import collect_osworld_v5 as v
from scripts.osworld_teacher_v5 import CAPABILITIES, Case, HOLDOUT


class Tokens:
    def encode(self, text, **kwargs):
        return SimpleNamespace(ids=text.split())


def recording(root, case, *, label='recovery'):
    folder = root / 'recording/attempt-a'
    folder.mkdir(parents=True)
    ot = v.ot
    ot.save(folder / 'case.json', dict(case=asdict(case), model=ot.PRIMARY, sid='demo'))
    ot.save(folder / 'cleanup.json', dict(sid='demo', removed=True))
    if case.recovery:
        actions = [*case.prefix, dict(type='hotkey', keys=['ctrl', 'pageup']), dict(type='text', text='47'),
                   dict(type='hotkey', keys=['ctrl', 's']), dict(type='terminate', reason='done')]
    else:
        actions = [dict(type='tap', x=345, y=462)]
        if case.available:
            actions.extend([dict(type='tap', x=328, y=564), dict(type='terminate', reason='done')])
        else:
            actions.append(dict(type='infeasible'))
    rows, verdicts = [], []
    for i, action in enumerate(actions):
        context, last = i < len(case.prefix), i == len(actions)-1
        path = folder / f'{i:03d}.png'
        im = Image.new('RGB', (1920, 1080), 'white')
        if i == 1:
            draw = ImageDraw.Draw(im)
            draw.rectangle((121, 312, 380, 335), fill='black')
            draw.rectangle((120, 1020, 255, 1055), fill='black')
        im.save(path)
        stamp = ot.sha(path.read_bytes())
        note = None if context else 'Observed.'
        state = case.expected('initial' if i == 0 else 'final' if last else 'details')
        rows.append(dict(step_id=i, image=str(path), input_sha256=stamp, execution_sha256=stamp,
                         instruction=case.goal, state=state, context_only=context, memory={}, memory_update={},
                         teacher=None if context else ot.PRIMARY, thought=note, action=action,
                         raw=None if context else json.dumps(dict(action, thought=note, memory={})),
                         done=last, reward=dict(total=0., success=False)))
        if not context:
            verdicts.append(dict(id=i, label=label if case.recovery and i == 1 else 'keep', evidence='visible state'))
    rows[-1]['reward'] = v.grade(case, rows)
    (folder / 'steps.jsonl').write_text('\n'.join(map(json.dumps, rows)))
    key = v.save_evidence(root / 'visual-review', rows, [r['input_sha256'] for r in rows], verdicts)
    ot.save(folder / 'review.json', dict(reviewer=ot.REVIEWER, prompt_sha256=ot.digest(v.REVIEW),
                                        evidence=key, steps=verdicts))
    return folder


def test_wrong_sheet_context_is_not_a_target(tmp_path):
    case = Case('wrong-sheet', 0)
    folder = recording(tmp_path, case)
    rows, audit = v.verify(tmp_path, folder, case, Tokens())
    targets = v.targets(case, rows, audit)
    first, sample = targets[0]
    assert [r['step_id'] for r, _ in targets] == [1, 2, 3, 4]
    assert first['history'] == case.prefix and 'pagedown' in first['conversations'][0]['content']
    assert sample['sft_bucket'] == 'recovery' and 'pageup' in first['conversations'][1]['content']
    assert all('pagedown' not in r['conversations'][-1]['content'] for r, _ in targets)
    assert all('Archive lot' not in str(r) for r, _ in targets)
    rows[0]['context_only'] = False
    with pytest.raises(ValueError, match='unmasked'):
        v.targets(case, rows, audit)
    (folder / '000.png').write_bytes((folder / '001.png').read_bytes())
    with pytest.raises(ValueError, match='changed frame'):
        v.verify(tmp_path, folder, case, Tokens())


def test_unverified_correction_is_not_an_ordinary_demo(tmp_path):
    case = Case('wrong-sheet', 0)
    folder = recording(tmp_path, case, label='keep')
    with pytest.raises(v.ot.Rejected, match='corrective'):
        v.verify(tmp_path, folder, case, Tokens())
    with pytest.raises(v.ot.Rejected, match='visible'):
        case.check_prefix(folder / '000.png', folder / '000.png')


@pytest.mark.parametrize('skill', CAPABILITIES)
@pytest.mark.parametrize('enabled', [False, True])
def test_capability_terminal_and_label_isolation(tmp_path, skill, enabled):
    case = Case(skill, 0, enabled)
    other = replace(case, available=not enabled)
    assert case.goal == other.goal and case.filename == other.filename
    assert case.expected('initial') == other.expected('initial') and case.expected('details') != other.expected('details')
    folder = recording(tmp_path, case)
    rows, audit = v.verify(tmp_path, folder, case, Tokens())
    targets = v.targets(case, rows, audit)
    assert all(case.expected('details') not in row['conversations'][0]['content'] for row, _ in targets)
    last = json.loads(targets[-1][0]['conversations'][1]['content'])
    assert last['type'] == ('terminate' if enabled else 'infeasible')
    if not enabled:
        with pytest.raises(v.ot.Rejected, match='unexpected infeasible'):
            v.ot.parse(rows[-1]['raw'], {}, Tokens())
    with pytest.raises(v.ot.Rejected):
        v.grade(other, rows)
    with pytest.raises(v.ot.Rejected):
        v.grade(case, [rows[-1]])
    with pytest.raises(v.ot.Rejected):
        v.grade(case, rows[:-1] + [dict(rows[-1], state='missing window')])
    with pytest.raises(v.ot.Rejected):
        v.grade(case, rows[:-1] + [dict(rows[-1], action={'type': 'infeasible' if enabled else 'terminate'})])


def test_pairing_retries_and_holdout():
    def event(seed, available, status='accepted'):
        return dict(case=asdict(Case('access', seed, available)), status=status)
    events = [event(0, True), event(0, False, 'rejected')]
    selected, pending = v.selection(events)
    assert not selected and (Case('access', 0, False), v.ot.BACKUP) in pending
    events += [event(0, False, 'rejected'), event(1, True)]
    selected, pending = v.selection(events)
    assert not selected and (Case('access', 1, False), v.ot.PRIMARY) in pending
    selected, _ = v.selection(events + [event(1, False)])
    assert [c.seed for c, _ in selected] == [1, 1]
    with pytest.raises(ValueError, match='holdout'):
        v.selection([event(HOLDOUT, False)])
    assert v.qc.guarded('osworld-teacher-v5-pilot')
    with pytest.raises(ValueError, match='unknown desktop release'):
        v.qc.verify_release('osworld-teacher-v5-pilot', None)
