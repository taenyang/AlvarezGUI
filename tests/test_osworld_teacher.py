import json
from types import SimpleNamespace

from PIL import Image
import pytest

from scripts import collect_osworld_teacher as batch
from scripts import osworld_teacher as ot


class Tokens:
    def encode(self, value, **kwargs):
        return SimpleNamespace(ids=value.split())


def test_plan_breadth_holdout_and_retries():
    pairs = list(batch.tasks())
    assert len(pairs) == len(set(pairs)) == 50
    assert len({d for d, _ in pairs[:10]}) == 10
    assert batch.HOLDOUT not in batch.SEEDS and len(batch.SEEDS) >= 3
    d, k = pairs[0]
    events = []
    for i in range(3):
        for model in (ot.PRIMARY, ot.BACKUP):
            case, selected = batch.choose(events, d, k)
            assert (case.seed, selected) == (i, model)
            events.append(dict(domain=d, skill=k, seed=i, status='rejected'))
    for seed in [3, 4]:
        assert batch.choose(events, d, k)[0].seed == seed
        events.append(dict(domain=d, skill=k, seed=seed, status='accepted'))
    assert batch.choose(events, d, k) is None


def test_parse_rejects_invalid_or_unsafe_decisions():
    raw = dict(thought='Select the visible label.', memory={}, type='tap', x=105, y=238)
    action, patch, after = ot.parse(json.dumps(raw), {'progress':'Ready'}, Tokens())
    assert action['x'] == 105 and patch == {} and after == {'progress':'Ready'}
    for bad in [dict(raw, memory={'invalid':'x'}), dict(raw, x='105'), dict(raw, x=1000),
                dict(raw, thought='word ' * 31), dict(raw, extra=1)]:
        with pytest.raises(ValueError):
            ot.parse(json.dumps(bad), {}, Tokens())
    for bad in [dict(type='hotkey', keys=['ctrl','alt','t']), dict(type='infeasible'),
                dict(type='text', text='https://example.invalid')]:
        with pytest.raises(ot.Rejected):
            ot.parse(json.dumps(dict(thought='Test.', memory={}, **bad)), {}, Tokens())


def test_review_must_be_bound_to_every_supervised_frame(tmp_path):
    case = ot.Case('os', 'mkdir', 0)
    folder = tmp_path/'recording'/'attempt-test'
    folder.mkdir(parents=True)
    ot.save(folder/'case.json', dict(domain=case.domain, skill=case.skill, seed=0, goal=case.goal,
                                     budget=case.limit, model=ot.PRIMARY, sid='s'))
    ot.save(folder/'cleanup.json', dict(sid='s', removed=True))
    grade = dict(success=True, total=1., expected_sha256='a', actual_sha256='a')
    ot.save(folder/'initial.json', dict(grade, success=False, total=0., actual_sha256='b'))
    ot.save(folder/'terminal.json', grade)
    rows=[]
    for i,action in enumerate([dict(type='enter'),dict(type='terminate', reason='done')]):
        frame=folder/f'{i:03d}.png'
        Image.new('RGB',(1920,1080),('white','black')[i]).save(frame)
        sha=ot.sha(frame.read_bytes())
        raw=json.dumps(dict(thought='Observed.',memory={},**action))
        rows.append(dict(step_id=i, image=str(frame), action=action, done=bool(i), teacher=ot.PRIMARY,
                         reward=grade if i else dict(total=0.,success=False), instruction=case.goal,
                         input_sha256=sha, execution_sha256=sha, memory={}, memory_update={}, thought='Observed.',raw=raw))
    (folder/'steps.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
    steps=[dict(id=i,label='keep',evidence='Verified visible state.') for i in range(2)]
    key=ot.save_evidence(tmp_path/'visual-review', rows, [r['input_sha256'] for r in rows], steps)
    audit=dict(reviewer=ot.REVIEWER, prompt_sha256=ot.digest(ot.REVIEW), evidence=key, steps=steps)
    ot.save(folder/'review.json',audit)
    assert batch.verify(tmp_path,folder,case,Tokens())[0] == rows
    for invalid in [steps[:1], [steps[0],dict(steps[1],label='wrong')], [dict(steps[0],evidence='Edited.'),steps[1]]]:
        ot.save(folder/'review.json',dict(audit,steps=invalid))
        with pytest.raises(ValueError):
            batch.verify(tmp_path,folder,case,Tokens())
    ot.save(folder/'review.json',audit)
    (folder/'000.png').write_bytes((folder/'001.png').read_bytes())
    with pytest.raises(ot.Rejected, match='frame mismatch'):
        batch.verify(tmp_path,folder,case,Tokens())


def test_media_clock_exception_never_masks_a_click_target_or_document_change():
    from io import BytesIO
    from PIL import ImageDraw

    def png(box=None):
        image = Image.new('RGB', (1920, 1080), 'black')
        if box:
            ImageDraw.Draw(image).rectangle(box, fill='white')
        out = BytesIO()
        image.save(out, 'PNG')
        return out.getvalue()

    case = ot.Case('vlc', 'speed', 1)
    left = png()
    clock = png((683, 725, 690, 733))
    away = dict(type='tap', x=520, y=410)
    assert ot.stable(left, clock, case, away)
    assert not ot.stable(left, clock, case, dict(type='tap', x=357, y=675))
    assert not ot.stable(left, clock, ot.Case('os', 'mkdir', 1), away)
    assert not ot.stable(left, png((700, 400, 1000, 620)), case, away)
    cursor = png((1088, 543, 1088, 617))
    assert ot.stable(left, cursor, ot.Case('libreoffice_impress', 'retitle', 1), dict(type='text'))
    assert not ot.stable(left, cursor, ot.Case('libreoffice_impress', 'retitle', 1), away)
