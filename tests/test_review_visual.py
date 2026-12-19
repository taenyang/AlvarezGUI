import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1] / 'scripts'), *sys.path]):
    from scripts import review_visual as visual, review_summary


def step(i, target=True):
    return {'step_id': i, 'step_uid': f'ep:{i}', 'supervision': {'eligible': target},
            'observation': {'path': 'screen.png'}, 'decision': {'action': {'type': 'back'}, 'thought': 'Return'}}


@pytest.mark.parametrize('length', [1, 40, 41, 57])
def test_context_is_not_judged_twice(length):
    steps = [step(i) for i in range(length)]
    jobs = list(visual.segments(steps))
    assert [s for judged, _ in jobs for s in judged] == steps
    for judged, visible in jobs:
        assert len(visible) <= 50
        if judged[-1] != steps[-1]:
            assert steps[judged[-1]['step_id'] + 1] in visible


def test_no_unapproved_grades_or_implicit_network(monkeypatch, tmp_path):
    assert set(visual.COHORTS) == {'A', 'B', 'C'}
    (tmp_path / 'var').mkdir()
    monkeypatch.setattr(visual, 'ROOT', tmp_path)
    monkeypatch.setattr(visual, 'cohort', lambda grade: [(dict(grade=grade), 'goal', [])])
    calls = []
    def fake(job, *, send, out):
        calls.append((job[0]['grade'], send, out.name))
        return []
    monkeypatch.setattr(visual, 'review_one', fake)
    for args in ([], ['--grade', 'B'], ['--grade', 'A']):
        monkeypatch.setattr(sys, 'argv', ['review_visual.py', '--pilot', *args])
        visual.main()
    assert calls == [(g, False, f'visual-v16-{g.lower()}-20261219') for g in 'CBA']
    monkeypatch.setattr(sys, 'argv', ['review_visual.py', '--grade', 'D', '--send'])
    with pytest.raises(SystemExit):
        visual.main()
    assert len(calls) == 3


def test_review_cannot_create_new_targets_or_skip_steps():
    expected = [step(1, False), step(2)]
    history = dict(id=1, label='history', evidence='no target')
    keep = dict(id=2, label='keep', evidence='a visible button')
    assert visual.parse(json.dumps({'steps': [history, keep]}), expected) == [history, keep]
    for bad in ([history], [keep, history], [history, history], [dict(history, label='keep'), keep],
                [history, dict(keep, label='history')], [history, dict(keep, evidence='')]):
        with pytest.raises(ValueError):
            visual.parse(json.dumps({'steps': bad}), expected)


@pytest.mark.parametrize('grade', ['A', 'B', 'C'])
def test_report_counts_flags_and_escapes_model_output(grade):
    row = dict(episode_id='toy:1', source='archive', task='toy', grade=grade)
    items = [dict(step_uid=f'ep:{i}', target=True, id=i, label=label, evidence='<script>')
             for i, label in enumerate(['redundant', 'wrong', 'uncertain', 'recovery'])]
    flags = {x['step_uid']: ['repeated_action'] for x in items}
    summary, episodes, page = visual.report([(row, 'goal', [step(i) for i in range(4)])], [items], flags)
    assert summary['grade'] == grade and f'<title>{grade} 级视觉复核</title>' in page
    assert episodes[0]['attention'] == [0, 1, 2]
    assert summary['episode_priority'] == {'wrong': 1}
    assert summary['by_flag']['repeated_action']['recovery'] == 1
    assert '<script>' not in page and '&lt;script&gt;' in page


def test_summary_requires_disjoint_complete_reviews_and_keeps_history_out():
    meta = dict(episode_id='toy:1', task='toy', grade='B', source='archive')
    steps = [step(0, False), step(1)]
    for s in steps:
        s['observation']['image_id'] = 'sha256:test'
    jobs = [(meta, 'goal', steps)]
    verdicts = [dict(episode_id='toy:1', step_uid=f'ep:{i}', target=bool(i), id=i, label=label, evidence='test')
                for i, label in enumerate(['history', 'uncertain'])]
    rows = review_summary.join(jobs, verdicts, 'B')
    summary, attention = review_summary.summarize(rows)
    assert summary['targets'] == 1 and attention == [rows[1]]
    rows[1]['evidence'] = '<script>'
    page = review_summary.attention_page(jobs, rows)
    assert page.count('class="flag"') == 1 and 'history' in page and 'uncertain' in page
    assert '&lt;script&gt;' in page and '<script>' not in page
    for bad in (verdicts[:1], verdicts * 2, [dict(verdicts[0], label='keep'), verdicts[1]]):
        with pytest.raises(ValueError):
            review_summary.join(jobs, bad, 'B')
    with pytest.raises(ValueError, match='overlapping'):
        review_summary.summarize(rows * 2)


def test_full_report_requires_exact_pool_targets_not_just_counts():
    from types import SimpleNamespace
    pool = SimpleNamespace(sources={'toy:1': 'archive'}, episodes={'toy:1': [{'step_id': 1}]})
    target = dict(episode_id='toy:1', source='archive', step_id=1, label='wrong')
    history = dict(target, step_id=0, label='history')
    review_summary.check_pool([history, target], pool)
    for bad in ([history], [target, target], [dict(target, step_id=0)], [dict(target, source='other')]):
        with pytest.raises(ValueError, match='replay pool'):
            review_summary.check_pool(bad, pool)


def test_clock_only_never_masks_changes_in_app(tmp_path, monkeypatch):
    from PIL import Image
    monkeypatch.setattr(visual, 'DATA', tmp_path)
    frames = [step(i) for i in range(3)]
    image = Image.new('RGBA', (1080, 2400), 'white')
    for i, xy in enumerate([(30, 14), (100, 22), (540, 700)]):
        image.putpixel(xy, (10, 20, 30, 255))
        image.save(tmp_path / f'{i}.png')
        frames[i]['observation'] = dict(image_id=str(i), path=f'{i}.png')
    assert list(visual.clock_only_steps(frames)) == ['ep:0']
    monkeypatch.setattr(review_summary, 'DATA', tmp_path)
    rows = [dict(step_uid=s['step_uid'], action_type='wait', label='keep') for s in frames]
    counts = review_summary.audit_waits([({}, 'goal', frames)], rows)
    assert counts == {'clock_only': {'keep': 1}, 'other_change': {'keep': 1}}
    assert all(r['label'] == 'keep' for r in rows)


def test_cache_only_checks_model_and_input(tmp_path, monkeypatch):
    monkeypatch.setattr(visual, 'request_parts', lambda *args: [('text', 'a')])
    job = (dict(episode_uid='ep', episode_id='toy:1'), 'goal', [step(0)])
    assert visual.review_one(job, send=False, out=tmp_path) is None
    (tmp_path / 'ep-0.json').write_text(json.dumps(dict(model=visual.MODEL, input_sha256='different')))
    with pytest.raises(ValueError, match='stale review'):
        visual.review_one(job, send=False, out=tmp_path)
