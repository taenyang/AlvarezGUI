"""Synthetic file observations only; no VM, task imports or service requests."""
import hashlib
from types import SimpleNamespace

import pytest

from scripts import check_osworld_v2_batch as batch
from scripts import osworld_v21_effects as effects
from scripts import report_osworld_v2 as report


A, B = 'a' * 64, 'b' * 64


def trace(task, before=None, after=None):
    calls = {'evaluate': 1, 'postconfig': 1, 'execute': 1}
    calls.update(dict.fromkeys(effects.TARGETS[task][2], 1))
    return dict(before=before, pregrade=before, after=after, cache=after, calls=calls)


def test_only_count_grading_phase_and_keep_model_monitor():
    class Task:
        def evaluate(self):
            self._try_export_from_gimp()

        def _try_export_from_gimp(self):
            pass

    class Controller:
        def setup(self):
            self._execute_setup()

        def _execute_setup(self):
            pass

    env = SimpleNamespace(task_config=Task(), setup_controller=Controller())
    client = SimpleNamespace(generate_chat=lambda: None, generate_text=lambda: None)
    data, row = {}, {}
    env.setup_controller.setup()
    with batch.monitor_model_calls(row, client):
        with effects.monitor(env, '054', data):
            env.task_config.evaluate()
            env.setup_controller.setup()
    env.task_config.evaluate()
    assert data['calls'] == dict(evaluate=1, postconfig=1, execute=1, gimp=1)
    assert not any(row['model_calls'].values())
    with pytest.raises(RuntimeError, match='synthetic'):
        with effects.monitor(env, '054', {}):
            raise RuntimeError('synthetic')
    with effects.monitor(env, '054', {}):
        pass


@pytest.mark.parametrize('task,before,after,effect,review', [
    ('003', A, A, 'unchanged', False), ('004', A, B, 'changed', True),
    ('053', None, None, 'absent', False), ('054', None, A, 'created', True),
    ('061', A, None, 'removed', True), ('061', A, A, 'unchanged', True),
])
def test_calls_are_not_file_effects(task, before, after, effect, review):
    evidence = trace(task, before, after)
    assert effects.summarize(task, evidence)['grade_effect'] == effect
    assert effects.needs_review(task, evidence) is review
    assert batch.verdict(dict(task=task, grade_trace=evidence, done=True, wait_score=0)) == ('review' if review else 'complete')


def test_cache_hash_and_inconsistent_observations(tmp_path):
    env = SimpleNamespace(cache_dir=tmp_path)
    assert effects.cached(env, '003') is None
    (tmp_path / 'res.pptx').write_bytes(b'sample')
    assert effects.cached(env, '003') == hashlib.sha256(b'sample').hexdigest()
    for extra in [dict(pregrade=B), dict(cache=None), dict(cache=B)]:
        assert effects.needs_review('003', {**trace('003', A, A), **extra})


def test_only_slide_text_is_compared_not_zip_metadata(tmp_path):
    import zipfile

    source = tmp_path / effects.INPUTS['003']
    source.parent.mkdir()
    cache = tmp_path / 'res.pptx'
    env = SimpleNamespace(cache_dir=tmp_path)

    def write(path, text):
        with zipfile.ZipFile(path, 'w') as z:
            z.writestr('ppt/slides/slide1.xml', '<a:p xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                       + ''.join(f'<a:r><a:t>{part}</a:t></a:r>' for part in text) + '</a:p>')
            z.writestr('docProps/core.xml', path.name)

    write(source, ['one', 'two'])
    write(cache, ['onetwo'])
    assert effects.inspect_copy(env, '003', tmp_path) == 'text_equal'
    write(cache, ['different'])
    assert effects.inspect_copy(env, '003', tmp_path) == 'text_differs'


def test_slide_comparison_separates_empty_paragraphs_from_character_changes():
    before = [['a', ''], ['a b'], ['ab'], ['a', 'b'], ['a1'], ['a!'], ['a'], ['a'], ['a']]
    after = [['a'], [' a  b'], ['a', 'b'], ['b', 'a'], ['a2'], ['a?'], ['b'], ['a'], ['a' + chr(0x200b)]]
    assert effects.compare_text(before, after) == dict(empty_paragraphs=1, normalized=1, boundaries=1,
        reordered=1, numeric_or_symbol=1, punctuation=1, other_text=1, exact=1, format_controls=1)


def test_ordered_text_follows_presentation_relationships(tmp_path):
    import zipfile

    path = tmp_path / 'demo.pptx'
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('ppt/presentation.xml', '<presentation xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                   '<sldIdLst><sldId r:id="b"/><sldId r:id="a"/></sldIdLst></presentation>')
        z.writestr('ppt/_rels/presentation.xml.rels', '<Relationships>'
                   '<Relationship Id="a" Type="demo/slide" Target="slides/slide1.xml"/>'
                   '<Relationship Id="b" Type="demo/slide" Target="/ppt/slides/slide2.xml"/></Relationships>')
        for n in (1, 2):
            z.writestr(f'ppt/slides/slide{n}.xml', '<a:p xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                       f'<a:r><a:t>{n}</a:t></a:r></a:p>')
    assert effects.ordered_text(path) == [['2'], ['1']]


def test_slide_summary_does_not_accept_wrong_page_counts(tmp_path):
    frame = tmp_path / 'frame'
    frame.write_bytes(b'frame')
    row = dict(task='003', stage='review', wait_score=0, done=True, grade_trace=trace('003', A, B),
               grade_copy_check='text_differs', screen_hash=hashlib.sha256(b'frame').hexdigest())
    for wrong in [dict(exact=5), dict(exact=6, unknown=1), dict(exact=True, reordered=5)]:
        item = report.evidence('test', dict(row, slide_changes=wrong), 'strict', frame)
        assert item['status'] == 'invalid_evidence' and item['wait_score'] is None
    item = report.evidence('test', dict(row, slide_changes=dict(exact=4, empty_paragraphs=2)), 'strict', frame)
    assert item['slide_changes'] == 'empty_paragraphs:2;exact:4'
    assert item['status'] == 'review' and item['wait_score'] == 0


def test_official_text_counts_are_separate_from_xml_changes(tmp_path):
    frame = tmp_path / 'frame'
    frame.write_bytes(b'frame')
    row = dict(task='004', stage='review', wait_score=0, done=True, grade_trace=trace('004', A, B),
               grade_copy_check='text_differs', slide_changes={'exact': 23, 'other_text': 1},
               screen_hash=hashlib.sha256(b'frame').hexdigest())
    for locked, mutable in [(0, 0), (1, 0), (0, 1), (False, 0), (18, 0), (0, 8)]:
        row['official_text_changes'] = dict(locked=locked, mutable=mutable)
        item = report.evidence('test', row, 'strict', frame)
        if type(locked) is not int or locked > 17 or mutable > 7:
            assert item['status'] == 'invalid_evidence' and item['wait_score'] is None
        else:
            assert item['locked_text_changes'] == locked and item['mutable_text_changes'] == mutable
            assert ('locked_text_changed' in item['reason']) == bool(locked)


def test_cache_kind_must_match_task_and_presence(tmp_path):
    frame = tmp_path / 'frame'
    frame.write_bytes(b'frame')
    row = dict(task='054', stage='review', wait_score=0, done=True, grade_trace=trace('054', None, B),
               screen_hash=hashlib.sha256(b'frame').hexdigest())
    for wrong in ['absent', 'frame_decoded', 'text_equal']:
        item = report.evidence('test', dict(row, grade_copy_check=wrong), 'strict', frame)
        assert item['status'] == 'invalid_evidence' and item['wait_score'] is None
    item = report.evidence('test', dict(row, grade_copy_check='image_decoded'), 'strict', frame)
    assert item['grade_copy_check'] == 'image_decoded' and item['status'] == 'review'


def test_no_zero_from_invalid_grade_trace(tmp_path):
    frame = tmp_path / 'frame'
    frame.write_bytes(b'frame')
    row = dict(task='053', stage='complete', wait_score=0, done=True,
               screen_hash=hashlib.sha256(b'frame').hexdigest())
    for invalid in [None, {}, dict(trace('053'), calls={'evaluate': 1}), dict(trace('053'), after='bad')]:
        item = report.evidence('test', dict(row, grade_trace=invalid), 'strict', frame)
        assert item['status'] == 'invalid_evidence' and item['wait_score'] is None
    created = report.evidence('test', dict(row, grade_trace=trace('053', None, B)), 'strict', frame)
    assert created['status'] == 'review' and created['wait_score'] == 0
    assert report.review_category(created) == 'grader_output'
