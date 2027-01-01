from types import SimpleNamespace
from unittest.mock import Mock
import zipfile

import pytest

from scripts import check_osworld_v21_initial as initial


def test_baseline_must_match_official_input_and_monitored_wait():
    item = dict(status='review', wait_score=.05, baseline_file='unchanged', generate_chat=0, generate_text=0)
    row = dict(baseline_before='a'*64, baseline_after='a'*64)
    initial.validate_attempt(item, row, 'a'*64)
    for change in [dict(generate_chat=None), dict(generate_text=1), dict(wait_score=0), dict(status='error')]:
        with pytest.raises(ValueError):
            initial.validate_attempt({**item, **change}, row)
    with pytest.raises(ValueError):
        initial.validate_attempt(item, row, 'b'*64)
    with pytest.raises(ValueError):
        initial.validate_attempt(item, {**row, 'baseline_after': 'b'*64})


def test_grade_change_requires_pregrade_original_and_exact_cached_inputs():
    before, after, reference = 'a' * 64, 'b' * 64, 'c' * 64
    item = dict(status='review', wait_score=.05, baseline_file='changed', generate_chat=0, generate_text=0)
    doc = dict(result=after, reference=reference, structure=True, figure=False)
    row = dict(task='015', baseline_before=before, baseline_pregrade=before, baseline_after=after,
               graded_document=doc)
    with pytest.raises(ValueError):
        initial.validate_attempt(item, row, before)
    initial.validate_graded_copy(item, row, before, reference)
    for change in [dict(task='076'), dict(baseline_pregrade=after), dict(baseline_after=before),
                   dict(graded_document=None), dict(graded_document=dict(doc, figure=True)),
                   dict(graded_document=dict(doc, reference=after)), dict(graded_document=dict(doc, result=before))]:
        with pytest.raises(ValueError):
            initial.validate_graded_copy(item, {**row, **change}, before, reference)


def test_preexisting_template_requires_exact_trace():
    log = '''[EVAL] Blender file: None
[EVAL] WebM video: None
[EVAL] Presentation file: /home/user/Templates/PPTX Presentation.pptx
[EVAL] PPTX text content: False
[EVAL] PPTX dark background: False
[EVAL] PPTX embedded media: False
[EVAL] ========== FINAL: 0.05 =========='''
    assert initial.template_score(log) == {'preexisting_presentation': .05}
    for variant in [log.replace('Templates', 'Desktop'), log.replace('False', 'True'), log + '\n[EVAL] error']:
        with pytest.raises(ValueError):
            initial.template_score(variant)


def test_document_rejects_equal_total_with_different_cause():
    metric = Mock()
    metric.score_young_modulus_report.return_value = .05
    metric._young_modulus_structure_matches.return_value = True
    metric._young_modulus_has_fit_figure.return_value = False
    assert initial.document_score(metric, 'src', 'ref')['structure'] == .05
    metric._young_modulus_structure_matches.return_value = False
    with pytest.raises(ValueError):
        initial.document_score(metric, 'src', 'ref')


def test_deck_recomputes_each_weight_and_penalty(tmp_path):
    deck = tmp_path / 'test.pptx'
    with zipfile.ZipFile(deck, 'w') as z:
        z.writestr('example', b'example')
    metric = SimpleNamespace(_check_slide6=lambda z: 0, _notes_penalty=lambda z: .1)
    for slide, value in [(1, 0), (2, .5), (4, 1), (5, 0)]:
        setattr(metric, f'_check_slide{slide}_details', Mock(return_value=(value, {})))
    parts = initial.deck_score(metric, deck)
    assert parts['slide_2'] == .05 and parts['slide_4'] == .5
    assert sum(parts.values()) == pytest.approx(.45)
