from io import BytesIO
import json
from types import SimpleNamespace

from pptx import Presentation
from pptx.enum.text import PP_ALIGN
from pptx.util import Pt
import pytest

from scripts import osworld_v5_gap as gap


def payload(prs):
    stream = BytesIO()
    prs.save(stream)
    return stream.getvalue()


@pytest.mark.parametrize('seed', range(7))
def test_real_font_names_and_heading_must_match(seed):
    case = gap.Deck('type-pair', seed)
    deck = Presentation(BytesIO(case.deck()))
    heading, left, right = deck.slides[0].shapes
    assert heading.text_frame.paragraphs[0].runs[0].font.name == 'DejaVu Sans'
    assert case.typeface in ('DejaVu Serif', 'DejaVu Sans Mono')
    assert case.state(payload(deck)) == case.expected('initial') != case.expected('final')
    for box in (left, right):
        font = box.text_frame.paragraphs[0].runs[0].font
        font.name, font.size = case.typeface, Pt(case.point_size)
    assert case.state(payload(deck)) == case.expected('final')
    heading.text_frame.paragraphs[0].runs[0].font.name = 'Arial'
    assert case.state(payload(deck)) != case.expected('final')
    heading.text_frame.paragraphs[0].runs[0].font.name = 'DejaVu Sans'
    left.text_frame.paragraphs[0].runs[0].font.name = 'Courier New'
    assert case.state(payload(deck)) != case.expected('final')


@pytest.mark.parametrize('skill', ['align-captions', 'revise-table'])
@pytest.mark.parametrize('seed', [0, 1])
def test_other_office_controls_require_exact_edits(skill, seed):
    case = gap.Deck(skill, seed)
    deck = Presentation(BytesIO(case.deck()))
    shapes = deck.slides[0].shapes
    assert case.state(payload(deck)) == case.expected('initial') != case.expected('final')
    if skill == 'align-captions':
        shapes[1].text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
        assert case.state(payload(deck)) != case.expected('final')
        shapes[2].text_frame.paragraphs[0].alignment = PP_ALIGN.RIGHT
    else:
        table = shapes[1].table
        row = 1 + seed % 2
        table.cell(row, 1).text = f'14:{10+seed}'
        assert case.state(payload(deck)) != case.expected('final')
        table.cell(row, 2).text = f'D{seed+1}'
    assert case.state(payload(deck)) == case.expected('final')
    shapes[0].text = 'Changed title'
    assert case.state(payload(deck)) != case.expected('final')


def test_copy_requires_observed_editor_exit_then_reopen(tmp_path):
    case = gap.Reopen('reopen-copy', 0)
    files = {gap.check.ROOT+case.filename: case.note}
    editor = f'0x1 0 gedit.Gedit guest {case.copy} - Text Editor'
    windows = '0x2 0 org.gnome.Nautilus guest Desktop'
    cap = SimpleNamespace(folder=tmp_path, sid='sid', windows=lambda: windows,
                          r=SimpleNamespace(_guest_file=lambda sid, path: files.get(path)))
    def observe():
        state = case.observe_state(cap)
        with (tmp_path/'steps.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(state=state))+'\n')
        return state
    assert observe() == 'initial'
    files[gap.check.ROOT+case.copy] = case.note
    windows = editor
    assert observe() == 'saved'
    windows = editor.replace(case.copy, 'Untitled Document')
    assert observe() == 'other'
    windows = ''
    assert observe() == 'other'
    windows = editor
    assert observe() == 'saved'
    windows = '0x2 0 org.gnome.Nautilus guest Desktop'
    assert observe() == 'closed'
    windows = editor
    assert observe() == 'final'
    files[gap.check.ROOT+case.filename] = b'modified'
    assert observe() == 'other'


def test_dynamic_gap_uses_parent_events_and_rejects_duplicate_or_holdout(tmp_path):
    parent, follow = gap._parents(tmp_path, 'impress')
    for root in [parent, follow]:
        gap.save(root/'plan.json', {})
    def event(root, n, seed):
        name = 'attempt-'+str(n)
        gap.save(root/'recording'/name/'event.json', dict(status='accepted', folder=name,
                                                        case=dict(skill='type-pair', seed=seed)))
    event(parent, 0, 0)
    event(follow, 1, 1)
    assert gap.parent_gap(tmp_path, 'impress')[0]['type-pair'] == 1
    event(follow, 2, 0)
    with pytest.raises(ValueError, match='duplicate'):
        gap.parent_gap(tmp_path, 'impress')
    event(follow, 2, 6)
    with pytest.raises(ValueError, match='held-out'):
        gap.parent_gap(tmp_path, 'impress')


def test_variants_never_reuse_parent_ids_or_instructions():
    cases = [(gap.Reopen('reopen-copy', seed), gap.check.Case('reopen-copy', seed)) for seed in range(7)]
    cases += [(gap.Deck(skill, seed), gap.imp.Case(skill, seed)) for skill in gap.SKILLS['impress'] for seed in range(7)]
    assert len(set(c.goal for c, _ in cases)) == len(cases)
    for new, old in cases:
        assert new.key != old.key and new.goal != old.goal
        assert new.limit == old.limit and new.skill == old.skill
