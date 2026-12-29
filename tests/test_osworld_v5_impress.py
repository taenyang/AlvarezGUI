"""CPU-only checks against PPTX bytes; no VM, gateway or benchmark fixtures."""
import io
import json
from types import SimpleNamespace

import pytest
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Cm, Pt

from scripts import osworld_v5_impress as imp


def save(prs):
    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


def example(case, *, wrong=False):
    prs = Presentation(io.BytesIO(case.deck()))
    shapes = prs.slides[0].shapes
    if case.skill == 'type-pair':
        for i in (1, 2):
            run = shapes[i].text_frame.paragraphs[0].runs[0]
            run.font.name = case.typeface
            if not (wrong and i == 2):
                run.font.size = Pt(case.point_size)
    elif case.skill == 'accent-word':
        p = shapes[1].text_frame.paragraphs[0]
        p.clear()
        for text, bold in [('Status: ', wrong), (case.accent[:2], True), (case.accent[2:], True),
                           (' for inspection', False)]:
            run = p.add_run()
            run.text, run.font.bold = text, bold
            run.font.color.rgb = RGBColor.from_string('FF0000' if bold else '183455')
    elif case.skill == 'slide-fill':
        for i, slide in enumerate(prs.slides, 1):
            if (i in case.pages) != (wrong and i == 2):
                slide.background.fill.fore_color.rgb = RGBColor.from_string(case.background)
    elif case.skill == 'photo-layout':
        image = shapes[1]
        image.width = Cm(8 + case.seed % 3)
        image.height = image.width // 2
        image.left = (prs.slide_width - image.width) // 2 + Cm(.01)
        if wrong:
            image.crop_top = .1
    elif case.skill == 'align-captions':
        shapes[1].text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
        shapes[2].text_frame.paragraphs[0].alignment = PP_ALIGN.LEFT if wrong else PP_ALIGN.RIGHT
    elif case.skill == 'revise-table':
        row = shapes[1].table.rows[1 + case.seed % 2]
        row.cells[1].text = f'14:{10 + case.seed}'
        row.cells[2].text = f'D{case.seed + 1}'
        if wrong:
            shapes[1].table.cell(0, 1).text = 'Departure'
    return prs


def test_catalog_and_holdout():
    assert list(imp.SKILLS.values()) == [3, 3, 3, 2, 2, 2]
    cases = [imp.Case(skill, i) for skill in imp.SKILLS for i in range(7)]
    assert len({c.key for c in cases}) == len({c.goal for c in cases}) == 42
    assert all(c.domain == 'libreoffice_impress' and not c.prefix and not c.recovery and c.available
               and c.limit <= 32 for c in cases)
    for bad in (-1, 7, False, '0'):
        with pytest.raises(ValueError):
            imp.Case('type-pair', bad)
    with pytest.raises(ValueError):
        imp.Case('other', 0)


@pytest.mark.parametrize('skill', imp.SKILLS)
@pytest.mark.parametrize('seed', range(7))
def test_pptx_roundtrip_and_partial_work(skill, seed):
    case = imp.Case(skill, seed)
    before = case.expected('initial')
    after = case.expected('final')
    assert before != after and json.loads(json.dumps(after)) == after
    assert case.state(case.deck()) == before
    prs = example(case)
    assert case.state(save(prs)) == after
    assert case.state(save(example(case, wrong=True))) != after
    prs.slides[0].shapes[0].text = 'Changed title'
    assert case.state(save(prs)) != after


def test_setup_and_observation_require_saved_bytes(tmp_path):
    files = {}
    calls = []
    case = imp.Case('revise-table', 3)
    runtime = SimpleNamespace(_disable_key_autorepeat=lambda sid: None,
                              _upload=lambda sid, dst, path: files.update({dst: path.read_bytes()}),
                              _guest_file=lambda sid, dst: files.get(dst))
    cap = SimpleNamespace(sid='snap', r=runtime, launch=lambda args, title, delay: calls.append((args, title)))
    with pytest.raises(imp.Unavailable):
        case.observe_state(cap)
    case.setup(cap, tmp_path)
    assert calls == [(['libreoffice', imp.ROOT + case.filename], case.filename)]
    assert case.observe_state(cap) == case.expected('initial')
    files[imp.ROOT + case.filename] = save(example(case))
    assert case.observe_state(cap) == case.expected('final')
