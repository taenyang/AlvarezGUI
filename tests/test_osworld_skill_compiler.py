from dataclasses import asdict
from io import BytesIO
from itertools import combinations
import json
from unittest.mock import Mock

from openpyxl import load_workbook
from pptx import Presentation
import pytest

from scripts.osworld_skill_compiler import Case, OPS, CALC, IMPRESS, HOLDOUT, self_check


@pytest.mark.parametrize('domain,ops', [(d, pair) for d, ops in OPS.items() for pair in combinations(ops, 2)])
def test_compiled_positive_and_missing_operation_controls(domain, ops):
    case = Case(domain, ops, 1)
    assert case == Case(**json.loads(json.dumps(asdict(case)))) == Case(domain, ops[::-1], 1)
    assert case.available and not case.recovery and not case.prefix and case.limit <= 32
    assert json.loads(json.dumps(case.expected('final'))) == case.expected('final')
    self_check(case)
    assert case.state(b'bad file') is None


@pytest.mark.parametrize('domain', OPS)
def test_frozen_seed_identity_and_disk_grading(domain, tmp_path):
    cases = [Case(domain, OPS[domain][:2], seed) for seed in range(HOLDOUT+1)]
    assert len({c.key for c in cases}) == len({c.goal for c in cases}) == 7
    assert len({c.fixture() for c in cases}) == 7
    case = cases[-1]
    cap = Mock(sid='stub')
    case.setup(cap, tmp_path)
    path = tmp_path / case.filename
    guest = '/home/user/Desktop/' + case.filename
    cap.r._upload.assert_called_once_with('stub', guest, path)
    cap.launch.assert_called_once_with(['libreoffice', guest], case.filename, 4)
    assert path.read_bytes() == case.fixture()
    cap.r._guest_file.side_effect = [path.read_bytes(), case.fixture(case.operations), None]
    assert case.observe_state(cap) == case.expected('initial')
    assert case.observe_state(cap) == case.expected('final')
    with pytest.raises(ValueError, match='missing'):
        case.observe_state(cap)


@pytest.mark.parametrize('spec', [
    (CALC, ('sum-units', 'sum-units'), 0), (CALC, ('sum-units',), 0),
    (CALC, ('sum-units', 'center-title'), 0), (IMPRESS, ('center-title', '../etc'), 0),
    ('unknown', ('sum-units', 'average-cost'), 0), (CALC, OPS[CALC], 3),
    (CALC, OPS[CALC][:2], True), (CALC, OPS[CALC][:2], 7), (IMPRESS, OPS[IMPRESS][:2], -1),
    (CALC, ['sum-units', {'formula': '=1'}], 0), (CALC, ['sum-units', '=1'], 0),
])
def test_reject_arbitrary_or_invalid_specs(spec):
    with pytest.raises(ValueError):
        Case(*spec)


def save(doc):
    data = BytesIO()
    doc.save(data)
    return data.getvalue()


def test_formula_not_static_or_wrong_range_and_preserve_sources():
    case = Case(CALC, ('sum-units', 'average-cost'), 0)
    doc = load_workbook(BytesIO(case.fixture(case.operations)))
    doc.active['B6'] = '=sum($B$2:$B$5)'
    assert case.state(save(doc)) == case.expected('final')
    doc.active['B6'] = sum(doc.active[f'B{i}'].value for i in range(2, 6))
    assert case.state(save(doc)) != case.expected('final')
    doc.active['B6'] = '=SUM(B2:B4)'
    assert case.state(save(doc)) != case.expected('final')
    doc.active['B6'] = '=SUM(B2:B5)'
    doc.active['A2'] = 'changed'
    assert case.state(save(doc)) != case.expected('final')


def test_partial_bold_and_unrelated_style_fail():
    case = Case(IMPRESS, ('bold-caption', 'center-title'), 0)
    doc = Presentation(BytesIO(case.fixture(case.operations)))
    paragraph = doc.slides[0].shapes[1].text_frame.paragraphs[0]
    paragraph.runs[0].text = 'Batch '
    part = paragraph.add_run()
    part.text, part.font.bold = '21', True
    assert case.state(save(doc)) == case.expected('final')
    part.font.bold = False
    assert case.state(save(doc)) != case.expected('final')
    part.font.bold = True
    doc.slides[0].shapes[2].text_frame.paragraphs[0].runs[0].font.italic = True
    assert case.state(save(doc)) != case.expected('final')
