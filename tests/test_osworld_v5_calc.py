"""Positive and negative saved-workbook controls; no desktop or teacher dependencies."""
from collections import Counter
from io import BytesIO
from types import SimpleNamespace

import pytest
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.formatting.rule import CellIsRule
from openpyxl.pivot.cache import CacheDefinition, CacheField, CacheSource, WorksheetSource
from openpyxl.pivot.table import DataField, Location, RowColField, TableDefinition
from openpyxl.styles import PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from scripts.osworld_v5_calc import Case, SKILLS


def state(case, book):
    stream = BytesIO()
    book.save(stream)
    runtime = SimpleNamespace(_guest_file=lambda sid, path: stream.getvalue())
    return case.observe_state(SimpleNamespace(sid='desk', r=runtime))


def add_pivot(case, book, wrong):
    ws = book.create_sheet('Summary')
    totals = Counter()
    count = case.skill == 'pivot-count'
    for name, units in book['Lots'].iter_rows(min_row=case.start+1, values_only=True):
        totals[name] += 1 if count else units
    ws.append(['Depot', 'Units'])
    for name, total in totals.items():
        ws.append([name, total])
    source = WorksheetSource(ref=case.span('A', 'B', header=True), sheet='Lots')
    pivot = TableDefinition(name='LotSummary', cacheId=1, dataCaption='Area',
                            location=Location(ref='A1:B4', firstHeaderRow=1, firstDataRow=1, firstDataCol=1),
                            rowFields=[RowColField(x=0)],
                            dataFields=[DataField(fld=1, subtotal='count' if count else 'sum')])
    pivot.cache = CacheDefinition(cacheSource=CacheSource(type='worksheet', worksheetSource=source),
                                  cacheFields=[CacheField(name='Depot'), CacheField(name='Units')])
    if wrong:
        pivot.dataFields[0].subtotal = 'min'
    ws.add_pivot(pivot)


def completed(case, *, wrong=False):
    book = case.workbook()
    ws = book.active
    end = case.start + case.n
    k = case.skill
    if k.startswith('pivot-'):
        add_pivot(case, book, wrong)
    elif k in ('line-axes', 'clustered-columns'):
        if k == 'line-axes':
            chart = LineChart()
            chart.x_axis.title = 'Month' if wrong else 'Week'
            chart.y_axis.title = 'Units'
        else:
            chart = BarChart()
            chart.type = 'col'
            chart.grouping = 'stacked' if wrong else 'clustered'
        chart.add_data(Reference(ws, min_col=2, max_col=ws.max_column, min_row=case.start, max_row=end),
                       titles_from_data=True)
        chart.set_categories(Reference(ws, min_col=1, min_row=case.start+1, max_row=end))
        ws.add_chart(chart, 'E2')
    elif k == 'whole-limits':
        rule = DataValidation(type='whole', operator='between', formula1='1', formula2=str(case.threshold),
                              errorStyle='stop', showErrorMessage=not wrong)
        rule.add(case.span('B'))
        ws.add_data_validation(rule)
    elif k == 'threshold-style':
        rule = CellIsRule(operator='greaterThanOrEqual' if wrong else 'greaterThan', formula=[str(case.threshold)],
                          fill=PatternFill('solid', fgColor='FF339966'))
        ws.conditional_formatting.add(case.span('B'), rule)
    else:
        for i in range(case.start+1, end+1):
            if k == 'rate-lookup':
                ws[f'B{i}'] = f"=VLOOKUP(A{i},'Rates'!$A$2:$B$5,2,{1 if wrong else 0})"
            elif k == 'date-offset':
                ws[f'C{i}'] = f'=A{i}+B{i}' if not wrong else 46000
            else:
                a, b = ws[f'A{i}'].value.split('|')
                ws[f'A{i}'], ws[f'B{i}'] = a.strip(), b if wrong else b.strip()
    return book


@pytest.mark.parametrize('skill', SKILLS)
@pytest.mark.parametrize('seed', [0, 1, 6])
def test_saved_workbook_and_nontrivial_negative_controls(skill, seed):
    case = Case(skill, seed)
    assert state(case, case.workbook()) == case.expected('initial')
    assert state(case, completed(case)) == case.expected('final')
    assert state(case, completed(case, wrong=True)) != case.expected('final')
    changed = completed(case)
    changed['Lots'][f'A{case.start}'] = 'Damaged'
    assert state(case, changed) != case.expected('final')


def test_correct_group_values_alone_do_not_make_a_pivot():
    case = Case('pivot-sum', 0)
    book = completed(case)
    book['Summary']._pivots.clear()
    assert state(case, book) != 'final'
    book = completed(case)
    book['Summary']['B2'] = -99
    assert state(case, book) != 'final'


def test_catalog_and_setup(tmp_path):
    assert len(SKILLS) == 9 and sum(SKILLS.values()) == 18
    assert len({Case(k, s).goal for k in SKILLS for s in range(7)}) == 63
    with pytest.raises(ValueError):
        Case('pivot-sum', 7)
    case = Case('rate-lookup', 3)
    remote = {}
    runtime = SimpleNamespace(_disable_key_autorepeat=lambda sid: None,
                              _upload=lambda sid, path, local: remote.update({path: local.read_bytes()}),
                              _guest_file=lambda sid, path: remote.get(path))
    cap = SimpleNamespace(r=runtime, sid='test', launch=lambda *args: None)
    case.setup(cap, tmp_path)
    assert case.observe_state(cap) == 'initial'
    remote.clear()
    with pytest.raises(ValueError, match='missing Calc workbook'):
        case.observe_state(cap)
