"""Original V5 Calc exercises. Judge the saved workbook, not clicks or window titles."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime
from io import BytesIO
import re

from openpyxl import Workbook, load_workbook
from openpyxl.chart import BarChart, LineChart
from openpyxl.styles.numbers import is_date_format
from openpyxl.utils import range_boundaries
from openpyxl.utils.datetime import to_excel

if __package__:
    from .osworld_teacher_tasks import ROOT
else:
    from osworld_teacher_tasks import ROOT


SKILLS = dict.fromkeys((
    'pivot-count', 'pivot-sum', 'line-axes', 'clustered-columns', 'rate-lookup',
    'threshold-style', 'whole-limits', 'date-offset', 'split-clean',
), 2)
TEAMS = ('Elm', 'Larch', 'Oak', 'Pine', 'Yew', 'Ash', 'Juniper')


def _ref(value):
    return str(value).replace('$', '').replace("'", '').upper()


def _title(axis):
    title = axis.title
    if not title or not title.tx or not title.tx.rich:
        return ''
    return ''.join(run.t for p in title.tx.rich.p for run in p.r)


def _series_ref(source):
    if source:
        ref = source.numRef or getattr(source, 'strRef', None)
        if ref:
            return _ref(ref.f)
    return None


def _value(value):
    if isinstance(value, date):
        return to_excel(value)
    return value


def _contents(book):
    return {ws.title: {c.coordinate: _value(c.value) for c in ws._cells.values() if c.value is not None}
            for ws in book}


def _range_is(sqref, expected):
    return len(sqref.ranges) == 1 and _ref(sqref) == expected


@dataclass(frozen=True)
class Case:
    skill: str
    seed: int
    domain = 'libreoffice_calc'
    recovery = False
    available = True
    limit = 32

    def __post_init__(self):
        if self.skill not in SKILLS or type(self.seed) is not int or self.seed not in range(7):
            raise ValueError('unknown Calc variant')

    @property
    def prefix(self):
        return []

    @property
    def key(self):
        return f'{self.skill}-{self.seed}'

    @property
    def filename(self):
        return f'{TEAMS[self.seed]}-{self.skill}.xlsx'

    @property
    def start(self):
        return 1 + self.seed % 2

    @property
    def n(self):
        return 4 + self.seed % 3

    def span(self, first, last=None, *, header=False):
        return f'{first}{self.start + (not header)}:{last or first}{self.start + self.n}'

    @property
    def goal(self):
        table = self.span('A', 'B', header=True)
        units = self.span('B')
        report = self.span('A', 'C', header=True)
        if self.skill.startswith('pivot-'):
            metric = 'Count' if self.skill == 'pivot-count' else 'Sum'
            work = (f'Create a real pivot table from {table} on a new sheet, using Depot as the only row '
                    f'field and {metric} of Units as the only data field. Include all records.')
        else:
            work = {
                'line-axes': (f'Create one normal line chart on the same sheet from {table}, Week as categories '
                              'and Units as values. Title the horizontal axis Week and the vertical axis Units.'),
                'clustered-columns': (f'On this sheet make a single clustered vertical column chart from {report}. '
                                      'Use Week as the categories; Pack and Ship are the two side-by-side series.'),
                'rate-lookup': (f'Fill {units} with exact-match VLOOKUP formulas using the code in column A '
                                'and the Rates sheet range A2:B5. Return the second column.'),
                'threshold-style': (f'Add a conditional formatting rule to {units}: cell value strictly greater '
                                    f'than {self.threshold} gets a colored background. No manual highlighting.'),
                'whole-limits': (f'Use Data Validity on {units} to allow whole numbers between 1 and '
                                 f'{self.threshold} inclusive. Enable the Stop error alert.'),
                'date-offset': (f'Fill {self.span("C")} with formulas adding the date in column A and the '
                                'number of days in column B of each row. Keep the results formatted as dates.'),
                'split-clean': (f'Split {self.span("A")} at the | delimiter into columns A and B in place. '
                                'Trim surrounding spaces, preserving case and order.'),
            }[self.skill]
        return f'In {self.filename}, on the Lots sheet: {work} Leave other cell contents unchanged and save.'

    @property
    def threshold(self):
        return 18 + self.seed

    def workbook(self):
        book = Workbook()
        sheet = book.active
        sheet.title = 'Lots'
        for letter in 'ABC':
            sheet.column_dimensions[letter].width = 24
        if self.start == 2:
            sheet.append([TEAMS[self.seed] + ' replenishment'])
        k = self.skill
        names = ['Hill', 'Dock', 'Hill', 'Yard', 'Dock', 'Hill']
        codes = ['AX', 'CR', 'ET', 'GB']
        if k == 'rate-lookup':
            rates = book.create_sheet('Rates')
            rates.append(['Code', 'Rate'])
            for j, code in enumerate(codes):
                rates.append([code, 12 + self.seed + j * 7])
            sheet.append(['Code', 'Rate'])
        elif k == 'split-clean':
            sheet.append(['Station', 'Shift'])
        elif k == 'date-offset':
            sheet.append(['Start', 'Days', 'Due'])
        elif k == 'clustered-columns':
            sheet.append(['Week', 'Pack', 'Ship'])
        else:
            sheet.append(['Week' if k == 'line-axes' else 'Depot', 'Units'])
        for i in range(self.n):
            amount = 9 + (i * 7 + self.seed) % 19
            week = 'W' + str(i + 1)
            if k == 'rate-lookup':
                sheet.append([codes[(i * 3 + self.seed + 1) % 4]])
            elif k == 'date-offset':
                sheet.append([datetime(2026, self.seed + 1, 20 + i), 4 + 2 * i])
                sheet[f'C{sheet.max_row}'].number_format = 'yyyy-mm-dd'
            elif k == 'split-clean':
                sheet.append([names[i] + ' | ' + ('Early' if (i + self.seed) % 2 else 'Late')])
            elif k == 'clustered-columns':
                sheet.append([week, amount, 33 - amount])
            elif k == 'line-axes':
                sheet.append([week, amount])
            else:
                sheet.append([names[i], min(amount, self.threshold) if k == 'whole-limits' else amount])
        return book

    def setup(self, cap, folder):
        cap.r._disable_key_autorepeat(cap.sid)
        path = folder / self.filename
        self.workbook().save(path)
        cap.r._upload(cap.sid, ROOT + self.filename, path)
        cap.launch(['libreoffice', ROOT + self.filename], self.filename, 4)

    def _pivot(self, book):
        if len(book.worksheets) != 2 or len(book.sheetnames) != 2:
            return False
        dest = next(ws for ws in book if ws.title != 'Lots')
        if len(dest._pivots) != 1 or book['Lots']._pivots:
            return False
        pivot = dest._pivots[0]
        source = pivot.cache.cacheSource.worksheetSource
        if (not source or source.sheet != 'Lots' or _ref(source.ref) != self.span('A', 'B', header=True)
                or [field.x for field in pivot.rowFields] != [0] or pivot.pageFields
                or any(field.x != -2 for field in pivot.colFields) or len(pivot.dataFields) != 1):
            return False
        field = pivot.dataFields[0]
        func = 'count' if self.skill == 'pivot-count' else 'sum'
        if field.fld != 1 or field.subtotal != func or field.showDataAs != 'normal':
            return False
        # A definition alone could be empty, filtered or stale. Verify all displayed groups, too.
        totals = Counter()
        for name, value in book['Lots'].iter_rows(min_row=self.start + 1, max_row=self.start + self.n,
                                                  max_col=2, values_only=True):
            totals[name] += 1 if func == 'count' else value
        x, y, right, bottom = range_boundaries(pivot.location.ref)
        if right != x + 1 or not 3 <= bottom - y + 1 <= self.n + 6:
            return False
        actual = [(dest.cell(r, x).value, dest.cell(r, x + 1).value) for r in range(y, bottom + 1)
                  if dest.cell(r, x).value in totals]
        return len(actual) == len(totals) and dict(actual) == dict(totals)

    def _chart(self, sheet):
        if len(sheet._charts) != 1:
            return False
        chart = sheet._charts[0]
        if self.skill == 'line-axes':
            if (not isinstance(chart, LineChart) or chart.grouping != 'standard'
                    or _title(chart.x_axis) != 'Week' or _title(chart.y_axis) != 'Units'):
                return False
            columns = 'B'
        else:
            if not isinstance(chart, BarChart) or chart.type != 'col' or chart.grouping != 'clustered':
                return False
            columns = 'BC'
        return (len(chart.series) == len(columns) and len(chart._charts) == 1
                and all(_series_ref(series.val) == 'LOTS!' + self.span(letter)
                        and _series_ref(series.cat) == 'LOTS!' + self.span('A')
                        for series, letter in zip(chart.series, columns)))

    def _rules(self, sheet):
        if self.skill == 'whole-limits':
            rules = sheet.data_validations.dataValidation if sheet.data_validations else []
            if len(rules) != 1:
                return False
            rule = rules[0]
            return (_range_is(rule.sqref, self.span('B')) and rule.type == 'whole'
                    and rule.operator in (None, 'between') and rule.formula1 == '1'
                    and rule.formula2 == str(self.threshold) and rule.showErrorMessage
                    and rule.errorStyle in (None, 'stop'))
        entries = list(sheet.conditional_formatting)
        if len(entries) != 1 or not _range_is(entries[0].sqref, self.span('B')) or len(entries[0].rules) != 1:
            return False
        rule = entries[0].rules[0]
        if (rule.type != 'cellIs' or rule.operator != 'greaterThan' or rule.formula != [str(self.threshold)]
                or not rule.dxf or not rule.dxf.fill):
            return False
        fill = rule.dxf.fill
        return any(c.type == 'rgb' and c.rgb[-6:] not in ('000000', 'FFFFFF') or c.type == 'theme'
                   and c.theme >= 4 or c.type == 'indexed' and 2 <= c.indexed < 64
                   for c in (fill.fgColor, fill.bgColor))

    def _edits(self, sheet, expected):
        # Match the formula rather than trusting cached results. A static answer is not a fill.
        for i in range(self.start + 1, self.start + self.n + 1):
            if self.skill == 'split-clean':
                a, b = expected[f'A{i}'].split('|')
                expected[f'A{i}'], expected[f'B{i}'] = a.strip(), b.strip()
                continue
            field = ('B' if self.skill == 'rate-lookup' else 'C') + str(i)
            cell = sheet[field]
            if cell.data_type != 'f':
                return False
            formula = _ref(cell.value).replace(' ', '')
            if self.skill == 'rate-lookup':
                if not re.fullmatch(rf'=VLOOKUP\(A{i},RATES!A2:B5,2,(?:0|FALSE(?:\(\))?)\)', formula):
                    return False
            elif not is_date_format(cell.number_format) or formula not in (f'=A{i}+B{i}', f'=B{i}+A{i}', f'=SUM(A{i}:B{i})'):
                return False
            expected[field] = cell.value
        return True

    def matches(self, book, final):
        if 'Lots' not in book.sheetnames:
            return False
        expected = _contents(self.workbook())
        actual = _contents(book)
        sheet = book['Lots']
        if not final:
            return (actual == expected and not sheet._charts and not sheet._pivots
                    and not sheet.conditional_formatting and not sheet.data_validations)
        if self.skill.startswith('pivot-'):
            return actual['Lots'] == expected['Lots'] and self._pivot(book)
        if self.skill in ('date-offset', 'split-clean', 'rate-lookup'):
            return self._edits(sheet, expected['Lots']) and actual == expected
        if actual != expected:
            return False
        if self.skill in ('threshold-style', 'whole-limits'):
            return self._rules(sheet)
        return self._chart(sheet)

    def observe_state(self, cap):
        blob = cap.r._guest_file(cap.sid, ROOT + self.filename)
        if not blob:
            raise ValueError('missing Calc workbook')
        book = load_workbook(BytesIO(blob))
        if self.matches(book, False):
            return 'initial'
        return 'final' if self.matches(book, True) else 'other'

    def expected(self, stage):
        if stage not in ('initial', 'final'):
            raise ValueError('unknown workbook stage')
        return stage
