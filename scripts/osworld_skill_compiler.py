"""Bounded two-operation skill compiler. Input contains IDs and a seed, never executable text."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import re
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile, ZipInfo

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font
from pptx import Presentation
from pptx.enum.text import MSO_AUTO_SIZE, PP_ALIGN
from pptx.util import Cm, Pt

if __package__:
    from .osworld_teacher_tasks import ROOT
else:
    from osworld_teacher_tasks import ROOT

CALC = 'libreoffice_calc'
IMPRESS = 'libreoffice_impress'
OPS = {
    CALC: ('sum-units', 'average-cost', 'bold-headers', 'rename-sheet', 'update-status'),
    IMPRESS: ('center-title', 'bold-caption', 'italic-owner', 'right-footer', 'replace-status'),
}
HOLDOUT = 6
_NAMES = ('Dune', 'Delta', 'Lagoon', 'Canyon', 'Glade', 'Meadow', 'Tundra')


def _serialize(doc):
    """Remove varying archive timestamps and Office core-property modification times."""
    original, stable = BytesIO(), BytesIO()
    doc.save(original)
    with ZipFile(original) as source, ZipFile(stable, 'w') as out:
        for name in sorted(source.namelist()):
            data = source.read(name)
            if name == 'docProps/core.xml':
                data = re.sub(rb'(<dcterms:(?:created|modified)\b[^>]*>)[^<]+',
                              rb'\g<1>2020-01-01T00:00:00Z', data)
            out.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    return stable.getvalue()


def _calc_state(data):
    book = load_workbook(BytesIO(data), data_only=False)
    if len(book.sheetnames) != 1:
        return None
    tab = book.active
    if tab.merged_cells.ranges or tab._charts or tab._images or tab.sheet_state != 'visible':
        return None
    cells = {}
    # Ignore blank style-only cells and office-specific font substitutions.
    for cell in tab._cells.values():
        value = cell.value
        if value is None:
            continue
        if cell.data_type == 'f':
            if not isinstance(value, str):
                return None
            value = re.sub(r'[\s$]', '', value.upper())
        elif cell.data_type not in ('n', 's'):
            return None
        cells[cell.coordinate] = [value, bool(cell.font.bold)]
    return {'sheet': tab.title, 'cells': cells}


def _impress_state(data):
    deck = Presentation(BytesIO(data))
    if len(deck.slides) != 1:
        return None
    boxes = []
    for shape in deck.slides[0].shapes:
        if not shape.has_text_frame or len(shape.text_frame.paragraphs) != 1:
            return None
        para, = shape.text_frame.paragraphs
        defaults = para._p.xpath('./a:pPr/a:defRPr') + shape._element.xpath(
            f'./p:txBody/a:lstStyle/a:lvl{para.level + 1}pPr/a:defRPr')
        styles = set()
        for run in para.runs:
            if run.text:
                props = run._r.xpath('./a:rPr') + defaults
                styles.add(tuple(next((el.get(attr) for el in props if el.get(attr) is not None), '0')
                                 in ('1', 'true') for attr in ('b', 'i')))
        # Split runs with the same style are equivalent; partial formatting is not.
        if len(styles) != 1 or not shape.text:
            return None
        bold, italic = styles.pop()
        boxes.append([shape.text, (para.alignment or PP_ALIGN.LEFT).name, bold, italic])
    return {'boxes': sorted(boxes)}


@dataclass(frozen=True)
class Case:
    domain: str
    operations: tuple[str, ...]
    seed: int
    limit = 32
    available = True
    recovery = False

    def __post_init__(self):
        if type(self.domain) is not str or self.domain not in OPS:
            raise ValueError('unknown application domain')
        if type(self.seed) is not int or not 0 <= self.seed <= HOLDOUT:
            raise ValueError('unknown variant')
        if (type(self.operations) not in (tuple, list) or len(self.operations) != 2
                or any(type(op) is not str or op not in OPS[self.domain] for op in self.operations)
                or self.operations[0] == self.operations[1]):
            raise ValueError('expected two distinct allowed operations in the same domain')
        # JSON arrays round-trip to immutable tuples; swapping the IDs does not create a new skill.
        object.__setattr__(self, 'operations', tuple(op for op in OPS[self.domain] if op in self.operations))

    @property
    def prefix(self):
        return []

    @property
    def skill(self):
        return 'compose-' + self.domain.removeprefix('libreoffice_') + '-' + '-'.join(self.operations)

    @property
    def key(self):
        return f'{self.skill}-{self.seed}'

    @property
    def filename(self):
        return _NAMES[self.seed] + ('-dispatch.xlsx' if self.domain == CALC else '-dispatch.pptx')

    @property
    def _header(self):
        return 1 + self.seed % 2

    @property
    def _end(self):
        return self._header + 4 + self.seed % 3

    @property
    def goal(self):
        tag = _NAMES[self.seed]
        if self.domain == CALC:
            h, end = self._header, self._end
            instructions = {
                'sum-units': f'put a SUM formula for B{h+1}:B{end} in B{end+1}',
                'average-cost': f'put an AVERAGE formula for C{h+1}:C{end} in C{end+1}',
                'bold-headers': f'make A{h}:C{h} bold',
                'rename-sheet': f'rename the Dispatch sheet to {tag} Log',
                'update-status': f'replace Pending in B{end+2} with Cleared',
            }
            preserve = 'Keep all other cell contents, bold settings and sheet names unchanged.'
        else:
            instructions = {
                'center-title': f'center the paragraph {tag} Dispatch in its text box',
                'bold-caption': f'bold the entire caption Batch {21+self.seed}',
                'italic-owner': f'italicize the entire line Team {tag}',
                'right-footer': f'right-align the paragraph Day {3+self.seed} in its text box',
                'replace-status': 'replace Status: Pending with Status: Cleared',
            }
            preserve = 'Keep all other slide text, paragraph alignment, bold and italic settings unchanged.'
        todo = ' and '.join(instructions[op] for op in self.operations)
        return f'In {self.filename}, {todo}. {preserve} Save the file.'

    def _calc(self, done):
        tag, h, end = _NAMES[self.seed], self._header, self._end
        cells = {f'A{h}': 'Route', f'B{h}': 'Units', f'C{h}': 'Cost', f'A{end+1}': 'Summary',
                 f'A{end+2}': 'Status', f'B{end+2}': 'Cleared' if 'update-status' in done else 'Pending'}
        if h == 2:
            cells['A1'] = tag + ' office'
        for i in range(h+1, end+1):
            cells.update({f'A{i}': f'{tag} {i-h}', f'B{i}': 10+i+self.seed, f'C{i}': 40+3*i-self.seed})
        if 'sum-units' in done:
            cells[f'B{end+1}'] = f'=SUM(B{h+1}:B{end})'
        if 'average-cost' in done:
            cells[f'C{end+1}'] = f'=AVERAGE(C{h+1}:C{end})'
        return dict(sheet=tag + ' Log' if 'rename-sheet' in done else 'Dispatch',
                    cells={k: [v, 'bold-headers' in done and k[1:] == str(h)] for k, v in cells.items()})

    def _boxes(self, done):
        tag = _NAMES[self.seed]
        boxes = [[tag+' Dispatch', 'CENTER' if 'center-title' in done else 'LEFT', False, False],
                 [f'Batch {21+self.seed}', 'LEFT', 'bold-caption' in done, False],
                 ['Team '+tag, 'LEFT', False, 'italic-owner' in done],
                 ['Status: Cleared' if 'replace-status' in done else 'Status: Pending', 'LEFT', False, False],
                 [f'Day {3+self.seed}', 'RIGHT' if 'right-footer' in done else 'LEFT', False, False]]
        if self.seed % 2:
            boxes[1], boxes[2] = boxes[2], boxes[1]
        return boxes

    def expected(self, stage):
        if stage not in ('initial', 'final'):
            raise ValueError('unknown stage')
        done = () if stage == 'initial' else self.operations
        return self._calc(done) if self.domain == CALC else {'boxes': sorted(self._boxes(done))}

    def fixture(self, done=()):
        """Only setup calls this for the guest, always with an empty operation set."""
        if not set(done) <= set(self.operations):
            raise ValueError('unexpected operation')
        if self.domain == CALC:
            doc = Workbook()
            spec = self._calc(done)
            doc.active.title = spec['sheet']
            for col in 'ABC':
                doc.active.column_dimensions[col].width = 22 + self.seed % 3
            for addr, (value, bold) in spec['cells'].items():
                doc.active[addr] = value
                doc.active[addr].font = Font(name='Liberation Sans', size=12, bold=bold)
        else:
            doc = Presentation()
            doc.slide_width, doc.slide_height = Cm(28), Cm(17)
            slide = doc.slides.add_slide(doc.slide_layouts[6])
            for i, (text, align, bold, italic) in enumerate(self._boxes(done)):
                shape = slide.shapes.add_textbox(Cm(2 + self.seed % 3), Cm(1 + 3*i), Cm(21), Cm(2))
                shape.text_frame.auto_size = MSO_AUTO_SIZE.NONE
                shape.text = text
                para = shape.text_frame.paragraphs[0]
                para.alignment = getattr(PP_ALIGN, align)
                font = para.runs[0].font
                font.name, font.size = 'Liberation Sans', Pt(28 if i == 0 else 22)
                font.bold, font.italic = bold, italic
        return _serialize(doc)

    def setup(self, cap, folder):
        cap.r._disable_key_autorepeat(cap.sid)
        path = folder / self.filename
        path.write_bytes(self.fixture())
        guest = ROOT + self.filename
        cap.r._upload(cap.sid, guest, path)
        cap.launch(['libreoffice', guest], self.filename, 4)

    def state(self, data):
        try:
            return _calc_state(data) if self.domain == CALC else _impress_state(data)
        except (BadZipFile, KeyError, ValueError, OSError):
            return None

    def observe_state(self, cap):
        data = cap.r._guest_file(cap.sid, ROOT + self.filename)
        if not data:
            raise ValueError('missing generated fixture')
        return self.state(data)


def self_check(case):
    """Exercise the same binary grader used on disk, with positive and one-missing controls."""
    initial, final = case.expected('initial'), case.expected('final')
    if initial == final or case.state(case.fixture()) != initial:
        raise ValueError('invalid or already solved initial state')
    if case.state(case.fixture(case.operations)) != final:
        raise ValueError('positive control failed')
    for omitted in case.operations:
        partial = tuple(op for op in case.operations if op != omitted)
        state = case.state(case.fixture(partial))
        if state is None or state == initial or state == final:
            raise ValueError('omitted operation not discriminated: ' + omitted)
