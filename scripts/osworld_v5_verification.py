"""Offline V5 verification: reopen a saved copy, repair a calculation, check slide titles."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import re
from zipfile import BadZipFile

from openpyxl import Workbook, load_workbook
from pptx import Presentation
from pptx.util import Cm, Pt

if __package__:
    from .osworld_teacher_tasks import ROOT
    from .osworld_v5_file_menu import _trace
else:
    from osworld_teacher_tasks import ROOT
    from osworld_v5_file_menu import _trace


SKILLS = dict.fromkeys(('reopen-copy', 'check-sum', 'audit-titles'), 2)
_NAMES = ('Beacon', 'Alpine', 'Calypso', 'Mariner', 'Orion', 'Ember', 'Horizon')


def _bold(shape):
    values = set()
    for paragraph in shape.text_frame.paragraphs:
        for run in paragraph.runs:
            props = (run._r.xpath('./a:rPr') + paragraph._p.xpath('./a:pPr/a:defRPr') +
                     shape._element.xpath(f'./p:txBody/a:lstStyle/a:lvl{paragraph.level+1}pPr/a:defRPr'))
            value = next((el.get('b') for el in props if el.get('b') is not None), '0')
            if run.text:
                values.add(value in ('1', 'true'))
    return values.pop() if len(values) == 1 else None


@dataclass(frozen=True)
class Case:
    skill: str
    seed: int
    recovery = False
    available = True
    limit = 32

    def __post_init__(self):
        if self.skill not in SKILLS or type(self.seed) is not int or self.seed not in range(7):
            raise ValueError('unknown verification variant')

    @property
    def key(self):
        return f'{self.skill}-{self.seed}'

    @property
    def prefix(self):
        return []

    @property
    def domain(self):
        return {'reopen-copy': 'os', 'check-sum': 'libreoffice_calc', 'audit-titles': 'libreoffice_impress'}[self.skill]

    @property
    def tag(self):
        return _NAMES[self.seed]

    @property
    def filename(self):
        return self.tag + {'reopen-copy': '-note.txt', 'check-sum': '-inventory.xlsx',
                           'audit-titles': '-brief.pptx'}[self.skill]

    @property
    def copy(self):
        return self.tag + '-verified.txt'

    @property
    def note(self):
        return f'{self.tag} roster\nTicket A{103+self.seed}\nShift {self.seed+1}\n'.encode()

    @property
    def amounts(self):
        return [13 + self.seed * 2 + i * 3 for i in range(4 + self.seed % 3)]

    @property
    def column(self):
        return 'C' if self.seed % 2 else 'B'

    @property
    def result(self):
        return f'{self.column}{len(self.amounts)+2}'

    @property
    def formula(self):
        return f'=SUM({self.column}2:{self.column}{len(self.amounts)+1})'

    @property
    def goal(self):
        if self.skill == 'reopen-copy':
            return (f'In Text Editor save a separate copy of {self.filename} as Desktop/{self.copy}. '
                    'Keep the original and all text unchanged. Close the copy and reopen it from disk in '
                    'Text Editor to verify its contents. Leave it open.')
        if self.skill == 'check-sum':
            return (f'In {self.filename}, check the Units total in {self.result}. Fix the SUM formula to cover '
                    'exactly all the lot rows. Verify the calculated total, preserve all other cells and save.')
        return (f'Inspect all three slides in {self.filename}. Make each top heading bold where necessary. '
                'Keep every caption unbolded, preserve all text and slide order, then save.')

    def workbook(self):
        book = Workbook()
        ws = book.active
        ws.title = 'Inventory'
        for col in 'ABC':
            ws.column_dimensions[col].width = 22
        extra = ['Section'] if self.seed % 2 else []
        ws.append(['Lot', *extra, 'Units'])
        for i, amount in enumerate(self.amounts):
            ws.append([f'{self.tag} {i+1}', *(['West'] if extra else []), amount])
        ws.append(['Total', *([None] if extra else []), f'=SUM({self.column}2:{self.column}{len(self.amounts)})'])
        return book

    def deck(self):
        prs = Presentation()
        for i, title in enumerate(('Morning', 'Afternoon', 'Evening')):
            slide = prs.slides.add_slide(prs.slide_layouts[6])
            for j, text in enumerate((f'{self.tag} {title}', f'Station {self.seed + i + 1}')):
                box = slide.shapes.add_textbox(Cm(2 + self.seed % 2), Cm(2 + 6*j), Cm(19), Cm(2))
                box.text = text
                font = box.text_frame.paragraphs[0].runs[0].font
                font.size = Pt(24 if j else 32)
                font.bold = not j and i == self.seed % 3
        return prs

    def setup(self, cap, folder):
        cap.r._disable_key_autorepeat(cap.sid)
        path = folder / self.filename
        if self.skill == 'reopen-copy':
            path.write_bytes(self.note)
        elif self.skill == 'check-sum':
            self.workbook().save(path)
        else:
            self.deck().save(path)
        guest = ROOT + self.filename
        cap.r._upload(cap.sid, guest, path)
        if self.skill == 'reopen-copy':
            cap.launch(['nautilus', ROOT.rstrip('/')], 'Desktop', 2)
            cap.launch(['gedit', guest], self.filename, 3)
        else:
            cap.launch(['libreoffice', guest], self.filename, 4)

    def _reopened(self, cap, data):
        if data != self.note:
            return 'other'
        copy = cap.r._guest_file(cap.sid, ROOT + self.copy)
        if copy is None:
            return 'initial'
        if copy != self.note:
            return 'other'
        windows = cap.windows().splitlines()
        active = any(self.copy in line and 'gedit' in line.lower() for line in windows)
        # A tab switch or a save alone is not a close: require all gedit windows to disappear.
        previous = [r['state'] for r in _trace(cap)]
        if not any('gedit' in line.lower() for line in windows) and 'saved' in previous:
            return 'closed'
        if active:
            return 'final' if 'closed' in previous else 'saved'
        return 'other'

    def _formula_state(self, blob):
        book = load_workbook(BytesIO(blob))
        if book.sheetnames != ['Inventory']:
            return 'other'
        def contents(ws):
            return {c.coordinate: (c.data_type, c.value) for c in ws._cells.values() if c.value is not None}
        actual, expected = contents(book.active), contents(self.workbook().active)
        if actual == expected:
            return 'initial'
        formula = actual.pop(self.result, None)
        expected.pop(self.result)
        if actual != expected or not formula or formula[0] != 'f':
            return 'other'
        if re.sub(r'[$\s]', '', formula[1]).upper() != self.formula:
            return 'other'
        cached = load_workbook(BytesIO(blob), data_only=True).active[self.result]
        return 'final' if cached.data_type == 'n' and cached.value == sum(self.amounts) else 'other'

    def _slide_state(self, blob):
        prs, original = Presentation(BytesIO(blob)), self.deck()
        if len(prs.slides) != len(original.slides):
            return 'other'
        flags = []
        for slide, ref in zip(prs.slides, original.slides, strict=True):
            if len(slide.shapes) != 2 or any(not s.has_text_frame for s in slide.shapes):
                return 'other'
            heading, caption = sorted(slide.shapes, key=lambda s: s.top)
            if [heading.text, caption.text] != [s.text for s in ref.shapes] or _bold(caption) is not False:
                return 'other'
            flags.append(_bold(heading))
        if flags == [i == self.seed % 3 for i in range(3)]:
            return 'initial'
        return 'final' if all(flags) else 'other'

    def observe_state(self, cap):
        blob = cap.r._guest_file(cap.sid, ROOT + self.filename)
        if not blob:
            return 'other'
        if self.skill == 'reopen-copy':
            return self._reopened(cap, blob)
        try:
            return self._formula_state(blob) if self.skill == 'check-sum' else self._slide_state(blob)
        except (BadZipFile, OSError, KeyError, ValueError):
            return 'other'

    def expected(self, stage):
        if stage not in ('initial', 'final'):
            raise ValueError('unknown verification stage')
        return stage
