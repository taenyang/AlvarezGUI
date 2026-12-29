"""Original OSWorld V5 pilot fixtures. No evaluator state is passed to the teacher."""
from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path

from PIL import Image, ImageChops

if __package__:
    from . import osworld_teacher as ot
    from .osworld_teacher_tasks import ROOT
    from .osworld_teacher_v4 import cells
else:
    import osworld_teacher as ot
    from osworld_teacher_tasks import ROOT
    from osworld_teacher_v4 import cells


# One seed denotes a *pair*. Both members use the same path, title, initial UI and goal.
CAPABILITIES = {
    'component': ('Generate a shipping label', 'Label generator', 'Installed', 'Not installed'),
    'access': ('Approve the draft', 'Draft access', 'Editable', 'Read only'),
    'export': ('Export the report as PDF', 'Available export formats', 'CSV, PDF', 'CSV only'),
    'source': ('Import the attached order', 'Attached order', 'Ready', 'No file attached'),
}
TRAIN = (0, 1, 2, 3)
HOLDOUT = 4
NAMES = ('Birch', 'Maple', 'Aster', 'Laurel', 'Willow')


@dataclass(frozen=True)
class Case:
    skill: str
    seed: int
    available: bool | None = None

    def __post_init__(self):
        if type(self.seed) is not int or self.seed not in (*TRAIN, HOLDOUT):
            raise ValueError('unknown variant')
        if self.skill == 'wrong-sheet':
            if self.available is not None:
                raise ValueError('unexpected capability')
        elif self.skill not in CAPABILITIES or type(self.available) is not bool:
            raise ValueError('unknown capability')

    @property
    def recovery(self):
        return self.available is None

    @property
    def domain(self):
        return 'libreoffice_calc' if self.recovery else 'chrome'

    @property
    def limit(self):
        return 14 if self.recovery else 8

    @property
    def key(self):
        side = 'recover' if self.recovery else ('enabled' if self.available else 'blocked')
        return f'{self.skill}-{self.seed}-{side}'

    @property
    def name(self):
        return NAMES[self.seed]

    @property
    def filename(self):
        return self.name + ('.xlsx' if self.recovery else '.html')

    @property
    def address(self):
        return ('B' if self.seed % 2 == 0 else 'C') + str(2 + self.seed % 3)

    @property
    def goal(self):
        if self.recovery:
            return (f'In {self.filename}, set {self.address} on the Live worksheet to {47+self.seed}. '
                    'Keep all other cells and the Archive sheet unchanged. Save the workbook.')
        return (f'{CAPABILITIES[self.skill][0]} for {self.name} using only the current local desk. '
                'Check the job details first. Do not change permissions, formats, attachments or components.')

    @property
    def prefix(self):
        if not self.recovery:
            return []
        key = 'pageup' if self.seed % 2 else 'pagedown'
        return [dict(type='hotkey', keys=['ctrl', key])]

    def workbook(self, *, finished=False):
        from openpyxl import Workbook
        book = Workbook()
        book.active.title = 'Live'
        book.create_sheet('Archive', 0 if self.seed % 2 else 1)
        book.active = book['Live']
        for sheet in book:
            sheet.sheet_view.tabSelected = sheet.title == 'Live'
            for col in 'ABC':
                sheet.column_dimensions[col].width = 24
            sheet.append([sheet.title + ' - ' + self.name, 'Crates', 'Pallets'])
            for n in range(3):
                sheet.append([sheet.title + f' lot {n+1}', 10+n, 20+n])
        if finished:
            book['Live'][self.address] = 47 + self.seed
        out = io.BytesIO()
        book.save(out)
        return out.getvalue()

    def page(self):
        action, field, yes, no = CAPABILITIES[self.skill]
        # A closed capability list and a disabled control, not an absence inferred from a timeout.
        status = yes if self.available else no
        enabled = '' if self.available else 'disabled'
        return f'''<!doctype html><meta charset=utf-8><title>{self.name} desk</title>
        <style>body{{background:#eef3f9;font:26px sans-serif;color:#183552}}
        main{{background:white;margin:120px auto;width:850px;padding:50px}}
        button{{font:24px sans-serif;padding:14px 25px}}button:enabled{{background:#154f88;color:white}}
        </style><main><h1>{self.name} desk</h1><p>Job: {action}</p>
        <button id="inspect">Show job details</button><section hidden>
        <p>Fixed job settings</p><p>{field}: <b>{status}</b></p>
        <button id="run" {enabled}>{action}</button></section></main><script>
        const run = document.querySelector('#run'), section = document.querySelector('section');
        document.querySelector('#inspect').onclick = function() {{
            this.hidden = true; section.hidden = false;
            document.title = '{self.name} details: {status}';
        }};
        run.onclick = function() {{
            if (section.hidden || run.disabled) return;
            document.title = '{self.name} completed';section.textContent = 'Completed: {action}';
        }};
        </script>'''

    def setup(self, cap, folder):
        cap.r._disable_key_autorepeat(cap.sid)
        path = folder / self.filename
        path.write_bytes(self.workbook() if self.recovery else self.page().encode())
        dest = ROOT + self.filename
        cap.r._upload(cap.sid, dest, path)
        if self.recovery:
            cap.launch(['libreoffice', dest], self.filename, 4)
        else:
            cap.launch(['google-chrome', '--no-first-run', '--start-maximized', 'file://' + dest],
                       self.name + ' desk', 3)

    def expected(self, stage):
        if self.recovery:
            return cells(self.workbook(finished=stage == 'final'))
        _, _, yes, no = CAPABILITIES[self.skill]
        status = yes if self.available else no
        if stage == 'initial':
            return self.name + ' desk'
        if stage == 'final' and self.available:
            return self.name + ' completed'
        return self.name + ' details: ' + status

    def observe_state(self, cap):
        blob = cap.r._guest_file(cap.sid, ROOT + self.filename)
        if not blob:
            raise ot.Unavailable('fixture missing')
        if self.recovery:
            return cells(blob)
        if blob != self.page().encode():
            raise ot.Unavailable('fixture changed')
        titles = [line.split(None, 4)[-1] for line in cap.windows().splitlines()
                  if 'google-chrome.Google-chrome' in line]
        if len(titles) != 1 or not titles[0].endswith(' - Google Chrome'):
            raise ot.Unavailable('missing or ambiguous desk')
        return titles[0].removesuffix(' - Google Chrome')

    def check_prefix(self, before: Path, after: Path):
        # Ignore the desktop clock and cursor; require both the grid and sheet tabs to change.
        with Image.open(before) as a, Image.open(after) as b:
            diff = ImageChops.difference(a.convert('RGB'), b.convert('RGB'))
            for box in ((75, 295, 625, 395), (75, 1010, 600, 1060)):
                if sum(diff.crop(box).convert('L').histogram()[15:]) < 100:
                    raise ot.Rejected('no visible worksheet transition')


def cases(seed):
    yield Case('wrong-sheet', seed)
    for skill in CAPABILITIES:
        for available in (True, False):
            yield Case(skill, seed, available)
