"""Reversible GUI slips for the V5 extension. Each run starts in its own restored VM."""
from __future__ import annotations

from dataclasses import dataclass
import io

from PIL import Image, ImageChops
from openpyxl import Workbook, load_workbook

if __package__:
    from . import osworld_teacher as ot
    from .osworld_teacher_tasks import ROOT
else:
    import osworld_teacher as ot
    from osworld_teacher_tasks import ROOT

SKILLS = {'range-slip': 3, 'menu-slip': 3, 'focus-slip': 3, 'scroll-slip': 3, 'dialog-slip': 3,
          'style-slip': 2, 'edit-slip': 2, 'window-slip': 2, 'directory-slip': 2}
TAGS = ('Juniper', 'Magnolia', 'Tansy', 'Larch', 'Dogwood', 'Bergamot', 'Sage')


def hot(*keys):
    return dict(type='hotkey', keys=list(keys))


def workbook_state(data):
    book = load_workbook(io.BytesIO(data))
    return {sheet.title: {c.coordinate: [c.value, bool(c.font.bold), bool(c.font.italic), bool(c.font.underline)]
                          for line in sheet for c in line if c.value is not None} for sheet in book}


@dataclass(frozen=True)
class Case:
    skill: str
    seed: int
    recovery = True
    available = True
    limit = 20

    def __post_init__(self):
        if self.skill not in SKILLS or type(self.seed) is not int or not 0 <= self.seed < len(TAGS):
            raise ValueError('unknown recovery case')

    @property
    def key(self):
        return f'{self.skill}-{self.seed}'

    @property
    def domain(self):
        if self.skill == 'scroll-slip':
            return 'chrome'
        if self.skill == 'directory-slip':
            return 'os'
        return 'multi_apps' if self.skill == 'window-slip' else 'libreoffice_calc'

    @property
    def tag(self):
        return TAGS[self.seed]

    @property
    def filename(self):
        return self.tag + ('.html' if self.domain == 'chrome' else '.txt' if self.domain == 'os' else '.xlsx')

    @property
    def address(self):
        return ('B', 'C', 'D')[self.seed % 3] + str(3 + self.seed % 2)

    @property
    def goal(self):
        if self.domain == 'chrome':
            return (f'On the local {self.tag} index, select the {self.route} register and mark it checked. '
                    'Do not check any other register.')
        if self.domain == 'os':
            return (f'Save a copy of the open {self.filename} as {self.tag}-final.txt in the Desktop/Released '
                    'folder. Leave the text and the original unchanged. Leave Desktop/Pending empty.')
        work = {
            'range-slip': f'apply bold to {self.address}:{self.address[0]}5 only',
            'menu-slip': f'make the text of {self.address} italic',
            'focus-slip': f'write {self.tag} into {self.address}',
            'dialog-slip': f'change {self.address} to {62 + self.seed}',
            'style-slip': f'underline only {self.address}. The heading A1 must be plain, not bold or italic',
            'edit-slip': f'set {self.address} to {85 + self.seed}',
            'window-slip': f'set {self.address} to {92 + self.seed}',
        }[self.skill]
        return f'In {self.filename}, {work}. Keep all other values and formatting unchanged and save.'

    @property
    def prefix(self):
        return {
            'range-slip': [hot('shift', 'down' if self.seed % 2 == 0 else 'right')],
            'menu-slip': [hot('alt', ('f', 'd', 't')[self.seed % 3])],
            'focus-slip': [hot('ctrl', 'f')],
            'dialog-slip': [hot('ctrl', ('o', 'p', 'h')[self.seed % 3])],
            'style-slip': [hot('ctrl', 'b' if self.seed % 2 == 0 else 'i')],
            'edit-slip': [hot('f2')],
            'window-slip': [hot('alt', 'tab')],
            'directory-slip': [hot('ctrl', 'shift', 's'), hot('ctrl', 'a'),
                               dict(type='text', text=ROOT + 'Pending/' + self.tag + '-final.txt')],
            'scroll-slip': [dict(type='scroll', x=480, y=580, dy=8)],
        }[self.skill]

    @property
    def route(self):
        return ('East', 'South', 'North')[self.seed % 3]

    def page(self):
        # The visible pane ends at a hard boundary. Use the other tab rather than continuing to scroll.
        names = ['East', 'South', 'North']
        names = names[self.seed % 3:] + names[:self.seed % 3]
        if self.seed % 2:
            names.reverse()
        buttons = ''.join(f'<button onclick="openTab(this.textContent)">{x}</button>' for x in names)
        return f'''<!doctype html><title>{self.tag} index</title><style>
        body{{font:26px sans-serif;background:#eff4f9;color:#1a3859;overflow:hidden}}
        main{{margin:65px auto;background:white;width:980px;padding:40px}}
        button{{padding:15px 36px;font:24px sans-serif;margin:14px}}section{{height:320px;overflow:auto}}
        </style><main><h1>{self.tag} registers</h1>{buttons}
        <h2 id="heading">Closed registers</h2><section id="pane">No open files here.<hr>End of list</section>
        <script>const pane=document.getElementById('pane');
        function openTab(n){{document.getElementById('heading').textContent=n+' register';
        pane.textContent='Ready for verification';let b=document.createElement('button');
        b.textContent='Mark checked';b.onclick=()=>{{document.title='{self.tag} checked '+n;
        document.querySelector('main').textContent=document.title;}};pane.appendChild(b);}}</script></main>'''

    def book(self, finished=False):
        from openpyxl.styles import Font
        book = Workbook()
        sheet = book.active
        sheet.title = 'Orders'
        for col in 'ABCD':
            sheet.column_dimensions[col].width = 20 + self.seed % 3
        sheet.append([self.tag, 'Intake', 'Booked', 'Shipped'])
        for i in range(1, 6):
            sheet.append([f'Lot {i}', 10+i, 20+i, 30+i])
        if finished:
            cell = sheet[self.address]
            if self.skill == 'range-slip':
                for n in range(int(self.address[1]), 6):
                    sheet[self.address[0]+str(n)].font = Font(bold=True)
            elif self.skill == 'menu-slip':
                cell.font = Font(italic=True)
            elif self.skill == 'style-slip':
                cell.font = Font(underline='single')
            else:
                cell.value = {'focus-slip': self.tag, 'dialog-slip': 62+self.seed,
                              'edit-slip': 85+self.seed, 'window-slip': 92+self.seed}[self.skill]
        buf = io.BytesIO()
        book.save(buf)
        return buf.getvalue()

    @property
    def note(self):
        return f'{self.tag} delivery\nManifest {311+self.seed}\n'

    def setup(self, cap, folder):
        cap.r._disable_key_autorepeat(cap.sid)

        def put(name, data):
            (folder / name).write_bytes(data)
            cap.r._upload(cap.sid, ROOT + name, folder / name)
            return ROOT + name

        if self.domain == 'os':
            cap.cmd('mkdir', '-p', ROOT+'Pending', ROOT+'Released')
            cap.launch(['gedit', put(self.filename, self.note.encode())], self.filename, 3)
        elif self.domain == 'chrome':
            url = 'file://' + put(self.filename, self.page().encode())
            cap.launch(['google-chrome', '--no-first-run', '--start-maximized', url], self.tag+' index', 3)
        else:
            if self.skill == 'window-slip':
                cap.launch(['gedit', put('Packing.txt', self.note.encode())], 'Packing.txt', 3)
            cap.launch(['libreoffice', put(self.filename, self.book())], self.filename, 4)

    def expected(self, stage):
        done = stage == 'final'
        if self.domain == 'chrome':
            return self.tag + (' checked ' + self.route if done else ' index')
        if self.domain == 'os':
            return dict(original=self.note, pending=[], released=[self.tag+'-final.txt'] if done else [],
                        copy=self.note if done else None)
        return workbook_state(self.book(done))

    def observe_state(self, cap):
        data = cap.r._guest_file(cap.sid, ROOT + self.filename)
        if not data:
            raise ot.Unavailable('missing source')
        if self.domain == 'chrome':
            titles = [s.split(None, 4)[-1] for s in cap.windows().splitlines() if 'google-chrome.Google-chrome' in s]
            if len(titles) != 1 or data != self.page().encode():
                raise ot.Unavailable('missing or changed register')
            return titles[0].removesuffix(' - Google Chrome')
        if self.domain == 'os':
            def listing(path):
                return sorted(cap.cmd('ls', '-1', ROOT+path).splitlines())
            copy = cap.r._guest_file(cap.sid, ROOT+'Released/'+self.tag+'-final.txt')
            return dict(original=data.decode(), pending=listing('Pending'), released=listing('Released'),
                        copy=copy.decode() if copy is not None else None)
        if self.skill == 'window-slip' and cap.r._guest_file(cap.sid, ROOT+'Packing.txt') != self.note.encode():
            raise ot.Rejected('unrelated file changed')
        return workbook_state(data)

    def check_prefix(self, before, after):
        with Image.open(before) as a, Image.open(after) as b:
            diff = ImageChops.difference(a.convert('RGB'), b.convert('RGB'))
            diff.paste((0, 0, 0), (805, 0, 1115, 32))
            if self.skill == 'scroll-slip':
                # No advance in the register pane is the evidence, not a guessed failed click.
                if sum(diff.crop((540, 560, 1390, 860)).convert('L').histogram()[20:]) > 500:
                    raise ot.Rejected('register advanced during scroll')
            elif sum(diff.convert('L').histogram()[20:]) < 80:
                raise ot.Rejected('no visible slip')
