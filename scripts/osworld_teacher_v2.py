"""Original, offline desktop exercises for the first V2 collection batch."""
from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass

if __package__:
    from .osworld_teacher_tasks import Case as BaseCase, ROOT
else:
    from osworld_teacher_tasks import Case as BaseCase, ROOT


SKILLS = {
    'chrome': ('shipment', 'inspection', 'priority-board'),
    'multi_apps': ('dispatch-log', 'stock-report'),
    'libreoffice_calc': ('invoice', 'variance'),
    'os': ('file-handoff', 'split-delivery'),
    'libreoffice_writer': ('release-note', 'sign-off'),
    'vs_code': ('update-manifest', 'clean-roster'),
}
TEAMS = ('Juniper', 'Bracken', 'Pine', 'Elm', 'Aspen', 'Larch', 'Rowan', 'Hazel', 'Maple')


def book_cells(blob):
    from openpyxl import load_workbook
    book = load_workbook(io.BytesIO(blob))
    return {sheet.title: {cell.coordinate: cell.value for row in sheet for cell in row
                          if cell.value is not None} for sheet in book}


@dataclass(frozen=True)
class Case(BaseCase):
    def __post_init__(self):
        if self.skill not in SKILLS.get(self.domain, ()) or not 0 <= self.seed < len(TEAMS):
            raise ValueError('unknown V2 case')

    @property
    def tag(self):
        return TEAMS[self.seed]

    @property
    def limit(self):
        return 32

    @property
    def station(self):
        return ('East', 'West', 'North', 'South')[self.seed % 4]

    @property
    def ticket(self):
        return f'PK-{416 + self.seed * 37}'

    @property
    def goal(self):
        w, t, s = self.tag, self.ticket, self.station
        return {
            'shipment': f'In the local shipping list, find {t}. Set its destination to {s}, enter {self.seed+3} boxes and mark it Fragile. Save the list without changing any other shipment.',
            'inspection': f'In the local inspection register, mark only {t} as Passed with inspector {w}. Mark the next entry as Pending. Save the register, leaving all other values alone.',
            'priority-board': f'On the local planning board, drag {w} to the first position and {s} to the second. Preserve the relative order of all other cards. Save the board.',
            'dispatch-log': f'Look up {t} in the Chrome dispatch directory. In the open Dispatch.txt in Text Editor, replace only PENDING with the matching bay and reference separated by a slash (bay/reference). Save the file.',
            'stock-report': f'Look up {w} in Stock.xlsx in Calc. In the open Dispatch.txt in Text Editor, replace only PENDING with its SKU and units in the format SKU:units. Save the text file. Do not change the workbook.',
            'invoice': f'In {w}.xlsx on Orders, calculate the line totals (units times price) in D2:D5 and the grand total in D6 with formulas. Save without changing other cells.',
            'variance': f'In {w}.xlsx on Orders, use formulas in D2:D5 for actual minus planned, then average the four differences in D6 with a formula. Save without changing other cells.',
            'file-handoff': f'In Deliveries, create a folder called {w} Review. Move {t}.txt into it and put a copy of Notes.txt there too. Leave everything else in place.',
            'split-delivery': f'In Deliveries, move {t}.txt into the {s} folder and rename it {w}.txt there. Copy Notes.txt into Archive. Keep the original notes and everything else intact.',
            'release-note': f'In {w}.docx, center and bold the first paragraph and replace both occurrences of DRAFT with {t}. Keep the rest of the document unchanged and save.',
            'sign-off': f'In {w}.docx, replace both occurrences of DRAFT with Approved, then add a final paragraph reading exactly Signed: {w} ({t}). Preserve the other text and save.',
            'update-manifest': f'In VS Code, edit {w}.txt. Replace both TBD entries with {t}, remove the entire line marked Obsolete and append a line reading exactly Zone: {s}. Keep all other lines intact and save.',
            'clean-roster': f'In VS Code, remove the Withdrawn line from {w}.txt. Sort the remaining names in ascending alphabetical order, add Team: {w} on a new first line and save.',
        }[self.skill]

    @property
    def index(self):
        return 17 + self.seed % 6

    def ticket_at(self, i):
        return f'PK-{416 + self.seed * 37 + i - self.index}'

    def dispatch(self, i):
        return f'B{(i*3 + self.seed) % 17 + 1}', f'RF{7321 + 73*i - self.seed*19}'

    def stock(self):
        teams = list(TEAMS)
        teams.insert(2 + self.seed % 6, teams.pop(self.seed))
        return [(team, f'SK{171 + self.seed*7 + i*23}', 8 + (3*i + self.seed) % 19)
                for i, team in enumerate(teams)]

    @property
    def cards(self):
        others = ['Cedar', 'Stone', 'Vale', 'Brook']
        p = self.seed % 4
        others = others[p:] + others[:p]
        return [others[0], others[1], self.station, others[2], self.tag, others[3]]

    def board(self):
        # Only a drop changes order. The saved title reflects the full ordered list, not a success flag.
        cards = ''.join(f'<li draggable="true">{x}</li>' for x in self.cards)
        return f'<h1>Weekly priorities</h1><p>Drag onto a card to insert before it.</p><ol>{cards}</ol>' + '''
        <button id="save">Save board</button><script>
        let moving;
        for(const card of document.querySelectorAll('li')) {
          card.ondragstart=e=>{ moving=card; e.dataTransfer.setData('text/plain',card.textContent); };
          card.ondragover=e=>e.preventDefault();
          card.ondrop=e=>{e.preventDefault(); if(moving) card.before(moving);};
          card.ondragend=()=>{moving=null;};
        }
        document.querySelector('#save').onclick=()=>{
          const items=[...document.querySelectorAll('li')];
          document.title='Saved: '+items.map(x=>x.textContent).join('/');
          for(const item of items) item.draggable=false;
          document.querySelector('button').replaceWith('Board saved');
        };</script>'''

    def register(self):
        delivery = self.skill == 'shipment'
        values = ['East', 'West', 'North', 'South'] if delivery else ['Passed', 'Pending', 'Failed']
        choices = ''.join(f'<option>{x}</option>' for x in values)
        heading = 'Shipping list' if delivery else 'Inspection register'
        editor = (f'<select><option value="">Unassigned</option>{choices}</select> '
                  + ('Boxes <input type="number" min="1" max="99"><label><input type="checkbox"> Fragile</label>'
                     if delivery else 'Inspector <input maxlength="24">'))
        rows = ''.join(f'<div data-ticket="{self.ticket_at(i)}"><b>{self.ticket_at(i)}</b> {editor}</div>' for i in range(26))
        return f'<h1>{heading}</h1>{rows}<button id="save">Save changes</button>' + '''
        <script>document.querySelector('#save').onclick=()=>{
          const changes=[];
          for(const row of document.querySelectorAll('[data-ticket]')) {
            const fields=[...row.querySelectorAll('select,input')];
            const values=fields.map(f=>f.type==='checkbox'?(f.checked?'yes':''):f.value);
            if(values.some(Boolean)) changes.push([row.dataset.ticket,...values].map(encodeURIComponent).join(':'));
            fields.forEach(f=>f.disabled=true);
          }
          document.title='Saved: '+changes.join('/');
          document.querySelector('button').replaceWith('Changes saved');
        };</script>'''

    def page(self):
        if self.skill == 'dispatch-log':
            body = '<h1>Dispatch directory</h1><p>Ticket / Bay / Reference</p>' + ''.join(
                f'<div>{self.ticket_at(i)} &nbsp; | &nbsp; {bay} &nbsp; | &nbsp; {ref}</div>'
                for i in range(26) for bay, ref in [self.dispatch(i)])
        else:
            body = self.board() if self.skill == 'priority-board' else self.register()
        return '''<!doctype html><meta charset="utf-8"><title>Field Operations</title>
        <style>body{font:22px sans-serif;color:#14355b;max-width:880px;margin:32px auto}
        div,li{padding:20px;border:1px solid #c3d5e8;background:#eef6ff;margin:10px}
        li{cursor:grab}input,button,select{font:inherit;padding:6px;margin:0 12px}
        button{padding:14px 22px;background:#14355b;color:white}</style>''' + body

    def saved_title(self):
        if self.skill == 'priority-board':
            ordered = [self.tag, self.station] + [x for x in self.cards if x not in (self.tag, self.station)]
            return 'Saved: ' + '/'.join(ordered)
        if self.skill == 'shipment':
            return f'Saved: {self.ticket}:{self.station}:{self.seed+3}:yes'
        return f'Saved: {self.ticket}:Passed:{self.tag}/{self.ticket_at(self.index+1)}:Pending:'

    @property
    def receipt(self):
        return f'Field operations\nTeam: {self.tag}\nResult: PENDING\nEnd of log\n'

    @property
    def paragraphs(self):
        return [self.tag+' dispatch', 'Reference: DRAFT', 'Use DRAFT for this shipment.', 'Regional office: '+self.station]

    @property
    def lines(self):
        if self.skill == 'clean-roster':
            return ['Ruth', 'Cora', 'Withdrawn: Robin', self.tag, 'Sam', 'Iris', 'Ben']
        return [f'Team: {self.tag}', 'Inbound: TBD', 'Obsolete: 14', 'Outbound: TBD', 'Keep: local']

    def files(self, final=False):
        files = {'Notes.txt': b'Shift handover', self.ticket+'.txt': self.tag.encode(),
                 self.ticket_at(self.index-1)+'.txt': b'Unrelated', 'Archive': None, self.station: None}
        if final:
            if self.skill == 'file-handoff':
                folder = self.tag+' Review'
                files[folder] = None
                moved, copied = folder+'/'+self.ticket+'.txt', folder+'/Notes.txt'
            else:
                moved, copied = self.station+'/'+self.tag+'.txt', 'Archive/Notes.txt'
            files[moved] = files.pop(self.ticket+'.txt')
            files[copied] = files['Notes.txt']
        return {path: 'dir' if data is None else hashlib.sha256(data).hexdigest() for path, data in files.items()}

    def workbook(self):
        from openpyxl import Workbook
        wb = Workbook()
        sheet = wb.active
        sheet.title = 'Stock' if self.skill == 'stock-report' else 'Orders'
        for col in 'ABCD':
            sheet.column_dimensions[col].width = 18
        if self.skill == 'stock-report':
            sheet.append(['Team', 'SKU', 'Units'])
            for row in self.stock():
                sheet.append(row)
        else:
            invoice = self.skill == 'invoice'
            sheet.append(['Item', 'Units', 'Price', 'Total'] if invoice else ['Item', 'Planned', 'Actual', 'Variance'])
            for i, name in enumerate(('Tape', 'Carton', 'Pallet', 'Label')):
                sheet.append([name, 4+i*3+self.seed, 11+2*i-self.seed])
            sheet['A6'] = 'Grand total' if invoice else 'Average'
        return wb

    def setup(self, cap, folder):
        cap.r._disable_key_autorepeat(cap.sid)

        def put(name, text=None):
            if text is not None:
                (folder/name).write_text(text)
            cap.r._upload(cap.sid, ROOT+name, folder/name)
            return ROOT+name

        if self.domain == 'multi_apps':
            cap.launch(['gedit', put('Dispatch.txt', self.receipt)], 'Dispatch.txt', 3)
        if self.domain == 'chrome' or self.skill == 'dispatch-log':
            cap.launch(['google-chrome', '--no-first-run', '--start-maximized',
                        'file://'+put('Operations.html', self.page())], 'Field Operations', 3)
        elif self.domain == 'libreoffice_calc' or self.skill == 'stock-report':
            name = 'Stock.xlsx' if self.skill == 'stock-report' else self.tag+'.xlsx'
            self.workbook().save(folder/name)
            cap.launch(['libreoffice', put(name)], name, 4)
        elif self.domain == 'os':
            base = ROOT+'Deliveries'
            cap.cmd('mkdir', base, base+'/Archive', base+'/'+self.station)
            for name, text in [('Notes.txt', 'Shift handover'), (self.ticket+'.txt', self.tag),
                               (self.ticket_at(self.index-1)+'.txt', 'Unrelated')]:
                cap.cmd('mv', put(name, text), base+'/'+name)
            cap.launch(['nautilus', base], 'Deliveries')
        elif self.domain == 'libreoffice_writer':
            from docx import Document
            doc = Document()
            for paragraph in self.paragraphs:
                doc.add_paragraph(paragraph)
            name = self.tag+'.docx'
            doc.save(folder/name)
            cap.launch(['libreoffice', put(name)], name, 4)
        elif self.domain == 'vs_code':
            name = self.tag+'.txt'
            cap.launch(['code', put(name, '\n'.join(self.lines)+'\n')], name, 5)

    def measure(self, cap, folder, frame):
        def data(name):
            blob = cap.r._guest_file(cap.sid, ROOT+name)
            if blob is None:
                raise ValueError('missing exercise file')
            return blob

        if self.domain == 'chrome':
            titles = [s.split(None, 4)[-1] for s in cap.windows().splitlines() if 'google-chrome.Google-chrome' in s]
            return [titles, data('Operations.html') == self.page().encode()], [[self.saved_title()+' - Google Chrome'], True]
        if self.domain == 'multi_apps':
            if self.skill == 'dispatch-log':
                source, result = 'Operations.html', '/'.join(self.dispatch(self.index))
            else:
                source = 'Stock.xlsx'
                (result,) = [f'{sku}:{units}' for team, sku, units in self.stock() if team == self.tag]
            same = data(source) == (folder/source).read_bytes()
            return [data('Dispatch.txt').decode().splitlines(), same], [self.receipt.replace('PENDING', result).splitlines(), True]
        if self.domain == 'os':
            script = '''import hashlib,json,pathlib
p=pathlib.Path.home()/'Desktop'/'Deliveries'
print(json.dumps({str(f.relative_to(p)):('link' if f.is_symlink() else 'dir' if f.is_dir() else hashlib.sha256(f.read_bytes()).hexdigest()) for f in p.rglob('*')}))'''
            return json.loads(cap.cmd('python', '-c', script)), self.files(final=True)
        if self.domain == 'libreoffice_calc':
            name = self.tag+'.xlsx'
            actual, expected = book_cells(data(name)), book_cells((folder/name).read_bytes())
            invoice = self.skill == 'invoice'
            for i in range(2, 6):
                expected['Orders'][f'D{i}'] = f'=B{i}*C{i}' if invoice else f'=C{i}-B{i}'
            expected['Orders']['D6'] = '=SUM(D2:D5)' if invoice else '=AVERAGE(D2:D5)'
            # Accept absolute references and reversed multiplication, but not constants
            # that coincidentally produce the same result or formulas on other cells.
            for i in range(2, 7):
                cells = actual.get('Orders', {})
                value = cells.get(f'D{i}')
                if isinstance(value, str) and value.startswith('='):
                    value = value.upper().replace('$', '').replace(' ', '')
                    if invoice and i < 6 and value == f'=C{i}*B{i}':
                        value = f'=B{i}*C{i}'
                    cells[f'D{i}'] = value
            return actual, expected
        if self.domain == 'libreoffice_writer':
            from docx import Document
            doc = Document(io.BytesIO(data(self.tag+'.docx')))
            release = self.skill == 'release-note'
            expected = [s.replace('DRAFT', self.ticket if release else 'Approved') for s in self.paragraphs]
            if not release:
                expected.append(f'Signed: {self.tag} ({self.ticket})')
            actual = [p.text for p in doc.paragraphs]
            if release:
                for i, p in enumerate(doc.paragraphs):
                    if (p.alignment == 1) != (i == 0) or any(bool(r.bold) != (i == 0) for r in p.runs if r.text.strip()):
                        return [actual, False], [expected, True]
            return [actual, not doc.tables], [expected, True]
        if self.skill == 'clean-roster':
            expected = ['Team: '+self.tag] + sorted(x for x in self.lines if not x.startswith('Withdrawn:'))
        else:
            expected = [x.replace('TBD', self.ticket) for x in self.lines if not x.startswith('Obsolete:')] + ['Zone: '+self.station]
        return data(self.tag+'.txt').decode().splitlines(), expected
