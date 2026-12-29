"""Bounded generated Writer, Files and multi-application exercises for the correction cohort."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
from zipfile import BadZipFile

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt
from openpyxl import Workbook

if __package__:
    from . import osworld_skill_compiler as office
else:
    import osworld_skill_compiler as office

ROOT = office.ROOT
WRITER, FILES, MULTI = 'libreoffice_writer', 'os', 'multi_apps'
OPS = {
    WRITER: ('center-heading', 'bold-route', 'italic-notice', 'change-status', 'align-signature'),
    FILES: ('make-folder', 'rename-draft', 'file-note', 'copy-ticket', 'rename-folder'),
    MULTI: ('copy-code', 'copy-depot', 'copy-total', 'copy-window', 'copy-owner'),
}
TAGS = {
    'center-heading': r'\b(center|centre|heading|title|paragraphs?)\b',
    'bold-route': r'\b(bold|format|style|font|text)\b',
    'italic-notice': r'\b(italic|emphasis|format|style|font)\b',
    'change-status': r'\b(replace|change|convert|edit|insert|add)\b',
    'align-signature': r'\b(align|right|footer|paragraphs?|bottom)\b',
    'make-folder': r'\b(create|directory|folder|directories)\b',
    'rename-draft': r'\b(rename|name|named|files?)\b',
    'file-note': r'\b(move|organize|directories|folder|directory)\b',
    'copy-ticket': r'\b(copy|duplicate|files?)\b',
    'rename-folder': r'\b(rename|folders?|directories|directory)\b',
    'copy-code': r'\b(copy|extract|reference|text|code|transfer)\b',
    'copy-depot': r'\b(location|address|name|table|information|data)\b',
    'copy-total': r'\b(analysis|calculate|number|sum|total|sheet|spreadsheet|calc)\b',
    'copy-window': r'\b(date|time|schedule|calendar|day|hours?)\b',
    'copy-owner': r'\b(author|names?|email|document|writer|list)\b',
}
NAMES = ('Cypress', 'Orchid', 'Ridge', 'Quartz', 'Elmwood', 'Dahlia', 'Grove')
FIELDS = ('Dispatch code', 'Depot', 'Units', 'Pickup window', 'Dispatcher')


def decode_writer(blob):
    try:
        doc = Document(BytesIO(blob))
    except (BadZipFile, KeyError, ValueError, OSError):
        return None
    if doc.tables or doc.inline_shapes:
        return None
    result = []
    for p in doc.paragraphs:
        styles = {(bool(r.bold), bool(r.italic)) for r in p.runs if r.text}
        if len(styles) != 1 or p.alignment not in (None, WD_ALIGN_PARAGRAPH.LEFT,
                                                    WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.CENTER):
            return None
        bold, italic = styles.pop()
        result.append([p.text, int(p.alignment or WD_ALIGN_PARAGRAPH.LEFT), bold, italic])
    return result


@dataclass(frozen=True)
class Case:
    domain: str
    operations: tuple[str, ...]
    seed: int
    limit = 32
    available = True
    recovery = False

    def __post_init__(self):
        if (self.domain not in OPS or type(self.seed) is not int or self.seed not in range(7)
                or type(self.operations) not in (list, tuple) or len(self.operations) != 2
                or self.operations[0] == self.operations[1] or any(x not in OPS[self.domain] for x in self.operations)):
            raise ValueError('unsupported generated task')
        object.__setattr__(self, 'operations', tuple(x for x in OPS[self.domain] if x in self.operations))

    @property
    def prefix(self):
        return []

    @property
    def skill(self):
        return 'transfer-' + self.domain + '-' + '-'.join(self.operations)

    @property
    def key(self):
        return f'{self.skill}-{self.seed}'

    @property
    def tag(self):
        return NAMES[self.seed]

    @property
    def filename(self):
        return self.tag + ('-dispatch' if self.domain == FILES else '-notice.docx')

    @property
    def goal(self):
        tag = self.tag
        if self.domain == MULTI:
            fields = [FIELDS[OPS[MULTI].index(k)] for k in self.operations]
            return (f'Look up the {tag} shipment in Routing.xlsx. In the open {self.filename} replace the two '
                    f'PENDING markers for {fields[0]} and {fields[1]} with their exact values from that row. '
                    'Leave all labels, other text and the workbook unchanged. Save the notice.')
        if self.domain == FILES:
            actions = {'make-folder': f'create a folder named {tag} Review',
                       'rename-draft': f'rename Draft.txt to {tag} Brief.txt',
                       'file-note': 'move Note.txt into Filed',
                       'copy-ticket': 'copy Ticket.txt into Backup, keeping the original',
                       'rename-folder': f'rename Incoming to {tag} Intake'}
            return (f'Using Files in the open {self.filename} folder, ' + ' and '.join(actions[x] for x in self.operations)
                    + '. Preserve all contents and leave the other items unchanged.')
        actions = {'center-heading': 'center the first paragraph', 'bold-route': 'bold the entire Route line',
                   'italic-notice': 'italicize the entire Notice line', 'change-status': 'replace Pending with Released',
                   'align-signature': 'right-align the Signed paragraph'}
        return (f'In Writer, open document {self.filename} is ready. ' + ' and '.join(actions[x] for x in self.operations)
                + '. Preserve all other text, bold, italic and alignment settings. Save the document.')

    def sheet_rows(self):
        rows = [[name, f'Q{121+13*i+self.seed}', ['West','North','East'][i%3], 41+i+self.seed,
                 f'{10+i}:30', ['Jo','Ren','Lee','Alex','Ari','Sam','Bo'][i]] for i, name in enumerate(NAMES)]
        # Move the requested row rather than always using the first row.
        shift = (self.seed*3+2) % len(rows)
        return [['Shipment', *FIELDS], *(rows[shift:]+rows[:shift])]

    def workbook(self):
        book = Workbook()
        for row in self.sheet_rows():
            book.active.append(row)
        for col in 'ABCDEF':
            book.active.column_dimensions[col].width = 22
        return office._serialize(book)

    def document(self, done):
        lines = [[self.tag + ' dispatch', 0, False, False]]
        if self.domain == MULTI:
            row = next(r for r in self.sheet_rows() if r[0] == self.tag)
            for op in self.operations[::(-1 if self.seed % 2 else 1)]:
                i = OPS[MULTI].index(op)
                value = str(row[i+1]) if op in done else 'PENDING'
                lines.append([f'{FIELDS[i]}: {value}', 0, False, False])
        else:
            lines[0][1] = int('center-heading' in done)
            middle = [[f'Route: H{20+self.seed}', 0, 'bold-route' in done, False],
                      [f'Notice: inspect lot {73+self.seed}', 0, False, 'italic-notice' in done]]
            lines.extend(middle[::-1] if self.seed % 2 else middle)
            lines.append(['Status: ' + ('Released' if 'change-status' in done else 'Pending'), 0, False, False])
        lines.append(['Signed: Dispatch desk', 2 if 'align-signature' in done else 0, False, False])
        return lines

    def tree(self, done):
        folder = self.tag + ' Intake' if 'rename-folder' in done else 'Incoming'
        files = {'Filed': None, 'Backup': None, folder: None, folder+'/Keep.txt': 'Original '+self.tag,
                 'Ticket.txt': 'Booking '+self.tag, 'Filed/Note.txt' if 'file-note' in done else 'Note.txt': 'Note '+self.tag,
                 self.tag+' Brief.txt' if 'rename-draft' in done else 'Draft.txt': 'Draft '+self.tag}
        if 'copy-ticket' in done:
            files['Backup/Ticket.txt'] = files['Ticket.txt']
        if 'make-folder' in done:
            files[self.tag+' Review'] = None
        return files

    def expected(self, stage):
        if stage not in ('initial', 'final'):
            raise ValueError('invalid stage')
        done = self.operations if stage == 'final' else ()
        return self.tree(done) if self.domain == FILES else self.document(done)

    def fixture(self, done=()):
        if not set(done) <= set(self.operations):
            raise ValueError('unexpected operation')
        if self.domain == FILES:
            return json.dumps(self.tree(done), sort_keys=True).encode()
        doc = Document()
        for text, align, bold, italic in self.document(done):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH(align)
            r = p.add_run(text)
            r.bold, r.italic, r.font.size = bold, italic, Pt(16 + self.seed % 3)
        return office._serialize(doc)

    def state(self, data):
        if self.domain == FILES:
            return json.loads(data)
        return decode_writer(data)

    def upload(self, cap, folder, done=(), name=None):
        name = name or self.filename
        dest = ROOT + name
        if self.domain == FILES:
            cap.cmd('mkdir', '-p', dest)
            for rel, content in self.tree(done).items():
                if content is None:
                    cap.cmd('mkdir', '-p', dest+'/'+rel)
                else:
                    local = folder/rel
                    local.parent.mkdir(exist_ok=True, parents=True)
                    local.write_text(content)
                    cap.r._upload(cap.sid, dest+'/'+rel, local)
        else:
            local = folder/name
            local.write_bytes(self.fixture(done))
            cap.r._upload(cap.sid, dest, local)
        return dest

    def setup(self, cap, folder):
        cap.r._disable_key_autorepeat(cap.sid)
        dest = self.upload(cap, folder)
        if self.domain == FILES:
            cap.launch(['nautilus', dest], self.filename, 3)
            return
        cap.launch(['libreoffice', dest], self.filename, 4)
        if self.domain == MULTI:
            book = folder/'Routing.xlsx'
            book.write_bytes(self.workbook())
            cap.r._upload(cap.sid, ROOT+book.name, book)
            cap.launch(['libreoffice', ROOT+book.name], book.name, 4)

    def observe_state(self, cap, name=None):
        path = ROOT + (name or self.filename)
        if self.domain == FILES:
            # Constant program; the teacher cannot provide code or filesystem paths.
            script = '''import json,sys,pathlib
p=pathlib.Path(sys.argv[1]);assert p.is_dir() and not p.is_symlink()
items=list(p.rglob('*'));assert len(items)<=64 and all(not x.is_symlink() for x in items)
print(json.dumps({str(x.relative_to(p)):None if x.is_dir() else x.read_text() for x in items}))'''
            return json.loads(cap.cmd('python', '-c', script, path))
        if self.domain == MULTI and cap.r._guest_file(cap.sid, ROOT+'Routing.xlsx') != self.workbook():
            return None
        data = cap.r._guest_file(cap.sid, path)
        return self.state(data) if data else None


def self_check(case):
    office.self_check(case)
    if case.domain == MULTI:
        from openpyxl import load_workbook
        rows = list(load_workbook(BytesIO(case.workbook())).active.values)
        if [list(row) for row in rows] != case.sheet_rows() or sum(row[0] == case.tag for row in rows) != 1:
            raise ValueError('ambiguous workbook source')
