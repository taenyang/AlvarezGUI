"""Original, offline V5 handoffs. Grade saved artifacts, not window titles or teacher claims."""
from __future__ import annotations

from dataclasses import dataclass
from email.message import EmailMessage
from functools import cached_property
from io import BytesIO
from threading import Lock
from zipfile import BadZipFile, ZipFile

from docx import Document
from openpyxl import Workbook, load_workbook
from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.util import Cm, Pt

if __package__:
    from .osworld_teacher_tasks import ROOT
else:
    from osworld_teacher_tasks import ROOT

SKILLS = dict.fromkeys((
    'download-unpack', 'attachment-ledger', 'mail-link', 'ledger-brief', 'photo-report',
    'pdf-ledger', 'merge-notes', 'archive-selection', 'dispatch-filter', 'slides-proof',
), 2)
_NAMES = ('Sorrel', 'Heather', 'Orchid', 'Poppy', 'Verbena', 'Salvia', 'Aster')
# PyMuPDF calls must not overlap in the thread-based collector.
_PDF_LOCK = Lock()
DOWNLOADS = '/home/user/Downloads/'
CALC = {'attachment-ledger', 'pdf-ledger', 'dispatch-filter'}
WRITER = {'ledger-brief', 'photo-report', 'merge-notes'}


def office(doc):
    out = BytesIO()
    doc.save(out)
    return out.getvalue()


def sheet(rows):
    book = Workbook()
    tab = book.active
    tab.title = 'Transfer'
    for col in 'ABC':
        tab.column_dimensions[col].width = 23
    for row in rows:
        tab.append(row)
    return office(book)


def document(lines):
    doc = Document()
    for line in lines:
        doc.add_paragraph(line)
    return doc


def archive(files):
    result = BytesIO()
    with ZipFile(result, 'w') as z:
        for name, body in files.items():
            z.writestr(name, body)
    return result.getvalue()


def same_archive(data, files):
    # Never extract. Reject duplicate names, links, subdirectories and unexpected sizes.
    try:
        with ZipFile(BytesIO(data)) as z:
            return (len(z.infolist()) == len(files) and set(z.namelist()) == files.keys()
                    and all(e.file_size == len(files[e.filename]) and not e.flag_bits & 1
                            and (e.external_attr >> 28) in (0, 8)
                            and z.read(e) == files[e.filename] for e in z.infolist()))
    except (BadZipFile, NotImplementedError, ValueError):
        return False


def html(title, body):
    return f'''<!doctype html><meta charset="utf-8"><title>{title}</title>
    <style>body{{font:25px sans-serif;color:#17334b;background:#f4f7fc;margin:90px}}
    td,th,button,a{{padding:16px 36px;font-size:24px}}td{{background:white}}a{{display:block}}</style>
    <h1>{title}</h1>{body}'''.encode()


def mail(title, message, attachment=None):
    msg = EmailMessage()
    msg['Subject'] = title
    msg['From'] = 'Clerk <clerk@example.invalid>'
    msg['To'] = 'Team <team@example.invalid>'
    msg.set_content(message)
    if attachment:
        msg.add_attachment(attachment, subtype='plain', filename='counts.txt')
    return msg.as_bytes()


@dataclass(frozen=True)
class Case:
    skill: str
    seed: int
    domain = 'multi_apps'
    limit = 32
    recovery = False
    available = True

    def __post_init__(self):
        if self.skill not in SKILLS or type(self.seed) is not int or self.seed not in range(7):
            raise ValueError('unknown multi-app variant')

    @property
    def key(self):
        return f'{self.skill}-{self.seed}'

    @property
    def prefix(self):
        return []

    @property
    def tag(self):
        return _NAMES[self.seed]

    @property
    def goal(self):
        t = self.tag
        return {
            'download-unpack': f'Use the open local {t} page to download {t}.zip. In Files extract it to Downloads/{t}/. Keep the downloaded ZIP in Downloads and both extracted files in the new folder.',
            'attachment-ledger': f'Open counts.txt attached to the {t} message in Thunderbird. In Transfer.xlsx enter both unit counts in B2:B3 by matching the station names. Keep all other cells unchanged and save.',
            'mail-link': f'Read the {t} email for the requested bulletin. Use its matching download link on the already open local {t} index in Chrome. Save the requested TXT to Downloads with its original name; do not download the other bulletins.',
            'ledger-brief': f'From {t}.xlsx find the depot with the most units. In Brief.docx replace PENDING with the depot and number in the form Depot: Units (use the actual name and number). Keep other text unchanged and save.',
            'photo-report': f'In GIMP flip the entire {t}.png horizontally, overwrite the PNG, then insert the flipped image once in Brief.docx in Writer. Keep all the text and save the document.',
            'pdf-ledger': f'In the open {t}.pdf find the approved shipment, not the draft. In Transfer.xlsx enter its reference in A2 and number of cartons in B2. Keep all other cells unchanged and save.',
            'merge-notes': f'Use the open VS Code notes in {t}.txt. In Brief.docx replace PENDING with the two Approved entries in source order, one per paragraph, omitting the Approved: labels. Keep the heading and footer line; save the document.',
            'archive-selection': f'Read {t}.txt in Text Editor. In the open Parcels folder use Files to compress just the two files listed for release into {t}.zip in that folder. No enclosing folder inside the ZIP. Keep all originals.',
            'dispatch-filter': f'Use the Ready filter in the open local {t} manifest. Put the two matching codes and unit counts in Transfer.xlsx A2:B3 in displayed order. Keep all other cells unchanged and save.',
            'slides-proof': f'Export both slides of {t}.pptx to Desktop/{t}.pdf in order. Open the PDF to check it and replace PENDING in Proof.txt with the exact reference on page 2. Preserve other text; save the note.',
        }[self.skill] + ' Do not modify any source files except as requested.'

    @property
    def records(self):
        entries = [('Hill', 31+self.seed), ('Vale', 72-self.seed), ('Pier', 46+self.seed), ('Lake', 25-self.seed)]
        n = self.seed % len(entries)
        return entries[n:] + entries[:n]

    @property
    def shipments(self):
        return [(f'Q{710+13*self.seed+i}', units, 'Ready' if (i+self.seed) % 2 else 'Draft')
                for i, (_, units) in enumerate(self.records)]

    def sheet_rows(self, finished):
        if self.skill == 'attachment-ledger':
            rows = [['Station', 'Units'], *[[name, n] for name, n in self.records[1::-1]]]
        elif self.skill == 'pdf-ledger':
            ref, n, _ = next(row for row in self.shipments if row[-1] == 'Ready')
            rows = [['Reference', 'Cartons'], [ref, n]]
        else:
            rows = [['Code', 'Units'], *[[c, n] for c, n, flag in self.shipments if flag == 'Ready']]
        if not finished:
            for line in rows[1:]:
                line[1] = None
                if self.skill != 'attachment-ledger':
                    line[0] = None
        return rows + [['Batch', self.tag]]

    @property
    def entries(self):
        return [f'{name} bay {n}' for name, n in self.records]

    def paragraphs(self, finished):
        body = ['PENDING']
        if self.skill == 'photo-report':
            return [f'{self.tag} inspection']
        if finished:
            if self.skill == 'ledger-brief':
                name, n = max(self.records, key=lambda r: r[1])
                body = [f'{name}: {n}']
            else:
                body = self.entries[self.seed % 2::2]
        return [f'{self.tag} summary', *body, 'Internal use']

    @property
    def parcels(self):
        return {f'{name}.txt': f'{self.tag} / {name} / {n}\n'.encode() for name, n in self.records}

    @property
    def picked(self):
        return dict(list(self.parcels.items())[self.seed % 2::2])

    def picture(self, flipped):
        im = Image.new('RGB', (360, 180), '#f8d873')
        pen = ImageDraw.Draw(im)
        pen.rectangle((24, 5, 80, 171), fill='#182761')
        pen.ellipse((143+10*self.seed, 44, 221+10*self.seed, 122), fill='#c13d2b')
        return im.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if flipped else im

    def _matches_image(self, data):
        expected = self.picture(True)
        with Image.open(BytesIO(data)) as im:
            return (im.size == expected.size and im.convert('RGBA').tobytes() == expected.convert('RGBA').tobytes())

    @property
    def bulletin(self):
        return list(self.parcels)[(self.seed + 1) % 4]

    def proof(self, finished):
        ref = self.shipments[1][0] if finished else 'PENDING'
        return f'{self.tag} proof\n{ref}\n'

    @property
    def pages(self):
        return [f'{self.tag} {n+1} : {self.shipments[n][0]}' for n in range(2)]

    def deck(self):
        doc = Presentation()
        for line in self.pages:
            slide = doc.slides.add_slide(doc.slide_layouts[6])
            box = slide.shapes.add_textbox(Cm(2), Cm(3), Cm(20), Cm(4))
            box.text = line
            box.text_frame.paragraphs[0].runs[0].font.size = Pt(30)
        return office(doc)

    def shipping_pdf(self):
        import fitz
        with _PDF_LOCK, fitz.open() as doc:
            page = doc.new_page()
            lines = [f'{self.tag} shipments', 'Status      Reference       Cartons']
            for code, units, status in self.shipments[:2]:
                label = 'Approved' if status == 'Ready' else 'Draft'
                lines.append(f'{label:<12}{code:<16}{units}')
            page.insert_text((55, 100), '\n\n'.join(lines), fontsize=21, fontname='cour')
            return doc.tobytes()

    @cached_property
    def assets(self):
        # Reuse the exact generated bytes within this VM: office packages contain timestamps.
        t, k = self.tag, self.skill
        files = {}
        if k in CALC:
            files['Transfer.xlsx'] = sheet(self.sheet_rows(False))
        elif k in WRITER:
            files['Brief.docx'] = office(document(self.paragraphs(False)))
        if k == 'download-unpack':
            files[t+'.zip'] = archive(self.picked)
            files[t+'.html'] = html(t, f'<a download href="{t}.zip">Download {t}.zip</a>')
        elif k == 'attachment-ledger':
            content = '\n'.join(f'{name}: {n} units' for name, n in self.records[:2])
            files[t+'.eml'] = mail(t+' dispatch', 'Final station counts are attached.', content)
        elif k == 'mail-link':
            files[t+'.eml'] = mail(t+' dispatch', f'Release just {self.bulletin} from the local bulletins index.')
            links = ''.join(f'<a download href="{name}">Download {name}</a>' for name in self.parcels)
            files[t+'.html'] = html(t, links)
            files.update(self.parcels)
        elif k == 'ledger-brief':
            files[t+'.xlsx'] = sheet([['Depot', 'Units'], *self.records])
        elif k == 'photo-report':
            buf = BytesIO()
            self.picture(False).save(buf, 'PNG')
            files[t+'.png'] = buf.getvalue()
        elif k == 'pdf-ledger':
            files[t+'.pdf'] = self.shipping_pdf()
        elif k == 'merge-notes':
            lines = [('Approved' if (i+self.seed) % 2 == 0 else 'Draft') + ': ' + note
                     for i, note in enumerate(self.entries)]
            files[t+'.txt'] = ('\n'.join(lines)+'\n').encode()
        elif k == 'archive-selection':
            files[t+'.txt'] = ('Release files:\n' + '\n'.join(self.picked) + '\n').encode()
            files.update({'Parcels/'+name: data for name, data in self.parcels.items()})
        elif k == 'dispatch-filter':
            records = ''.join(f'<tr class="{flag}"><td>{c}</td><td>{n}</td><td>{flag}</td></tr>'
                              for c, n, flag in self.shipments)
            files[t+'.html'] = html(t, '''<button onclick="document.querySelectorAll('.Draft').forEach(r=>r.hidden=true)">Ready</button>
                <table><tr><th>Code</th><th>Units</th><th>Status</th></tr>''' + records + '</table>')
        elif k == 'slides-proof':
            files[t+'.pptx'] = self.deck()
            files['Proof.txt'] = self.proof(False).encode()
        return files

    def setup(self, cap, folder):
        cap.r._disable_key_autorepeat(cap.sid)
        t, k = self.tag, self.skill
        if k == 'archive-selection':
            cap.cmd('mkdir', '-p', ROOT+'Parcels')
        for name, data in self.assets.items():
            local = folder / name
            local.parent.mkdir(exist_ok=True, parents=True)
            local.write_bytes(data)
            cap.r._upload(cap.sid, ROOT+name, local)
        if k in CALC or k in WRITER:
            dest = 'Transfer.xlsx' if k in CALC else 'Brief.docx'
            cap.launch(['libreoffice', ROOT+dest], dest, 4)
        if k == 'download-unpack':
            cap.launch(['nautilus', DOWNLOADS], 'Downloads')
        if k in ('download-unpack', 'mail-link', 'dispatch-filter'):
            cap.launch(['google-chrome', '--no-first-run', '--start-maximized', 'file://'+ROOT+t+'.html'], t, 3)
        if k in ('mail-link', 'attachment-ledger'):
            cap.launch(['thunderbird', '-offline', '-file', ROOT+t+'.eml'], t+' dispatch', 4)
        elif k == 'ledger-brief':
            cap.launch(['libreoffice', ROOT+t+'.xlsx'], t+'.xlsx', 4)
        elif k == 'photo-report':
            cap.launch(['gimp', ROOT+t+'.png'], t+'.png', 4)
        elif k == 'pdf-ledger':
            cap.launch(['evince', ROOT+t+'.pdf'], t+'.pdf', 3)
        elif k == 'merge-notes':
            cap.launch(['code', ROOT+t+'.txt'], t+'.txt', 4)
        elif k == 'archive-selection':
            cap.launch(['nautilus', ROOT+'Parcels'], 'Parcels')
            cap.launch(['gedit', ROOT+t+'.txt'], t+'.txt', 3)
        elif k == 'slides-proof':
            cap.launch(['gedit', ROOT+'Proof.txt'], 'Proof.txt', 3)
            cap.launch(['libreoffice', ROOT+t+'.pptx'], t+'.pptx', 4)

    def _writer_matches(self, data):
        doc = Document(BytesIO(data))
        if doc.tables or [p.text for p in doc.paragraphs if p.text] != self.paragraphs(True):
            return False
        if self.skill != 'photo-report':
            return not doc.element.xpath('.//w:drawing|.//w:pict')
        refs = doc.element.xpath('.//a:blip/@r:embed')
        if len(doc.element.xpath('.//a:blip')) != 1 or len(refs) != 1 or doc.element.xpath('.//a:blip/@r:link'):
            return False
        if any(int(v) for v in doc.element.xpath('.//a:srcRect/@*')):
            return False
        return self._matches_image(doc.part.related_parts[refs[0]].blob)

    def _calc_matches(self, data):
        book = load_workbook(BytesIO(data))
        if book.sheetnames != ['Transfer']:
            return False
        tab = book.active
        expected = {(i, j): value for i, row in enumerate(self.sheet_rows(True), 1)
                    for j, value in enumerate(row, 1) if value is not None}
        return ({k: c.value for k, c in tab._cells.items() if c.value is not None} == expected
                and not tab._charts and not tab._images and not tab.merged_cells.ranges)

    def _pdf_matches(self, data):
        import fitz
        with _PDF_LOCK, fitz.open(stream=data, filetype='pdf') as doc:
            return [' '.join(page.get_text().split()) for page in doc] == self.pages

    def expected(self, stage):
        if stage not in ('initial', 'final'):
            raise ValueError('unknown stage')
        return stage

    def observe_state(self, cap):
        def get(path):
            return cap.r._guest_file(cap.sid, path)

        k, t = self.skill, self.tag
        mutable = {'Transfer.xlsx', 'Brief.docx', 'Proof.txt', t+'.png'}
        if any(get(ROOT+name) != blob for name, blob in self.assets.items() if name not in mutable):
            return 'other'
        if k in CALC or k in WRITER:
            name = 'Transfer.xlsx' if k in CALC else 'Brief.docx'
            data = get(ROOT+name)
            if not data:
                return 'other'
            if k == 'photo-report':
                picture = get(ROOT+t+'.png')
                if not picture:
                    return 'other'
                if picture == self.assets[t+'.png'] and data == self.assets[name]:
                    return 'initial'
                if not self._matches_image(picture):
                    return 'other'
            elif data == self.assets[name]:
                return 'initial'
            matches = self._calc_matches(data) if k in CALC else self._writer_matches(data)
            return 'final' if matches else 'other'
        if k == 'slides-proof':
            pdf, note = get(ROOT+t+'.pdf'), get(ROOT+'Proof.txt')
            if pdf is None and note == self.assets['Proof.txt']:
                return 'initial'
            if pdf and note and note.decode().splitlines() == self.proof(True).splitlines() and self._pdf_matches(pdf):
                return 'final'
            return 'other'
        if k == 'archive-selection':
            data = get(ROOT+'Parcels/'+t+'.zip')
            if data is None:
                return 'initial'
            return 'final' if same_archive(data, self.picked) else 'other'
        if k == 'mail-link':
            downloads = {name: data for name in self.parcels if (data := get(DOWNLOADS+name)) is not None}
            if not downloads:
                return 'initial'
            return 'final' if downloads == {self.bulletin: self.parcels[self.bulletin]} else 'other'
        downloaded = get(DOWNLOADS+t+'.zip')
        files = {name: get(DOWNLOADS+t+'/'+name) for name in self.picked}
        if downloaded is None and all(v is None for v in files.values()):
            return 'initial'
        if downloaded != self.assets[t+'.zip'] or files != self.picked:
            return 'other'
        return 'final' if set(cap.cmd('ls', '-1A', DOWNLOADS+t).splitlines()) == self.picked.keys() else 'other'
