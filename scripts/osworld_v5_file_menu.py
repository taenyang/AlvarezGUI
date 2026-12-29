"""Original local file-menu exercises. Inspect saved content and immutable sources."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
from zipfile import BadZipFile

from docx import Document
from PIL import Image, ImageDraw
from pypdf import PdfReader
from pypdf.errors import PdfReadError

if __package__:
    from .osworld_teacher_tasks import ROOT
else:
    from osworld_teacher_tasks import ROOT


SKILLS = dict.fromkeys(('file-open', 'context-save', 'export-pdf', 'save-conflict'), 2)
_NAMES = ('Lupin', 'Basil', 'Orchid', 'Crocus', 'Rose', 'Laurel', 'Poppy')


def _document(lines):
    doc = Document()
    for line in lines:
        doc.add_paragraph(line)
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _badge(index):
    im = Image.new('RGB', (280, 165), '#1d4b71')
    draw = ImageDraw.Draw(im)
    left = 16 + 22 * index
    draw.rectangle((left, 24, left + 78, 141), fill='#fdbf4b')
    draw.ellipse((left + 39, 80, left + 100, 141), fill='#80cfbc')
    buf = BytesIO()
    im.save(buf, format='PNG')
    return buf.getvalue()


def _trace(cap):
    # Read only the completed actions in THIS capture. Never inspect unexecuted proposals.
    path = Path(cap.folder) / 'steps.jsonl'
    if not path.is_file():
        return []
    with path.open() as stream:
        return list(map(json.loads, stream))


@dataclass(frozen=True)
class Case:
    skill: str
    seed: int
    recovery = False
    available = True
    limit = 32

    def __post_init__(self):
        if self.skill not in SKILLS or type(self.seed) is not int or self.seed not in range(7):
            raise ValueError('unknown file-menu variant')

    @property
    def key(self):
        return f'{self.skill}-{self.seed}'

    @property
    def prefix(self):
        return []

    @property
    def domain(self):
        return {'context-save': 'chrome', 'save-conflict': 'os'}.get(self.skill, 'libreoffice_writer')

    @property
    def tag(self):
        return _NAMES[self.seed]

    @property
    def source(self):
        ext = {'context-save': 'html', 'save-conflict': 'txt'}.get(self.skill, 'docx')
        return f'{self.tag}-draft.{ext}'

    @property
    def output(self):
        ext = {'file-open': 'docx', 'context-save': 'png', 'export-pdf': 'pdf', 'save-conflict': 'txt'}[self.skill]
        return f'{self.tag}-release.{ext}'

    @property
    def lines(self):
        details = [f'Cart {51+self.seed}', f'Zone {17+self.seed}', 'Ready for collection']
        if self.seed % 2:
            details.reverse()
        return [f'{self.tag} dispatch log', *details]

    @property
    def goal(self):
        if self.skill == 'context-save':
            return (f'On the open local catalog page, right-click the image labeled {self.tag} and use '
                    f'Save image as to save it as {self.output} on the Desktop. Do not modify the source files.')
        if self.skill == 'save-conflict':
            return (f'In Text Editor use Save As to replace the stale Desktop/{self.output} with the exact '
                    f'contents of the open {self.source}. Confirm the overwrite. Keep the original unchanged.')
        if self.skill == 'file-open':
            return (f'In Writer use File > Open to open Desktop/{self.source}. Save a separate Word copy '
                    f'as Desktop/{self.output}. Preserve all paragraphs and both original documents.')
        return (f'In Writer export the open {self.source} as a one-page PDF named {self.output} on the '
                'Desktop. Keep all text in order and leave the Word original unchanged.')

    def assets(self):
        if self.skill == 'save-conflict':
            return {self.source: ('\n'.join(self.lines) + '\n').encode(), self.output: b'Obsolete dispatch\n'}
        if self.skill == 'context-save':
            images = [(self.tag, 'sample.png'), ('Sorrel', 'alternate.png')]
            if self.seed % 2:
                images.reverse()
            page = (f'<!doctype html><title>{self.tag} catalog</title><style>body{{font:26px sans-serif;'
                    'padding:80px}figure{display:inline-block}</style><h1>Badge catalog</h1>' + ''.join(
                        f'<figure><img src="{src}"><figcaption>{name}</figcaption></figure>' for name, src in images))
            return {self.source: page.encode(), 'sample.png': _badge(self.seed), 'alternate.png': _badge(7-self.seed)}
        files = {self.source: _document(self.lines)}
        if self.skill == 'file-open':
            files['Welcome.docx'] = _document(['Dispatch library', 'The drafts are on the Desktop.'])
        return files

    def setup(self, cap, folder):
        cap.r._disable_key_autorepeat(cap.sid)
        # Bind to the exact bytes uploaded; DOCX archive timestamps vary between builds.
        files = self.assets()
        cap.v5_originals = files
        for name, data in files.items():
            path = folder / name
            path.write_bytes(data)
            cap.r._upload(cap.sid, ROOT + name, path)
        if self.domain == 'chrome':
            cap.launch(['google-chrome', '--no-first-run', '--start-maximized', 'file://' + ROOT + self.source],
                       self.tag + ' catalog', 3)
        elif self.domain == 'os':
            cap.launch(['gedit', ROOT + self.source], self.source, 3)
        else:
            name = 'Welcome.docx' if self.skill == 'file-open' else self.source
            cap.launch(['libreoffice', ROOT + name], name, 4)

    def _matches(self, blob, cap):
        if self.skill == 'save-conflict':
            return blob == cap.v5_originals[self.source]
        if self.skill == 'context-save':
            return (blob == cap.v5_originals['sample.png']
                    and any(r['action']['type'] == 'right_click' for r in _trace(cap)))
        if self.skill == 'file-open':
            doc = Document(BytesIO(blob))
            return (not doc.tables and not doc.inline_shapes and [p.text for p in doc.paragraphs] == self.lines
                    and any(r['state'] == 'opened' for r in _trace(cap)))
        if not blob.startswith(b'%PDF-'):
            return False
        reader = PdfReader(BytesIO(blob))
        return (not reader.is_encrypted and len(reader.pages) == 1
                and reader.pages[0].extract_text().split() == ' '.join(self.lines).split())

    def observe_state(self, cap):
        for name, data in cap.v5_originals.items():
            if name != self.output and cap.r._guest_file(cap.sid, ROOT + name) != data:
                return 'source changed'
        result = cap.r._guest_file(cap.sid, ROOT + self.output)
        if result == cap.v5_originals.get(self.output):
            if self.skill == 'file-open' and any(self.source in line and 'Writer' in line
                                                  for line in cap.windows().splitlines()):
                return 'opened'
            return 'initial'
        if not result:
            return 'other'
        try:
            return 'final' if self._matches(result, cap) else 'other'
        except (OSError, ValueError, KeyError, BadZipFile, PdfReadError):
            return 'other'

    def expected(self, stage):
        if stage not in ('initial', 'final'):
            raise ValueError('unknown file-menu stage')
        return stage
