"""Independent Impress exercises. Grade the saved PPTX, never the active UI or teacher notes."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io

from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.enum.text import MSO_AUTO_SIZE, PP_ALIGN
from pptx.util import Cm, Pt

if __package__:
    from .osworld_teacher import Unavailable
    from .osworld_teacher_tasks import ROOT
else:
    from osworld_teacher import Unavailable
    from osworld_teacher_tasks import ROOT


SKILLS = {
    'type-pair': 3, 'accent-word': 3, 'slide-fill': 3,
    'photo-layout': 2, 'align-captions': 2, 'revise-table': 2,
}
_NAMES = ('Kestrel', 'Plover', 'Petrel', 'Avocet', 'Osprey', 'Curlew', 'Puffin')
_INK = '183455'
_FONT = 'Liberation Sans'


def _box(slide, text, x, y, width, size):
    shape = slide.shapes.add_textbox(Cm(x), Cm(y), Cm(width), Cm(2))
    tf = shape.text_frame
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.word_wrap = True
    tf.text = text
    para = tf.paragraphs[0]
    para.alignment = PP_ALIGN.LEFT
    run = para.runs[0]
    run.font.name, run.font.size = _FONT, Pt(size)
    run.font.color.rgb = RGBColor.from_string(_INK)
    run.font.bold = False


def _badge(seed):
    image = Image.new('RGB', (400, 200), '#256279')
    draw = ImageDraw.Draw(image)
    draw.ellipse((50 + 30 * seed, 20, 146 + 30 * seed, 116), fill='#fac66a')
    draw.polygon([(0, 160), (125, 85), (230, 160), (340, 110), (400, 155),
                  (400, 200), (0, 200)], fill='#6fbd94')
    buf = io.BytesIO()
    image.save(buf, format='PNG')
    buf.seek(0)
    return buf


def _pixels(blob):
    # Office suites rewrite PNG metadata on export. Compare the actual pixels.
    with Image.open(io.BytesIO(blob)) as im:
        return [*im.size, hashlib.sha256(im.convert('RGBA').tobytes()).hexdigest()]


def _rgb(el):
    colors = el.xpath('./a:solidFill/a:srgbClr')
    if len(colors) == 1 and all(c.tag.endswith('}alpha') and c.get('val') == '100000' for c in colors[0]):
        return colors[0].get('val', '').upper()
    return None


def _runs(shape, kind):
    """Resolve explicit Latin character formatting across run/paragraph/list defaults.

    Return spans, not raw XML runs: Impress may split text when saving or inherit
    a whole paragraph's formatting. Missing or unresolvable styles never match.
    """
    spans = []
    for para in shape.text_frame.paragraphs:
        defaults = para._p.xpath('./a:pPr/a:defRPr') + shape._element.xpath(
            f'./p:txBody/a:lstStyle/a:lvl{para.level + 1}pPr/a:defRPr')
        for run in para.runs:
            if not run.text:
                continue
            props = run._r.xpath('./a:rPr') + defaults
            if kind == 'type-pair':
                font = next((v for el in props for v in el.xpath('./a:latin/@typeface')), '')
                size = next((int(el.get('sz')) for el in props if el.get('sz')), 0)
                style = [font.casefold(), round(size / 100, 1)]
            else:
                bold = next((el.get('b') for el in props if el.get('b') is not None), '0')
                color = next((_rgb(el) for el in props if el.xpath('./a:solidFill|./a:noFill|./a:gradFill')), None)
                style = [bold in ('1', 'true'), color]
            if spans and spans[-1][1:] == style:
                spans[-1][0] += run.text
            else:
                spans.append([run.text, *style])
    return spans


@dataclass(frozen=True)
class Case:
    skill: str
    seed: int
    domain = 'libreoffice_impress'
    recovery = False
    available = True
    limit = 32

    def __post_init__(self):
        if self.skill not in SKILLS or type(self.seed) is not int or self.seed not in range(7):
            raise ValueError('unknown Impress case')

    @property
    def prefix(self):
        return []

    @property
    def key(self):
        return f'{self.skill}-{self.seed}'

    @property
    def filename(self):
        return f'{_NAMES[self.seed]}-{self.skill}.pptx'

    @property
    def captions(self):
        return ['Field team', 'Survey area'] if not self.seed % 2 else ['Survey area', 'Field team']

    @property
    def typeface(self):
        return ('Liberation Serif', 'Liberation Mono')[self.seed % 2]

    @property
    def point_size(self):
        return (26, 24, 28)[self.seed % 3]

    @property
    def accent(self):
        return ('Review', 'Ready', 'Planned')[self.seed % 3]

    @property
    def background(self):
        return ('FFFF00', '00FFFF', 'FFFFFF')[self.seed % 3]

    @property
    def pages(self):
        return ([1], [1, 2], [2])[self.seed % 3]

    @property
    def table_values(self):
        return [['Station', 'Arrival', 'Bay'], ['East', '09:10', 'A'], ['West', '11:30', 'B']]

    @property
    def goal(self):
        station = 'West' if self.seed % 2 else 'East'
        scope = 'both slides' if len(self.pages) == 2 else f'only slide {self.pages[0]}'
        instructions = {
            'type-pair': f'Set both captions Field team and Survey area to {self.typeface}, {self.point_size} pt. Keep the heading as it is.',
            'accent-word': f'In the status line make only the word {self.accent} bold and red (#FF0000). Keep the rest of the text styling unchanged.',
            'slide-fill': f'Change the slide background on {scope} to a solid #{self.background}. Leave all other backgrounds and text unchanged.',
            'photo-layout': f'Resize the landscape image proportionally to {8 + self.seed % 3} cm wide and center it horizontally on the slide. Keep it fully inside the slide and below the heading.',
            'align-captions': f'Within their text boxes center the {self.captions[0]} paragraph and right-align the {self.captions[1]} paragraph. Leave the heading left-aligned.',
            'revise-table': f'In the {station} row of the existing table set Arrival to 14:{10 + self.seed} and Bay to D{self.seed + 1}. Keep all other table cells unchanged.',
        }
        return f'In {self.filename}, {instructions[self.skill]} Preserve all other content and save the presentation.'

    def deck(self):
        prs = Presentation()
        prs.slide_width, prs.slide_height = Cm(28), Cm(17)
        for i in range(2 if self.skill == 'slide-fill' else 1):
            slide = prs.slides.add_slide(prs.slide_layouts[6])
            fill = slide.background.fill
            fill.solid()
            fill.fore_color.rgb = RGBColor.from_string(('EAF2FA', 'F8EBD9')[i])
            _box(slide, f'{_NAMES[self.seed]} | Visit {i + 1}', 2, 1, 24, 32)
            if self.skill in ('type-pair', 'align-captions'):
                for j, text in enumerate(self.captions):
                    if self.seed % 3 == 1:
                        _box(slide, text, 1 + 14 * j, 7, 12, 20)
                    else:
                        _box(slide, text, 2, 5 + 5 * j, 24, 20)
            elif self.skill == 'accent-word':
                _box(slide, f'Status: {self.accent} for inspection', 2, 5 + self.seed % 3, 24, 24)
            elif self.skill == 'slide-fill':
                _box(slide, ('Route overview', 'Visit log')[i], 2, 7, 24, 24)
            elif self.skill == 'photo-layout':
                slide.shapes.add_picture(_badge(self.seed), Cm(19 if self.seed % 2 else 2), Cm(6), Cm(6), Cm(3))
            elif self.skill == 'revise-table':
                table = slide.shapes.add_table(3, 3, Cm(2), Cm(5 + self.seed % 3), Cm(24), Cm(7)).table
                for row, values in enumerate(self.table_values):
                    for col, text in enumerate(values):
                        table.cell(row, col).text = text
        buf = io.BytesIO()
        prs.save(buf)
        return buf.getvalue()

    def setup(self, cap, folder):
        cap.r._disable_key_autorepeat(cap.sid)
        path = folder / self.filename
        path.write_bytes(self.deck())
        guest = ROOT + self.filename
        cap.r._upload(cap.sid, guest, path)
        cap.launch(['libreoffice', guest], self.filename, 4)

    def state(self, blob):
        prs = Presentation(io.BytesIO(blob))
        state = dict(size=[round(x / Cm(1), 2) for x in (prs.slide_width, prs.slide_height)], slides=[])
        for slide in prs.slides:
            page = dict(text={}, tables=[], images=[], other=0)
            state['slides'].append(page)
            if self.skill == 'slide-fill':
                props = slide._element.xpath('./p:cSld/p:bg/p:bgPr')
                page['fill'] = _rgb(props[0]) if props else None
            for shape in slide.shapes:
                if shape.has_table:
                    page['tables'].append([[c.text for c in row.cells] for row in shape.table.rows])
                elif shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                    w, h = shape.width, shape.height
                    page['images'].append(dict(
                        image=_pixels(shape.image.blob),
                        uncropped=not any((shape.crop_left, shape.crop_right, shape.crop_top, shape.crop_bottom)),
                        proportional=abs(w - h * 2) <= Cm(.08),
                        width=abs(w - Cm(8 + self.seed % 3)) <= Cm(.08),
                        centered=abs(shape.left + w / 2 - prs.slide_width / 2) <= Cm(.08),
                        below=shape.top >= Cm(3) and shape.top + h <= prs.slide_height,
                    ))
                elif shape.has_text_frame and shape.text and shape.text not in page['text']:
                    if self.skill in ('type-pair', 'accent-word'):
                        value = _runs(shape, self.skill)
                    elif self.skill == 'align-captions':
                        value = [(p.alignment or PP_ALIGN.LEFT).name for p in shape.text_frame.paragraphs]
                    else:
                        value = True
                    page['text'][shape.text] = value
                else:
                    page['other'] += 1
        return state

    def expected(self, stage):
        if stage not in ('initial', 'final'):
            raise ValueError('unknown presentation stage')
        state = self.state(self.deck())
        if stage == 'initial':
            return state
        first = state['slides'][0]
        if self.skill == 'type-pair':
            for text in self.captions:
                first['text'][text] = [[text, self.typeface.casefold(), self.point_size]]
        elif self.skill == 'accent-word':
            first['text'][f'Status: {self.accent} for inspection'] = [
                ['Status: ', False, _INK], [self.accent, True, 'FF0000'], [' for inspection', False, _INK]]
        elif self.skill == 'slide-fill':
            for i in self.pages:
                state['slides'][i - 1]['fill'] = self.background
        elif self.skill == 'photo-layout':
            first['images'][0].update(width=True, centered=True)
        elif self.skill == 'align-captions':
            first['text'][self.captions[0]] = ['CENTER']
            first['text'][self.captions[1]] = ['RIGHT']
        elif self.skill == 'revise-table':
            first['tables'][0][1 + self.seed % 2][1:] = [f'14:{10+self.seed}', f'D{self.seed+1}']
        return state

    def observe_state(self, cap):
        blob = cap.r._guest_file(cap.sid, ROOT + self.filename)
        if not blob:
            raise Unavailable('missing presentation')
        return self.state(blob)
