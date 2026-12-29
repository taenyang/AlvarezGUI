from email import policy
from email.parser import BytesParser
from io import BytesIO
import json

import fitz
import pytest
from pptx import Presentation

from scripts import osworld_v5_multi_apps as m


class Capture:
    def __init__(self):
        self.r = self
        self.sid = 'demo'
        self.files = {}
        self.launches = []

    def _disable_key_autorepeat(self, sid):
        assert sid == self.sid

    def _upload(self, sid, dest, local):
        self.files[dest] = local.read_bytes()

    def _guest_file(self, sid, path):
        return self.files.get(path)

    def launch(self, args, match, *delay):
        assert not any('http:' in a or 'https:' in a for a in args)
        self.launches.append(args)

    def cmd(self, *args):
        if args[0] == 'mkdir':
            return ''
        assert args[:2] == ('ls', '-1A')
        return '\n'.join(p.rsplit('/', 1)[-1] for p in self.files if p.startswith(args[-1] + '/'))


def pdf(lines):
    with fitz.open() as doc:
        for line in lines:
            doc.new_page().insert_text((55, 100), line)
        return doc.tobytes()


def solve(case, files):
    k, t = case.skill, case.tag
    if k in m.CALC:
        files[m.ROOT+'Transfer.xlsx'] = m.sheet(case.sheet_rows(True))
    elif k in m.WRITER:
        doc = m.document(case.paragraphs(True))
        if k == 'photo-report':
            buf = BytesIO()
            case.picture(True).save(buf, 'PNG')
            files[m.ROOT+t+'.png'] = buf.getvalue()
            doc.add_picture(BytesIO(buf.getvalue()))
        files[m.ROOT+'Brief.docx'] = m.office(doc)
    elif k == 'download-unpack':
        files[m.DOWNLOADS+t+'.zip'] = case.assets[t+'.zip']
        files.update({m.DOWNLOADS+t+'/'+name: data for name, data in case.picked.items()})
    elif k == 'archive-selection':
        files[m.ROOT+'Parcels/'+t+'.zip'] = m.archive(case.picked)
    elif k == 'mail-link':
        files[m.DOWNLOADS+case.bulletin] = case.parcels[case.bulletin]
    elif k == 'slides-proof':
        files[m.ROOT+t+'.pdf'] = pdf(case.pages)
        files[m.ROOT+'Proof.txt'] = case.proof(True).encode()


def corrupt_output(case, files):
    k, t = case.skill, case.tag
    if k in m.CALC:
        rows = case.sheet_rows(True)
        rows[0][1] = 'Wrong header'
        files[m.ROOT+'Transfer.xlsx'] = m.sheet(rows)
    elif k in m.WRITER:
        doc = m.document(case.paragraphs(True))
        if k == 'photo-report':
            doc.add_picture(BytesIO(case.assets[t+'.png']))
        else:
            doc.paragraphs[-1].text = 'Wrong footer'
        files[m.ROOT+'Brief.docx'] = m.office(doc)
    elif k == 'download-unpack':
        files[m.DOWNLOADS+t+'/extra.txt'] = b'bad'
    elif k == 'archive-selection':
        files[m.ROOT+'Parcels/'+t+'.zip'] = m.archive(case.parcels)
    elif k == 'mail-link':
        other = next(n for n in case.parcels if n != case.bulletin)
        files[m.DOWNLOADS+other] = case.parcels[other]
    elif k == 'slides-proof':
        files[m.ROOT+t+'.pdf'] = pdf(reversed(case.pages))


@pytest.mark.parametrize('skill', m.SKILLS)
@pytest.mark.parametrize('seed', [0, 1, 6])
def test_handoff_artifacts_and_collateral_changes(tmp_path, skill, seed):
    cap, c = Capture(), m.Case(skill, seed)
    c.setup(cap, tmp_path)
    assert len(cap.launches) == 2
    assert c.observe_state(cap) == c.expected('initial') != c.expected('final')
    solve(c, cap.files)
    assert c.observe_state(cap) == c.expected('final')
    solved = dict(cap.files)
    corrupt_output(c, cap.files)
    assert c.observe_state(cap) != c.expected('final')
    cap.files = solved
    source = next(n for n in c.assets if n not in ('Transfer.xlsx', 'Brief.docx', 'Proof.txt'))
    del cap.files[m.ROOT+source]
    assert c.observe_state(cap) != c.expected('final')


def test_catalog_distinct_holdouts_and_serializable():
    cases = [m.Case(k, seed) for k in m.SKILLS for seed in range(7)]
    assert len(m.SKILLS) == 10 and set(m.SKILLS.values()) == {2}
    assert len({c.goal for c in cases}) == len({c.key for c in cases}) == 70
    for c in cases:
        assert c.domain == 'multi_apps' and not c.recovery and c.available and c.prefix == []
        assert json.loads(json.dumps([c.expected(k) for k in ('initial', 'final')])) == ['initial', 'final']
    for seed in (-1, 7, True):
        with pytest.raises(ValueError):
            m.Case('mail-link', seed)
    with pytest.raises(ValueError):
        m.Case('unknown', 0)


@pytest.mark.parametrize('seed', range(7))
def test_data_in_original_artifacts_agrees_with_tasks(seed):
    att = m.Case('attachment-ledger', seed)
    msg = BytesParser(policy=policy.default).parsebytes(att.assets[att.tag+'.eml'])
    part, = msg.iter_attachments()
    assert part.get_filename() == 'counts.txt'
    assert part.get_content().splitlines() == [f'{s}: {q} units' for s, q in reversed(att.sheet_rows(True)[1:-1])]
    source = m.Case('pdf-ledger', seed)
    with fitz.open(stream=source.assets[source.tag+'.pdf'], filetype='pdf') as doc:
        text = ' '.join(doc[0].get_text().split())
    assert 'Approved ' + ' '.join(map(str, source.sheet_rows(True)[1])) in text
    slides = m.Case('slides-proof', seed)
    deck = Presentation(BytesIO(slides.assets[slides.tag+'.pptx']))
    assert [s.shapes[0].text for s in deck.slides] == slides.pages
    assert slides.pages[-1].endswith(slides.proof(True).splitlines()[-1])
    editor = m.Case('merge-notes', seed)
    notes = editor.assets[editor.tag+'.txt'].decode().splitlines()
    assert [line[10:] for line in notes if line.startswith('Approved: ')] == editor.paragraphs(True)[1:-1]
