from io import BytesIO
import json
from types import SimpleNamespace
from unittest.mock import Mock
from zipfile import ZipFile

import fitz
import pytest

from scripts import osworld_v5_file_menu as files, osworld_v5_verification as verify


def desktop(tmp_path, case):
    disk = {}
    runtime = Mock()
    runtime._guest_file.side_effect = lambda sid, name: disk.get(name)
    runtime._upload.side_effect = lambda sid, name, path: disk.update({name: path.read_bytes()})
    cap = SimpleNamespace(sid='case', folder=tmp_path, r=runtime, launch=Mock(), windows=Mock(return_value=''))
    case.setup(cap, tmp_path)
    cap.launch.assert_called()
    assert case.observe_state(cap) == case.expected('initial')
    return cap, disk


def trace(cap, actions):
    (cap.folder / 'steps.jsonl').write_text('\n'.join(json.dumps(dict(state=s, action={'type': a}))
                                                        for s, a in actions))


def save(obj):
    stream = BytesIO()
    obj.save(stream)
    return stream.getvalue()


def test_distinct_skill_quotas_and_holdouts():
    goals = set()
    keys = set()
    for module, quota in [(files, 8), (verify, 6)]:
        assert sum(module.SKILLS.values()) == quota
        for k in module.SKILLS:
            for seed in range(7):
                case = module.Case(k, seed)
                assert case.key not in keys and case.goal not in goals
                assert not case.prefix and case.available and not case.recovery and case.limit <= 32
                goals.add(case.goal)
                keys.add(case.key)
            for bad in (-1, 7, False):
                with pytest.raises(ValueError):
                    module.Case(k, bad)


def pdf(lines):
    with fitz.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 72), '\n'.join(lines))
        return doc.tobytes()


@pytest.mark.parametrize('seed', (0, 1, 6))
@pytest.mark.parametrize('skill', files.SKILLS)
def test_check_saved_file_and_preserve_source(tmp_path, skill, seed):
    case = files.Case(skill, seed)
    cap, disk = desktop(tmp_path, case)
    output = files.ROOT + case.output
    source = files.ROOT + case.source
    if skill == 'context-save':
        disk[output] = disk[files.ROOT + 'sample.png']
        assert case.observe_state(cap) != 'final'
        trace(cap, [('initial', 'right_click')])
        wrong = disk[files.ROOT + 'alternate.png']
        correct = disk[files.ROOT + 'sample.png']
    elif skill == 'export-pdf':
        wrong = pdf(case.lines[:-1])
        correct = pdf(case.lines)
    elif skill == 'file-open':
        disk[output] = disk[source]
        assert case.observe_state(cap) != 'final'
        del disk[output]
        cap.windows.return_value = case.source + ' - LibreOffice Writer'
        assert case.observe_state(cap) == 'opened'
        trace(cap, [('opened', 'hotkey')])
        wrong = disk[files.ROOT + 'Welcome.docx']
        correct = files._document(case.lines)
    else:
        wrong = disk[source] + b'extra'
        correct = disk[source]
    disk[output] = wrong
    assert case.observe_state(cap) != 'final'
    disk[output] = correct
    assert case.observe_state(cap) == case.expected('final')
    disk[source] = b'changed'
    assert case.observe_state(cap) != 'final'


def test_text_save_close_reopen(tmp_path):
    case = verify.Case('reopen-copy', 0)
    cap, disk = desktop(tmp_path, case)
    disk[files.ROOT + case.copy] = case.note
    cap.windows.return_value = 'gedit.Gedit user ' + case.copy
    assert case.observe_state(cap) == 'saved'
    trace(cap, [('saved', 'hotkey')])
    cap.windows.return_value = 'gedit.Gedit user Something else'
    assert case.observe_state(cap) != 'closed'
    cap.windows.return_value = 'org.gnome.Nautilus Desktop'
    assert case.observe_state(cap) == 'closed'
    trace(cap, [('saved', 'hotkey'), ('closed', 'double_click')])
    cap.windows.return_value = 'gedit.Gedit user ' + case.copy
    assert case.observe_state(cap) == 'final'
    disk[files.ROOT + case.copy] = b'bad'
    assert case.observe_state(cap) != 'final'


def cached_formula(book, amount):
    source = BytesIO(save(book))
    result = BytesIO()
    with ZipFile(source) as old, ZipFile(result, 'w') as new:
        for name in old.namelist():
            blob = old.read(name)
            if name == 'xl/worksheets/sheet1.xml':
                blob = blob.replace(b'</f><v></v>', f'</f><v>{amount}</v>'.encode())
            new.writestr(name, blob)
    return result.getvalue()


@pytest.mark.parametrize('seed', (0, 1, 6))
def test_correct_formula_and_actual_calculated_value(tmp_path, seed):
    case = verify.Case('check-sum', seed)
    cap, disk = desktop(tmp_path, case)
    path = files.ROOT + case.filename
    book = case.workbook()
    total = sum(case.amounts)
    book.active[case.result] = total
    disk[path] = save(book)
    assert case.observe_state(cap) != 'final'
    book.active[case.result] = case.formula
    disk[path] = cached_formula(book, total - 1)
    assert case.observe_state(cap) != 'final'
    disk[path] = cached_formula(book, total)
    assert case.observe_state(cap) == 'final'
    book.active['A1'] = 'Unrelated edit'
    disk[path] = cached_formula(book, total)
    assert case.observe_state(cap) != 'final'


@pytest.mark.parametrize('seed', (0, 1, 6))
def test_all_slides_graded(tmp_path, seed):
    case = verify.Case('audit-titles', seed)
    cap, disk = desktop(tmp_path, case)
    path = files.ROOT + case.filename
    deck = case.deck()
    for slide in deck.slides:
        slide.shapes[0].text_frame.paragraphs[0].runs[0].font.bold = True
    disk[path] = save(deck)
    assert case.observe_state(cap) == 'final'
    deck.slides[1].shapes[1].text_frame.paragraphs[0].runs[0].font.bold = True
    disk[path] = save(deck)
    assert case.observe_state(cap) != 'final'
    deck.slides[1].shapes[1].text_frame.paragraphs[0].runs[0].font.bold = False
    deck.slides[2].shapes[0].text_frame.paragraphs[0].runs[0].font.bold = False
    disk[path] = save(deck)
    assert case.observe_state(cap) != 'final'
