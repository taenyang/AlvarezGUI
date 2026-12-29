"""Offline contract tests for the office wave. No VM, model, or official examples."""
import io
from types import SimpleNamespace

import pytest
from pptx import Presentation

from scripts import collect_osworld_v4 as runner
from scripts.osworld_teacher_v4 import Case, ROOT, RECOVERY
from scripts import osworld_v4_long as long_wave


class Desktop:
    def __init__(self):
        self.files = {}
        self.title = 'Field desk'
        self.sid = 'test'
        self.r = self

    def _disable_key_autorepeat(self, sid):
        assert sid == self.sid

    def _upload(self, sid, path, source):
        self.files[path] = source.read_bytes()

    def _guest_file(self, sid, path):
        return self.files[path]

    def launch(self, argv, match, settle):
        assert argv[0] in ('gedit','libreoffice','google-chrome')
        assert argv[-1].removeprefix('file://') in self.files

    def windows(self):
        return '0 0 google-chrome.Google-chrome machine '+self.title+' - Google Chrome'


def content(doc):
    stream = io.BytesIO()
    doc.save(stream)
    return stream.getvalue()


def test_office_wave_unique_goals_and_bounds(monkeypatch):
    monkeypatch.setattr(runner.batch.ow, 'instruction', lambda *args, **kw: 'not a training prompt')
    plan = runner.batch.plan(SimpleNamespace(tasks_dir=None),runner.WAVE)
    assert len({c['goal'] for c in plan['cases']}) == 154
    assert len(RECOVERY) == 5 and plan['holdout_seed'] not in plan['train_seeds']
    for c in plan['cases']:
        task = Case(c['domain'],c['skill'],c['seed'])
        assert task.limit == 50 and 0 < task.index < len(task.records)-1
        if task.domain == 'multi_apps':
            assert len(task.lines) >= 3
            if task.skill == 'route-brief':
                assert task.lines[1].startswith(task.records[task.index+1][0])
            if task.skill == 'price-check':
                assert task.lines[2].startswith(task.records[task.index-1][0])
    with pytest.raises(ValueError):
        Case('multi_apps','route-brief',11)
    with pytest.raises(ValueError):
        Case('chrome','stock-audit',0)


@pytest.mark.parametrize('domain,skill',list(runner.batch.tasks(runner.WAVE)))
@pytest.mark.parametrize('seed',[0,4,9,10])
def test_fixture_requires_complete_result_and_no_collateral_edits(tmp_path,domain,skill,seed):
    cap = Desktop()
    task = Case(domain,skill,seed)
    task.setup(cap,tmp_path)
    def passed():
        actual,expected = task.measure(cap,tmp_path,None)
        return actual == expected
    assert not passed()
    if domain == 'multi_apps':
        name = ROOT+task.tag+'.txt'
        cap.files[name] = '\n'.join(task.lines[:-1]).encode()
        assert not passed()
        cap.files[name] = ('\n'.join(task.lines)+'\n').encode()
        assert passed()
        cap.files[ROOT+task.source_name] += b'changed'
    elif domain == 'libreoffice_calc':
        name = ROOT+task.tag+'.xlsx'
        book = task.workbook(True)
        cap.files[name] = content(book)
        assert passed()
        if skill == 'repair-ledger':
            book.active['D3'] = book.active['C3'].value * book.active['B3'].value
        elif skill == 'sort-orders':
            book.active['A2'] = book.active['A3'].value
        elif skill == 'weekly-stats':
            book.active['B10'] = '=MAX(B2:B6)'
        else:
            book.active['D8'] = None
        cap.files[name] = content(book)
    elif domain == 'libreoffice_impress':
        name = ROOT+task.tag+'.pptx'
        deck = Presentation()
        for title in task.final_titles:
            slide = deck.slides.add_slide(deck.slide_layouts[5]);slide.shapes.title.text = title
        cap.files[name] = content(deck)
        assert passed()
        deck.slides[0].shapes.title.text = 'wrong'
        cap.files[name] = content(deck)
    else:
        values = task.form()[2]
        cap.title = 'Recorded: '+'/'.join(values)
        assert passed()
        cap.title = 'Recorded: '+'/'.join(['changed',*values[1:]])
    assert not passed()


@pytest.mark.parametrize('domain,skill', [(d,k) for d,skills in long_wave.SKILLS.items() for k in skills])
@pytest.mark.parametrize('seed',[0,5,10])
def test_long_wave_requires_all_records(tmp_path,domain,skill,seed):
    cap = Desktop()
    task = long_wave.Case(domain,skill,seed)
    task.setup(cap,tmp_path)
    def passed():
        actual,expected = task.measure(cap,tmp_path,None)
        return actual == expected
    assert not passed()
    if domain == 'multi_apps':
        name = ROOT+task.tag+'.txt'
        assert len(task.lines) >= 9
        cap.files[name] = '\n'.join(task.lines).encode()
        assert passed()
        cap.files[name] = '\n'.join(task.lines[:3]+task.lines[4:]).encode()
    else:
        assert len(list(task.slips())) == 3
        values = task.form()[2]
        assert len(values) >= 9
        cap.title = 'Recorded: '+'/'.join(values)
        assert passed()
        cap.title = 'Recorded: '+'/'.join(values[:-1])
    assert not passed()


def test_progress_counts_only_reviewed_and_never_schedules_holdout(tmp_path):
    ot = runner.ot
    domain, skill = 'libreoffice_calc','repair-ledger'
    for i in range(19):
        d = tmp_path/'recording'/f'attempt-{i:032x}'
        event = dict(status='rejected',domain=domain,skill=skill,seed=i//2,folder=d.name,reason='terminal mismatch')
        if i==18:
            event.update(status='accepted',steps=18)
            ot.save(d/'review.json',{'steps':[{'label':'recovery'}]+[{'label':'keep'}]*17})
        ot.save(d/'event.json',event)
    report,options = runner.progress(tmp_path)
    assert report['target']==70 and report['accepted']==1 and report['missing'][skill]==4
    assert report['labels']['recovery']==1 and report['full_history_rows']==2
    assert report['recovery_scenarios']==1 and report['long_episodes']==1
    assert report['exhausted']==[skill] and not report['complete']
    assert all(c.skill!=skill and c.seed in runner.WAVE.seeds for c,_ in options)
