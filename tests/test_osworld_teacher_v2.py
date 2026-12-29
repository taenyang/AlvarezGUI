"""Offline acceptance and counterexamples for the V2 teacher exercises."""
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from docx import Document
from openpyxl import load_workbook

from scripts import collect_osworld_teacher as batch
from scripts.osworld_teacher_v2 import Case, ROOT, SKILLS


class Desktop:
    sid = 'unit-test'

    def __init__(self):
        self.r = self
        self.files = {}
        self.title = 'Field Operations'
        self.tree = {}

    def _disable_key_autorepeat(self, sid):
        pass

    def _upload(self, sid, path, local):
        self.files[path.removeprefix(ROOT)] = local.read_bytes()

    def _guest_file(self, sid, path):
        return self.files.get(path.removeprefix(ROOT))

    def launch(self, args, title, *rest):
        self.title = title

    def windows(self):
        return f'0x01 0 google-chrome.Google-chrome vm {self.title} - Google Chrome'

    def cmd(self, *args):
        if args[0] == 'mkdir':
            for name in args[2:]:
                self.tree[Path(name).name] = 'dir'
        if args[0] == 'mv':
            self.tree[Path(args[2]).name] = batch.ot.sha(self.files.pop(Path(args[1]).name))
        if args[0] == 'python':
            return json.dumps(self.tree)


def saved(doc):
    blob = io.BytesIO()
    doc.save(blob)
    return blob.getvalue()


def test_v2_candidates_and_reserved_are_disjoint(monkeypatch, tmp_path):
    spec = batch.V2
    monkeypatch.setattr(batch.ow, 'instruction', lambda *a, **kw: 'reserved')
    plan = batch.plan(SimpleNamespace(tasks_dir=None), spec)
    assert len(plan['cases']) == 104 and plan['quota'] == 5
    assert plan['holdout_seed'] not in plan['train_seeds']
    assert batch.progress(tmp_path, spec)['target'] == 65
    assert {c['goal'] for c in plan['cases']}.isdisjoint(
        {c['goal'] for c in batch.plan(SimpleNamespace(tasks_dir=None))['cases']})
    monkeypatch.setattr(batch.ow, 'instruction', lambda *a, **kw: plan['cases'][0]['goal'].upper())
    with pytest.raises(ValueError, match='evaluation prompt'):
        batch.plan(SimpleNamespace(tasks_dir=None), spec)
    d, k = next(batch.tasks(spec))
    events = []
    for seed in spec.seeds:
        for teacher in (batch.ot.PRIMARY, batch.ot.BACKUP):
            case, model = batch.choose(events, d, k, spec)
            assert (case.seed, model) == (seed, teacher)
            events.append(dict(domain=d, skill=k, seed=seed, status='rejected'))
    assert batch.choose(events, d, k, spec) is None
    assert batch.choose([dict(domain=d, skill=k, seed=i, status='accepted') for i in range(5)], d, k, spec) is None


def test_trial_budget(monkeypatch, tmp_path):
    from scripts import bench_osworld
    monkeypatch.setattr(bench_osworld, 'preflight', lambda *args: None)
    monkeypatch.setattr(batch, 'allowed', lambda: True)
    attempted = []

    def attempt(root, config, tok, case, model, slots):
        attempted.append(case.name)
        return {'status': 'rejected'}

    monkeypatch.setattr(batch, 'attempt', attempt)
    batch.collect(tmp_path, SimpleNamespace(memory='4G'), None, 2, batch.V2, max_attempts=3)
    assert len(set(attempted)) == len(attempted) == 3


@pytest.mark.parametrize('domain,skill', list(batch.tasks(batch.V2)))
@pytest.mark.parametrize('seed', (*batch.V2.seeds, batch.V2.holdout))
def test_terminal_state_needs_exact_edits_and_preserved_inputs(domain, skill, seed, tmp_path):
    cap = Desktop()
    case = Case(domain, skill, seed)
    assert skill in SKILLS[domain]
    case.setup(cap, tmp_path)
    start, expected = case.measure(cap, tmp_path, None)
    assert start != expected

    def passes():
        actual, target = case.measure(cap, tmp_path, None)
        assert target == expected
        return actual == target

    if domain == 'chrome':
        if skill == 'shipment':
            cap.title = f'Saved: {case.ticket}:{case.station}:{seed+3}:'
            assert not passes()
            cap.title += 'yes'
        elif skill == 'inspection':
            cap.title = f'Saved: {case.ticket}:Passed:{case.tag}'
            assert not passes()
            cap.title += f'/{case.ticket_at(case.index+1)}:Pending:'
        else:
            items = case.cards
            items.insert(0, items.pop(4))
            cap.title = 'Saved: '+'/'.join(items)
            assert not passes()
            items.insert(1, items.pop(3))
            cap.title = 'Saved: '+'/'.join(items)
        assert passes()
        cap.files['Operations.html'] += b'changed'
    elif domain == 'multi_apps':
        if skill == 'stock-report':
            src = 'Stock.xlsx'
            book = load_workbook(io.BytesIO(cap.files[src]))
            (result,) = [f'{sku}:{units}' for name, sku, units in book.active.values if name == case.tag]
        else:
            src = 'Operations.html'
            import re
            result = '/'.join(re.search(case.ticket+r' &nbsp; \| &nbsp; (B\d+) &nbsp; \| &nbsp; (RF\d+)', case.page()).groups())
        cap.files['Dispatch.txt'] = result.encode()
        assert not passes()
        cap.files['Dispatch.txt'] = case.receipt.replace('PENDING', result).encode()
        assert passes()
        cap.files[src] += b'changed'
    elif domain == 'os':
        assert cap.tree == case.files()
        if skill == 'file-handoff':
            folder = case.tag+' Review'
            cap.tree[folder] = 'dir'
            new = folder+'/'+case.ticket+'.txt'
        else:
            new, folder = case.station+'/'+case.tag+'.txt', 'Archive'
        cap.tree[new] = cap.tree.pop(case.ticket+'.txt')
        assert not passes()
        cap.tree[folder+'/Notes.txt'] = cap.tree['Notes.txt']
        assert passes()
        del cap.tree['Notes.txt']
    elif domain == 'libreoffice_calc':
        name = case.tag+'.xlsx'
        wb = load_workbook(io.BytesIO(cap.files[name]))
        for i in range(2, 6):
            wb.active[f'D{i}'] = f'=$C{i}*B{i}' if skill == 'invoice' else f'=C{i}-B{i}'
        cap.files[name] = saved(wb)
        assert not passes()
        wb.active['D6'] = '=SUM(D2:D5)' if skill == 'invoice' else '=AVERAGE(D2:D5)'
        cap.files[name] = saved(wb)
        assert passes()
        wb.active['D2'] = '=44'
        cap.files[name] = saved(wb)
        assert not passes()
        wb.active['D2'] = '=B2*C2' if skill == 'invoice' else '=C2-B2'
        wb.active['A2'] = 'Other'
        cap.files[name] = saved(wb)
    elif domain == 'libreoffice_writer':
        name = case.tag+'.docx'
        doc = Document(io.BytesIO(cap.files[name]))
        for p in doc.paragraphs:
            p.text = p.text.replace('DRAFT', case.ticket if skill == 'release-note' else 'Approved')
        cap.files[name] = saved(doc)
        assert not passes()
        if skill == 'release-note':
            doc.paragraphs[0].alignment = 1
            doc.paragraphs[0].runs[0].bold = True
        else:
            doc.add_paragraph(f'Signed: {case.tag} ({case.ticket})')
        cap.files[name] = saved(doc)
        assert passes()
        doc.paragraphs[2].text = 'Changed'
        cap.files[name] = saved(doc)
    else:
        name = case.tag+'.txt'
        lines = cap.files[name].decode().splitlines()
        if skill == 'clean-roster':
            lines.pop(2)
            lines.sort()
            lines.insert(0, 'Team: '+case.tag)
        else:
            lines.pop(2)
            lines = [x.replace('TBD', case.ticket) for x in lines]+['Zone: '+case.station]
        cap.files[name] = '\n'.join(lines).encode()
        assert passes()
        cap.files[name] += b'\nextra'
    assert not passes()
