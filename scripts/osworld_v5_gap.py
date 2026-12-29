"""Separate V5 replacement variants for remaining Office and reopen-copy slots. No regrading."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import dataclass
import fcntl
from io import BytesIO
import json
import os
from pathlib import Path
from types import SimpleNamespace

from pptx import Presentation
from pptx.util import Cm

from alvarezgui import osworld_v5_rsi as v5
from alvarezgui.osworld_rsi import read, save
from alvarezgui.config import Settings

if __package__:
    from . import osworld_v5_impress as imp, osworld_v5_verification as check, refill_osworld_v5 as refill
else:
    import osworld_v5_impress as imp
    import osworld_v5_verification as check
    import refill_osworld_v5 as refill

rules, wave, ot, require = refill.rules, refill.wave, refill.ot, refill.require
GAP = 'ow-teacher-v5-gap03'
PORT = 9780
SKILLS = {'verification': ('reopen-copy',), 'impress': ('type-pair', 'align-captions', 'revise-table')}
NAMES = ('Cedar', 'Argon', 'Ridge', 'Birchwood', 'Falcon', 'Violet', 'Sequoia')


@dataclass(frozen=True)
class Reopen(check.Case):
    def __post_init__(self):
        super().__post_init__()
        if self.skill != 'reopen-copy':
            raise ValueError('unsupported gap skill')

    @property
    def key(self):
        return 'gap03-' + super().key

    @property
    def tag(self):
        return NAMES[self.seed]

    @property
    def note(self):
        lines = [f'Dock {self.seed + 15}', f'{self.tag} transfer', f'Case {194 + self.seed}']
        if self.seed % 2:
            lines.reverse()
        return ('\n'.join(lines) + '\n').encode()

    @property
    def goal(self):
        return (f'In Text Editor save a separate copy of {self.filename} to Desktop/{self.copy}. '
                'Preserve the original and all text. Quit Text Editor completely, including any blank '
                'window (not just the file tab). From Files reopen the saved copy in Text Editor, '
                'check that the text is unchanged and leave the reopened copy visible.')

    def _reopened(self, cap, data):
        # Require a real absence of Text Editor, not a different tab or a missing wmctrl response.
        windows = cap.windows()
        if not windows.strip():
            return 'other'
        return super()._reopened(SimpleNamespace(r=cap.r, sid=cap.sid, folder=cap.folder,
                                                 windows=lambda: windows), data)


@dataclass(frozen=True)
class Deck(imp.Case):
    def __post_init__(self):
        super().__post_init__()
        if self.skill not in SKILLS['impress']:
            raise ValueError('unsupported gap skill')

    @property
    def key(self):
        return 'gap03-' + super().key

    @property
    def filename(self):
        return NAMES[self.seed] + '-dispatch.pptx'

    @property
    def typeface(self):
        return ('DejaVu Serif', 'DejaVu Sans Mono')[self.seed % 2]

    @property
    def point_size(self):
        return (24, 26, 28)[self.seed % 3]

    @property
    def captions(self):
        names = ['Crew', 'Zone']
        return names[::-1] if self.seed % 2 else names

    @property
    def goal(self):
        if self.skill == 'type-pair':
            return (f'In {self.filename} set the font of the two captions Crew and Zone to '
                    f'{self.typeface}, {self.point_size} pt. Preserve the heading, all wording '
                    'and the rest of the slide. Save the presentation.')
        return super().goal

    def deck(self):
        prs = Presentation()
        prs.slide_width, prs.slide_height = Cm(28), Cm(17)
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        imp._box(slide, f'{NAMES[self.seed]} | Dispatch {self.seed+1}', 2, 1, 24, 32)
        if self.skill == 'revise-table':
            table = slide.shapes.add_table(3, 3, Cm(2), Cm(4 + self.seed % 3), Cm(24), Cm(8)).table
            for i, values in enumerate(self.table_values):
                for j, text in enumerate(values):
                    table.cell(i, j).text = text
        else:
            for i, text in enumerate(self.captions):
                if self.seed % 3 == 1:
                    imp._box(slide, text, 2 + 13*i, 6, 11, 20)
                else:
                    imp._box(slide, text, 2 + self.seed % 3, 5 + 5*i, 21, 20)
        # Liberation fonts are substituted on export. Use installed, round-trippable families.
        for shape in slide.shapes:
            if shape.has_text_frame:
                shape.text_frame.paragraphs[0].runs[0].font.name = 'DejaVu Sans'
        data = BytesIO()
        prs.save(data)
        return data.getvalue()


def root_for(data, name):
    require(name in SKILLS, 'unknown gap wave')
    return Path(data).resolve() / GAP / name


def _parents(data, name):
    stem = 'ow-teacher-v5-' + name
    dirs = [data / (stem + '-rules02')]
    if name == 'impress':
        dirs.insert(0, data / (stem + '-01'))
    return dirs


def parent_gap(data, name):
    """Count actual accepted terminal attempts, not snapshots that may predate worker exit."""
    counts = Counter()
    seen, bindings = set(), {}
    for parent in _parents(data, name):
        events, accepted = wave.pilot.batch.state(parent)
        dirs = sorted(parent.glob('recording/attempt-*'))
        require([d.name for d in dirs] == [e['folder'] for e in events], 'unresolved parent attempts')
        require(not any(e.get('reason') == 'review unavailable' for e in events), 'pending parent review')
        for event in accepted:
            key = (event['case']['skill'], event['case']['seed'])
            require(key not in seen and key[1] in wave.TRAIN, 'duplicate or held-out parent')
            seen.add(key)
            counts[key[0]] += 1
        bindings[parent.name] = dict(events=ot.digest(events), files={
            f: ot.sha((parent / f).read_bytes()) for f in ('plan.json', 'binding.json') if (parent/f).exists()})
        require(bindings[parent.name]['files'], 'missing parent plan')
    quotas = imp.SKILLS if name == 'impress' else check.SKILLS
    require(all(k in quotas and n <= quotas[k] for k, n in counts.items()), 'parent quota exceeded')
    return {k: quotas[k] - counts[k] for k in SKILLS[name] if counts[k] < quotas[k]}, bindings


def frozen(data, name, *, create=False):
    root = root_for(data, name)
    quota, parents = parent_gap(data, name)
    tasks = SimpleNamespace(SKILLS=quota, Case=Deck if name == 'impress' else Reopen)
    official = set(ot.ow.no_drive_tasks()) | ot.ow.DRIVE_TASKS
    require(len(official) == 368, 'changed official task set')
    directory = Settings(_env_file=('.env', 'var/osworld.env')).osworld_tasks_dir
    reserved = {ot.ow.instruction(*item.split('/'), directory=directory).strip().casefold() for item in official}
    for path in data.glob('ow-teacher-v5-*/plan.json'):
        reserved.update(item['goal'].strip().casefold() for item in read(path)['cases'])
    base = wave.to_cfs('/home/alvarez-datasets/' + wave.qc.V4)
    manifest = (base/'manifest.json').read_bytes()
    require(ot.sha(manifest) == v5.PARENT, 'changed V4 parent')
    for filename in ('episodes.jsonl', 'holdout.jsonl'):
        raw = (base/filename).read_bytes()
        require(ot.sha(raw) == json.loads(manifest)['sha256'][filename], 'changed V4 data')
        reserved.update(item['goal'].strip().casefold() for item in map(json.loads, raw.splitlines()))
    specs = []
    for skill in quota:
        for seed in (*wave.TRAIN, wave.HOLDOUT):
            case = tasks.Case(skill, seed)
            goal = case.goal.strip().casefold()
            require(goal not in reserved, 'duplicate or official instruction')
            reserved.add(goal)
            a, b = case.expected('initial'), case.expected('final')
            require(a != b, 'invalid state comparison')
            specs.append(dict(skill=skill, seed=seed, key=case.key, goal=case.goal, limit=case.limit,
                              states=ot.digest([a,b]), note=ot.sha(case.note) if name == 'verification' else None))
    modules = [rules, wave, wave.pilot, ot, imp, check, refill, refill.audit]
    paths = [Path(m.__file__) for m in modules] + [Path(__file__), Path(check.__file__).with_name('osworld_v5_file_menu.py')]
    plan = dict(version='ow-v5-gap03', wave=name, quota=quota, parents=parents, cases=specs,
                train=list(wave.TRAIN), holdout=wave.HOLDOUT, policy=v5.contract(),
                prompts=ot.digest([rules.TEACH, rules.REVIEW]), sources={p.name: ot.sha(p.read_bytes()) for p in paths})
    require(plan['policy']['teachers'] == [ot.PRIMARY, ot.BACKUP] and plan['policy']['reviewer'] == ot.REVIEWER,
            'unexpected teacher configuration')
    path = root/'plan.json'
    if not path.exists():
        require(create and not (root/'recording').exists(), 'missing gap plan')
        save(path, plan)
    require(read(path) == plan, 'changed gap sources or parent; do not mix attempts')
    return tasks


def checked(worker, root, tasks, event, tok):
    case = tasks.Case(**event['case'])
    require(case.seed in wave.TRAIN and case.skill in tasks.SKILLS, 'holdout or unplanned case')
    folder = root/'recording'/event['folder']
    require(folder.parent == root/'recording' and folder.name.startswith('attempt-'), 'invalid attempt')
    rows, audit = worker.verify(root, folder, case, tok)
    samples = worker.targets(case, rows, audit)
    require(audit['evidence'] == event['evidence'] and rows[-1]['teacher'] == event['model']
            and len(samples) == event['targets'], 'stale gap evidence')
    if case.skill == 'reopen-copy':
        states = [r['state'] for r in rows]
        require('saved' in states and 'closed' in states and states.index('saved') < states.index('closed')
                < states.index('final'), 'missing close/reopen evidence')
    return case, rows, samples, audit['evidence']


def audited(data, tok):
    """Yield only new gap rows. Caller must audit original waves separately."""
    data = Path(data).resolve()
    if not (data/GAP/'lock').is_file():
        return
    with (data/GAP/'lock').open() as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        for name in SKILLS:
            root = root_for(data, name)
            if not (root/'plan.json').exists():
                require(not (root/'recording').exists(), 'unbound gap attempts')
                continue
            tasks = frozen(data, name)
            events, passed = wave.pilot.batch.state(root)
            require([p.name for p in sorted(root.glob('recording/attempt-*'))] == [e['folder'] for e in events]
                    and not any(e.get('reason') == 'review unavailable' for e in events), 'unfinished gap review')
            rules.schedule(tasks, [], events)
            worker = rules.runner(PORT)
            for event in passed:
                yield name, *checked(worker, root, tasks, event, tok)


def collect(data, name, cfg, tok, attempts, jobs):
    root = root_for(data, name)
    tasks = frozen(data, name, create=True)
    workers = [rules.runner(PORT+i*3) for i in range(jobs)]
    for w in workers:
        w.fixtures = tasks
    def stopped():
        return any((d/'STOP').exists() for d in (root, root.parent, v5.work(data), *_parents(data, name)))
    def refresh():
        return refill.snapshot(root, tasks, tok, workers[0], [])
    todo, reviews = refresh()
    if not attempts or stopped():
        return
    for event in reviews:
        if stopped():
            return
        workers[0].retry_review(root, event, tok)
    if reviews:
        todo, reviews = refresh()
    wave.pilot.preflight(PORT, jobs, cfg.memory)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        while todo and attempts and not stopped() and wave.pilot.batch.allowed():
            work = todo[:min(attempts, jobs)]
            futures = [pool.submit(w.attempt, root, cfg, tok, c, model) for w,(c,model) in zip(workers,work)]
            wait(futures)
            todo, _ = refresh()
            results = [f.result() for f in futures]
            attempts -= len(work)
            if any(e['status'] == 'unavailable' and e['reason'] not in ('unstable input', 'teacher gateway', 'review unavailable') for e in results):
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wave', choices=SKILLS)
    parser.add_argument('--attempts', type=int, default=0, choices=range(19))
    parser.add_argument('--jobs', type=int, default=3, choices=range(1,4))
    args = parser.parse_args()
    os.umask(0o077)
    data = Path('var').resolve()
    root = root_for(data, args.wave)
    root.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        for path in (root.parent/'lock', data/f'ow-teacher-v5-{args.wave}.lock', root/'lock'):
            lock = stack.enter_context(path.open('a'))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for parent in _parents(data, args.wave):
            fcntl.flock(stack.enter_context((parent/'lock').open()), fcntl.LOCK_SH | fcntl.LOCK_NB)
        cfg, tok = ot.setup() if args.attempts else (None, ot.Tokenizer.from_file(str(ot.TOK)))
        collect(data, args.wave, cfg, tok, args.attempts, args.jobs)


if __name__ == '__main__':
    main()
