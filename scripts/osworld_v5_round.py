"""RSI recording and memory assembly over frozen desktop waves, without editing their sources."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
import fcntl
import json
from pathlib import Path
import shutil
import tempfile

from alvarezgui import osworld_v5_rsi as v5, osworld_quality as qc, osworld_rsi as ow, working_memory as wm
from alvarezgui.config import Settings
from alvarezgui.policy_training import validate_rows
from alvarezgui.h800_launcher import to_cfs

if __package__:
    from . import refill_osworld_v5 as refill, preview_osworld_memory as memory
else:
    import refill_osworld_v5 as refill
    import preview_osworld_memory as memory

wave, ot, rules = refill.wave, refill.ot, refill.rules
require = qc.require


def check_policy():
    policy = v5.contract()
    require(policy['teachers'] == [ot.PRIMARY, ot.BACKUP] and policy['reviewer'] == ot.REVIEWER
            and policy['attempts_per_seed'] == 2 and policy['min_failed_seeds'] <= len(wave.TRAIN),
            'recording strategy changed; freeze a new desktop policy')
    require(sum(v5.QUOTAS.values()) == 100 and memory.PARENT == policy['parent'], 'invalid V5 parent or quota')
    return policy


@contextmanager
def sources(data, names, *, recording=False):
    # Same locks as the legacy and rules02 CLIs. Never compete for the same VM slots.
    with ExitStack() as stack:
        def lock(path, write=False):
            f = stack.enter_context(path.open('a' if write else 'r'))
            fcntl.flock(f, (fcntl.LOCK_EX if write else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        lock(wave.PARENT / 'lock')
        for name in sorted(names):
            parent, root = v5.folders(data, name)
            if recording:
                lock(data / ('ow-teacher-v5-' + name + '.lock'), True)
                root.mkdir(exist_ok=True)
            if name not in v5.NEW:
                lock(parent/'lock')
            if root.exists():
                lock(root/'lock', recording)
        yield


def prepare(data, name, tok, *, create=False):
    parent, root = v5.folders(data, name)
    tasks = wave.catalog(name)
    if name in v5.NEW:
        # Only the RSI process adds catalogs; the pinned V4/V5 scripts remain unchanged.
        wave.WAVES[name] = (v5.QUOTAS[name], v5.NEW[name])
        require(create or (root/'plan.json').is_file(), 'missing specialist plan')
        config = Settings(_env_file=('.env', 'var/osworld.env'))
        plan = wave.freeze(root, type('Config', (), {'tasks_dir': config.osworld_tasks_dir}), name, tasks)
        binding = dict(plan=ot.digest(plan), rules=ot.sha(Path(rules.__file__).read_bytes()),
                       prompts=ot.digest([rules.TEACH, rules.REVIEW]), policy=check_policy())
        if create and not (root/'binding.json').exists():
            require(not (root/'recording').exists(), 'missing rules binding')
            ot.save(root/'binding.json', binding)
        require(ot.read(root/'binding.json') == binding, 'changed recording policy')
        prior = []
    else:
        require(create or (root/'binding.json').is_file(), 'missing refill binding')
        prior = refill.bind(parent, root, name, tok)
    return tasks, prior


class DesktopCapture(ot.Capture):
    """Adapt the window lookup only; leave the frozen launch command and fixture intact."""

    def launch(self, args, match, settle=2):
        if len(args) == 2 and args[0] == 'gimp' and match == Path(args[1]).name and match.endswith('.png'):
            match = f'[{Path(match).stem}] (imported)'
        return super().launch(args, match, settle)


def recording_worker(port, tasks):
    worker = rules.runner(port)
    worker.fixtures = tasks
    perform = worker.perform

    def capture(case, cap, folder, model, tok):
        if case.skill == 'photo-report':
            cap = DesktopCapture(cap.r, cap.sid, cap.folder)
        return perform(case, cap, folder, model, tok)

    worker.perform = capture
    return worker


def drain(futures, refresh):
    # An exception in one clone must not hide completed siblings from the progress snapshot.
    wait(futures)
    pending, _ = refresh()
    return [future.result() for future in futures], pending


def record(data, state, name, jobs, attempts):
    require(state['status'] == 'DIAGNOSED' and state['contract'] == check_policy(), 'stale or closed V5 round')
    require(1 <= jobs <= 6 and 1 <= attempts <= 40, 'recording limits')
    require(not (v5.work(data)/'STOP').exists(), 'paused; resume explicitly')
    progress = {w['key']: w for w in v5.status(data)['waves']}
    order = [name] if name else state['priority']
    name = next((k for k in order if k in state['priority'] and not progress[k]['stopped']
                 and (progress[k]['accepted'] < progress[k]['target'] or progress[k]['pending'])), None)
    require(name, 'no eligible recording wave')
    require(data == Path('var').resolve(), 'desktop template workspace mismatch')
    with sources(data, [name], recording=True):
        root = v5.folders(data, name)[-1]
        config, tok = ot.setup()
        tasks, prior = prepare(data, name, tok, create=True)
        workers = [recording_worker(wave.WAVES[name][1] + i*3, tasks) for i in range(jobs)]
        def stopped():
            return (root/'STOP').exists() or (v5.work(data)/'STOP').exists()
        def refresh():
            return refill.snapshot(root, tasks, tok, workers[0], prior)
        pending, reviews = refresh()
        for event in reviews:
            if stopped():
                return
            workers[0].retry_review(root, event, tok)
        if reviews:
            pending, _ = refresh()
        if not pending or stopped():
            return
        wave.pilot.preflight(wave.WAVES[name][1], jobs, config.memory)
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            while pending and attempts and not stopped() and wave.pilot.batch.allowed():
                work = pending[:min(attempts, jobs)]
                futures = [pool.submit(w.attempt, root, config, tok, case, model)
                           for w, (case, model) in zip(workers, work)]
                results, pending = drain(futures, refresh)
                attempts -= len(work)
                if any(e['status'] == 'unavailable' and e['reason'] not in
                       ('teacher gateway', 'review unavailable', 'unstable input') for e in results):
                    break


def audited(data, tok):
    """Recompute accepted decisions from both partitions, not progress counters or copied rows."""
    roots = {'pilot': wave.PARENT.resolve()}
    roots.update({k: v5.folders(data, k)[0] for k in wave.WAVES if k not in v5.NEW})
    refill.audit.audit(roots, tok)
    goals, seen = {}, set()
    for name, path in roots.items():
        refill.audit.claim(ot.read(path/'plan.json')['cases'], goals, name)
    for name in v5.QUOTAS:
        groups = []
        if name == 'pilot':
            selected, _ = wave.pilot.selection(wave.pilot.batch.state(roots[name])[0])
            groups.append((roots[name], wave.pilot, selected))
        else:
            parent, root = v5.folders(data, name)
            if name in v5.NEW and not root.exists():
                continue
            tasks = wave.catalog(name)
            if name not in v5.NEW:
                groups.append((parent, wave.runner(wave.WAVES[name][1]),
                               [(tasks.Case(**e['case']), e) for e in wave.pilot.batch.state(parent)[1]]))
            if (root/'binding.json').is_file():
                tasks, prior = prepare(data, name, tok)
                if name in v5.NEW:
                    refill.audit.claim(ot.read(root/'plan.json')['cases'], goals, name)
                events, accepted = wave.pilot.batch.state(root)
                require(sorted(p.name for p in (root/'recording').glob('attempt-*')) == [e['folder'] for e in events],
                        'unresolved refill attempt')
                require(not any(e.get('reason') == 'review unavailable' for e in events), 'pending review')
                rules.schedule(tasks, prior, events)
                groups.append((root, rules.runner(wave.WAVES[name][1]),
                               [(tasks.Case(**e['case']), e) for e in accepted]))
            else:
                require(not (root/'recording').exists(), 'unbound recording')
        for path, worker, selected in groups:
            for case, event in selected:
                require(case.key not in seen, 'duplicate case across batches')
                seen.add(case.key)
                folder = path / 'recording' / event['folder']
                require(folder.parent == path/'recording' and folder.name.startswith('attempt-'), 'invalid folder')
                rows, audit = worker.verify(path, folder, case, tok)
                samples = worker.targets(case, rows, audit)
                require(event['evidence'] == audit['evidence'] and len(samples) == event['targets']
                        and event['model'] == rows[-1]['teacher'], 'stale evidence')
                yield name, case, rows, samples, audit['evidence']


def memory_rows(case, rows, samples, tok):
    # Prefix steps are context only. They must not introduce a hidden teacher write.
    n = len(case.prefix)
    require(len(rows) == n + len(samples) and all(r['context_only'] and r['action'] == a
            and r['memory'] == r['memory_update'] == {} for r, a in zip(rows[:n], case.prefix)), 'bad prefix')
    targets, steps = [], []
    for (target, _), step in zip(samples, rows[n:], strict=True):
        require(not step['context_only'] and step['step_id'] == target['step_id'], 'supervised prefix')
        targets.append(target)
        steps.append(dict(step, episode_id=target['episode_id'], id=target['id']))
    return memory.derive(targets, steps, tok, prefix=case.prefix)


def assemble(data, dest, *, complete=False, control=False):
    check_policy()
    version = v5.CONTROL if control else v5.VERSION
    require(not dest.exists(), 'candidate already exists')
    if complete and not control:
        require(v5.status(data)['ready'], 'V5 not complete')
    tok = ot.Tokenizer.from_file(str(ot.TOK))
    parent = Path('/home/alvarez-datasets') / qc.V4
    source = to_cfs(str(parent))
    manifest = (source/'manifest.json').read_bytes()
    require(qc.sha(manifest) == v5.PARENT, 'wrong V4 replay')
    originals = qc.verify_release(qc.V4, source, image_root=parent)
    blob = (source/'steps.jsonl').read_bytes()
    require(qc.sha(blob) == json.loads(manifest)['sha256']['steps.jsonl'], 'replay drift')
    rows = memory.derive(originals, map(json.loads, blob.splitlines()), tok)
    replay = len(rows)
    require(replay == 2484, 'incomplete V4 replay')
    counts, skill_rows, evidence = Counter(), Counter(), {}
    masked = 0
    if not control:
        with sources(data, set(v5.QUOTAS) - {'pilot'}):
            for name, case, steps, samples, key in audited(data, tok):
                items = memory_rows(case, steps, samples, tok)
                rows.extend(items)
                skill_rows[case.skill] += len(items)
                counts[name] += 1
                masked += len(case.prefix)
                evidence[items[0]['episode_id']] = dict(review=key, context_steps=len(case.prefix), wave=name)
        require(all(counts[k] <= n for k, n in v5.QUOTAS.items()), 'over quota')
        require(all(n <= v5.contract()['max_rows_per_skill'] for n in skill_rows.values()), 'skill row cap')
        require(not complete or counts == v5.QUOTAS, 'incomplete verified quotas')
    require(len({r['id'] for r in rows}) == len(rows), 'duplicate target')
    validate_rows(rows, wm.DESKTOP_FORMAT, 'sft')
    report = dict(dataset_version=version, preview=not complete, complete=complete, parent=v5.PARENT,
                  replay_rows=replay, new_episodes=sum(counts.values()), new_rows=len(rows)-replay,
                  rows=len(rows), masked_steps=masked, writes=sum(bool(r['memory_update']) for r in rows),
                  waves=counts, skill_rows=skill_rows, contract=v5.contract())
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        out = Path(temp)/'bundle'
        out.mkdir()
        if complete:
            (out/'images').mkdir()
            for row in rows:
                path = Path(row['image'])
                if path.is_relative_to(parent):
                    path = source/path.relative_to(parent)
                digest = row['image_sha256']
                rel = Path('images') / (digest + '.png')
                if not (out/rel).exists():
                    require(qc.sha(path.read_bytes()) == digest, 'image drift')
                    shutil.copyfile(path, out/rel)
                row['image'] = str(parent.parent/version/rel)
        train = 'train.jsonl' if complete else 'targets.jsonl'
        (out/train).write_text(''.join(ot.compact(row)+'\n' for row in rows))
        ow.save(out/'qc.json', report)
        ow.save(out/'evidence.json', evidence)
        ow.save(out/'manifest.json', dict(dataset_version=version, output_format=wm.DESKTOP_FORMAT,
                schema_version='desktop-sft-v1', memory_profile=wm.PATCH, sample_count=len(rows),
                sha256={f: qc.sha((out/f).read_bytes()) for f in (train, 'qc.json', 'evidence.json')}))
        out.rename(dest)
    return report
