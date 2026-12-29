"""Isolated V5 recovery/feasibility pilot. No publishing, training or evaluation."""
from __future__ import annotations

import argparse
import base64
from contextlib import contextmanager
from dataclasses import asdict, replace
import fcntl
import io
import json
import os
from pathlib import Path
import tempfile
import time
import uuid

from PIL import Image
from alvarezgui import osworld_quality as qc
from alvarezgui.policy_training import validate_rows
from alvarezgui.rsi_review import save_evidence, episode_evidence

if __package__:
    from . import osworld_teacher_v5 as fixtures, collect_osworld_teacher as batch
    from .bench_osworld import preflight
else:
    import osworld_teacher_v5 as fixtures
    import collect_osworld_teacher as batch
    from bench_osworld import preflight

ot = batch.ot
PORT = 9571


@contextmanager
def desktop(root, folder, config):
    preflight(PORT, 1, config.memory)
    if (root / 'STOP').exists() or not batch.allowed():
        raise ot.Unavailable('desktop busy or stopped')
    sid = 'owteach-' + uuid.uuid4().hex[:16]
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        runtime = ot.OsworldRuntime(replace(config, state_dir=Path(tmp), port_base=PORT, capacity=1))
        name = runtime._container_name(sid)
        volumes = set()
        try:
            runtime.create(sid, reference_timing=True)
            if sid not in runtime.restored or sid in runtime._desktops:
                raise ot.Unavailable('template mismatch')
            volumes = set(runtime._docker('inspect', '-f', '{{range .Mounts}}{{if eq .Type "volume"}} {{.Name}}{{end}}{{end}}', name).stdout.split())
            yield ot.Capture(runtime, sid, folder)
        finally:
            try:
                if sid in runtime._sandboxes:
                    runtime.destroy(sid)
                if (runtime._docker('ps', '-aq', '--filter', 'name=' + name + '$').stdout.strip()
                        or volumes.intersection(runtime._docker('volume', 'ls', '-q').stdout.split())):
                    raise ot.Unavailable('cleanup failed')
                ot.save(folder / 'cleanup.json', dict(sid=sid, removed=True, volumes=len(volumes)))
            except Exception:
                (root / 'STOP').touch()
                raise
            finally:
                runtime._session.close()


def execute(cap, action):
    reply = cap.r.execute(cap.sid, action)
    if reply['done'] or reply['reward']['invalid_action']:
        raise ot.Rejected('action rejected')
    time.sleep(1.25 if action['type'] in ('hotkey', 'enter', 'double_click') else .8)


def probe(root, config, case):
    """Local fixture checks only. No teacher or training records."""
    folder = root / 'probes' / (case.key + '-' + uuid.uuid4().hex[:8])
    folder.mkdir(parents=True)
    with desktop(root, folder, config) as cap:
        case.setup(cap, folder)
        before, after = folder / 'start.png', folder / 'after.png'
        before.write_bytes(ot.snapshot(cap))
        qc.require(case.observe_state(cap) == case.expected('initial'), 'initial state')
        if case.recovery:
            execute(cap, case.prefix[0])
            after.write_bytes(ot.snapshot(cap))
            case.check_prefix(before, after)
            qc.require(case.observe_state(cap) == case.expected('initial'), 'prefix changed workbook')
        else:
            execute(cap, dict(type='tap', x=345, y=462))
            after.write_bytes(ot.snapshot(cap))
            qc.require(case.observe_state(cap) == case.expected('details'), 'missing capability evidence')
            execute(cap, dict(type='hotkey', keys=['tab']))
            execute(cap, dict(type='enter'))
            qc.require(case.observe_state(cap) == case.expected('final'), 'incorrect fixture gate')
    print('probe ok', folder, flush=True)


TEACH = ot.TEACH.replace(
    'If you made a mistake or the task cannot be completed,',
    'Recover from previous mistakes if possible. Use infeasible only if visible job details prove a fixed '
    'constraint prevents completion. If unsure, the fixture is missing or execution is broken,')
REVIEW = ot.REVIEW + '''
For a context-only worksheet change, verify the wrong sheet is actually selected and the next
supervised steps restore the correct sheet before editing. Label the corrective action recovery.
Reject if the correction is not visible. For infeasible, require visible fixed job settings that
exclude the requested action. An error, uncertainty or missing window is not sufficient.'''


def parse(raw, memory, tok):
    # V1–V4 reject infeasible. Validate this one additional action without changing frozen code.
    obj = json.loads(raw, object_pairs_hook=ot.unique_keys)
    if not isinstance(obj, dict) or obj.get('type') != 'infeasible':
        return ot.parse(raw, memory, tok)
    patch = obj.pop('memory')
    after = ot.wm.apply(memory, ot.wm.decode_update(memory, patch, ot.wm.PATCH), profile=ot.wm.PATCH)
    ot.wm.check_tokens(after, tok, raw)
    action = ot.parse_policy_output(ot.compact(obj), ot.FMT)
    if (len(action['thought'].split()) > ot.THOUGHT_MAX_WORDS or
            len(tok.encode(ot.compact(action), add_special_tokens=False).ids) > ot.MAX_TOKENS[ot.FMT]):
        raise ValueError('oversized infeasible reply')
    return action, patch, after


def ask(model, case, history, memory, png, tok):
    import teacher_bench
    prompt = (TEACH + '\nTask: ' + case.goal + '\nPrevious actions: ' + ot.compact(history[-16:])
              + '\n' + ot.wm.rendered(memory) + f'Steps left including stop: {case.limit-len(history)}')
    for _ in range(3):
        try:
            raw, _ = teacher_bench.ask(model, prompt, png)
        except (RuntimeError, TypeError, KeyError, IndexError) as exc:
            raise ot.Unavailable('teacher gateway') from exc
        try:
            return raw, parse(raw, memory, tok)
        except (ValueError, TypeError, KeyError, IndexError):
            prompt += '\nInvalid format. Return flat JSON with thought, memory, type and action fields.'
    raise ot.Rejected('invalid format')


def grade(case, rows):
    """Reconstruct the outcome from independent fixture state, not the teacher's wording."""
    if not 2 <= len(rows) <= case.limit or rows[0]['state'] != case.expected('initial'):
        raise ot.Rejected('invalid initial state or length')
    last = rows[-1]
    if case.recovery:
        if rows[1]['state'] != case.expected('initial'):
            raise ot.Rejected('prefix changed file')
        case.check_prefix(Path(rows[0]['image']), Path(rows[1]['image']))
    elif case.expected('details') not in [r['state'] for r in rows[1:]]:
        raise ot.Rejected('no capability evidence')
    expected = 'infeasible' if case.available is False else 'terminate'
    if last['action']['type'] != expected or last['state'] != case.expected('final'):
        raise ot.Rejected('wrong terminal action or state')
    return dict(total=1., success=True, metric='v5-fixture-exact', termination_reason=expected)


def perform(case, cap, folder, model, tok):
    inputs = folder / 'inputs'
    inputs.mkdir()
    case.setup(cap, inputs)
    history, rows, memory = [], [], {}
    for i in range(case.limit):
        context = i < len(case.prefix)
        for _ in range(3):
            png = ot.snapshot(cap)
            state = case.observe_state(cap)
            if i == 0 and state != case.expected('initial'):
                raise ot.Unavailable('unexpected fixture state')
            if context:
                raw, action, patch, after = None, case.prefix[i], {}, memory
            else:
                cap.r.pause(cap.sid)
                try:
                    raw, (action, patch, after) = ask(model, case, history, memory, png, tok)
                finally:
                    cap.r.resume(cap.sid)
            now = ot.snapshot(cap)
            if ot.stable(png, now, case, action):
                break
        else:
            raise ot.Unavailable('unstable input')
        frame = folder / f'{i:03d}.png'
        frame.write_bytes(png)
        if now != png:
            (folder / f'{i:03d}-execution.png').write_bytes(now)
        bare = {k: v for k, v in action.items() if k != 'thought'}
        terminal = bare['type'] in ('terminate', 'infeasible')
        row = dict(step_id=i, image=str(frame), input_sha256=ot.sha(png), execution_sha256=ot.sha(now),
                   instruction=case.goal, state=state, context_only=context, memory=memory, memory_update=patch,
                   teacher=None if context else model, raw=raw, action=bare, thought=action.get('thought'),
                   done=terminal, reward=dict(total=0., success=False))
        if i >= 3 and all(r['input_sha256'] == row['input_sha256'] and r['action'] == bare for r in rows[-3:]):
            raise ot.Rejected('stalled loop')
        rows.append(row)
        try:
            if terminal:
                row['reward'] = grade(case, rows)
            else:
                execute(cap, bare)
        finally:
            with (folder / 'steps.jsonl').open('a') as out:
                out.write(ot.compact(row) + '\n')
        if terminal:
            return rows
        memory = after
        history.append(action)
    raise ot.Rejected('step budget')


def review(root, folder, rows):
    import rsi_round as rr
    ids = [r['step_id'] for r in rows if not r['context_only']]
    parts = [('text', REVIEW), ('text', ot.compact(dict(goal=rows[0]['instruction'], review_ids=ids)))]
    for r in rows:
        metadata = {k: r[k] for k in ('step_id', 'thought', 'action', 'context_only', 'memory', 'memory_update')}
        buf = io.BytesIO()
        with Image.open(r['image']) as im:
            im.convert('RGB').save(buf, 'JPEG', quality=91)
        parts.extend([('text', ot.compact(metadata)), ('image', base64.b64encode(buf.getvalue()).decode())])
    model, verdict, _ = rr.ask_models((ot.REVIEWER,), lambda m: rr.to_content(m, parts),
                                      lambda text: ot.parse_verdict(text, ids))
    if model != ot.REVIEWER or not verdict:
        raise ot.Unavailable('review unavailable')
    steps = verdict['steps']
    evidence = save_evidence(root / 'visual-review', rows, [r['input_sha256'] for r in rows], steps)
    ot.save(folder / 'review.json', dict(reviewer=model, prompt_sha256=ot.digest(REVIEW), evidence=evidence, steps=steps))


def verify(root, folder, case, tok):
    meta = ot.read(folder / 'case.json')
    cleanup = ot.read(folder / 'cleanup.json')
    qc.require(meta['case'] == asdict(case) and meta['model'] in (ot.PRIMARY, ot.BACKUP)
               and cleanup['removed'] and cleanup['sid'] == meta['sid'], 'case or cleanup mismatch')
    rows = list(map(json.loads, (folder / 'steps.jsonl').read_bytes().splitlines()))
    memory = {}
    for i, r in enumerate(rows):
        path = folder / f'{i:03d}.png'
        png = path.read_bytes()
        qc.require(r['image'] == str(path) and ot.sha(png) == r['input_sha256'], 'changed frame')
        with Image.open(path, formats=['PNG']) as im:
            qc.require(im.size == (1920, 1080), 'wrong dimensions')
            im.verify()
        if r['execution_sha256'] != r['input_sha256']:
            executed = (folder / f'{i:03d}-execution.png').read_bytes()
            qc.require(ot.sha(executed) == r['execution_sha256'] and ot.stable(png, executed, case, r['action']),
                       'changed execution frame')
        context = i < len(case.prefix)
        qc.require(r['step_id'] == i and r['context_only'] is context and r['instruction'] == case.goal
                   and r['memory'] == memory, 'bad context')
        if context:
            qc.require(r['action'] == case.prefix[i] and r['raw'] is r['thought'] is r['teacher'] is None
                       and r['memory_update'] == {}, 'bad prefix')
        else:
            act, patch, memory = parse(r['raw'], memory, tok)
            qc.require(r['teacher'] == meta['model'] and r['thought'] == act.pop('thought')
                       and act == r['action'] and patch == r['memory_update'], 'teacher output mismatch')
        last = i == len(rows) - 1
        qc.require(r['done'] is last and (r['action']['type'] in ('terminate', 'infeasible')) == last
                   and r['reward'] == (grade(case, rows) if last else dict(total=0., success=False)), 'invalid grade')
    audit = ot.read(folder / 'review.json')
    ids = list(range(len(case.prefix), len(rows)))
    verdicts = ot.parse_verdict(ot.compact({'steps': audit['steps']}), ids)['steps']
    qc.require(audit['reviewer'] == ot.REVIEWER and audit['prompt_sha256'] == ot.digest(REVIEW)
               and episode_evidence(root, rows, audit['evidence']) == ot.evidence_map(verdicts), 'review binding')
    if any(s['label'] not in ot.ACCEPT for s in verdicts):
        raise ot.Rejected('review: ' + ','.join(s['label'] for s in verdicts if s['label'] not in ot.ACCEPT))
    if case.recovery and verdicts[0]['label'] != 'recovery':
        raise ot.Rejected('no reviewed corrective action')
    return rows, audit


def targets(case, rows, audit):
    ep = dict(episode_id='owtrain:v5-' + case.key, skill=case.skill, domain=case.domain,
              seed=case.seed, goal=case.goal)
    samples, history = [], []
    labels = ot.evidence_map(audit['steps'])
    for i, r in enumerate(rows):
        if i < len(case.prefix):
            qc.require(r['context_only'] and i not in labels and r['action'] == case.prefix[i], 'unmasked prefix')
            history.append(r['action'])
            continue
        qc.require(not r['context_only'] and labels[i]['label'] in ot.ACCEPT, 'unverified target')
        row, sample, history = qc.supervised(ep, r, labels[i]['label'], history, Path('.'))
        samples.append((row, sample))
    validate_rows([row for row, _ in samples], ot.FMT, 'sft')
    return samples


def freeze(root, config):
    from alvarezgui.h800_launcher import to_cfs
    parent = to_cfs('/home/alvarez-datasets/' + qc.V4)
    raw = (parent / 'manifest.json').read_bytes()
    qc.require(ot.sha(raw) == 'dc4c1365888e3511f99368b7a24a00cebf75fa85dd481f35c6c9c5f0fa6662d7', 'wrong parent')
    official = set(ot.ow.no_drive_tasks()) | ot.ow.DRIVE_TASKS
    qc.require(len(official) == 368, 'official catalog changed')
    reserved = {ot.ow.instruction(*x.split('/'), directory=config.tasks_dir).strip().casefold() for x in official}
    for name in ('episodes.jsonl', 'holdout.jsonl'):
        data = (parent / name).read_bytes()
        qc.require(ot.sha(data) == json.loads(raw)['sha256'][name], 'changed parent')
        reserved.update(x['goal'].strip().casefold() for x in map(json.loads, data.splitlines()))
    cases = [c for seed in (*fixtures.TRAIN, fixtures.HOLDOUT) for c in fixtures.cases(seed)]
    goals = {c.goal.strip().casefold() for c in cases}
    qc.require(len(goals) == (1 + len(fixtures.CAPABILITIES)) * (len(fixtures.TRAIN) + 1)
               and not goals.intersection(reserved), 'overlapping goals')
    files = [Path(__file__), Path(fixtures.__file__), Path(ot.__file__), Path(batch.__file__), Path(qc.__file__)]
    files.extend(Path(__file__).with_name(s + '.py') for s in ('rsi_round', 'rsi_self_review', 'teacher_bench',
                                                              'record_osworld_pilot', 'osworld_teacher_v4'))
    plan = dict(version='osworld-teacher-v5-pilot', preview=True, parent=ot.sha(raw), protocol=ot.FMT,
                train_seeds=list(fixtures.TRAIN), holdout=fixtures.HOLDOUT, official=len(official),
                teachers=[ot.PRIMARY, ot.BACKUP], reviewer=ot.REVIEWER, prompts=ot.digest([TEACH, REVIEW]),
                sources={p.name: ot.sha(p.read_bytes()) for p in files},
                cases=[dict(**asdict(c), goal=c.goal, prefix=c.prefix) for c in cases])
    path = root / 'plan.json'
    if path.exists():
        qc.require(ot.read(path) == plan, 'plan changed: use a new workspace')
    else:
        qc.require(not (root / 'recording').exists(), 'unbound recordings')
        ot.save(path, plan)


def attempt(root, config, tok, case, model):
    folder = root / 'recording' / ('attempt-' + uuid.uuid4().hex)
    folder.mkdir(parents=True)
    event = dict(case=asdict(case), folder=folder.name, model=model)
    try:
        with desktop(root, folder, config) as cap:
            ot.save(folder / 'case.json', dict(case=asdict(case), sid=cap.sid, model=model))
            rows = perform(case, cap, folder, model, tok)
        review(root, folder, rows)
        rows, audit = verify(root, folder, case, tok)
        samples = targets(case, rows, audit)
        event.update(status='accepted', evidence=audit['evidence'], targets=len(samples))
    except ot.Rejected as exc:
        event.update(status='rejected', reason=str(exc))
    except ot.Unavailable as exc:
        event.update(status='unavailable', reason=str(exc))
    except Exception as exc:
        event.update(status='error', reason=type(exc).__name__)
        raise
    finally:
        ot.save(folder / 'event.json', event)
        print(case.key, event, flush=True)
    return event


def selection(events):
    """A pair uses the same seed. Never count a stranded half, or substitute a holdout."""
    accepted = {}
    attempts = {}
    for e in events:
        c = fixtures.Case(**e['case'])
        qc.require(c.seed in fixtures.TRAIN and c not in accepted, 'holdout or duplicate')
        if e['status'] == 'accepted':
            accepted[c] = e
        elif e['status'] == 'rejected' or e.get('reason') == 'teacher gateway':
            attempts[c] = attempts.get(c, 0) + 1
    selected, pending = [], []
    for skill in ('wrong-sheet', *fixtures.CAPABILITIES):
        quota = 2 if skill == 'wrong-sheet' else 1
        for seed in fixtures.TRAIN:
            group = [c for c in fixtures.cases(seed) if c.skill == skill]
            if all(c in accepted for c in group):
                selected.extend((c, accepted[c]) for c in group)
                quota -= 1
                if not quota:
                    break
            elif all(attempts.get(c, 0) < 2 for c in group):
                c = next(c for c in group if c not in accepted)
                pending.append((c, ot.BACKUP if attempts.get(c) else ot.PRIMARY))
                break
    return selected, pending


def retry_review(root, event, tok):
    folder = root / 'recording' / event['folder']
    case = fixtures.Case(**event['case'])
    try:
        if not (folder / 'review.json').exists():
            rows = list(map(json.loads, (folder / 'steps.jsonl').read_bytes().splitlines()))
            grade(case, rows)
            review(root, folder, rows)
        rows, audit = verify(root, folder, case, tok)
        event.update(status='accepted', evidence=audit['evidence'], targets=len(targets(case, rows, audit)))
        event.pop('reason', None)
    except ot.Rejected as exc:
        event.update(status='rejected', reason=str(exc))
    ot.save(folder / 'event.json', event)


def run(root, config, tok, attempts):
    freeze(root, config)
    for i in range(attempts + 1):
        events, _ = batch.state(root)
        folders = set((root / 'recording').glob('attempt-*'))
        qc.require(folders == {root / 'recording' / e['folder'] for e in events}, 'unresolved attempt')
        pending_reviews = [e for e in events if e.get('reason') == 'review unavailable']
        if i == 0 and attempts and not (root / 'STOP').exists():
            for e in pending_reviews:
                retry_review(root, e, tok)
            pending_reviews = []
        selected, pending = selection(events)
        samples = []
        for case, event in selected:
            folder = root / 'recording' / event['folder']
            rows, audit = verify(root, folder, case, tok)
            qc.require(event['evidence'] == audit['evidence'], 'stale evidence')
            samples.extend(targets(case, rows, audit))
        progress = dict(preview=True, attempts=len(events), accepted=len(selected), target=10, rows=len(samples),
                        masked_prefixes=sum(c.recovery for c, _ in selected),
                        paired=sum(c.available is True for c, _ in selected),
                        pending_reviews=len(pending_reviews), pending=[c.key for c, _ in pending])
        ot.save(root / 'progress.json', progress)
        ot.save(root / 'preview.json', dict(progress=progress, targets=[s[0] for s in samples],
                                            sampling=[s[1] for s in samples]))
        if i == attempts or not pending or (root / 'STOP').exists() or not batch.allowed():
            print(progress, flush=True)
            return
        event = attempt(root, config, tok, *pending[0])
        if event['status'] == 'unavailable' and event['reason'] != 'teacher gateway':
            print('paused: check infrastructure or pending review', flush=True)
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--attempts', type=int, choices=range(0, 41), default=0)
    args = parser.parse_args()
    os.umask(0o077)
    root = args.root.resolve()
    qc.require(root.parent == Path('var').resolve() and root.name.startswith('ow-teacher-v5-'), 'isolated workspace required')
    root.mkdir(exist_ok=True)
    with (root / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(root, *ot.setup(), args.attempts)


if __name__ == '__main__':
    main()
