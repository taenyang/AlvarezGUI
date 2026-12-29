"""V5 follow-up rules. Never edit a frozen prompt, move a score or retry an executed action."""
from __future__ import annotations

from collections import Counter
import time

if __package__:
    from . import collect_osworld_v5_wave as wave
else:
    import collect_osworld_v5_wave as wave

ot = wave.ot
# Keep the pilot's safety restrictions, but give these executable tasks one consistent schema.
TEACH = (wave.pilot.TEACH
         .replace('Use infeasible only if visible job details prove a fixed constraint prevents completion.',
                  'These are executable tasks. Never submit infeasible.')
         .replace('{"thought":"...","type":"infeasible"}, ', '')
         .replace('Use infeasible only if the task is impossible, not when finished or unsure. ', '')
         .replace('"thought":"...","type":', '"thought":"...","memory":{},"type":')
         .replace('"reason":"..."', '"reason":"done"')) + '''
Use a single printable ASCII line per text action (at most 180 characters). Never embed Tab, Enter,
newlines or multiple cells in text. Use separate key actions, selection and GUI fill tools instead.
Check focus and selection before typing. After each action check its visible effect. If there is no
progress, inspect the current mode, menu, focus or selection and change approach, not repeated clicks.
Use memory only for observed, task-relevant facts, necessary exact source values, confirmed progress
and unresolved blockers. Do not write planned actions or guesses; use {} for no change and remove
obsolete blockers with null. Never mark a change complete before observing it. Correct prior mistakes.
Verify the requested scope and preserved content, save when asked, and stop only on visible evidence.
If the request cannot be verified, abort rather than guessing. Do not supply an answer in terminate.'''
REVIEW = wave.REVIEW + '''
Check that every memory write is supported by the current or prior visible evidence. Reject premature
success, invented values, stale blockers, redundant logging or missed facts needed on later screens.
Compare selections, dialog state and visible results before accepting repeated actions. Reject a stop
with a visible unsaved change, pending dialog or missing requested property. Do not reward a correct
final state reached through avoidable errors. Context-only errors are not supervision.'''


def check_loop(rows):
    """Exact screen, operation and task state must recur. Do not penalize advancing scrolls."""
    tail = rows[-12:]
    keys = [(r['input_sha256'], ot.digest(r['action']), ot.digest(r['state']))
            if not r['context_only'] and not r['done'] else None for r in tail]
    for size in (1, 2, 3):
        pattern = keys[-size:]
        if len(keys) >= size * 4 and None not in pattern and keys[-4*size:] == pattern * 4:
            raise ot.Rejected('stalled loop')


def parse(raw, memory, tok):
    action, patch, after = wave.pilot.parse(raw, memory, tok)
    if patch and after == memory:
        raise ValueError('unchanged memory must use an empty patch')
    if action['type'] == 'text' and not action['text'].isprintable():
        raise ot.Rejected('unsupported input')
    if action['type'] == 'infeasible':
        # Negative examples belong only to the separately verified capability pairs.
        raise ot.Rejected('unexpected infeasible')
    return action, patch, after


def execution_frame(before, case, action, snapshot, delay=time.sleep):
    # Never mask the changed region or return a cached input in place of the actual frame.
    for i in range(7):
        if i:
            delay(.19)
        now = snapshot()
        if ot.stable(before, now, case, action):
            return now
    return None


def perform(worker, case, cap, folder, model, tok):
    assets = folder / 'inputs'
    assets.mkdir()
    case.setup(cap, assets)
    rows, history, memory = [], [], {}
    for i in range(case.limit):
        context = i < len(case.prefix)
        for refresh in range(3):
            png = ot.snapshot(cap)
            state = case.observe_state(cap)
            if i == 0 and state != case.expected('initial'):
                raise ot.Unavailable('unexpected fixture state')
            if context:
                raw, action, patch, after = None, case.prefix[i], {}, memory
            else:
                cap.r.pause(cap.sid)
                try:
                    raw, (action, patch, after) = worker.ask(model, case, history, memory, png, tok)
                finally:
                    cap.r.resume(cap.sid)
            unchanged = case.observe_state(cap) == state
            now = execution_frame(png, case, action, lambda: ot.snapshot(cap)) if unchanged else None
            if now is not None:
                break
            # Discard the unexecuted decision including its patch. Preserve evidence outside the trajectory.
            path = folder / f'drift-{i:03d}-{refresh}'
            path.with_suffix('.png').write_bytes(png)
            ot.save(path.with_suffix('.json'), dict(step=i, kind=action['type'], screen=ot.sha(png),
                                                    reason='frame' if unchanged else 'file state'))
        else:
            raise ot.Unavailable('unstable input')
        frame = folder / f'{i:03d}.png'
        frame.write_bytes(png)
        if now != png:
            (folder / f'{i:03d}-execution.png').write_bytes(now)
        bare = {k: v for k, v in action.items() if k != 'thought'}
        terminal = bare['type'] == 'terminate'
        row = dict(step_id=i, image=str(frame), input_sha256=ot.sha(png), execution_sha256=ot.sha(now),
                   instruction=case.goal, state=state, context_only=context, memory=memory, memory_update=patch,
                   teacher=None if context else model, raw=raw, action=bare, thought=action.get('thought'),
                   done=terminal, reward=dict(total=0., success=False))
        check_loop(rows + [row])
        rows.append(row)
        try:
            if terminal:
                row['reward'] = worker.grade(case, rows)
            else:
                worker.execute(cap, bare)
        finally:
            with (folder / 'steps.jsonl').open('a') as out:
                out.write(ot.compact(row) + '\n')
        if terminal:
            return rows
        history.append(action)
        memory = after
    raise ot.Rejected('step budget')


def runner(port):
    # Private worker module per slot, including the parser used by offline re-verification.
    worker = wave.runner(port)
    worker.TEACH, worker.REVIEW = TEACH, REVIEW
    worker.parse = parse
    worker.perform = lambda *args: perform(worker, *args)
    original = worker.verify

    def verify(*args):
        rows, audit = original(*args)
        for end in range(1, len(rows)+1):
            check_loop(rows[:end])
        return rows, audit

    worker.verify = verify
    return worker


def schedule(tasks, prior, current):
    """Honor the combined per-skill quota. Infrastructure and reviews do not consume teacher seeds."""
    events = prior + current
    seen, failed, held = set(), Counter(), set()
    counts = Counter()
    for e in events:
        case = tasks.Case(**e['case'])
        wave.qc.require(case.seed in wave.TRAIN and case.skill in tasks.SKILLS, 'unplanned case')
        if e['status'] == 'accepted':
            wave.qc.require(case.key not in seen, 'duplicate acceptance')
            seen.add(case.key)
            counts[case.skill] += 1
        elif e['status'] == 'rejected' or e.get('reason') == 'teacher gateway':
            failed[case.key] += 1
        elif e.get('reason') == 'review unavailable':
            held.add(case.skill)
        elif e['status'] not in ('error', 'unavailable'):
            raise ValueError('unknown recording outcome')
    drift = Counter(tasks.Case(**e['case']).key for e in current if e.get('reason') == 'unstable input')
    pending, missing, exhausted, paused = [], {}, [], []
    for skill, quota in tasks.SKILLS.items():
        gap = quota - counts[skill]
        wave.qc.require(gap >= 0, 'quota exceeded')
        if not gap:
            continue
        missing[skill] = gap
        if skill in held:
            continue
        for seed in wave.TRAIN:
            case = tasks.Case(skill, seed)
            if case.key in seen or failed[case.key] >= 2:
                continue
            if drift[case.key] >= 2:
                paused.append(case.key)
                break
            pending.append((case, ot.BACKUP if failed[case.key] else ot.PRIMARY))
            break
        else:
            exhausted.append(skill)
    pending.sort(key=lambda x: (counts[x[0].skill], x[0].seed, failed[x[0].key]))
    return pending, missing, exhausted, paused
