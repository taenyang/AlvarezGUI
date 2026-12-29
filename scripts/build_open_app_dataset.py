"""Derive an offline C-mode SFT view from native V4. Never rewrite the teacher archive."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import tempfile

from alvarezgui import working_memory as wm
from alvarezgui.config import canonical_backend
from alvarezgui.node_agent.android_world_tasks import TRAIN_SEEDS, format_instruction, official_max_steps
from alvarezgui.policy_output import policy_instruction
from alvarezgui.policy_training import check_memory_target, load_dataset, validate_rows
from alvarezgui.rsi_replay import CLEAN_ROOTS, PATCH_HOLDOUT_SHA256, PATCH_ROOT, excluded_seed
from alvarezgui.trajectory import TrajectoryDataset, jsonl


# Use the app actually shown to the teacher, not a guess from keywords in a multi-app goal.
APPS = {
    'com.simplemobiletools.calendar.pro': 'Simple Calendar Pro', 'net.gsantner.markor': 'Markor',
    'com.flauschcode.broccoli': 'Broccoli', 'com.arduia.expense': 'Pro Expense',
    'com.android.settings': 'Settings', 'com.simplemobiletools.smsmessenger': 'Simple SMS Messenger',
    'de.dennisguse.opentracks': 'OpenTracks', 'org.tasks': 'Tasks', 'net.cozic.joplin': 'Joplin',
    'code.name.monkey.retromusic': 'Retro Music', 'org.chromium.webview_shell': 'WebView Shell',
    'net.osmand': 'OsmAnd', 'com.dimowner.audiorecorder': 'Audio Recorder',
    'com.android.camera2': 'Camera', 'com.android.deskclock': 'Clock',
    'com.android.documentsui': 'Files', 'com.simplemobiletools.gallery.pro': 'Simple Gallery Pro',
    'org.videolan.vlc': 'VLC', 'com.simplemobiletools.draw.pro': 'Simple Draw Pro',
    'com.android.contacts': 'Contacts',
}
HOME = {'firecracker': 'com.android.launcher3', 'emulator': 'com.google.android.apps.nexuslauncher'}


def entry(ep, steps):
    """Return (app, length of old navigation to replace). None means start on the desktop itself."""
    task = ep['task_name']
    front = [s['observation']['foreground'] for s in steps[:3]]
    launcher = HOME[canonical_backend(ep['runtime_backend'])]
    if task == 'SystemCopyToClipboard' and front[:2] == ['ca.zgrs.clipper', launcher]:
        # The teacher immediately left Clipper to use the home search field.
        if steps[0]['decision']['action']['type'] == 'home':
            return None, 1
    if task == 'ContactsNewContactDraft' and front[:2] == ['com.android.permissioncontroller', 'com.android.contacts']:
        return 'Contacts', 0
    if front[0] == launcher:
        if task == 'ContactsAddContact':
            app = 'Contacts'
        elif task == 'OpenAppTaskEval':
            match = re.match(r'Open the (\w+) app\.', ep['goal'])
            if not match:
                raise ValueError(ep['goal'])
            app = match[1].title()
        else:
            raise ValueError(f'unexpected desktop: {task}')
        skip = 2 if front[1] == launcher else 1
        actions = [s['decision']['action']['type'] for s in steps[:skip]]
        if actions not in (['swipe', 'tap'], ['tap']) or front[skip] == launcher:
            raise ValueError('unrecognized desktop navigation')
        return app, skip
    return APPS[front[0]], 0


def opening(name):
    return {'thought': f'I’ll open {name} from the home screen.', 'memory_update': {},
            'action': {'type': 'open_app', 'app_name': name}}


def plan(ep, steps, home, *, keep_extra_step=False):
    """Keep each original observation paired with its decision, including history-only mistakes."""
    app, skip = entry(ep, steps)
    items = [(s, s['decision'], False) for s in steps[skip:]]
    if app:
        items.insert(0, (steps[0] if skip else home, opening(app), True))
    limit = official_max_steps(ep['task_name'])
    if ep['task_name'] == 'MarkorTranscribeVideo' and len(items) > limit:
        # Replace only the empty-patch drawer swipe + tap after Home. Preserve the
        # actual Home, editor state, VLC interaction, video waits and final save.
        first, second, after = steps[6:9]
        if (steps[5]['decision']['action']['type'] != 'home' or
                [s['decision']['action']['type'] for s in (first, second)] != ['swipe', 'tap'] or
                any(s['observation']['foreground'] != HOME['firecracker'] or s['decision']['memory_update']
                    for s in (first, second)) or after['observation']['foreground'] != 'org.videolan.vlc'):
            raise ValueError('unexpected VLC launch sequence')
        items[7:9] = [(first, opening('VLC'), True)]
    # SFT only: allow exactly the new prefix beyond a previously full budget.
    if keep_extra_step and app and not skip and len(steps) == limit and len(items) == limit + 1:
        return items, 'full'
    if len(items) > limit:
        # Do not shorten or label an unfinished trajectory as successful.
        return items[:1], 'entry_only'
    return items, 'full'


def project(ep, items, source_rows, root):
    eid = ep['legacy_episode_id']
    history, memory = [], {}
    goal = ep['goal']
    if ep['task_name'].startswith('Browser'):
        goal = goal.replace('task.html is open in WebView Shell.', 'Open WebView Shell to access task.html.', 1)
    instruction = format_instruction(goal)
    for sid, (step, decision, synthetic) in enumerate(items):
        if synthetic or step['supervision']['eligible']:
            original = source_rows[f'{eid}:0' if synthetic else step['legacy_id']]
            target = wm.v4_target(memory, {'thought': decision['thought'], 'memory_update': decision['memory_update'],
                                          **decision['action']}, wm.PATCH)
            if not synthetic and target != json.loads(original['conversations'][-1]['content']):
                raise ValueError(f"changed teacher target: {original['id']}")
            prompt = policy_instruction(instruction, wm.FORMAT, history, memory=memory,
                                        memory_profile=wm.PATCH, allow_open_app=True)
            row = {**original, 'id': f'{eid}:home:{sid}', 'step_id': sid, 'instruction': instruction,
                   'source': 'derived-open-app' if synthetic else 'v4-patch-recontextualized',
                   'source_step_uid': step['step_uid'], 'allow_open_app': True,
                   'image': str(root / step['observation']['path']), 'memory': memory, 'history': history,
                   'thought': target['thought'], 'conversations': [dict(role='user', content=prompt),
                   dict(role='assistant', content=json.dumps(target, ensure_ascii=False, separators=(',', ':')))]}
            if synthetic:
                row.update(done=False, reward={'total': 0.0, 'success': False}, sft_bucket='basic')
            yield row
        history = (history + [{'thought': decision['thought'], **decision['action']}])[-wm.WINDOW:]
        memory = wm.apply(memory, decision['memory_update'], profile=wm.PATCH)


def build(source: Path, destination: Path, tokenizer, *, keep_extra_step=False):
    source = source.resolve()
    if destination.exists() or destination.resolve().is_relative_to(source):
        raise ValueError('use a new directory outside the source dataset')
    digest = hashlib.sha256((source / 'manifest.json').read_bytes()).hexdigest()
    held = json.loads((source / 'qc.json').read_bytes())['reserved_holdout']
    if (digest != CLEAN_ROOTS[PATCH_ROOT] or
            hashlib.sha256(json.dumps(sorted(held)).encode()).hexdigest() != PATCH_HOLDOUT_SHA256):
        raise ValueError('not the pinned native Patch release and holdout')
    ds = TrajectoryDataset.load(source)
    ds.verify_images(source.parent)
    original = load_dataset(source / 'train.jsonl')
    if ds.memory_profile != wm.PATCH or ds.export(source.parent) != original:
        raise ValueError('source export mismatch')
    indexed = {r['id']: r for r in original}
    grouped = defaultdict(list)
    for step in ds.steps:
        grouped[step['episode_uid']].append(step)
    # Only training-seed screens. Never source a screenshot from an evaluation trial.
    homes = defaultdict(dict)
    for ep in ds.episodes:
        if (ep['legacy_episode_id'] in held or ep['task_seed'] not in TRAIN_SEEDS or excluded_seed(ep['task_seed'])):
            raise ValueError('reserved source episode')
        steps = grouped[ep['episode_uid']]
        steps.sort(key=lambda s: s['step_id'])
        obs = steps[0]['observation']
        backend = canonical_backend(ep['runtime_backend'])
        if obs['foreground'] == HOME[backend]:
            homes[backend][obs['image_id']] = steps[0]
    rows, audit = [], []
    for ep in ds.episodes:
        eid = ep['legacy_episode_id']
        steps = grouped[ep['episode_uid']]
        backend = canonical_backend(ep['runtime_backend'])
        screens = list(homes[backend].values())
        home = screens[ep['task_seed'] % len(screens)]
        items, mode = plan(ep, steps, home, keep_extra_step=keep_extra_step)
        if items[0][0]['observation']['foreground'] != HOME[backend]:
            raise ValueError(f'not a desktop: {eid}')
        batch = list(project(ep, items, indexed, source.parent))
        budget = official_max_steps(ep['task_name'])
        extra = max(0, len(items) - budget)
        if batch[-1]['done'] != (mode == 'full') or extra > int(keep_extra_step):
            raise ValueError(f'invalid end or budget: {eid}')
        rows.extend(batch)
        audit.append(dict(episode_id=eid, mode=mode, original_steps=len(steps), steps=len(items),
                          official_budget=budget, extra_sft_steps=extra,
                          first_app=items[0][1]['action'].get('app_name'),
                          history_only=[i for i,(s,_,new) in enumerate(items) if not new and not s['supervision']['eligible']]))
    validate_rows(rows, wm.FORMAT, 'sft')
    for row in rows:
        check_memory_target(row, tokenizer)
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('duplicate sample id')
    report = dict(dataset_version=destination.name, source=source.name, parent_sha256=digest,
                  kind='derived-sft-only', replay_verified=False, reserved_holdout=held,
                  prompt='home-open-app-v1', tasks=len({r['group_id'] for r in rows}),
                  episodes=Counter(x['mode'] for x in audit), sample_count=len(rows),
                  open_app=sum(r['source']=='derived-open-app' for r in rows),
                  first_open_app=sum(bool(x['first_app']) for x in audit),
                  history_only=sum(len(x['history_only']) for x in audit),
                  home_images={k: sorted(v) for k,v in homes.items()},
                  keep_extra_step=keep_extra_step,
                  over_budget=[x['episode_id'] for x in audit if x['extra_sft_steps']],
                  entry_only=[x['episode_id'] for x in audit if x['mode']=='entry_only'])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        out = Path(tmp) / destination.name
        out.mkdir()
        for name, values in [('train.jsonl', rows), ('derivation.jsonl', audit)]:
            data = jsonl(values).encode()
            (out / name).write_bytes(data)
            report.setdefault('sha256', {})[name] = hashlib.sha256(data).hexdigest()
        if load_dataset(out / 'train.jsonl') != rows:
            raise ValueError('readback mismatch')
        (out / 'manifest.json').write_text(json.dumps(report, indent=2))
        out.rename(destination)
    return report


if __name__ == '__main__':
    from tokenizers import Tokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--tokenizer', required=True)
    parser.add_argument('--keep-extra-step', action='store_true',
                        help='Keep complete SFT sequences when only the new opening exceeds the evaluation budget.')
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.destination, Tokenizer.from_file(args.tokenizer),
                           keep_extra_step=args.keep_extra_step), indent=2))
