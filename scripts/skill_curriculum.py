"""Build a new local skill-labelled V2 candidate without modifying the v16 source."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from PIL import Image, ImageChops

from alvarezgui.policy_training import load_dataset
from alvarezgui.rsi_policy import palette_selection
from alvarezgui.trajectory import WINDOW, TrajectoryDataset, jsonl
from alvarezgui.sft_plan import BUCKETS, make_plan

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'var/candidate-v16-local-20261219'
INDEX = ROOT / 'var/review-v16-20261219-final/skills.jsonl'
POLICY = 'skill-curriculum-v1'
HASHES = {
    'manifest.json': 'ea628f62a127e0caaccef9ba9ce52822ca5effd8ac398ae497d5e06ac58f1b83',
    'supervision.jsonl': 'fe32e1c7bba1ac02bdd618c9ed05903b8ffdccd85eb31627975f93f010b47438',
    'skills.jsonl': 'f9ca08e399bcb6047672f2af96f3917574b6e84eed770f36a179947c963c7057',
}

# Task families describe what a demonstration exercises, not empirical success rates.
FAMILIES = {
    'cross_app': {'ExpenseAddMultipleFromGallery', 'ExpenseAddMultipleFromMarkor', 'MarkorTranscribeReceipt',
                  'MarkorCreateNoteAndSms', 'TurnOnWifiAndOpenApp'},
    'messaging': {'SimpleSmsSend', 'SimpleSmsReply', 'SimpleSmsReplyMostRecent'},
    'message_transfer': {'SimpleSmsResend', 'SimpleSmsSendClipboardContent', 'SimpleSmsSendReceivedAddress'},
    'radio_sequence': {'TurnOffWifiAndTurnOnBluetooth'},
    'ordered_objects': {'VlcCreateTwoPlaylists', 'VlcCreatePlaylist', 'MarkorMergeNotes', 'OsmAndTrack',
                        'RetroCreatePlaylist', 'RetroPlayingQueue', 'RetroSavePlaylist'},
    'multi_object': {'ExpenseAddMultiple', 'ExpenseDeleteMultiple', 'ExpenseDeleteMultiple2',
                     'RecipeDeleteMultipleRecipes', 'RecipeDeleteMultipleRecipesWithNoise', 'MarkorDeleteAllNotes'},
    'constraint_filter': {'RecipeDeleteMultipleRecipesWithConstraint', 'ExpenseDeleteDuplicates',
                          'ExpenseDeleteDuplicates2', 'RecipeDeleteDuplicateRecipes', 'RecipeDeleteDuplicateRecipes2',
                          'MarkorDeleteNewestNote', 'RetroPlaylistDuration'},
    'aggregate': {'SportsTrackerLongestDistanceActivity', 'SportsTrackerTotalDistanceForCategoryOverInterval',
                  'SportsTrackerTotalDurationForCategoryThisWeek', 'SportsTrackerActivitiesCountForWeek',
                  'NotesMeetingAttendeeCount', 'NotesRecipeIngredientCount', 'NotesTodoItemCount'},
    'spatial': {'BrowserDraw', 'BrowserMaze', 'SimpleDrawProCreateDrawing', 'OsmAndFavorite', 'OsmAndMarker'},
    'file_editing': {'FilesDeleteFile', 'MarkorCreateFolder', 'MarkorCreateNote', 'MarkorDeleteNote',
                     'MarkorEditNote', 'MarkorMoveNote', 'MarkorChangeNoteContent', 'SaveCopyOfReceiptTaskEval'},
    'form_entry': {'ContactsNewContactDraft', 'ExpenseAddSingle', 'RecipeAddSingleRecipe', 'ClockTimerEntry'},
    'single_delete': {'ExpenseDeleteSingle', 'RecipeDeleteSingleRecipe', 'RecipeDeleteSingleWithRecipeWithNoise'},
    'device_control': {'SystemBluetoothTurnOn', 'SystemBrightnessMax', 'SystemBrightnessMin', 'SystemWifiTurnOn',
                       'SystemWifiTurnOff', 'SystemBluetoothTurnOff', 'CameraTakePhoto', 'CameraTakeVideo', 'OpenAppTaskEval',
                       'AudioRecorderRecordAudio', 'AudioRecorderRecordAudioWithFileName', 'SystemCopyToClipboard'},
    'lookup': {'NotesIsTodo', 'SportsTrackerActivityDuration', 'SportsTrackerActivitiesOnDate'},
}
COMPOSITE = {'cross_app', 'ordered_objects', 'multi_object', 'constraint_filter', 'aggregate',
             'message_transfer', 'radio_sequence'}


def family(task):
    for name, members in FAMILIES.items():
        if task in members:
            return name
    if task.startswith(('SimpleCalendar', 'Tasks')):
        return 'calendar_and_tasks'
    raise ValueError(f'unclassified task: {task}')


def bucket(task, action, tags, recovery):
    """Exactly one sampling bucket, with separate non-exclusive skill tags."""
    if recovery:
        return 'recovery', 'anchored_recovery'
    kind = action['type']
    if kind in ('home', 'wait', 'enter', 'back'):
        return 'basic', 'navigation_or_key'
    if 'answer' in action:
        return 'hard', 'grounded_answer'
    if kind == 'terminate':
        return 'standard', 'completion_check'
    if kind == 'swipe' and 'spatial' not in tags:
        return 'basic', 'list_gesture'
    if COMPOSITE.intersection(tags):
        return 'hard', 'composite_task'
    if task in {'MarkorChangeNoteContent', 'SimpleCalendarAddRepeatingEvent', 'BrowserDraw', 'BrowserMaze'}:
        return 'hard', 'precision_or_sequence'
    if kind == 'tap' and 'device_control' in tags:
        return 'basic', 'device_control'
    return 'standard', 'business_operation'


def visible_effect(root, task, step, following):
    """A change is corroboration, not proof. Ignore clock-only differences."""
    path = root / step['observation']['path']
    with Image.open(path) as a, Image.open(root / following['observation']['path']) as b:
        if a.size != b.size or a.size != (1080, 2400):
            return None
        diff = ImageChops.difference(a.convert('RGB'), b.convert('RGB'))
        diff.paste(0, (30, 14, 119, 49))
        if diff.getbbox():
            return 'visual_change'
        act = step['decision']['action']
        if task == 'BrowserDraw' and palette_selection(task, path.read_bytes(), act):
            color = a.convert('RGB').getpixel((round(act['x']*1079/999), round(act['y']*2399/999)))
            colors = a.convert('RGB').crop((0, 250, 1080, 430)).getcolors(1080 * 180)
            if color not in ((255, 255, 255), (0, 0, 0)) and any(c == color and n >= 1000 for n, c in colors):
                return 'target_swatch'
    return None


def recovery_anchor(steps, i, plan):
    # Only an unbroken recovery sequence after a known erroneous action. No
    # promotion from mere proximity to a disputed or unnecessary operation.
    for j in range(i - 1, max(-1, i - WINDOW - 1), -1):
        step = steps[j]
        row = plan[step['step_uid']]
        if row['label'] == 'recovery' and row['mode'] == 'full':
            continue
        if row['mode'] != 'history_only' or step['supervision']['eligible']:
            return None
        if row['label'] == 'history' and step['supervision']['kind'] == 'mistake':
            return step['step_uid']
        if row['label'] == 'wrong' and (row.get('adjudication') or {}).get('reviewer') == 'claude-opus-5-5':
            return step['step_uid']
        return None
    return None


def annotate(data, plan, hints, root):
    samples = {x['step_uid']: x for x in data.sampling}
    groups = defaultdict(list)
    for step in data.steps:
        groups[step['episode_uid']].append(step)
    audit = []
    for ep in data.episodes:
        task = ep['task_name']
        steps = sorted(groups[ep['episode_uid']], key=lambda x: x['step_id'])
        for i, step in enumerate(steps):
            uid = step['step_uid']
            row, hint = plan[uid], hints[uid]
            action = step['decision']['action']
            sample = samples.get(uid)
            if (step['step_id'] != i or row['step_id'] != i or row['episode_id'] != ep['legacy_episode_id']
                    or row['image_id'] != step['observation']['image_id'] or hint['action'] != action
                    or hint['episode_id'] != row['episode_id'] or row['action_type'] != action['type']
                    or (sample is not None) != step['supervision']['eligible']
                    or (sample is not None and sample.get('sft_supervision', 'full') != row['mode'])):
                raise ValueError(f'inconsistent step metadata: {uid}')
            if sample is None:
                continue
            tags = {action['type'], family(task)}
            if row['mode'] == 'full':
                tags.update(hint['skills'])  # Search hints only, not model inputs.
            if 'answer' in action:
                tags.add('grounded_answer')
            if i == 0:
                tags.add('entry')
            if action['type'] in ('terminate', 'text', 'long_press') or tags.intersection(
                    {'palette_selection', 'rename', 'text_selection', 'confirm_or_save'}):
                tags.add('critical_candidate')
            anchor = effect = None
            if row['label'] == 'recovery' and row['mode'] == 'full' and i+1 < len(steps):
                anchor = recovery_anchor(steps, i, plan)
                if anchor:
                    effect = visible_effect(root, task, step, steps[i+1])
            key, reason = bucket(task, action, tags, bool(anchor and effect))
            if key == 'recovery':
                tags.add('recovery')
            sample['sft_bucket'] = key
            # Hash-protected by the V2 sampling manifest; the training projection
            # exports only the bucket, never the review or the recovery evidence.
            sample['curriculum'] = dict(skills=sorted(tags), reason=reason, anchor=anchor, effect=effect)
            if row['label'] == 'recovery':
                audit.append(dict(step_uid=uid, episode_id=row['episode_id'], step_id=i, anchor=anchor, effect=effect,
                                  result='recovery' if key == 'recovery' else 'insufficient_chain'))
    present = {s['step_uid'] for s in data.steps}
    for uid, row in plan.items():
        if row['label'] == 'recovery' and uid not in present:
            audit.append(dict(step_uid=uid, episode_id=row['episode_id'], step_id=row['step_id'], result='held_episode'))
    if data.corrections or any(s.get('sft_bucket') not in set(BUCKETS) - {'correction'} for s in data.sampling):
        raise ValueError('unexpected correction or missing bucket')
    return audit


def read_input():
    for path in [SOURCE/'manifest.json', SOURCE/'supervision.jsonl', INDEX]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[path.name]:
            raise ValueError(f'changed input: {path.name}')
    data = TrajectoryDataset.load(SOURCE)
    data.verify_images(SOURCE.parent)
    rows = load_dataset(SOURCE/'train.jsonl')
    if rows != data.export(SOURCE.parent):
        raise ValueError('source export drift')
    plan = {r['step_uid']: r for r in map(json.loads, (SOURCE/'supervision.jsonl').open())}
    hints = {r['step_uid']: r for r in map(json.loads, INDEX.open())}
    return data, rows, annotate(data, plan, hints, SOURCE.parent)


def save_candidate(out, data, rows, audit, summary):
    if out.exists() or out.is_symlink() or out.parent != SOURCE.parent:
        raise ValueError('use a new directory directly under var/')
    with tempfile.TemporaryDirectory(dir=out.parent, prefix='.skill-') as tmp:
        stage = Path(tmp) / out.name
        stage.mkdir(mode=0o700)
        shutil.copytree(SOURCE/'images', stage/'images')
        for step in data.steps:
            obs = step['observation']
            obs['path'] = str(Path(out.name) / Path(obs['path']).relative_to(SOURCE.name))
        exported = data.export(out.parent)
        for old, new, sample in zip(rows, exported, data.sampling, strict=True):
            path = out / Path(old['image']).relative_to(SOURCE)
            if new != {**old, 'image': str(path), 'sft_bucket': sample['sft_bucket']}:
                raise ValueError('training content changed')
        qc = json.loads((SOURCE/'qc.json').read_bytes())
        qc.update(dataset_version=out.name, source_dataset=SOURCE.name, policy_version=POLICY,
                  curriculum=dict(inputs=HASHES, capacities=summary['capacities']))
        files = data.files(qc, exported)
        files['qc.json'] = json.dumps(qc, indent=2)
        files['recovery-audit.jsonl'] = jsonl(audit)
        files['summary.json'] = json.dumps(summary, indent=2)
        for name, text in files.items():
            (stage / name).write_text(text)
        restored = TrajectoryDataset.load(stage)
        restored.verify_images(stage.parent)
        if restored.export(out.parent) != list(map(json.loads, (stage/'train.jsonl').open())):
            raise ValueError('skill export drift')
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        stage.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='new directory under var/; omit for read-only capacity audit')
    parser.add_argument('--plan', type=Path, help='preview with 3 epochs, effective batch 32, seed 42')
    args = parser.parse_args()
    data, rows, audit = read_input()
    labelled = data.export(SOURCE.parent)
    summary = dict(policy=POLICY, source=SOURCE.name, rows=len(rows), tasks=len({r['group_id'] for r in rows}),
                   capacities=Counter(r['sft_bucket'] for r in labelled), recovery=Counter(a['result'] for a in audit),
                   skills=Counter(tag for x in data.sampling for tag in x['curriculum']['skills']),
                   reasons=Counter(x['curriculum']['reason'] for x in data.sampling))
    if args.plan:
        conf = json.loads(args.plan.read_bytes())
        options = dict(epochs=3, batch_size=1, gradient_accumulation=32, seed=42, shuffle=True, learning_rate=5e-5)
        plan = make_plan(labelled, conf, **options)
        summary['preview'] = plan.summary
        summary['config'] = conf
        summary['training_preview_options'] = options
        exposure = Counter(plan.order)
        histograms = defaultdict(Counter)
        for i, row in enumerate(labelled):
            histograms[row['sft_bucket']][exposure[i]] += 1
        summary['exposure_histograms'] = dict(histograms)
    if args.out:
        save_candidate(args.out.absolute(), data, rows, audit, summary)
    print(json.dumps({k:v for k,v in summary.items() if k != 'preview'}, indent=2))
    if args.plan:
        print(json.dumps({k:v for k,v in plan.summary.items() if k != 'curve'}, indent=2))


if __name__ == '__main__':
    main()
