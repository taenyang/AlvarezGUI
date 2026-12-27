"""Build a sibling memory-protocol candidate from a verified Android trajectory dataset.

No model calls, no publication, no updates to the source. Images remain referenced
by their existing content-addressed paths under the common dataset root.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

from alvarezgui import working_memory as wm
from alvarezgui.policy_training import load_dataset, validate_rows
from alvarezgui.node_agent.android_world_tasks import official_max_steps
from alvarezgui.rsi_policy import POLICY, excluded_seed
from alvarezgui.trajectory import FORMAT, TrajectoryDataset, jsonl


# Optional, narrowly scoped repair: only these audited source timelines, never
# every episode rejected by the legacy replay filter. Keep the errors as context.
CALENDAR_ARCHIVE = '8961b374ed1b117cfc829f3d27c3f6a38928d2ec64fcad8f660b3f04e0d46b98'
CALENDAR_TASKS = {'SimpleCalendarAddOneEvent', 'SimpleCalendarAddOneEventTomorrow',
                  'SimpleCalendarAddOneEventRelativeDay', 'SimpleCalendarAddOneEventInTwoWeeks',
                  'SimpleCalendarAddRepeatingEvent'}


def recover_calendar(data: TrajectoryDataset, root: Path) -> dict:
    directory = root / 'teacher-v8-thought'
    if hashlib.sha256((directory / 'manifest.json').read_bytes()).hexdigest() != CALENDAR_ARCHIVE:
        raise ValueError('calendar source differs from audited snapshot')
    archive = TrajectoryDataset.load(directory)
    selected = [e for e in archive.episodes if e['task_name'] in CALENDAR_TASKS and e['task_seed'] == 702]
    if (excluded_seed(702) or len(selected) != 5 or {e['task_name'] for e in selected} != CALENDAR_TASKS
            or {e['episode_uid'] for e in data.episodes} & {e['episode_uid'] for e in selected}):
        raise ValueError('unexpected or duplicate calendar source')
    errors = targets = 0
    for episode in selected:
        uid = episode['episode_uid']
        steps = sorted((s for s in archive.steps if s['episode_uid'] == uid), key=lambda s: s['step_id'])
        if (len(steps) > official_max_steps(episode['task_name']) or
                [s['step_id'] for s in steps] != list(range(episode['step_count']))):
            raise ValueError('invalid calendar timeline')
        data.episodes.append(episode)
        for i, step in enumerate(steps):
            sup = step['supervision']
            if not step['decision'] or not step['observation'] or step['actor'] != 'teacher':
                raise ValueError('incomplete calendar evidence')
            data.steps.append(step)
            if not sup['eligible']:
                if sup['kind'] != 'mistake':
                    raise ValueError('unexplained calendar gap')
                errors += 1
                continue
            recovery = i > 0 and not steps[i-1]['supervision']['eligible']
            data.sampling.append(dict(sample_id=step['legacy_id'], step_uid=step['step_uid'], role='protected_replay',
                                      weight=1, weight_reason='default', sft_bucket='recovery' if recovery else 'hard'))
            targets += 1
    if (targets, errors) != (120, 16):
        raise ValueError('calendar supervision differs from audited snapshot')
    return dict(manifest_sha256=CALENDAR_ARCHIVE, episodes=[e['legacy_episode_id'] for e in selected],
                targets=targets, history_only=errors)


def copy_support(rows: list[dict]) -> dict:
    """Exact text availability in rendered context; not a visual or success metric."""
    hits, checked = [], []
    for row in rows:
        action = json.loads(row['conversations'][-1]['content'])
        text = action.get('text', '').strip().lower()
        if action['type'] != 'text' or len(text) < 4 or text in row['instruction'].lower():
            continue
        history = wm.compact_history(row['history'], row.get('memory_profile'))
        checked.append(row['id'])
        sources = [h.get(k, '') for h in history for k in ('text', 'thought')]
        if any(text in value.lower() for value in sources + list(row.get('memory', {}).values())):
            hits.append(row['id'])
    return dict(checked=len(checked), hits=len(hits), missing=sorted(set(checked) - set(hits)))


def split_gated(data: TrajectoryDataset, rows: list[dict]) -> list[dict]:
    """Reserve whole positive episodes before augmentation, keeping at least two per task."""
    positives = {}
    for row in rows:
        if json.loads(row['conversations'][-1]['content'])['memory_update']:
            positives.setdefault(row['group_id'], set()).add(row['episode_id'])
    # Prefer the recovery episodes absent from Joint v1, then use stable IDs (not model scores).
    def order(eid):
        return (not eid.endswith(':702'), hashlib.sha256(eid.encode()).digest())

    held = {min(group, key=order) for group in positives.values() if len(group) >= 3}
    uids = {e['episode_uid'] for e in data.episodes if e['legacy_episode_id'] in held}
    keys = {s['step_uid'] for s in data.steps if s['episode_uid'] in uids}
    data.episodes = [e for e in data.episodes if e['episode_uid'] not in uids]
    data.steps = [s for s in data.steps if s['step_uid'] not in keys]
    data.sampling = [s for s in data.sampling if s['step_uid'] not in keys]
    data.corrections = [s for s in data.corrections if s['step_uid'] not in keys]
    return [r for r in rows if r['episode_id'] in held]


def convert(source: Path, output: Path, tokenizer_path: Path, *, structured: bool = False,
            calendar_recovery: bool = False, gated: bool = False) -> dict:
    from tokenizers import Tokenizer

    source = source.resolve(strict=True)
    if output.is_symlink() or output.exists() or output.parent.resolve() != source.parent:
        raise ValueError('output must be an unused sibling directory')
    root = source.parent
    data = TrajectoryDataset.load(source)
    if data.output_format != FORMAT or data.legacy_archive:
        raise ValueError('expected canonical thought-action-v1 source')
    original = load_dataset(source / 'train.jsonl')
    if data.export(root) != original:
        raise ValueError('source export does not reproduce canonical decisions')
    if structured and gated:
        raise ValueError('choose either structured or gated')
    structured = structured or gated
    recovery = None
    if calendar_recovery:
        if not structured:
            raise ValueError('calendar recovery requires structured memory')
        recovery = recover_calendar(data, root)
        original = data.export(root)
    data.verify_images(root)
    profile = wm.GATED if gated else wm.COMPACT if structured else None
    data.enable_memory(profile=profile)
    rows = data.export(root)
    holdout = []
    if gated:
        holdout = split_gated(data, rows)
        if not holdout:
            raise ValueError('no eligible complete episodes for v3 holdout')
        held = {r['episode_id'] for r in holdout}
        original = [r for r in original if r['episode_id'] not in held]
        rows = data.export(root)
        data.add_memory_views(rows)
        rows = data.export(root)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    counts = Counter()
    max_memory = max_completion = 0
    by_step = {(r['episode_id'], r['step_id']): r for r in original}
    if [r['id'] for r in rows if 'memory_variant' not in r] != [r['id'] for r in original]:
        raise ValueError('canonical sample order changed')
    for new in rows:
        old = by_step[new['episode_id'], new['step_id']]
        content = new['conversations'][-1]['content']
        target = json.loads(content)
        delta = wm.operations(target.pop('memory_update'), profile)
        if (target != json.loads(old['conversations'][-1]['content']) or new['history'][-8:] != old['history']
                or any(old.get(k) != new.get(k) for k in ('episode_id', 'step_id', 'image', 'instruction',
                                                          'reward', 'done', 'sft_bucket', 'sft_weight', 'sft_supervision'))):
            raise ValueError(f"source supervision changed: {old['id']}")
        wm.check_tokens(new['memory'], tokenizer, content)
        wm.check_tokens(wm.apply(new['memory'], delta, profile=profile), tokenizer)
        max_memory = max(max_memory, len(tokenizer.encode(wm.encode(new['memory']), add_special_tokens=False).ids))
        max_completion = max(max_completion, len(tokenizer.encode(content, add_special_tokens=False).ids))
        if structured:
            counts.update(overwrites=len(delta.get('set', {}).keys() & new['memory'].keys()),
                          deletions=len(delta.get('delete', [])),
                          source_writes=sum(k.startswith('source_') for k in delta.get('set', {})))
        counts.update(rows=1, nonempty_input=int(bool(new['memory'])), nonempty_update=int(bool(delta)),
                      action_only=int(new.get('sft_supervision') == 'action_only'),
                      longer_history=int(len(new['history']) > 8))
    report = dict(counts, episodes=len(data.episodes), tasks=len({r['group_id'] for r in rows}),
                  max_memory_tokens=max_memory, max_completion_tokens=max_completion,
                  source_manifest_sha256=hashlib.sha256((source / 'manifest.json').read_bytes()).hexdigest(),
                  tokenizer_sha256=hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
                  memory_source=('structured-bootstrap-v3' if gated else 'structured-bootstrap-v2' if structured else 'extractive-v1'),
                  visual_review=False,
                  visibility_before=wm.visibility_report(original), visibility_after=wm.visibility_report(rows))
    qc = dict(dataset_version=output.name, output_format=wm.FORMAT, schema_version='android-sft-v1',
              policy_version=POLICY['version'], stage_versions=POLICY['stage_versions'],
              round_id=None, source_dataset=source.name, base=dict(model=None, dataset_version=source.name),
              rows=len(rows), selection='memory-bootstrap', candidate_only=True, migration=report,
              added=[], corrections={}, replay_pool={'selected': {}}, episodes=len(data.episodes))
    if structured:
        before, after = copy_support(original), copy_support(rows)
        report.update(calendar_recovery=recovery, copy_before=before, copy_after=after,
                      rendered_actions=wm.ACTION_WINDOW, rendered_thoughts=wm.THOUGHT_WINDOW)
        qc['memory_profile'] = profile
    if gated:
        validate_rows(holdout, wm.FORMAT, 'sft')
        held_text = jsonl(holdout)
        report.update(rendered_actions=wm.WINDOW, rendered_thoughts=wm.GATED_THOUGHTS,
                      variants=dict(Counter(r.get('memory_variant', 'canonical') for r in rows)),
                      cold_writes=sum(not r['memory'] and bool(json.loads(r['conversations'][-1]['content'])['memory_update'])
                                      for r in rows),
                      holdout=dict(episodes=sorted(held), rows=len(holdout), sha256=hashlib.sha256(held_text.encode()).hexdigest()))
    files = data.files(qc, rows)
    if gated:
        files['holdout.jsonl'] = held_text
    with tempfile.TemporaryDirectory(dir=root, prefix='.memory-') as tmp:
        stage = Path(tmp) / output.name
        stage.mkdir(mode=0o700)
        for name, text in files.items():
            (stage / name).write_text(text, encoding='utf-8')
        (stage / 'qc.json').write_text(json.dumps(qc, ensure_ascii=False, indent=2))
        restored = TrajectoryDataset.load(stage)
        persisted = load_dataset(stage / 'train.jsonl')
        validate_rows(persisted, wm.FORMAT, 'sft')
        if restored.export(root) != persisted or persisted != rows:
            raise ValueError('memory export roundtrip failed')
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage.rename(output)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--tokenizer', type=Path, required=True, help='student tokenizer.json')
    parser.add_argument('--structured', action='store_true', help='Memory v2: compact history and semantic slots')
    parser.add_argument('--gated', action='store_true', help='Memory v3: episode holdout and reconstruction views')
    parser.add_argument('--calendar-recovery', action='store_true', help='include five pinned training timelines')
    args = parser.parse_args()
    print(json.dumps(convert(args.source, args.output, args.tokenizer, structured=args.structured,
                             calendar_recovery=args.calendar_recovery, gated=args.gated), indent=2))
