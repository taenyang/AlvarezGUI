"""Project complete, verified local training recordings into desktop SFT rows."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import tempfile

from PIL import Image

from alvarezgui.action import validate_action
from alvarezgui.node_agent import osworld_tasks as ow
from alvarezgui.policy_output import policy_instruction
from alvarezgui.policy_training import validate_rows

if __package__:
    from .record_osworld_pilot import CASES, FMT
else:
    from record_osworld_pilot import CASES, FMT


WINDOW = 8


def episode(folder: Path, images: Path, image_root: Path) -> list[dict]:
    meta = json.loads((folder / 'result.json').read_bytes())
    case = folder.name
    domain = 'chrome' if case == 'chrome_board' else case
    skill, goal, actions = CASES[case]
    records = list(map(json.loads, (folder / 'actions.jsonl').read_bytes().splitlines()))
    if (meta.get('success') is not True or meta.get('precheck') is not False or not meta.get('cleaned')
            or meta['domain'] != case or meta['instruction'] != goal or meta['skill'] != skill
            or len(records) != meta['steps'] or len(records) != len(actions) + 1):
        raise ValueError(f'not a complete, verified demonstration: {folder}')
    eid = f'ow-pilot:{domain}:{skill}'
    rows, history = [], []
    for i, step in enumerate(records):
        last = i == len(actions)
        expected = {'type': 'terminate', 'reason': 'done'} if last else actions[i]
        action = validate_action(step['action'], 'desktop')
        reward = step['reward']
        if (step['step'] != i or action != expected or step['done'] is not last or reward.get('invalid_action')
                or reward['success'] is not last or reward['total'] != float(last)
                or (last and reward.get('reward_version') != 'desktop-pilot-oracle-v1')):
            raise ValueError(f'inconsistent step: {folder}/{i}')
        frame = folder / f'{i:02d}.png'
        data = frame.read_bytes()
        digest = sha256(data).hexdigest()
        if step['image'] != frame.name or step['sha256'] != digest:
            raise ValueError(f'frame mismatch: {frame}')
        with Image.open(frame, formats=['PNG']) as im:
            if im.size != (1920, 1080):
                raise ValueError('unexpected screen dimensions')
            im.verify()
        name = f'{digest}.png'
        if not (images / name).exists():
            (images / name).write_bytes(data)
        rows.append(dict(id=f'{eid}:{i}', episode_id=eid, group_id=domain, step_id=i,
                         task_type='osworld', app_image=f'osworld_train:{domain}/{skill}',
                         runtime_backend='osworld', source='scripted-desktop-pilot',
                         screen='1920x1080', image=str(image_root / name), image_sha256=digest,
                         instruction=goal, history=history, history_steps=WINDOW,
                         done=last, reward=reward, output_format=FMT,
                         conversations=[dict(role='user', content=policy_instruction(goal, FMT, history)),
                                        dict(role='assistant', content=json.dumps(action, separators=(',', ':')))]))
        history = (history + [action])[-WINDOW:]
    return rows


def build(root: Path, destination: Path, tasks_dir: Path) -> dict:
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    official = set(ow.no_drive_tasks()) | ow.DRIVE_TASKS
    goals = {ow.instruction(*name.split('/'), directory=tasks_dir).strip().casefold() for name in official}
    if not official or {s[1].strip().casefold() for s in CASES.values()} & goals:
        raise ValueError('empty evaluation catalog or evaluation prompt overlap')
    selected = {}
    for result in sorted(root.glob('pass*/*/result.json')):
        if json.loads(result.read_bytes())['success']:
            selected[result.parent.name] = result.parent
    if set(selected) != set(CASES):
        raise ValueError(f'case mismatch: {sorted(set(CASES) ^ set(selected))}')
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / destination.name
        images = stage / 'images'
        images.mkdir(parents=True)
        rows, provenance = [], []
        for name in CASES:
            folder = selected[name]
            part = episode(folder, images, destination / 'images')
            rows.extend(part)
            provenance.append(dict(episode_id=part[0]['episode_id'], domain=part[0]['group_id'],
                                   steps=len(part), recording=str(folder.relative_to(root)),
                                   actions_sha256=sha256((folder / 'actions.jsonl').read_bytes()).hexdigest(),
                                   result_sha256=sha256((folder / 'result.json').read_bytes()).hexdigest()))
        if len({r['id'] for r in rows}) != len(rows):
            raise ValueError('duplicate row id')
        validate_rows(rows, FMT, 'sft')
        for file, items in [('train.jsonl', rows), ('episodes.jsonl', provenance)]:
            (stage / file).write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in items))
        report = dict(dataset_version=destination.name, schema_version='desktop-sft-v1', output_format=FMT,
                      source='scripted-desktop-pilot', controller='OSWorld PythonController',
                      evaluation_entries_checked=len(official), official_evaluation_trajectories=0,
                      custom_oracle=True, history_steps=WINDOW, sample_count=len(rows), episodes=len(selected),
                      domains=Counter(e['domain'] for e in provenance), unique_images=len(list(images.iterdir())),
                      actions=Counter(json.loads(r['conversations'][-1]['content'])['type'] for r in rows),
                      sha256={f.name: sha256(f.read_bytes()).hexdigest() for f in stage.glob('*.jsonl')})
        (stage / 'manifest.json').write_text(json.dumps(report, indent=2))
        stage.rename(destination)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recordings', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--tasks-dir', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.recordings, args.destination, args.tasks_dir), indent=2))
