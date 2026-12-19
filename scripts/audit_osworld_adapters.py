"""Inventory OSWorld setup/getter dispatch for the exact official catalog, without executing tasks."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from alvarezgui.node_agent import osworld_tasks as ow
from alvarezgui.node_agent.osworld import _first_window, _guest_setup_command

if __package__:
    from .build_osworld_task_set import official_lists
else:
    from build_osworld_task_set import official_lists


def setup_route(step: dict, initializing: bool) -> str:
    kind = step['type']
    if kind not in ow.SETUP_STEPS:
        return 'unsupported'
    if kind in ow.DRIVE_STEPS:
        return 'drive'
    if kind in ('execute', 'command', 'execute_with_verification'):
        cmd = step['parameters']['command']
        if initializing:
            actual = _guest_setup_command(cmd)
            if actual is None:
                return 'skipped_command'
            if actual != cmd:
                return 'rewritten_command'
            if cmd == ['code', '--install-extension', 'ms-python.python']:
                return 'extension_install'
        return 'verification' if kind == 'execute_with_verification' else 'command'
    if kind in ('open', 'activate_window', 'close_window', 'change_wallpaper'):
        return 'guest_http'
    if kind in ('sleep', 'download', 'chrome_open_tabs', 'update_browse_history'):
        return kind
    return 'upstream'


def getter_route(spec: dict) -> str:
    kind = spec['type']
    if kind == 'googledrive_file':
        return 'drive'
    if kind in ('page_info', 'local_file'):
        return 'upstream_checked'
    if kind == 'vm_file' and spec.get('validate_image'):
        return 'upstream_image'
    return 'local' if ow.local_getter(spec) else 'upstream'


def inventory(directory: Path) -> dict:
    default, drive = official_lists(directory)
    verified = {s['app_image'][8:] for s in ow._task_sets()['osworld-eval-verified']['tasks']}
    rows = []
    for key in default + drive:
        domain, task_id = key.split('/')
        task = ow.load_task(str(directory), domain, task_id)
        evaluator = task['evaluator']
        setup = task.get('config') or []
        getters = []
        for side in ('result', 'expected'):
            values = evaluator.get(side)
            for index, spec in enumerate(values if isinstance(values, list) else [values]):
                if spec:
                    getters.append(dict(side=side, index=index, type=spec['type'], route=getter_route(spec),
                                        options=sorted(set(spec) - {'type'})))
        row = dict(task=key, verified=key in verified, drive=key in drive, proxy=bool(task.get('proxy')),
                   first_paint=bool(_first_window(domain, setup)), metrics=evaluator['func'], getters=getters)
        for phase, steps in [('setup', setup), ('postconfig', evaluator.get('postconfig') or [])]:
            row[phase] = [dict(index=i, type=s['type'], route=setup_route(s, phase == 'setup'),
                               options=sorted(s.get('parameters') or {})) for i, s in enumerate(steps)]
        rows.append(row)
    counts = {phase: dict(Counter(item['route'] for r in rows for item in r[phase]))
              for phase in ('setup', 'postconfig', 'getters')}
    rewrites = [r['task'] for r in rows if any(item['route'] in ('skipped_command', 'rewritten_command')
                                               for item in r['setup'])]
    return dict(tasks=len(rows), verified=sum(r['verified'] for r in rows), drive=len(drive),
                routes=counts, rewritten_tasks=rewrites, entries=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tasks_dir', type=Path)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    data = inventory(args.tasks_dir.resolve())
    with args.report.open('x') as report:
        json.dump(data, report, indent=2, sort_keys=True)
    print(json.dumps({k: v for k, v in data.items() if k != 'entries'}, indent=2))


if __name__ == '__main__':
    main()
