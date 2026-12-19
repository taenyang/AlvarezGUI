"""Isolated KVM check of OSWorld final scoring; no scheduler, model, or platform writes.

Two fresh guests save a text file as their last allowed action. A third runs
an unmodified VS Code task with DONE but no edits (negative control).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from alvarezgui.config import Settings
from alvarezgui.consumer import Consumer
from alvarezgui.node_agent import osworld_tasks as ow
from alvarezgui.node_agent.factory import runtime_from_settings
from alvarezgui.node_agent.osworld import OsworldRuntime

if __package__:
    from .bench_osworld import check_volumes_removed, graceful_stop, preflight
else:
    from bench_osworld import check_volumes_removed, graceful_stop, preflight


NEGATIVE = 'vs_code/276cc624-87ea-4f08-ab93-f770e3790175'
SAVE = {
    'instruction': 'Type hello and save the test document.',
    'config': [
        {'type': 'execute', 'parameters': {'command': ['touch', '/tmp/ow-compare.txt']}},
        {'type': 'launch', 'parameters': {'command': ['gedit', '/tmp/ow-compare.txt']}},
        {'type': 'sleep', 'parameters': {'seconds': 2}},
    ],
    'evaluator': {
        'func': 'compare_text_file',
        'result': {'type': 'vm_file', 'path': '/tmp/ow-compare.txt', 'dest': 'actual.txt'},
        'expected': {'type': 'cache_file', 'path': 'expected.txt'},
    },
}


class Replay(Consumer):
    """Use the real episode loop with fixed actions and a memory-only step log."""

    def __init__(self, runtime, actions):
        self.runtime = runtime
        self.actions = actions
        self.records = []
        self.lease_ttl = None

    def _store_call(self, method, *args):
        if method == 'get_execution_context':
            return dict(status='RUNNING_ENV', task_type='osworld', current_step=len(self.records),
                        max_steps=len(self.actions), eval_id='isolated')
        if method == 'record_step':
            self.records.append(dict(step=args[2], action=args[4], reward=args[5], done=args[6]))
        elif method not in ('heartbeat_lease', 'clear_sandbox_if_terminal'):
            raise AssertionError(method)
        return True

    def _next_action(self, context, *args):
        return self.actions[context['current_step']], None

    def _upload_observation(self, observation, sandbox_id):
        return observation

    def _destroy(self, sandbox_id):
        # The enclosing batch owns teardown, after optional read-only comparisons.
        pass


def compare_saved_file(runtime, sid):
    """Grade one unchanged, real guest file with independent evaluator caches."""
    desktop = ow.upstream_module('desktop_env.desktop_env').DesktopEnv
    env = copy.copy(runtime._environment(sid))
    upstream_cache = runtime.config.state_dir.resolve() / 'upstream' / sid
    upstream_cache.mkdir(parents=True)
    env.cache_dir = str(upstream_cache)
    env.setup_controller = copy.copy(env.setup_controller)
    env.setup_controller.reset_cache_dir(env.cache_dir)
    env.enable_proxy = False
    env.action_history = ['WAIT']  # step limit, not FAIL
    task = copy.deepcopy(SAVE)
    task['evaluator']['func'] = 'diff_text_file'
    desktop._set_evaluator_info(env, task)
    before = runtime._guest_file(sid, '/tmp/ow-compare.txt')
    if before != b'hello\n':
        raise RuntimeError('expected the saved hello document')
    checks = []
    for gold, expected in [('hello\n', 1.0), ('other\n', 0.0), ('hello\nother\n', 2/3)]:
        (upstream_cache / 'expected.txt').write_text(gold)
        runtime._cached(sid, 'expected.txt').write_text(gold)
        upstream = desktop.evaluate(env)
        local = ow.score(task['evaluator'], lambda spec: runtime._getter(sid, spec))
        if upstream != local or local != expected:
            raise RuntimeError(f'file scoring mismatch: {upstream} vs {local}, expected {expected}')
        for cache in (upstream_cache, runtime._cache_dir(sid)):
            if (cache / 'actual.txt').read_bytes() != before:
                raise RuntimeError('getter changed the saved document')
        checks.append(dict(upstream=upstream, local=local))
    if runtime._guest_file(sid, '/tmp/ow-compare.txt') != before:
        raise RuntimeError('guest document changed during comparison')
    return dict(sha256=hashlib.sha256(before).hexdigest(), checks=checks)


def run_case(runtime, sid, index, compare=False):
    reference = index != 1
    key = NEGATIVE if index == 2 else 'probe/save'
    start = time.monotonic()
    runtime.initialize_task(sid, 'osworld', 'osworld:' + key, '', reference_timing=reference)
    initialized = time.monotonic()
    actions = [{'type': 'terminate'}]
    if index != 2:
        runtime._cached(sid, 'expected.txt').write_text('hello\n')
        actions = [{'type': 'text', 'text': 'hello'}, {'type': 'hotkey', 'keys': ['ctrl', 's']}]
    replay = Replay(runtime, actions)
    replay._run_episode('test', 'test', sid, 'isolated')
    elapsed = time.monotonic() - initialized
    records = replay.records
    reward = records[-1]['reward']
    if ([r['action'] for r in records] != actions or not records[-1]['done']
            or reward['total'] != float(index != 2)
            or reward['termination_reason'] != ('terminate' if index == 2 else 'max_steps')
            or reward['osworld_timing'] != ('reference' if reference else 'fast')
            or (reference and (initialized - start < 60 or elapsed < 20))):
        raise RuntimeError(f'unexpected result for {sid}: {records}')
    case = dict(task=key, init_s=round(initialized - start, 3), interaction_and_grade_s=round(elapsed, 3),
                records=records)
    if compare and index != 2:
        case['file_parity'] = compare_saved_file(runtime, sid)
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env-file', type=Path, default=Path('var/osworld.env'))
    parser.add_argument('--port-base', type=int, default=29700)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--compare', action='store_true', help='also grade the same file with DesktopEnv.evaluate')
    args = parser.parse_args()
    settings = Settings(_env_file=('.env', args.env_file))
    config = runtime_from_settings(settings).config
    os.environ['ALVAREZ_OSWORLD_TASKS_DIR'] = str(config.tasks_dir)
    if settings.runtime_backend != 'osworld' or not config.template_dir:
        parser.error('requires an OSWorld worker with a template')
    if args.report.exists():
        parser.error('use a new report path')
    if set(range(args.port_base, args.port_base + 9)).intersection(
            range(config.port_base, config.port_base + 3 * config.capacity)):
        parser.error('probe and worker ports overlap')
    preflight(args.port_base, 3, config.memory)
    tag = 'bench-' + uuid.uuid4().hex[:12]
    ids = [f'{tag}-{i}' for i in range(3)]
    volumes = set()
    with tempfile.TemporaryDirectory(dir='var', prefix='ow-bench-') as tmp, graceful_stop() as check:
        tasks = Path(tmp).resolve() / 'examples'
        (tasks / 'probe').mkdir(parents=True)
        (tasks / 'probe/save.json').write_text(json.dumps(SAVE))
        (tasks / 'vs_code').symlink_to(config.tasks_dir.resolve() / 'vs_code', target_is_directory=True)
        runtime = OsworldRuntime(replace(config, state_dir=Path(tmp), tasks_dir=tasks,
                                         port_base=args.port_base, capacity=3))
        try:
            with ThreadPoolExecutor(3) as pool:
                list(pool.map(lambda i: runtime.create(ids[i], reference_timing=i != 1), range(3)))
                names = [runtime._container_name(sid) for sid in ids]
                fmt = '{{range .Mounts}}{{if eq .Type "volume"}} {{.Name}}{{end}}{{end}}'
                volumes.update(runtime._docker('inspect', '-f', fmt, *names).stdout.decode().split())
                if runtime.restored != set(ids):
                    raise RuntimeError('unexpected cold boot')
                check()
                results = list(pool.map(lambda i: run_case(runtime, ids[i], i, args.compare), range(3)))
        finally:
            with ThreadPoolExecutor(3) as pool:
                list(pool.map(runtime.destroy, [sid for sid in ids if sid in runtime._sandboxes]))
            if runtime._docker('ps', '-aq', '--filter', 'name=alvarez-osworld-' + tag + '-').stdout.strip():
                raise RuntimeError(f'leftover containers for {tag}')
            check_volumes_removed(runtime, volumes)
        check()
        with args.report.open('x') as report:
            json.dump(dict(tag=tag, cases=results, volumes_removed=len(volumes)), report, indent=2)
    print(f'{tag}: both saves scored 1, unedited VS Code scored 0; {len(volumes)} volumes removed')


if __name__ == '__main__':
    main()
