"""Preview AndroidWorld RL config.tasks from a finished evaluation. Never enqueue work."""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from alvarezgui import rsi
from alvarezgui.console_store import ACTIVE_STATUSES
from alvarezgui.db import connect
from alvarezgui.node_agent.android_world_tasks import (
    NOOP_EVAL_TASKS, TRAIN_SEEDS, instruction, parse_app_image, runtime_for_task,
)
from alvarezgui.registry import TrainingConfig
from alvarezgui.rsi_policy import excluded_seed


def source_trials(db, eval_id, version):
    spec = db.execute(
        """SELECT model_versions, trials_per_task, seeds, step_budget, temperature, task_set,
                  EXISTS (SELECT 1 FROM tasks WHERE eval_id = evaluations.eval_id AND status = ANY(%s)) AS active
           FROM evaluations WHERE eval_id = %s""", (list(ACTIVE_STATUSES), eval_id)).fetchone()
    if not spec or version not in spec['model_versions']:
        raise ValueError('evaluation or model version not found')
    if spec['active']:
        raise ValueError('evaluation still active')
    n = rsi.GATE3['eval_trials']
    if (spec['step_budget'] != 'official' or spec['temperature'] != 0 or spec['trials_per_task'] != n
            or spec['seeds'] != list(range(n)) or len(spec['task_set']) != len(rsi.EVAL_IMAGES)
            or {t['app_image'] for t in spec['task_set'] if t['task_type'] == 'android_world' and not t.get('instruction')}
            != rsi.EVAL_IMAGES):
        raise ValueError('expected the full official AndroidWorld evaluation')
    return rsi.fetch_trials(db, eval_id, official=True)


def reserved_seeds(datasets):
    used = defaultdict(set)
    for root in datasets:
        with (root / 'episodes.jsonl').open() as episodes:
            for row in map(json.loads, episodes):
                used[row['task_name']].add(int(row['task_seed']))
        holdout = root / 'holdout.jsonl'
        if holdout.exists():
            with holdout.open() as rows:
                for row in map(json.loads, rows):
                    task, seed = parse_app_image(row['app_image'])
                    used[task].add(seed)
    return used


def build_pool(trials, version, used, variants):
    buckets, _ = rsi.complete_diagnosis(trials, version)
    if sum(map(len, buckets.values())) != len(rsi.EVAL_NAMES):
        raise ValueError('incomplete scored trials for selected model')
    pools = defaultdict(list)
    counts = {}
    eligible = [s for s in TRAIN_SEEDS if not excluded_seed(s)]
    for entry in buckets['flaky']:
        task = entry['task']
        if task in NOOP_EVAL_TASKS:
            continue
        seeds = [s for s in eligible if s not in used.get(task, ())]
        random.Random(task).shuffle(seeds)
        goals = set()
        # Some tasks have constant instructions even when their initial states vary.
        for seed in seeds[:64]:
            goal = instruction(task, seed)
            if goal in goals:
                continue
            goals.add(goal)
            pools[runtime_for_task(task)].append({'task_type': 'android_world', 'app_image': f'android_world:{task}:{seed}'})
            if len(goals) == variants:
                break
        counts[task] = len(goals)
    configs = {}
    for backend, tasks in pools.items():
        config = TrainingConfig(tasks=tasks, tasks_per_round=min(8, len(tasks)))
        configs[backend] = config.model_dump(exclude_unset=True, exclude_none=True)
    return {'base_model': version, 'variants_per_task': variants, 'selected': counts, 'pools': configs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('eval_id')
    parser.add_argument('version')
    parser.add_argument('--exclude-dataset', type=Path, required=True, action='append')
    parser.add_argument('--variants', type=int, default=5, choices=range(1, 17))
    args = parser.parse_args()
    with connect() as db:
        db.read_only = True
        # Keep the activity check and trial selection on the same snapshot during retries.
        db.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ')
        trials = source_trials(db, args.eval_id, args.version)
    report = build_pool(trials, args.version, reserved_seeds(args.exclude_dataset), args.variants)
    print(json.dumps({'eval_id': args.eval_id, **report}, indent=2))


if __name__ == '__main__':
    main()
