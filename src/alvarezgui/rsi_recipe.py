"""Deterministic, two-phase RSI recipe selection. No teacher or evaluation calls."""
from __future__ import annotations

from collections import Counter
from math import ceil

from alvarezgui import native_tools as nt
from alvarezgui.registry import SFTRecipeConfig
from alvarezgui.rsi_policy import ASSEMBLE
from alvarezgui.rsi_replay import base_training_run
from alvarezgui.sft_plan import classify, make_plan

VERSION = 'incremental-v1'
DEFAULT_TRAINING = SFTRecipeConfig(finetuning_method='lora', train_merger_mlp=True, output_format=nt.ANDROID,
                                   learning_rate=ASSEMBLE['learning_rate'], epochs=ASSEMBLE['epochs'],
                                   gradient_accumulation=32, cache_preprocessed=True, resume_every_updates=10, seed=0)


def compatible_training(config: SFTRecipeConfig) -> bool:
    if config.output_format == nt.ANDROID:
        return config.finetuning_method == 'lora' and config.train_merger_mlp
    return config.rsi_compatible


def recipe_inputs(connection, version, buckets, history, *, output_format=nt.ANDROID):
    """Freeze only portable SFT controls, complete official scores and validated old-task losses."""
    run = base_training_run(connection, version)
    previous = None
    if run and run['status'] == 'SUCCEEDED' and run['algorithm'] == 'sft':
        config = run['config']
        previous = dict(run_id=run['run_id'], learning_rate=config.get('learning_rate'),
                        epochs=config.get('epochs'), seed=config.get('seed'), max_grad_norm=config.get('max_grad_norm'),
                        schedule=(config.get('sft_plan') or {}).get('schedule', 'constant'))
    scores = [row for group in buckets.values() for row in group]
    # Replay protection tracks experiments *starting* from this base. Include the
    # paired comparison that promoted it, without comparing scores across dates.
    history = dict(history)
    parent = connection.execute(
        """SELECT eval_id, targets, decision FROM rsi_rounds
           WHERE status='PROMOTED' AND model_version=%s AND eval_id IS NOT NULL
           ORDER BY updated_at DESC, round_id DESC LIMIT 1""", (version,)).fetchone()
    if parent and parent['decision'] and not parent['decision'].get('invalid', True):
        targets = {t['task'] for t in parent['targets']}
        history[parent['eval_id']] = {m['task']: m['delta'] for m in parent['decision']['tasks']['moves']
                                      if m['task'] not in targets and m['delta'] < 0}
    losses = Counter()
    for moves in history.values():
        for task, delta in moves.items():
            losses[task] += max(0, -delta)
    template = DEFAULT_TRAINING.model_copy(update={'output_format': output_format})
    return dict(version=VERSION, template=template.model_dump(mode='json'), previous=previous, tasks=len(scores),
                trials=sum(s['n'] for s in scores), successes=sum(s['ok'] for s in scores),
                zero_tasks=sum(s['ok'] == 0 for s in scores),
                history_ids=sorted(history), regressed_tasks=sum(n >= 2 for n in losses.values()),
                lost_trials=sum(losses.values()))


def generate_recipe(inputs: dict, rows: list[dict], new_rows: int) -> dict:
    """Resolve after QC and memory expansion. Only change optimization, never gates or data weights."""
    if inputs['version'] != VERSION:
        raise ValueError('未知 RSI 自动配方版本，不能改用默认参数')
    if not 0 < new_rows <= len(rows) or not inputs['trials']:
        raise ValueError('自动配方需要合格新增样本和完整计分题目')
    defaults = SFTRecipeConfig.model_validate(inputs['template'])
    if not compatible_training(defaults):
        raise ValueError('自动配方模板不兼容')
    previous = inputs['previous'] or {}
    counts = Counter(classify(rows))
    hard = counts['hard'] / len(rows)
    success = inputs['successes'] / inputs['trials']
    regression = inputs['regressed_tasks'] > 0
    # Constrain the inherited peak rather than multiplying it down on every generation.
    peak = min(previous.get('learning_rate') or 1.5e-5, 1.5e-5)
    reasons = ['沿用底座 SFT 峰值（上限 1.5e-5）' if previous.get('learning_rate') else '缺少底座 SFT 峰值，起点 1.5e-5']
    if not inputs['history_ids']:
        reasons.append('暂无有效同底座历史对照，不推断退化')
    if regression:
        peak = min(peak, 1e-5)
        reasons.append('旧题累计丢失至少两次成功，峰值不超过 1e-5，限制为一轮')
    if success >= .8:
        peak = min(peak, 1.2e-5)
        reasons.append('底座成功率至少 80%，峰值不超过 1.2e-5')
    if new_rows < 256:
        peak = min(peak, 1e-5)
        reasons.append('新增不足 256 行，峰值不超过 1e-5')
    # Repeat only a modest, underperforming run with enough genuinely new material.
    epochs = 2 if (not regression and success < .6 and 256 <= new_rows and len(rows) <= 1536
                   and new_rows * 2 >= len(rows) and (previous.get('epochs') or 1) >= 2) else 1
    reasons.append('底座成功率低于 60%，新增占比至少一半且上轮有多轮训练，补强两轮' if epochs == 2
                   else '按增量续训预算全覆盖一次')
    width = defaults.batch_size * defaults.gradient_accumulation
    updates = epochs * ceil(len(rows) / width)
    hard_heavy = hard >= .5
    stages = [
        dict(percent=40, multipliers=dict(basic=1.8 if regression else 1.5, standard=1.3,
                                          hard=.5 if hard_heavy else .7)),
        dict(percent=40, multipliers=dict(standard=1, recovery=1.2, correction=1.5)),
        dict(percent=20, multipliers=dict(basic=.8 if regression else .6, standard=.8,
                                          hard=1.6 if hard_heavy else 1.4, recovery=1.5, correction=2)),
    ]
    if updates < 3:
        stages = [dict(percent=100, multipliers={'standard': 1})]
        reasons.append('更新数不足三次，使用单阶段')
    elif hard_heavy:
        reasons.append('复杂样本占比至少一半，更多安排在后段')
    plan = dict(sampling='adaptive', stages=stages, schedule='cosine', warmup_ratio=.05 if updates > 1 else 0,
                min_lr_ratio=.1, cover_all=True, max_exposure=1 if epochs == 1 else 3)
    config = SFTRecipeConfig.model_validate(dict(defaults.model_dump(), learning_rate=peak, epochs=epochs,
        seed=previous['seed'] if previous.get('seed') is not None else defaults.seed,
        max_grad_norm=min(previous.get('max_grad_norm') or 1., 1.), sft_plan=plan))
    summary = make_plan(rows, config.sft_plan, epochs=epochs, batch_size=config.batch_size,
                        gradient_accumulation=config.gradient_accumulation, seed=config.seed,
                        shuffle=config.shuffle, learning_rate=peak).summary
    return dict(inputs=inputs, new_rows=new_rows, rows=len(rows), reasons=reasons,
                config=config.model_dump(mode='json'), plan=summary)
