"""Deterministic offline SFT plans shared by preview, admission and the trainer."""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

BUCKETS = ('basic', 'standard', 'hard', 'recovery', 'correction')


class Stage(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    percent: int = Field(ge=1, le=100, strict=True)
    # Relative to the peak, applied equally to all parameter groups.
    lr_factor: float = Field(default=1.0, gt=0, le=1)
    mix: dict[str, int] = Field(default_factory=dict)

    @model_validator(mode='after')
    def check_mix(self):
        if self.mix and (self.mix.keys() - set(BUCKETS) or any(n < 0 for n in self.mix.values())
                         or sum(self.mix.values()) != 100):
            raise ValueError('每阶段采样比例须为非负整数，合计 100%')
        return self


class SFTPlanConfig(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    schedule: Literal['constant', 'linear', 'cosine', 'staged'] = 'constant'
    warmup_ratio: float = Field(default=0.0, ge=0, lt=1)
    min_lr_ratio: float = Field(default=0.0, ge=0, le=1)
    sampling: Literal['original', 'task_balanced', 'curriculum'] = 'original'
    stages: list[Stage] = Field(default_factory=list, max_length=12)
    max_exposure: int | None = Field(default=None, ge=1, le=1000)
    cover_all: bool = True
    correction_weight: float | None = Field(default=None, gt=0, le=10)

    def validate_budget(self, epochs: int, shuffle: bool) -> None:
        if self.max_exposure is not None and self.max_exposure < epochs:
            raise ValueError('单行曝光上限不足以完成训练预算')
        if self.sampling != 'original' and not shuffle:
            raise ValueError('任务均衡或课程采样需要开启打乱训练样本')

    @model_validator(mode='after')
    def check_stages(self):
        staged = self.schedule == 'staged'
        curriculum = self.sampling == 'curriculum'
        if (staged or curriculum) != bool(self.stages) or (self.stages and sum(s.percent for s in self.stages) != 100):
            raise ValueError('分段学习率或课程采样需要阶段配置，训练占比合计 100%')
        if any(bool(s.mix) != curriculum or (not staged and s.lr_factor != 1) for s in self.stages):
            raise ValueError('仅课程采样需要各阶段类别占比；仅分段学习率可指定倍率')
        if self.schedule in ('constant', 'staged') and self.min_lr_ratio:
            raise ValueError('最低学习率比例仅用于线性或余弦衰减')
        return self


def _allocate(n, percentages):
    """Largest remainder, stable tie order. No rounding drift between stages."""
    counts = [n * p // 100 for p in percentages]
    for i in sorted(range(len(counts)), key=lambda i: -(n * percentages[i] % 100))[:n - sum(counts)]:
        counts[i] += 1
    return counts


def classify(rows):
    lengths = Counter()
    for row in rows:
        lengths[row['episode_id']] = max(lengths[row['episode_id']], row['step_id'] + 1)
    result = []
    for row in rows:
        length = lengths[row['episode_id']]
        bucket = row.get('sft_bucket', 'basic' if length <= 6 else 'standard' if length <= 16 else 'hard')
        if bucket not in BUCKETS:
            raise ValueError(f'unknown sft_bucket: {bucket!r}')
        result.append(bucket)
    return result


def _balanced(rows, rng, total, cap, cover):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row['group_id']].append(i)
    order = []
    if cover:
        order = list(range(len(rows)))
        rng.shuffle(order)
    tasks = list(groups)
    rng.shuffle(tasks)
    queue = deque(tasks)
    drawn = Counter()
    while len(order) < total:
        task = queue.popleft()
        pool = groups[task]
        offset = drawn[task] % len(pool)
        if not offset:
            rng.shuffle(pool)
        order.append(pool[offset])
        drawn[task] += 1
        if cap is None or drawn[task] < (cap - int(cover)) * len(pool):
            queue.append(task)
    return order


@dataclass
class SFTPlan:
    order: list[int]
    weights: list[float]  # by exposure, not by source row
    stages: list[int]  # by optimizer window
    rates: list[float]
    summary: dict


def make_plan(rows, config, *, epochs, batch_size, gradient_accumulation, seed, shuffle, learning_rate):
    cfg = SFTPlanConfig.model_validate(config)
    if not math.isfinite(learning_rate) or learning_rate <= 0 or min(epochs, batch_size, gradient_accumulation) < 1:
        raise ValueError('学习率、epochs、batch 和梯度累积必须为正')
    n = len(rows)
    total = n * epochs
    if not n or total > 2_000_000:
        raise ValueError('SFT 计划需要非空数据集，最多 200 万次样本曝光')
    if not 0 <= seed < 2**32:
        raise ValueError('seed 须在 [0, 2^32) 内')
    cfg.validate_budget(epochs, shuffle)
    width = batch_size * gradient_accumulation
    per_epoch = math.ceil(n / width)
    updates = epochs * per_epoch  # Accelerate flushes partial windows at each epoch end.
    stages = cfg.stages or [Stage(percent=100)]
    windows = _allocate(updates, [s.percent for s in stages])
    if not all(windows):
        raise ValueError('训练预算过小，存在没有优化器更新的阶段')
    warmup = math.ceil(updates * cfg.warmup_ratio)
    if warmup and (warmup >= updates or (cfg.schedule == 'staged' and warmup > windows[0])):
        raise ValueError('预热步数过多，请降低预热比例或增加更新次数')
    buckets = classify(rows)
    pools = {k: [] for k in BUCKETS}
    for i, key in enumerate(buckets):
        pools[key].append(i)
    if cfg.correction_weight is not None and not pools['correction']:
        raise ValueError('没有明确标记的 correction 样本，不能覆盖纠错权重')
    raw = [cfg.correction_weight if k == 'correction' and cfg.correction_weight is not None
           else float(r.get('sft_weight', 1)) for r, k in zip(rows, buckets)]
    if not all(0 < w <= 10 for w in raw):
        raise ValueError('sft_weight must be in (0, 10]')
    rng = random.Random(seed)
    order, rates, stage_ids, weights, report = [], [], [], [], []
    if cfg.sampling == 'original':
        for epoch in range(epochs):
            perm = list(range(n))
            if shuffle:
                random.Random(f'{seed}:{epoch}').shuffle(perm)
            order.extend(perm)
    elif cfg.sampling == 'task_balanced':
        order = _balanced(rows, rng, total, cfg.max_exposure, cfg.cover_all)
    drawn = Counter()
    for number, (stage, count) in enumerate(zip(stages, windows), 1):
        start = len(weights)
        for _ in range(count):
            u = len(rates)
            factor = stage.lr_factor
            if u < warmup:
                factor *= (u + 1) / warmup
            elif cfg.schedule in ('linear', 'cosine'):
                peak = max(0, warmup - 1)
                progress = (u - peak) / max(1, updates - 1 - peak)
                decay = 1 - progress if cfg.schedule == 'linear' else (1 + math.cos(math.pi * progress)) / 2
                factor = cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * decay
            rates.append(learning_rate * factor)
            stage_ids.append(number)
        epoch, partial = divmod(len(rates), per_epoch)
        end = epoch * n + partial * width
        if cfg.sampling == 'curriculum':
            picks = []
            quotas = _allocate(end - start, [stage.mix.get(k, 0) for k in BUCKETS])
            for key, quota in zip(BUCKETS, quotas):
                pool = pools[key]
                if stage.mix.get(key) and not pool:
                    raise ValueError(f'阶段 {number} 分配了空类别 {key}')
                if cfg.max_exposure and drawn[key] + quota > cfg.max_exposure * len(pool):
                    raise ValueError(f'阶段 {number} 的 {key} 超过曝光上限：需要 {drawn[key]+quota}，容量 {cfg.max_exposure*len(pool)}')
                for _ in range(quota):
                    offset = drawn[key] % len(pool)
                    if not offset:
                        rng.shuffle(pool)
                    picks.append(pool[offset])
                    drawn[key] += 1
            rng.shuffle(picks)
            order.extend(picks)
        indices = order[start:end]
        mean = math.fsum(raw[i] for i in indices) / len(indices)
        weights.extend(raw[i] / mean for i in indices)
        counts = Counter(buckets[i] for i in indices)
        contribution = Counter()
        for i in indices:
            contribution[buckets[i]] += raw[i] / mean / len(indices)
        report.append(dict(stage=number, updates=count, samples=len(indices), counts=counts,
                           unique=len(set(indices)), tasks=len({rows[i]['group_id'] for i in indices}),
                           action_only=sum(rows[i].get('sft_supervision') == 'action_only' for i in indices),
                           contributions=contribution, mean_weight=mean, first_lr=rates[-count], last_lr=rates[-1]))
    exposure = Counter(order)
    if cfg.cover_all and len(exposure) != n:
        missing = Counter(buckets[i] for i in range(n) if i not in exposure)
        raise ValueError(f'不能覆盖全部训练行，缺少 {dict(missing)}；调整阶段比例或增加 epochs')
    if len(order) != total or len(weights) != total:
        raise ValueError('unexpected sampling budget')
    digest = hashlib.sha256(json.dumps([cfg.model_dump(), seed, epochs, batch_size, gradient_accumulation,
                                        learning_rate, shuffle, [(r['id'], r['group_id'], k, w) for r, k, w in zip(rows, buckets, raw)],
                                        order], separators=(',', ':'), sort_keys=True).encode()).hexdigest()
    points = sorted(set(range(0, updates, max(1, math.ceil(updates / 200)))) | {updates-1, max(0, warmup-1)}
                    | {i for i in range(1, updates) if stage_ids[i] != stage_ids[i-1]})
    summary = dict(version=1, sha256=digest, samples=total, updates=updates, updates_per_epoch=per_epoch,
                   warmup_updates=warmup, unique=len(exposure), missed=n-len(exposure), max_exposure=max(exposure.values()),
                   tasks=len({rows[i]['group_id'] for i in exposure}), total_tasks=len({r['group_id'] for r in rows}),
                   explicit_buckets=sum('sft_bucket' in r for r in rows),
                   action_only=sum(r.get('sft_supervision') == 'action_only' for r in rows),
                   weighted_rows=sum(w != 1 for w in raw), capacities={k: len(v) for k, v in pools.items()},
                   stages=report, curve=[[i+1, rates[i]] for i in points])
    return SFTPlan(order, weights, stage_ids, rates, summary)
