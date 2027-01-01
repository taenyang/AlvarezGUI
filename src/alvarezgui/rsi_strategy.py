"""Versioned operator choices. Acceptance and replay trust are server policy, not form fields."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from typing import Literal

from psycopg.types.json import Json
from pydantic import BaseModel, ConfigDict, Field, model_validator

from alvarezgui import native_tools as nt, rsi_audit, rsi_native, working_memory as wm
from alvarezgui.h800_launcher import CFS_ROOT
from alvarezgui.registry import RecipeName, RecipeRef, RegistryStore, SFTRecipeConfig, VersionNotFoundError
from alvarezgui.rsi_policy import ASSEMBLE, POLICY, STAGES
from alvarezgui.rsi_replay import base_dataset, load_pool
from alvarezgui.rsi_recipe import VERSION as AUTO_VERSION, DEFAULT_TRAINING, compatible_training, recipe_inputs

Teacher = Literal['gpt-6.3-astra', 'claude-opus-5-5']
RECORD = STAGES['record']['thresholds']
GATE = STAGES['gate3']['thresholds']


class Strategy(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, validate_default=True, allow_inf_nan=False, frozen=True)
    p0: int = Field(default=6, ge=2, le=6)
    p1: int = Field(default=4, ge=2, le=6)
    p2: int = Field(default=2, ge=2, le=6)
    primary: Teacher = 'gpt-6.3-astra'
    fallback: Teacher = 'claude-opus-5-5'
    attempts_per_seed: int = Field(default=RECORD['attempts_per_seed'], ge=2, le=5)
    failed_seeds: int = Field(default=RECORD['failed_seeds'], ge=3, le=10)
    workers: int = Field(default=8, ge=1, le=8)
    emulator_workers: int = Field(default=2, ge=1, le=2)
    replay_fraction: float = Field(default=ASSEMBLE['replay_fraction'], ge=.01, le=1)
    protected_rows_per_new_row: float = Field(default=ASSEMBLE['protected_rows_per_new_row'], ge=0, le=1)
    max_new_rows_per_task: int = Field(default=ASSEMBLE['max_new_rows_per_task'], ge=1, le=720)
    correction_weight: float = Field(default=ASSEMBLE['correction_weight'], ge=1, le=10)
    memory_rebuild: bool = True
    same_state: bool = True
    include_flaky: bool = False
    recipe: RecipeRef | None = None

    @model_validator(mode='after')
    def validate_choices(self):
        if self.primary == self.fallback:
            raise ValueError('主教师和备用教师不能相同')
        if not self.p0 >= self.p1 >= self.p2:
            raise ValueError('每题示范数须满足 P0 ≥ P1 ≥ P2')
        return self


class SaveStrategy(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    name: RecipeName
    config: Strategy


class StrategyPreview(BaseModel):
    model_config = ConfigDict(extra='forbid')
    base_version: str = Field(min_length=1, max_length=200)
    prev_eval_id: str = Field(min_length=1, max_length=100)
    config: Strategy


def training_config(connection, cfg: Strategy) -> SFTRecipeConfig:
    training = RegistryStore(connection).recipe_config(cfg.recipe) if cfg.recipe else DEFAULT_TRAINING
    if not compatible_training(training):
        raise ValueError('策略需要 LoRA + merger 的 Android 原生工具配方')
    if training.sft_plan and training.sft_plan.correction_weight is not None:
        raise ValueError('请清空训练配方中的纠错步权重，由 RSI 策略统一设置')
    return training


def catalog(connection) -> dict:
    from alvarezgui.rsi import EVAL_NAMES
    versions = connection.execute('SELECT * FROM rsi_strategies ORDER BY version DESC').fetchall()
    return dict(policy_version=POLICY['version'], gate=GATE, task_count=len(EVAL_NAMES), versions=versions,
                defaults=Strategy(same_state=False, memory_rebuild=False).model_dump(), training=DEFAULT_TRAINING.model_dump(), auto_recipe_version=AUTO_VERSION,
                fields=Strategy.model_json_schema()['properties'])


def save(connection, request: SaveStrategy) -> dict:
    training_config(connection, request.config)
    with connection.transaction():
        connection.execute("SELECT pg_advisory_xact_lock(hashtext('alvarez-rsi-strategy'))")
        return connection.execute('''INSERT INTO rsi_strategies (version, name, config)
            SELECT COALESCE(max(version), 0) + 1, %s, %s FROM rsi_strategies RETURNING *''',
            (request.name, Json(request.config.model_dump(mode='json')))).fetchone()


def resolve(connection, version: int) -> tuple[str, Strategy]:
    if version == 0:
        return '内置分级策略', Strategy()
    row = connection.execute('SELECT name, config FROM rsi_strategies WHERE version=%s', (version,)).fetchone()
    if not row:
        raise VersionNotFoundError(f'RSI 策略版本不存在：{version}')
    return row['name'], Strategy.model_validate(row['config'])


def evidence(connection, eval_id, trials):
    """At most two linked, complete official requests, never future evaluations or partial trials."""
    from alvarezgui.rsi import EVAL_NAMES, EVAL_IMAGES, complete_diagnosis, fetch_trials
    sources = connection.execute('''SELECT e.eval_id, e.model_versions, e.task_set FROM evaluations e, evaluations src
        WHERE src.eval_id=%s AND (e.eval_id=src.eval_id OR (e.created_at < src.created_at AND EXISTS (
            SELECT 1 FROM jsonb_array_elements_text(src.model_versions) m WHERE e.model_versions ? m.value)))
        AND e.step_budget='official' AND e.temperature=0 AND e.trials_per_task=4
        AND e.seeds='[0,1,2,3]'::jsonb AND jsonb_array_length(e.task_set)=%s
        AND NOT EXISTS (SELECT 1 FROM tasks t WHERE t.eval_id=e.eval_id
                        AND t.status NOT IN ('SUCCEEDED','FAILED','CANCELED'))
        ORDER BY e.created_at DESC, e.eval_id DESC LIMIT 10''', (eval_id, len(EVAL_NAMES))).fetchall()
    used, common = [], set(EVAL_NAMES)
    for source in sources:
        if not used and source['eval_id'] != eval_id:
            break
        if {t['app_image'] for t in source.pop('task_set') if t['task_type'] == 'android_world'} != EVAL_IMAGES:
            continue
        rows = trials if source['eval_id'] == eval_id else fetch_trials(connection, source['eval_id'], official=True)
        groups = [complete_diagnosis(rows, v) for v in source['model_versions']]
        if not groups or any(sum(map(len, buckets.values())) != len(EVAL_NAMES) for buckets, _ in groups):
            continue
        for _, picks in groups:
            common.intersection_update(t['task'] for t in picks)
        used.append(source)
        if len(used) == 2:
            break
    # One request alone is not evidence of repeated failures across requests.
    return used, common if len(used) == 2 else set()


def grade(picks, cfg, persistent, coverage):
    result = []
    for target in picks:
        task = target['task']
        count = coverage[task]
        tier = 'P2' if task not in persistent else ('P1' if count else 'P0')
        result.append(dict(target, priority=tier, seeds=getattr(cfg, tier.lower()), replay_count=count,
                           gap_type='skill_gap' if count else 'coverage_gap'))
    return sorted(result, key=lambda item: item['priority'])


def preview(connection, request: StrategyPreview) -> dict:
    from alvarezgui.rsi import complete_diagnosis, fetch_trials, memory_contract
    version, eid, cfg = request.base_version, request.prev_eval_id, request.config
    model = RegistryStore(connection).get_model_version(version)
    if not model or model['status'] == 'RETIRED' or model['adapter']:
        raise ValueError('需选择未退役的完整底座')
    policy = memory_contract(model)
    if policy.get('memory_profile') == wm.PATCH:
        # Native Patch has a teacher-only recorder and no derived v3 views.
        cfg = cfg.model_copy(update={'same_state': False, 'memory_rebuild': False})
    training = training_config(connection, cfg)
    native = policy.get('tool_revision') == nt.REVISION
    if native or training.output_format == nt.ANDROID or version == POLICY['initial_champion']:
        if not native or training.output_format != nt.ANDROID:
            raise ValueError('V7 底座与录制、训练协议必须一致')
        audits = {}
        pair = rsi_native.check_pair(connection, eid, version, audits=audits)
    elif policy.get('memory_profile') and training.output_format != wm.FORMAT:
        raise ValueError('结构化记忆底座不能使用 v1 训练配方')
    if cfg.same_state and (model.get('metrics') or {}).get('output_format', training.output_format) != training.output_format:
        raise ValueError('同状态纠错要求底座与训练协议一致')
    trials = fetch_trials(connection, eid, official=True, repeats=True, audits=audits if native else None)
    buckets, picks = complete_diagnosis(trials, version, include_flaky=cfg.include_flaky)
    if not picks:
        raise ValueError('该底座没有符合选题策略的完整计分操作题')
    if native:
        # No cross-day inference from unrelated requests sharing the raw base.
        sources, persistent = [dict(eval_id=eid, model_versions=pair)], set()
    else:
        sources, persistent = evidence(connection, eid, trials)
    root = CFS_ROOT / 'alvarez-data'
    name, rows = base_dataset(connection, version, root)
    if native:
        binding = rsi_native.source_binding(connection, version, name)
        pool = rsi_native.load_native_pool(root, name, rows, binding)
    else:
        pool = load_pool(root, name, rows)
    if not pool.episodes or any(r[0].get('memory_profile') != policy.get('memory_profile') for r in pool.episodes.values()):
        raise ValueError('回放池为空或记忆模板不匹配')
    coverage = Counter(e.rsplit(':', 1)[0] for e in pool.episodes)
    targets = grade(picks, cfg, persistent, coverage)
    plan = dict(config=cfg.model_dump(mode='json'), training=training.model_dump(mode='json'),
                policy_version=POLICY['version'], gate=GATE, base_version=version, prev_eval_id=eid,
                sources=sources, dataset=name, replay_episodes=len(pool.episodes), holdout=len(pool.holdout),
                replay_tasks=len(coverage), targets=targets, planned=sum(t['seeds'] for t in targets), **policy)
    if native:
        plan['replay_manifest_sha256'] = binding
        plan['audit'] = rsi_audit.summary([r for r in trials if r['version'] == version])
    if cfg.recipe is None:
        from alvarezgui.rsi import RsiStore
        history = RsiStore(connection).protection_history(version)
        plan['recipe_inputs'] = recipe_inputs(connection, version, buckets, history, output_format=training.output_format)
    plan['digest'] = hashlib.sha256(json.dumps(plan, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return plan
