"""RSI round logic: diagnose a paired evaluation, pick recording targets, rule on the next round.

The manual loop that produced v8 -> v15 -> v16 is: evaluate, read the per-task failures, record those
tasks again with the teacher, build a continuation dataset, train one epoch, evaluate paired, decide.
This module is the decision part of that loop, kept pure so it is testable without a database:

    rows  = [{"version": ..., "task": ..., "trial": i, "state": "ok"|"timeout"|"fail"|"invalid_output"|"infra"}]
    buckets, targets = diagnose(rows, base_version)
    decision = compare(base_rows, new_rows, targets=[t["task"] for t in targets])  # gate 3, per task

`state` comes from `classify()` on the episode result the evaluator stored.
"""
from __future__ import annotations

import json
import uuid
from collections import defaultdict
from math import comb

from psycopg.types.json import Json

from alvarezgui.config import LEGACY_EMULATOR, canonical_backend
from alvarezgui.node_agent.android_world_tasks import (
    DOCKER_TASKS, NOOP_EVAL_TASKS, TASK_SETS, official_max_steps, parse_app_image, runtime_for_task,
)
from alvarezgui import native_tools as nt, rsi_audit, rsi_native, rsi_signals, working_memory as wm
from alvarezgui.policy_output import history_steps, invalid_policy_output
from alvarezgui.registry import RecipeRef, RegistryStore
from alvarezgui.rsi_policy import ASSEMBLE, POLICY, STAGES

EVAL_TASKS = TASK_SETS["android_world-eval"]["tasks"]
EVAL_IMAGES = {spec["app_image"] for spec in EVAL_TASKS}
EVAL_NAMES = {image.split(":")[1] for image in EVAL_IMAGES}
# Read-only history and replay protection still need the old operation-only comparisons.
LEGACY_EVAL_IMAGES = {image for image in EVAL_IMAGES if image.split(":")[1] not in DOCKER_TASKS | NOOP_EVAL_TASKS}

# Fix the decision thresholds before running a round, not after seeing its results.
STAGE_VERSIONS = POLICY["stage_versions"]
GATE3 = STAGES["gate3"]["thresholds"]
RECORD = STAGES["record"]["thresholds"]


def review_goal(row: dict) -> str:
    """Use the actual recorded goal, including multiline values, not the evaluation seed's goal."""
    instruction = row.get("instruction")
    if not instruction:
        convo = row.get("conversations")
        if isinstance(convo, str):
            convo = json.loads(convo)
        if isinstance(convo, list):
            instruction = next((msg.get("content") for msg in reversed(convo[:-1])
                                if isinstance(msg, dict) and msg.get("role", "user") == "user"), None)
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("missing recorded task instruction")
    return instruction.partition("\nTap/swipe coordinates are normalized")[0]


def compatible_stage(report: dict, stage: str) -> bool:
    versions = report.get("stage_versions")
    if report.get('output_format') == nt.ANDROID:
        return (versions or {}).get(stage) == STAGE_VERSIONS[stage] and all(
            report.get(k) == v for k, v in rsi_native.CONTRACT.items())
    if versions is None and (report.get("policy") or report.get("policy_version")) in {"teacher-data-policy-v7", "teacher-data-policy-v8"}:
        versions = {"record": 7}
    if stage == 'record' and (versions or {}).get(stage) == 11:
        return True  # Same evidence contract; v11 keeps its single final intervention slot.
    # The unprofiled v21 wire and assembly contracts have not changed.
    if not report.get('memory_profile') and stage in ('record', 'assemble'):
        if (versions or {}).get(stage) == {'record': 10, 'assemble': 20}[stage]:
            return True
    # v8 logs include the evidence required to refund stale frames on resume.
    if report.get('output_format', 'thought-action-v1') == 'thought-action-v1':
        if stage == 'record' and (versions or {}).get(stage) in (8, 9):
            return True
        if stage == 'assemble' and (versions or {}).get(stage) == 19:
            return True
    return (versions or {}).get(stage) == STAGE_VERSIONS[stage]


SEEDS_BY_BUCKET = dict.fromkeys(("never", "timeout"), RECORD["min_variants"])
TARGET_ORDER = ("never", "timeout")


SCORED = {"ok", "fail", "timeout", "invalid_output"}


def classify(result: dict | None, status: str | None = None) -> str:
    """A student format failure is scored; missing grades and service errors are not."""
    if status not in (None, "SUCCEEDED", "FAILED") or not isinstance(result, dict):
        return "infra"
    reward = result.get("final_reward")
    if isinstance(reward, dict) and isinstance(reward.get("success"), bool):
        return "ok" if reward["success"] else "fail"
    if not reward and invalid_policy_output(str(result.get("error", ""))):
        return "invalid_output"
    if not reward and "maximum task steps" in str(result.get("error", "")):
        return "timeout"
    return "infra"


def scored(rows: list[dict]) -> list[dict]:
    return [row for row in rows if row["state"] in SCORED]


def diagnose(rows: list[dict], base_version: str) -> tuple[dict[str, list[dict]], list[dict]]:
    """Bucket the base model's tasks by how they fail, then turn the buckets into recording targets."""
    per_task: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row["version"] == base_version:
            per_task[row["task"]].append(row)
    buckets: dict[str, list[dict]] = {"never": [], "timeout": [], "flaky": [], "solid": []}
    for task, trials in per_task.items():
        usable = scored(trials)
        if not usable:
            continue
        ok = sum(t["state"] == "ok" for t in usable)
        timed_out = sum(t["state"] == "timeout" for t in usable)
        entry = {"task": task, "runtime_backend": runtime_for_task(task), "ok": ok, "n": len(usable), "timeout": timed_out,
                 "invalid_output": sum(t["state"] == "invalid_output" for t in usable)}
        if any(t['state'] == 'timeout' and (t.get('max_repeat') or 0) >= 5 for t in usable):
            entry['repeat_timeout'] = True
        entry['stuck_trials'] = sum(t['state'] != 'ok' and t.get('max_stuck', 0) >= 3 for t in usable)
        entry['failed_stops'] = sum(t['state']=='fail' and t.get('final_action')=='terminate' for t in usable)
        if any(t['state']=='timeout' and t.get('max_stuck',0)>=5 for t in usable):
            entry['repeat_timeout'] = True
        if usable and all('audit' in t for t in usable):
            entry['audit'] = rsi_audit.summary(usable)
        if ok == 0:
            buckets["timeout" if timed_out * 2 >= len(usable) else "never"].append(entry)
        elif ok < len(usable):
            buckets["flaky"].append(entry)
        else:
            buckets["solid"].append(entry)
    for values in buckets.values():
        values.sort(key=lambda e: (-e["n"], -e["timeout"], e["task"]))
    return buckets, targets(buckets)


def targets(buckets: dict[str, list[dict]]) -> list[dict]:
    """Every recordable 0/4 task (wrong answer, then step limit); each target says how many seeds to record.

    No cap on diagnosis. Over-budget recordings are dropped at assembly, so a task the
    teacher cannot usefully record costs recording time only. Flaky tasks are not targeted; they already pass.
    """
    return [{"task": e["task"], "bucket": b, "seeds": SEEDS_BY_BUCKET[b],
             **({'audit': e['audit'], 'focus': rsi_audit.ranked(e['audit']['needs'])} if 'audit' in e else {}),
             "repeat_timeout": e.get("repeat_timeout", False),
             "stuck_trials": e.get("stuck_trials",0), "failed_stops": e.get("failed_stops",0),
             "base_ok": e["ok"], "base_n": e["n"], "base_timeout": e["timeout"],
             "base_invalid_output": e.get("invalid_output", 0), "runtime_backend": runtime_for_task(e['task'])}
            for b in TARGET_ORDER for e in buckets.get(b, []) if e['task'] not in NOOP_EVAL_TASKS]


def _rate(rows: list[dict]) -> tuple[int, int]:
    usable = scored(rows)
    return sum(row["state"] == "ok" for row in usable), len(usable)


def _sign_test(a: int, b: int) -> float:
    """Exact two-sided binomial p for a tasks down vs b tasks up (McNemar on discordant tasks)."""
    if a + b == 0:
        return 1.0
    tail = sum(comb(a + b, i) for i in range(0, min(a, b) + 1)) / 2 ** (a + b)
    return min(1.0, 2 * tail)


def _per_task(rows: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = defaultdict(lambda: {"ok": 0, "scored": 0, "trials": 0, "timeout": 0, "slots": set()})
    for row in rows:
        entry = out[row["task"]]
        entry["trials"] += 1
        entry["slots"].add(row["trial"])
        if row["state"] in SCORED:
            entry["scored"] += 1
            entry["ok"] += row["state"] == "ok"
            entry["timeout"] += row["state"] == "timeout"
    return out


def gate_thresholds(version: int) -> dict:
    if version < 12:
        return {k: v for k, v in GATE3.items() if k != 'max_repeat_timeout_growth'}
    return GATE3


def compare(base: list[dict], new: list[dict], targets: list[str] | None = None, *,
            expected_tasks: set[str] | None = None, errors: tuple[str, ...] = (), daily: bool = False,
            gate_version: int = STAGE_VERSIONS["gate3"]) -> dict:
    """RSI gate 3: per-task paired comparison of one evaluation.

    Each evaluation task has one parameter set (seed 1000000) at temperature 0, so its trials are near
    re-runs: tasks are the unit, never trials (v14: p=0.033 by trial, 0.17 by task). A task counts only when
    both sides scored every trial; its score is the number of successful trials (0..trials).
    """
    base_tasks, new_tasks = _per_task(base), _per_task(new)
    names = sorted(expected_tasks if expected_tasks is not None else set(base_tasks) | set(new_tasks))
    slots = set(range(GATE3["old_task_trials" if daily else "eval_trials"]))  # trial IDs; the task parameter seed is in app_image
    full = [t for t in names if all(side[t]["slots"] == slots and
                                    side[t]["scored"] == side[t]["trials"] == len(slots)
                                    for side in (base_tasks, new_tasks))]
    dropped = [t for t in names if t not in full]
    dropped_rate = len(dropped) / len(names) if names else 1.0

    up = down = same = 0
    moves = []
    for task in full:
        b, n = base_tasks[task]["ok"], new_tasks[task]["ok"]
        if n > b:
            up += 1
        elif n < b:
            down += 1
        else:
            same += 1
            continue
        moves.append({"task": task, "base": f"{b}/{base_tasks[task]['trials']}",
                      "new": f"{n}/{new_tasks[task]['trials']}", "delta": n - b})
    moves.sort(key=lambda m: m["delta"])
    p = _sign_test(down, up)

    base_timeouts = sum(base_tasks[t]["timeout"] for t in full)
    new_timeouts = sum(new_tasks[t]["timeout"] for t in full)
    timeout_growth = new_timeouts / base_timeouts if base_timeouts else (1.0 if not new_timeouts else float("inf"))

    base_ok, base_n = _rate([r for r in base if r["task"] in full])
    new_ok, new_n = _rate([r for r in new if r["task"] in full])
    base_rate = base_ok / base_n if base_n else 0.0
    new_rate = new_ok / new_n if new_n else 0.0

    target_moves = []
    for task in dict.fromkeys(targets or []):
        if task in full:
            target_moves.append({"task": task, "base": base_tasks[task]["ok"], "new": new_tasks[task]["ok"],
                                 "improved": new_tasks[task]["ok"] > base_tasks[task]["ok"]})

    old_tasks = set(full) - set(targets or [])
    old_up = sum(m["task"] in old_tasks and m["delta"] > 0 for m in moves)
    old_down = sum(m["task"] in old_tasks and m["delta"] < 0 for m in moves)
    target_net = (up - old_up) - (down - old_down)
    old_base, old_new = (sum(side[t]["ok"] for t in old_tasks) for side in (base_tasks, new_tasks))
    old_n = len(old_tasks) * len(slots)
    collapses = sorted(t for t in old_tasks if base_tasks[t]["ok"] == len(slots) and not new_tasks[t]["ok"])
    # Count timeout episodes, not runs of actions. One episode can cross both thresholds.
    repeat_timeouts = {}
    reasons = list(errors)
    if gate_version >= 12 and not daily:
        timed = [[x for x in side if x['task'] in full and x['state'] == 'timeout'] for side in (base, new)]
        if any(x.get('max_repeat') is None for side in timed for x in side):
            reasons.append('超时轨迹缺少完整动作记录，无法核验重复操作')
        else:
            for length in (5, 10):
                b, n = (sum(x['max_repeat'] >= length for x in side) for side in timed)
                repeat_timeouts[str(length)] = {'base': b, 'new': n}
    protection = []
    limit = GATE3['daily_max_dropped_task_rate' if daily else 'max_dropped_task_rate']
    invalid = bool(reasons) or dropped_rate > limit or not full
    if dropped_rate > limit or not full:
        reasons.append(f"{len(dropped)}/{len(names)} 题缺少完整判分（允许剔除 {limit:.0%}），本次评测无效，需补评或整对重跑")
    elif not invalid:
        if down - up >= GATE3["regression_task_margin"]:
            reasons.append(f"退化：掉 {down} 题 − 涨 {up} 题 ≥ {GATE3['regression_task_margin']}")
        elif up - down < GATE3["regression_task_margin"]:
            reasons.append(f"无显著变化：涨 {up} 题 − 掉 {down} 题 < {GATE3['regression_task_margin']}（噪声约 ±5 题）")
        if timeout_growth > GATE3["max_timeout_growth"]:
            reasons.append(f"超时 {base_timeouts}→{new_timeouts}，超过底座 {GATE3['max_timeout_growth']}×")
        for length, counts in repeat_timeouts.items():
            if counts['new'] > counts['base'] * GATE3['max_repeat_timeout_growth']:
                reasons.append(f"连续重复 ≥{length} 步的超时 {counts['base']}→{counts['new']}，超过底座 {GATE3['max_repeat_timeout_growth']}×")
        if targets is not None and not daily and gate_version >= 10:
            if target_net <= 0:
                reasons.append(f"靶题净涨 {target_net} 题，须为正（无可比靶题也不晋级）")
            if old_base - old_new > GATE3["max_old_rate_drop"] * old_n:
                protection.append(f"旧题成功率下降 {(old_base - old_new) / old_n:.2%}，超过 {GATE3['max_old_rate_drop']:.0%}")
            if collapses:
                protection.append("旧题全对变全错：" + "、".join(collapses))
    # A useful candidate may be rechecked once. Do not spend another pair on a losing candidate.
    recheck = bool(protection) and not reasons and not invalid
    reasons.extend(protection)
    margin = GATE3["regression_task_margin"]
    if invalid:
        label = "无效"
    elif down - up >= margin:
        label = "退化"
    elif up - down >= margin:
        label = "有些许提升"
    else:
        label = "无显著变化"
    by_runtime = {}
    for task in sorted(full):
        backend = 'noop' if task in NOOP_EVAL_TASKS else runtime_for_task(task)
        group = by_runtime.setdefault(backend, dict(tasks=0, n=0, base_ok=0, new_ok=0))
        group['tasks'] += 1
        group['n'] += len(slots)
        group['base_ok'] += base_tasks[task]['ok']
        group['new_ok'] += new_tasks[task]['ok']
    return {
        'by_runtime': by_runtime,
        "verdict": label,
        "promote": not daily and not reasons,
        "mode": "daily" if daily else "acceptance",
        "invalid": invalid,
        "reasons": reasons,
        "repeat_timeouts": repeat_timeouts,
        "thresholds": gate_thresholds(gate_version), "stage_versions": {**STAGE_VERSIONS, "gate3": gate_version},
        "tasks": {"compared": len(full), "dropped": dropped, "dropped_rate": round(dropped_rate, 4),
                  "up": up, "down": down, "same": same, "p": round(p, 4), "moves": moves},
        "timeouts": {"base": base_timeouts, "new": new_timeouts,
                     "growth": None if timeout_growth == float("inf") else round(timeout_growth, 3)},
        "targets": target_moves, "target_net": target_net, "old_recheck": recheck,
        "non_targets": {"compared": len(old_tasks), "up": old_up, "down": old_down,
                        "base_ok": old_base, "new_ok": old_new, "n": old_n, "collapses": collapses,
                        "same": len(old_tasks) - old_up - old_down},
        "invalid_outputs": {name: sum(r["state"] == "invalid_output" and r["task"] in full for r in rows)
                            for name, rows in (("base", base), ("new", new))},
        # Trial-level rates are shown for reference only; the decision above never uses them.
        "base": {"ok": base_ok, "n": base_n, "rate": round(base_rate, 4)},
        "new": {"ok": new_ok, "n": new_n, "rate": round(new_rate, 4)},
        "delta": round(new_rate - base_rate, 4),
    }


# ---------------------------------------------------------------- storage

ROUND_FIELDS = {"status", "diagnosis", "targets", "recording", "dataset_version", "run_id", "model_version",
                "eval_id", "decision", "note"}


def fetch_trials(connection, eval_id: str, *, official: bool = False, repeats: bool = False, audits=None) -> list[dict]:
    """One trial per evaluation slot (version, task, seed): the last usable attempt, infra retried away."""
    rows = connection.execute(
        """
        SELECT t.policy_version AS version, t.app_image, t.seed, t.status, t.max_steps, t.temperature, e.episode_id, e.result, e.cancel_reason,
               t.runtime_backend, e.actual_runtime_backend
        FROM tasks AS t LEFT JOIN episodes AS e ON e.task_id = t.task_id
        WHERE t.eval_id = %s
        ORDER BY t.created_at, e.created_at NULLS FIRST
        """,
        (eval_id,),
    ).fetchall()
    latest: dict[tuple, dict] = {}
    timeout_ids = {}
    failed_ids = {}
    for row in rows:
        parsed = parse_app_image(row["app_image"])
        if not parsed or row["app_image"] not in EVAL_IMAGES:
            continue
        state = classify(row["result"], row["status"])
        expected = runtime_for_task(parsed[0])
        if (canonical_backend(row.get('runtime_backend', expected)) != expected
                or canonical_backend(row.get('actual_runtime_backend')) not in (None, expected)):
            state = 'infra'
        if row["cancel_reason"] or (official and (row["max_steps"] != official_max_steps(parsed[0])
                                                  or row["temperature"] != 0)):
            state = "infra"
        slot = (row["version"], row["app_image"], row["seed"])
        # A later attempt only replaces a usable one; an infra retry must not erase a real outcome.
        if slot in latest and latest[slot]["state"] != "infra" and state == "infra":
            continue
        latest[slot] = {"version": row["version"], "task": row["app_image"].split(":")[1],
                        "trial": row["seed"], "state": state}
        if audits is not None and state != 'infra':
            info = rsi_audit.selected(audits, dict(row, state=state))
            latest[slot]['audit'] = info
        if repeats and state in ('timeout', 'fail'):
            failed_ids[slot] = row['episode_id']
        if repeats and state == 'timeout':
            timeout_ids[slot] = (row['episode_id'], row['max_steps'])
    if failed_ids:
        evidence = rsi_signals.inspect_steps(connection, failed_ids.values())
        for slot, eid in failed_ids.items():
            if latest[slot]['state'] in ('timeout','fail') and eid in evidence:
                latest[slot].update(evidence[eid])
    # Only inspect the selected attempt. A failed infra retry must not overwrite a scored slot.
    if timeout_ids:
        selected = {eid: (latest[slot], budget) for slot, (eid, budget) in timeout_ids.items()
                    if latest[slot]['state'] == 'timeout'}
        lengths = connection.execute("""
            WITH runs AS (
                SELECT episode_id, step_id, action,
                       step_id - row_number() OVER (PARTITION BY episode_id, action ORDER BY step_id) AS block
                FROM steps WHERE episode_id = ANY(%s)
            ), spans AS (
                SELECT episode_id, count(*) AS n, min(step_id) AS first_step, max(step_id) AS last_step
                FROM runs GROUP BY episode_id, action, block
            )
            SELECT episode_id, sum(n) AS steps, min(first_step) AS first_step, max(last_step) AS last_step,
                   max(n) AS longest FROM spans GROUP BY episode_id
        """, (list(selected),)).fetchall()
        for span in lengths:
            trial, budget = selected[span['episode_id']]
            if span['first_step'] == 0 and span['last_step'] == budget - 1 and span['steps'] == budget:
                trial['max_repeat'] = span['longest']
    return sorted(latest.values(), key=lambda r: (r["version"], r["task"], r["trial"]))


def complete_diagnosis(trials: list[dict], base_version: str, *, include_flaky=False) -> tuple[dict, list[dict]]:
    groups = defaultdict(list)
    for row in trials:
        if row["version"] == base_version:
            groups[row["task"]].append(row)
    complete = [r for group in groups.values() if len(scored(group)) == GATE3["eval_trials"] == len(group)
                and {r["trial"] for r in group} == set(range(GATE3["eval_trials"])) for r in group]
    buckets, picks = diagnose(complete, base_version)
    if include_flaky:
        for item in buckets['flaky']:
            if item['ok'] <= 2 and item['task'] not in NOOP_EVAL_TASKS:
                # Preserve the original counts and never classify these as persistent zeroes.
                pick = targets({'never':[item]})[0]
                picks.append(dict(pick, bucket='flaky'))
    return buckets, picks


def outdated_champion(row: dict, current: str) -> bool:
    """A normal round must keep its parent. A deliberately separate experiment can never promote."""
    parent = (row.get("diagnosis") or {}).get("champion", {}).get("version", row["base_version"])
    return parent == row["base_version"] and current != parent


def memory_contract(model: dict) -> dict:
    """Use the serving checkpoint: a merged alias can differ from the original LoRA."""
    from alvarezgui.h800_launcher import cfs_checkpoint
    from alvarezgui.model_service import legacy_memory_marker

    metrics = model.get('metrics') or {}
    checkpoint = cfs_checkpoint(model.get('checkpoint_uri'))
    policy = metrics
    if checkpoint and (checkpoint / 'policy_config.json').is_file():
        policy = json.loads((checkpoint / 'policy_config.json').read_bytes())
        for key in ('output_format', 'memory_profile', 'eval_memory_compat', 'tool_revision', 'visual_views'):
            if metrics.get(key) is not None and metrics[key] != policy.get(key):
                raise ValueError(f'模型注册信息与检查点不一致：{key}')
    elif metrics.get('eval_memory_compat') or metrics.get('memory_profile') or metrics.get('output_format') in wm.FORMATS:
        raise ValueError('无法核验结构化记忆检查点')
    profile = policy.get('memory_profile')
    if profile is not None:
        history_steps(policy)
        if profile not in (wm.GATED, wm.PATCH):
            raise ValueError('RSI 暂不支持该结构化记忆版本')
    if policy.get('output_format') in nt.VISUAL:
        if (policy['output_format'] != nt.ANDROID or policy.get('eval_memory_compat')
                or any(policy.get(k) != v for k, v in rsi_native.CONTRACT.items())):
            raise ValueError('RSI 只接受 Android V7 decision-v1 原生工具协议')
        return dict(rsi_native.CONTRACT)
    if legacy_memory_marker(policy) and not metrics.get('eval_memory_compat'):
        raise ValueError('旧版记忆兼容模式标记未注册，无法核验检查点')
    return {k: policy[k] for k in ('memory_profile', 'eval_memory_compat') if policy.get(k)}


def check_round_contract(connection, row: dict, *, paired: bool = False) -> None:
    diagnosis = row.get('diagnosis') or {}
    gate = (diagnosis.get('stage_versions') or {}).get('gate3', STAGE_VERSIONS['gate3'])
    if diagnosis.get('strategy') and diagnosis['strategy']['gate'] != gate_thresholds(gate):
        raise ValueError('验收规则与建轮快照不同，不能使用其他门槛执行本轮')
    expected = {k: diagnosis[k] for k in ('memory_profile', 'eval_memory_compat', 'tool_revision', 'visual_views')
                if diagnosis.get(k)}
    if diagnosis.get('output_format') == nt.ANDROID:
        if (diagnosis.get('audit_revision') != rsi_audit.REVISION or expected != rsi_native.CONTRACT
                or not diagnosis.get('eval_home_open_app') or diagnosis.get('same_state')
                or diagnosis.get('reference_version') or diagnosis.get('source_round')):
            raise ValueError('V7 仅支持原生教师、Home + OpenApp 和同场双模型比较')
        if paired:
            rsi_native.check_pair(connection, row['eval_id'], row['model_version'], peer=row['base_version'])
    if not expected:
        return
    wm.validate_profile(diagnosis['output_format'], expected.get('memory_profile'))
    versions = [row['base_version'], row['model_version']] if paired else [row['base_version']]
    for version in versions:
        model = RegistryStore(connection).get_model_version(version)
        if not model or memory_contract(model) != expected:
            raise ValueError(f'{version} 的记忆或评测兼容模式与本轮快照不一致')


def validate_recording(connection, row: dict, *, auto_student: bool = False) -> None:
    """Also gate rounds diagnosed before complete trial coverage was enforced."""
    diagnosis = row.get("diagnosis", {})
    if diagnosis.get("policy_version") and not compatible_stage(diagnosis, "record"):
        raise ValueError("录制规程已变化，需要按当前策略重新诊断")
    fmt = diagnosis.get('output_format', 'thought-action-v1')
    if (fmt not in ('thought-action-v1', wm.FORMAT, nt.ANDROID) or
            (diagnosis.get('recipe') and diagnosis['recipe']['config']['output_format'] != fmt)):
        raise ValueError('本轮录制与训练协议不一致')
    check_round_contract(connection, row)
    audits = None
    if fmt == nt.ANDROID:
        audits = {}
        rsi_native.check_pair(connection, row['prev_eval_id'], row['base_version'], audits=audits)
        if any(t.get('recovery_count') or t.get('recovery') for t in row['targets']):
            raise ValueError('V7 recovery 必须来自自然失败，不接受人为错误配额')
    if diagnosis.get("same_state") and not auto_student:
        from alvarezgui.rsi_correction import deployment
        deployment(connection, row["base_version"])
    for target in row["targets"]:
        expected = runtime_for_task(target['task'])
        if canonical_backend(target.get('runtime_backend', expected)) != expected:
            raise ValueError(f"{target['task']}：录制环境与正式路由不匹配")
        count = target.get("recovery_count", int(bool(target.get("recovery"))))
        if (type(count) is not int or not 0 <= count <= 2 or count >= target.get("seeds", RECORD["min_variants"])
                or bool(count) != bool(target.get("recovery")) or (count and not target.get("recovery_skill"))):
            raise ValueError(f"{target['task']}：请指定具体恢复技能和合法的示范配额，至少保留一条 clean")
    trials = fetch_trials(connection, row["prev_eval_id"], official=True, repeats=audits is not None, audits=audits)
    flaky = diagnosis.get('strategy', {}).get('config', {}).get('include_flaky', False)
    _, targets = complete_diagnosis(trials, row["base_version"], include_flaky=flaky)
    if audits is not None:
        frozen = {t['task']: t for t in targets}
        for t in row['targets']:
            if not t.get('focus') or any(t.get(k) != frozen.get(t['task'], {}).get(k) for k in ('focus', 'audit')):
                raise ValueError('audit-v2 诊断依据变化，请重新预览')
    invalid = {t["task"] for t in row["targets"]} - {t["task"] for t in targets}
    if invalid:
        raise ValueError("这些题不符合本轮完整判分和选题策略，请移除或补评后重新诊断：" + "、".join(sorted(invalid)))


def _round_backends(row: dict) -> dict:
    # Normalize only runtime metadata from historical JSON, never teacher text or frozen inputs.
    for entries in (row.get("targets", []), row.get("recording", {}).values(),
                    *row.get("diagnosis", {}).get("buckets", {}).values()):
        for entry in entries:
            if isinstance(entry, dict) and "runtime_backend" in entry:
                entry["runtime_backend"] = canonical_backend(entry["runtime_backend"])
    groups = (row.get("decision") or {}).get("by_runtime", {})
    if LEGACY_EMULATOR in groups:
        groups.setdefault("emulator", groups.pop(LEGACY_EMULATOR))
    return row


class RsiStore:
    def __init__(self, connection) -> None:
        self.connection = connection

    def champion(self, *, lock: bool = False) -> dict:
        # Serialize concurrent decisions even before the first promoted row exists.
        if lock:
            self.connection.execute("SELECT pg_advisory_xact_lock(hashtext('alvarez-rsi-champion'))")
        return self.connection.execute(
            "SELECT round_id, model_version AS version, eval_id FROM rsi_rounds WHERE status = 'PROMOTED' "
            "ORDER BY updated_at DESC, round_id DESC LIMIT 1").fetchone() or {
                "round_id": None, "version": POLICY["initial_champion"], "eval_id": None}

    def protection_history(self, base_version: str) -> dict:
        """Freeze the last completed comparisons at creation. Only task names and deltas feed replay."""
        rows = self.connection.execute(
            """SELECT r.eval_id, r.model_version, r.targets, r.diagnosis->>'reference_version' AS ref,
                      (r.diagnosis->'stage_versions'->>'gate3')::int AS gate_version
               FROM rsi_rounds r JOIN evaluations e USING (eval_id)
               WHERE r.base_version = %s AND r.status IN ('EVALUATING','ROLLED_BACK','PROMOTED')
               AND NOT EXISTS (SELECT 1 FROM tasks t WHERE t.eval_id = r.eval_id
                               AND t.status NOT IN ('SUCCEEDED','FAILED','CANCELED'))
               ORDER BY e.created_at DESC LIMIT %s""", (base_version, ASSEMBLE["protection_history"])).fetchall()
        history = {}
        for row in rows:
            targets = {t["task"] for t in row["targets"]}
            result = self.verdict(row["eval_id"], base_version, row["model_version"], history=False,
                                  reference=row["ref"], gate_version=row.get("gate_version") or 9)
            if not result["invalid"]:
                history[row["eval_id"]] = {m["task"]: m["delta"] for m in result["tasks"]["moves"]
                                           if m["task"] not in targets and m["delta"] < 0}
        return history

    def create(self, base_version: str, prev_eval_id: str, *, same_state: bool = True,
               recipe: RecipeRef | None = None, strategy_version: int | None = None, digest: str | None = None) -> dict:
        strategy = None
        if strategy_version is not None:
            from alvarezgui.rsi_strategy import resolve, preview, StrategyPreview
            name, cfg = resolve(self.connection, strategy_version)
            plan = preview(self.connection, StrategyPreview(base_version=base_version, prev_eval_id=prev_eval_id, config=cfg))
            if plan['digest'] != digest:
                raise ValueError('策略、评测或回放数据已变化，请重新预览')
            recipe, same_state = cfg.recipe, plan['config']['same_state']
            graded = plan.pop('targets')
            strategy = dict(name=name, version=strategy_version, **plan)
        snapshot = None
        if recipe is not None:
            config = RegistryStore(self.connection).recipe_config(recipe)
            from alvarezgui.rsi_recipe import compatible_training
            if not compatible_training(config):
                raise ValueError("RSI 配方必须使用 LoRA、开启视觉 merger 并选择 Android 原生工具协议")
            snapshot = {**recipe.model_dump(), "config": config.model_dump(mode="json")}
        # Any base may be chosen; a non-champion base is an experiment round and the verdict never promotes it.
        parent = self.champion(lock=True)
        model = RegistryStore(self.connection).get_model_version(base_version)
        if not model:
            raise ValueError('底座模型不存在')
        contract = memory_contract(model)
        audits = None
        if contract.get('tool_revision') == nt.REVISION:
            audits = {}
            rsi_native.check_pair(self.connection, prev_eval_id, base_version, audits=audits)
        trials = fetch_trials(self.connection, prev_eval_id, official=True, repeats=True, audits=audits)
        buckets, picks = complete_diagnosis(trials, base_version,
                                              include_flaky=bool(strategy and strategy['config'].get('include_flaky')))
        if not any(buckets.values()):
            raise ValueError("没有完整判分的正式题，请使用已结束的四次验收评测")
        history = self.protection_history(base_version)
        diagnosis = {"policy_version": POLICY["version"], "stage_versions": STAGE_VERSIONS, "champion": parent, "buckets": buckets,
                     "signals_version": rsi_signals.VERSION, "trials": len(trials),
                     "same_state": same_state, "protection_history": history,
                     "infra": sum(t["state"] == "infra" for t in trials)}
        diagnosis.update(contract)
        native = diagnosis.get('tool_revision') == nt.REVISION
        diagnosis['output_format'] = snapshot['config']['output_format'] if snapshot else (nt.ANDROID if native else wm.FORMAT)
        if native or diagnosis['output_format'] == nt.ANDROID or base_version == POLICY['initial_champion']:
            if not native or diagnosis['output_format'] != nt.ANDROID or model['adapter'] or model['status'] == 'RETIRED':
                raise ValueError('Android V7 必须使用同协议的完整合并权重和原生工具配方')
            diagnosis['audit_revision'] = rsi_audit.REVISION
            diagnosis['audit'] = rsi_audit.summary([r for r in trials if r['version'] == base_version])
            if strategy and (strategy.get('audit') != diagnosis['audit'] or
                             {t['task']: t['audit'] for t in graded} != {t['task']: t['audit'] for t in picks}):
                raise ValueError('audit-v2 诊断发生变化，请重新预览')
            same_state = False
        # Preserve the diagnosed arm's start protocol for every model in the new pair.
        from alvarezgui.task_store import AW_HOME_GROUP
        groups = self.connection.execute(
            'SELECT DISTINCT group_id FROM tasks WHERE eval_id=%s AND policy_version=%s',
            (prev_eval_id, base_version)).fetchall()
        if any(g['group_id'] == AW_HOME_GROUP for g in groups):
            if len(groups) != 1:
                raise ValueError('底座评测混用了不同的 AndroidWorld 起点')
            diagnosis['eval_home_open_app'] = True
        if diagnosis.get('memory_profile') == wm.PATCH:
            diagnosis['same_state'] = False
        wm.validate_profile(diagnosis['output_format'], diagnosis.get('memory_profile'))
        fmt = (model.get('metrics') or {}).get('output_format')
        if same_state and fmt and fmt != diagnosis['output_format']:
            raise ValueError('同状态纠错要求底座和录制协议一致；请选择对应配方或关闭同状态纠错')
        if strategy:
            if ({p['task'] for p in graded} != {p['task'] for p in picks}
                    or any(strategy.get(k) != diagnosis.get(k) for k in ('memory_profile', 'eval_memory_compat'))):
                raise ValueError('诊断输入已变化，请重新预览')
            picks = graded
            diagnosis['strategy'] = strategy
        if snapshot:
            diagnosis["recipe"] = snapshot
        else:
            from alvarezgui.rsi_recipe import recipe_inputs
            inputs = recipe_inputs(self.connection, base_version, buckets, history, output_format=diagnosis['output_format'])
            if strategy and strategy.get('recipe_inputs') != inputs:
                raise ValueError('底座训练或退化记录已变化，请重新预览')
            diagnosis['recipe_inputs'] = inputs
        round_id = f"rsi_{uuid.uuid4().hex[:16]}"
        return self.connection.execute(
            """
            INSERT INTO rsi_rounds (round_id, base_version, prev_eval_id, status, diagnosis, targets)
            VALUES (%s, %s, %s, 'DIAGNOSED', %s, %s)
            RETURNING *
            """,
            (round_id, base_version, prev_eval_id, Json(diagnosis), Json(picks)),
        ).fetchone()

    def get(self, round_id: str, *, lock: bool = False) -> dict | None:
        sql = "SELECT * FROM rsi_rounds WHERE round_id = %s" + (" FOR UPDATE" if lock else "")
        row = self.connection.execute(sql, (round_id,)).fetchone()
        return _round_backends(row) if row else None

    def list(self, limit: int = 50) -> list[dict]:
        rows = self.connection.execute(
            "SELECT * FROM rsi_rounds ORDER BY created_at DESC LIMIT %s", (limit,)).fetchall()
        return [_round_backends(row) for row in rows]

    def update(self, round_id: str, **fields) -> dict:
        # Only at the end of automatic diagnosis, never overwrite an operator's saved quotas.
        if fields.get('status') == 'DIAGNOSED' and fields.get('targets'):
            current = self.get(round_id, lock=True)
            if (current and current['status']=='DIAGNOSING' and current['diagnosis'].get('output_format') != nt.ANDROID and
                    current['diagnosis'].get('signals_version') == rsi_signals.VERSION):
                fields['targets'] = [rsi_signals.recovery_plan(t) if not t.get('quota_manual') else t
                                     for t in fields['targets']]
        unknown = set(fields) - ROUND_FIELDS
        if unknown:
            raise ValueError(f"unknown round fields: {sorted(unknown)}")
        values = {key: (Json(value) if key in {"diagnosis", "targets", "recording", "decision"} else value)
                  for key, value in fields.items()}
        assignments = ", ".join(f"{key} = %s" for key in values) + ", updated_at = now()"
        row = self.connection.execute(
            f"UPDATE rsi_rounds SET {assignments} WHERE round_id = %s RETURNING *",
            (*values.values(), round_id),
        ).fetchone()
        if row is None:
            raise LookupError(round_id)
        return _round_backends(row)

    def delete(self, round_id: str) -> bool:
        return self.connection.execute(
            "DELETE FROM rsi_rounds WHERE round_id = %s RETURNING round_id", (round_id,)).fetchone() is not None

    def verdict(self, eval_id: str, base_version: str, new_version: str, targets: list[str] | None = None,
                *, infra_checked: bool = False, history: bool = True, daily: bool = False, reference: str | None = None,
                gate_version: int = STAGE_VERSIONS["gate3"]) -> dict:
        n_trials = GATE3["old_task_trials" if daily else "eval_trials"]
        spec = self.connection.execute(
            "SELECT model_versions, trials_per_task, step_budget, temperature, seeds, task_set "
            "FROM evaluations WHERE eval_id = %s", (eval_id,)).fetchone()
        errors = []
        expected_tasks = EVAL_NAMES
        if not spec:
            errors.append("成对评测不存在")
        else:
            expected = [base_version, new_version] + ([reference] if reference else [])
            if len(set(expected)) != len(expected) or spec["model_versions"] != expected:
                errors.append("模型组合与本轮不一致")
            if (spec["step_budget"] != "official" or spec["temperature"] != 0 or
                    spec["trials_per_task"] != n_trials or spec["seeds"] != list(range(n_trials))):
                errors.append("评测预算、温度或 trial 设置不符合策略")
            images = [t["app_image"] for t in spec["task_set"] if t["task_type"] == "android_world"]
            expected_images = EVAL_IMAGES
            if (daily or not history) and set(images) == LEGACY_EVAL_IMAGES:
                expected_images = LEGACY_EVAL_IMAGES
                expected_tasks = EVAL_NAMES - DOCKER_TASKS - NOOP_EVAL_TASKS
            if len(spec["task_set"]) != len(expected_images) or set(images) != expected_images:
                errors.append("评测题集或题面 seed 不完整")
        trials = fetch_trials(self.connection, eval_id, official=True, repeats=gate_version >= 12 and not daily)
        decision = compare([t for t in trials if t["version"] == base_version],
                           [t for t in trials if t["version"] == new_version], targets,
                           expected_tasks=expected_tasks, errors=tuple(errors), daily=daily, gate_version=gate_version)
        ungraded = 2 * len(expected_tasks) * n_trials - sum(
            t["state"] != "infra" and t["version"] in (base_version, new_version)
            and t["trial"] in range(n_trials) for t in trials)
        if not decision["invalid"] and (ungraded >= GATE3["infra_batch_trials"] or decision["delta"] <= -GATE3["score_cliff"]):
            decision["infra_warning"] = f"未判分 {ungraded} 次，可比题成功率变化 {decision['delta']:+.1%}"
            if not infra_checked:
                decision.update(verdict="无效", promote=False, invalid=True, reasons=[decision["infra_warning"] + "，需排查环境"])
        if expected_tasks != EVAL_NAMES:
            decision["promote"] = False  # A historical comparison cannot replace the current gate.
        if reference:
            # Three-way ablations are diagnostic only. Never loosen ordinary two-model acceptance.
            contrast = compare([t for t in trials if t["version"] == reference],
                               [t for t in trials if t["version"] == new_version], targets,
                               expected_tasks=expected_tasks, errors=tuple(errors), gate_version=gate_version)
            decision.update(promote=False, reference_version=reference, reference_comparison={
                "base": contrast["base"], "new": contrast["new"], "delta": contrast["delta"],
                "repeat_timeouts": contrast["repeat_timeouts"],
                "tasks": contrast["tasks"], "timeouts": contrast["timeouts"], "invalid": contrast["invalid"]})
            if contrast["invalid"]:
                decision.update(invalid=True, verdict="无效")
                decision["reasons"].append("对照模型的可比题不足或请求规格错误")
            decision["reasons"].append("三模型对照实验，不替换底座")
        if reference or decision["invalid"]:
            decision["old_recheck"] = False
        if history and not daily and not reference and not decision["invalid"]:
            # Do not pool scores. Only annotate directionally reproducible moves for the exact same pair.
            previous = self.connection.execute(
                """SELECT eval_id FROM evaluations WHERE model_versions::jsonb = %s::jsonb AND step_budget = 'official'
                   AND trials_per_task = %s AND temperature = 0
                   AND NOT EXISTS (SELECT 1 FROM tasks t WHERE t.eval_id = evaluations.eval_id
                                   AND t.status NOT IN ('SUCCEEDED', 'FAILED', 'CANCELED'))
                   AND created_at <
                   (SELECT created_at FROM evaluations WHERE eval_id = %s)
                   ORDER BY created_at DESC LIMIT 1""", (Json([base_version, new_version]), GATE3["eval_trials"], eval_id)
            ).fetchone()
            if previous:
                prior = self.verdict(previous["eval_id"], base_version, new_version, history=False, gate_version=gate_version)
                if not prior["invalid"]:
                    annotate_moves(decision, prior, previous["eval_id"])
        return decision


def apply_old_recheck(decision: dict, previous: dict | None) -> None:
    """One operator-triggered rerun at most; never allow a missing old task to clear a warning."""
    if previous:
        decision["old_recheck"] = False
        missing = set(decision["tasks"]["dropped"]) & set(previous["old_losses"])
        if missing:
            decision["promote"] = False
            decision["reasons"].append("复验缺少原退化旧题：" + "、".join(sorted(missing)))


def annotate_moves(decision: dict, prior: dict, eval_id: str) -> None:
    deltas = {m["task"]: m["delta"] for m in prior["tasks"]["moves"]}
    decision["reference_eval_id"] = eval_id
    for move in decision["tasks"]["moves"]:
        product = deltas.get(move["task"], 0) * move["delta"]
        move["signal"] = "同向" if product > 0 else "反向噪声" if product < 0 else "未确认"
