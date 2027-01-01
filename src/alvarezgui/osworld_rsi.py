"""Desktop V7 RSI: paired Reference diagnostics, isolated native recordings, no Android trial semantics."""

from __future__ import annotations

from collections import Counter, defaultdict
import fcntl
import json
import os
from pathlib import Path
import tempfile

from alvarezgui import native_tools as nt, osworld_quality as qc, rsi_audit, rsi_signals, transition as tr, working_memory as wm
from alvarezgui.policy_output import parse_policy_output
from alvarezgui.node_agent import osworld_tasks as ow
from alvarezgui.rsi import classify, _sign_test
from alvarezgui.v7_audit import DecisionAudit

BUDGET = 50
POLICY = 'desktop-native-v7'
REFERENCE = 'qwen3.6-35b-a3b'
BASE = 'sft-qwen36-v7-desktop-1230-final-merged'
RELEASE = 'v7-native-desktop-decision-v1-1230'
PARENT_SHA = '93fead0bb02d1a8b42f159cf62ea49b707b979447c64b617e683deda3db194ca'


def work(data_dir):
    return Path(data_dir) / 'rsi-osworld' / POLICY


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)
    os.replace(f.name, path)


def locked(path):
    if not path.is_file():
        return False
    with path.open("r") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def campaign(root):
    # The first round retains the original directory. Never move recorded frames:
    # native audit records bind their absolute paths. The ledger is the commit point.
    history = read(root/'history.json') if (root/'history.json').is_file() else []
    parent = (history[-1]['champion'] if history else
              dict(base=BASE, reference=REFERENCE, dataset=RELEASE, sha256=PARENT_SHA, run_id=None))
    number = len(history) + 1
    return history, parent, root if number == 1 else root/'rounds'/str(number)


def source_trials(connection, eval_id, tasks_dir, parent):
    if not parent['run_id']:
        return trials(connection, eval_id, tasks_dir)
    return trials(connection, eval_id, tasks_dir, pair=(parent['reference'], parent['base']), run_id=parent['run_id'])


def preview(rows, eval_id, parent):
    result = diagnose(rows, parent['base'])
    c = result.get('comparison') or {}
    if (c.get('complete') and c.get('against') == parent['reference'] and
            all('audit' in row for row in rows) and
            (result.get('audit') or {}).get('revision') == rsi_audit.REVISION):
        result['preview_digest'] = qc.digest([eval_id, parent, result,
            sorted((r['version'], r['task'], r['episode_id']) for r in rows)])
    return result


def status(data_dir, *, holding_lock=False):
    controller = work(data_dir)
    history, parent, root = campaign(controller)
    state = read(root/'round.json') if (root/'round.json').is_file() else None
    if state:
        qc.require(state['policy'] == POLICY and state['base'] == parent['base'], 'V7 round mismatch')
    progress = (state or {}).get('progress', {})
    accepted = [p for p in progress.values() if p['status'] == 'accepted']
    target = len((state or {}).get('selected', []))
    paused = (root/'STOP').exists()
    gaps = [skill for skill, result in progress.items() if result['status'] == 'gap']
    busy = not holding_lock and locked(controller/'lock')
    return dict(version=parent['dataset'], policy=POLICY, base=parent['base'], reference=parent['reference'],
                output_format=nt.DESKTOP, history=history, number=len(history)+1, source_run=parent['run_id'],
                recording_started=(root/'desktop').exists() or bool(progress),
                stage=read(controller/'stage.json') if busy and (controller/'stage.json').exists() else None,
                round=state, running=busy, paused=paused, accepted=len(accepted), target=target,
                rows=sum(p['rows'] for p in accepted), gaps=gaps,
                ready=bool(accepted and target == len(accepted) + len(gaps) and not busy and not paused),
                last_error=(root/'error.txt').read_text() if (root/'error.txt').exists() else None)


def allowed_stages(s):
    r = s['round']
    if s['running']:
        return ['pause'] if s['stage'] in ('record', 'resume') and not s['paused'] else []
    if not r:
        return ['diagnose'] if not s['paused'] else []
    if r['status'] == 'DIAGNOSED':
        if s['paused']:
            return ['resume']
        if s['ready']:
            return ['publish'] if r.get('preview') else ['preview']
        if s['target'] <= s['accepted'] + len(s['gaps']):
            return []
        return ['record'] if s['recording_started'] or 'reviews' in r else ['record', 'review']
    if s['paused']:
        return []
    if r['status'] == 'REVIEWED':
        return (['adopt'] if r['decision']['eligible'] else []) + ['retain']
    return {'BUILT':['train'], 'SUBMITTED':['evaluate'], 'EVALUATING':['verdict']}.get(r['status'], [])


def task_set():
    tasks = ow.TASK_SETS["osworld-eval-verified"]["tasks"]
    qc.require(len(tasks) == len({t["app_image"] for t in tasks}) == 347, "验收清单变化，请重新审批桌面策略")
    return tasks


def trials(connection, eval_id, tasks_dir, *, pair=None, run_id=None):
    spec = connection.execute(
        """SELECT model_versions,task_set,max_steps,temperature,trials_per_task,seeds,
        step_budget,output_format,run_id FROM evaluations WHERE eval_id=%s""",
        (eval_id,),
    ).fetchone()
    qc.require(
        spec
        and spec["max_steps"] == BUDGET
        and spec["step_budget"] == "fixed"
        and spec["temperature"] == 0
        and spec["seeds"] == [0]
        and spec["trials_per_task"] == 1
        and spec["output_format"] in (None, nt.DESKTOP),
        "需要 50 步、温度 0、单次 seed 0 的 OSWorld 评测",
    )
    models = spec["model_versions"]
    expected_models = (REFERENCE, BASE) if pair is None else pair
    qc.require(len(models) == len(set(expected_models)) == 2 and set(models) == set(expected_models),
               '需要同场双模型 Base / V7 评测')
    if pair is not None:
        qc.require(run_id and spec['run_id'] == run_id and spec['output_format'] == nt.DESKTOP,
                   '非同场双模型验收')
    expected = {t["app_image"] for t in task_set()}
    qc.require(
        len(spec["task_set"]) == len(expected)
        and all(t['task_type'] == 'osworld' and not t.get('instruction') for t in spec['task_set'])
        and {t["app_image"] for t in spec["task_set"]} == expected,
        "验收题集不一致",
    )
    rows = connection.execute(
        """SELECT t.policy_version AS version,t.app_image,t.seed,t.status,t.max_steps,
        t.temperature,t.instruction,t.runtime_backend,t.task_type,e.actual_runtime_backend,e.episode_id,e.result,e.cancel_reason
        FROM tasks t LEFT JOIN episodes e USING(task_id) WHERE t.eval_id=%s
        ORDER BY t.created_at,e.created_at NULLS FIRST,t.task_id""",
        (eval_id,),
    ).fetchall()
    latest = {}
    for row in rows:
        image, version = row["app_image"], row["version"]
        qc.require(row["status"] in ("FAILED", "SUCCEEDED", "CANCELED"), "评测尚未结束")
        qc.require(
            image in expected
            and version in models
            and row["seed"] == 0
            and row["temperature"] == 0
            and row["max_steps"] == BUDGET
            and row["task_type"] == row["runtime_backend"] == "osworld"
            and row["instruction"] == ow.instruction(*ow.parse_app_image(image), directory=tasks_dir),
            "题面或预算不一致",
        )
        reward = (row["result"] or {}).get("final_reward") or {}
        state = classify(row["result"], row["status"])
        term = reward.get("termination_reason")
        if row["cancel_reason"] or row["actual_runtime_backend"] != "osworld":
            state = "infra"
        elif state in ("ok", "fail"):
            qc.require(
                reward.get("osworld_timing") == "reference"
                and term in ("terminate", "infeasible", "max_steps"),
                "缺少 Reference 终态证据",
            )
            qc.require((row["status"] == "SUCCEEDED") == (state == "ok"), "判分与任务状态不一致")
            if state == "fail":
                state = {"terminate": "failed_stop", "infeasible": "false_infeasible", "max_steps": "timeout"}[
                    term
                ]
        elif state != "invalid_output":
            state = "infra"
        key = version, image
        if state == "infra" and key in latest and latest[key]["state"] != "infra":
            continue
        domain, example_id = ow.parse_app_image(image)
        task = ow.load_task(str(tasks_dir or ow.tasks_dir()), domain, example_id)
        latest[key] = dict(
            version=version,
            task=image,
            domain=domain,
            official_infeasible=task["evaluator"]["func"] == "infeasible",
            state=state,
            episode_id=row["episode_id"],
            termination=term,
        )
    qc.require(len(latest) == len(models) * len(expected), "缺少模型或题目")
    audits = rsi_audit.evidence(connection, eval_id, nt.DESKTOP, models)
    for row in latest.values():
        if row['state'] != 'infra':
            row['audit'] = rsi_audit.selected(audits, row)
    traces = rsi_signals.inspect_steps(
        connection, [r["episode_id"] for r in latest.values() if r["state"] != "infra"], desktop=True
    )
    for r in latest.values():
        stats = traces.get(r["episode_id"], {})
        r.update(stats)
        r["evidence"] = bool(
            stats
            and stats["hashes"] == stats["steps"]
            and stats["steps"] <= BUDGET
            and (
                r["termination"] not in ("terminate", "infeasible") or stats["final_action"] == r["termination"]
            )
            and (r["termination"] != "max_steps" or stats["steps"] == BUDGET)
        )
    check_native_evidence(connection, latest.values())
    return list(latest.values())


def native_trace(row, steps):
    """Reconstruct the V7 wire decision, not just a trusted request-level format string."""
    qc.require(steps and len(steps) == row['steps'], 'incomplete trace')
    memory, counts = {}, Counter()
    for i, step in enumerate(steps):
        out = step['model_output']
        qc.require(step['step_id'] == i and out['output_format'] == nt.DESKTOP
                   and out['model_version'] == row['version'] and isinstance(out['raw_output'], str),
                   'step protocol mismatch')
        rsi_audit.validate_step(out.get('v7_audit'), out.get('invalid', False), step['action']['type'] in nt.TERMINAL)
        if row['state'] == 'invalid_output' and i == len(steps) - 1:
            qc.require(out.get('invalid') is True and not any(k in out for k in
                       ('memory_after', 'memory_update', 'transition', *nt.EXTRA)), 'invalid proposal was committed')
            counts['invalid_output'] += 1
            continue
        audit = DecisionAudit()
        target = parse_policy_output(out['raw_output'], nt.DESKTOP, memory_profile=wm.PATCH, audit=audit)
        transition = tr.validate(target.pop('transition'), first=not i, warnings=[])
        qc.require(audit.warnings == out['v7_audit']['warnings'], 'audit warning mismatch')
        patch = target.pop('memory_update')
        delta = wm.decode_update(memory, patch, wm.PATCH, fmt=nt.DESKTOP)
        memory = wm.apply(memory, delta, profile=wm.PATCH, fmt=nt.DESKTOP)
        nt.check_finish(target, nt.DESKTOP, '', memory)
        qc.require(not out.get('invalid') and out['transition'] == transition and out['memory_update'] == delta
                   and out['memory_after'] == memory, 'inconsistent V7 state')
        for field in nt.EXTRA:
            qc.require((field in out) == (field in target) and target.get(field) == out.get(field),
                       'inconsistent decision evidence')
            if field in target:
                counts[field] += 1
                target.pop(field)
        qc.require(target == step['action'], 'action mismatch')
        qc.require((target['type'] in nt.TERMINAL) == (i == len(steps) - 1 and
                   row.get('termination') in nt.TERMINAL), 'unexpected terminal action')
        counts['decisions'] += 1
        counts['memory_patch'] += int(bool(patch))
        counts['plan_patch'] += int(bool(patch.keys() & {'remaining', 'subgoal'}))
    return dict(counts)


def check_native_evidence(connection, rows):
    by_id = {r['episode_id']: r for r in rows if r['evidence']}
    ids = list(by_id)
    for start in range(0, len(ids), 32):
        subset = ids[start:start + 32]
        groups = defaultdict(list)
        for step in connection.execute(
            'SELECT episode_id,step_id,action,model_output FROM steps WHERE episode_id=ANY(%s) ORDER BY episode_id,step_id',
            (subset,),
        ).fetchall():
            groups[step['episode_id']].append(step)
        for eid in subset:
            row = by_id[eid]
            try:
                row['native_counts'] = native_trace(row, groups[eid])
            except (AttributeError, TypeError, KeyError, ValueError):
                row['evidence'] = False


def _paired_delta(pairs):
    up = sum(a["state"] != "ok" and b["state"] == "ok" for a, b in pairs)
    down = sum(a["state"] == "ok" and b["state"] != "ok" for a, b in pairs)
    return dict(tasks=len(pairs), up=up, down=down, net=up - down, p=_sign_test(up, down))


def _comparison(rows, selected, other):
    # Read-only comparison, not an acceptance decision. Never compare different requests.
    baseline = {r["task"]: r for r in rows if r["version"] == other}
    pairs = [(baseline[r["task"]], r) for r in selected if r["task"] in baseline]
    if len(pairs) != len(selected) or len(pairs) != len(baseline) or any(
        r["state"] == "infra" or not r["evidence"] for pair in pairs for r in pair
    ):
        # Report only domain-level counts, never evaluation tasks or screenshots.
        excluded = Counter((r['domain'], r['version'], 'infra' if r['state'] == 'infra' else 'evidence')
                           for r in rows if r['state'] == 'infra' or not r['evidence'])
        return dict(against=other, complete=False,
                    excluded=[dict(domain=d, version=v, reason=k, count=n) for (d,v,k),n in sorted(excluded.items())],
                    missing=len(selected) - sum(all(r['state'] != 'infra' and r['evidence'] for r in pair)
                                                for pair in pairs))
    return dict(
        against=other,
        complete=True,
        **_paired_delta(pairs),
        regular=_paired_delta([(a, b) for a, b in pairs if not b["official_infeasible"]]),
        infeasible=_paired_delta([(a, b) for a, b in pairs if b["official_infeasible"]]),
        by_domain={domain: _paired_delta([(a, b) for a, b in pairs if b["domain"] == domain])
                   for domain in sorted({r["domain"] for r in selected})},
    )


def diagnose(rows, version):
    selected = [r for r in rows if r["version"] == version]
    qc.require(selected, "底座不在评测中")
    domains = defaultdict(Counter)
    needs = defaultdict(Counter)
    regular = Counter()
    for r in selected:
        counts = domains[r["domain"]]
        signals = needs[r["domain"]]
        state = r["state"]
        counts["tasks"] += 1
        counts[state] += 1
        if state == "timeout" and r.get("max_stuck", 0) >= 3:
            counts["stuck"] += 1
        if state == "infra" or not r["evidence"]:
            if state != "infra":
                counts["incomplete_evidence"] += 1
            continue
        if 'audit' in r:
            focus = rsi_audit.focus(r)
            if focus:
                signals[focus] += 1
        if r["official_infeasible"]:
            counts["infeasible_tasks"] += 1
            if state == "ok":
                counts["infeasible_ok"] += 1
            elif 'audit' not in r:
                signals["format" if state == "invalid_output" else "feasibility"] += 1
            continue
        regular["tasks"] += 1
        regular[state] += 1
        if state == "timeout":
            # Overlapping clues; only count a task once for recovery. Scrolling alone is weak evidence.
            revisit = r.get("max_pair_visits", 0) >= 5
            if revisit:
                regular["revisited"] += 1
                counts["revisited"] += 1
            if r.get("max_action_run", 0) >= 10:
                regular["repeated_action"] += 1
            if 'audit' not in r:
                signals["recovery" if revisit or r.get("max_stuck", 0) >= 3 else "long_workflow"] += 1
        elif 'audit' in r:
            continue
        elif state == "false_infeasible":
            signals["feasibility"] += 1
        elif state == "failed_stop":
            signals["completion"] += 1
        elif state == "invalid_output":
            signals["format"] += 1
    result = []
    for domain, c in domains.items():
        signals = needs[domain]
        result.append(
            dict(
                domain=domain,
                **c,
                needs=dict(signals),
                priority=sorted(signals, key=lambda k: (-signals[k], k)),
                recovery_quota=int(signals["recovery"] > 0) + int(signals["recovery"] >= 5),
            )
        )
    totals = sum(domains.values(), Counter())
    other = {r["version"] for r in rows} - {version}
    return dict(
        version=version,
        audit=rsi_audit.summary(selected) if all('audit' in r for r in selected if r['state'] != 'infra') else None,
        counts=dict(Counter(r["state"] for r in selected)),
        native_counts=dict(sum((Counter(r.get('native_counts', {})) for r in selected if r['evidence']), Counter())),
        stuck=totals["stuck"],
        incomplete_evidence=totals["incomplete_evidence"],
        regular=dict(regular),
        infeasible=dict(tasks=totals["infeasible_tasks"], ok=totals["infeasible_ok"]),
        comparison=_comparison(rows, selected, other.pop()) if len(other) == 1 else None,
        domains=sorted(result, key=lambda d: (d.get("ok", 0) + d.get("infra", 0) - d["tasks"], d["domain"])),
    )


def verdict(rows, base, candidate):
    sides = [{r["task"]: r for r in rows if r["version"] == v} for v in (base, candidate)]
    old, new = sides
    expected = {t["app_image"] for t in task_set()}
    qc.require(
        base != candidate and set(old) == set(new) == expected and len(rows) == 2 * len(expected),
        "不完整同场评测",
    )
    invalid = [
        t for t in sorted(old) if any(side[t]["state"] == "infra" or not side[t]["evidence"] for side in sides)
    ]
    if invalid:
        return dict(invalid=True, eligible=False, missing=invalid, reasons=["先修复环境或补齐证据，再整对验收"])
    up = sum(old[t]["state"] != "ok" and new[t]["state"] == "ok" for t in old)
    down = sum(old[t]["state"] == "ok" and new[t]["state"] != "ok" for t in old)
    p = _sign_test(up, down)
    reasons = []
    if up <= down or p >= 0.05:
        reasons.append("按题净提升未达到双侧配对显著性要求")
    for key in ("timeout", "stuck", "invalid_output", "failed_stop", "false_infeasible"):
        counts = [
            sum(
                (r["state"] == "timeout" and r.get("max_stuck", 0) >= 3)
                if key == "stuck"
                else r["state"] == key
                for r in side.values()
            )
            for side in sides
        ]
        if counts[1] > counts[0] * 1.1:
            reasons.append(f"{key} 退化 {counts[0]}→{counts[1]}")
    return dict(
        invalid=False,
        eligible=not reasons,
        reasons=reasons,
        up=up,
        down=down,
        p=p,
        delta=(up - down) / len(expected),
        regressed=[t for t in sorted(old) if old[t]["state"] == "ok" and new[t]["state"] != "ok"],
    )
