"""Desktop RSI: fixed-task diagnostics and isolated pilot tracking, never Android trial semantics."""

from __future__ import annotations

from collections import Counter, defaultdict
import fcntl
import json
import os
from pathlib import Path
import tempfile

from alvarezgui import osworld_quality as qc, rsi_signals, working_memory as wm
from alvarezgui.node_agent import osworld_tasks as ow
from alvarezgui.rsi import classify, _sign_test

WAVES = {
    "office": ("ow-teacher-v4-1228", "collect_osworld_v4.py", 70),
    "long": ("ow-teacher-v4-long-1228", "osworld_v4_long.py", 30),
}
REFILL = "ow-teacher-v4-refill-1228"
OUTLINE = "ow-teacher-v4-outline-1228"


def active_waves(data_dir):
    if not (Path(data_dir) / REFILL / "progress.json").is_file():
        return WAVES
    outline = (Path(data_dir) / OUTLINE / "progress.json").is_file()
    return {
        "office": (*WAVES["office"][:2], 50),
        "long": (*WAVES["long"][:2], 25),
        "refill": (REFILL, "refill_osworld_v4.py", 15 if outline else 25),
        **({"outline": (OUTLINE, "outline_osworld_v4.py", 10)} if outline else {}),
    }


RELEASE = qc.V4
BUDGET = 50
POLICY = "osworld-rsi-pilot-1"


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


def status(data_dir):
    data_dir = Path(data_dir)
    waves = []
    selected = active_waves(data_dir)
    for key, (name, _, target) in selected.items():
        root = data_dir / name
        progress = read(root / "progress.json") if (root / "progress.json").is_file() else {}
        busy = locked(root / "lock")
        inflight = sum(
            not (f.parent / "event.json").is_file() for f in (root / "recording").glob("attempt-*/case.json")
        )
        preview = read(root / "latest-preview.json") if (root / "latest-preview.json").is_file() else {}
        frozen = "refill" in selected and key != next(reversed(selected))
        waves.append(
            dict(
                key=key,
                target=target,
                busy=busy,
                stopped=not frozen and (root / "STOP").exists(),
                inflight=inflight,
                pending=len(progress.get("pending_reviews", [])),
                reviewed_preview=preview.get("accepted", 0),
                frozen=frozen,
                complete=(
                    progress.get("accepted") == target == preview.get("accepted")
                    if frozen
                    else progress.get("complete", False)
                ),
                recovery=progress.get("labels", {}).get("recovery", 0),
                missing={} if frozen else progress.get("missing", {}),
                exhausted=[] if frozen else progress.get("exhausted", []),
                failures=progress.get("failures", {}),
                **{
                    k: progress.get(k, 0)
                    for k in ("attempts", "accepted", "rows", "full_history_rows", "long_episodes")
                },
            )
        )
    work = data_dir / "rsi-osworld" / RELEASE
    return dict(
        version=RELEASE,
        waves=waves,
        running=locked(data_dir / WAVES["office"][0] / "expansion.lock") or any(w["busy"] for w in waves),
        ready=all(
            w["complete"]
            and not (w["inflight"] or w["pending"])
            and w["accepted"] == w["target"]
            and ("refill" not in selected or w["reviewed_preview"] == w["accepted"])
            for w in waves
        ),
        round=read(work / "round.json") if (work / "round.json").exists() else None,
    )


def task_set():
    tasks = ow.TASK_SETS["osworld-eval-verified"]["tasks"]
    qc.require(len(tasks) == len({t["app_image"] for t in tasks}) == 347, "验收清单变化，请重新审批桌面策略")
    return tasks


def trials(connection, eval_id, tasks_dir, *, pair=None, run_id=None, protocol=qc.FORMAT):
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
        and spec["output_format"] in (None, qc.FORMAT, wm.DESKTOP_FORMAT),
        "需要 50 步、温度 0、单次 seed 0 的 OSWorld 评测",
    )
    models = spec["model_versions"]
    qc.require(models and len(set(models)) == len(models), "重复模型")
    if pair:
        qc.require(
            protocol in (qc.FORMAT, wm.DESKTOP_FORMAT) and models == list(pair) and spec["output_format"] == protocol and run_id and spec["run_id"] == run_id,
            "非同场双模型验收",
        )
    expected = {t["app_image"] for t in task_set()}
    qc.require(
        len(spec["task_set"]) == len(expected)
        and all(t["task_type"] == "osworld" for t in spec["task_set"])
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
    if pair and protocol == wm.DESKTOP_FORMAT:
        check_memory_evidence(connection, latest.values())
    return list(latest.values())


def check_memory_evidence(connection, rows):
    # A forced request format alone does not prove the workers loaded the new protocol.
    by_id = {r['episode_id']: r for r in rows if r['evidence']}
    ids = list(by_id)
    for start in range(0, len(ids), 64):
        subset = ids[start:start + 64]
        groups = defaultdict(list)
        for step in connection.execute(
            'SELECT episode_id,step_id,model_output FROM steps WHERE episode_id=ANY(%s) ORDER BY episode_id,step_id',
            (subset,),
        ).fetchall():
            groups[step['episode_id']].append(step)
        for eid in subset:
            row, memory = by_id[eid], {}
            if len(groups[eid]) != row['steps']:
                row['evidence'] = False
                continue
            for i, step in enumerate(groups[eid]):
                out = step.get('model_output') or {}
                if (step['step_id'] != i or out.get('output_format') != wm.DESKTOP_FORMAT
                        or out.get('model_version') != row['version']):
                    row['evidence'] = False
                    break
                if row['state'] == 'invalid_output' and i == row['steps'] - 1:
                    row['evidence'] = out.get('invalid') is True and 'memory_after' not in out and 'memory_update' not in out
                    break
                try:
                    value = json.loads(out['raw_output'])['memory']
                    delta = wm.decode_update(memory, value, wm.PATCH)
                    memory = wm.apply(memory, delta, profile=wm.PATCH)
                    if out['memory_update'] != delta or out['memory_after'] != memory or out.get('invalid'):
                        raise ValueError('inconsistent memory')
                except (TypeError, KeyError, ValueError):
                    row['evidence'] = False
                    break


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
        return dict(against=other, complete=False)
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
        if r["official_infeasible"]:
            counts["infeasible_tasks"] += 1
            if state == "ok":
                counts["infeasible_ok"] += 1
            elif state == "invalid_output":
                signals["format"] += 1
            else:
                signals["feasibility"] += 1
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
            signals["recovery" if revisit or r.get("max_stuck", 0) >= 3 else "long_workflow"] += 1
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
        counts=dict(Counter(r["state"] for r in selected)),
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
