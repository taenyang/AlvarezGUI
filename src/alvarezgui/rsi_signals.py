"""Shared, observation-only failure signals. Never treat a heuristic as a grade."""

from __future__ import annotations

from collections import Counter, defaultdict
import json

VERSION = "screen-action-v1"


def trace(steps, *, desktop=False):
    last = None
    streak = longest = 0
    action_run = longest_action = 0
    first_loop = None
    pairs = Counter()
    final = None
    for step in steps:
        action = step.get("action") or {}
        final = action.get("type")
        screen = step.get("screen_hash")
        if not screen or not final or final in ("terminate", "infeasible"):
            streak, last = 0, None
            continue
        # Preserve coordinates, keys, text and durations. Missing hashes are never a match.
        behavior = {k: v for k, v in action.items() if k not in ("thought", "memory", "memory_update")}
        pair = (screen, json.dumps(behavior, sort_keys=True, ensure_ascii=False))
        pairs[pair] += 1
        if desktop:
            action_run = action_run + 1 if last and pair[1] == last[1] else 1
            longest_action = max(longest_action, action_run)
        streak = streak + 1 if pair == last else 1
        last = pair
        longest = max(longest, streak)
        if streak == 3 and first_loop is None:
            first_loop = step["step_id"] + 1
    stats = dict(
        max_stuck=longest,
        first_loop=first_loop,
        duplicates=sum(pairs.values()) - len(pairs),
        final_action=final,
        steps=len(steps),
        hashes=sum(bool(s.get("screen_hash")) for s in steps),
    )
    if desktop:
        stats.update(max_action_run=longest_action, max_pair_visits=max(pairs.values(), default=0))
    return stats


def inspect_steps(connection, ids, *, desktop=False):
    ids = list(dict.fromkeys(e for e in ids if e))
    result = {}
    for i in range(0, len(ids), 64):
        groups = defaultdict(list)
        rows = connection.execute(
            """SELECT episode_id, step_id, action, observation->>'screen_hash' AS screen_hash
            FROM steps WHERE episode_id = ANY(%s) ORDER BY episode_id, step_id""",
            (ids[i : i + 64],),
        ).fetchall()
        for row in rows:
            groups[row["episode_id"]].append(row)
        for eid, steps in groups.items():
            if all(s["step_id"] == j for j, s in enumerate(steps)):
                result[eid] = trace(steps, desktop=desktop)
    return result


def coverage(rows):
    # Count canonical supervised targets only, not reset/partial memory rebuild views.
    original = [r for r in rows if not r.get("memory_variant")]
    full = [
        r
        for r in original
        if (r.get("history_steps") or 0) > 0 and len(r.get("history") or []) == r["history_steps"]
    ]
    return dict(
        rows=len(original),
        full_history_rows=len(full),
        full_history_episodes=len({r["episode_id"] for r in full}),
        episodes=len({r["episode_id"] for r in original}),
        recovery_rows=sum(r.get("sft_bucket") == "recovery" for r in original),
        terminal_rows=sum(bool(r.get("done")) for r in original),
    )


def recovery_plan(target):
    """Require a concrete reversible skill from the teacher; counts alone never invent a slip."""
    if (
        not target.get("gap_from")
        or not target.get("evidence")
        or not target.get("gap_by")
        or len((target.get("recovery_skill") or "").strip()) < 6
        or target.get("base_invalid_output", 0) >= target.get("base_n", 0)
    ):
        return target
    loops = target.get("stuck_trials", 0)
    stops = target.get("failed_stops", 0)
    if not (loops or stops):
        return target
    count = min(target["seeds"] - 1, 2 if loops >= 2 or stops >= 2 else 1)
    if count < 1:
        return target
    return dict(
        target,
        recovery_count=count,
        recovery=True,
        clean_count=target["seeds"] - count,
        quota_source=VERSION,
        rules=None,
        rules_for=None,
    )
