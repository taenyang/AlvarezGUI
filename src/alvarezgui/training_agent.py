"""Control-plane client the H800 launcher trains through: run logs and metrics, rollout rounds,
checkpoint registration, retention and post-training evaluation. Standard library only.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import quote, unquote, urlparse
from urllib.request import Request, urlopen

log = logging.getLogger("alvarezgui.training_agent")
SCORED_OUTCOMES = {"success", "unsuccessful", "invalid_output", "max_steps"}
SFT_EVAL_MAX_STEPS = 50  # same as the formal AndroidWorld paired evaluations
# Episode reward of an invalid output (unparseable JSON, or a tap outside the task controls): worse than
# not solving (0) so the policy learns to stay in the action protocol, small next to success (1).
# ponytail: fixed constant; make it a TrainingConfig knob if a run needs another value.
INVALID_OUTPUT_REWARD = -0.2
# Runtime errors (sandbox, ADB, artifact storage) say nothing about the policy, so a slot is rerun
# with its seed instead of being dropped from the group baseline.
# ponytail: fixed attempt count, make it a TrainingConfig knob if runs need different budgets.
MAX_ROLLOUT_ATTEMPTS = 6
# Parallel screenshot downloads when building a round's rows; one at a time took ~53 ms each (760 in 40 s).
DOWNLOAD_THREADS = 16
STUCK_REPEATS = 3


def _bare_action(step: dict[str, Any]) -> str:
    action = {key: value for key, value in (step.get("action") or {}).items() if key != "thought"}
    return json.dumps(action, sort_keys=True, ensure_ascii=False)


def _progress_state(step: dict[str, Any]) -> str | None:
    observation = step.get("observation") or {}
    if observation.get("ui_text") is not None:
        return json.dumps(sorted(observation["ui_text"]), ensure_ascii=False)
    return observation.get("screen_hash")


def stuck_steps(rollout: dict[str, Any], repeats: int = STUCK_REPEATS) -> set[int]:
    """Steps repeating an action from an unchanged UI/screen; missing state evidence is not a stuck step."""
    steps = [step for step in rollout.get("step_records", []) if step.get("model_output")]
    stuck: set[int] = set()
    for index in range(repeats - 1, len(steps)):
        window = steps[index - repeats + 1:index + 1]
        states = {_progress_state(step) for step in window}
        if len(states) == 1 and None not in states and len({_bare_action(step) for step in window}) == 1:
            stuck.add(window[-1]["step_id"])
    return stuck


class RunCanceled(Exception):
    pass


def _recent_actions(steps: list[dict[str, Any]], outcomes: bool) -> list[dict[str, Any]]:
    """Reproduce TaskStore.recent_actions for a step prefix, oldest first, for the RL trainer.

    Serving annotated each recorded action with the NEXT step's foreground package (the outcome), and the
    newest action had no successor yet so carried none. The trainer sees the whole episode, so it must
    rebuild the history as of a step, not as of the end: ``steps`` is the prefix before that step. The
    annotation is attached only for history_outcomes checkpoints: the training validator rejects a
    foreground field the dataset does not declare, and the others were trained without it.
    """
    history = []
    for index, step in enumerate(steps):
        action = dict(step.get("action") or {})
        following = steps[index + 1] if index + 1 < len(steps) else None
        foreground = ((following or {}).get("observation") or {}).get("foreground_package")
        if outcomes and foreground:
            action["foreground"] = foreground
        history.append(action)
    return history


class ControlPlane:
    def __init__(self, base_url: str, password: str, timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.password = password
        self.timeout = timeout

    def call(self, method: str, path: str, body: Any = None, headers: dict[str, str] | None = None) -> Any:
        payload = None if body is None else json.dumps(body).encode()
        request = Request(
            self.base_url + path,
            data=payload,
            method=method,
            headers={
                "Authorization": f"Bearer {self.password}",
                "Content-Type": "application/json",
                **(headers or {}),
            },
        )
        with urlopen(request, timeout=self.timeout) as response:
            data = response.read()
        return json.loads(data) if response.headers.get("Content-Type", "").startswith("application/json") else data

    def download(self, path: str, target: Path) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.call("GET", path))


def episode_advantages(rollouts: list[dict[str, Any]], *, std: bool = True) -> dict[str, float]:
    """Group-normalized episode reward; infrastructure errors are excluded from the baseline.

    ``std=False`` keeps only the mean baseline (Dr. GRPO, GiGPO with F_norm = 1)."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for rollout in rollouts:
        if rollout["outcome"] in SCORED_OUTCOMES:
            groups.setdefault(rollout["group_id"], []).append(rollout)
    advantages: dict[str, float] = {}
    for members in groups.values():
        rewards = [member["reward_total"] for member in members]
        mean = statistics.fmean(rewards)
        scale = (statistics.pstdev(rewards) or 1.0) if std else 1.0
        for member in members:
            advantages[member["episode_id"]] = (member["reward_total"] - mean) / scale
    return advantages


# Policy algorithms share rollout collection and the clipped ratio. Each one is a preset of the components
# below (one screenshot -> one action is one "step"); a run's config overrides any of them.
#   grpo     DeepSeekMath GRPO: advantage (r - mean) / std, each rollout's steps averaged (1/|o_i|).
#   dapo     DAPO: same advantage, zero-variance groups dropped (dynamic sampling, without its refill),
#            mean over all steps of the batch (1/sum|o_i|), clip-higher 0.28, rollouts that hit max_steps
#            masked (overlong filtering) but kept in the baseline.
#   dr_grpo  Dr. GRPO: advantage r - mean (no std), every step divided by the constant max_steps.
#   gigpo    GiGPO: A_E(episode) + omega * A_S(step); A_S groups steps of the same group by identical
#            screen (anchor state) and compares discounted returns gamma^(T-t) * R. Paper defaults
#            omega=1, gamma=0.95; F_norm=1 here. Steps averaged over the batch as in its Eq. 9.
# Every preset skips zero-advantage steps (rows()), so groups with identical rewards never train
# except under a step term, which can still separate shorter and longer successes.
# ponytail: no KL term anywhere (beta=0, as DAPO/Dr. GRPO); add a reference model if drift appears.
ALGORITHM_PRESETS: dict[str, dict[str, Any]] = {
    "grpo": {"advantage_std": True, "drop_zero_variance_groups": False, "overlong": "fail",
             "loss_normalization": "per_rollout", "step_advantage_omega": 0.0, "clip_epsilon_high": None},
    "dapo": {"advantage_std": True, "drop_zero_variance_groups": True, "overlong": "mask",
             "loss_normalization": "batch_steps", "step_advantage_omega": 0.0, "clip_epsilon_high": 0.28},
    "dr_grpo": {"advantage_std": False, "drop_zero_variance_groups": False, "overlong": "fail",
                "loss_normalization": "constant", "step_advantage_omega": 0.0, "clip_epsilon_high": None},
    "gigpo": {"advantage_std": False, "drop_zero_variance_groups": False, "overlong": "fail",
              "loss_normalization": "batch_steps", "step_advantage_omega": 1.0, "clip_epsilon_high": None},
}
STEP_ADVANTAGE_GAMMA = 0.95


def policy_components(algorithm: str, config: dict[str, Any]) -> dict[str, Any]:
    """The algorithm's preset with the run's explicit (non-None) overrides applied."""
    if algorithm not in ALGORITHM_PRESETS:
        raise ValueError(f"unknown policy algorithm {algorithm!r}")
    keys = (*ALGORITHM_PRESETS[algorithm], "step_advantage_gamma", "loss_normalization_constant")
    return {**ALGORITHM_PRESETS[algorithm], "step_advantage_gamma": STEP_ADVANTAGE_GAMMA,
            "loss_normalization_constant": config.get("max_steps"), "overlong_penalty": -0.1,
            **{key: config[key] for key in keys if config.get(key) is not None},
            **{key: config[key] for key in ("overlong_penalty",) if key in config}}


def anchor_state(step: dict[str, Any]) -> str | None:
    """GiGPO anchor key: the UI text the step started from.

    Not the screenshot hash: the status-bar clock makes identical screens hash differently."""
    ui_text = (step.get("observation") or {}).get("ui_text")
    return json.dumps(sorted(ui_text), ensure_ascii=False) if ui_text else None


def step_advantages(rollouts: list[dict[str, Any]], algorithm: str, max_steps: int,
                    config: dict[str, Any] | None = None) -> dict[tuple[str, int], tuple[float, float]]:
    """``(episode_id, step_id) -> (advantage, loss_weight)`` for every trainable model step.

    The trainer minimizes ``sum(loss_weight * clipped_ratio_loss)`` over a round, so loss weights encode
    each algorithm's normalization. Steps without model output (fixture setup) are not trainable.
    ``config`` overrides the algorithm's components (see ALGORITHM_PRESETS)."""
    c = policy_components(algorithm, {"max_steps": max_steps, **(config or {})})
    local = (config or {}).get("credit_assignment") == "local"
    scored = [r for r in rollouts if r["outcome"] in SCORED_OUTCOMES]
    if c["overlong"] == "penalty":
        scored = [{**r, "reward_total": c["overlong_penalty"]} if r["outcome"] == "max_steps" else r for r in scored]
    if c["drop_zero_variance_groups"] and not local:
        # An equal-reward group has zero advantage; drop it before the step count so its steps do not
        # dilute the normalization of the rest (without this, rows() still skips its zero-advantage steps).
        rewards: dict[str, set[float]] = {}
        for rollout in scored:
            # Invalid-output shaping must not turn a wholly unsuccessful group into a "mixed" one.
            rewards.setdefault(rollout["group_id"], set()).add(max(0.0, rollout["reward_total"]))
        scored = [r for r in scored if len(rewards[r["group_id"]]) > 1]
    baseline = episode_advantages(scored, std=c["advantage_std"])
    if c["overlong"] == "mask" and not local:
        # Overlong filtering: a rollout cut off at max_steps is not trained, but it stays in the baseline
        # above (its reward is a real observation of the policy).
        scored = [r for r in scored if r["outcome"] != "max_steps"]
    trainable = {r["episode_id"]: [s for s in r.get("step_records", []) if s.get("model_output")] for r in scored}
    stuck_penalty = float((config or {}).get("stuck_penalty", 0.0))
    repeated = {rollout["episode_id"]: stuck_steps(rollout) for rollout in scored} if stuck_penalty or local else {}
    if local:
        # Keep only causally local steps: successes minus verified loops, or failure's invalid/terminate/stuck steps.
        # Empty groups therefore cost no forward pass and do not dilute batch-step normalization.
        for rollout in scored:
            steps = trainable[rollout["episode_id"]]
            if rollout["reward_total"] > 0:
                trainable[rollout["episode_id"]] = [
                    step for step in steps if step["step_id"] not in repeated[rollout["episode_id"]]]
                continue
            local_steps = []
            for position, step in enumerate(steps):
                wrong_terminate = (rollout["outcome"] == "unsuccessful" and position == len(steps) - 1
                                   and (step.get("action") or {}).get("type") == "terminate")
                stuck = step["step_id"] in repeated[rollout["episode_id"]]
                invalid = bool((step.get("model_output") or {}).get("invalid"))
                if c["overlong"] == "mask" and rollout["outcome"] == "max_steps":
                    wrong_terminate = invalid = False
                if wrong_terminate or stuck or invalid:
                    local_steps.append(step)
            trainable[rollout["episode_id"]] = local_steps
    step_count = sum(len(steps) for steps in trainable.values())
    if not step_count:
        return {}
    step_relative: dict[tuple[str, int], float] = {}
    if c["step_advantage_omega"]:
        # Discounted return of each step: the only reward is the episode's final one, at its last step.
        gamma = c["step_advantage_gamma"]
        returns: dict[tuple[str, int], float] = {}
        anchors: dict[tuple[str, str], list[tuple[str, int]]] = {}
        for rollout in scored:
            steps = trainable[rollout["episode_id"]]
            for position, step in enumerate(steps):
                key = (rollout["episode_id"], step["step_id"])
                returns[key] = gamma ** (len(steps) - 1 - position) * rollout["reward_total"]
                if (state := anchor_state(step)) is not None:
                    anchors.setdefault((rollout["group_id"], state), []).append(key)
        for members in anchors.values():
            if len(members) > 1:  # A singleton anchor has no peers to compare with: A_S = 0.
                mean = statistics.fmean(returns[key] for key in members)
                for key in members:
                    step_relative[key] = returns[key] - mean
    rollout_count = sum(1 for steps in trainable.values() if steps)
    invalid_reward = float((config or {}).get("invalid_output_reward", INVALID_OUTPUT_REWARD))
    result: dict[tuple[str, int], tuple[float, float]] = {}
    for rollout in scored:
        steps = trainable[rollout["episode_id"]]
        for step in steps:
            key = (rollout["episode_id"], step["step_id"])
            weight = {"per_rollout": lambda: 1 / (len(steps) * rollout_count),
                      "batch_steps": lambda: 1 / step_count,
                      "constant": lambda: 1 / (c["loss_normalization_constant"] * rollout_count)}[c["loss_normalization"]]()
            if local and rollout["reward_total"] <= 0:
                wrong_terminate = (rollout["outcome"] == "unsuccessful" and step["step_id"] == steps[-1]["step_id"]
                                   and (step.get("action") or {}).get("type") == "terminate")
                invalid = bool((step.get("model_output") or {}).get("invalid"))
                advantage = ((invalid_reward if wrong_terminate or invalid else 0.0)
                             + (stuck_penalty if key[1] in repeated.get(key[0], ()) else 0.0))
            else:
                # Never dilute a successful trajectory. In an all-failed group only the stuck steps get a
                # nonzero advantage, so this teaches recovery without inventing a task-progress reward.
                shaping = (stuck_penalty if not local and rollout["outcome"] != "success"
                           and key[1] in repeated.get(key[0], ()) else 0.0)
                advantage = (baseline[rollout["episode_id"]]
                             + c["step_advantage_omega"] * step_relative.get(key, 0.0) + shaping)
            # A penalty for invalid output can make ordinary failure look relatively good when nobody succeeded.
            # Never reinforce a wholly failed trajectory; partial composite credit (> 0) remains eligible.
            if rollout["reward_total"] <= 0:
                advantage = min(0.0, advantage)
            result[key] = (advantage, weight)
    return result


def rollout_metrics(rollouts: list[dict[str, Any]]) -> dict[str, float]:
    scored = [r for r in rollouts if r["outcome"] in SCORED_OUTCOMES]
    if not scored:
        return {"rollout/scored": 0.0}
    groups: dict[str, list[float]] = {}
    for rollout in scored:
        groups.setdefault(rollout["group_id"], []).append(rollout["reward_total"])
    # Per-step sampling entropy from the model service; a collapse here precedes zero-variance groups.
    entropies = [step["model_output"]["entropy"] for rollout in scored for step in rollout.get("step_records") or []
                 if (step.get("model_output") or {}).get("entropy") is not None]
    memory_steps = [s['model_output'] for r in scored for s in r.get('step_records') or []
                    if (s.get('model_output') or {}).get('output_format') == 'thought-memory-action-v2']
    repeated_pairs = total_pairs = 0
    for rollout in scored:
        actions = [_bare_action(step) for step in rollout.get("step_records", []) if step.get("model_output")]
        repeated_pairs += sum(left == right for left, right in zip(actions, actions[1:]))
        total_pairs += max(0, len(actions) - 1)
    return {
        "rollout/scored": float(len(scored)),
        "rollout/reward_mean": statistics.fmean(r["reward_total"] for r in scored),
        "rollout/reward_std": statistics.pstdev(r["reward_total"] for r in scored),
        "rollout/success_rate": sum(r["outcome"] == "success" for r in scored) / len(scored),
        "rollout/invalid_output_rate": sum(r["outcome"] == "invalid_output" for r in scored) / len(scored),
        **({'rollout/flat_set_rate': sum(bool(o.get('memory_normalized')) for o in memory_steps) / len(memory_steps)}
           if memory_steps else {}),
        "rollout/mean_steps": statistics.fmean(r["steps"] for r in scored),
        "rollout/zero_variance_groups": float(sum(len(set(v)) <= 1 for v in groups.values())),
        "rollout/errors": float(sum(r["outcome"] == "error" for r in rollouts)),
        "rollout/retries": float(sum(r.get("attempts", 1) - 1 for r in rollouts)),
        "rollout/adjacent_repeat_rate": repeated_pairs / total_pairs if total_pairs else 0.0,
        "rollout/stuck_episode_rate": sum(bool(stuck_steps(r)) for r in scored) / len(scored),
        **({"rollout/entropy": statistics.fmean(entropies)} if entropies else {}),
    }


def sampling_metrics(config: dict, rollouts: list[dict], rows: list[dict]) -> dict[str, float]:
    """Measure actual logical slots, not retry attempts. Count trainable steps after row filtering."""
    if not rollouts:
        return {}
    rewards: dict[str, set[float]] = {}
    for r in rollouts:
        group = rewards.setdefault(r['group_id'], set())
        if r['outcome'] in SCORED_OUTCOMES:
            # Match the refill policy: an invalid output alone does not make an all-failed group mixed.
            group.add(max(0., r['reward_total']))
    groups = len(rewards)
    slots = len(rollouts)
    attempts = sum(r.get('attempts', 1) for r in rollouts)
    model_steps = sum(r['model_steps'] if 'model_steps' in r else r['steps'] for r in rollouts)
    budget = groups * config.get('group_size', 4)
    return {
        'sampling/slots': slots,
        'sampling/attempts': attempts,
        'sampling/fixed_budget': budget,
        'sampling/savings': 1 - slots / budget,
        'sampling/mean_group_size': slots / groups,
        'sampling/mixed_group_rate': sum(len(v) > 1 for v in rewards.values()) / groups,
        'sampling/train_rows': len(rows),
        'sampling/rows_per_attempt': len(rows) / attempts,
        **({'sampling/train_step_rate': len(rows) / model_steps} if model_steps else {}),
    }


def _sampling_key(image: str) -> str:
    # AndroidWorld seeds are variants of one task. Other backends keep their full image key.
    return image.rsplit(':', 1)[0] if image.startswith('android_world:') else image


def _group_size(config: dict, history: dict, image: str) -> int:
    full = config['group_size']
    wins, total = history.get(_sampling_key(image), (0, 0))
    if not total:
        return full
    if not wins:
        return min(full, 4)
    return min(full, 2) if wins / total > 0.8 else full


def _add_sampling_results(history: dict, rollouts: list[dict]) -> None:
    # list_rollouts returns only the final attempt for each (round, group_id, seed).
    for r in rollouts:
        if r['outcome'] in SCORED_OUTCOMES:
            counts = history.setdefault(_sampling_key(r['app_image']), [0, 0])
            counts[0] += int(r['outcome'] == 'success')
            counts[1] += 1


def _validate_sampling_round(config: dict, number: int, history: dict, results: list[dict]) -> None:
    """Do not enqueue a different budget if the control plane cannot reproduce a completed round."""
    expected = {f'r{number}-t{i}': task['app_image'] for i, task in enumerate(round_tasks(config, number))}
    seeds: dict[str, set[int]] = {group: set() for group in expected}
    first = config.get('seed', 0) + 1000 * number
    for row in results:
        group, seed = row['group_id'], row['seed']
        if (group not in expected or row['app_image'] != expected[group] or row['round'] != number
                or row['outcome'] not in SCORED_OUTCOMES | {'error', 'canceled'} or seed in seeds[group]):
            raise ValueError(f'round {number}: inconsistent or unfinished rollout history for {group}')
        seeds[group].add(seed)
    for group, image in expected.items():
        size = _group_size(config, history, image)
        count = len(seeds[group])
        if (not count or count % size or count > size * (1 + config.get('mixed_group_resamples', 0))
                or seeds[group] != set(range(first, first + count))):
            raise ValueError(f'round {number}: incomplete rollout history for {group}')


def _save_sampling(path: Path, history: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(history, sort_keys=True).encode()
    # Keep the original JSON shape. A partial write or a valid JSON file missing keys must not
    # silently change the next round's group sizes. A stale checksum simply triggers a rebuild.
    for target, payload in ((path.with_suffix('.sha256'), hashlib.sha256(data).hexdigest().encode()), (path, data)):
        tmp = target.with_suffix(target.suffix + '.tmp')
        tmp.write_bytes(payload)
        tmp.replace(target)


def _read_sampling(path: Path) -> dict | None:
    try:
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != path.with_suffix('.sha256').read_text().strip():
            return None
        counts = json.loads(data)
    except (FileNotFoundError, ValueError):
        return None
    if not isinstance(counts, dict) or not all(
            key and isinstance(pair, list) and len(pair) == 2 and all(type(n) is int for n in pair)
            and 0 <= pair[0] <= pair[1] and pair[1] > 0 for key, pair in counts.items()):
        return None
    return counts


class TrainingAgent:
    def __init__(
        self,
        control_plane: ControlPlane,
        *,
        work_root: Path,
    ) -> None:
        self.cp = control_plane
        self.work_root = work_root

    def log(self, run_id: str, message: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
        log.info("%s %s", run_id, message)
        try:
            self.cp.call("POST", f"/internal/v1/training/runs/{run_id}/logs", {"lines": [line]})
        except Exception as exc:
            log.warning("log upload failed: %s", exc)

    def metrics(self, run_id: str, step: int, values: dict[str, float]) -> None:
        points = [
            {"name": name, "step": step, "value": float(value)}
            for name, value in values.items()
            if value is not None and math.isfinite(float(value))
        ]
        if not points:
            return
        status = self.cp.call("POST", f"/internal/v1/training/runs/{run_id}/metrics", {"points": points})["status"]
        if status == "CANCELED":
            raise RunCanceled(run_id)

    def finish(self, run_id: str, succeeded: bool, metrics: dict[str, Any], checkpoint_uri: str | None) -> None:
        self.cp.call("POST", f"/internal/v1/training/runs/{run_id}/finish", {
            "succeeded": succeeded, "metrics": metrics, "checkpoint_uri": checkpoint_uri,
        })

    def publish(self, run: dict[str, Any], version: str) -> None:
        """Make ``version`` the run's model, merge its adapter once, drop old checkpoints, evaluate."""
        self.cp.call("POST", f"/api/v1/model-versions/{quote(version, safe='')}/promote")
        self.log(run["run_id"], f"{version} is the run's model")
        self.prune_checkpoints(run, version)
        merged = self.merge_once(run, version)
        if merged == version:
            self.queue_evaluation(run, version)
        elif (body := self.evaluation_request(run, merged)) is not None:
            # The merged version is registered only once its pod finishes (~10 min); the launcher's tick
            # submits this request then. Writing it here keeps a launcher restart from losing the evaluation.
            pending = self.work_root / run["run_id"] / "auto-eval.json"
            pending.parent.mkdir(parents=True, exist_ok=True)
            pending.write_text(json.dumps({"body": body, "idempotency_key": f"{run['run_id']}:auto-eval"}))

    def merge_once(self, run: dict[str, Any], version: str) -> str:
        """Only evaluate full weights. Let the launcher retry publication if a merge cannot be queued."""
        model = self.cp.call("GET", f"/internal/v1/model-versions/{quote(version, safe='')}")
        if not model["adapter"]:
            return version
        target = f"{version}-merged"
        if len(target) > 100:  # Custom names may already fill the merge API's limit before suffixes.
            target = f"{run['run_id']}-merged"
        try:
            self.cp.call("POST", f"/api/v1/model-versions/{quote(version, safe='')}/merge",
                         {"target_version": target})
        except HTTPError as exc:
            if exc.code != 409:  # Already registered or queued on a previous tick.
                raise
        self.log(run["run_id"], f"merging {version} -> {target}")
        return target

    def prune_checkpoints(self, run: dict[str, Any], keep: str, *, online_uri: str | None = None) -> None:
        """During training only prune older sibling rounds; publication does the final sweep."""
        every = run["config"].get("checkpoint_every")
        try:
            versions = self.cp.call("GET", "/api/v1/catalog")["model_versions"]
        except OSError as exc:
            self.log(run["run_id"], f"checkpoint retention skipped: {exc}")
            return
        if online_uri is not None:
            # A registration conflict is safe to replay only if it points at this run's new weights.
            if not any(m.get("run_id") == run["run_id"] and m["version"] == keep and m["status"] != "RETIRED"
                       and m["checkpoint_uri"] == online_uri for m in versions):
                self.log(run["run_id"], f"checkpoint retention skipped: cannot confirm {keep}")
                return
            prefix, _, latest = online_uri.rpartition("/round-")
            if not prefix or not latest.isdigit():
                return
        for model in versions:
            if (model.get("run_id") != run["run_id"] or model["version"] == keep or model["status"] == "RETIRED"
                    or checkpoint_retained(model["checkpoint_uri"], every)):
                continue
            if online_uri is not None:
                parent, _, number = model["checkpoint_uri"].rpartition("/round-")
                if (model.get("kind") != "checkpoint" or parent != prefix or not number.isdigit()
                        or int(number) >= int(latest)):
                    continue
            path = f"/api/v1/model-versions/{quote(model['version'], safe='')}"
            try:
                self.cp.call("DELETE", path)
                self.log(run["run_id"], f"deleted checkpoint {model['version']} (outside every-{every} retention)")
            except OSError as exc:
                self.log(run["run_id"], f"kept checkpoint {model['version']}: delete failed: {exc}")

    def register_epochs(self, run: dict[str, Any], directory: Path) -> None:
        """Register the trainer's ``epoch-N`` models."""
        for path in epoch_checkpoints(directory):
            metrics = json.loads((path / "metrics.json").read_text())
            self.register(run, path, metrics, f"e{path.name.removeprefix('epoch-')}")

    def evaluation_request(self, run: dict[str, Any], version: str) -> dict[str, Any] | None:
        config = run["config"]
        tasks = config.get("eval_tasks")  # Never the training pool: train and evaluation sets stay apart.
        if not (config.get("eval_trials") and tasks):
            return None
        versions = [config["eval_baseline"], version] if config.get("eval_baseline") else [version]
        return {
            "model_versions": versions,
            **({"home_open_app_versions": versions} if config.get("eval_home_open_app") else {}),
            "tasks": tasks,
            "trials_per_task": config["eval_trials"],
            # Online RL evaluates at its rollout length. SFT has no rollouts: its config max_steps (default 3)
            # is unused in training and capped v16's auto-eval at 3 steps, so SFT uses the formal-eval length.
            "max_steps": config["max_steps"] if run.get("algorithm") != "sft" else SFT_EVAL_MAX_STEPS,
            **({"step_budget": "official"} if config.get("eval_step_budget") == "official" else {}),
            "temperature": 0.0,
            "seed": config["eval_seed"] if config.get("eval_seed") is not None else config.get("seed", 0),
            "run_id": run["run_id"],
            "runtime_backend": "auto",  # Evaluation pools need not match the rollout backend.
            "accelerator": "h800",
        }

    def queue_evaluation(self, run: dict[str, Any], version: str) -> None:
        body = self.evaluation_request(run, version)
        if body is None:
            return
        evaluation = self.cp.call("POST", "/api/v1/evaluations", body,
                                  {"Idempotency-Key": f"{run['run_id']}:auto-eval"})
        self.log(run["run_id"], f"queued evaluation {evaluation['eval_id']} of {version}")

    def _sampling_history(self, run: dict, number: int) -> dict:
        # Never consult the current round: it may be partially enqueued or awaiting a refill.
        if not number or not run['config'].get('adaptive_group_size'):
            return {}
        run_id, config = run['run_id'], run['config']
        directory = self.work_root / run_id
        history = {}
        start = number
        while start:
            saved = _read_sampling(directory / f'round-{start - 1}' / 'sampling.json')
            if saved is not None:
                history = saved
                break
            start -= 1
        for previous in range(start, number):
            state = self.cp.call('GET', f'/internal/v1/training/runs/{run_id}/rollouts?round={previous}&history_only=true')
            if state['status'] == 'CANCELED':
                raise RunCanceled(run_id)
            completed = state['tasks']
            _validate_sampling_round(config, previous, history, completed)
            _add_sampling_results(history, completed)
            _save_sampling(directory / f'round-{previous}' / 'sampling.json', history)
        if start < number:
            self.log(run_id, f'round {number}: rebuilt sampling history from rounds {start}–{number - 1}')
        return history

    def request_rollouts(self, run: dict[str, Any], round_number: int, policy_version: str) -> None:
        """Queue one round of rollout groups; task idempotency keys make a repeated request a no-op."""
        config = run['config']
        history = self._sampling_history(run, round_number)
        batches = {}
        for index, task in enumerate(round_tasks(config, round_number)):
            size = _group_size(config, history, task['app_image'])
            batches.setdefault(size, []).append({'group_id': f'r{round_number}-t{index}', 'task': task})
        for size, groups in batches.items():
            images = ', '.join(g['task']['app_image'] for g in groups)
            self.log(run['run_id'], f'round {round_number}: group_size={size} tasks {images}')
            self.cp.call('POST', f"/internal/v1/training/runs/{run['run_id']}/rollouts", {
                'round': round_number, 'policy_version': policy_version, 'group_size': size,
                'max_steps': config['max_steps'], 'temperature': config['temperature'],
                'seed': config.get('seed', 0) + 1000 * round_number, 'groups': groups,
            })

    def refill_zero_variance_groups(self, run: dict[str, Any], round_number: int,
                                    rollouts: list[dict[str, Any]]) -> bool:
        """Append at most N fresh group-size batches to equal-reward groups.

        Originals stay in the baseline: refilling must not cherry-pick away failed trajectories. Fresh slot
        indices produce fresh sampling seeds, and idempotency keys make a launcher restart safe.
        """
        config = run.get("config", {})
        budget = config.get("mixed_group_resamples", 0)
        if not budget:
            return False
        history = self._sampling_history(run, round_number)
        grouped: dict[str, list[dict[str, Any]]] = {}
        for rollout in rollouts:
            grouped.setdefault(rollout["group_id"], []).append(rollout)
        refills: dict[tuple[int, int], list[dict[str, Any]]] = {}
        for group_id, members in grouped.items():
            group_size = _group_size(config, history, members[0]['app_image'])
            scored = [r for r in members if r["outcome"] in SCORED_OUTCOMES]
            generation, remainder = divmod(len(members), group_size)
            if (remainder or not generation or generation > budget or len(scored) != len(members)
                    or len({max(0.0, r["reward_total"]) for r in scored}) > 1):
                continue
            first = members[0]
            refills.setdefault((generation, group_size), []).append({
                "group_id": group_id,
                "task": {"task_type": first["task_type"], "app_image": first["app_image"],
                         "instruction": first["instruction"]},
            })
        for (generation, group_size), groups in refills.items():
            self.cp.call("POST", f"/internal/v1/training/runs/{run['run_id']}/rollouts", {
                "round": round_number,
                "slot_offset": generation * group_size,
                "policy_version": rollouts[0]["policy_version"],
                "group_size": group_size,
                "max_steps": config["max_steps"],
                "temperature": config["temperature"],
                "seed": config.get("seed", 0) + 1000 * round_number,
                "groups": groups,
            })
        if refills:
            self.log(run["run_id"], f"round {round_number}: refilling {sum(map(len, refills.values()))} "
                                    f"zero-variance groups (generation {min(refills)[0]})")
            return True
        return False

    def finished_rollouts(self, run: dict[str, Any], round_number: int) -> list[dict[str, Any]] | None:
        state = self.cp.call("GET", f"/internal/v1/training/runs/{run['run_id']}/rollouts?round={round_number}")
        if state["status"] == "CANCELED":
            raise RunCanceled(run["run_id"])
        rollouts = state["tasks"]
        if any(r["outcome"] in {"queued", "running"} for r in rollouts):
            return None
        for rollout in rollouts:
            if rollout["outcome"] == "invalid_output":
                rollout["reward_total"] = run.get("config", {}).get("invalid_output_reward", INVALID_OUTPUT_REWARD)
        errors = sum(r["outcome"] == "error" for r in rollouts)
        if errors:
            retry = self.cp.call("POST", f"/internal/v1/training/runs/{run['run_id']}/rollouts/retry",
                                 {"round": round_number, "max_attempts": MAX_ROLLOUT_ATTEMPTS})
            retried, deferred = retry["tasks"], retry.get("deferred", 0)
            if retried:
                self.log(run["run_id"], f"round {round_number}: retrying {len(retried)} of {errors} "
                                        "rollouts that hit runtime errors")
            if retried or deferred:
                return None  # Backoff/circuit breaker: wait, never mistake a delayed retry for an exhausted one.
            self.log(run["run_id"], f"round {round_number}: {errors} rollouts still failed after "
                                    f"{MAX_ROLLOUT_ATTEMPTS} attempts; excluded from training")
        if self.refill_zero_variance_groups(run, round_number, rollouts):
            return None
        if run.get('config', {}).get('adaptive_group_size'):
            history = self._sampling_history(run, round_number)
            _add_sampling_results(history, rollouts)
            _save_sampling(self.work_root / run['run_id'] / f'round-{round_number}' / 'sampling.json', history)
        return rollouts

    def rows(self, run: dict[str, Any], round_number: int, rollouts: list[dict[str, Any]],
             policy_path: str | None = None) -> list[dict[str, Any]]:
        from alvarezgui import working_memory as wm
        from alvarezgui.policy_output import history_steps, policy_history_outcomes, policy_instruction, recent

        # Render each step's prompt from the checkpoint that sampled it, so the row matches what serving
        # sent the model: the checkpoint's output_format and its last history_steps previous actions.
        policy_file = Path(policy_path or run.get("base_model", "")) / "policy_config.json"
        policy = json.loads(policy_file.read_text(encoding="utf-8")) if policy_file.is_file() else {}
        output_format = policy.get("output_format", run["config"].get("output_format", "action-v1"))
        window, outcomes = history_steps(policy), policy_history_outcomes(policy)
        algorithm = run["algorithm"]
        advantages = step_advantages(rollouts, algorithm, run["config"]["max_steps"], run["config"])
        image_dir = self.work_root / run["run_id"] / f"round-{round_number}"
        rows, downloads = [], []
        for rollout in rollouts:
            steps = rollout.get("step_records", [])
            for index, step in enumerate(steps):
                advantage, loss_weight = advantages.get((rollout["episode_id"], step["step_id"]), (0.0, 0.0))
                if advantage == 0.0:  # No gradient; skip the screenshot download and forward pass.
                    continue
                output = step["model_output"]
                if not output.get("raw_output"):
                    continue  # An invalid output the model service did not return text for.
                image = image_dir / f"{rollout['episode_id']}-{step['step_id']}.png"
                downloads.append((f"/api/v1/episodes/{rollout['episode_id']}/steps/{step['step_id']}/screenshot",
                                  image))
                history = recent(_recent_actions(steps[:index], outcomes), window)
                memory = (steps[index - 1]['model_output']['memory_after']
                          if output_format == wm.FORMAT and index else {})
                rows.append({
                    "id": f"{rollout['episode_id']}-step-{step['step_id']}",
                    "episode_id": rollout["episode_id"],
                    "group_id": rollout["group_id"],
                    "step_id": step["step_id"],
                    "image": str(image),
                    "instruction": rollout["instruction"],
                    "history": history,
                    "history_steps": window,
                    **({"memory_profile": policy['memory_profile']} if policy.get('memory_profile') else {}),
                    **({"memory": memory} if output_format == wm.FORMAT else {}),
                    "history_outcomes": outcomes,
                    "output_format": output_format,
                    "conversations": [
                        {"role": "user", "content": policy_instruction(
                            rollout["instruction"], output_format, history, history_outcomes=outcomes, memory=memory,
                            memory_profile=policy.get('memory_profile'))},
                        {"role": "assistant", "content": output["raw_output"]},
                    ],
                    **({'rollout_trace': output['rollout_trace']} if output.get('rollout_trace') else {}),
                    "reward": {"total": rollout["reward_total"]},
                    "advantage": advantage,
                    "loss_weight": loss_weight,
                    "done": step["done"],
                    # Unparseable completions are trainable only as penalized policy steps, never as SFT.
                    **({"invalid_output": True} if output.get("invalid") else {}),
                })
        with ThreadPoolExecutor(DOWNLOAD_THREADS) as pool:
            list(pool.map(lambda item: self.cp.download(*item), downloads))  # list() re-raises a failed download.
        self.log(run["run_id"], f"round {round_number}: {len(rows)} training rows from {len(rollouts)} rollouts")
        return rows

    def register(self, run: dict[str, Any], output_dir: Path, metrics: dict[str, Any], suffix: str) -> str:
        """Register ``output_dir`` (a CFS path) as ``<model_name>-<suffix>``."""
        if not any((output_dir / name).is_file() for name in ("config.json", "adapter_config.json")):
            raise RuntimeError(f"training did not produce a reloadable checkpoint in {output_dir}")
        if (output_dir / "adapter_config.json").is_file():
            metrics = {**metrics, "finetuning_method": "lora"}
        model_name = run.get("config", {}).get("model_name") or run["run_id"]
        version = f"{model_name}-{suffix}"
        try:
            self.cp.call("POST", "/internal/v1/model-versions", {
                "version": version,
                "base_model": run["base_model"],
                "checkpoint_uri": output_dir.as_uri(),
                "status": "REGISTERED",
                "run_id": run["run_id"],
                "metrics": {key: value for key, value in metrics.items() if isinstance(value, (int, float, str))},
            })
        except HTTPError as exc:
            if exc.code != 409:
                raise
        self.log(run["run_id"], f"registered {version} -> {output_dir}")
        return version

def epoch_checkpoints(directory: Path) -> list[Path]:
    """The trainer's published ``epoch-N`` models in ``directory``, in epoch order."""
    found = [path for path in directory.glob("epoch-*") if path.is_dir() and path.name[6:].isdigit()]
    return sorted(found, key=lambda path: int(path.name[6:]))


def checkpoint_retained(uri: str | None, every: int | None) -> bool:
    """Whether retention keeps a ``round-N`` (0-based) or ``epoch-N`` (1-based) checkpoint; others always stay."""
    kind, _, number = Path(unquote(urlparse(uri or "").path)).name.partition("-")
    if kind not in {"round", "epoch"} or not number.isdigit():
        return True
    return bool(every) and (int(number) + (kind == "round")) % every == 0


def round_tasks(config: dict[str, Any], round_number: int) -> list[dict[str, Any]]:
    """One round's slice of seeded shuffles of the pool: every task once before any repeats,
    and the same groups again when a resumed launcher re-requests a round."""
    tasks = config["tasks"]
    per_round = config.get("tasks_per_round") or len(tasks)
    if per_round >= len(tasks):
        return tasks
    rng = random.Random(config.get("seed", 0))
    order: list[dict[str, Any]] = []
    while len(order) < (round_number + 1) * per_round:
        order += rng.sample(tasks, len(tasks))
    return order[round_number * per_round:(round_number + 1) * per_round]


def train_options(config: dict[str, Any], algorithm: str | None = None) -> dict[str, Any]:
    """Map a run's TrainingConfig onto ``policy_training.train`` keyword arguments."""
    return {
        "learning_rate": config["learning_rate"],
        **({"sft_plan": config["sft_plan"]} if config.get("sft_plan") is not None else {}),
        "epochs": config["epochs"],
        "gradient_accumulation": config["gradient_accumulation"],
        "finetuning_method": config.get("finetuning_method", "full"),
        "train_merger_mlp": config.get("train_merger_mlp", False),
        "batch_size": config.get("batch_size", 1),
        "cache_preprocessed": config.get("cache_preprocessed", False),
        "gradient_checkpointing": config.get("gradient_checkpointing", True),
        "shuffle": config.get("shuffle", False),
        "output_format": config.get("output_format", "action-v1"),
        "seed": config.get("seed", 0),
        "clip_epsilon": config["clip_epsilon"],
        # The algorithm preset's upper bound (DAPO 0.28) unless the run sets one.
        "clip_epsilon_high": (config.get("clip_epsilon_high") if config.get("clip_epsilon_high") is not None
                              else ALGORITHM_PRESETS.get(algorithm, {}).get("clip_epsilon_high")),
        "group_size": config["group_size"],
        "max_grad_norm": config.get("max_grad_norm"),
    }
