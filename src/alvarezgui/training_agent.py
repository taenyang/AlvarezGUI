"""GPU-host training agent: claims runs from the control plane, trains, and reports progress over HTTP.

Only needs the standard library plus the MiniCPM training dependencies; it never talks to PostgreSQL.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import socket
import statistics
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError
from urllib.parse import quote, unquote, urlparse
from urllib.request import Request, urlopen

log = logging.getLogger("alvarezgui.training_agent")
TERMINAL = {"SUCCEEDED", "FAILED", "CANCELED"}
SCORED_OUTCOMES = {"success", "unsuccessful", "invalid_output", "max_steps"}
# Episode reward of an invalid output (unparseable JSON, or a tap outside the task controls): worse than
# not solving (0) so the policy learns to stay in the action protocol, small next to success (1).
# ponytail: fixed constant; make it a TrainingConfig knob if a run needs another value.
INVALID_OUTPUT_REWARD = -0.2
POLICY_ALGORITHMS = {"grpo", "dapo", "dr_grpo", "gigpo"}
# Runtime errors (sandbox, ADB, artifact storage) say nothing about the policy, so a slot is rerun
# with its seed instead of being dropped from the group baseline.
# ponytail: fixed attempt count, make it a TrainingConfig knob if runs need different budgets.
MAX_ROLLOUT_ATTEMPTS = 3
# Parallel screenshot downloads when building a round's rows; one at a time took ~53 ms each (760 in 40 s).
DOWNLOAD_THREADS = 16


class RunCanceled(Exception):
    pass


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


def gpu_snapshot() -> list[dict[str, Any]]:
    try:
        output = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in output.strip().splitlines():
        index, name, util, used, total, temp = (part.strip() for part in line.split(","))
        gpus.append({
            "index": int(index),
            "name": name,
            "utilization_percent": float(util),
            "memory_used_mib": float(used),
            "memory_total_mib": float(total),
            "temperature_c": float(temp),
        })
    return gpus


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
    """GiGPO anchor key: the UI text the step started from (for Sokoban it includes the board).

    Not the screenshot hash: the status-bar clock makes identical boards hash differently."""
    ui_text = (step.get("observation") or {}).get("ui_text")
    return json.dumps(sorted(ui_text), ensure_ascii=False) if ui_text else None


def step_advantages(rollouts: list[dict[str, Any]], algorithm: str, max_steps: int,
                    config: dict[str, Any] | None = None) -> dict[tuple[str, int], tuple[float, float]]:
    """``(episode_id, step_id) -> (advantage, loss_weight)`` for every trainable model step.

    The trainer minimizes ``sum(loss_weight * clipped_ratio_loss)`` over a round, so loss weights encode
    each algorithm's normalization. Steps without model output (fixture setup) are not trainable.
    ``config`` overrides the algorithm's components (see ALGORITHM_PRESETS)."""
    c = policy_components(algorithm, {"max_steps": max_steps, **(config or {})})
    scored = [r for r in rollouts if r["outcome"] in SCORED_OUTCOMES]
    if c["overlong"] == "penalty":
        scored = [{**r, "reward_total": c["overlong_penalty"]} if r["outcome"] == "max_steps" else r for r in scored]
    if c["drop_zero_variance_groups"]:
        # An equal-reward group has zero advantage; drop it before the step count so its steps do not
        # dilute the normalization of the rest (without this, rows() still skips its zero-advantage steps).
        rewards: dict[str, set[float]] = {}
        for rollout in scored:
            rewards.setdefault(rollout["group_id"], set()).add(rollout["reward_total"])
        scored = [r for r in scored if len(rewards[r["group_id"]]) > 1]
    baseline = episode_advantages(scored, std=c["advantage_std"])
    if c["overlong"] == "mask":
        # Overlong filtering: a rollout cut off at max_steps is not trained, but it stays in the baseline
        # above (its reward is a real observation of the policy).
        scored = [r for r in scored if r["outcome"] != "max_steps"]
    trainable = {r["episode_id"]: [s for s in r.get("step_records", []) if s.get("model_output")] for r in scored}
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
    result: dict[tuple[str, int], tuple[float, float]] = {}
    for rollout in scored:
        steps = trainable[rollout["episode_id"]]
        for step in steps:
            key = (rollout["episode_id"], step["step_id"])
            weight = {"per_rollout": lambda: 1 / (len(steps) * rollout_count),
                      "batch_steps": lambda: 1 / step_count,
                      "constant": lambda: 1 / (c["loss_normalization_constant"] * rollout_count)}[c["loss_normalization"]]()
            result[key] = (baseline[rollout["episode_id"]] + c["step_advantage_omega"] * step_relative.get(key, 0.0),
                           weight)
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
    return {
        "rollout/scored": float(len(scored)),
        "rollout/reward_mean": statistics.fmean(r["reward_total"] for r in scored),
        "rollout/reward_std": statistics.pstdev(r["reward_total"] for r in scored),
        "rollout/success_rate": sum(r["outcome"] == "success" for r in scored) / len(scored),
        "rollout/invalid_output_rate": sum(r["outcome"] == "invalid_output" for r in scored) / len(scored),
        "rollout/mean_steps": statistics.fmean(r["steps"] for r in scored),
        "rollout/zero_variance_groups": float(sum(len(set(v)) <= 1 for v in groups.values())),
        "rollout/errors": float(sum(r["outcome"] == "error" for r in rollouts)),
        "rollout/retries": float(sum(r.get("attempts", 1) - 1 for r in rollouts)),
        **({"rollout/entropy": statistics.fmean(entropies)} if entropies else {}),
    }


class TrainingAgent:
    def __init__(
        self,
        control_plane: ControlPlane,
        *,
        node_id: str,
        checkpoint_root: Path,
        work_root: Path,
        model_service_url: str | None,
        poll_seconds: float = 5.0,
        rollout_timeout_seconds: float = 3 * 3600,
    ) -> None:
        self.cp = control_plane
        self.node_id = node_id
        self.checkpoint_root = checkpoint_root
        self.work_root = work_root
        self.model_service_url = model_service_url
        self.poll_seconds = poll_seconds
        self.rollout_timeout_seconds = rollout_timeout_seconds
        self.active_run: str | None = None
        self.run_started = 0.0

    # --- background reporting ------------------------------------------------

    def start_heartbeat(self) -> None:
        def loop() -> None:
            while True:
                gpus = gpu_snapshot()
                try:
                    self.cp.call("POST", f"/internal/v1/nodes/{self.node_id}/heartbeat", {
                        "role": "gpu",
                        "address": socket.gethostname(),
                        "capacity": {"gpus": len(gpus), "training_runs": 1},
                        "resources": {"gpus": gpus, "active_run": self.active_run},
                        "heartbeat_interval_seconds": 10,
                    })
                    run_id = self.active_run
                    if run_id and gpus:
                        step = int(time.monotonic() - self.run_started)
                        self.cp.call("POST", f"/internal/v1/training/runs/{run_id}/metrics", {"points": [
                            {"name": "gpu/utilization_percent", "step": step, "value": gpus[0]["utilization_percent"]},
                            {"name": "gpu/memory_used_mib", "step": step, "value": gpus[0]["memory_used_mib"]},
                        ]})
                except Exception as exc:
                    log.warning("heartbeat failed: %s", exc)
                time.sleep(10)

        threading.Thread(target=loop, name="heartbeat", daemon=True).start()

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

    # --- main loop -------------------------------------------------------------

    def run_forever(self) -> None:
        self.start_heartbeat()
        while True:
            try:
                if not self.run_once():
                    time.sleep(self.poll_seconds)
            except Exception:
                log.exception("agent loop failed")
                time.sleep(self.poll_seconds)

    def run_once(self) -> bool:
        run = self.cp.call("POST", "/internal/v1/training/claim")["run"]
        if run is None:
            return False
        self.active_run, self.run_started = run["run_id"], time.monotonic()
        try:
            self.run_claimed(run)
        finally:
            self.active_run = None
        return True

    def run_claimed(self, run: dict[str, Any]) -> None:
        run_id = run["run_id"]
        try:
            self.log(run_id, f"claimed {run['algorithm']} run from base {run['base_model']}")
            result = self.execute(run)
            self.finish(run_id, True, result["metrics"], result["checkpoint_uri"])
            self.log(run_id, "finished")
        except RunCanceled:
            self.log(run_id, "canceled; stopped without registering a checkpoint")
        except Exception as exc:
            log.exception("run %s failed", run_id)
            self.log(run_id, f"failed: {exc}")
            self.finish(run_id, False, {"error": str(exc)[:500]}, None)

    def finish(self, run_id: str, succeeded: bool, metrics: dict[str, Any], checkpoint_uri: str | None) -> None:
        self.cp.call("POST", f"/internal/v1/training/runs/{run_id}/finish", {
            "succeeded": succeeded, "metrics": metrics, "checkpoint_uri": checkpoint_uri,
        })

    def execute(self, run: dict[str, Any]) -> dict[str, Any]:
        from alvarezgui.minicpm_training import load_dataset

        config = run["config"]
        base_path = _local_path(run.get("base_model_checkpoint_uri"), "base model")
        run_dir = self.checkpoint_root / run["run_id"]
        if run["algorithm"] == "sft" or (run["algorithm"] in POLICY_ALGORITHMS and run.get("dataset_version")):
            rows = load_dataset(_local_path(run.get("dataset_source"), "dataset"))
            self.log(run["run_id"], f"offline {run['algorithm']} on {len(rows)} rows")
            output_dir = run_dir / "final"
            self.unload_serving()
            try:
                metrics = self.train(run, base_path, rows, output_dir, step_offset=0,
                                     save_every=config.get("checkpoint_every"))
            finally:
                self.release_training_memory()
            self.register_epochs(run, run_dir)
            version = self.register(run, output_dir, metrics, "final")
        elif run["algorithm"] in POLICY_ALGORITHMS:
            version, output_dir, metrics = self.online_grpo(run, base_path, run_dir)
        else:
            raise RuntimeError(f"algorithm {run['algorithm']} is not supported by this agent")
        self.publish(run, version)
        return {"metrics": {**metrics, "model_version": version}, "checkpoint_uri": output_dir.as_uri()}

    def publish(self, run: dict[str, Any], version: str) -> None:
        """Make ``version`` the run's model, drop checkpoints outside the retention interval, evaluate."""
        self.cp.call("POST", f"/api/v1/model-versions/{quote(version, safe='')}/promote")
        self.log(run["run_id"], f"{version} is the run's model")
        self.prune_checkpoints(run, version)
        self.queue_evaluation(run, version)

    def prune_checkpoints(self, run: dict[str, Any], keep: str) -> None:
        """Best effort: a checkpoint that cannot be deleted stays listed and can be deleted by hand."""
        every = run["config"].get("checkpoint_every")
        try:
            versions = self.cp.call("GET", "/api/v1/catalog")["model_versions"]
        except OSError as exc:
            self.log(run["run_id"], f"checkpoint retention skipped: {exc}")
            return
        for model in versions:
            if (model.get("run_id") != run["run_id"] or model["version"] == keep or model["status"] == "RETIRED"
                    or checkpoint_retained(model["checkpoint_uri"], every)):
                continue
            path = f"/api/v1/model-versions/{quote(model['version'], safe='')}"
            try:
                try:
                    self.cp.call("DELETE", path)
                except HTTPError as exc:
                    # Online RL leaves a sampling policy loaded on the serving host.
                    if exc.code != 409 or "MODEL_LOADED" not in exc.read().decode(errors="replace"):
                        raise
                    self.cp.call("POST", f"{path}/offline")
                    self.cp.call("DELETE", path)
                self.log(run["run_id"], f"deleted checkpoint {model['version']} (outside every-{every} retention)")
            except OSError as exc:
                self.log(run["run_id"], f"kept checkpoint {model['version']}: delete failed: {exc}")

    def register_epochs(self, run: dict[str, Any], directory: Path,
                        copy: Callable[[Path], str] | None = None) -> None:
        """Register the trainer's ``epoch-N`` models; ``copy`` publishes each to the serving host first."""
        for path in epoch_checkpoints(directory):
            metrics = json.loads((path / "metrics.json").read_text())
            self.register(run, path, metrics, f"e{path.name.removeprefix('epoch-')}",
                          checkpoint_uri=copy(path) if copy else None)

    def queue_evaluation(self, run: dict[str, Any], version: str) -> None:
        config = run["config"]
        tasks = config.get("eval_tasks")  # Never the training pool: train and evaluation sets stay apart.
        if config.get("eval_trials") and tasks:
            evaluation = self.cp.call(
                "POST",
                "/api/v1/evaluations",
                {
                    "model_versions": [run["base_model"], version],
                    "tasks": tasks,
                    "trials_per_task": config["eval_trials"],
                    "max_steps": config["max_steps"],
                    "temperature": 0.0,
                    "seed": config.get("seed", 0),
                    "run_id": run["run_id"],
                    "runtime_backend": run.get("runtime_backend", "firecracker"),
                    "accelerator": "h800",  # Post-training evaluation always runs on H800, whatever trained.
                },
                {"Idempotency-Key": f"{run['run_id']}:auto-eval"},
            )
            self.log(run["run_id"], f"queued evaluation {evaluation['eval_id']} of {run['base_model']} vs {version}")

    def online_grpo(self, run: dict[str, Any], base_path: str, run_dir: Path) -> tuple[str, Path, dict[str, Any]]:
        config = run["config"]
        policy_version, policy_path = run["base_model"], base_path
        step_offset = 0
        metrics: dict[str, Any] = {}
        output_dir = Path(policy_path)
        for round_number in range(config["rounds"]):
            self.log(run["run_id"], f"round {round_number}: {run['algorithm']} sampling with {policy_version}")
            rollouts = self.collect(run, round_number, policy_version)
            summary = rollout_metrics(rollouts)
            self.metrics(run["run_id"], round_number, summary)
            rows = self.rows(run, round_number, rollouts)
            if not rows:
                self.log(run["run_id"], f"round {round_number}: no group had reward variance; policy unchanged")
                metrics = {**summary, "skipped_rounds": metrics.get("skipped_rounds", 0) + 1}
                continue
            self.unload_serving()
            output_dir = run_dir / f"round-{round_number}"
            try:
                trained_metrics = self.train(run, policy_path, rows, output_dir, step_offset,
                                             sampling_temperature=config.get("temperature"))
            finally:
                self.release_training_memory()
            metrics = {**summary, **trained_metrics}
            step_offset += metrics["step_count"]
            policy_version = self.register(run, output_dir, metrics, f"r{round_number}")
            policy_path = str(output_dir)
        if policy_version == run["base_model"]:
            raise RuntimeError("no round produced a policy update (all groups had zero reward variance)")
        return policy_version, output_dir, metrics

    def collect(self, run: dict[str, Any], round_number: int, policy_version: str) -> list[dict[str, Any]]:
        self.request_rollouts(run, round_number, policy_version)
        deadline = time.monotonic() + self.rollout_timeout_seconds
        while (rollouts := self.finished_rollouts(run, round_number)) is None:
            if time.monotonic() > deadline:
                raise RuntimeError(f"round {round_number} rollouts did not finish in time")
            time.sleep(self.poll_seconds)
        return rollouts

    def request_rollouts(self, run: dict[str, Any], round_number: int, policy_version: str) -> None:
        """Queue one round of rollout groups; task idempotency keys make a repeated request a no-op."""
        config = run["config"]
        tasks = round_tasks(config, round_number)
        self.log(run["run_id"], f"round {round_number}: tasks {', '.join(t['app_image'] for t in tasks)}")
        groups = [
            {"group_id": f"r{round_number}-t{index}", "task": task}
            for index, task in enumerate(tasks)
        ]
        self.cp.call("POST", f"/internal/v1/training/runs/{run['run_id']}/rollouts", {
            "round": round_number,
            "policy_version": policy_version,
            "group_size": config["group_size"],
            "max_steps": config["max_steps"],
            "temperature": config["temperature"],
            "seed": config.get("seed", 0) + 1000 * round_number,
            "groups": groups,
        })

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
            retried = self.cp.call("POST", f"/internal/v1/training/runs/{run['run_id']}/rollouts/retry",
                                   {"round": round_number, "max_attempts": MAX_ROLLOUT_ATTEMPTS})["tasks"]
            if retried:
                self.log(run["run_id"], f"round {round_number}: retrying {len(retried)} of {errors} "
                                        "rollouts that hit runtime errors")
                return None
            self.log(run["run_id"], f"round {round_number}: {errors} rollouts still failed after "
                                    f"{MAX_ROLLOUT_ATTEMPTS} attempts; excluded from training")
        return rollouts

    def rows(self, run: dict[str, Any], round_number: int, rollouts: list[dict[str, Any]]) -> list[dict[str, Any]]:
        from alvarezgui.minicpm_service import service_instruction

        algorithm = run["algorithm"]
        advantages = step_advantages(rollouts, algorithm, run["config"]["max_steps"], run["config"])
        image_dir = self.work_root / run["run_id"] / f"round-{round_number}"
        rows, downloads = [], []
        for rollout in rollouts:
            for step in rollout.get("step_records", []):
                advantage, loss_weight = advantages.get((rollout["episode_id"], step["step_id"]), (0.0, 0.0))
                if advantage == 0.0:  # No gradient; skip the screenshot download and forward pass.
                    continue
                output = step["model_output"]
                if not output.get("raw_output"):
                    continue  # An invalid output the model service did not return text for.
                image = image_dir / f"{rollout['episode_id']}-{step['step_id']}.png"
                downloads.append((f"/api/v1/episodes/{rollout['episode_id']}/steps/{step['step_id']}/screenshot",
                                  image))
                rows.append({
                    "id": f"{rollout['episode_id']}-step-{step['step_id']}",
                    "episode_id": rollout["episode_id"],
                    "group_id": rollout["group_id"],
                    "step_id": step["step_id"],
                    "image": str(image),
                    "conversations": [
                        {"role": "user", "content": service_instruction(rollout["instruction"])},
                        {"role": "assistant", "content": output["raw_output"]},
                    ],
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

    def train(self, run: dict[str, Any], base_path: str, rows: list[dict[str, Any]], output_dir: Path,
              step_offset: int, save_every: int | None = None,
              sampling_temperature: float | None = None) -> dict[str, Any]:
        from alvarezgui.minicpm_training import train

        return train(
            run["algorithm"],
            base_path,
            rows,
            output_dir,
            **train_options(run["config"], run["algorithm"]),
            save_every=save_every,
            sampling_temperature=sampling_temperature,
            compute_old_logprob=True,
            on_step=lambda step, values: self.metrics(run["run_id"], step_offset + step, values),
        )

    def register(self, run: dict[str, Any], output_dir: Path, metrics: dict[str, Any], suffix: str,
                 checkpoint_uri: str | None = None) -> str:
        """Register ``output_dir``; ``checkpoint_uri`` overrides where serving hosts will find the copy."""
        if not any((output_dir / name).is_file() for name in ("config.json", "adapter_config.json")):
            raise RuntimeError(f"training did not produce a reloadable checkpoint in {output_dir}")
        model_name = run.get("config", {}).get("model_name") or run["run_id"]
        version = f"{model_name}-{suffix}"
        try:
            self.cp.call("POST", "/internal/v1/model-versions", {
                "version": version,
                "base_model": run["base_model"],
                "checkpoint_uri": checkpoint_uri or output_dir.as_uri(),
                "status": "REGISTERED",
                "run_id": run["run_id"],
                "metrics": {key: value for key, value in metrics.items() if isinstance(value, (int, float, str))},
            })
        except HTTPError as exc:
            if exc.code != 409:
                raise
        self.log(run["run_id"], f"registered {version} -> {checkpoint_uri or output_dir}")
        return version

    def release_training_memory(self) -> None:
        try:
            import torch
        except ImportError:
            return
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def unload_serving(self) -> None:
        """Free GPU memory held by the co-located model service before a full-parameter update."""
        if not self.model_service_url:
            return
        try:
            with urlopen(Request(self.model_service_url.rstrip("/") + "/internal/v1/model/unload",
                                 data=b"{}", method="POST"), timeout=30):
                pass
        except OSError as exc:
            log.warning("could not unload model service: %s", exc)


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
    """Map a run's TrainingConfig onto ``minicpm_training.train`` keyword arguments."""
    return {
        "learning_rate": config["learning_rate"],
        "epochs": config["epochs"],
        "gradient_accumulation": config["gradient_accumulation"],
        "finetuning_method": config.get("finetuning_method", "full"),
        "train_merger_mlp": config.get("train_merger_mlp", False),
        "multiview": config.get("multiview", False),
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


def _local_path(uri: str | None, what: str) -> str:
    if not uri:
        raise RuntimeError(f"{what} has no checkpoint/source path")
    parsed = urlparse(uri)
    path = unquote(parsed.path) if parsed.scheme == "file" else uri
    if parsed.scheme not in {"", "file"} or not Path(path).exists():
        raise RuntimeError(f"{what} path is not available on this GPU host: {uri}")
    return path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--control-plane-url", required=True)
    parser.add_argument("--node-id", default=f"gpu-{socket.gethostname()}")
    parser.add_argument("--checkpoint-root", default="/home/alvarez-checkpoints")
    parser.add_argument("--work-root", default="/home/alvarez-training-data/runs")
    parser.add_argument("--model-service-url", default="http://127.0.0.1:18081")
    args = parser.parse_args()
    password = os.environ.get("CONSOLE_PASSWORD")
    if not password:
        raise SystemExit("CONSOLE_PASSWORD must be set")
    TrainingAgent(
        ControlPlane(args.control_plane_url, password),
        node_id=args.node_id,
        checkpoint_root=Path(args.checkpoint_root),
        work_root=Path(args.work_root),
        model_service_url=args.model_service_url,
    ).run_forever()


if __name__ == "__main__":
    main()
