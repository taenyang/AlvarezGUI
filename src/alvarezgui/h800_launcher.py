"""H800 training launcher for the control-plane host, which mounts the same CFS path as the H800 pods.

``serve`` claims ``accelerator=h800`` runs, stages the base model and dataset on CFS, starts one
Kubernetes Deployment per run (copied from a template), relays CFS metrics/logs to the control plane,
then registers the checkpoint at its CFS path and deletes the Deployment.
Online GRPO repeats this per round: a serving Deployment answers that round's rollouts with the
current policy, then the run's training worker trains the next policy.
``pod`` is the in-pod entry point. CFS holds all run state, so a restarted launcher resumes its runs.
H800 evaluations (``accelerator=h800``) get one Deployment that preloads their models and serves them
on a free port of the pod's host network behind a per-evaluation token; the launcher publishes that
endpoint to the control plane while it answers, and deletes the Deployment once no trial is left.
Only the standard library is needed outside the pod.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import quote, unquote, urlparse
from urllib.request import Request, urlopen

from alvarezgui.h800_pool import RL_ROLLOUT, RL_TRAINER, PodPool
from alvarezgui.training_agent import ControlPlane, TrainingAgent, rollout_metrics, sampling_metrics, train_options

log = logging.getLogger("alvarezgui.h800_launcher")
# Deployment settings come from var/platform.env (the systemd EnvironmentFile); defaults are this deployment's.
CFS_ROOT = Path(os.environ.get("ALVAREZ_CFS_ROOT", "/ainf-cfs/yangtianze"))
# Versions and datasets registered before CFS-only serving name the retired 4090 host's /home paths;
# their content is at the same relative path on CFS. New registrations use CFS paths directly.
PATH_MAP = (("/home/alvarez-models", "alvarez-models"), ("/home/alvarez-datasets", "alvarez-data"),
            ("/home/alvarez-checkpoints", "alvarez-checkpoints"))
# A merged version's name, which is also its directory under alvarez-checkpoints/merged and alvarez-merges.
MERGE_TARGET = r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}"
# Every H800 pod (training, rollout, evaluation) runs this image's Python: torch 2.14, transformers 5.19,
# peft and accelerate preinstalled, so only the source snapshot goes on PYTHONPATH.
H800_IMAGE = os.environ.get("ALVAREZ_H800_IMAGE", "iregistry.baidu-int.com/sglang-public/sglang_v0.5.23:base")
# Default kubeconfig for the manual H800 tools (smoke_serve_h800, sglang_parity, imgwarm). The launcher service
# itself gets its clusters from --kubeconfig/--template-deployment in its systemd unit.
H800_KUBECONFIG = os.environ.get("ALVAREZ_H800_KUBECONFIG", "/home/github/h800.yaml")
H800_TEMPLATE = os.environ.get("ALVAREZ_H800_TEMPLATE", "ainf-run-data-cleaning-kbench-20261118-t141")
# Overridable so the same adapter can run outside the image.
H800_PYTHON = os.environ.get("ALVAREZ_SGLANG_PYTHON", "/opt/sglang/bin/python3")
# Some H800 nodes still run driver 535 (CUDA 12.2); the image's CUDA 13 forward-compat libraries let its
# cu130 torch run there. Only below 580: the compat package must not shadow a newer driver.
H800_COMPAT = """if [ "$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)" -lt 580 ]; then
    export LD_LIBRARY_PATH="/usr/local/cuda-13.0/compat:$LD_LIBRARY_PATH"
fi
"""
# kernels/: flash-linear-attention 0.6.0 and causal-conv1d 1.7.0 (built for this image's torch) give MiniCPM-V 4.7's
# linear-attention layers their fast path in transformers; sglang has its own kernels and does not get it.
POD_ENV = """export PYTHONPATH="{src}:$root/alvarez-runtime/kernels"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="$root/alvarez-runtime/cache/huggingface" TORCH_HOME="$root/alvarez-runtime/cache/torch"
""" + H800_COMPAT
POD_SCRIPT = """#!/bin/bash
run={run}
root={root}
""" + POD_ENV + """export TRITON_CACHE_DIR="$root/alvarez-runtime/cache/triton" TMPDIR="$run/tmp"
mkdir -p "$TMPDIR"
if [ ! -f "$run/COMPLETE" ] && [ ! -f "$run/FAILED" ]; then
    printf '\\npod %s started: %s\\n' "$(hostname)" "$(date -Is)" >> "$run/run.log"
    # Forward SIGTERM so a deleted/preempted pod's trainer stops before its replacement resumes.
    """ + H800_PYTHON + """ -m alvarezgui.h800_launcher pod "$run" >> "$run/run.log" 2>&1 &
    trainer=$!
    trap 'kill -TERM "$trainer"' TERM
    wait "$trainer" || status=$?
    trap - TERM
    wait "$trainer" 2>/dev/null
    # ponytail: killed by a signal (OOM, preemption) -> restart the container and resume; no retry cap.
    if [ "${{status:-0}}" -ge 128 ]; then exit "$status"; fi
    if [ -n "${{status:-}}" ] && [ ! -f "$run/FAILED" ]; then
        echo "trainer exited with status $status" > "$run/FAILED"
    fi
fi
exec sleep infinity
"""
SERVE_POD_SCRIPT = """#!/bin/bash
work={work}
root={root}
""" + POD_ENV + """export TRITON_CACHE_DIR="$root/alvarez-runtime/cache/triton" TMPDIR="$work/tmp"
mkdir -p "$TMPDIR"
rm -f "$work/ready.json"  # A replacement pod announces its own port.
if [ ! -f "$work/FAILED" ]; then
    printf '\\npod %s started: %s\\n' "$(hostname)" "$(date -Is)" >> "$work/run.log"
    """ + H800_PYTHON + """ -m alvarezgui.h800_launcher serve-pod "$work" >> "$work/run.log" 2>&1 &
    server=$!
    trap 'kill -TERM "$server"' TERM
    wait "$server" || status=$?
    trap - TERM
    if [ "${{status:-0}}" -ge 128 ]; then exit "$status"; fi
    [ -f "$work/FAILED" ] || echo "model service exited with status ${{status:-0}}" > "$work/FAILED"
fi
exec sleep infinity
"""
# Resident online-RL training worker: one process trains every round of a run.
# Not a signal exit -> FAILED is written per round by the worker, so the container itself never ends.
WORKER_POD_SCRIPT = """#!/bin/bash
run={run}
root={root}
""" + POD_ENV + """export TRITON_CACHE_DIR="$root/alvarez-runtime/cache/triton"
printf '\\nresident worker pod %s started: %s\\n' "$(hostname)" "$(date -Is)" >> "$run/worker.log"
""" + H800_PYTHON + """ -m alvarezgui.train_worker "$run" >> "$run/worker.log" 2>&1 &
worker=$!
trap 'kill -TERM "$worker"' TERM
wait "$worker" || status=$?
trap - TERM
# Any exit (crash, kill) restarts the container: the worker resumes the round that has no COMPLETE yet.
exit "${{status:-1}}"
"""
# Restarts in one round beyond this fail the run instead of looping on a broken pod.
MAX_CONTAINER_RESTARTS = 5
# Container-local heartbeats (never on CFS). Startup covers image pull, imports and the first model load.
WORKER_PROBES = {
    "startupProbe": {"exec": {"command": ["test", "-f", "/tmp/alive"]},
                     "periodSeconds": 10, "failureThreshold": 60},
    "livenessProbe": {"exec": {"command": ["bash", "-c", "[ $(( $(date +%s) - $(stat -c %Y /tmp/alive) )) -lt 60 ]"]},
                      "periodSeconds": 10, "failureThreshold": 3},
}
# The adapter writes its port to ready.json and checks the token on every request, /health included,
# so the probe reads both from the pod's work directory. CFS is read here; a hung mount fails the probe.
ROLLOUT_PROBE_COMMAND = (
    'p=$(sed -n \'s/.*"port": *\\([0-9]*\\).*/\\1/p\' {work}/ready.json) && '
    'curl -sf -m 5 -H "Authorization: Bearer $(cat {work}/token)" "http://127.0.0.1:$p/health" >/dev/null'
)


def rollout_probes(work: Path, models: int = 1) -> dict[str, Any]:
    """Probes for a pod running the sglang adapter: rollout (one model) or evaluation (models start one by one).

    Startup allows image pull plus ~5 minutes per model; a hung start (e.g. a server that lost its port) is
    then restarted by kubelet instead of holding every queued trial.
    """
    command = ["bash", "-c", ROLLOUT_PROBE_COMMAND.format(work=work)]
    return {"startupProbe": {"exec": {"command": command}, "periodSeconds": 10, "failureThreshold": 60 + 30 * models},
            "livenessProbe": {"exec": {"command": command}, "periodSeconds": 10, "failureThreshold": 3,
                              "timeoutSeconds": 10}}


# Rollout services for full MiniCPM-V 4.7 weights run sglang.
SGLANG_POD_SCRIPT = """#!/bin/bash
work={work}
root={root}
export PYTHONPATH="{src}" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# Without this torch starts one thread per visible CPU and image preprocessing on a busy node takes ~1.4 s.
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export HF_HOME="$root/alvarez-runtime/cache/huggingface" TRITON_CACHE_DIR="$root/alvarez-runtime/cache/triton-sglang"
# Container-local: sglang binds ZMQ unix sockets under TMPDIR, and sun_path caps at 107 bytes; a long model name
# in $work overflowed it (run_sft_teacher-v8-thought_…-final-merged-s5g deployment, 12-08).
export TMPDIR=/tmp/sglang
""" + H800_COMPAT + """mkdir -p "$TMPDIR"
rm -f "$work/ready.json"
if [ ! -f "$work/FAILED" ]; then
    printf '\\npod %s started: %s\\n' "$(hostname)" "$(date -Is)" >> "$work/run.log"
    """ + H800_PYTHON + """ -m alvarezgui.h800_launcher sglang-adapter "$work" >> "$work/run.log" 2>&1 &
    server=$!
    trap 'kill -TERM "$server"' TERM
    wait "$server" || status=$?
    trap - TERM
    if [ "${{status:-0}}" -ge 128 ]; then exit "$status"; fi
    [ -f "$work/FAILED" ] || echo "sglang adapter exited with status ${{status:-0}}" > "$work/FAILED"
fi
exec sleep infinity
"""


def rollout_weights(policy_path: str) -> str:
    """Where the training pod leaves a LoRA round merged into full weights for sglang."""
    return policy_path.rstrip("/") + "-merged"


# Architectures whose weights sglang 0.5.23 loads and serves: MiniCPM-V 4.7 (needs sglang_patch),
# Qwen3-VL and Qwen3.6 MoE (no patch).
#
# The bar is task accuracy against a reference run, NOT token agreement with HF. HF and sglang differ
# in kernels, attention implementation, batching and reduction order, so greedy decoding is only
# reproducible within one execution path — comparing tokens across them measures nothing.
SGLANG_MODEL_TYPES = ("minicpmv4_7", "qwen3_vl", "qwen3_5_moe")


def sglang_servable(path: str | Path) -> bool:
    """Full weights of a verified architecture with a plain generation policy; the rest stays on HF serving
    (adapters sglang cannot merge, custom inference modes)."""
    checkpoint = Path(path)
    if (checkpoint / "adapter_config.json").is_file() or not (checkpoint / "config.json").is_file():
        return False
    if json.loads((checkpoint / "config.json").read_text()).get("model_type") not in SGLANG_MODEL_TYPES:
        return False
    return _plain_policy(checkpoint)


def sglang_mergeable(path: str | Path) -> bool:
    """A LoRA adapter over servable MiniCPM-V 4.7 weights: merged in the pod, then served by sglang."""
    checkpoint = Path(path)
    adapter = checkpoint / "adapter_config.json"
    if not adapter.is_file():
        return False
    base = json.loads(adapter.read_text()).get("base_model_name_or_path")
    return bool(base) and sglang_servable(base) and _plain_policy(checkpoint)


def _plain_policy(checkpoint: Path) -> bool:
    policy_path = checkpoint / "policy_config.json"
    policy = json.loads(policy_path.read_text()) if policy_path.is_file() else {}
    from alvarezgui import native_tools as nt
    try:
        nt.validate_checkpoint(policy)
    except ValueError:
        return False
    return policy.get('inference_mode') is None


# One H800 card holds 80 GB. A serving pod reserves SGLANG_MEMORY of each card; the weights it loads
# come out of that reservation and whatever is left is the KV cache, so a model only fits on one card
# when its weights stay KV_CACHE_BYTES below the reservation. 35B-A3B weights (70 GB) need two cards.
H800_CARD_BYTES = 80 * 1000**3
SGLANG_MEMORY = 0.8
KV_CACHE_BYTES = 20 * 1000**3


def tensor_parallel_size(path: str | Path, cap: int = 8) -> int:
    """Cards one copy of these weights needs: the smallest power of two that still leaves KV cache room.

    Powers of two only: sglang splits attention heads across cards, and these checkpoints have
    num_key_value_heads=2, so 2 is the largest split that does not replicate KV heads.
    """
    checkpoint = Path(path)
    # An adapter is tiny but loads its full base model alongside it; size the pod for the base.
    adapter = checkpoint / "adapter_config.json"
    if adapter.is_file():
        base = json.loads(adapter.read_text()).get("base_model_name_or_path")
        if base:
            if not Path(base).is_dir():
                # Staging rewrites this to a path on CFS; if it is not there the real size is unknown,
                # and guessing one card OOMs when the base turns out to be 35B.
                raise ValueError(f"{path}: base model {base} is not on this host; cannot size the pod")
            checkpoint = Path(base)
    shards = [*checkpoint.glob("*.safetensors"), *checkpoint.glob("pytorch_model*.bin")]
    if not shards and (checkpoint / "config.json").is_file():
        # Silently returning one card for a real checkpoint would OOM at load; a path that does not
        # exist at all is a caller stub (tests, legacy specs) and keeps the single-card default.
        raise ValueError(f"{path}: no model weights to size the pod from")
    total = sum(shard.stat().st_size for shard in shards)
    per_card = H800_CARD_BYTES * SGLANG_MEMORY - KV_CACHE_BYTES
    size = 1
    while total > per_card * size:
        size *= 2
    if size > cap:  # Also catches a non-power-of-two cap: 4 cards is over a cap of 3.
        raise ValueError(f"{path}: {total / 1e9:.1f} GB of weights need {size} H800 cards, cap is {cap}")
    return size


def _scale_gpu(resources: dict[str, Any], cards: int) -> dict[str, Any]:
    """The template asks for one card (count 1, core 100, memory 812); N cards scale all three,
    which is how the cluster's own multi-card deployments are written (4 cards: 400 / 3248)."""
    scaled = copy.deepcopy(resources)
    for section in ("limits", "requests"):
        for key, value in (scaled.get(section) or {}).items():
            if key.startswith("baidu.com/gpu_"):
                scaled[section][key] = str(int(value) * cards)
    return scaled


def is_online(run: dict[str, Any]) -> bool:
    """GRPO/GIGPO without a dataset samples rollouts with each round's policy."""
    return run["algorithm"] != "sft" and not run.get("dataset_version")


def to_cfs(path: str, root: Path = CFS_ROOT) -> Path:
    if Path(path).is_relative_to(root):
        return Path(path)
    for serving, cfs in PATH_MAP:
        if Path(path).is_relative_to(serving):
            return root / cfs / Path(path).relative_to(serving)
    raise ValueError(f"no CFS mapping for {path}")


def serving_file(path: str, root: Path = CFS_ROOT) -> bytes:
    """A registered file: read here, else its CFS copy."""
    candidates = [Path(path)]
    try:
        candidates.append(to_cfs(path, root))
    except ValueError:
        pass
    for candidate in candidates:
        if candidate.is_file():
            return candidate.read_bytes()
    raise FileNotFoundError(f"{path} is neither here nor on CFS")


def cfs_checkpoint(uri: str | None, root: Path = CFS_ROOT) -> Path | None:
    """CFS original of a launcher checkpoint: ``alvarez-checkpoints/<run_id>/{final,round-N,epoch-N}`` or
    ``alvarez-checkpoints/merged/<version>``, named by its CFS path or a legacy ``/home`` URI."""
    try:
        original = to_cfs(unquote(urlparse(uri).path), root) if uri else None
    except ValueError:
        return None
    if original is None or original.parent.parent != root / "alvarez-checkpoints":
        return None
    owner, name = original.parent.name, original.name
    if owner == "merged":
        if not re.fullmatch(MERGE_TARGET, name):
            return None
    elif not ((name == "final" or re.fullmatch(r"(round|epoch)-[0-9]+", name))
              and (root / "alvarez-runs" / owner / "run.json").is_file()):
        return None
    return None if original.is_symlink() or original.parent.is_symlink() else original


def cfs_staged_copy(uri: str | None, root: Path = CFS_ROOT) -> Path | None:
    """CFS copy that stage_model() made of a serving-host path, recognised by its sync marker."""
    path = unquote(urlparse(uri).path) if uri else None
    try:
        target = to_cfs(path, root) if path else None
    except ValueError:
        return None
    if target is None or target.is_symlink() or target == Path(path):
        return None
    marker = target / ".alvarez-synced"
    return target if marker.is_file() and marker.read_text() == path else None


def sha256_tree(directory: Path) -> dict[str, str]:
    result = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            with path.open("rb") as stream:
                result[str(path.relative_to(directory))] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def deployment_manifest(template: dict[str, Any], name: str, run_id: str, script: Path,
                        probes: dict[str, Any] | None = None, cards: int = 1) -> dict[str, Any]:
    """Copy the template Deployment under a new name and selector, running ``script`` on H800_IMAGE.

    Every pod here asks for a card even when it only merges weights: the Be namespace's volcano
    webhook rejects pods without one ("cpu pod ... is not allowed"), and a smaller card request than
    the template's is rejected too, so a CPU-only merge pod is not an option on this cluster.
    """
    manifest = copy.deepcopy(template)
    meta = manifest["metadata"]
    labels = {key: value for key, value in meta.get("labels", {}).items() if key not in {"gpu-be-label", "manager"}}
    labels.update({"gpu-be-label": name, "alvarez-run": run_id})
    manifest["metadata"] = {
        "name": name, "namespace": meta["namespace"], "labels": labels,
        "annotations": {key: value for key, value in meta.get("annotations", {}).items() if "queue-name" in key},
    }
    manifest.pop("status", None)
    spec = manifest["spec"]
    spec["replicas"] = 1
    spec["selector"] = {"matchLabels": {"gpu-be-label": name}}
    spec["template"]["metadata"]["labels"] = {"gpu-be-label": name, "alvarez-run": run_id}
    spec["template"]["spec"]["containers"][0]["command"] = ["/bin/bash", str(script)]
    spec["template"]["spec"]["containers"][0]["image"] = H800_IMAGE
    spec["template"]["spec"]["containers"][0].update(probes or {})
    container = spec["template"]["spec"]["containers"][0]
    if cards != 1:
        container["resources"] = _scale_gpu(container.get("resources") or {}, cards)
    return manifest


class H800Launcher:
    def __init__(self, agent: TrainingAgent, *, kubectl: list[str], template: str,
                 root: Path = CFS_ROOT, node_id: str = "h800-k8s",
                 source_dir: Path = Path(__file__).resolve().parent, poll_seconds: float = 15.0,
                 pool: str = '', clusters: list[tuple[str, list[str], str]] | None = None) -> None:
        self.agent, self.cp = agent, agent.cp
        self.root, self.runs_root = root, root / "alvarez-runs"
        # (name, kubectl, template) per cluster; the console picks one. The choice survives restarts, since
        # pods already started can only be watched on the cluster that runs them.
        self.clusters = clusters or [("default", kubectl, template)]
        self.cluster_file = root / "alvarez-launcher-cluster"
        saved = self.cluster_file.read_text().strip() if self.cluster_file.is_file() else ""
        self.cluster = saved if saved in self.cluster_names() else self.clusters[0][0]
        self.cluster_pending: str | None = None
        _, self.kubectl, self.template_name = self.clusters[self.cluster_names().index(self.cluster)]
        self.serving_root = root / "alvarez-serving"
        self.deployment_root = root / "alvarez-deployments"
        self.node_id, self.source_dir = node_id, source_dir
        self.poll_seconds = poll_seconds
        self._template: dict[str, Any] | None = None
        self.pool = PodPool(self, pool, H800_IMAGE, H800_PYTHON)
        self.pool_error = False

    # --- commands ---------------------------------------------------------------

    def command(self, args: list[str], stdin: str | None = None) -> str:
        result = subprocess.run(args, capture_output=True, text=True, input=stdin, timeout=3600)
        if result.returncode:
            raise RuntimeError(f"{' '.join(args[:3])} failed: {result.stderr.strip()[-500:]}")
        return result.stdout

    def cluster_names(self) -> list[str]:
        return [name for name, _, _ in self.clusters]

    def switch_cluster(self, wanted: int | None) -> None:
        """Move to the console's cluster (1-based) once no run or evaluation has a pod on the current one.

        Resident deployments move along: withdrawn here, the next tick starts them on the new cluster.
        """
        names = self.cluster_names()
        if type(wanted) is not int or not 1 <= wanted <= len(names) or names[wanted - 1] == self.cluster:
            self.cluster_pending = None
            return
        deployments = self.deployment_dirs()
        if self.active_dirs() or self.serving_dirs() or any(self.deployment_rsi_owner(w) for w in deployments.values()):
            self.cluster_pending = names[wanted - 1]
            return
        # Public services move with the cluster. Return their leases before draining the pool.
        for version, work in deployments.items():
            self.stop_deployment(version, work)
        self.pool.reconcile(deployment_manifest, drain=True)
        self.cluster, self.kubectl, self.template_name = self.clusters[wanted - 1]
        self.cluster_pending, self._template = None, None
        self.cluster_file.write_text(self.cluster)
        log.info("switched to cluster %s", self.cluster)

    def kube(self, *args: str, stdin: str | None = None) -> str:
        return self.command([*self.kubectl, *args], stdin)

    def template(self) -> dict[str, Any]:
        if self._template is None:
            self._template = json.loads(self.kube("get", "deployment", self.template_name, "-o", "json"))
        return self._template

    @staticmethod
    def deployment_name(run_id: str, work: str = "") -> str:
        """One name per pod workload; GRPO rounds get their own, so a terminating one never blocks the next."""
        suffix = f"-{work.removeprefix('round-')}" if work.startswith("round-") else ""
        # run_<hex> ids keep their names; readable ids (run_dr_grpo_android-world-train_...) would give an
        # invalid or colliding DNS name from their first 12 characters, so they use a digest instead.
        key = run_id.removeprefix("run_")[:12]
        if not re.fullmatch(r"[0-9a-f]+", key):
            key = hashlib.sha256(run_id.encode()).hexdigest()[:12]
        return f"alvarez-train-{key}{suffix}"

    def delete_deployment(self, run_id: str) -> None:
        self.pool.release(run_id)
        self.kube("delete", "deployment", "-l", f"alvarez-run={run_id}", "--ignore-not-found", "--wait=false")
        if (self.runs_root / run_id / "serve" / "merged-copies.json").exists():
            self.delete_merged_copies(self.runs_root / run_id)

    def apply_deployment(self, run_id: str, work: Path) -> str:
        name = self.deployment_name(run_id, work.name)
        cards = self._spec_cards(work)
        if work == self.runs_root / run_id:
            slot = self.pool.claim(run_id, None, cards, work)
            if slot:
                return slot
        self.kube("apply", "-f", "-", stdin=json.dumps(
            deployment_manifest(self.template(), name, run_id, work / "pod.sh", cards=cards)))
        return name

    def dedicated_pods(self, name: str, owner: str) -> list[dict]:
        selector = f'gpu-be-label={name},alvarez-run={owner}'
        return json.loads(self.kube('get', 'pods', '-l', selector, '-o', 'json'))['items']

    def take_pending(self, owner: str, name: str, work: Path, index: int | None = None, *,
                     pool_owner: str | None = None, cards: int | None = None) -> str | None:
        """Move an unscheduled, dedicated workload to a newly idle slot, never run two copies."""
        if not self.pool.pods:
            return None
        cards = cards or self._spec_cards(work)
        trainer = owner.startswith('run_') and index == RL_TRAINER
        script = work / ('worker.sh' if trainer else 'pod.sh')
        if not any(self.pool.available(pool_owner or owner, index, cards)):
            return None
        selector = f'gpu-be-label={name},alvarez-run={owner}'
        pods = self.dedicated_pods(name, owner)
        if len(pods) != 1:
            return None
        pod = pods[0]
        # Pending also covers image pull, mounts and init containers on an allocated node.
        if (pod['status'].get('phase') != 'Pending' or pod['spec'].get('nodeName')
                or pod['metadata'].get('deletionTimestamp') or pod['status'].get('containerStatuses')
                or pod['spec']['containers'][0].get('command') != ['/bin/bash', str(script)]):
            return None
        # An assignment can race the check. Foreground deletion fences the old ReplicaSet
        # and its children before publishing a lease. On timeout the next tick reconciles.
        self.kube('delete', 'deployment', '-l', selector, '--cascade=foreground', '--wait=true', '--timeout=20s')
        if self.dedicated_pods(name, owner):
            return None
        if any((work / marker).exists() for marker in ('COMPLETE', 'FAILED', 'DONE')):
            return None
        if index is not None and not trainer:
            (work / 'ready.json').unlink(missing_ok=True)
        if pool_owner:
            work = self.deployment_pool_work(pool_owner)
        slot = self.pool.claim(pool_owner or owner, index, cards, work)
        log.info('pending %s: reassigned to %s', name, slot or 'next scheduling tick')
        return slot

    def write_pod(self, work: Path, run_dir: Path, spec: dict[str, Any]) -> None:
        (work / "spec.json").write_text(json.dumps(spec, default=str, indent=2))
        (work / "pod.sh").write_text(POD_SCRIPT.format(run=work, root=self.root, src=run_dir / "src"))

    # --- loop -------------------------------------------------------------------

    def active_dirs(self) -> list[Path]:
        if not self.runs_root.is_dir():
            return []
        return sorted(path for path in self.runs_root.iterdir()
                      if (path / "run.json").is_file() and not (path / "DONE").exists())

    def serve_forever(self) -> None:
        while True:
            try:
                self.tick()
            except Exception:
                log.exception("launcher tick failed")
            time.sleep(self.poll_seconds)

    def heartbeat(self) -> None:
        names = self.cluster_names()
        capacity = self.pool.capacity()
        if len(names) > 1:
            capacity.update(cluster=names.index(self.cluster) + 1, max_cluster=len(names))
        beat = self.cp.call('POST', f'/internal/v1/nodes/{self.node_id}/heartbeat', {
            'role': 'gpu', 'address': f'k8s:{self.template_name}', 'capacity': capacity,
            'resources': {'accelerator': 'h800', 'active_runs': [path.name for path in self.active_dirs()],
                          'active_evaluations': [path.name for path in self.serving_dirs()],
                          'pod_pool': self.pool.status, 'pod_pool_error': self.pool_error,
                          'cluster': self.cluster, 'clusters': names, 'cluster_pending': self.cluster_pending},
            'heartbeat_interval_seconds': max(10, int(self.poll_seconds)),
        })
        effective = (beat or {}).get('capacity', {})
        self.pool.resize(effective)
        if len(names) > 1:
            self.switch_cluster(effective.get('cluster'))

    def tick(self) -> None:
        # Read persisted targets before the first reconcile too: a launcher restart must
        # not drain a populated console-managed pool using the environment defaults.
        self.heartbeat()
        try:
            self.pool.reconcile(deployment_manifest)
            self.pool_error = False
        except Exception:
            self.pool_error = True
            # Existing leases remain authoritative even if Kubernetes is temporarily unavailable.
            self.pool.pods.clear()
            log.exception('pool sync failed; new jobs will use dedicated deployments')
        # Public deployments and RSI students are independent of run/evaluation services.
        try:
            self.tick_deployments()
        except Exception:
            log.exception("resident deployment tick failed")
        for run_dir in self.active_dirs():
            try:
                self.advance(run_dir)
            except Exception:
                log.exception("run %s: advance failed; retrying next tick", run_dir.name)
        while True:
            run = self.cp.call("POST", "/internal/v1/training/claim")["run"]
            if run is None:
                break
            self.start(run)
        try:
            self.tick_evaluations()
        except Exception:
            log.exception("evaluation serving tick failed")
        try:
            self.tick_merges()
        except Exception:
            log.exception("merge tick failed")
        try:
            self.tick_auto_evaluations()
        except Exception:
            log.exception("pending auto-evaluation tick failed")

    # --- staging ----------------------------------------------------------------

    def start(self, run: dict[str, Any]) -> None:
        run_id = run["run_id"]
        run_dir = self.runs_root / run_id
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text(json.dumps(run, default=str, indent=2))
        self.agent.log(run_id, f"claimed by H800 launcher; staging inputs on CFS {run_dir}")
        try:
            if is_online(run):
                self.stage_online(run, run_dir)
                return
            self.stage(run, run_dir)
            name = self.apply_deployment(run_id, run_dir)
        except Exception as exc:
            log.exception("run %s: staging failed", run_id)
            self.fail(run_id, run_dir, f"H800 staging failed: {exc}")
            return
        message = (f'assigned running H800 pool slot {name}' if name.startswith('alvarez-pool-') else
                   f'created deployment {name}; waiting for an H800 pod')
        self.agent.log(run_id, message)

    def stage(self, run: dict[str, Any], run_dir: Path) -> None:
        base = self.training_base(run)
        source = _uri_path(run.get("dataset_source"), "dataset")
        from alvarezgui import osworld_quality as desktop, osworld_v5_rsi as v5, working_memory as wm
        if desktop.guarded(run.get('dataset_version')):
            memory = run['dataset_version'] in (v5.CONTROL, v5.VERSION)
            path = Path(source)
            desktop.require((memory or run['dataset_version'] in desktop.RELEASES) and path.name == 'train.jsonl'
                            and run['algorithm'] == 'sft' and run['config']['output_format'] == (
                                wm.DESKTOP_FORMAT if memory else desktop.FORMAT),
                            'unexpected training configuration')
            directory = to_cfs(source, self.root).parent
            if (path.parent/'manifest.json').is_file():
                desktop.require((path.parent/'manifest.json').read_bytes() == (directory/'manifest.json').read_bytes(),
                                'serving and CFS manifests differ')
            verifier = v5.verify_release if memory else desktop.verify_release
            rows = verifier(run['dataset_version'], directory, image_root=path.parent)
        else:
            rows = [json.loads(line) for line in serving_file(source, self.root).decode().splitlines() if line.strip()]
        from alvarezgui import transition as tr, native_tools as nt, tool_review
        visual_history = run['config'].get('output_format') in nt.VISUAL
        if visual_history:
            from alvarezgui.policy_training import validate_rows
            validate_rows(rows, run['config']['output_format'], 'sft')
            tool_review.require_reviewed(rows)
        files = dict.fromkeys(path for row in rows for path in
                              ([row['image'], *row['history_images']] if visual_history else [row['image']]))
        missing = [path for path in files if not to_cfs(path, self.root).is_file()]
        self.sync_files(missing)
        for row in rows:
            row["image"] = str(to_cfs(row["image"], self.root))
            if visual_history:
                row['history_images'] = [str(to_cfs(path, self.root)) for path in row['history_images']]
        if visual_history:
            tr.verify_hashes(rows)
        (run_dir / "train.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        spec = {
            "run": run, "base_model": str(base), "dataset": str(run_dir / "train.jsonl"),
            "dataset_source": source, "missing_images_synced": len(missing),
            "output_dir": str(self.root / "alvarez-checkpoints" / run["run_id"] / "final"),
            "source_sha256": self.snapshot_source(run_dir),
            "save_every": run["config"].get("checkpoint_every"),
            # Sized like an evaluation pod; the trainer splits the model over the cards (device_map="auto").
            "cards": tensor_parallel_size(base),
        }
        if run["algorithm"] == "sft":  # The trainer only resumes SFT.
            if run["config"].get("finetuning_method") == "lora":
                adapter = self.continuation_adapter(run, base)
                if adapter is not None:
                    spec["continuation_adapter"] = str(adapter)
                    spec["cards"] = tensor_parallel_size(adapter)
                    self.agent.log(run["run_id"], f"continuing LoRA {run['continuation_adapter']['version']} "
                                                  f"from {run['base_model']}")
            if run['config'].get('output_format') in wm.FORMATS:
                # Match AutoProcessor.from_pretrained(training_path), including continued LoRA.
                from tokenizers import Tokenizer
                from alvarezgui.policy_training import check_memory_target

                tokenizer = Tokenizer.from_file(str(Path(spec.get('continuation_adapter', base)) / 'tokenizer.json'))
                for row in rows:
                    check_memory_target(row, tokenizer)
            spec["checkpoint_dir"] = str(run_dir / "resume")
            spec["resume_every_updates"] = run["config"].get("resume_every_updates")
        self.write_pod(run_dir, run_dir, spec)
        self.agent.log(run["run_id"], f"staged {len(rows)} rows ({len(missing)} images copied) and base {base}")

    def snapshot_source(self, run_dir: Path) -> dict[str, str]:
        """Copy the trainer source so every pod of this run and later audits use exactly this code."""
        shutil.copytree(self.source_dir, run_dir / "src" / "alvarezgui", ignore=shutil.ignore_patterns("__pycache__"))
        return sha256_tree(run_dir / "src")

    def stage_online(self, run: dict[str, Any], run_dir: Path) -> None:
        base = self.training_base(run)
        if run['config'].get('route_replay'):
            from alvarezgui.route_replay import check_config
            check_config(json.loads((base / 'config.json').read_text()))
            if not sglang_servable(base):
                raise ValueError('route_replay requires SGLang serving')
        state = {"round": 0, "policy_version": run["base_model"], "policy_path": str(base), "step_offset": 0,
                 "metrics": {}, "source_sha256": self.snapshot_source(run_dir), "resident": True}
        self.save_online_state(run_dir, state)
        self.agent.log(run["run_id"], f"online {run['algorithm']}: {run['config']['rounds']} rounds, "
                                      f"sampling and training on H800; base {base}")

    def training_base(self, run: dict[str, Any]) -> Path:
        # Check the files too: older registry entries may lack finetuning_method.
        path = _uri_path(run.get("base_model_checkpoint_uri"), "base model")
        if (to_cfs(path, self.root) / "adapter_config.json").is_file():
            raise ValueError("training requires full weights; merge the LoRA adapter first")
        return self.stage_model(path)

    def continuation_adapter(self, run: dict[str, Any], base: Path) -> Path | None:
        """Cross-check registry lineage against the merge manifest before starting a training pod."""
        source = run.get("continuation_adapter")
        policy = base / "policy_config.json"
        merged_from = json.loads(policy.read_text()).get("merged_from") if policy.is_file() else None
        if not source:
            if merged_from:
                raise ValueError(f"missing registered LoRA source for {base}")
            return None
        path = _uri_path(source["checkpoint_uri"], "continuation adapter")
        target = to_cfs(path, self.root)
        if merged_from and to_cfs(merged_from, self.root) != target:
            raise ValueError(f"LoRA source mismatch for {base}: {target} != {merged_from}")
        if not (target / "adapter_config.json").is_file() or not any(
            (target / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")
        ):
            raise ValueError(f"missing LoRA adapter files: {target}")
        return self.stage_model(path)

    def stage_model(self, path: str) -> Path:
        """CFS directory of a registered model; a legacy /home path must already have its CFS copy."""
        target = to_cfs(path, self.root)
        if not target.is_dir():
            raise RuntimeError(f"{path} has no CFS copy at {target}; copy it there first")
        adapter = target / "adapter_config.json"
        if adapter.is_file():
            config = json.loads(adapter.read_text())
            base = str(self.stage_model(config["base_model_name_or_path"]))
            if base != config["base_model_name_or_path"]:
                adapter.write_text(json.dumps({**config, "base_model_name_or_path": base}, indent=2))
        return target

    def sync_files(self, paths: list[str]) -> None:
        """Copy dataset images missing on CFS from this host's /home copy of the dataset."""
        for local, cfs in PATH_MAP:
            relative = [str(Path(path).relative_to(local)) for path in paths if Path(path).is_relative_to(local)]
            if relative:
                self.command(["rsync", "-a", "--files-from=-", f"{local}/", f"{self.root / cfs}/"],
                             "\n".join(relative) + "\n")

    # --- progress ---------------------------------------------------------------

    def advance(self, run_dir: Path) -> None:
        run = json.loads((run_dir / "run.json").read_text())
        run_id = run["run_id"]
        if 'external_deployment' in run:
            if run_id != run_dir.name or run.get('algorithm') != 'sft' or not isinstance(run['external_deployment'], dict):
                raise ValueError('invalid external SFT binding')
        try:
            status = self.cp.call("GET", f"/api/v1/training/runs/{run_id}")["status"]
        except HTTPError as exc:
            if exc.code != 404:
                raise
            status = "DELETED"  # Cancel + delete can happen between two ticks; the CFS run is still terminal.
        external = 'external_deployment' in run
        if status != "RUNNING":
            if external:
                (run_dir / 'CANCEL').touch()  # The UID-bound owner releases its own deployment.
            else:
                self.delete_deployment(run_id)
            (run_dir / "DONE").write_text(f"control plane status {status}\n")
            log.info("run %s: %s; cleanup requested", run_id, status)
            return
        if external:
            # The external controller may be on another cluster. Never allocate a pool slot,
            # reschedule a missing deployment, or delete by label on the selected cluster.
            self.relay(run_id, run_dir)
            if (run_dir / 'FAILED').exists() or (run_dir / 'CANCEL').exists():
                failure = run_dir / 'FAILED'
                message = failure.read_text()[-1500:] if failure.exists() else 'external SFT stopped by owner'
                self.fail(run_id, run_dir, message, external=True)
                return
            if not (run_dir / 'COMPLETE').exists():
                return
        elif (run_dir / "online.json").exists():
            # Each step that moved the state on is followed at once by the next, not a poll interval later.
            while self.advance_online(run, run_dir):
                pass
            return
        elif not self.trained(run_id, run_dir, run_dir):
            return
        output = Path(json.loads((run_dir / "spec.json").read_text())["output_dir"])
        metrics = json.loads((output / "metrics.json").read_text())
        self.agent.register_epochs(run, output.parent)
        version = self.agent.register(run, output, metrics, "final")
        self.succeed(run, run_dir, version, metrics, output, output.as_uri())

    def trained(self, run_id: str, run_dir: Path, work: Path) -> bool:
        """Relay one pod workload; True once it completed and its Deployment is deleted."""
        self.relay(run_id, work)
        if (work / "COMPLETE").exists():
            self.delete_deployment(run_id)
            return True
        if (work / "FAILED").exists():
            self.fail(run_id, run_dir, "H800 training failed: " + (work / "FAILED").read_text()[-1500:])
        elif slot := self.pool.find(run_id):
            if work == run_dir:
                target = self.move_pending_lease(slot, run_id, work)
                if target and target != slot:
                    self.agent.log(run_id, f'pending training moved from {slot} to {target}')
            return False
        elif not self.kube("get", "deployment", "-l", f"alvarez-run={run_id}", "-o", "name").strip():
            # A deleted controller can still have terminating children. Never start a second writer.
            if work == run_dir and self.pool.pods and self.dedicated_pods(self.deployment_name(run_id), run_id):
                return False
            self.agent.log(run_id, f"rescheduled missing workload on {self.apply_deployment(run_id, work)}")
        elif work == run_dir:
            slot = self.take_pending(run_id, self.deployment_name(run_id, work.name), work)
            if slot:
                self.agent.log(run_id, f'pending training moved to H800 pool slot {slot}')
        return False

    def worker_name(self, run_id: str) -> str:
        return self.deployment_name(run_id) + "-w"

    def ensure_worker(self, run_id: str, run_dir: Path) -> None:
        self.ensure_resident(run_id, run_dir, RL_TRAINER)

    def ensure_resident(self, run_id: str, work: Path, role: int) -> str | None:
        """Keep one exclusive lease or one dedicated Deployment per role, never both."""
        slot = self.pool.find(run_id, role)
        if slot:
            return slot  # The lease survives preemption, pool resizing and launcher restarts.
        trainer = role == RL_TRAINER
        label = 'training worker' if trainer else 'sglang rollout service'
        name = self.worker_name(run_id) if trainer else self.resident_rollout_name(run_id)
        exists = self.kube('get', 'deployment', name, '--ignore-not-found', '-o', 'name').strip()
        if exists and not self.pool.pods:
            return None
        cards = (tensor_parallel_size(json.loads((work / 'online.json').read_text())['policy_path'])
                 if trainer else self._spec_cards(work))
        if exists:
            slot = self.take_pending(run_id, name, work, role, cards=cards)
        else:
            # A foreground deletion can time out while the old Pod is still terminating.
            if self.pool.pods and self.dedicated_pods(name, run_id):
                return None
            if trainer:
                (work / 'worker.sh').write_text(WORKER_POD_SCRIPT.format(run=work, root=self.root, src=work / 'src'))
            else:
                (work / 'ready.json').unlink(missing_ok=True)
            slot = self.pool.claim(run_id, role, cards, work)
            if not slot:
                script = work / ('worker.sh' if trainer else 'pod.sh')
                probes = WORKER_PROBES if trainer else rollout_probes(work)
                self.kube('apply', '-f', '-', stdin=json.dumps(
                    deployment_manifest(self.template(), name, run_id, script, probes, cards=cards)))
                self.agent.log(run_id, f'created resident {label} {name} ({cards} card(s))')
        if slot:
            self.agent.log(run_id, f'assigned resident {label} to H800 pool slot {slot}')
        return slot

    def restarts(self, name: str) -> int:
        """Container restarts of the deployment's live pod (kubelet's liveness/crash restarts)."""
        pods = json.loads(self.kube("get", "pods", "-l", f"gpu-be-label={name}", "-o", "json"))["items"]
        return max((status.get("restartCount", 0) for pod in pods if not pod["metadata"].get("deletionTimestamp")
                    for status in pod["status"].get("containerStatuses", [])), default=0)

    def restart_online_pod(self, run_id: str, work: Path, name: str, what: str,
                           role: int | None = None) -> None:
        """Replace a failed online-RL pod; logs stay on CFS and there is deliberately no retry cap."""
        failure = work / "FAILED"
        message = failure.read_text(errors="replace").strip() if failure.exists() else ""
        reason = message.splitlines()[-1][-500:] if message else "no failure detail"
        self.agent.log(run_id, f"{what} failed ({reason}); replacing its pod")
        slot = self.pool.find(run_id, role) if role is not None else None
        if slot:
            self.pool.restart(slot)
        failure.unlink(missing_ok=True)  # The old pod scripts also gate on this marker.
        (work / "ready.json").unlink(missing_ok=True)
        if not slot:
            self.kube("delete", "pods", "-l", f"gpu-be-label={name}", "--ignore-not-found", "--wait=false")

    def trained_resident(self, run_id: str, run_dir: Path, work: Path) -> bool:
        """Like ``trained`` for the resident worker, which stays up for the next round."""
        self.relay(run_id, work)
        if (work / "COMPLETE").exists():
            return True
        if (work / "FAILED").exists():
            if (work / 'REPLAY_ERROR').is_file():
                self.fail(run_id, run_dir, f"{work.name}: " + (work / 'REPLAY_ERROR').read_text()[:400])
                return False
            self.restart_online_pod(run_id, work, self.worker_name(run_id), f"{work.name} training worker", RL_TRAINER)
            return False
        self.ensure_worker(run_id, run_dir)
        return False

    @staticmethod
    def save_online_state(run_dir: Path, state: dict[str, Any]) -> None:
        """Atomically advance the resume pointer, including on rounds without an update."""
        pending = run_dir / "online.json.tmp"
        pending.write_text(json.dumps(state, indent=2))
        pending.replace(run_dir / "online.json")

    def advance_online(self, run: dict[str, Any], run_dir: Path) -> bool:
        """One step of a per-round state machine kept in online.json, so a restarted launcher resumes.

        True when the step moved the run on and the next one may be ready now; False while it waits.
        """
        run_id, config = run["run_id"], run["config"]
        state_path = run_dir / "online.json"
        state = json.loads(state_path.read_text())
        number = state["round"]
        if number >= config["rounds"]:
            if state["policy_version"] == run["base_model"]:
                self.fail(run_id, run_dir, "no round produced a policy update (all groups had zero reward variance)")
            else:
                self.succeed(run, run_dir, state["policy_version"], state["metrics"],
                             Path(state["policy_path"]), state["checkpoint_uri"])
            return False
        work = run_dir / f"round-{number}"
        work.mkdir(parents=True, exist_ok=True)
        if not (work / "spec.json").exists():
            # If only one slot is free, give it to sampling: training needs its results first.
            ready = self.rollout_service_ready(run, state, work)
            if state.get('resident') and number == 0 and not (run_dir / 'DONE').exists():
                self.ensure_worker(run_id, run_dir)
            if not ready:
                return False  # Queued and running rollouts wait for the replacement pod.
            if not (work / "REQUESTED").exists():
                # A resident service may still need the previous full checkpoint on restart until
                # it acknowledges the swap. Only prune once both online.json and serving have moved.
                if number > 1 and state.get("checkpoint_uri"):
                    self.agent.prune_checkpoints(run, state["policy_version"], online_uri=state["checkpoint_uri"])
                backend = self.rollout_backend(work)
                self.agent.log(run_id, f"round {number}: {run['algorithm']} sampling with {state['policy_version']}")
                self.agent.request_rollouts(run, number, state["policy_version"])
                # A published endpoint can change while the launcher waits or restarts.
                pending = work / "REQUESTED.tmp"
                pending.write_text(json.dumps({"version": state["policy_version"], "backend": backend}))
                pending.replace(work / "REQUESTED")
                return False
            rollouts = self.agent.finished_rollouts(run, number)
            if rollouts is None:
                return False
            requested = (work / "REQUESTED").read_text()
            # Previous launchers wrote just the policy version, with no known serving backend.
            backend = json.loads(requested).get("backend") if requested.startswith("{") else None
            self.stop_rollout_service(run_id, work)
            summary = rollout_metrics(rollouts)
            rows = self.agent.rows(run, number, rollouts, policy_path=state["policy_path"])  # Screenshots land in this round's CFS directory.
            summary.update(sampling_metrics(config, rollouts, rows))
            self.agent.metrics(run_id, number, summary)
            if not rows:
                self.agent.log(run_id, f"round {number}: no group had reward variance; policy unchanged")
                skipped = state["metrics"].get("skipped_rounds", 0) + 1
                state.update(round=number + 1, metrics={**summary, "skipped_rounds": skipped})
                self.save_online_state(run_dir, state)
                return True
            if config.get('rollout_trace_sidecar'):
                from alvarezgui.route_replay import RouteReplayError, attach_traces
                try:
                    attach_traces(run_dir / 'traces', state['policy_version'], rows)
                except RouteReplayError as exc:
                    self.fail(run_id, run_dir, str(exc))
                    return False
            (work / "train.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
            (work / "rollout-summary.json").write_text(json.dumps(summary))
            self.write_pod(work, run_dir, {
                "run": run, "base_model": state["policy_path"], "dataset": str(work / "train.jsonl"),
                "output_dir": str(self.root / "alvarez-checkpoints" / run_id / work.name),
                "step_offset": state["step_offset"], "policy_round": number,
                "sampling_temperature": run["config"].get("temperature"),
                "rollout_backend": backend,
                # The next round's sglang rollout service needs full weights; the last round has none.
                "merge_for_rollout": number + 1 < config["rounds"],
                "cards": tensor_parallel_size(state["policy_path"]),
            })
            if state.get("resident"):
                self.agent.log(run_id, f"round {number}: queued for the resident trainer")
            else:
                self.agent.log(run_id, f"round {number}: created deployment {self.apply_deployment(run_id, work)}")
            return False
        if not (self.trained_resident(run_id, run_dir, work) if state.get("resident")
                else self.trained(run_id, run_dir, work)):
            return False
        output = Path(json.loads((work / "spec.json").read_text())["output_dir"])
        metrics = {**json.loads((work / "rollout-summary.json").read_text()),
                   **json.loads((output / "metrics.json").read_text())}
        uri = output.as_uri()
        version = self.agent.register(run, output, metrics, f"r{number}")
        state.update(round=number + 1, policy_version=version, policy_path=str(output), checkpoint_uri=uri,
                     step_offset=state["step_offset"] + metrics["step_count"], metrics=metrics)
        self.save_online_state(run_dir, state)
        return True

    # --- H800 rollout serving -------------------------------------------------------
    # One Deployment per round serves that round's policy; it shares the run's alvarez-run label, so
    # fail() and cancellation remove it with the training pod.

    def rollout_service_name(self, run_id: str, work: Path) -> str:
        return self.deployment_name(run_id, work.name).replace("alvarez-train-", "alvarez-roll-", 1)

    def rollout_weights_for(self, state: dict[str, Any]) -> tuple[str, str | None]:
        """(weights to serve, merged copy to delete afterwards or None) for the round's policy."""
        merged = rollout_weights(state["policy_path"])
        if Path(merged).is_dir() and sglang_servable(merged):
            return merged, merged
        return state["policy_path"], None

    @staticmethod
    def rollout_backend(work: Path) -> str | None:
        """Only this run's service can supply its sampling backend."""
        for directory in (work, work.parent):  # Per-round fallback first, then the run's resident service.
            path = directory / "serve" / "spec.json"
            if path.is_file():
                return json.loads(path.read_text()).get("backend")
        return None

    @staticmethod
    def _configure_replay(run: dict, work: Path, spec: dict) -> None:
        if run.get('config', {}).get('rollout_trace_sidecar'):
            spec['trace_dir'] = str(work.parent / 'traces')
        if run.get('config', {}).get('route_replay'):
            spec['route_dir'] = str(work.parent / 'routes')
            spec.setdefault('sglang_args', []).append('--enable-return-routed-experts')

    def rollout_service_ready(self, run: dict[str, Any], state: dict[str, Any], work: Path) -> bool:
        """Start, watch and publish this round's H800 policy service; True while it answers."""
        config = run.get('config', {})
        if config.get('route_replay') or config.get('rollout_trace_sidecar'):
            if not sglang_servable(self.rollout_weights_for(state)[0]):
                self.fail(run['run_id'], work.parent, 'route_replay requires a run-scoped SGLang service')
                return False
        if state.get("resident"):
            weights, _ = self.rollout_weights_for(state)
            if sglang_servable(weights):
                return self.resident_rollout_ready(run, state, work)
            # ponytail: e.g. a LoRA round whose merge failed; that round falls back to a per-round HF pod.
            self.stop_resident_rollout(run["run_id"], work.parent)
        run_id, serve = run["run_id"], work / "serve"
        name = self.rollout_service_name(run_id, work)
        if not (serve / "spec.json").exists():
            serve.mkdir(parents=True, exist_ok=True)
            token = serve / "token"
            token.touch(mode=0o600)
            token.write_text(secrets.token_urlsafe(32))
            merged = rollout_weights(state["policy_path"])
            weights = merged if Path(merged).is_dir() else state["policy_path"]
            backend = "sglang" if sglang_servable(weights) else "hf"
            script = SGLANG_POD_SCRIPT if backend == "sglang" else SERVE_POD_SCRIPT
            if backend == "hf":
                weights = state["policy_path"]
            (serve / "pod.sh").write_text(script.format(work=serve, root=self.root, src=run_dir_src(work)))
            spec = {"run_id": run_id, "backend": backend, "models": {state["policy_version"]: weights},
                    "sglang_memory": SGLANG_MEMORY}
            if weights == merged:
                spec["merged_copy"] = merged  # The only path stop_rollout_service may delete.
            try:
                cards = tensor_parallel_size(weights)
            except ValueError as exc:
                self.fail(run_id, work.parent, f"H800 rollout service: cannot size pod: {exc}")
                return False
            if cards != 1:
                spec["cards"] = cards
                if backend == "sglang":
                    spec["sglang_args"] = ["--tp-size", str(cards)]
            self._configure_replay(run, work, spec)
            (serve / "spec.json").write_text(json.dumps(spec, indent=2))
            self.apply_rollout_service(run_id, name, serve)
            self.agent.log(run_id, f"{work.name}: created {backend} rollout service {name} for {state['policy_version']}")
            return False
        if (serve / "FAILED").exists():
            self.cp.call("PUT", f"/internal/v1/training/runs/{run_id}/model-endpoint",
                         {"endpoint": None, "token": None})
            self.restart_online_pod(run_id, serve, name, f"{work.name} rollout service")
            return False
        if not self.kube("get", "deployment", name, "--ignore-not-found", "-o", "name").strip():
            self.agent.log(run_id, f"{work.name}: recreated missing rollout service {name}")
            self.apply_rollout_service(run_id, name, serve)
        token = (serve / "token").read_text().strip()
        endpoint = self.serving_endpoint(f"gpu-be-label={name}", serve)
        target = endpoint if endpoint is not None and self.healthy(endpoint, token) else None
        # ponytail: published every tick (15 s); compare with the stored value if this gets noisy.
        self.cp.call("PUT", f"/internal/v1/training/runs/{run_id}/model-endpoint",
                     {"endpoint": target, "token": token if target else None})
        return target is not None

    # --- resident rollout service ---------------------------------------------------------
    # One sglang Deployment per run under <run>/serve; each round's policy is swapped in through next.json.

    def resident_rollout_name(self, run_id: str) -> str:
        return self.deployment_name(run_id).replace("alvarez-train-", "alvarez-roll-", 1)

    def resident_rollout_ready(self, run: dict[str, Any], state: dict[str, Any], work: Path) -> bool:
        run_id, run_dir = run["run_id"], work.parent
        serve, name = run_dir / "serve", self.resident_rollout_name(run_id)
        weights, merged = self.rollout_weights_for(state)
        wanted = {"version": state["policy_version"], "path": weights}
        if not (serve / "spec.json").exists():
            serve.mkdir(parents=True, exist_ok=True)
            token = serve / "token"
            token.touch(mode=0o600)
            token.write_text(secrets.token_urlsafe(32))
            (serve / "pod.sh").write_text(SGLANG_POD_SCRIPT.format(work=serve, root=self.root, src=run_dir / "src"))
            (serve / "next.json").write_text(json.dumps(wanted))
            # Sized once from the base policy: every round of a run serves weights of the same shape.
            try:
                cards = tensor_parallel_size(weights)
            except ValueError as exc:
                self.fail(run_id, run_dir, f"H800 rollout service: cannot size pod: {exc}")
                return False
            spec = {"run_id": run_id, "backend": "sglang", "resident": True,
                    "models": {wanted["version"]: weights}, "sglang_memory": SGLANG_MEMORY}
            if cards != 1:
                spec["cards"] = cards
                spec["sglang_args"] = ["--tp-size", str(cards)]
            self._configure_replay(run, work, spec)
            (serve / "spec.json").write_text(json.dumps(spec, indent=2))
            self.ensure_resident(run_id, serve, RL_ROLLOUT)
            return False
        if (serve / "FAILED").exists():
            self.cp.call("PUT", f"/internal/v1/training/runs/{run_id}/model-endpoint",
                         {"endpoint": None, "token": None})
            self.restart_online_pod(run_id, serve, name, f"{work.name} resident rollout service", RL_ROLLOUT)
            return False
        slot = self.ensure_resident(run_id, serve, RL_ROLLOUT)
        if not (serve / "next.json").exists() or json.loads((serve / "next.json").read_text()) != wanted:
            pending = serve / "next.json.tmp"
            pending.write_text(json.dumps(wanted))
            pending.replace(serve / "next.json")
            self.agent.log(run_id, f"{work.name}: swapping the resident rollout service to {wanted['version']}")
        copies = self.merged_copies(run_dir)
        if merged and merged not in copies:
            (serve / "merged-copies.json").write_text(json.dumps(copies + [merged]))
        current = json.loads((serve / "current.json").read_text()) if (serve / "current.json").exists() else None
        if current == wanted:
            # A restarted container reloads current.json's path, so only copies it has swapped off may go.
            self.delete_merged_copies(run_dir, keep=current["path"])
        token = (serve / "token").read_text().strip()
        endpoint = (self.pool.endpoint(slot, serve, restart_limit=None) if slot else
                    self.serving_endpoint(f"gpu-be-label={name}", serve))
        # Publish only once it serves this round's policy: rollouts must never sample the previous one.
        target = (endpoint if current == wanted and endpoint is not None and self.healthy(endpoint, token)
                  else None)
        self.cp.call("PUT", f"/internal/v1/training/runs/{run_id}/model-endpoint",
                     {"endpoint": target, "token": token if target else None})
        return target is not None

    @staticmethod
    def merged_copies(run_dir: Path) -> list[str]:
        path = run_dir / "serve" / "merged-copies.json"
        return json.loads(path.read_text()) if path.exists() else []

    def delete_merged_copies(self, run_dir: Path, keep: str | None = None) -> None:
        """Delete merged copies the resident service made for earlier rounds (only ever these recorded paths)."""
        copies = self.merged_copies(run_dir)
        for path in copies:
            if path != keep:
                shutil.rmtree(path, ignore_errors=True)
        if copies:
            (run_dir / "serve" / "merged-copies.json").write_text(json.dumps([path for path in copies if path == keep]))

    def stop_resident_rollout(self, run_id: str, run_dir: Path) -> None:
        """Remove the run's resident rollout service (fallback rounds start fresh from round state)."""
        serve = run_dir / "serve"
        if not (serve / "spec.json").exists():
            return
        self.pool.release(run_id, RL_ROLLOUT)
        self.kube("delete", "deployment", self.resident_rollout_name(run_id), "--ignore-not-found", "--wait=false")
        for name in ("spec.json", "next.json", "current.json", "ready.json", "token"):
            (serve / name).unlink(missing_ok=True)

    @staticmethod
    def _spec_cards(work: Path) -> int:
        """Cards the pod's spec.json asks for; 1 for specs written before multi-card serving."""
        spec = work / "spec.json"
        return json.loads(spec.read_text()).get("cards", 1) if spec.exists() else 1

    def apply_rollout_service(self, run_id: str, name: str, serve: Path) -> None:
        self.kube("apply", "-f", "-", stdin=json.dumps(deployment_manifest(
            self.template(), name, run_id, serve / "pod.sh", rollout_probes(serve), cards=self._spec_cards(serve))))

    def stop_rollout_service(self, run_id: str, work: Path) -> None:
        name = self.rollout_service_name(run_id, work)
        self.cp.call("PUT", f"/internal/v1/training/runs/{run_id}/model-endpoint", {"endpoint": None, "token": None})
        if not (work / "serve" / "spec.json").exists():
            return  # The run's resident service: it stays up, withdrawn, until the next round's swap.
        self.kube("delete", "deployment", name, "--ignore-not-found", "--wait=false")
        (work / "serve" / "token").unlink(missing_ok=True)
        # The merged copy (3 GB) only fed this round's sglang rollouts; the adapter stays the checkpoint.
        # Never match served paths by name: a registered base model can itself be called "*-merged".
        merged = json.loads((work / "serve" / "spec.json").read_text()).get("merged_copy")
        if merged:
            shutil.rmtree(merged, ignore_errors=True)

    def relay(self, run_id: str, work: Path) -> None:
        offsets_path = work / "relay-offsets.json"
        offsets = json.loads(offsets_path.read_text()) if offsets_path.exists() else {}
        metrics_path, log_path = work / "metrics.jsonl", work / "run.log"
        if metrics_path.exists():
            data, offset = _read_complete_lines(metrics_path, offsets.get("metrics", 0))
            points = [point for line in data for point in json.loads(line)]
            for start in range(0, len(points), 1000):
                self.cp.call("POST", f"/internal/v1/training/runs/{run_id}/metrics", {"points": points[start:start + 1000]})
            offsets["metrics"] = offset
        if log_path.exists():
            data, offset = _read_complete_lines(log_path, offsets.get("log", 0))
            # Old and current training snapshots both emit this event before optimizer step 1.
            # Metric upserts by round make replaying this chunk after a restart idempotent.
            if match := re.fullmatch(r'round-([0-9]+)', work.name):
                k3 = _round_k3(data)
                if k3 is not None:
                    self.cp.call('POST', f'/internal/v1/training/runs/{run_id}/metrics', {
                        'points': [dict(name='rollout/k3', step=int(match[1]), value=k3)]})
            lines = [line[:2000] for line in data if line.strip() and "Kwargs passed to `processor" not in line]
            for start in range(0, len(lines), 500):
                self.cp.call("POST", f"/internal/v1/training/runs/{run_id}/logs", {"lines": lines[start:start + 500]})
            offsets["log"] = offset
        offsets_path.write_text(json.dumps(offsets))

    def succeed(self, run: dict[str, Any], run_dir: Path, version: str, metrics: dict[str, Any],
                output: Path, uri: str) -> None:
        run_id = run["run_id"]
        if 'external_deployment' not in run:
            self.delete_deployment(run_id)  # Resident pods outlive the last round; free their GPUs first.
        self.agent.publish(run, version)
        self.agent.finish(run_id, True, {**metrics, "model_version": version, "accelerator": "h800",
                                         "cfs_checkpoint": str(output)}, uri)
        (run_dir / "DONE").write_text("succeeded\n")
        # Resume state only matters for an unfinished run; it can be as large as the model.
        shutil.rmtree(run_dir / "resume", ignore_errors=True)
        self.agent.log(run_id, "finished on H800; deployment cleanup delegated to owner" if 'external_deployment' in run
                       else "finished on H800; deployment deleted")

    def fail(self, run_id: str, run_dir: Path, message: str, *, external: bool = False) -> None:
        if not external:
            self.delete_deployment(run_id)
        self.agent.log(run_id, message)
        # Keep the exception type and message at the end of long tracebacks.
        error = message if len(message) <= 500 else message[:80] + '…' + message.rstrip()[-419:]
        self.agent.finish(run_id, False, {"error": error, "accelerator": "h800"}, None)
        (run_dir / "DONE").write_text("failed\n")

    # --- resident H800 deployments ----------------------------------------------------
    # Only unowned (public) deployments and RSI student deployments live here.

    def deployment_dirs(self) -> dict[str, Path]:
        if not self.deployment_root.is_dir():
            return {}
        return {unquote(path.name): path for path in self.deployment_root.iterdir() if path.is_dir()}

    @staticmethod
    def deployment_pod_name(version: str) -> str:
        return "alvarez-serve-" + hashlib.sha256(version.encode()).hexdigest()[:12]

    def deployment_work(self, version: str) -> Path:
        return self.deployment_root / quote(version, safe="")

    def deployment_pool_work(self, owner: str) -> Path:
        # Use the running workers' inference layout. No root spec.json: this is NOT an evaluation.
        if not re.fullmatch(r'eval_(?:manual|rsi_[0-9a-f]{16})_[0-9a-f]{16}', owner):
            raise ValueError('invalid deployment lease')
        return self.serving_root / owner / 'models' / '0'

    def deployment_rsi_owner(self, work: Path) -> str | None:
        owner_file = work / 'rsi-owner'
        if owner_file.is_file():
            return owner_file.read_text()
        # Only legacy students encode service ownership in the lease itself.
        marker = work / 'pool-owner'
        if marker.is_file():
            lease = marker.read_text()
            self.deployment_pool_work(lease)  # validate before recovering ownership
            if lease.startswith('eval_rsi_'):
                owner = lease.removeprefix('eval_').rsplit('_', 1)[0]
                owner_file.write_text(owner)
                return owner
        return None

    def deployment_pool_owner(self, work: Path, rsi_owner: str | None) -> str:
        marker = work / 'pool-owner'
        if marker.is_file():
            return marker.read_text()
        # A unique directory per request fences stale leases on withdrawal/resume.
        prefix = 'manual' if rsi_owner is None else rsi_owner
        owner = f'eval_{prefix}_{secrets.token_hex(8)}'
        link = self.deployment_pool_work(owner)
        link.parent.mkdir(parents=True)
        link.symlink_to(work.resolve(), target_is_directory=True)
        marker.write_text(owner)
        return owner

    def release_deployment_pool(self, work: Path) -> None:
        marker = work / 'pool-owner'
        if not marker.is_file():
            return
        owner = marker.read_text()
        link = self.deployment_pool_work(owner)
        self.pool.release(owner, 0)
        if link.is_symlink() and link.resolve() == work.resolve():
            link.unlink()
            link.parent.rmdir()
            link.parents[1].rmdir()

    def start_deployment(self, version: str, rsi_owner: str | None = None) -> None:
        work = self.deployment_work(version)
        work.mkdir(parents=True)
        try:
            if rsi_owner is not None:
                (work / 'rsi-owner').write_text(rsi_owner)
            self.snapshot_source(work)  # The pod reads this code over CFS, like a run's pod does.
            path = self.serving_model(version)
            entry = {"path": str(path), "backend": "sglang" if sglang_servable(path) else "hf"}
            if sglang_mergeable(path):
                entry = {"path": str(path), "backend": "sglang", "merged_copy": str(work / "merged")}
            token = work / "token"
            token.touch(mode=0o600)
            token.write_text(secrets.token_urlsafe(32))
            script = SGLANG_POD_SCRIPT if entry["backend"] == "sglang" else SERVE_POD_SCRIPT
            (work / "pod.sh").write_text(script.format(work=work, root=self.root, src=work / "src"))
            spec = {"models": {version: entry}, "sglang_memory": SGLANG_MEMORY}
            if rsi_owner is None:
                spec["public_deployment"] = True
            # Sized like an evaluation pod: the cards this model's weights need leave room for KV cache.
            cards = tensor_parallel_size(entry["path"])
            if cards != 1:
                spec["cards"] = cards
                if entry["backend"] == "sglang":
                    spec["sglang_args"] = ["--tp-size", str(cards)]
            (work / "spec.json").write_text(json.dumps(spec, indent=2))
            owner = self.deployment_pool_owner(work, rsi_owner)
            if self.pool.claim(owner, 0, cards, self.deployment_pool_work(owner)):
                return
            self.apply_deployment_pod(version, work, cards)
        except Exception as exc:
            log.exception("deployment %s: staging failed", version)
            (work / "FAILED").write_text(f"H800 model staging failed: {exc}\n")
            return
        log.info("deployment %s: %s pod created", version, entry["backend"])

    def apply_deployment_pod(self, version: str, work: Path, cards: int = 1) -> None:
        name = self.deployment_pod_name(version)
        (work / "ready.json").unlink(missing_ok=True)  # The new pod announces its own port.
        # The pod name doubles as the run label: a version string is not a valid label value.
        self.kube("apply", "-f", "-", stdin=json.dumps(deployment_manifest(
            self.template(), name, name, work / "pod.sh", rollout_probes(work), cards=cards)))

    def report_deployment(self, row: dict, endpoint: str | None, error: str | None = None) -> None:
        version = row['model_version']
        token = self.deployment_work(version) / "token"
        self._ignore_missing("PUT", f"/internal/v1/deployments/{quote(version, safe='')}/endpoint", {
            "endpoint": endpoint, "error": error, "rsi_owner": row.get('rsi_owner'),
            "token": (token.read_text().strip() if endpoint is not None and token.exists() else None)})
        log.info("deployment %s: %s", version, endpoint or ("failed: " + (error or "")[:200]))

    def advance_deployment(self, row: dict[str, Any], work: Path) -> None:
        version, name = row["model_version"], self.deployment_pod_name(row["model_version"])
        if (work / "FAILED").exists():
            self.release_deployment_pool(work)
            # Report once and keep the pod gone; asking again from the console starts a fresh one.
            if not row["error"]:
                self.report_deployment(row, None, (work / "FAILED").read_text()[-1500:])
                self.kube("delete", "deployment", name, "--ignore-not-found", "--wait=false")
            return
        if not (work / "spec.json").exists():
            return  # Staging was interrupted: the next tick starts it again.
        # Manual deployments staged by older launchers may still be waiting for a node.
        owner = self.deployment_pool_owner(work, row.get('rsi_owner'))
        slot = self.pool.find(owner, 0)
        if not slot and not row['endpoint']:
            slot = self.take_pending(name, name, work, 0, pool_owner=owner)
        if slot:
            try:
                endpoint = self.pool.endpoint(slot, work, MAX_CONTAINER_RESTARTS)
            except RuntimeError as exc:
                (work / 'FAILED').write_text(str(exc))
                return
        elif not self.kube("get", "deployment", name, "--ignore-not-found", "-o", "name").strip():
            if self.dedicated_pods(name, name):
                return  # Wait until a terminating replica can no longer write to this directory.
            cards = self._spec_cards(work)
            if not self.pool.claim(owner, 0, cards, self.deployment_pool_work(owner)):
                self.apply_deployment_pod(version, work, cards)
            endpoint = None
        else:
            if self.restarts(name) > MAX_CONTAINER_RESTARTS:
                (work / "FAILED").write_text(
                    f"H800 model service restarted more than {MAX_CONTAINER_RESTARTS} times; see {work}/run.log\n")
                return
            endpoint = self.serving_endpoint(f"gpu-be-label={name}", work)
        token = (work / "token").read_text().strip()
        target = endpoint if endpoint is not None and self.healthy(endpoint, token) else None
        # A pending pod says nothing: the console shows 部署中 while requested. Only changes are sent.
        if target != row["endpoint"]:
            self.report_deployment(row, target)

    def stop_deployment(self, version: str, work: Path) -> None:
        self.release_deployment_pool(work)
        self.kube("delete", "deployment", self.deployment_pod_name(version), "--ignore-not-found", "--wait=false")
        shutil.rmtree(work, ignore_errors=True)  # Including a merged adapter copy it made.
        log.info("deployment %s: withdrawn; pod deleted", version)

    def tick_deployments(self) -> None:
        rows = {row["model_version"]: row for row in self.cp.call("GET", "/internal/v1/deployments/h800")}
        for version, work in self.deployment_dirs().items():
            try:
                if version not in rows:
                    self.stop_deployment(version, work)
                    continue
                requested = work / 'requested.json'
                owner = self.deployment_rsi_owner(work)
                if (owner != rows[version].get('rsi_owner') or not requested.exists()
                        or rows[version]['requested_epoch'] != json.loads(requested.read_text())):
                    self.stop_deployment(version, work)  # Never adopt a previous owner's endpoint.
                    continue
                self.advance_deployment(rows[version], work)
            except Exception:
                log.exception("deployment %s: step failed; retrying next tick", version)
        for version, row in rows.items():
            work = self.deployment_work(version)
            if not work.exists():
                self.start_deployment(version, row.get("rsi_owner"))
                if work.is_dir():
                    (work / "requested.json").write_text(json.dumps(row["requested_epoch"]))

    # --- LoRA merges ------------------------------------------------------------------
    # The console's 合并完整权重 writes alvarez-merges/<target>/request.json. The merge runs as a Docker
    # container on this host: a merging pod would need a card (the Be namespace's webhook rejects CPU
    # pods), so it queued behind whatever evaluation held the H800s. The launcher registers the result
    # once the container writes COMPLETE.

    def tick_merges(self) -> None:
        root = self.root / "alvarez-merges"
        for request in sorted(root.glob("*/request.json")) if root.is_dir() else []:
            if not (request.parent / "DONE").exists():
                try:
                    self.advance_merge(request.parent)
                except Exception:
                    log.exception("merge %s: step failed; retrying next tick", request.parent.name)

    def tick_auto_evaluations(self) -> None:
        """Submit a run's auto-evaluation once the model merged at the end of training is registered."""
        for pending in sorted(self.runs_root.glob("*/auto-eval.json")):
            payload = json.loads(pending.read_text())
            try:
                result = self.cp.call("POST", "/api/v1/evaluations", payload["body"],
                                      {"Idempotency-Key": payload["idempotency_key"]})
            except HTTPError as exc:
                if exc.code == 404:  # the merged version is not registered yet; try again next tick
                    continue
                log.warning("auto-evaluation %s: %s", pending, exc)
                continue
            pending.unlink()
            log.info("auto-evaluation of %s queued: %s", payload["body"]["model_versions"], result.get("eval_id"))

    def advance_merge(self, work: Path) -> None:
        request = json.loads((work / "request.json").read_text())
        name = "alvarez-merge-" + hashlib.sha256(work.name.encode()).hexdigest()[:12]
        if (work / "COMPLETE").exists() or (work / "FAILED").exists():
            self.docker("rm", "-f", name)  # --rm usually took it already; either way it is done.
            if (work / "FAILED").exists():
                (work / "DONE").write_text("failed\n")
                log.warning("merge %s failed: %s", work.name, (work / "FAILED").read_text()[-500:])
                return
            output = Path(json.loads((work / "spec.json").read_text())["merge"]["output"])
            try:
                self.cp.call("POST", "/internal/v1/model-versions", {
                    "version": request["target"], "base_model": request["version"],
                    "checkpoint_uri": output.as_uri(), "metrics": request["metrics"]})
            except HTTPError as exc:
                if exc.code != 409:  # 409: registered by an earlier tick that died before DONE.
                    raise
            (work / "DONE").write_text("registered\n")
            log.info("merge %s: registered %s", work.name, output)
            return
        if not (work / "spec.json").exists():
            try:
                source = self.serving_model(request["version"])
            except Exception as exc:
                (work / "FAILED").write_text(f"staging {request['version']} failed: {exc}\n")
                return
            self.snapshot_source(work)
            self.write_pod(work, work, {"merge": {
                "source": str(source), "output": str(self.root / "alvarez-checkpoints" / "merged" / work.name)}})
        if not self.merge_running(name):
            self.docker("run", "-d", "--rm", "--name", name, "--shm-size", "2g",
                        "-v", f"{self.root}:{self.root}", "-v", "/home:/home",
                        "-e", f"PYTHONPATH={work / 'src'}:{self.root / 'alvarez-runtime' / 'kernels'}",
                        "-e", "OMP_NUM_THREADS=48", "-e", "MKL_NUM_THREADS=48", "-e", "PYTHONUNBUFFERED=1",
                        "-e", "HF_HUB_OFFLINE=1", "-e", "TRANSFORMERS_OFFLINE=1",
                        "-e", f"HF_HOME={self.root / 'alvarez-runtime' / 'cache' / 'huggingface'}",
                        "-e", f"TORCH_HOME={self.root / 'alvarez-runtime' / 'cache' / 'torch'}",
                        "-e", f"TMPDIR={work / 'tmp'}",
                        H800_IMAGE, "/opt/sglang/bin/python3", "-m", "alvarezgui.h800_launcher", "pod", str(work))
            log.info("merge %s: started local container %s", work.name, name)

    def merge_running(self, name: str) -> bool:
        """A container that exited without COMPLETE/FAILED (OOM, docker restart) is run again next tick."""
        return self.docker("inspect", "-f", "{{.State.Running}}", name).stdout.strip() == "true"

    @staticmethod
    def docker(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=600)

    # --- H800 evaluation serving ------------------------------------------------------
    # Deployments are labelled alvarez-run=<eval_id>, so delete_deployment() serves both kinds.

    def serving_dirs(self) -> list[Path]:
        if not self.serving_root.is_dir():
            return []
        return sorted(path for path in self.serving_root.iterdir()
                      if (path / "spec.json").is_file() and not (path / "DONE").exists())

    def tick_evaluations(self) -> None:
        active = {row["eval_id"]: row for row in self.cp.call("GET", "/internal/v1/evaluations/h800")}
        # Stopped before this tick: `active` was read before a stop below, so a just-failed one still shows.
        finished = {eval_id for eval_id in active if (self.serving_root / eval_id / "DONE").exists()}
        for work in self.serving_dirs():
            try:
                if work.name in active:
                    self.advance_serving(active[work.name], work)
                else:
                    self.stop_serving(work.name, work, "no trial left")
            except Exception:
                log.exception("evaluation %s: serving step failed; retrying next tick", work.name)
        for eval_id, evaluation in active.items():
            work = self.serving_root / eval_id
            if work.is_dir() and not (work / "spec.json").exists() and not (work / "DONE").exists():
                shutil.rmtree(work)  # The launcher stopped while staging; start over.
            if eval_id in finished:
                # Finished, then given new trials (retried infrastructure errors): keep the old logs, serve again.
                work.rename(work.with_name(f"{eval_id}.done-{int(time.time())}"))
            # One pod (one H800) per model, with no concurrency cap: pods that do not fit stay Pending
            # until the scheduler places them, and each model's trials start once its own pod is up.
            if not work.exists():
                self.start_serving(evaluation)

    @staticmethod
    def model_dirs(work: Path) -> list[Path]:
        """An evaluation's per-model serving directories (empty when every model is served elsewhere)."""
        models = work / "models"
        return sorted(path for path in models.iterdir() if (path / "spec.json").is_file()) if models.is_dir() else []

    @staticmethod
    def per_model(work: Path) -> bool:
        """Staged one pod per model; a legacy single-pod evaluation's spec has no ``pods`` key."""
        spec = work / "spec.json"
        return spec.exists() and json.loads(spec.read_text()).get("pods") == "per-model"

    @staticmethod
    def model_pod_name(eval_id: str, index: int) -> str:
        return f"alvarez-eval-{eval_id.removeprefix('eval_')[:12]}-m{index}"

    def apply_model_pod(self, eval_id: str, model_work: Path) -> str:
        spec = json.loads((model_work / "spec.json").read_text())
        name = self.model_pod_name(eval_id, spec["index"])
        (model_work / "ready.json").unlink(missing_ok=True)  # The new pod announces its own port.
        slot = self.pool.claim(eval_id, spec['index'], spec.get('cards', 1), model_work)
        if slot:
            return slot
        self.kube("apply", "-f", "-", stdin=json.dumps(deployment_manifest(
            self.template(), name, eval_id, model_work / "pod.sh", rollout_probes(model_work),
            cards=spec.get("cards", 1))))
        return name

    def apply_serving(self, eval_id: str, work: Path) -> str:
        """Legacy single-pod evaluations (staged before one pod per model)."""
        name = f"alvarez-eval-{eval_id.removeprefix('eval_')[:12]}"
        models = len(json.loads((work / "spec.json").read_text())["models"]) if (work / "spec.json").exists() else 1
        self.kube("apply", "-f", "-", stdin=json.dumps(deployment_manifest(
            self.template(), name, eval_id, work / "pod.sh", rollout_probes(work, models),
            cards=self._spec_cards(work))))
        return name

    def _evaluation_protocol(self, evaluation: dict[str, Any], path: Path) -> dict[str, str]:
        """A bare base in a paired evaluation uses the trained arm's wire format, not action-v1.

        Consider all requested arms, even if only the base is left on an infrastructure retry.
        Never reinterpret a trained model's own memory profile.
        """
        forced = evaluation.get('output_format')
        policy = path / 'policy_config.json'
        if policy.is_file() and json.loads(policy.read_text()).get('output_format'):
            return {'output_format': forced} if forced else {}
        protocols = set()
        if len(evaluation['model_versions']) > 1:
            for peer in evaluation['model_versions']:
                config = self.serving_model(peer) / 'policy_config.json'
                if config.is_file():
                    metadata = json.loads(config.read_text())
                    if metadata.get('output_format'):
                        protocols.add((metadata['output_format'], metadata.get('memory_profile')))
        if len(protocols) > 1:
            raise ValueError('ambiguous base evaluation: trained models have different output protocols')
        fmt, profile = next(iter(protocols), (forced, None))
        if forced and forced != fmt:
            raise ValueError('requested evaluation format differs from trained model')
        from alvarezgui import native_tools as nt
        if fmt in ('desktop-thought-memory-action-v2', *nt.VISUAL) and not protocols:
            profile = 'structured-v4-patch'
        result = {'output_format': fmt} if fmt else {}
        if profile:
            result['base_memory_profile'] = profile
        return result

    def stage_eval_model(self, evaluation: dict[str, Any], work: Path, index: int, version: str) -> Path:
        eval_id = evaluation["eval_id"]
        path = self.serving_model(version)
        if (path / "adapter_config.json").is_file():
            raise ValueError(f"evaluation requires full weights; merge LoRA adapter {version} first")
        entry = {"path": str(path), "backend": "sglang" if sglang_servable(path) else "hf"}
        model_work = work / "models" / str(index)
        model_work.mkdir(parents=True, exist_ok=True)
        token = model_work / "token"
        token.touch(mode=0o600)
        token.write_text(secrets.token_urlsafe(32))
        script = SGLANG_POD_SCRIPT if entry["backend"] == "sglang" else SERVE_POD_SCRIPT
        (model_work / "pod.sh").write_text(script.format(work=model_work, root=self.root, src=work / "src"))
        # Weights larger than one card's reservation are split across cards; the pod then asks
        # for that many. sglang shards the model with --tp-size, HF with its own device_map="auto".
        cards = tensor_parallel_size(entry["path"])
        spec = {"eval_id": eval_id, "index": index, "model_version": version, "models": {version: entry},
                "sglang_memory": 0.8,  # The pod's cards are this model's alone.
                **self._evaluation_protocol(evaluation, path),
                # Greedy reruns agree 97.9% by default, 100% with this at 11.4 req/s vs 13.9 (sglang-eval-parity-20261124).
                "sglang_args": ["--enable-deterministic-inference"]}
        if cards != 1:
            spec["cards"] = cards
            if entry["backend"] == "sglang":
                spec["sglang_args"] = [*spec["sglang_args"], "--tp-size", str(cards)]
        # Only spec.json makes a slot visible to the reconciler. A crash before the
        # rename leaves an unclaimed directory that can be staged again.
        pending = model_work / "spec.json.tmp"
        pending.write_text(json.dumps(spec, indent=2))
        pending.replace(model_work / "spec.json")
        return model_work

    def start_serving(self, evaluation: dict[str, Any]) -> None:
        """One pod per model: each has its own directory, token and endpoint, and fails or restarts alone.

        Evaluate registered full weights only, using sglang when supported and HF otherwise.
        """
        eval_id = evaluation["eval_id"]
        work = self.serving_root / eval_id
        work.mkdir(parents=True)
        # Every active model gets its own serving slot, even if the same weights are online.
        wanted = set(evaluation.get("active_versions") or evaluation["model_versions"])
        versions = [version for version in evaluation["model_versions"] if version in wanted]
        try:
            self.snapshot_source(work)
            for index, version in enumerate(versions):
                self.stage_eval_model(evaluation, work, index, version)
            # Commit the complete set before dispatch: a crash during staging must not leave
            # a worker executing from a directory the next tick will remove and rebuild.
            (work / "spec.json").write_text(json.dumps(
                {"eval_id": eval_id, "pods": "per-model", "models": evaluation["model_versions"]}, indent=2))
            for model_work in self.model_dirs(work):
                self.apply_model_pod(eval_id, model_work)
        except Exception as exc:
            log.exception("evaluation %s: staging failed", eval_id)
            self.serving_failed(eval_id, work, f"H800 model staging failed: {exc}")
            return
        log.info("evaluation %s: created %d model pods for %s", eval_id, len(versions), versions)

    def serving_model(self, version: str) -> Path:
        """CFS path of a registered model."""
        uri = self.cp.call("GET", f"/internal/v1/model-versions/{quote(version, safe='')}")["checkpoint_uri"]
        original = cfs_checkpoint(uri, self.root)
        if original is not None and original.is_dir():
            return original
        return self.stage_model(_uri_path(uri, version))

    def move_pending_lease(self, slot: str, owner: str, work: Path, index: int | None = None) -> str | None:
        """Move pooled SFT or an unpublished eval model while its replacement is pending."""
        pod = self.pool.pods.get(slot)  # reconcile excludes terminating or overlapping replicas
        if not pod or pod['status'].get('phase') != 'Pending':
            return slot
        if index is None and (pod['spec'].get('nodeName') or pod['status'].get('containerStatuses')):
            return slot  # SFT already has an allocation; let the replacement load its checkpoint.
        cards = self._spec_cards(work)
        if not any(self.pool.available(owner, index, cards)):
            return slot
        # The scheduler may bind the replacement after our snapshot. Its worker takes
        # this same lock before reading any lease and holds it until child cleanup.
        directory = self.pool.directory / slot
        with (directory / 'worker.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return slot
            if self.pool.find(owner, index) != slot or any(
                    (work / marker).exists() for marker in ('COMPLETE', 'FAILED', 'DONE')):
                return slot
            if index is not None:
                (work / 'ready.json').unlink(missing_ok=True)  # stale port from a previous Pod
            self.pool.release(owner, index)
            # As with a launcher restart between release and claim, a lost target
            # falls back to normal scheduling on the next tick, never two owners.
            target = self.pool.claim(owner, index, cards, work)
            log.info('%s index=%s: moved from pending %s to %s',
                     owner, index, slot, target or 'next scheduling tick')
            return target

    def advance_serving(self, evaluation: dict[str, Any], work: Path) -> None:
        if not self.per_model(work):
            return self.advance_single_pod(evaluation, work)
        eval_id = evaluation["eval_id"]
        published = evaluation.get("model_endpoints") or {}
        active_versions = set(evaluation.get("active_versions") or evaluation["model_versions"])
        staged = {}
        for model_work in self.model_dirs(work):
            spec = json.loads((model_work / "spec.json").read_text())
            version, name = spec["model_version"], self.model_pod_name(eval_id, spec["index"])
            staged[version] = spec["index"]
            if version not in active_versions:
                # A model can finish while other models still run. Release only the pod this evaluation started;
                # a later infrastructure retry makes the version active again and recreates it below.
                if published.get(version):
                    self._ignore_missing("PUT", f"/internal/v1/evaluations/{eval_id}/version-endpoint",
                                         {"model_version": version, "endpoint": None, "token": None})
                self.pool.release(eval_id, spec['index'])
                if self.kube("get", "deployment", name, "--ignore-not-found", "-o", "name").strip():
                    self.kube("delete", "deployment", name, "--ignore-not-found")
                    log.info("evaluation %s: %s has no trial left; model pod deleted", eval_id, version)
                continue
            if (model_work / "FAILED").exists():
                # ponytail: one model's failure fails the whole evaluation, as before; per-model cancellation
                # would need the control plane to cancel only that version's trials.
                self.serving_failed(eval_id, work, f"H800 model service for {version} failed: "
                                    + (model_work / "FAILED").read_text()[-1500:])
                return
            slot = self.pool.find(eval_id, spec['index'])
            if not published.get(version):
                if slot:
                    slot = self.move_pending_lease(slot, eval_id, model_work, spec['index'])
                    if not slot:
                        continue
                else:
                    slot = self.take_pending(eval_id, name, model_work, spec['index'])
            if slot:
                try:
                    endpoint = self.pool.endpoint(slot, model_work, MAX_CONTAINER_RESTARTS)
                except RuntimeError as exc:
                    self.serving_failed(eval_id, work, str(exc))
                    return
            else:
                if not self.kube("get", "deployment", name, "--ignore-not-found", "-o", "name").strip():
                    if self.pool.pods and self.dedicated_pods(name, eval_id):
                        continue  # Previous replica still terminating; keep its ready file isolated.
                    self.apply_model_pod(eval_id, model_work)
                    log.info("evaluation %s: rescheduled %s", eval_id, version)
                    continue
                if self.restarts(name) > MAX_CONTAINER_RESTARTS:
                    self.serving_failed(eval_id, work, f"H800 model service for {version} restarted more than "
                                        f"{MAX_CONTAINER_RESTARTS} times; see {model_work}/sglang.log")
                    return
                endpoint = self.serving_endpoint(f"gpu-be-label={name}", model_work)
            token = (model_work / "token").read_text().strip()
            target = endpoint if endpoint is not None and self.healthy(endpoint, token) else None
            if target != published.get(version):
                self.cp.call("PUT", f"/internal/v1/evaluations/{eval_id}/version-endpoint",
                             {"model_version": version, "endpoint": target, "token": token if target else None})
                log.info("evaluation %s: %s endpoint %s", eval_id, version, target or "withdrawn")

        # Automatic retries can arrive in different ticks. A restarted evaluation may
        # have staged only a subset, with compact indices unrelated to the original order.
        index = max(staged.values(), default=-1) + 1
        for version in evaluation["model_versions"]:
            if version not in active_versions or version in staged:
                continue
            model_work = self.stage_eval_model(evaluation, work, index, version)
            self.apply_model_pod(eval_id, model_work)
            log.info("evaluation %s: added retry model %s at index %d", eval_id, version, index)
            staged[version] = index
            index += 1

    def advance_single_pod(self, evaluation: dict[str, Any], work: Path) -> None:
        """Legacy single-pod evaluations (staged before one pod per model)."""
        eval_id = evaluation["eval_id"]
        if (work / "FAILED").exists():
            self.serving_failed(eval_id, work, "H800 model service failed: " + (work / "FAILED").read_text()[-1500:])
            return
        if not self.kube("get", "deployment", "-l", f"alvarez-run={eval_id}", "-o", "name").strip():
            log.info("evaluation %s: recreated missing deployment %s", eval_id, self.apply_serving(eval_id, work))
            return
        token = (work / "token").read_text().strip()
        endpoint = self.serving_endpoint(f"alvarez-run={eval_id}", work)
        target = endpoint if endpoint is not None and self.healthy(endpoint, token) else None
        if target != evaluation["model_endpoint"]:
            # ponytail: trials already waiting on a pod that just died fail; queued ones wait for the next pod.
            self.cp.call("PUT", f"/internal/v1/evaluations/{eval_id}/model-endpoint",
                         {"endpoint": target, "token": token if target else None})
            log.info("evaluation %s: model endpoint %s", eval_id, target or "withdrawn")

    def serving_endpoint(self, selector: str, work: Path) -> str | None:
        ready = work / "ready.json"
        if not ready.exists():
            return None
        pods = json.loads(self.kube("get", "pods", "-l", selector, "-o", "json"))["items"]
        addresses = [pod["status"].get("podIP") for pod in pods
                     if pod["status"].get("phase") == "Running" and not pod["metadata"].get("deletionTimestamp")]
        if len(addresses) != 1 or not addresses[0]:
            return None
        try:  # A replacement pod's start removes ready.json; it may go between the check above and here.
            return f"http://{addresses[0]}:{json.loads(ready.read_text())['port']}"
        except FileNotFoundError:
            return None

    def healthy(self, endpoint: str, token: str) -> bool:
        request = Request(f"{endpoint}/health", headers={"Authorization": f"Bearer {token}"})
        try:
            with urlopen(request, timeout=5) as response:
                return response.status == 200
        except OSError:
            return False

    def serving_failed(self, eval_id: str, work: Path, message: str) -> None:
        log.error("evaluation %s: %s", eval_id, message)
        self._ignore_missing("POST", f"/internal/v1/evaluations/{eval_id}/serving-failed", {"message": message[:2000]})
        self.stop_serving(eval_id, work, "failed: " + message[:500])

    def stop_serving(self, eval_id: str, work: Path, reason: str) -> None:
        self.delete_deployment(eval_id)  # Every model pod: they share the evaluation's alvarez-run label.
        model_dirs = self.model_dirs(work)
        if self.per_model(work):
            for model_work in model_dirs:
                version = json.loads((model_work / "spec.json").read_text())["model_version"]
                self._ignore_missing("PUT", f"/internal/v1/evaluations/{eval_id}/version-endpoint",
                                     {"model_version": version, "endpoint": None, "token": None})
                (model_work / "token").unlink(missing_ok=True)
        else:
            self._ignore_missing("PUT", f"/internal/v1/evaluations/{eval_id}/model-endpoint",
                                 {"endpoint": None, "token": None})
            (work / "token").unlink(missing_ok=True)
        # Only the merged copies a spec records; registered checkpoints are never touched.
        specs = [model_work / "spec.json" for model_work in model_dirs] or [work / "spec.json"]
        for spec_path in specs:
            models = json.loads(spec_path.read_text()).get("models", {}) if spec_path.exists() else {}
            for entry in (models.values() if isinstance(models, dict) else ()):
                if isinstance(entry, dict) and entry.get("merged_copy"):
                    for path in (entry["merged_copy"], entry["merged_copy"] + ".tmp"):  # .tmp: an interrupted merge.
                        shutil.rmtree(path, ignore_errors=True)
        (work / "DONE").write_text(reason + "\n")
        log.info("evaluation %s: serving stopped (%s); deployment deleted", eval_id, reason)

    def _ignore_missing(self, method: str, path: str, body: dict[str, Any]) -> None:
        try:
            self.cp.call(method, path, body)
        except HTTPError as exc:
            if exc.code != 404:  # The evaluation was deleted meanwhile.
                raise


def run_dir_src(work: Path) -> Path:
    """The run's source snapshot, for a pod started from one of its round directories."""
    return work.parent / "src"


def _round_k3(lines: list[str]) -> float | None:
    """Only the trainer's explicit parity event, not a summary or an arbitrary log fragment."""
    for line in reversed(lines):
        if not line.startswith('{') or 'rollout_parity' not in line:
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get('event') != 'rollout_parity':
            continue
        value = event.get('parity_k3')
        tokens = event.get('parity_tokens')
        if (type(tokens) is int and tokens > 0 and type(value) in (int, float)
                and 0 <= value <= sys.float_info.max):
            return float(value)
        return None
    return None


def _read_complete_lines(path: Path, offset: int) -> tuple[list[str], int]:
    with path.open("rb") as stream:
        stream.seek(offset)
        data = stream.read()
    end = data.rfind(b"\n") + 1
    return data[:end].decode("utf-8", "replace").splitlines(), offset + end


def _uri_path(uri: str | None, what: str) -> str:
    if not uri:
        raise RuntimeError(f"{what} has no path")
    parsed = urlparse(uri)
    if parsed.scheme not in {"", "file"}:
        raise RuntimeError(f"{what} is not a file path: {uri}")
    return unquote(parsed.path) if parsed.scheme else uri


# --- inside the H800 pod ----------------------------------------------------------


def run_pod(run_dir: Path) -> None:
    from contextlib import nullcontext
    from alvarezgui.policy_training import load_dataset, train
    from alvarezgui.route_replay import RouteReplayError
    from alvarezgui.sft_monitor import PodMonitor, sample_origins

    spec = json.loads((run_dir / "spec.json").read_text())
    if "merge" in spec:
        from alvarezgui.model_service import merge_adapter

        output = Path(spec["merge"]["output"])
        try:
            if not output.is_dir():  # A restarted pod may find the rename already done.
                output.parent.mkdir(parents=True, exist_ok=True)
                merge_adapter(Path(spec["merge"]["source"]), output)
        except Exception:
            (run_dir / "FAILED").write_text(traceback.format_exc())
            raise
        (run_dir / "COMPLETE").write_text(json.dumps({"output": str(output)}))
        print(f"merged {spec['merge']['source']} into {output}", flush=True)
        return
    run = spec["run"]
    metrics_path = run_dir / "metrics.jsonl"
    offset = spec.get("step_offset", 0)
    monitor = None

    def on_step(step: int, values: dict[str, float]) -> None:
        if monitor is not None:
            values.update(monitor.metrics(step, run['config'].get('batch_size', 1), len(rows)))
        points = [{"name": name, "step": offset + step, "value": float(value)} for name, value in values.items()
                  if value is not None and float(value) == float(value) and abs(float(value)) != float("inf")]
        if points:
            with metrics_path.open("a") as stream:
                stream.write(json.dumps(points) + "\n")

    try:
        rows = load_dataset(spec["dataset"])
        if run["algorithm"] != "sft" and rows and rows[0].get("output_format"):
            # RL must train on the same protocol that generated its rollouts, not the run form's default.
            run = {**run, "config": {**run["config"], "output_format": rows[0]["output_format"]}}
        print(f"training {run['run_id']}: {len(rows)} rows from {spec['dataset']}", flush=True)
        options = train_options(run['config'], run['algorithm'])
        if run['algorithm'] == 'sft':
            monitor = PodMonitor(spec.get('cards', 1), len(rows) * run['config']['epochs'])
            # The staged train.jsonl has rewritten image paths. Only join sample IDs
            # against the original CFS sampling table, never infer roles from teachers.
            if spec.get('dataset_source'):
                try:
                    dataset = to_cfs(spec['dataset_source'], run_dir.parent.parent)
                except ValueError:
                    pass  # Local-only or imported dataset, no verified role mapping.
                else:
                    options['sft_origins'] = sample_origins(dataset.parent, rows)
        with monitor or nullcontext():
            metrics = train(run['algorithm'], spec['base_model'], rows, spec['output_dir'],
                            **options, checkpoint_dir=spec.get('checkpoint_dir'),
                            save_every=spec.get('save_every'), resume_every_updates=spec.get('resume_every_updates'),
                            sampling_temperature=spec.get('sampling_temperature'), cards=spec.get('cards', 1),
                            rollout_backend=spec.get('rollout_backend'),
                            route_dir=run_dir.parent / 'routes' if run['config'].get('route_replay') else None,
                            policy_round=spec.get('policy_round', 0), continuation_adapter=spec.get('continuation_adapter'),
                            compute_old_logprob=run['algorithm'] != 'sft', on_step=on_step)
    except Exception as exc:
        if isinstance(exc, RouteReplayError):
            (run_dir / 'REPLAY_ERROR').write_text(str(exc))
        (run_dir / "FAILED").write_text(traceback.format_exc())
        raise
    output = Path(spec["output_dir"])
    if spec.get("merge_for_rollout") and (output / "adapter_config.json").is_file():
        from alvarezgui.model_service import merge_adapter

        merged = Path(rollout_weights(str(output)))
        shutil.rmtree(merged, ignore_errors=True)  # A preempted earlier attempt.
        try:
            merge_adapter(output, merged)
        except Exception:
            # ponytail: the next rollout falls back to HF serving of the adapter instead of failing the run.
            traceback.print_exc()
        else:
            print(f"merged adapter for sglang rollout: {merged}", flush=True)
    (run_dir / "COMPLETE").write_text(json.dumps(metrics))
    print(f"completed: {json.dumps(metrics)}", flush=True)


def serve_pod(work: Path) -> None:
    """Preload an evaluation's models, then serve them on a free host-network port behind its token."""
    from alvarezgui.model_service import PolicyModelService, _static_resolver, serve

    spec = json.loads((work / "spec.json").read_text())
    paths = {version: entry if isinstance(entry, str) else entry["path"] for version, entry in spec["models"].items()}
    service = PolicyModelService(_static_resolver(paths), max_loaded=len(paths),
                                 output_format=spec.get("output_format"), evaluation=bool(spec.get('eval_id')),
                                 base_memory_profile=spec.get('base_memory_profile'))
    try:
        for version in spec["models"]:
            service.load(version)  # No trial should wait for a checkpoint load.
    except Exception:
        (work / "FAILED").write_text(traceback.format_exc())
        raise
    print(f"serving {sorted(spec['models'])}", flush=True)
    serve(service, "0.0.0.0", 0, token=(work / "token").read_text().strip(), ready_file=work / "ready.json",
          public_deployment=spec.get("public_deployment", False))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve")
    serve.add_argument("--control-plane-url", required=True)
    # Repeat both, in the same order, for each cluster the console may switch between.
    serve.add_argument("--kubeconfig", required=True, action="append")
    serve.add_argument("--template-deployment", required=True, action="append")
    pod = commands.add_parser("pod")
    pod.add_argument("run_dir", type=Path)
    serve_pod_parser = commands.add_parser("serve-pod")
    serve_pod_parser.add_argument("work", type=Path)
    commands.add_parser("sglang-adapter").add_argument("work", type=Path)
    args = parser.parse_args()
    if args.command == "sglang-adapter":
        from alvarezgui.sglang_adapter import run

        run(args.work)
        return
    if args.command == "pod":
        run_pod(args.run_dir)
        return
    if args.command == "serve-pod":
        serve_pod(args.work)
        return
    password = os.environ.get("CONSOLE_PASSWORD")
    if not password:
        raise SystemExit("CONSOLE_PASSWORD must be set")
    cp = ControlPlane(args.control_plane_url, password)
    agent = TrainingAgent(cp, work_root=CFS_ROOT / "alvarez-runs")
    if len(args.kubeconfig) != len(args.template_deployment):
        raise SystemExit("give one --template-deployment per --kubeconfig")
    clusters = [(Path(config).stem, ["kubectl", "--kubeconfig", config], template)
                for config, template in zip(args.kubeconfig, args.template_deployment)]
    H800Launcher(agent, kubectl=clusters[0][1], template=clusters[0][2], clusters=clusters,
                 pool=os.environ.get('ALVAREZ_H800_POOL', '')).serve_forever()


if __name__ == "__main__":
    main()
