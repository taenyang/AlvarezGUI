"""H800 rollout and evaluation services on sglang: the ``/internal/v1/model/infer`` protocol of
``MiniCPMService`` in front of supervised sglang servers, so requests are batched continuously.

Runs with the sglang image's Python; needs only pydantic and PIL besides the standard library.
"""

from __future__ import annotations

import base64
import json
import math
import os
import random
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from collections import deque
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from alvarezgui.h800_launcher import H800_PYTHON, SGLANG_MEMORY
from alvarezgui.minicpm_service import (MiniCPMService, _parse_action, _read_image, _static_resolver,
                                        _managed_checkpoint_path,
                                        check_coordinate_space,
                                        merge_adapter, serve)
from alvarezgui.model import InferenceRequest, InferenceResponse, InvalidActionOutputError, ModelVersionNotFoundError
from alvarezgui.model_families import model_family
from alvarezgui.policy_output import MAX_TOKENS, history_steps, policy_instruction, recent

TOP_LOGPROBS = 20  # OpenAI-compatible maximum.
HF_MEMORY = 0.05  # Share of an 80 GB H800 a 1B HF model takes (~4 GB).
MIN_SGLANG_MEMORY = 0.1


def topk_entropy(top_logprobs: list[list[dict[str, Any]]]) -> float | None:
    """Mean over tokens of -sum p log p across each token's top-k alternatives (nats).

    ponytail: a top-k lower bound on the exact entropy MiniCPMService reports; not comparable across the switch.
    """
    values = [-sum(math.exp(item["logprob"]) * item["logprob"] for item in token if math.isfinite(item["logprob"]))
              for token in top_logprobs if token]
    if not values:
        return None
    mean = sum(values) / len(values)
    return max(0.0, mean) if math.isfinite(mean) else None


def _data_uri(image: Any) -> str:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


class SglangService:
    def __init__(self, version: str, path: str, sglang_url: str, output_format: str | None = None) -> None:
        self.version, self.path, self.url = version, path, sglang_url.rstrip("/")
        policy_path = Path(path) / "policy_config.json"
        policy = json.loads(policy_path.read_text()) if policy_path.is_file() else {}
        check_coordinate_space(policy, path)
        # A fine-tuned checkpoint speaks the format it was trained on and may not be overridden; a base
        # model has no policy_config and learns the format from the prompt, so collection can ask it for
        # thought-action-v1 to record the reasoning behind each step.
        if output_format and policy.get("output_format", output_format) != output_format:
            raise ValueError(f"{version} was trained on {policy['output_format']}; cannot serve {output_format}")
        self.output_format = output_format or policy.get("output_format", "action-v1")
        self.visual_views = policy.get("visual_views", "full")
        self.history_steps = history_steps(policy)
        self.max_tokens = policy.get("max_tokens", MAX_TOKENS[self.output_format])
        # Chat template arguments are per architecture (MiniCPM-V: downsample_mode, max_slice_nums; Qwen3-VL: none).
        self.family = model_family(SimpleNamespace(**json.loads((Path(path) / "config.json").read_text())))
        # transformers' generate() reads the checkpoint's generation_config.json (these models ship
        # top_k=20, top_p=0.95); sglang's server defaults are top_k=-1, top_p=1.0. Sending the file's
        # values keeps both backends sampling the same distribution — without them the same request
        # gave 33.9% vs 12.5% invalid formats at temperature 1.0 (WORKLOG 11-27).
        generation = Path(path) / "generation_config.json"
        tuned = json.loads(generation.read_text()) if generation.is_file() else {}
        self.top_p: float | None = tuned.get("top_p")
        self.top_k: int | None = tuned.get("top_k")
        self.requests = self.rejected = 0
        self.latencies: deque[int] = deque(maxlen=200)
        # The console drives this service through the same /internal/v1/model/* endpoints the HF
        # service exposes; without these four methods every one of them answers 503.
        self.offline = False
        self.checkpoint_root: Path | None = None
        self.merge_lock = threading.Lock()

    def health(self) -> dict[str, Any]:
        latencies = sorted(self.latencies)
        return {"loaded_versions": [] if self.offline else [self.version], "backend": "sglang",
                "requests": self.requests, "rejected_outputs": self.rejected,
                "offline_versions": [self.version] if self.offline else [],
                "latency_p50_ms": latencies[len(latencies) // 2] if latencies else None}

    def load(self, version: str) -> None:
        if version != self.version:
            raise ModelVersionNotFoundError(version)
        self.offline = False

    def unload(self, version: str) -> bool:
        if version != self.version:
            raise ModelVersionNotFoundError(version)
        self.offline = True
        return True

    def unload_all(self) -> list[str]:
        self.offline = True
        return [self.version]

    def delete(self, version: str, checkpoint_path: str | None = None) -> bool:
        """Offline the version, then remove its checkpoint — the same contract as the HF service.
        Other versions (e.g. old fine-tunes on the 4090) are removed by the path the console names."""
        if version != self.version and not checkpoint_path:
            raise ModelVersionNotFoundError(version)
        if self.checkpoint_root is None:
            raise ValueError("checkpoint cleanup root is not configured")
        path = _managed_checkpoint_path(self.path if version == self.version else checkpoint_path,
                                        self.checkpoint_root)
        if version == self.version:
            self.offline = True
        if not path.exists():
            return False
        shutil.rmtree(path) if path.is_dir() else path.unlink()
        return True

    def merge(self, version: str, target: str) -> str:
        """Merge an adapter into full weights; sglang keeps serving the unmerged path until swapped."""
        if self.checkpoint_root is None:
            raise ValueError("checkpoint root is not configured")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}", target):
            raise ValueError("invalid target_version")
        source = Path(self.path)
        if not (source / "adapter_config.json").is_file():
            raise ValueError(f"{version} is not a LoRA adapter checkpoint")
        output = self.checkpoint_root / "merged" / target
        with self.merge_lock:
            if output.exists():
                raise ValueError(f"{output} already exists")
            output.parent.mkdir(parents=True, exist_ok=True)
            merge_adapter(source, output)
        return str(output)

    def body(self, request: InferenceRequest) -> dict[str, Any]:
        image = _read_image(request.image_uri, request.timeout_ms / 1000)
        images = [image]
        if self.visual_views == "full+board-crop":
            from alvarezgui.minicpm_training import _board_crop_image

            images.append(_board_crop_image(image))
        content: list[dict[str, Any]] = [{"type": "image_url", "image_url": {"url": _data_uri(value)}} for value in images]
        history = recent(request.history, self.history_steps)
        content.append({"type": "text",
                        "text": policy_instruction(request.instruction, self.output_format, history, request.hint)})
        body = {"model": "default", "messages": [{"role": "user", "content": content}],
                "temperature": request.temperature, "max_tokens": request.max_tokens or self.max_tokens,
                "logprobs": True, "top_logprobs": TOP_LOGPROBS,
                "chat_template_kwargs": self.family.chat_template_kwargs}
        if request.temperature > 0:  # Sampling knobs mean nothing under greedy decoding.
            if self.top_p is not None:
                body["top_p"] = self.top_p
            if self.top_k is not None:
                body["top_k"] = self.top_k
        if request.seed is not None and request.temperature > 0:
            body["seed"] = request.seed
        return body

    def infer(self, request: InferenceRequest) -> InferenceResponse:
        started = time.monotonic()
        if request.model_version != self.version or self.offline:
            # Offline is the console's "offline" action: refuse like an unregistered version, the same
            # way the HF service's disabled_versions does.
            raise ModelVersionNotFoundError(request.model_version)
        http = Request(f"{self.url}/v1/chat/completions", data=json.dumps(self.body(request)).encode(),
                       headers={"Content-Type": "application/json"}, method="POST")
        remaining = request.timeout_ms / 1000 - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError
        with urlopen(http, timeout=remaining) as response:
            choice = json.loads(response.read())["choices"][0]
        raw_output = choice["message"]["content"] or ""
        tokens = (choice.get("logprobs") or {}).get("content") or []
        entropy = topk_entropy([token.get("top_logprobs") or [] for token in tokens])
        self.requests += 1
        try:
            action = _parse_action(raw_output, self.output_format)
        except (InvalidActionOutputError, ValueError, TypeError) as exc:
            self.rejected += 1
            raise InvalidActionOutputError(
                f"invalid {self.output_format} output; raw_output_preview={raw_output[:160]!r}",
                raw_output=raw_output[:16000], output_format=self.output_format,
            ) from exc
        latency_ms = max(0, round((time.monotonic() - started) * 1000))
        self.latencies.append(latency_ms)
        return InferenceResponse(request_id=request.request_id, action=action, raw_output=raw_output,
                                 model_version=self.version, latency_ms=latency_ms,
                                 output_format=self.output_format, entropy=entropy)


def _reserved_ports() -> set[int]:
    """The node's ``ip_local_reserved_ports``: ports set aside for services that bind them by number."""
    try:
        text = Path("/proc/sys/net/ipv4/ip_local_reserved_ports").read_text().strip()
    except OSError:
        return set()
    reserved: set[int] = set()
    for part in filter(None, text.split(",")):
        low, _, high = part.partition("-")
        reserved.update(range(int(low), int(high or low) + 1))
    return reserved


def _free_port(low: int = 20000, high: int = 29000, attempts: int = 64) -> int:
    """A free port for sglang's HTTP server, picked at random from ``low``-``high``, outside reserved ports.

    ``bind(0)`` hands out the lowest free ephemeral port. On the H800 nodes (host network, ephemeral range
    10000-61000 with 6676-18000 and 30000-61000 reserved) that is 18001-18015 almost every time, the same few
    ports other pods' sglang servers take next, so conflicts repeated (eval_423508c1). Random picks in
    20000-29000 spread out; sglang's derived ports (port + 233 + 0..6) stay below the reserved 30000.
    Bind-and-release still races; ``_start`` retries on a conflict.
    """
    reserved = _reserved_ports()
    candidates = [port for port in range(low, high + 1) if port not in reserved]
    for port in random.sample(candidates, min(attempts, len(candidates))):
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


# sglang's HTTP server fails to bind but its scheduler keeps the process alive (2026-11-24, eval_423508c1):
# the exit-based retry below never fires, so the log line is the signal.
PORT_IN_USE = b"address already in use"


class PortInUse(RuntimeError):
    """sglang could not bind its port; the process is still alive and must be killed before a retry."""


def _wait_ready(url: str, process: subprocess.Popen, timeout: float = 900, log_path: Path | None = None,
                log_offset: int = 0) -> None:
    """Return once ``url`` answers. ``log_path`` from ``log_offset`` on is this process's own output."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"sglang exited with status {process.returncode} before it was ready")
        if log_path is not None:
            with log_path.open("rb") as log:
                log.seek(log_offset)
                if PORT_IN_USE in log.read():
                    raise PortInUse(f"{url}: port already in use")
        try:
            with urlopen(f"{url}/health", timeout=5) as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        time.sleep(2)
    raise RuntimeError(f"sglang was not ready after {timeout:.0f} s")


def _kill(process: subprocess.Popen, grace: float = 30) -> None:
    """SIGTERM the server's process group (scheduler, detokenizer), then SIGKILL; wait so its memory is free."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=grace)
            return
        except subprocess.TimeoutExpired:
            continue
    process.wait()


def _start(path: str, log_path: Path, current: list[subprocess.Popen], attempts: int = 3,
           memory: float = 0.5, extra: tuple[str, ...] = ()) -> str:
    """Launch sglang until it answers, appending it to ``current`` (so SIGTERM can stop it while starting);
    an exit before ready (e.g. EADDRINUSE on a host-network port) retries."""
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parent / "sglang_patch")}
    for attempt in range(1, attempts + 1):
        port = _free_port()
        with log_path.open("ab") as log:
            offset = log.tell()
            process = subprocess.Popen(
                [H800_PYTHON, "-m", "sglang.launch_server", "--model-path", path, "--host", "127.0.0.1",
                 "--port", str(port), "--trust-remote-code", "--mem-fraction-static", f"{memory:.3f}", *extra],
                stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        current.append(process)
        url = f"http://127.0.0.1:{port}"
        try:
            _wait_ready(url, process, log_path=log_path, log_offset=offset)
            return url
        except PortInUse:
            # Its scheduler holds GPU memory: kill the whole process group before the next attempt.
            _kill(process)
            if attempt == attempts:
                raise
            current.remove(process)
            print(f"sglang attempt {attempt} could not bind port {port}; retrying on another port", flush=True)
        except RuntimeError:
            if process.poll() is None or attempt == attempts:
                raise  # Hung (timeout) or out of attempts.
            current.remove(process)
            print(f"sglang attempt {attempt} exited with status {process.returncode}; retrying", flush=True)
    raise AssertionError("unreachable")


class SwapPaused(RuntimeError):
    """Raised by ``infer`` while weights are being swapped; the handler answers 503 and consumers retry."""


class ResidentService:
    """A run's resident rollout service: one sglang server for every round.

    ``swap()`` loads the next round's weights in place with sglang's ``/update_weights_from_disk`` and only
    then answers to the new policy version, so a round's requests are never served by another round's weights.
    """

    def __init__(self, service: SglangService) -> None:
        self.service = service
        self.lock = threading.Lock()
        self.swapping = False

    def infer(self, request: InferenceRequest) -> InferenceResponse:
        with self.lock:
            if self.swapping:
                raise SwapPaused(f"loading the weights for the next round; {request.model_version} is not ready")
            service = self.service
        return service.infer(request)

    def health(self) -> dict[str, Any]:
        return {**self.service.health(), "swapping": self.swapping}

    def swap(self, version: str, path: str, *, timeout: float = 600) -> None:
        with self.lock:
            self.swapping = True
        try:
            http = Request(f"{self.service.url}/update_weights_from_disk",
                           data=json.dumps({"model_path": path}).encode(),
                           headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urlopen(http, timeout=timeout) as response:
                    result = json.loads(response.read())
            except HTTPError as exc:
                result = {"success": False, "message": exc.read().decode(errors="replace")[:500]}
            if not result.get("success"):
                raise RuntimeError(f"sglang could not load {path}: {result.get('message')}")
            service = SglangService(version, path, self.service.url)
            with self.lock:
                self.service = service
        finally:
            with self.lock:
                self.swapping = False


def watch_swaps(work: Path, resident: ResidentService, poll: float = 2.0) -> None:
    """Apply ``next.json`` (written by the launcher) and publish the served policy in ``current.json``.

    A failed swap writes FAILED and stops the pod: serving the previous round's weights would be wrong.
    """
    while True:
        try:
            wanted = json.loads((work / "next.json").read_text())
        except (OSError, json.JSONDecodeError):
            # The launcher replaces next.json over CFS(NFS), where it is briefly unreadable; retry next poll.
            wanted = None
        if wanted is not None:
            if wanted["version"] != resident.service.version:
                started = time.monotonic()
                try:
                    resident.swap(wanted["version"], wanted["path"])
                except Exception:
                    (work / "FAILED").write_text(traceback.format_exc())
                    os._exit(1)
                print(f"swapped to {wanted['version']} from {wanted['path']} in "
                      f"{time.monotonic() - started:.1f} s", flush=True)
            current = {"version": resident.service.version, "path": resident.service.path}
            if not (work / "current.json").exists() or json.loads((work / "current.json").read_text()) != current:
                pending = work / "current.json.tmp"
                pending.write_text(json.dumps(current))
                pending.replace(work / "current.json")
        time.sleep(poll)


class Fallback:
    """The 4090's sglang service serves one fixed base model; every other version (fine-tunes, LoRA
    adapters) goes to the HF service on the same card, which resolves versions through the registry.
    Without this, the 4090 path answered "model version not found" for any trained model."""

    def __init__(self, primary: "SglangService", url: str) -> None:
        self.primary = primary
        self.url = url.rstrip("/")

    def _own(self, version: str | None) -> bool:
        return version == self.primary.version

    def _post(self, path: str, body: dict[str, Any], timeout: float = 600) -> dict[str, Any]:
        request = Request(f"{self.url}{path}", data=json.dumps(body).encode(),
                          headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urlopen(request, timeout=timeout) as response:
                return json.loads(response.read())
        except HTTPError as exc:
            if exc.code == 404:
                raise ModelVersionNotFoundError(body.get("model_version", "")) from exc
            raise RuntimeError(f"fallback model service returned HTTP {exc.code}") from exc

    def _remote_health(self) -> dict[str, Any]:
        try:
            with urlopen(f"{self.url}/health", timeout=5) as response:
                return json.loads(response.read())
        except (OSError, ValueError):
            return {}

    def infer(self, request: InferenceRequest) -> InferenceResponse:
        if self._own(request.model_version):
            return self.primary.infer(request)
        from alvarezgui.model_http import HttpModelService

        return HttpModelService(self.url, request.timeout_ms / 1000).infer(request)

    def health(self) -> dict[str, Any]:
        # The console refuses to delete a loaded version, so report what either backend holds.
        health, remote = self.primary.health(), self._remote_health()
        for key in ("loaded_versions", "offline_versions"):
            health[key] = sorted(set(health.get(key, [])) | set(remote.get(key, [])))
        return health

    def load(self, version: str) -> None:
        self.primary.load(version) if self._own(version) else self._post("/internal/v1/model/load",
                                                                         {"model_version": version})

    def unload(self, version: str) -> bool:
        if self._own(version):
            return self.primary.unload(version)
        return bool(self._post("/internal/v1/model/unload", {"model_version": version}).get("unloaded"))

    def unload_all(self) -> list[str]:
        remote = self._post("/internal/v1/model/unload", {}).get("unloaded", [])
        return self.primary.unload_all() + list(remote)

    def delete(self, version: str, checkpoint_path: str | None = None) -> bool:
        if not self._own(version):
            try:
                self._post("/internal/v1/model/unload", {"model_version": version})
            except ModelVersionNotFoundError:
                pass  # never loaded there
        return self.primary.delete(version, checkpoint_path)

    def merge(self, version: str, target: str) -> str:
        if self._own(version):
            return self.primary.merge(version, target)
        return self._post("/internal/v1/model/merge", {"model_version": version, "target_version": target},
                          timeout=3600)["checkpoint"]


class Dispatcher:
    """One endpoint for an evaluation's models: each request goes to its ``model_version``'s service."""

    def __init__(self, services: dict[str, Any]) -> None:
        self.services = services

    def infer(self, request: InferenceRequest) -> InferenceResponse:
        if request.model_version not in self.services:
            raise ModelVersionNotFoundError(request.model_version)
        return self.services[request.model_version].infer(request)

    def health(self) -> dict[str, Any]:
        return {"loaded_versions": sorted(self.services),
                "models": {version: service.health() for version, service in self.services.items()}}


def _backends(spec: dict[str, Any], log: Path) -> dict[str, dict[str, str]]:
    """Normalize spec models to {version: {path, backend}}, merging LoRA adapters that sglang will serve."""
    models: dict[str, dict[str, str]] = {}
    for version, entry in spec["models"].items():
        entry = {"path": entry, "backend": "sglang"} if isinstance(entry, str) else dict(entry)
        merged = entry.get("merged_copy")
        if merged:
            from alvarezgui.minicpm_service import merge_adapter

            try:
                if not Path(merged).is_dir():  # A replacement pod reuses an earlier pod's merge.
                    Path(merged).parent.mkdir(parents=True, exist_ok=True)
                    merge_adapter(Path(entry["path"]), Path(merged))
                entry["path"] = merged
            except Exception:
                with log.open("a") as file:
                    file.write(f"merging {version} failed; serving the adapter on HF\n{traceback.format_exc()}")
                entry["backend"] = "hf"
        models[version] = entry
    return models


def run(work: Path) -> None:
    """Start one sglang server per sglang model (one after another), load HF models, then serve them all
    on a free host port behind the pod's token. Any sglang exit fails the whole pod."""
    spec = json.loads((work / "spec.json").read_text())
    resident = spec.get("resident", False)
    if resident and (work / "current.json").exists():
        # A restarted container resumes the round it was serving, not round 0's weights.
        served = json.loads((work / "current.json").read_text())
        spec["models"] = {served["version"]: served["path"]}
    current: list[subprocess.Popen] = []

    def stop(*_: object) -> None:
        for process in current:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        sys.exit(143)

    signal.signal(signal.SIGTERM, stop)
    services: dict[str, Any] = {}
    try:
        models = _backends(spec, work / "run.log")
        sglang = {version: entry["path"] for version, entry in models.items() if entry["backend"] == "sglang"}
        hf = {version: entry["path"] for version, entry in models.items() if entry["backend"] != "sglang"}
        if sglang:
            # Same reservation tensor_parallel_size() sized the pod for; a lower default here silently
            # gives the pod less GPU than the card count assumed (40 GB instead of 44 GB per card).
            memory = (spec.get("sglang_memory", SGLANG_MEMORY) - HF_MEMORY * len(hf)) / len(sglang)
            if memory < MIN_SGLANG_MEMORY:
                raise RuntimeError(f"{len(sglang)} sglang + {len(hf)} HF models leave {memory:.3f} of the GPU "
                                   f"per sglang server (minimum {MIN_SGLANG_MEMORY})")
        # ponytail: several sglang servers in one pod each size their pools from the memory free when they start,
        # so later ones get less (eval_7b50ac4b: 1.28 M vs 0.69 M tokens). New H800 evaluations run one model per
        # pod; this path remains for legacy multi-model specs.
        for version, path in sglang.items():
            # Serial: concurrent CUDA graph captures peak together and run out of memory.
            url = _start(path, work / "sglang.log", current, memory=memory,
                         extra=tuple(spec.get("sglang_args", ())))  # e.g. --enable-deterministic-inference
            services[version] = SglangService(version, path, url, spec.get("output_format"))
            # Where merge()/delete() write and what they may remove; the console's merge and delete
            # need it, the same way the HF service gets --checkpoint-root.
            root = spec.get("checkpoint_root")
            if root:
                services[version].checkpoint_root = Path(root)
            print(f"serving {version} from {path} via sglang at {url}", flush=True)
        if hf:
            service = MiniCPMService(_static_resolver(hf), max_loaded=len(hf),
                                     output_format=spec.get("output_format"))
            for version in hf:
                service.load(version)  # No trial should wait for a checkpoint load.
                services[version] = service
            print(f"serving {sorted(hf)} via HF", flush=True)
    except Exception:
        (work / "FAILED").write_text(traceback.format_exc() + "\n(see sglang.log)\n")
        stop()

    def watch(process: subprocess.Popen) -> None:
        status = process.wait()
        (work / "FAILED").write_text(f"sglang exited with status {status}; see sglang.log\n")
        os._exit(1)

    for process in current:
        threading.Thread(target=watch, args=(process,), daemon=True).start()
    service = next(iter(services.values())) if len(services) == 1 else Dispatcher(services)
    if spec.get("fallback_url") and isinstance(service, SglangService):
        service = Fallback(service, spec["fallback_url"])
    if resident:
        if not isinstance(service, SglangService):
            (work / "FAILED").write_text("a resident rollout service needs exactly one sglang model\n")
            stop()
        service = ResidentService(service)
        threading.Thread(target=watch_swaps, args=(work, service), daemon=True).start()
    # A pod takes a free port and publishes it in ready.json; a systemd-managed service needs a fixed one.
    serve(service, spec.get("host", "0.0.0.0"), spec.get("port", 0),  # type: ignore[arg-type]
          token=(work / "token").read_text().strip(), ready_file=work / "ready.json")
