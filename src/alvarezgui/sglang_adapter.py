"""H800 rollout and evaluation services on sglang: the ``/internal/v1/model/infer`` protocol of
``PolicyModelService`` in front of supervised sglang servers, so requests are batched continuously.

Runs with the sglang image's Python; needs only pydantic and PIL besides the standard library.
"""

from __future__ import annotations

import base64
import json
import math
import os
import random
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
from alvarezgui.model_service import (PolicyModelService, _read_image, _static_resolver, check_coordinate_space,
                                      legacy_memory_marker, parse_served_action, serve, serving_input)
from alvarezgui.v7_audit import DecisionAudit
from alvarezgui.model import (InferenceRequest, InferenceResponse, InvalidActionOutputError,
                              ModelVersionNotFoundError, RolloutTrace, rollout_input_digest)
from alvarezgui.model_families import model_family
from alvarezgui import working_memory as wm, native_tools as nt
from alvarezgui.tool_grammar import grammar
from alvarezgui.policy_output import (FORMAT_ACTION_SPACES, THOUGHT_FORMATS, format_for, history_steps,
                                      policy_history_outcomes)

TOP_LOGPROBS = 20  # OpenAI-compatible maximum.
HF_MEMORY = 0.05  # Share of an 80 GB H800 a 1B HF model takes (~4 GB).
MIN_SGLANG_MEMORY = 0.1


def topk_entropy(top_logprobs: list[list[dict[str, Any]]]) -> float | None:
    """Mean over tokens of -sum p log p across each token's top-k alternatives (nats).

    ponytail: a top-k lower bound on the exact entropy PolicyModelService reports; not comparable across the switch.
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
    def __init__(self, version: str, path: str, sglang_url: str, output_format: str | None = None,
                 *, evaluation: bool = False, base_memory_profile: str | None = None,
                 route_dir: Path | None = None, trace_dir: Path | None = None) -> None:
        self.trace_dir = trace_dir if not evaluation else None
        self.version, self.path, self.url = version, path, sglang_url.rstrip("/")
        self.route_dir = route_dir if not evaluation else None
        if self.route_dir is not None:
            from alvarezgui.route_replay import check_config
            check_config(json.loads((Path(path) / 'config.json').read_text()))
        policy_path = Path(path) / "policy_config.json"
        policy = json.loads(policy_path.read_text()) if policy_path.is_file() else {}
        check_coordinate_space(policy, path)
        # A fine-tuned checkpoint speaks the format it was trained on and may not be overridden; a base
        # model has no policy_config and learns the format from the prompt, so collection can ask it for
        # thought-action-v1 to record the reasoning behind each step.
        if output_format and policy.get("output_format", output_format) != output_format:
            raise ValueError(f"{version} was trained on {policy['output_format']}; cannot serve {output_format}")
        self.output_format = output_format or policy.get("output_format", "action-v1")
        # A base model learns its format from the prompt, so it serves both action spaces in its family;
        # a trained checkpoint serves only the one it learned.
        self.trained = "output_format" in policy
        nt.validate_checkpoint(policy)
        self.history_steps = wm.WINDOW if not self.trained and self.output_format in wm.FORMATS else history_steps(policy)
        self.history_outcomes = policy_history_outcomes(policy)
        self.memory_profile = policy.get('memory_profile') if self.trained else base_memory_profile
        wm.validate_profile(self.output_format, self.memory_profile)
        legacy_memory_marker(policy)
        self.evaluation = evaluation
        self.max_tokens = policy.get("max_tokens")
        if self.output_format in wm.FORMATS:
            from tokenizers import Tokenizer
            self.memory_tokenizer = Tokenizer.from_file(str(Path(path) / 'tokenizer.json'))
        # Chat template arguments are per architecture (MiniCPM-V: downsample_mode, max_slice_nums; Qwen3-VL: none).
        self.family = model_family(SimpleNamespace(**json.loads((Path(path) / "config.json").read_text())))
        # transformers' generate() reads the checkpoint's generation_config.json (these models ship
        # top_k=20, top_p=0.95); sglang's server defaults are top_k=-1, top_p=1.0. Sending the file's
        # values keeps both backends sampling the same distribution.
        generation = Path(path) / "generation_config.json"
        tuned = json.loads(generation.read_text()) if generation.is_file() else {}
        self.top_p: float | None = tuned.get("top_p")
        self.top_k: int | None = tuned.get("top_k")
        self.requests = self.rejected = 0
        self.latencies: deque[int] = deque(maxlen=200)

    def health(self) -> dict[str, Any]:
        latencies = sorted(self.latencies)
        return {"loaded_versions": [self.version], "backend": "sglang",
                "requests": self.requests, "rejected_outputs": self.rejected,
                "latency_p50_ms": latencies[len(latencies) // 2] if latencies else None}

    def format_for(self, request: InferenceRequest) -> str:
        if FORMAT_ACTION_SPACES[self.output_format] == request.action_space:
            return self.output_format
        if self.trained or self.output_format in wm.FORMATS:  # A wiring error, not a model output: serving answers 400, never a retry.
            raise ValueError(f"{self.version} was trained on {self.output_format}; it cannot act in the "
                             f"{request.action_space} action space")
        return format_for(request.action_space, self.output_format in THOUGHT_FORMATS)

    def body(self, request: InferenceRequest, image: Any = None) -> dict[str, Any]:
        output_format = self.format_for(request)
        if image is None:
            image = _read_image(request.image_uri, request.timeout_ms / 1000)
        content: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": _data_uri(frame)}}
            for frame in nt.serving_views(request, image, output_format, _read_image)]
        if output_format in wm.FORMATS:
            wm.check_tokens(request.memory, self.memory_tokenizer)
        prompt, budget = serving_input(
            request, output_format, evaluation=self.evaluation, history_steps=self.history_steps,
            history_outcomes=self.history_outcomes, memory_profile=self.memory_profile, max_tokens=self.max_tokens,
        )
        content.append({"type": "text", "text": prompt})
        body = {"model": "default", "messages": [{"role": "user", "content": content}],
                "temperature": request.temperature,
                "max_tokens": budget,
                "logprobs": True, "top_logprobs": TOP_LOGPROBS,
                "chat_template_kwargs": self.family.chat_template_kwargs}
        if output_format in nt.SPACES:
            nt.check_family(self.family)
            # required would force a JSON-only response in SGLang without a tool parser.
            # The whole-turn grammar, not the server's optional parser, requires ONE call.
            answer_required = nt.needs_answer(output_format, request.instruction)
            body.update(tools=nt.definitions(output_format, request.allow_open_app, answer_required, request.allow_ask_user), tool_choice='auto',
                        parallel_tool_calls=False, return_token_ids=True, skip_special_tokens=False,
                        ebnf=grammar(output_format, request.allow_open_app, not request.history, answer_required, request.allow_ask_user))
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
        if request.model_version != self.version:
            raise ModelVersionNotFoundError(request.model_version)
        output_format = self.format_for(request)
        image = _read_image(request.image_uri, request.timeout_ms / 1000)
        body = self.body(request, image)
        trace_input = None
        if output_format not in nt.VISUAL and (request.trace_rollout or self.trace_dir is not None) and request.temperature == 1.0:
            body['return_token_ids'] = True
            if self.route_dir is not None:
                body['return_routed_experts'] = True
            trace_input = rollout_input_digest(body['messages'][0]['content'][1]['text'], image)
        del image
        http = Request(f"{self.url}/v1/chat/completions", data=json.dumps(body).encode(),
                       headers={"Content-Type": "application/json"}, method="POST")
        remaining = request.timeout_ms / 1000 - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError
        with urlopen(http, timeout=remaining) as response:
            result = json.loads(response.read())
        choice = result['choices'][0]
        raw_output = choice["message"].get("content") or ""
        tokens = (choice.get("logprobs") or {}).get("content") or []
        entropy = topk_entropy([token.get("top_logprobs") or [] for token in tokens])
        self.requests += 1
        trace = None
        if trace_input:
            trace = RolloutTrace.parse_optional({
                'input_digest': trace_input, 'token_ids': choice.get('response_token_ids'),
                'logprobs': [token.get('logprob') for token in tokens],
            })
            if self.route_dir is not None:
                from alvarezgui.route_replay import save_routes
                if not trace:
                    raise RuntimeError('route_replay requires complete SGLang token IDs and logprobs')
                try:
                    trace.route_key = save_routes(self.route_dir, trace, choice.get('prompt_token_ids'),
                                                  (result.get('sglext') or {}).get('routed_experts'))
                except (ValueError, OSError) as exc:
                    raise RuntimeError(f'route_replay capture failed: {exc}') from exc
        if self.trace_dir is not None:
            from alvarezgui.route_replay import save_trace
            if not trace:
                raise RuntimeError('missing SGLang rollout trace for run-scoped sidecar')
            try:
                save_trace(self.trace_dir, self.version, request.request_id, raw_output, trace)
            except OSError as exc:
                raise RuntimeError('failed to save rollout trace') from exc
        audit = None
        if self.evaluation and output_format in nt.SPACES:
            reason = choice.get('finish_reason')
            audit = DecisionAudit(truncated=reason == 'length' if reason else None)
        try:
            if output_format in nt.SPACES:
                raw_output = nt.response_text(choice, self.memory_tokenizer, output_format, request.allow_open_app, request.allow_ask_user, audit=audit)
            action, normalized = parse_served_action(raw_output, output_format, request, self.memory_profile,
                                                     getattr(self, 'memory_tokenizer', None), evaluation=self.evaluation, audit=audit)
        except (InvalidActionOutputError, ValueError, TypeError) as exc:
            self.rejected += 1
            raise InvalidActionOutputError(
                f"invalid {output_format} output; raw_output_preview={raw_output[:160]!r}",
                raw_output=raw_output[:16000], output_format=output_format,
                v7_audit=audit.report(rejected=True) if audit else None,
                rollout_trace=trace if self.route_dir is not None else None,
            ) from exc
        latency_ms = max(0, round((time.monotonic() - started) * 1000))
        self.latencies.append(latency_ms)
        return InferenceResponse(request_id=request.request_id, action=action, raw_output=raw_output,
                                 model_version=self.version, latency_ms=latency_ms,
                                 output_format=output_format, entropy=entropy, rollout_trace=trace,
                                 memory_normalized=normalized, v7_audit=audit.report() if audit else None)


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
    """A free HTTP or TCPStore port, picked at random from ``low``-``high``, outside reserved ports.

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
                sock.bind(("0.0.0.0", port))  # TCPStore listens on all interfaces, not just loopback.
            except OSError:
                continue
            return port
    raise RuntimeError(f"no available unreserved port found in {low}-{high}")


# sglang's HTTP server fails to bind but its scheduler keeps the process alive (2026-11-24, eval_423508c1):
# the exit-based retry below never fires, so the log line is the signal.
PORT_IN_USE = b"address already in use"


class PortInUse(RuntimeError):
    """sglang could not bind an HTTP or distributed port, possibly exiting before the next poll."""


def _wait_ready(url: str, process: subprocess.Popen, timeout: float = 900, log_path: Path | None = None,
                log_offset: int = 0) -> None:
    """Return once ``url`` answers. ``log_path`` from ``log_offset`` on is this process's own output."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = process.poll()
        if log_path is not None:
            with log_path.open("rb") as log:
                log.seek(log_offset)
                # TCPStore bind errors trigger SGLang's SIGQUIT handler, which kills the parent (-9).
                for line in log:
                    if PORT_IN_USE in line.lower() or b"EADDRINUSE" in line:
                        raise PortInUse(f"{url}: {line.decode(errors='replace').strip()[-500:]}")
        if status is not None:
            raise RuntimeError(f"sglang exited with status {status} before it was ready")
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
    # Each TP rank otherwise reads every shard itself from CFS (~160 MB/s in a pod: 66 GB took 7-13 min and once
    # missed the 900 s ready limit); prefetching splits the shards across ranks into the page cache in parallel.
    prefetch = ("--weight-loader-prefetch-checkpoints",)
    for attempt in range(1, attempts + 1):
        # H800's ephemeral range starts at 10000, so SGLang's get_free_port_below_ephemeral()
        # falls back to bind(0). TCPStore binds much later and can lose that port (eval_edf91d5c).
        port = _free_port(20000, 23999)
        nccl_port = _free_port(25000, 29000)  # Separate from HTTP and its derived ports.
        print(f"sglang attempt {attempt}: HTTP port {port}, NCCL port {nccl_port}", flush=True)
        with log_path.open("ab") as log:
            offset = log.tell()
            process = subprocess.Popen(
                [H800_PYTHON, "-m", "sglang.launch_server", "--model-path", path, "--host", "127.0.0.1",
                 "--port", str(port), "--nccl-port", str(nccl_port),
                 "--trust-remote-code", "--mem-fraction-static", f"{memory:.3f}",
                 *prefetch, *extra],
                stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        current.append(process)
        url = f"http://127.0.0.1:{port}"
        try:
            _wait_ready(url, process, log_path=log_path, log_offset=offset)
            return url
        except PortInUse as exc:
            # A live scheduler can still hold GPU memory after an HTTP bind error.
            if process.poll() is None:
                _kill(process)
            if attempt == attempts:
                raise
            current.remove(process)
            print(f"sglang attempt {attempt} bind failure ({exc}); retrying with new ports", flush=True)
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
            service = SglangService(version, path, self.service.url, route_dir=self.service.route_dir,
                                     trace_dir=self.service.trace_dir)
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
            from alvarezgui.model_service import merge_adapter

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
            services[version] = SglangService(version, path, url, spec.get("output_format"),
                                              evaluation=bool(spec.get('eval_id')),
                                              base_memory_profile=spec.get('base_memory_profile'),
                                              trace_dir=Path(spec['trace_dir']) if spec.get('trace_dir') else None,
                                              route_dir=Path(spec['route_dir']) if spec.get('route_dir') else None)
            print(f"serving {version} from {path} via sglang at {url}", flush=True)
        if hf:
            service = PolicyModelService(_static_resolver(hf), max_loaded=len(hf),
                                         output_format=spec.get("output_format"), evaluation=bool(spec.get('eval_id')),
                                         base_memory_profile=spec.get('base_memory_profile'))
            for version in hf:
                service.load(version)  # No trial should wait for a checkpoint load.
                services[version] = service
            print(f"serving {sorted(hf)} via HF", flush=True)
    except Exception:
        (work / "FAILED").write_text(traceback.format_exc() + "\n(see sglang.log)\n")
        stop()

    def watch(process: subprocess.Popen) -> None:
        status = process.wait()
        if status < 0:
            # Killed by a signal (OOM killer, node reclaim; eval_0c4cbfed lost 86 trials to a -9): exit as a
            # signal so the pod script restarts the container; MAX_CONTAINER_RESTARTS still bounds a repeat.
            print(f"sglang killed by signal {-status}; restarting the container", flush=True)
            os._exit(128 - status)
        (work / "FAILED").write_text(f"sglang exited with status {status}; see sglang.log\n")
        os._exit(1)

    for process in current:
        threading.Thread(target=watch, args=(process,), daemon=True).start()
    service = next(iter(services.values())) if len(services) == 1 else Dispatcher(services)
    if resident:
        if not isinstance(service, SglangService):
            (work / "FAILED").write_text("a resident rollout service needs exactly one sglang model\n")
            stop()
        service = ResidentService(service)
        threading.Thread(target=watch_swaps, args=(work, service), daemon=True).start()
    # A pod takes a free port and publishes it in ready.json.
    serve(service, "0.0.0.0", 0,  # type: ignore[arg-type]
          token=(work / "token").read_text().strip(), ready_file=work / "ready.json",
          public_deployment=spec.get("public_deployment", False))
