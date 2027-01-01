from __future__ import annotations

import base64
import errno
import gc
import hmac
import json
import math
import os
import shutil
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse
from urllib.request import Request, urlopen

from alvarezgui.action import COORDINATE_SPACE
from alvarezgui.model_families import model_family
from alvarezgui import working_memory as wm, transition as tr, native_tools as nt
from alvarezgui.policy_output import (FORMAT_ACTION_SPACES, MAX_HISTORY, MAX_TOKENS, OUTPUT_FORMATS, THOUGHT_FORMATS,
                                      format_for, history_steps, parse_policy_output,
                                      policy_history_outcomes, policy_instruction, recent)
from alvarezgui.v7_audit import DecisionAudit
from alvarezgui.model import (
    InferenceRequest,
    InferenceResponse,
    InvalidActionOutputError,
    ModelVersionNotFoundError,
)


class ModelServiceDependencyError(RuntimeError):
    pass


def _read_image(uri: str, timeout: float) -> Any:
    parsed = urlparse(uri)
    if parsed.scheme == "file":
        payload = Path(unquote(parsed.path)).read_bytes()
    elif parsed.scheme in {"http", "https"}:
        request = Request(uri, headers={"Accept": "image/png,image/*"})
        with urlopen(request, timeout=timeout) as response:
            payload = response.read()
    elif parsed.scheme == "data":
        header, encoded = uri.split(",", 1)
        if ";base64" not in header:
            raise ValueError("data image URI must use base64")
        payload = base64.b64decode(encoded, validate=True)
    else:
        raise ValueError("image_uri must use file, http, https, or data scheme")
    from PIL import Image

    # The screenshot goes to the model at its own resolution; coordinates are normalized.
    return Image.open(BytesIO(payload)).convert("RGB")


# The screenshot travels inline as a base64 PNG: AndroidWorld's 1080x2400 home screen (wallpaper) is
# 1.35 MB, 1.8 MB encoded. The old 1 MiB cap answered before reading the body, so the client saw a broken
# pipe and the platform reported the model service as unavailable, at step 0 of every AndroidWorld task.
MAX_INFER_BODY = 32 * 1024 * 1024


def check_coordinate_space(policy: dict[str, Any], path: Any) -> None:
    """A fine-tuned checkpoint learned one coordinate convention; serving another would misplace
    every tap. Base models (no policy_config.json) only learn ours from the prompt."""
    if policy and policy.get("coordinate_space") != COORDINATE_SPACE:
        raise ValueError(
            f"checkpoint {path} was trained on {policy.get('coordinate_space', 'pixel-720x1280')} "
            f"coordinates; this service emits {COORDINATE_SPACE}. Retrain it on current data."
        )


def token_entropies(torch: Any, logits: Any) -> Any:
    """Entropy in nats of each row's next-token distribution; filtered (-inf) tokens contribute 0."""
    return torch.special.entr(torch.softmax(logits.float(), dim=-1)).sum(dim=-1)


def _request_format(version: str, policy: dict[str, Any], action_space: str) -> str:
    """The format to prompt and parse in: a base model follows the request's action space within its
    family (thought or not); a trained checkpoint only serves the action space it learned."""
    output_format = policy["output_format"]
    if FORMAT_ACTION_SPACES[output_format] == action_space:
        return output_format
    if policy["trained"] or output_format in wm.FORMATS:  # A wiring error, not a model output: serving answers 400, never a retry.
        raise ValueError(f"{version} was trained on {output_format}; it cannot act in the "
                         f"{action_space} action space")
    return format_for(action_space, output_format in THOUGHT_FORMATS)


def _parse_action(raw_output: str, output_format: str = "action-v1", *,
                  memory_profile: str | None = None, allow_open_app: bool = False) -> dict[str, Any]:
    decoder = json.JSONDecoder()
    stripped = raw_output.strip()
    # Exactly one JSON object may carry leading prose ("Next action: {...}"). Two or more top-level objects
    # (a degenerate policy emitting a whole action list) are invalid: the trainer's strict parse_policy_output
    # rejects the raw text, so serving must not rescue the last object and execute it — that step would train
    # as a rejected row and fail the round (run_dr_grpo_…-160913 round 1, line 1139).
    start = stripped.find("{")
    if start < 0:
        raise InvalidActionOutputError(
            "model output did not contain a valid Android action; "
            f"raw_output_preview={raw_output[:160]!r}")
    candidate = stripped[start:]
    try:
        value, end = decoder.raw_decode(candidate)
    except json.JSONDecodeError as exc:
        raise InvalidActionOutputError(
            "model output did not contain a valid Android action; "
            f"raw_output_preview={raw_output[:160]!r}") from exc
    if candidate[end:].strip():
        raise InvalidActionOutputError(
            "model output must be exactly one JSON object (extra data after the action); "
            f"raw_output_preview={raw_output[:160]!r}")
    try:
        # Same rule as training rows (parse_policy_output): "360" or 360.0 is not an integer coordinate,
        # so a rollout never executes an output the trainer would reject.
        if isinstance(value, dict) and any(
                key in value and type(value[key]) is not int
                for key in ("x", "y", "x1", "y1", "x2", "y2", "duration_ms")):
            raise ValueError("non-integer coordinate")
        # One parser for both formats: it enforces the thought a thought checkpoint must emit and
        # rejects one from an action-v1 checkpoint, so neither can silently serve the other's shape.
        return parse_policy_output(raw_output if output_format in wm.FORMATS else json.dumps(value), output_format,
                                   memory_profile=memory_profile, allow_open_app=allow_open_app)
    except (TypeError, ValueError) as exc:
        raise InvalidActionOutputError(
            "model output did not contain a valid Android action; "
            f"raw_output_preview={raw_output[:160]!r}") from exc


def legacy_memory_marker(policy: dict) -> bool:
    """Validate the legacy v3 marker for archive/continuation checks. It never enables hints."""
    mode = policy.get('eval_memory_compat')
    if mode is None:
        return False
    if (mode != 'flat-set-v1' or policy.get('memory_profile') != wm.GATED
            or policy.get('output_format') != wm.FORMAT):
        raise ValueError('flat-set-v1 requires structured-v3')
    return True


def serving_input(request: InferenceRequest, fmt: str, *, evaluation: bool, history_steps: int,
                  history_outcomes: bool, memory_profile: str | None, max_tokens: int | None) -> tuple[str, int]:
    """Share the same evaluation policy across HF and SGLang, independent of checkpoint defaults."""
    if evaluation:
        history_steps = MAX_HISTORY
        history_outcomes = False
        budget = MAX_TOKENS[fmt]
    else:
        budget = request.max_tokens or max_tokens or MAX_TOKENS[fmt]
    if fmt in wm.FORMATS:
        budget = min(budget, MAX_TOKENS[fmt])
    prompt = policy_instruction(
        request.instruction, fmt, recent(request.history, history_steps), None if evaluation else request.hint,
        history_outcomes=history_outcomes, memory=request.memory, memory_profile=memory_profile,
        allow_open_app=request.allow_open_app, allow_ask_user=request.allow_ask_user and fmt == nt.DESKTOP,
    )
    return prompt, budget


def parse_served_action(raw: str, fmt: str, request: InferenceRequest, profile: str | None,
                        tokenizer: Any, *, evaluation: bool = False,
                        audit: DecisionAudit | None = None) -> tuple[dict, bool]:
    """Keep the original completion for auditing and the token limit. Never repair actions."""
    if evaluation and fmt in nt.SPACES:
        audit = audit or DecisionAudit()
    else:
        audit = None
    if evaluation or fmt in nt.SPACES:
        # Parse the entire response, including duplicate keys and any leading prose.
        action = parse_policy_output(raw, fmt, memory_profile=profile, audit=audit, allow_open_app=request.allow_open_app,
                                     allow_ask_user=request.allow_ask_user and fmt == nt.DESKTOP)
    else:
        action = _parse_action(raw, fmt, memory_profile=profile, allow_open_app=getattr(request, 'allow_open_app', False))
    if fmt not in wm.FORMATS:
        return action, False
    if fmt in nt.VISUAL:
        if audit:
            audit.start('decision')
        tr.validate(action['transition'], first=not request.history, warnings=[] if audit else None)
        if audit:
            audit.start('memory')
    # Keep the wire text and sampled tokens untouched; consumers only see validated operations.
    update = action['memory_update']
    delta = wm.decode_update(request.memory, update, profile, fmt=fmt)
    after = wm.apply(request.memory, delta, profile=profile, fmt=fmt)
    if audit:
        wm.check_tokens(after, tokenizer)
        audit.passed()
        if action['type'] in nt.TERMINAL:
            audit.start('terminal')
            nt.check_finish(action, fmt, request.instruction, after)
            audit.passed()
        audit.start('budget')
        wm.check_completion(raw, tokenizer, fmt)
    else:
        if fmt in nt.SPACES:
            nt.check_finish(action, fmt, request.instruction, after)
        wm.check_tokens(after, tokenizer, raw, output_format=fmt)
    action['memory_update'] = delta
    return action, profile == wm.GATED and delta is not update


Resolver = Callable[[str], str]
Loader = Callable[[str], tuple[Any, Any, Any]]


def load_pretrained(model_path: str) -> tuple[Any, Any, Any]:
    try:
        import torch
        from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor
    except ImportError as exc:
        raise ModelServiceDependencyError(
            "real model serving requires torch, torchvision and transformers>=5.18"
        ) from exc
    checkpoint = Path(model_path)
    adapter = checkpoint / "adapter_config.json"
    base_path = model_path
    if adapter.is_file():
        from peft import PeftConfig

        base_path = PeftConfig.from_pretrained(model_path).base_model_name_or_path
        if not base_path or not Path(base_path).is_dir():
            raise ValueError("adapter requires its existing local base model")
    family = model_family(AutoConfig.from_pretrained(base_path))  # Reject unknown architectures before loading.
    processor = AutoProcessor.from_pretrained(model_path)
    model = AutoModelForImageTextToText.from_pretrained(
        base_path,
        torch_dtype="auto",
        device_map="auto",
    )
    if family.prepare_model is not None:
        family.prepare_model(model)
    if adapter.is_file():
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, model_path, is_trainable=False,
                                          autocast_adapter_dtype=True)
        # BF16 merging can change outputs: opt in only checkpoints validated for serving.
        if str(Path(model_path).resolve()) in os.environ.get("ALVAREZ_MERGE_ADAPTER_PATHS", "").split(os.pathsep):
            model = model.merge_and_unload(safe_merge=True)
    model.eval()
    return model, processor, torch


def merge_adapter(checkpoint: Path, output: Path) -> None:
    """Save a LoRA checkpoint merged into its base model as full weights at ``output``.

    Loads like ``load_pretrained`` (base dtype, FP32 adapter) but on CPU, so a serving GPU is not needed.
    BF16 rounding of the merged update can change outputs (it did for tiny4): compare the merged model
    with the adapter before training or serving from it.
    """
    from peft import PeftConfig, PeftModel
    from transformers import AutoConfig, AutoModelForImageTextToText

    base_path = PeftConfig.from_pretrained(str(checkpoint)).base_model_name_or_path
    if not base_path or not Path(base_path).is_dir():
        raise ValueError("adapter requires its existing local base model")
    model_family(AutoConfig.from_pretrained(base_path))  # Reject unknown architectures before loading.
    model = AutoModelForImageTextToText.from_pretrained(base_path, torch_dtype="auto")
    model = PeftModel.from_pretrained(model, str(checkpoint), autocast_adapter_dtype=True)
    model = model.merge_and_unload(safe_merge=True)
    pending = output.with_name(output.name + ".tmp")
    shutil.rmtree(pending, ignore_errors=True)
    # Processor, chat template and policy_config (output format, visual views) carry over byte for byte.
    shutil.copytree(checkpoint, pending, ignore=shutil.ignore_patterns("adapter_*", "README.md", "metrics.json"))
    # Small shards like the official weights (~3 GB): sglang loads shards in parallel threads and a CFS stream
    # is slow alone, so the 2 x 33 GB default took 7-13 min per pod start and per RL round (WORKLOG 12-07).
    model.save_pretrained(pending, safe_serialization=True, max_shard_size="5GB")
    policy_path = pending / "policy_config.json"
    policy = json.loads(policy_path.read_text(encoding="utf-8")) if policy_path.is_file() else {}
    policy_path.write_text(json.dumps({**policy, "finetuning_method": "full", "merged_from": str(checkpoint)},
                                      indent=2), encoding="utf-8")
    pending.rename(output)


class PolicyModelService:
    """Serves several checkpoints, loading on demand and evicting the least recently used."""

    def __init__(
        self,
        resolver: Resolver,
        max_loaded: int = 2,
        loader: Loader = load_pretrained,
        output_format: str | None = None,
        *, evaluation: bool = False, base_memory_profile: str | None = None,
    ) -> None:
        self.evaluation = evaluation
        self.base_memory_profile = base_memory_profile
        if max_loaded < 1:
            raise ValueError("max_loaded must be at least 1")
        if output_format is not None and output_format not in OUTPUT_FORMATS:
            raise ValueError(f"unsupported output format: {output_format!r}")
        # Only meaningful for base models, which learn the format from the prompt; a checkpoint keeps
        # the format it was trained on (enforced in _model).
        self.forced_output_format = output_format
        self.resolver = resolver
        self.max_loaded = max_loaded
        self.loader = loader
        self.models: OrderedDict[str, tuple[Any, Any]] = OrderedDict()
        self.policy_configs: dict[str, dict[str, Any]] = {}
        self.disabled_versions: set[str] = set()
        self.torch: Any = None
        self.generation_lock = threading.Lock()
        self.waiting = 0
        self.requests = 0
        self.rejected = 0
        self.latencies: deque[int] = deque(maxlen=200)

    @classmethod
    def load_checkpoint(cls, model_path: str | Path, model_version: str) -> "PolicyModelService":
        service = cls(_static_resolver({model_version: str(model_path)}), max_loaded=1)
        with service.generation_lock:
            service._model(model_version)
        return service

    def _model(self, version: str) -> tuple[Any, Any]:
        """Caller must hold generation_lock."""
        if version in self.disabled_versions:
            raise ModelVersionNotFoundError(f"model version is offline: {version}")
        if version in self.models:
            self.models.move_to_end(version)
            return self.models[version]
        path = self.resolver(version)
        checkpoint = Path(path)
        policy_path = checkpoint / "policy_config.json"
        policy = json.loads(policy_path.read_text()) if policy_path.is_file() else {}
        output_format = policy.get("output_format", self.forced_output_format or "action-v1")
        if output_format not in OUTPUT_FORMATS:
            raise ValueError("unsupported checkpoint output format")
        if self.forced_output_format and output_format != self.forced_output_format:
            raise ValueError(f"checkpoint {path} was trained on {output_format}; "
                             f"cannot serve {self.forced_output_format}")
        check_coordinate_space(policy, path)
        if policy.get("inference_mode") is not None:
            raise ValueError("unsupported checkpoint inference mode")
        nt.validate_checkpoint(policy)
        max_tokens = policy.get("max_tokens", MAX_TOKENS[output_format])
        trained = "output_format" in policy
        if type(max_tokens) is not int or not 1 <= max_tokens <= 4096:
            raise ValueError("invalid checkpoint token budget")
        window = wm.WINDOW if not trained and output_format in wm.FORMATS else history_steps(policy)
        outcomes = policy_history_outcomes(policy)
        legacy_memory_marker(policy)
        profile = policy.get('memory_profile') if trained else self.base_memory_profile
        wm.validate_profile(output_format, profile)
        while len(self.models) >= self.max_loaded:
            self._evict()
        model, processor, self.torch = self.loader(path)
        self.models[version] = (model, processor)
        self.policy_configs[version] = {
            "output_format": output_format,
            "trained": trained,
            # A base model's budget follows the format it is prompted in; a checkpoint keeps its own.
            "max_tokens": max_tokens if "max_tokens" in policy else None,
            "history_steps": window,
            "memory_profile": profile,
            "history_outcomes": outcomes,
        }
        return model, processor

    def _clear(self, version: str) -> None:
        self.models.pop(version)
        self.policy_configs.pop(version, None)
        gc.collect()
        if self.torch is not None and self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()

    def _evict(self) -> None:
        self._clear(next(iter(self.models)))

    def load(self, version: str) -> None:
        with self.generation_lock:
            self.disabled_versions.discard(version)
            self._model(version)

    def unload_all(self) -> list[str]:
        with self.generation_lock:
            versions = list(self.models)
            while self.models:
                self._evict()
        return versions

    def health(self) -> dict[str, Any]:
        latencies = sorted(self.latencies)
        return {
            "loaded_versions": list(self.models),
            "offline_versions": sorted(self.disabled_versions),
            "max_loaded": self.max_loaded,
            "waiting_requests": self.waiting,
            "requests": self.requests,
            "rejected_outputs": self.rejected,
            "latency_p50_ms": latencies[len(latencies) // 2] if latencies else None,
            "latency_p95_ms": latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))] if latencies else None,
        }

    def infer(self, request: InferenceRequest) -> InferenceResponse:
        started = time.monotonic()
        image = _read_image(request.image_uri, request.timeout_ms / 1000)
        self.waiting += 1
        with self.generation_lock:
            self.waiting -= 1
            model, processor = self._model(request.model_version)
            policy = self.policy_configs[request.model_version]
            output_format = _request_format(request.model_version, policy, request.action_space)
            content = [{"type": "image", "image": frame}
                       for frame in nt.serving_views(request, image, output_format, _read_image)]
            if output_format in wm.FORMATS:
                wm.check_tokens(request.memory, processor.tokenizer)
            prompt, budget = serving_input(
                request, output_format, evaluation=self.evaluation, history_steps=policy["history_steps"],
                history_outcomes=policy["history_outcomes"], memory_profile=policy["memory_profile"],
                max_tokens=policy["max_tokens"],
            )
            content.append({"type": "text", "text": prompt})
            messages = [{"role": "user", "content": content}]
            request = request.model_copy(update={"max_tokens": budget})
            raw_output, entropy = self._generate(model, processor, messages, request)
        self.requests += 1
        audit = DecisionAudit() if self.evaluation and output_format in nt.SPACES else None
        try:
            action, normalized = parse_served_action(raw_output, output_format, request, policy.get('memory_profile'),
                                                     getattr(processor, 'tokenizer', None), evaluation=self.evaluation, audit=audit)
        except (InvalidActionOutputError, ValueError, TypeError) as exc:
            self.rejected += 1
            raise InvalidActionOutputError(
                f"invalid {output_format} output; raw_output_preview={raw_output[:160]!r}",
                raw_output=raw_output[:16000], output_format=output_format,
                v7_audit=audit.report(rejected=True) if audit else None,
            ) from exc
        latency_ms = max(0, round((time.monotonic() - started) * 1000))
        self.latencies.append(latency_ms)
        return InferenceResponse(
            request_id=request.request_id,
            action=action,
            raw_output=raw_output,
            memory_normalized=normalized,
            v7_audit=audit.report() if audit else None,
            model_version=request.model_version,
            latency_ms=latency_ms,
            output_format=output_format,
            entropy=entropy,
        )

    def _generate(self, model: Any, processor: Any, messages: list[dict[str, Any]],
                  request: InferenceRequest) -> tuple[str, float | None]:
        """Returns the decoded output and its mean per-token sampling entropy (nats)."""
        family = model_family(model.config)
        template = family.chat_template_kwargs
        fmt = self.policy_configs.get(request.model_version, {}).get('output_format')
        if fmt in nt.SPACES:
            nt.check_family(family)
            template = {**template, 'tools': nt.definitions(fmt, request.allow_open_app, nt.needs_answer(fmt, request.instruction), request.allow_ask_user)}
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            **template,
        ).to(model.device)
        generation_args: dict[str, Any] = {
            "max_new_tokens": request.max_tokens,
            **family.generate_kwargs,
            "do_sample": request.temperature > 0,
        }
        if fmt in nt.SPACES:
            from alvarezgui.tool_grammar import grammar
            try:
                import xgrammar as xgr
                from xgrammar.contrib.hf import LogitsProcessor
            except ImportError as exc:
                raise ModelServiceDependencyError('V7 HF decoding requires xgrammar') from exc
            # Per checkpoint, evicted with the policy. Matchers must never cross requests.
            policy = self.policy_configs[request.model_version]
            if '_grammar_compiler' not in policy:
                info = xgr.TokenizerInfo.from_huggingface(processor.tokenizer,
                                                          vocab_size=model.config.text_config.vocab_size)
                policy['_grammar_compiler'] = xgr.GrammarCompiler(info)
            compiled = policy['_grammar_compiler'].compile_grammar(
                grammar(fmt, request.allow_open_app, not request.history, nt.needs_answer(fmt, request.instruction), request.allow_ask_user))
            generation_args['logits_processor'] = [LogitsProcessor(compiled)]
        if request.temperature > 0:
            generation_args["temperature"] = request.temperature
            if request.seed is not None:
                self.torch.manual_seed(request.seed)
        with self.torch.inference_mode():
            generated = model.generate(**inputs, **generation_args, output_scores=True, return_dict_in_generate=True)
            # Scores are what each token was drawn from: after temperature, top-k/top-p and other processors.
            # Per step, so a 512-token plan never materializes a (tokens, vocab) softmax.
            entropy = (float(sum(token_entropies(self.torch, step).sum() for step in generated.scores))
                       / len(generated.scores) if generated.scores else None)
        trimmed = [
            output_ids[len(input_ids) :]
            for input_ids, output_ids in zip(inputs.input_ids, generated.sequences)
        ]
        text = processor.batch_decode(
            trimmed,
            skip_special_tokens=fmt not in nt.SPACES,
            clean_up_tokenization_spaces=False,
        )[0]
        if fmt in nt.SPACES:
            text = text.removesuffix('<|im_end|>')
        return text, entropy if entropy is not None and math.isfinite(entropy) else None


def _static_resolver(paths: dict[str, str]) -> Resolver:
    def resolve(version: str) -> str:
        if version not in paths:
            raise ModelVersionNotFoundError(version)
        return paths[version]

    return resolve


class _Handler(BaseHTTPRequestHandler):
    server: "_ModelServer"

    def log_message(self, *_: object) -> None:
        return

    def _reply(self, status: int, body: dict[str, Any]) -> None:
        payload = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def _authorized(self) -> bool:
        token = self.server.token
        if token and not hmac.compare_digest(self.headers.get("Authorization", ""), f"Bearer {token}"):
            self._reply(401, {"detail": "authentication required"})
            return False
        return True

    def do_GET(self) -> None:
        if not self._authorized():
            return
        if self.path != "/health":
            self._reply(404, {"detail": "not found"})
            return
        self._reply(200, self.server.service.health())

    def do_POST(self) -> None:
        if not self._authorized():
            return
        if self.path != "/internal/v1/model/infer":
            self._reply(404, {"detail": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_INFER_BODY:
                raise ValueError("invalid request body")
            request = InferenceRequest.model_validate(json.loads(self.rfile.read(length)))
            response = self.server.service.infer(request)
            self._reply(200, response.model_dump(mode="json"))
        except ModelVersionNotFoundError:
            self._reply(404, {"detail": "model version not found"})
        except InvalidActionOutputError as exc:
            self._reply(422, {"detail": str(exc), "raw_output": exc.raw_output,
                              "output_format": exc.output_format,
                              **({"v7_audit": exc.v7_audit} if exc.v7_audit else {}),
                              **({'rollout_trace': exc.rollout_trace.model_dump()} if exc.rollout_trace else {})})
        except TimeoutError:
            self._reply(504, {"detail": "inference timeout"})
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            self._reply(400, {"detail": str(exc)})
        except Exception as exc:
            self._reply(503, {"detail": f"model unavailable: {exc}"})


class _ModelServer(ThreadingHTTPServer):
    service: PolicyModelService
    token: str | None = None
    # socketserver's default backlog of 5 overflows under 16+ concurrent clients (sglang adapter); with
    # SYN cookies the client's connect succeeds and its first send gets "Connection reset by peer".
    request_queue_size = 256


def _bind_public_server(host: str) -> _ModelServer:
    # Bind directly: a probe followed by a second bind races other host-network pods.
    first, last = 8577, 8999
    for port in range(first, last + 1):
        try:
            return _ModelServer((host, port), _Handler)
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
    raise OSError(errno.EADDRINUSE, f"No free H800 model API port in {first}-{last}")


def serve(service: PolicyModelService, host: str, port: int, *, token: str | None = None,
          ready_file: Path | None = None, public_deployment: bool = False) -> None:
    """``token`` guards every POST (needed off loopback); ``ready_file`` receives the bound port."""
    server = _bind_public_server(host) if public_deployment else _ModelServer((host, port), _Handler)
    server.service = service
    server.token = token
    if ready_file is not None:
        pending = ready_file.with_name(ready_file.name + ".tmp")
        pending.write_text(json.dumps({"port": server.server_address[1]}))
        pending.replace(ready_file)
    try:
        server.serve_forever()
    finally:
        server.server_close()
