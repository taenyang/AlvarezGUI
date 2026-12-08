from __future__ import annotations

import base64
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
from alvarezgui.sokoban import ACTIONS
from alvarezgui.policy_output import (MAX_TOKENS, OUTPUT_FORMATS, history_steps, parse_policy_output,
                                      policy_history_outcomes, policy_instruction, recent)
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


def service_instruction(instruction: str) -> str:
    """The exact user prompt the policy sees; training rows must reuse it verbatim."""
    return policy_instruction(instruction)


def token_entropies(torch: Any, logits: Any) -> Any:
    """Entropy in nats of each row's next-token distribution; filtered (-inf) tokens contribute 0."""
    return torch.special.entr(torch.softmax(logits.float(), dim=-1)).sum(dim=-1)


def _parse_action(raw_output: str, output_format: str = "action-v1") -> dict[str, Any]:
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
        return parse_policy_output(json.dumps(value), output_format)
    except (TypeError, ValueError) as exc:
        raise InvalidActionOutputError(
            "model output did not contain a valid Android action; "
            f"raw_output_preview={raw_output[:160]!r}") from exc


Resolver = Callable[[str], str]
Loader = Callable[[str], tuple[Any, Any, Any]]


def _has_routed_direction_head(config: dict[str, Any]) -> bool:
    return bool(config.get("direction") and config.get("visual_views") == "task-routed"
                and config.get("head_views", {}).get("direction") == "board-crop")


def load_pretrained(model_path: str) -> tuple[Any, Any, Any]:
    try:
        import torch
        from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor
    except ImportError as exc:
        raise ModelServiceDependencyError(
            "real model serving requires torch, torchvision and transformers>=5.18"
        ) from exc
    checkpoint = Path(model_path)
    policy_path = checkpoint / "policy_config.json"
    policy = json.loads(policy_path.read_text(encoding="utf-8")) if policy_path.is_file() else {}
    perception_config_path = checkpoint / "perception_config.json"
    perception_config = (
        json.loads(perception_config_path.read_text(encoding="utf-8"))
        if perception_config_path.is_file() else {}
    )
    perception = policy.get("inference_mode") == "perception_direction" or (
        not policy and _has_routed_direction_head(perception_config)
    )
    adapter = checkpoint / "adapter_config.json"
    base_path = model_path
    if perception:
        base_path = policy.get("base_model") or perception_config.get("base_model")
        if not isinstance(base_path, str) or not Path(base_path).is_dir():
            raise ValueError("perception checkpoint requires its existing local base model")
    elif adapter.is_file():
        from peft import PeftConfig

        base_path = PeftConfig.from_pretrained(model_path).base_model_name_or_path
        if not base_path or not Path(base_path).is_dir():
            raise ValueError("adapter requires its existing local base model")
    family = model_family(AutoConfig.from_pretrained(base_path))  # Reject unknown architectures before loading.
    processor = AutoProcessor.from_pretrained(base_path if perception else model_path)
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
    ) -> None:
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
        self.perception_heads: dict[str, Any] = {}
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
        perception_config_path = checkpoint / "perception_config.json"
        perception_config = (
            json.loads(perception_config_path.read_text(encoding="utf-8"))
            if perception_config_path.is_file() else {}
        )
        inference_mode = policy.get("inference_mode")
        if inference_mode is None and not policy and _has_routed_direction_head(perception_config):
            inference_mode = "perception_direction"
        if inference_mode not in (None, "perception_direction"):
            raise ValueError("unsupported checkpoint inference mode")
        visual_views = policy.get("visual_views", "full")
        if visual_views not in ("full", "full+board-crop"):
            raise ValueError("unsupported checkpoint visual views")
        max_tokens = policy.get("max_tokens", MAX_TOKENS[output_format])
        if type(max_tokens) is not int or not 1 <= max_tokens <= 4096:
            raise ValueError("invalid checkpoint token budget")
        while len(self.models) >= self.max_loaded:
            self._evict()
        model, processor, self.torch = self.loader(path)
        if inference_mode == "perception_direction":
            perception_config_path = Path(path) / "perception_config.json"
            perception_config = json.loads(perception_config_path.read_text(encoding="utf-8"))
            if not _has_routed_direction_head(perception_config):
                raise ValueError("perception checkpoint must contain a task-routed direction head")
            heads = self._load_perception_heads(path, self.torch)
            if "direction" not in heads:
                raise ValueError("perception checkpoint has no direction head")
            heads.to(model.device)
            self.perception_heads[version] = heads
        self.models[version] = (model, processor)
        self.policy_configs[version] = {
            "output_format": output_format,
            "max_tokens": max_tokens,
            "inference_mode": inference_mode,
            "visual_views": visual_views,
            "history_steps": history_steps(policy),
            "history_outcomes": policy_history_outcomes(policy),
        }
        return model, processor

    @staticmethod
    def _load_perception_heads(path: str, torch: Any) -> Any:
        from alvarezgui.policy_training import load_perception_head

        return load_perception_head(path, torch)

    def _clear(self, version: str) -> None:
        self.models.pop(version)
        self.policy_configs.pop(version, None)
        self.perception_heads.pop(version, None)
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
            output_format = policy["output_format"]
            entropy = None
            if policy["inference_mode"] == "perception_direction":
                direction = self._predict_direction(request.model_version, model, processor, image, request)
                raw_output = json.dumps(ACTIONS[direction], separators=(",", ":"))
            else:
                images = [image]
                if policy["visual_views"] == "full+board-crop":
                    from alvarezgui.policy_training import _board_crop_image

                    images.append(_board_crop_image(image))
                content = [{"type": "image", "image": value} for value in images]
                history = recent(request.history, policy["history_steps"])
                content.append({"type": "text",
                                "text": policy_instruction(request.instruction, output_format, history, request.hint,
                                                          history_outcomes=policy["history_outcomes"])})
                messages = [{"role": "user", "content": content}]
                if request.max_tokens is None:
                    request = request.model_copy(update={"max_tokens": policy["max_tokens"]})
                raw_output, entropy = self._generate(model, processor, messages, request)
        self.requests += 1
        try:
            action = _parse_action(raw_output, output_format)
        except (InvalidActionOutputError, ValueError, TypeError) as exc:
            self.rejected += 1
            raise InvalidActionOutputError(
                f"invalid {output_format} output; raw_output_preview={raw_output[:160]!r}",
                raw_output=raw_output[:16000], output_format=output_format,
            ) from exc
        latency_ms = max(0, round((time.monotonic() - started) * 1000))
        self.latencies.append(latency_ms)
        return InferenceResponse(
            request_id=request.request_id,
            action=action,
            raw_output=raw_output,
            model_version=request.model_version,
            latency_ms=latency_ms,
            output_format=output_format,
            entropy=entropy,
        )

    def _predict_direction(
        self,
        version: str,
        model: Any,
        processor: Any,
        image: Any,
        request: InferenceRequest,
    ) -> str:
        from alvarezgui.policy_training import DIRECTIONS, _perception_head_features

        row = {
            "image": "",
            "conversations": [
                {"role": "user", "content": policy_instruction(request.instruction, "action-v1")},
                {"role": "assistant", "content": ""},
            ],
        }
        with self.torch.inference_mode():
            features = _perception_head_features(
                model,
                processor,
                row,
                self.torch,
                model.device,
                ("direction",),
                image=image,
                multiview=True,
                task_views=True,
            )
            prediction = self.perception_heads[version]["direction"](features["direction"])
        return DIRECTIONS[int(prediction.argmax(dim=-1).item())]

    def _generate(self, model: Any, processor: Any, messages: list[dict[str, Any]],
                  request: InferenceRequest) -> tuple[str, float | None]:
        """Returns the decoded output and its mean per-token sampling entropy (nats)."""
        family = model_family(model.config)
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            **family.chat_template_kwargs,
        ).to(model.device)
        generation_args: dict[str, Any] = {
            "max_new_tokens": request.max_tokens,
            **family.generate_kwargs,
            "do_sample": request.temperature > 0,
        }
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
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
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
                              "output_format": exc.output_format})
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


def serve(service: PolicyModelService, host: str, port: int, *, token: str | None = None,
          ready_file: Path | None = None) -> None:
    """``token`` guards every POST (needed off loopback); ``ready_file`` receives the bound port."""
    server = _ModelServer((host, port), _Handler)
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
