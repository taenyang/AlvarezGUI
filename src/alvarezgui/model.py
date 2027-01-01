from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Annotated, Any, Literal, Protocol

from pydantic import BaseModel, Field

from alvarezgui.action import validate_action
from alvarezgui.policy_output import OutputFormat


class InferenceRequest(BaseModel):
    request_id: str = Field(min_length=1)
    model_version: str = Field(min_length=1)
    instruction: str = Field(min_length=1)
    image_uri: str = Field(min_length=1)
    history_image_uris: list[str] = Field(default_factory=list, max_length=2)
    ui_tree_uri: str | None = None
    # This episode's previous actions, oldest first (at most MAX_HISTORY); each checkpoint uses its last history_steps.
    history: list[dict[str, Any]] = Field(default_factory=list, max_length=16)
    memory: dict[str, str] = Field(default_factory=dict)
    # Set only when re-asking after a rejected output: appended to the prompt so a greedy retry can differ.
    hint: str | None = Field(default=None, max_length=400)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    seed: int | None = None
    max_tokens: int | None = Field(default=None, ge=1, le=4_096)
    timeout_ms: int = Field(default=30_000, ge=1, le=300_000)
    # Which device the screenshot is from. A base model is prompted in that space's format; a fine-tuned
    # checkpoint must have been trained on it (serving refuses the mismatch instead of mis-acting).
    action_space: Literal["android", "desktop"] = "android"
    allow_open_app: bool = False
    allow_ask_user: bool = False
    trace_rollout: bool = False


def rollout_input_digest(prompt: str, image: Any) -> str:
    """Fingerprint the rendered user message and decoded RGB pixels before model-specific preprocessing."""
    digest = hashlib.sha256(f'{image.size}:{prompt}'.encode())
    digest.update(image.tobytes())
    return digest.hexdigest()


class RolloutTrace(BaseModel):
    route_key: str | None = Field(default=None, pattern=r'^[0-9a-f]{64}$')
    input_digest: str = Field(pattern=r'^[0-9a-f]{64}$')
    token_ids: list[Annotated[int, Field(strict=True, ge=0)]] = Field(min_length=1, max_length=4096)
    logprobs: list[Annotated[float, Field(strict=True, le=0, allow_inf_nan=False)]] = Field(min_length=1, max_length=4096)

    @classmethod
    def parse_optional(cls, data: Any) -> RolloutTrace | None:
        # Unavailable or malformed sampling metadata must not invalidate a usable action.
        try:
            trace = cls.model_validate(data)
        except ValueError:
            return None
        return trace if len(trace.token_ids) == len(trace.logprobs) else None


class InferenceResponse(BaseModel):
    request_id: str
    action: dict[str, Any]
    raw_output: str
    model_version: str
    latency_ms: int = Field(ge=0)
    output_format: OutputFormat = "action-v1"
    # Mean per-token entropy (nats) of the distribution each output token was sampled from.
    entropy: float | None = Field(default=None, ge=0)
    rollout_trace: RolloutTrace | None = None
    memory_normalized: bool = False
    v7_audit: dict[str, Any] | None = None


class ModelError(Exception):
    pass


class ModelUnavailableError(ModelError):
    pass


class ModelVersionNotFoundError(ModelError):
    pass


class InferenceTimeoutError(ModelError):
    pass


class InvalidActionOutputError(ModelError):
    def __init__(self, message: str, *, raw_output: str | None = None,
                 output_format: str | None = None, rollout_trace: RolloutTrace | None = None,
                 v7_audit: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.rollout_trace = rollout_trace
        self.raw_output = raw_output
        self.output_format = output_format
        self.v7_audit = v7_audit


class ModelService(Protocol):
    def infer(self, request: InferenceRequest) -> InferenceResponse: ...


@dataclass(slots=True)
class FakeModelService:
    """Deterministic model boundary for tests and local runs without a model service."""

    supported_versions: set[str] | None = None

    def infer(self, request: InferenceRequest) -> InferenceResponse:
        started = time.monotonic()
        if self.supported_versions is not None and request.model_version not in self.supported_versions:
            raise ModelVersionNotFoundError(request.model_version)
        action = {"type": "terminate", "reason": "fake_model"}
        try:
            action = validate_action(action)
        except ValueError as exc:
            raise InvalidActionOutputError(str(exc)) from exc
        return InferenceResponse(
            request_id=request.request_id,
            action=action,
            raw_output='{"type":"terminate","reason":"fake_model"}',
            model_version=request.model_version,
            latency_ms=max(0, round((time.monotonic() - started) * 1000)),
        )
