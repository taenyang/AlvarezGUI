"""Full prompt + decode MoE route replay for the verified Qwen3.5 MoE layout."""
from __future__ import annotations

import base64
import hashlib
import json
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any

LAYERS, EXPERTS, TOP_K = 40, 256, 8


class RouteReplayError(ValueError):
    """Permanent mismatch: restarting a worker on the same trace cannot fix it."""


def check_config(config: dict) -> None:
    text = config.get('text_config', {})
    if (config.get('model_type') != 'qwen3_5_moe' or
            (text.get('num_hidden_layers'), text.get('num_experts'), text.get('num_experts_per_tok'))
            != (LAYERS, EXPERTS, TOP_K)):
        raise RouteReplayError('route_replay requires qwen3_5_moe with 40 layers, 256 experts and top-8 routing')


def _key(digest: str, prompt: list[int], tokens: list[int], data: bytes) -> str:
    # Bind the payload to the *tokenized* prompt (including image placeholders), image and answer.
    h = hashlib.sha256(json.dumps(['r3-v1', digest, prompt, tokens], separators=(',', ':')).encode())
    h.update(data)
    return h.hexdigest()


def save_routes(directory: Path, trace: Any, prompt: list[int], encoded: str) -> str:
    import numpy as np

    if not isinstance(prompt, list) or not prompt or any(type(x) is not int or x < 0 for x in prompt):
        raise RouteReplayError('missing or invalid SGLang prompt token IDs')
    count = (len(prompt) + len(trace.token_ids) - 1) * LAYERS * TOP_K
    if not isinstance(encoded, str) or len(encoded) != 4 * ((4 * count + 2) // 3):
        raise RouteReplayError('missing or misaligned SGLang routed experts')
    raw = base64.b64decode(encoded, validate=True)
    if len(raw) != count * 4:
        raise RouteReplayError('incorrect routed expert byte count')
    ids = np.frombuffer(raw, dtype='<i4').reshape(-1, TOP_K)
    if ids.min() < 0 or ids.max() >= EXPERTS or (np.diff(np.sort(ids, axis=-1), axis=-1) == 0).any():
        raise RouteReplayError('out-of-range or duplicate routed experts')
    data = ids.astype('uint8').tobytes()
    key = _key(trace.input_digest, prompt, trace.token_ids, data)
    _atomic_write(directory, key, data)
    return key


def _atomic_write(directory: Path, key: str, data: bytes) -> None:
    directory.mkdir(mode=0o700, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
        pending = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            pending.replace(directory / key)
        finally:
            pending.unlink(missing_ok=True)


def _trace_name(version: str, request_id: str, raw: str) -> str:
    # Retries may reuse an episode-step ID with a different sampled answer.
    return hashlib.sha256(json.dumps([version, request_id, raw]).encode()).hexdigest()


def save_trace(directory: Path, version: str, request_id: str, raw: str, trace: Any) -> None:
    _atomic_write(directory, _trace_name(version, request_id, raw), trace.model_dump_json().encode())


def attach_traces(directory: Path, version: str, rows: list[dict]) -> None:
    from alvarezgui.model import RolloutTrace

    for row in rows:
        request_id = f"{row['episode_id']}-{row['step_id']}"
        name = _trace_name(version, request_id, row['conversations'][-1]['content'])
        try:
            trace = RolloutTrace.parse_optional(json.loads((directory / name).read_bytes()))
        except (FileNotFoundError, ValueError) as exc:
            raise RouteReplayError(f'missing or corrupt rollout trace: {request_id}') from exc
        if not trace:
            raise RouteReplayError(f'invalid rollout trace: {request_id}')
        row['rollout_trace'] = trace.model_dump(exclude_none=True)


def load_routes(directory: Path, row: dict, inputs: Any, labels: Any) -> Any:
    import torch
    from alvarezgui.model import RolloutTrace

    trace = RolloutTrace.parse_optional(row.get('rollout_trace'))
    if (not trace or not re.fullmatch('[0-9a-f]{64}', trace.route_key or '')
            or trace.input_digest != row.get('_input_digest') or not row.get('_tokens_match')):
        raise RouteReplayError('route_replay requires matching input, completion and route trace')
    if inputs.shape != labels.shape or labels.ndim != 2 or labels.shape[0] != 1:
        raise RouteReplayError('route_replay requires one unpadded sequence')
    positions_with_loss = (labels[0] != -100).nonzero()
    if not len(positions_with_loss):
        raise RouteReplayError('route_replay missing completion labels')
    p = int(positions_with_loss[0, 0])
    n = len(trace.token_ids)
    if (not p or inputs[0, p:p+n].tolist() != trace.token_ids or
            labels[0, p:p+n].tolist() != trace.token_ids):
        raise RouteReplayError('route_replay completion is not contiguous')
    positions = p + n - 1  # Last sampled token (normally EOS) and template suffix were never routed.
    try:
        data = (directory / trace.route_key).read_bytes()
    except FileNotFoundError as exc:
        raise RouteReplayError('route_replay missing route file') from exc
    if (len(data) != positions * LAYERS * TOP_K or
            _key(trace.input_digest, inputs[0, :p].tolist(), trace.token_ids, data) != trace.route_key):
        raise RouteReplayError('route_replay token alignment or route checksum mismatch')
    return torch.frombuffer(bytearray(data), dtype=torch.uint8).view(positions, LAYERS, TOP_K)


def _replay_gate(output: tuple, target: Any, length: int) -> tuple:
    import torch

    logits, scores, indices = output
    n = target.shape[0]
    if (logits.shape != (length, EXPERTS) or indices.shape != (length, TOP_K)
            or scores.shape != indices.shape or n > length):
        raise RouteReplayError('unexpected MoE router output shape')
    # Match HF FP32 normalization. Only IDs are fixed; gradients still flow through today's router.
    raw = torch.softmax(logits[:n], dim=-1, dtype=torch.float32).gather(1, target)
    weights = (raw / raw.sum(-1, keepdim=True)).to(scores.dtype)
    return logits, torch.cat((weights, scores[n:])), torch.cat((target, indices[n:]))


@contextmanager
def replay(model: Any, directory: Path, row: dict, inputs: Any, labels: Any):
    """Keep these hooks alive through backward: checkpointing calls gates again in reverse order."""
    routes = load_routes(directory, row, inputs, labels)
    base = model.get_base_model() if hasattr(model, 'get_base_model') else model
    layers = base.model.language_model.layers
    if len(layers) != LAYERS:
        raise RouteReplayError('unexpected route_replay layer count')
    devices, handles, seen = {}, [], set()

    def hook(layer):
        def apply(module, args, output):
            device = output[0].device
            if device not in devices:
                devices[device] = routes.to(device=device).long()
            seen.add(layer)
            return _replay_gate(output, devices[device][:, layer], inputs.shape[1])
        return apply

    try:
        for i, layer in enumerate(layers):
            handles.append(layer.mlp.gate.register_forward_hook(hook(i)))
        yield
        if len(seen) != LAYERS:
            raise RouteReplayError('route_replay did not visit all MoE gates')
    finally:
        for handle in handles:
            handle.remove()
