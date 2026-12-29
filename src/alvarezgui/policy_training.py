from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import shutil
import time
from collections import defaultdict
from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Iterable

from alvarezgui import working_memory as wm, transition as tr, native_tools as nt, tool_review
from alvarezgui.action import COORDINATE_SPACE
from alvarezgui.sft_plan import BUCKETS, classify, make_plan
from alvarezgui.model import RolloutTrace, rollout_input_digest
from alvarezgui.model_service import _read_image, legacy_memory_marker, token_entropies
from alvarezgui.model_families import QWEN3_5_MOE, ModelFamily, model_family, prepare_model
from alvarezgui.policy_output import MAX_TOKENS as POLICY_MAX_TOKENS
from alvarezgui.node_agent.android_world_tasks import EVAL_SEEDS, parse_app_image
from alvarezgui.policy_output import (THOUGHT_FORMATS, THOUGHT_MAX_WORDS, history_steps, parse_policy_output,
                                      policy_instruction)

POLICY_ALGORITHMS = {"grpo", "dapo", "dr_grpo", "gigpo"}


class DatasetValidationError(ValueError):
    pass


def _action_boundary(content: str) -> int:
    # Only the canonical thought-first export is supported. Decode the JSON value
    # rather than searching for a delimiter which may appear inside escaped text.
    prefix = '{"thought":'
    if not content.startswith(prefix):
        raise DatasetValidationError('action_only requires compact thought-first JSON')
    thought, end = json.JSONDecoder().raw_decode(content, len(prefix))
    for memory_key in (',"memory_update":', ',"memory":'):
        if content.startswith(memory_key, end):
            _, end = json.JSONDecoder().raw_decode(content, end + len(memory_key))
            break
    if not isinstance(thought, str) or not content.startswith(',"type":', end):
        raise DatasetValidationError('action_only requires type immediately after the thought/memory prefix')
    return end


def _validate_protocol(row: dict[str, Any], output_format: str, history_outcomes: bool = False) -> None:
    row_format = row.get("output_format", "action-v1")
    if not isinstance(row_format, str) or row_format not in POLICY_MAX_TOKENS or row_format != output_format:
        raise DatasetValidationError(f"row output_format {row_format!r} does not match {output_format!r}")
    turns = row.get("conversations", [])
    if (not isinstance(turns, list) or len(turns) < 2 or not all(isinstance(turn, dict) for turn in turns)
            or turns[-2].get("role") != "user" or turns[-1].get("role") != "assistant"):
        raise DatasetValidationError("final turns must be user then assistant")
    prompt = turns[-2].get("content")
    if not isinstance(prompt, str) or not prompt.strip():
        raise DatasetValidationError("final user prompt must be non-empty text")
    profile = row.get('memory_profile')
    try:
        wm.validate_profile(output_format, profile)
    except ValueError as exc:
        raise DatasetValidationError(str(exc)) from exc
    instruction = row.get("instruction")
    allow_open_app = row.get('allow_open_app', False)
    if type(allow_open_app) is not bool or (allow_open_app and (
            profile != wm.PATCH or parse_app_image(str(row.get('app_image', ''))) is None)):
        raise DatasetValidationError('open_app requires AndroidWorld V4 Patch')
    if output_format in wm.FORMATS:
        if (not instruction or len(turns) != 2 or not isinstance(row.get('memory'), dict) or history_outcomes
                or row.get('history_steps') != wm.WINDOW or not isinstance(row.get('history'), list)
                or not isinstance(row.get('episode_id'), str) or not row['episode_id']
                or type(row.get('step_id')) is not int or row['step_id'] < 0
                or len(row['history']) != min(wm.WINDOW, row['step_id'])
                or (not row['step_id'] and row['memory'])):
            raise DatasetValidationError('invalid v2 memory or history window')
    elif 'memory' in row or 'memory_update' in row:
        raise DatasetValidationError('memory fields require thought-memory-action-v2')
    if "instruction" in row:
        history = row.get("history", [])
        try:
            expected = (policy_instruction(instruction, output_format, history, history_outcomes=history_outcomes,
                                           memory=row.get("memory"), memory_profile=profile, allow_open_app=allow_open_app)
                        if isinstance(instruction, str) and isinstance(history, list) else None)
        except ValueError:
            expected = None
        if profile == wm.GATED and expected and prompt.endswith(wm.LEGACY_GATED_RULES):
            expected = expected.removesuffix(wm.GATED_RULES) + wm.LEGACY_GATED_RULES
        if prompt != expected:
            raise DatasetValidationError("final user prompt does not match instruction/history/output_format")
    elif "history" in row:
        raise DatasetValidationError("history requires instruction so the prompt can be checked")
    supervision = row.get('sft_supervision', 'full')
    if supervision not in ('full', 'action_only'):
        raise DatasetValidationError('sft_supervision must be full or action_only; never export pending/history_only')
    if supervision == 'action_only' and (output_format not in ('thought-action-v1', wm.FORMAT) or row.get('invalid_output')):
        raise DatasetValidationError('action_only requires a valid Android thought protocol')
    if row.get("invalid_output") is True and isinstance(turns[-1].get("content"), str):
        return  # A rejected rollout output, trained only with its (negative) policy advantage.
    try:
        if output_format not in nt.SPACES and 'tool_calls' in turns[-1]:
            raise ValueError('tool calls require a tool protocol')
        if output_format in nt.SPACES:
            if set(turns[0]) != {'role', 'content'} or 'tools' in row:
                raise ValueError('V7 tools are selected only by the serving policy')
            target = nt.target(row)
            if nt.assistant(target) != turns[-1]:
                raise ValueError('noncanonical V7 assistant message or argument types')
        parsed = parse_policy_output(nt.completion(row), output_format, memory_profile=profile,
                                     allow_open_app=allow_open_app)
        if output_format in wm.FORMATS:
            delta = wm.decode_update(row['memory'], parsed['memory_update'], profile, fmt=output_format)
            if output_format in nt.SPACES:
                after = wm.apply(row['memory'], delta, profile=profile, fmt=output_format)
                nt.check_finish(parsed, output_format, instruction, after)
            if 'memory_update' in row and row['memory_update'] != parsed['memory_update']:
                raise ValueError('inconsistent memory_update')
        if supervision == 'action_only':
            if output_format in wm.FORMATS and list(json.loads(turns[-1]['content']))[:3] != ['thought', wm.output_key(profile), 'type']:
                raise ValueError('action_only requires thought and memory_update before type')
            _action_boundary(turns[-1]['content'])
    except (TypeError, ValueError, KeyError) as exc:
        raise DatasetValidationError(f"assistant completion is not valid {output_format}: {exc}") from exc


def load_dataset(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetValidationError(f"line {line_number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise DatasetValidationError(f"line {line_number}: row must be an object")
            rows.append(_validate_row(row, line_number))
    if not rows:
        raise DatasetValidationError("dataset must contain at least one row")
    return rows


def _validate_row(row: dict[str, Any], line_number: int) -> dict[str, Any]:
    required = ("id", "episode_id", "group_id", "step_id", "image", "conversations", "reward", "done")
    missing = [name for name in required if name not in row]
    if missing:
        raise DatasetValidationError(f"line {line_number}: missing {', '.join(missing)}")
    if not all(isinstance(row[name], str) and row[name] for name in ("id", "episode_id", "group_id", "image")):
        raise DatasetValidationError(f"line {line_number}: identifiers and image must be non-empty strings")
    if not Path(row["image"]).is_file():
        raise DatasetValidationError(f"line {line_number}: image does not exist on this host")
    if not isinstance(row["step_id"], int) or row["step_id"] < 0:
        raise DatasetValidationError(f"line {line_number}: step_id must be a non-negative integer")
    if not isinstance(row["done"], bool):
        raise DatasetValidationError(f"line {line_number}: done must be boolean")
    try:
        # A row declares its own outcome annotations; dataset-wide agreement is checked before training.
        _validate_protocol(row, row.get("output_format", "action-v1"),
                           bool(row.get("history_outcomes", False)))
    except DatasetValidationError as exc:
        raise DatasetValidationError(f"line {line_number}: {exc}") from exc
    reward = row["reward"]
    if not isinstance(reward, dict):
        raise DatasetValidationError(f"line {line_number}: reward must be an object")
    try:
        float(reward["total"])
    except (KeyError, TypeError, ValueError) as exc:
        raise DatasetValidationError(f"line {line_number}: reward.total must be numeric") from exc
    return row


def flat_sft_row(row: dict) -> dict:
    """Upgrade a validated v3 demonstration in memory, never a sampled policy completion."""
    if row.get('memory_profile') != wm.GATED:
        return row
    user, answer = row['conversations']
    prompt = user['content']
    if prompt.endswith(wm.LEGACY_GATED_RULES):
        prompt = prompt.removesuffix(wm.LEGACY_GATED_RULES) + wm.GATED_RULES
    target = json.loads(answer['content'])
    delta = wm.target_update(target['memory_update'], wm.GATED)
    if delta is not target['memory_update']:
        target['memory_update'] = delta
        answer = {**answer, 'content': json.dumps(target, ensure_ascii=False, separators=(',', ':'))}
    return {**row, **({'memory_update': delta} if 'memory_update' in row else {}),
            'conversations': [{**user, 'content': prompt}, answer]}


def memory_rebuild(row: dict, variant: str) -> dict | None:
    """An isolated view of one teacher decision, never an episode transition."""
    profile = row.get('memory_profile')
    if (profile not in wm.SLOTTED or not row['memory'] or 'memory_variant' in row
            or row.get('sft_supervision') == 'action_only' or 'sft_weight' in row):
        return None
    target = json.loads(row['conversations'][-1]['content'])
    # Do not remove a source needed to supervise a transcription or a terminal answer.
    if target['type'] in ('terminate', 'text'):
        return None
    if variant == 'reset':
        state = {}
    elif variant == 'partial':
        # Hide the slot currently observable again, not an unrelated historical fact.
        visible = wm.structured_update(target['thought'], row['memory']).get('set', {})
        state = {k: v for k, v in row['memory'].items() if k not in visible}
        if not state or state == row['memory']:
            return None
    else:
        raise DatasetValidationError('unknown memory variant')
    delta = wm.structured_update(target['thought'], state)
    if not delta.get('set'):
        return None
    prompt = policy_instruction(row['instruction'], row['output_format'], row['history'], memory=state, memory_profile=profile,
                                allow_open_app=row.get('allow_open_app', False))
    if profile in wm.V4:
        target = wm.v4_target(state, {'thought': target['thought'], 'memory_update': delta,
                                      **{k: v for k, v in target.items() if k not in ('thought', 'memory')}}, profile)
    else:
        if row['conversations'][0]['content'].endswith(wm.LEGACY_GATED_RULES):
            prompt = prompt.removesuffix(wm.GATED_RULES) + wm.LEGACY_GATED_RULES
        else:
            delta = wm.target_update(delta, wm.GATED)
        target['memory_update'] = delta
    return {**row, 'id': f"{row['id']}~{variant}", 'memory': state, 'memory_variant': variant,
            **({'memory_update': delta} if 'memory_update' in row else {}),
            'conversations': [dict(role='user', content=prompt),
                              dict(role='assistant', content=json.dumps(target, ensure_ascii=False, separators=(',', ':')))]}


def validate_rows(rows: list[dict[str, Any]], output_format: str,
                  algorithm: str | None = None) -> tuple[bool, int]:
    """Dataset-wide checks before training; returns (history_outcomes, history window).

    ``algorithm=None`` is an upload, whose trainer is not chosen yet: per-algorithm rules are skipped.
    """
    if output_format in (wm.DESKTOP_FORMAT, *nt.VISUAL) and algorithm not in (None, 'sft'):
        raise DatasetValidationError('desktop memory currently requires SFT')
    if rows and any(r.get('memory_profile') != rows[0].get('memory_profile') for r in rows):
        raise DatasetValidationError('rows disagree on memory profile')
    declared = {bool(row.get("history_outcomes", False)) for row in rows}
    if len(declared) > 1:
        raise DatasetValidationError("rows disagree on history outcomes")
    history_outcomes = declared.pop() if declared else False
    for row in rows:
        for action in row.get("history") or []:
            if isinstance(action, dict) and "foreground" in action and not history_outcomes:
                raise DatasetValidationError(f"row {row.get('id')!r} history carries foreground but "
                                             "the dataset does not declare history_outcomes")
    for row in rows:
        _validate_protocol(row, output_format, history_outcomes)
        if output_format in nt.VISUAL:
            try:
                tool_review.check_row(row)
            except (TypeError, ValueError, KeyError) as exc:
                raise DatasetValidationError(str(exc)) from exc
        elif 'history_images' in row or 'history_image_sha256' in row:
            raise DatasetValidationError('historical images require V6')
        if row.get('allow_open_app') and algorithm not in (None, 'sft'):
            raise DatasetValidationError('open_app training rows are SFT only')
        if algorithm not in (None, 'sft') and 'sft_supervision' in row:
            raise DatasetValidationError('sft_supervision is only valid for SFT')
        if 'memory_variant' in row and (row.get('memory_profile') not in wm.SLOTTED or algorithm not in (None, 'sft')):
            raise DatasetValidationError('memory variants require slotted memory SFT')
        if algorithm == 'sft' and row.get('memory_profile') in wm.PROFILES and output_format not in nt.SPACES:
            _action_boundary(row['conversations'][-1]['content'])
        if algorithm == "sft" and "sft_weight" in row:
            weight = row["sft_weight"]
            if type(weight) not in (float, int) or not 0 < weight <= 10:
                raise DatasetValidationError("sft_weight must be numeric and in (0, 10]")
        if algorithm is not None and row.get("invalid_output") is True and algorithm not in POLICY_ALGORITHMS:
            raise DatasetValidationError("invalid_output rows are only trainable by policy algorithms")
        # A step the teacher marked wrong is kept in a trajectory so the NEXT row can show the recovery;
        # imitating the mistake itself would teach exactly the behaviour it is there to fix.
        if row.get("mistake") is True:
            raise DatasetValidationError("mistake rows must not be training targets; drop them when building")
        # Evaluation parameters are reserved: a row from an eval seed makes every later eval score meaningless.
        parsed = parse_app_image(str(row.get("app_image", "")))
        if parsed is not None and parsed[1] in EVAL_SEEDS:
            raise DatasetValidationError(f"row {row.get('id')!r} uses evaluation seed {parsed[1]}; train on TRAIN_SEEDS")
        # Teacher targets must keep the prompt's word limit. Policy rows are the policy's own executed samples:
        # their logprob must be trained as sampled, so a long thought is the reward's business, not a reject.
        if algorithm is not None and output_format in THOUGHT_FORMATS and algorithm not in POLICY_ALGORITHMS:
            thought = str(json.loads(row["conversations"][-1]["content"]).get("thought", ""))
            limit = wm.WORDS if output_format in wm.FORMATS else THOUGHT_MAX_WORDS
            if len(thought.split()) > limit:
                raise DatasetValidationError(f"row {row.get('id')!r} thought exceeds {limit} words")
    if output_format in wm.FORMATS and algorithm not in POLICY_ALGORITHMS:
        # Sampling order is independent of execution order. History-only steps
        # may separate targets; their updates are checked by canonical export.
        observed = {}
        variants = {}
        for row in rows:
            key = row['episode_id'], row['step_id']
            if 'memory_variant' in row:
                variant = row['memory_variant']
                if variant not in ('reset', 'partial') or (key, variant) in variants:
                    raise DatasetValidationError('invalid or duplicate memory variant')
                variants[key, variant] = row
                continue
            if key in observed:
                raise DatasetValidationError('duplicate memory step')
            observed[key] = row
        for (key, variant), row in variants.items():
            if key not in observed or memory_rebuild(observed[key], variant) != row:
                raise DatasetValidationError('memory variant does not reproduce its canonical step')
        for (eid, sid), row in observed.items():
            previous = observed.get((eid, sid - 1))
            if output_format in nt.VISUAL:
                for back, digest in enumerate(reversed(row['history_image_sha256']), 1):
                    past = observed.get((eid, sid - back))
                    if past and past['image_sha256'] != digest:
                        raise DatasetValidationError('V6 historical frame mismatch')
                if previous and (previous['done'] or row['history_image_sha256'] !=
                                 (previous['history_image_sha256'] + [previous['image_sha256']])[-tr.FRAMES:]):
                    raise DatasetValidationError('inconsistent V6 frame transition')
            if previous:
                target = nt.target(previous)
                profile = previous.get('memory_profile')
                if output_format in nt.SPACES:
                    for key in nt.EXTRA:
                        target.pop(key, None)  # stored for auditing, not part of executed history
                    if (previous.get('source') == 'derived-open-app') != row.get('synthetic_previous', False):
                        raise DatasetValidationError('inconsistent synthetic launch provenance')
                delta = wm.decode_update(previous['memory'], target.pop(wm.output_key(profile)), profile, fmt=output_format)
                if wm.apply(previous['memory'], delta, profile=profile, fmt=output_format) != row['memory']:
                    raise DatasetValidationError('inconsistent episode memory transition')
                if row['history'] != (previous['history'] + [target])[-wm.WINDOW:]:
                    raise DatasetValidationError('inconsistent episode history transition')
    # The previous-action window the rows were built with; serving reads it back from policy_config.
    windows = {row.get("history_steps", 0) for row in rows}
    if len(windows) != 1:
        raise DatasetValidationError("rows disagree on history_steps")
    window = history_steps({"history_steps": windows.pop()})
    if any(len(row.get("history", [])) > window for row in rows):
        raise DatasetValidationError("a row carries more previous actions than its history_steps")
    return history_outcomes, window


def group_advantages(rows: Iterable[dict[str, Any]]) -> list[float]:
    rows = list(rows)
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[str(row["group_id"])].append(float(row["reward"]["total"]))
    means = {group: sum(values) / len(values) for group, values in grouped.items()}
    scales = {
        group: math.sqrt(sum((value - means[group]) ** 2 for value in values) / len(values)) or 1.0
        for group, values in grouped.items()
    }
    return [
        (float(row["reward"]["total"]) - means[str(row["group_id"])]) / scales[str(row["group_id"])]
        for row in rows
    ]


def _imports() -> tuple[Any, Any, Any, Any]:
    try:
        import torch
        from accelerate import Accelerator
        from transformers import AutoModelForImageTextToText, AutoProcessor
    except ImportError as exc:
        raise RuntimeError("real training requires torch, accelerate and transformers") from exc
    return torch, Accelerator, AutoModelForImageTextToText, AutoProcessor


def _adapter_base_model(path: str | Path) -> str | None:
    """Detect a local PEFT checkpoint without loading weights or initializing CUDA."""
    config_path = Path(path) / "adapter_config.json"
    if not config_path.is_file():
        return None
    config = json.loads(config_path.read_text(encoding="utf-8"))
    base_model = config.get("base_model_name_or_path")
    if config.get("peft_type") != "LORA" or not isinstance(base_model, str) or not base_model:
        raise ValueError("adapter checkpoint must be LoRA with base_model_name_or_path")
    return base_model


def _language_attention_targets(model: Any, torch: Any) -> list[str]:
    # Full paths are essential: vision towers also have q_proj/k_proj/v_proj names.
    family = model_family(model.config)
    layers = getattr(getattr(model.config, "text_config", None), "num_hidden_layers", None)
    if not isinstance(layers, int) or layers < 1:
        raise ValueError("language layer configuration is incomplete")
    linear_names = [name for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)]
    targets = []
    for index in range(layers):
        prefixes = tuple(f"{family.language_layers}.{index}.{attention}." for attention in family.attention_modules)
        layer_targets = [name for name in linear_names if name.startswith(prefixes)]
        if not layer_targets:
            raise ValueError(f"no {family.name} language attention linear modules under {prefixes}")
        targets.extend(layer_targets)
    return targets


def _top_layer_modules(config: Any, count: int) -> list[str]:
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError("train_top_layers must be a non-negative integer")
    if count == 0:
        return []
    family = model_family(config)
    total = config.text_config.num_hidden_layers
    if count >= total:
        raise ValueError("train_top_layers must leave at least one language layer for LoRA")
    return [f"{family.language_layers}.{index}" for index in range(total - count, total)]


def _lora_model(
    model: Any,
    torch: Any,
    adapter_path: str | None = None,
    *,
    train_merger_mlp: bool = False,
    train_top_layers: int = 0,
) -> Any:
    try:
        from peft import LoraConfig, PeftConfig, PeftModel, get_peft_model
    except ImportError as exc:
        raise RuntimeError("LoRA training requires peft") from exc
    top_modules = _top_layer_modules(model.config, train_top_layers)
    targets = [name for name in _language_attention_targets(model, torch)
               if not any(name.startswith(f"{module}.") for module in top_modules)]
    family = model_family(model.config)
    merger_module = family.merger_module
    if train_merger_mlp and not any(name == merger_module for name, _ in model.named_modules()):
        raise ValueError(f"{family.name} model has no supported merger module: {merger_module}")
    modules_to_save = top_modules + ([merger_module] if train_merger_mlp else [])
    if adapter_path is None:
        config = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
            target_modules=targets, modules_to_save=modules_to_save or None,
        )
    else:
        config = PeftConfig.from_pretrained(adapter_path)
        # Do not silently resume an adapter with a different trainable recipe.
        saved_targets = config.target_modules
        saved_modules = set(config.modules_to_save or [])
        expected_modules = set(modules_to_save or [])
        if isinstance(saved_targets, str) or saved_modules != expected_modules:
            raise ValueError("adapter does not match the supported LoRA recipe")
        expected_targets = set(targets)
        covered_targets = {
            name for name, module in model.named_modules()
            if isinstance(module, torch.nn.Linear)
            and any(name == target or name.endswith(f".{target}") for target in saved_targets)
        }
        if (covered_targets != expected_targets
                or config.r != 16 or config.lora_alpha != 32 or config.lora_dropout != 0
                or config.bias != "none" or config.use_dora or config.use_rslora
                or config.rank_pattern or config.alpha_pattern or config.layers_to_transform
                or config.layers_pattern or config.exclude_modules or config.target_parameters):
            raise ValueError("adapter does not match the supported LoRA recipe")
    model.requires_grad_(False)
    if adapter_path is None:
        model = get_peft_model(model, config)
    else:
        # Cast before loading so BF16 base modules do not round saved FP32 updates.
        for module in modules_to_save:
            model.get_submodule(module).float()
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=True, autocast_adapter_dtype=True)
    trainable = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            is_adapter = ".lora_A." in name or ".lora_B." in name
            is_saved_module = any(f".{module}.modules_to_save." in name for module in modules_to_save)
            if not is_adapter and not is_saved_module:
                raise ValueError(f"unexpected trainable parameter: {name}")
            parameter.data = parameter.data.float()
            trainable.append(parameter)
    if not trainable or any(
        not any(f".{module}.modules_to_save." in name and parameter.requires_grad
                for name, parameter in model.named_parameters())
        for module in modules_to_save
    ):
        raise ValueError("LoRA did not create the requested trainable parameters")
    return model


def _messages(row: dict[str, Any], image: Any) -> list[dict[str, Any]]:
    images = image if isinstance(image, (list, tuple)) else (image,)
    messages = []
    for turn in row["conversations"]:
        content = turn["content"]
        if turn["role"] == "user":
            content = [{"type": "image", "image": value} for value in images]
            content.append({"type": "text", "text": turn["content"]})
        elif row.get('output_format') in nt.VISUAL:
            content = [{'type': 'text', 'text': content}]
        message = {'role': turn['role'], 'content': content}
        if row.get('output_format') in nt.SPACES and turn['role'] == 'assistant':
            message['tool_calls'] = turn['tool_calls']
        messages.append(message)
    return messages


def _rollout_image_device(algorithm: str, backend: str | None, family: ModelFamily, device: Any) -> str | None:
    # SGLang 0.5.23 resizes Qwen images on CUDA. Moving CPU-resized pixels afterwards
    # is not equivalent, even in BF16. The serving backend is independent of trace availability.
    if (algorithm in POLICY_ALGORITHMS and backend == 'sglang' and family == QWEN3_5_MOE
            and getattr(device, 'type', None) == 'cuda'):
        return str(device)
    return None


def _verify_trace(row: dict) -> bool:
    # Uncached current must reproduce the same sampled segmentation used to compute old, even without R³.
    trace = row.get('rollout_trace')
    return bool(trace and ('old_token_logprobs' not in row or row.get('_restored_sampled_ids')
                           or (isinstance(trace, dict) and trace.get('route_key'))))


def _prepare(
    processor: Any,
    row: dict[str, Any],
    *,
    family: ModelFamily,
    prompt_only: bool = False,
    image_device: str | None = None,
) -> tuple[Any, int]:
    image = _read_image(Path(row["image"]).as_uri(), 30)
    if row.get('output_format') in nt.VISUAL:
        image = tr.views(image, row['history'], row['history_images'],
                         lambda path: _read_image(Path(path).as_uri(), 30))
    messages = _messages(row, image)
    if not prompt_only and _verify_trace(row):
        row['_input_digest'] = rollout_input_digest(row['conversations'][0]['content'], image)
    if prompt_only:
        messages = messages[:-1]
    template_kwargs = family.chat_template_kwargs
    if row.get('output_format') in nt.SPACES:
        nt.check_family(family)
        template_kwargs = {**template_kwargs, 'tools': nt.definitions(
            row['output_format'], row.get('allow_open_app', False), nt.needs_answer(row['output_format'],row['instruction']))}
    if image_device is not None:
        template_kwargs = {**template_kwargs, 'processor_kwargs': {'images_kwargs': {'device': image_device}}}
    batch = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=prompt_only,
        return_dict=True,
        return_tensors="pt",
        **template_kwargs,
    )
    if image_device is not None and not batch['pixel_values'].is_cuda:
        raise RuntimeError('Qwen image processor ignored the requested CUDA device for SGLang rollouts')
    input_length = int(batch.input_ids.shape[-1])
    return batch, input_length


def _completion_offsets(tokenizer: Any, content: str, completion_ids: list[int]) -> tuple[int, list]:
    """Locate the first unmixed action token in the actual rendered completion."""
    boundary = _action_boundary(content)
    try:
        encoded = tokenizer(content, add_special_tokens=False, return_offsets_mapping=True)
        ids, spans = encoded['input_ids'], encoded['offset_mapping']
    except (TypeError, ValueError, KeyError, NotImplementedError) as exc:
        raise DatasetValidationError('action_only requires tokenizer character offsets') from exc
    if not ids or len(ids) != len(spans) or completion_ids[:len(ids)] != list(ids):
        raise DatasetValidationError('action_only completion tokens do not match the chat template')
    # The tokenizer can combine the closing quote with punctuation of the next
    # field. Skip the whole mixed token, but require the action key and values.
    start = next((i for i, (left, _) in enumerate(spans) if left >= boundary), len(ids))
    if (start == 0 or start == len(ids) or spans[start][0] > boundary + 2
            or spans[start - 1][1] != spans[start][0] or spans[-1][1] != len(content)
            or any(not boundary <= left < right <= len(content) for left, right in spans[start:])):
        raise DatasetValidationError('cannot isolate action_only token boundary')
    return start, spans


def _action_start(tokenizer: Any, content: str, completion_ids: list[int]) -> int:
    return _completion_offsets(tokenizer, content, completion_ids)[0]


def _tool_loss_weights(tokenizer, content, completion_ids):
    # The metadata precedes the call, so the V6 type/transition boundary no longer applies.
    encoded = tokenizer(content, add_special_tokens=False, return_offsets_mapping=True)
    ids, spans = encoded['input_ids'], encoded['offset_mapping']
    if not ids or len(ids) != len(spans) or completion_ids[:len(ids)] != list(ids):
        raise DatasetValidationError('native tool labels differ from the checkpoint chat template')
    # Preserve 20% for visual feedback, split between the observation and the
    # decision (intent with optional recovery, or terminal verification).
    bounds = [0]
    thought = ',"thought":'
    start = content.index(thought)
    _, decision = json.JSONDecoder().raw_decode(content, start + len(thought))
    for boundary in (content.index(',"memory":'), start, decision, content.index('<tool_call>\n')):
        bounds.append(next((i for i, (left, _) in enumerate(spans) if left >= boundary), len(ids)))
    if bounds[-1] >= len(ids) or spans[bounds[-1]][0] != content.index('<tool_call>\n'):
        raise DatasetValidationError('cannot isolate the native tool call')
    bounds.append(len(completion_ids))  # include EOS in action loss
    weights = []
    for start, end, mass in zip(bounds, bounds[1:], (0.10, 0.20, 0.15, 0.10, 0.45)):
        if start >= end:
            raise DatasetValidationError('invalid native tool supervision boundary')
        weights.extend([mass / (end - start)] * (end - start))
    return weights


def _structured_loss_weights(tokenizer: Any, content: str, completion_ids: list[int]) -> list[float]:
    """Allocate per-row loss mass, so long source strings cannot drown out the action."""
    if '\n\n<tool_call>\n' in content:
        return _tool_loss_weights(tokenizer, content, completion_ids)
    action, spans = _completion_offsets(tokenizer, content, completion_ids)
    _, end = json.JSONDecoder().raw_decode(content, len('{"thought":'))
    if not content.startswith((',"memory_update":', ',"memory":'), end):
        raise DatasetValidationError('structured memory requires a canonical memory field')
    memory = next((i for i, (left, _) in enumerate(spans) if left >= end), action)
    if not 0 < memory < action < len(completion_ids):
        raise DatasetValidationError('cannot separate structured memory loss fields')
    # Keep the action (including EOS) at 55%. Avoid rewarding empty JSON as much as a real update.
    target = json.loads(content)
    # Both v4 arms get identical field mass, including copying unchanged state vs {}.
    if 'transition' in target:
        # Keep a distinct action budget; the longer feedback text must not dominate coordinates.
        boundary = content.rfind(',"transition":')
        split = next((i for i, (left, _) in enumerate(spans) if left >= boundary), len(spans))
        if not action < split < len(spans) or not content.endswith('}}'):
            raise DatasetValidationError('V6 transition must follow the action')
        return ([0.15 / memory] * memory + [0.20 / (action-memory)] * (action-memory)
                + [0.45 / (split-action)] * (split-action)
                + [0.20 / (len(completion_ids)-split)] * (len(completion_ids)-split))
    memory_mass = 0.25 if 'memory' in target or target['memory_update'] else 0.05
    return ([(0.45 - memory_mass) / memory] * memory +
            [memory_mass / (action - memory)] * (action - memory) +
            [0.55 / (len(completion_ids) - action)] * (len(completion_ids) - action))


def _gate_scales(rows, plan=None) -> list[float]:
    """Balance write/skip separately for cold and warm memory over actual weighted exposures."""
    labels = [None if r.get('sft_supervision') == 'action_only' else
              (bool(r['memory']), bool(json.loads(r['conversations'][-1]['content'])['memory_update']))
              for r in rows]
    mass = defaultdict(float)
    exposures = (zip(plan.order, plan.weights, strict=True) if plan else
                 ((i, float(r.get('sft_weight', 1))) for i, r in enumerate(rows)))
    for i, weight in exposures:
        mass[labels[i]] += weight
    scales = {}
    for warm in (False, True):
        pos, neg = mass[warm, True], mass[warm, False]
        if pos and neg:
            scales[warm, True] = (pos + neg) / (2 * pos)
            scales[warm, False] = (pos + neg) / (2 * neg)
    return [scales.get(label, 1.) for label in labels]


def _gated_loss_weights(tokenizer, content: str, completion_ids: list[int], scale: float) -> list[float]:
    """Find the actual BPE branch, including punctuation merged into the preceding field."""
    action, spans = _completion_offsets(tokenizer, content, completion_ids)
    decoder = json.JSONDecoder()
    _, end = decoder.raw_decode(content, len('{"thought":'))
    field = ',"memory_update":'
    if not content.startswith(field, end):
        raise DatasetValidationError('missing canonical memory_update')
    start = end + len(field)
    delta, stop = decoder.raw_decode(content, start)
    alternate = '{}' if delta else '{"progress":"Observed."}'
    alt = tokenizer(content[:start] + alternate + content[stop:], add_special_tokens=False)['input_ids']
    gate = next((i for i, (a, b) in enumerate(zip(completion_ids, alt)) if a != b), -1)
    memory = next((i for i, (left, _) in enumerate(spans) if left >= end), action)
    if not (0 < memory <= gate < action and spans[gate][0] <= start + 1 and action - memory > 1):
        raise DatasetValidationError('cannot isolate structured-v3 write gate')
    # Split the remaining 10% between slot identity and the rest of the memory span.
    # In a combined set/delete the new slot is the primary prediction.
    slot = set()
    if delta:
        ops = wm.operations(delta, wm.GATED)
        key = next(iter(ops.get('set', {})), None) or ops['delete'][0]
        left = content.index('"' + key + '"', start, stop) + 1
        slot = {i for i in range(gate + 1, action) if spans[i][0] < left + len(key) and spans[i][1] > left}
        if not slot or len(slot) >= action - memory - 1:
            raise DatasetValidationError('cannot isolate structured-v3 slot')
    rest = (.05 if slot else .10) / (action - memory - 1 - len(slot))
    weights = ([.20 / memory] * memory + [rest] * (action - memory)
               + [.55 / (len(completion_ids) - action)] * (len(completion_ids) - action))
    weights[gate] = .15 * scale
    for i in slot:
        weights[i] = .05 / len(slot)
    return weights


def _restore_sampled_ids(batch: Any, p: int, tokenizer: Any, trace: RolloutTrace, answer: str, torch: Any) -> bool:
    """Recover non-canonical Qwen BPE splits, never a different answer or a missing stop token."""
    sampled = trace.token_ids
    rendered = batch.input_ids[0, p:].tolist()
    if rendered[:len(sampled)] == sampled:
        return False
    eos = tokenizer.eos_token_id
    if sampled[-1] != eos or eos not in rendered:
        return False
    end = rendered.index(eos)
    # Only replace ordinary text. Keep the template's EOS and trailing newline exactly as rendered.
    text_ids = sampled[:-1]
    special = set(tokenizer.all_special_ids) | {eos, tokenizer.pad_token_id}
    if (not text_ids or any(i >= tokenizer.vocab_size or i in special for i in text_ids)
            or any(i in special for i in rendered[:end])):
        return False

    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    if decode(text_ids) != answer or decode(rendered[:end]) != answer or decode(rendered[end + 1:]).strip():
        return False
    stop = p + end
    # The image prefix is unchanged; every inserted token is an attended text token.
    for key, fill in (('attention_mask', 1), ('mm_token_type_ids', 0)):
        if key in batch:
            mask = batch[key]
            if mask.shape != batch.input_ids.shape or not (mask[:, p:stop] == fill).all():
                raise DatasetValidationError(f'invalid Qwen completion {key}')
            batch[key] = torch.cat((mask[:, :p], mask.new_full((1, len(text_ids)), fill), mask[:, stop:]), dim=1)
    ids = batch.input_ids
    batch['input_ids'] = torch.cat((ids[:, :p], ids.new_tensor([text_ids]), ids[:, stop:]), dim=1)
    return True


def check_memory_target(row: dict, tokenizer: Any) -> None:
    # Teacher and serving budget the full native call or JSON body. Template EOS/newline stay in labels,
    # but are not part of the reply returned by the model service.
    try:
        content = row['conversations'][-1]['content']
        profile = row.get('memory_profile')
        fmt = row.get('output_format')
        delta = wm.decode_update(row['memory'], json.loads(content)[wm.output_key(profile)], profile, fmt=fmt)
        wm.check_tokens(row['memory'], tokenizer)
        wm.check_tokens(wm.apply(row['memory'], delta, profile=profile, fmt=fmt), tokenizer, nt.completion(row),
                        output_format=row.get('output_format'))
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        raise DatasetValidationError(f"row {row.get('id')!r}: {exc}") from exc


def _masked_batch(
    processor: Any,
    row: dict[str, Any],
    torch: Any,
    *,
    family: ModelFamily,
    image_device: str | None = None,
) -> tuple[Any, Any]:
    batch, _ = _prepare(processor, row, family=family, image_device=image_device)
    prompt, prompt_length = _prepare(processor, row, family=family, prompt_only=True, image_device=image_device)
    if not torch.equal(batch.input_ids[:, :prompt_length], prompt.input_ids):
        # Loss masking assumes the chat template renders the prompt identically with and without the answer.
        raise ValueError(f"{family.name} chat template: the prompt is not a prefix of the full conversation")
    trace = RolloutTrace.parse_optional(row['rollout_trace']) if _verify_trace(row) else None
    # image_device is enabled only for online Qwen MoE policies sampled by SGLang.
    if (trace and image_device is not None and family == QWEN3_5_MOE
            and trace.input_digest == row.get('_input_digest')
            and _restore_sampled_ids(batch, prompt_length, processor.tokenizer, trace,
                                     row['conversations'][-1]['content'], torch)):
        row['_restored_sampled_ids'] = True
    if row.get('output_format') in wm.FORMATS and not row.get('invalid_output'):
        check_memory_target(row, processor.tokenizer)
    labels = batch.input_ids.clone()
    if row.get('sft_supervision') == 'action_only':
        prompt_length += _action_start(getattr(processor, 'tokenizer', None), row['conversations'][-1]['content'],
                                       batch.input_ids[0, prompt_length:].tolist())
    labels[:, :prompt_length] = -100
    if getattr(processor, "tokenizer", None) is not None:
        labels[labels == processor.tokenizer.pad_token_id] = -100
    if trace:
        shifted = labels[..., 1:]
        completion = shifted[shifted != -100].tolist()
        n = len(trace.token_ids)
        # A truncated trace cannot match if the remaining labels contain answer text.
        row['_tokens_match'] = completion[:n] == trace.token_ids and (
            not completion[n:] or not processor.tokenizer.decode(completion[n:], skip_special_tokens=True).strip())
        if row.get('_restored_sampled_ids') and (not row['_tokens_match'] or trace.input_digest != row.get('_input_digest')):
            raise DatasetValidationError('sampled completion changed after old logprob computation')
    if "tgt_sizes" in batch and "target_sizes" not in batch:
        batch["target_sizes"] = batch.pop("tgt_sizes")
    return batch, labels


def _collate_sft(
    samples: list[tuple[Any, Any]], processor: Any, torch: Any, *, family: ModelFamily,
) -> tuple[dict[str, Any], Any]:
    """Collate a family's verified processor schema, preserving row/image order."""
    image_keys, text_keys = family.image_concat, family.text_keys
    pad_token_id = processor.tokenizer.pad_token_id
    if pad_token_id is None:
        raise ValueError("SFT batching requires a tokenizer pad_token_id")
    for batch, labels in samples:
        if set(batch) != {*text_keys, *image_keys}:
            raise ValueError(f"unsupported {family.name} SFT processor keys: {sorted(batch)}")
        length = batch["input_ids"].shape[-1]
        if any(batch[key].shape != (1, length) for key in text_keys) or labels.shape != (1, length):
            raise ValueError("SFT collation expects individually prepared token sequences")
    length = max(labels.shape[-1] for _, labels in samples)

    def pad(value: Any, fill: int) -> Any:
        return torch.nn.functional.pad(value, (0, length - value.shape[-1]), value=fill)

    batch = {key: torch.cat([pad(sample[key], pad_token_id if key == "input_ids" else 0)
                             for sample, _ in samples], dim=0) for key in text_keys}
    for key, dim in image_keys.items():
        batch[key] = torch.cat([sample[key] for sample, _ in samples], dim=dim)
    labels = torch.cat([pad(labels, -100) for _, labels in samples], dim=0)
    labels[batch["attention_mask"] == 0] = -100
    return batch, labels


def _cpu_copy(value: Any, torch: Any) -> Any:
    """Own the cached CPU tensors; processor/model mutations cannot change them."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, Mapping):
        return {key: _cpu_copy(item, torch) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_cpu_copy(item, torch) for item in value)
    return copy.deepcopy(value)


def _move(batch: Any, device: Any) -> Any:
    return batch.to(device) if hasattr(batch, "to") else {key: value.to(device) for key, value in batch.items()}


def _checkpoint(model: Any, processor: Any, accelerator: Any, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(model)
        unwrapped.save_pretrained(output_dir, safe_serialization=True)
        processor.save_pretrained(output_dir)


def _save_epoch_model(model: Any, processor: Any, accelerator: Any, target: Path,
                      policy_config: dict[str, Any], metrics: dict[str, Any]) -> None:
    """Publish an intermediate model; the rename keeps a partial save from looking complete."""
    pending = target.with_name(f".{target.name}.incomplete")
    if accelerator.is_main_process and pending.exists():
        shutil.rmtree(pending)
    _checkpoint(model, processor, accelerator, pending)
    if accelerator.is_main_process:
        (pending / "policy_config.json").write_text(json.dumps(policy_config, indent=2), encoding="utf-8")
        (pending / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        if target.exists():
            shutil.rmtree(target)
        pending.rename(target)
    accelerator.wait_for_everyone()


def _validate_grpo_rows(rows: list[dict[str, Any]], group_size: int, require_old_logprob: bool = True) -> None:
    group_counts = defaultdict(int)
    for row in rows:
        group_counts[str(row["group_id"])] += 1
        if "old_logprob" in row:
            try:
                float(row["old_logprob"])
            except (TypeError, ValueError) as exc:
                raise DatasetValidationError("policy old_logprob must be numeric") from exc
        if require_old_logprob:
            values = row.get("old_token_logprobs")
            if not isinstance(values, (list, tuple)) or not values:
                raise DatasetValidationError("policy rows require per-token old logprobs")
            try:
                finite = all(math.isfinite(float(value)) for value in values)
            except (TypeError, ValueError) as exc:
                raise DatasetValidationError("policy old_token_logprobs must be numeric") from exc
            if not finite:
                raise DatasetValidationError("policy old_token_logprobs must be finite")
    # Precomputed episode-level advantages already encode the group baseline.
    if not all("advantage" in row for row in rows) and any(count < group_size for count in group_counts.values()):
        raise DatasetValidationError("each policy group must contain group_size rollouts")


def _sft_dataset_digest(rows: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode())
    # Include image contents: a reused filename must not hide changed training data.
    for image in sorted({row["image"] for row in rows}):
        with Path(image).open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def _sft_checkpoints(directory: Path) -> list[Path]:
    return sorted(
        (path for path in directory.glob("step-*")
         if path.is_dir() and path.name.removeprefix("step-").isdigit()),
        key=lambda path: int(path.name.removeprefix("step-")),
    )


def _trainable_parameters(model: Any) -> dict[str, Any]:
    return {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}


def _save_sft_state(model: Any, optimizer: Any, torch: Any, directory: Path, state: dict[str, Any]) -> Path:
    """Publish an SFT resume state and keep only the newest one.

    Only what training changes is written: trainable parameters (LoRA, modules_to_save, or every weight
    for full fine-tuning), optimizer, RNG and progress. The frozen base — or the adapter a run continues
    from — is reloaded at resume exactly as at start, so it is not copied (that copy took ~110 s per save
    on CFS for the 35B base, against ~1 s for the optimizer).
    """
    import numpy

    directory.mkdir(parents=True, exist_ok=True)
    completed = directory / f"step-{len(state['losses']):010d}"
    pending = directory / f".{completed.name}.incomplete"
    # ponytail: one writer per checkpoint_dir; add locking if concurrent jobs share it.
    if pending.exists():
        shutil.rmtree(pending)
    pending.mkdir()
    torch.save({name: value.detach().cpu() for name, value in _trainable_parameters(model).items()},
               pending / "trainable.pt")
    torch.save(optimizer.state_dict(), pending / "optimizer.pt")
    torch.save({"python": random.getstate(), "numpy": numpy.random.get_state(), "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}, pending / "rng.pt")
    (pending / "training_state.json").write_text(json.dumps(state), encoding="utf-8")
    if completed.exists():
        shutil.rmtree(completed)
    pending.rename(completed)  # Same-filesystem rename publishes only a finished state.
    for obsolete in _sft_checkpoints(directory):
        if obsolete != completed:
            shutil.rmtree(obsolete)
    return completed


def _load_sft_state(model: Any, optimizer: Any, torch: Any, path: Path) -> None:
    """Overwrite a freshly loaded model's trainable parameters, optimizer and RNG with a saved state."""
    import numpy

    trainable = _trainable_parameters(model)
    saved = torch.load(path / "trainable.pt", map_location="cpu")
    if set(saved) != set(trainable):
        raise ValueError("SFT checkpoint parameters do not match this model's trainable parameters")
    with torch.no_grad():
        for name, parameter in trainable.items():
            parameter.copy_(saved[name])
    # Optimizer.load_state_dict moves each state tensor to its parameter's card.
    optimizer.load_state_dict(torch.load(path / "optimizer.pt", map_location="cpu"))
    rng = torch.load(path / "rng.pt", map_location="cpu", weights_only=False)  # Written by this module.
    random.setstate(rng["python"])
    numpy.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] and torch.cuda.is_available() and torch.cuda.device_count() == len(rng["cuda"]):
        torch.cuda.set_rng_state_all(rng["cuda"])


def _memory_settings(base_model: str, profile: str | None) -> dict:
    # Preserve legacy lineage metadata, not retry behavior, from the selected full weights.
    path = Path(base_model) / 'policy_config.json'
    policy = json.loads(path.read_bytes()) if path.is_file() else {}
    if not legacy_memory_marker(policy):
        return {}
    if profile != wm.GATED:
        raise DatasetValidationError('flat-set-v1 continuation requires structured-v3 rows')
    return {'eval_memory_compat': policy['eval_memory_compat']}


def train(
    algorithm: str,
    base_model: str,
    rows: list[dict[str, Any]],
    output_dir: str | Path,
    *,
    learning_rate: float = 1e-5,
    epochs: int = 1,
    gradient_accumulation: int = 1,
    clip_epsilon: float = 0.2,
    clip_epsilon_high: float | None = None,
    max_grad_norm: float | None = None,
    group_size: int = 2,
    on_step: Callable[[int, dict[str, float]], None] | None = None,
    compute_old_logprob: bool = False,
    policy_round: int = 0,
    continuation_adapter: str | None = None,
    finetuning_method: str = "full",
    output_format: str = "action-v1",
    seed: int = 20261117,
    train_merger_mlp: bool = False,
    train_top_layers: int = 0,
    top_layer_learning_rate: float = 1e-6,
    checkpoint_dir: str | Path | None = None,
    batch_size: int = 1,
    cache_preprocessed: bool = False,
    gradient_checkpointing: bool = True,
    shuffle: bool = False,
    sft_plan: dict[str, Any] | None = None,
    sft_origins: list[str] | None = None,  # telemetry only, aligned to the unshuffled rows
    save_every: int | None = None,
    resume_every_updates: int | None = None,
    sampling_temperature: float | None = None,
    rollout_backend: str | None = None,
    route_dir: Path | None = None,
    cards: int = 1,
) -> dict[str, Any]:
    """Train and save a checkpoint.

    ``sampling_temperature`` is the temperature online rollouts were sampled at; policy log-probabilities
    (old and current) are computed from logits divided by it, so the ratio is over the sampling
    distribution. None or 0 (greedy sampling) leaves logits unscaled. ``train/entropy`` stays at T=1.

    ``save_every`` also publishes the model after every N-th epoch (before the last) as
    ``<output_dir parent>/epoch-<completed epochs>``, with the same policy_config as the final one.

    ``checkpoint_dir`` enables single-process SFT resume states (saved at every epoch end, and every
    ``resume_every_updates`` optimizer updates within an epoch) and automatic resume; only the newest
    state is kept. ``epochs`` is the total target, including completed epochs; it may be increased on resume.
    Keep the base model/processor immutable and use one writer per checkpoint directory.
    ``elapsed_seconds`` measures training/export in this invocation, excluding model/state loading;
    it does not include time spent in earlier invocations of a resumed run.

    ``train_top_layers`` saves/trains complete final language layers via PEFT at
    ``top_layer_learning_rate``; remaining attention layers retain LoRA at ``learning_rate``.
    This requires SFT + LoRA and at least one remaining language layer for LoRA.

    ``batch_size`` is the SFT microbatch size; effective batch size is this times
    ``gradient_accumulation``. Losses are token means per sample, then sample means
    per accumulation window. ``cache_preprocessed`` keeps deterministic processor
    outputs on CPU. ``training_seconds`` includes transfers/forward/backward/updates,
    excluding preprocessing, callbacks and checkpoint saves in this invocation.
    ``old_logprob_seconds`` is the no-grad pass that fills missing ``old_logprob`` values,
    including the preprocessing it triggers.
    ``shuffle`` reorders SFT rows every epoch with a permutation seeded by ``seed`` and
    the epoch number, so a resumed run replays the same order.

    ``compute_old_logprob`` fills missing per-token old logprobs (and their ``old_logprob`` sum) with the
    loaded base policy before any update, which matches on-policy rollouts sampled from that same checkpoint.
    PPO clipping is per completion token, as in GRPO; a sequence-level exp(sum(log-ratio)) is not equivalent.
    Policy rows may carry ``loss_weight`` (set by ``training_agent.step_advantages``): the algorithm's
    per-step normalization (GRPO 1/|o_i|, DAPO and GiGPO 1/sum|o_i|, Dr. GRPO 1/max_steps). Weights are
    rescaled to mean 1 over the rows, so relative weighting is exact while the update size per optimizer
    step stays comparable across algorithms; the constant is absorbed by the learning rate. Rows without
    it weigh 1. ``clip_epsilon_high`` (DAPO clip-higher) bounds the ratio at 1 + clip_epsilon_high;
    None keeps the symmetric clip. ``max_grad_norm`` clips the gradient L2 norm before each optimizer
    step; ``train/grad_norm`` reports the norm before clipping. None leaves gradients unclipped.
    """
    if algorithm != "sft" and algorithm not in POLICY_ALGORITHMS:
        raise ValueError(f"algorithm must be sft or one of {sorted(POLICY_ALGORITHMS)}")
    if clip_epsilon_high is not None and (isinstance(clip_epsilon_high, bool) or not isinstance(clip_epsilon_high, (int, float))
                                          or not 0 < clip_epsilon_high <= 1):
        raise ValueError("clip_epsilon_high must be in (0, 1]")
    if max_grad_norm is not None and (isinstance(max_grad_norm, bool) or not isinstance(max_grad_norm, (int, float))
                                      or not 0 < max_grad_norm < float("inf")):
        raise ValueError("max_grad_norm must be positive and finite")
    if checkpoint_dir is not None and algorithm != "sft":
        raise ValueError("checkpoint_dir is supported only for SFT")
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not all(isinstance(value, bool) for value in (cache_preprocessed, gradient_checkpointing, shuffle)):
        raise ValueError("cache_preprocessed, gradient_checkpointing and shuffle must be booleans")
    if algorithm != "sft" and shuffle:
        raise ValueError("shuffle is supported only for SFT")
    if finetuning_method not in ("full", "lora"):
        raise ValueError("finetuning_method must be full or lora")
    if train_merger_mlp and finetuning_method != "lora":
        raise ValueError("train_merger_mlp requires finetuning_method='lora'")
    if not isinstance(train_top_layers, int) or isinstance(train_top_layers, bool) or train_top_layers < 0:
        raise ValueError("train_top_layers must be a non-negative integer")
    if train_top_layers:
        if algorithm != "sft" or finetuning_method != "lora":
            raise ValueError("train_top_layers requires SFT with finetuning_method='lora'")
        if (not isinstance(top_layer_learning_rate, (int, float)) or isinstance(top_layer_learning_rate, bool)
                or not math.isfinite(top_layer_learning_rate) or top_layer_learning_rate <= 0):
            raise ValueError("top_layer_learning_rate must be finite and positive")
    if output_format not in POLICY_MAX_TOKENS:
        raise ValueError(f"output_format must be one of {tuple(POLICY_MAX_TOKENS)}")
    adapter_base = _adapter_base_model(base_model)
    if adapter_base is not None and finetuning_method != "lora":
        raise ValueError("an existing adapter requires finetuning_method='lora'; full training cannot merge adapters")
    # External base_model always names full weights. Only later RL rounds use their own adapter directly.
    if adapter_base is not None and (algorithm == "sft" or policy_round < 1):
        raise ValueError("training requires a full-weight base model; merge the LoRA adapter first")
    if continuation_adapter is not None:
        if algorithm != "sft" or finetuning_method != "lora":
            raise ValueError("continuation_adapter requires LoRA SFT")
        adapter_base = _adapter_base_model(continuation_adapter)
        if adapter_base is None:
            raise ValueError("continuation_adapter must point to a LoRA checkpoint")
    # Keep the selected version in metrics, but restore the exact pre-merge inputs for PEFT and resume.
    training_path = continuation_adapter or base_model
    base_policy_path = Path(training_path) / "policy_config.json"
    base_policy = json.loads(base_policy_path.read_text(encoding="utf-8")) if base_policy_path.is_file() else {}
    if algorithm == "sft" and finetuning_method == "lora" and base_policy.get("merged_from"):
        raise ValueError("LoRA SFT on merged weights requires the original adapter from the registry")
    nt.validate_checkpoint(base_policy)
    if not rows or epochs < 1 or gradient_accumulation < 1:
        raise ValueError("training requires rows, positive epochs and gradient_accumulation")
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    if save_every is not None and (not isinstance(save_every, int) or isinstance(save_every, bool) or save_every < 1):
        raise ValueError("save_every must be a positive integer")
    if resume_every_updates is not None and (not isinstance(resume_every_updates, int)
                                             or isinstance(resume_every_updates, bool) or resume_every_updates < 1):
        raise ValueError("resume_every_updates must be a positive integer")
    if sampling_temperature is not None and (isinstance(sampling_temperature, bool)
                                             or not isinstance(sampling_temperature, (int, float))
                                             or not math.isfinite(sampling_temperature) or sampling_temperature < 0):
        raise ValueError("sampling_temperature must be finite and non-negative")
    if route_dir is not None:
        if (algorithm not in POLICY_ALGORITHMS or rollout_backend != 'sglang' or sampling_temperature != 1
                or batch_size != 1 or not compute_old_logprob or any('old_token_logprobs' in r for r in rows)):
            raise ValueError('route_replay requires fresh SGLang policy rows, T=1, batch_size=1 and old recomputation')
    logit_scale = float(sampling_temperature) if sampling_temperature else 1.0
    # PPO ratios use the model's continuous distribution. top-k/top-p are rollout exploration knobs, not a
    # differentiable policy: their hard masks put sampled tokens at a -103 logprob floor after tiny updates,
    # overflowing exp(current-old) (diagnostic row 37). Old and current both use raw log-softmax, so ratio=1
    # for an unchanged policy even when rollouts truncate sampling.
    # Whether history lines carry "-> app". Serving renders the same lines the checkpoint trained on.
    history_outcomes, window = validate_rows(rows, output_format, algorithm)
    if output_format in nt.VISUAL:
        try:
            tool_review.require_reviewed(rows)
            tr.verify_hashes(rows)
        except ValueError as exc:
            raise DatasetValidationError(str(exc)) from exc
    profile = rows[0].get('memory_profile')
    if algorithm == 'sft' and profile == wm.GATED:
        rows = [flat_sft_row(row) for row in rows]
    if algorithm in POLICY_ALGORITHMS and base_policy.get('memory_profile') != profile:
        raise DatasetValidationError('rollout memory profile does not match the sampling checkpoint')
    plan = None
    if sft_plan is not None:
        if algorithm != 'sft':
            raise ValueError('sft_plan requires SFT')
        plan = make_plan(rows, sft_plan, epochs=epochs, batch_size=batch_size,
                         gradient_accumulation=gradient_accumulation, seed=seed, shuffle=shuffle,
                         learning_rate=learning_rate)
    if algorithm in POLICY_ALGORITHMS:
        if group_size < 2:
            raise ValueError(f"{algorithm.upper()} requires group_size >= 2")
        _validate_grpo_rows(rows, group_size, require_old_logprob=not compute_old_logprob)
    top_layer_options = ({"train_top_layers": train_top_layers, "top_layer_learning_rate": top_layer_learning_rate}
                         if train_top_layers else {})
    policy_config = {
        "output_format": output_format,
        "coordinate_space": COORDINATE_SPACE,
        **_memory_settings(base_model, profile),
        "max_tokens": POLICY_MAX_TOKENS[output_format],
        **({"tool_revision": nt.REVISION} if output_format in nt.SPACES else {}),
        **({'memory_tokens': wm.MEMORY_TOKENS, 'thought_max_words': wm.WORDS} if output_format in wm.FORMATS else {}),
        **({'memory_profile': profile} if profile else {}),
        "finetuning_method": finetuning_method,
        "train_merger_mlp": train_merger_mlp,
        **top_layer_options,
        "visual_views": tr.VIEWS if output_format in nt.VISUAL else "full",
        "seed": seed,
        **({"history_steps": window} if window else {}),
        "history_outcomes": history_outcomes,
    }
    resume_path = None
    completed_epochs = 0
    epoch_batches = 0  # Batches of the epoch in progress already trained (a multiple of gradient_accumulation).
    losses: list[float] = []
    updates = 0
    clip_counts = {'checked': 0, 'triggered': 0}
    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir)
        recipe = {
            "version": 1, "base_model": str(training_path), "adapter_base": adapter_base,
            **({'eval_memory_compat': policy_config['eval_memory_compat']} if 'eval_memory_compat' in policy_config else {}),
            "learning_rate": learning_rate, "gradient_accumulation": gradient_accumulation,
            "finetuning_method": finetuning_method, "output_format": output_format,
            "seed": seed, "train_merger_mlp": train_merger_mlp,
            "mixed_precision": "bf16", "dataset_sha256": _sft_dataset_digest(rows),
            "batch_size": batch_size, "cache_preprocessed": cache_preprocessed,
            "gradient_checkpointing": gradient_checkpointing, "shuffle": shuffle,
            **({'sft_plan_sha256': plan.summary['sha256'], 'sft_plan_version': plan.summary['version']} if plan else {}),
            **top_layer_options,
        }
        checkpoints = _sft_checkpoints(checkpoint_dir)
        if checkpoints:
            resume_path = checkpoints[-1]
            state = json.loads((resume_path / "training_state.json").read_text(encoding="utf-8"))
            saved_recipe = {"batch_size": 1, "cache_preprocessed": False, "gradient_checkpointing": True,
                            "shuffle": False, **state["recipe"]}
            # Earlier single-screen runs stored an explicit flag in the resume recipe.
            if saved_recipe.pop("multiview", False) or saved_recipe != recipe:
                raise ValueError("SFT checkpoint recipe or dataset does not match this run")
            completed_epochs, epoch_batches = state["completed_epochs"], state.get("epoch_batches", 0)
            losses, updates = state["losses"], state["updates"]
            if state.get('clip_limit') == max_grad_norm:
                clip_counts = state.get('clip_counts', clip_counts)
            batches = math.ceil(len(rows) / batch_size)
            if (len(losses) != int(resume_path.name.removeprefix("step-"))
                    or not 0 <= completed_epochs <= epochs
                    or not 0 <= epoch_batches < batches or epoch_batches % gradient_accumulation
                    or (completed_epochs == epochs and epoch_batches)
                    or (completed_epochs == 0 and not epoch_batches)
                    or len(losses) != completed_epochs * len(rows) + min(epoch_batches * batch_size, len(rows))
                    or not 0 <= updates <= (completed_epochs + 1) * math.ceil(batches / gradient_accumulation)):
                raise ValueError("SFT checkpoint progress is invalid or exceeds requested epochs")
    torch, Accelerator, AutoModelForImageTextToText, AutoProcessor = _imports()
    from accelerate.utils import set_seed

    set_seed(seed)
    accelerator = Accelerator(gradient_accumulation_steps=gradient_accumulation, mixed_precision="bf16")
    if (checkpoint_dir is not None or plan is not None) and accelerator.num_processes != 1:
        # The planner and resume state count one process's update windows.
        raise ValueError('SFT checkpoint_dir or sft_plan requires a single Accelerate process')
    if batch_size > 1 and accelerator.num_processes != 1:
        # ponytail: distributed tail weighting needs rank-local sample counts before enabling microbatches.
        raise ValueError("batch_size > 1 currently requires a single Accelerate process")
    top_modules = []
    if train_top_layers:
        from transformers import AutoConfig

        top_modules = _top_layer_modules(AutoConfig.from_pretrained(adapter_base or base_model), train_top_layers)
    processor = AutoProcessor.from_pretrained(training_path)
    # A model too large for one card (the launcher gives its pod ``cards`` of them) is split layer-wise across
    # them in this single process; Accelerate sees the device map and leaves placement alone.
    if cards > 1 and accelerator.num_processes != 1:
        raise ValueError("a model split over several cards trains in one process")
    model = prepare_model(AutoModelForImageTextToText.from_pretrained(
        adapter_base or base_model, torch_dtype=torch.bfloat16, **({"device_map": "auto"} if cards > 1 else {})))
    family = model_family(model.config)
    if finetuning_method == "lora":
        model = _lora_model(
            model, torch, training_path if adapter_base is not None else None,
            train_merger_mlp=train_merger_mlp, train_top_layers=train_top_layers,
        )
    model.train()
    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if finetuning_method == "lora":
            model.enable_input_require_grads()
    elif not gradient_checkpointing and hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    parameters = (p for p in model.parameters() if p.requires_grad)
    if top_modules:
        top_parameters, other_parameters = [], []
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                group = (top_parameters if any(f".{module}.modules_to_save." in name for module in top_modules)
                         else other_parameters)
                group.append(parameter)
        parameters = [{"params": other_parameters}, {"params": top_parameters, "lr": top_layer_learning_rate}]
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate)
    dataloader = torch.utils.data.DataLoader(range(len(rows)), batch_size=batch_size, shuffle=False)
    model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)
    if resume_path is not None:
        _load_sft_state(accelerator.unwrap_model(model), optimizer, torch, resume_path)
        print(json.dumps({"event": "sft_resume", "checkpoint": str(resume_path),
                          "completed_epochs": completed_epochs, "epoch_batches": epoch_batches,
                          "step": len(losses), "total": epochs * len(rows), "updates": updates}), flush=True)

    def save_resume_state(completed: int, batches_done: int) -> None:
        _save_sft_state(accelerator.unwrap_model(model), optimizer, torch, checkpoint_dir, {
            "recipe": recipe, "completed_epochs": completed, "epoch_batches": batches_done,
            "losses": losses, "updates": updates, "clip_limit": max_grad_norm, "clip_counts": clip_counts,
        })
        print(json.dumps({"event": "sft_checkpoint", "completed_epochs": completed, "epoch_batches": batches_done,
                          "step": len(losses), "total": epochs * len(rows), "updates": updates}), flush=True)

    preprocessing_seconds = 0.0
    cached_batches: dict[int, tuple[Any, Any]] = {}
    field_weights: dict[int, list[float]] = {}
    gate_scales = _gate_scales(rows, plan) if profile == wm.GATED and algorithm == 'sft' else None

    image_device = _rollout_image_device(algorithm, rollout_backend, family, accelerator.device)

    if route_dir is not None and (not image_device or accelerator.num_processes != 1):
        raise ValueError('route_replay requires single-process CUDA Qwen3.5 MoE training')

    def replay_context(index, batch, labels):
        if route_dir is None:
            return nullcontext()
        from alvarezgui.route_replay import replay
        return replay(accelerator.unwrap_model(model), route_dir, rows[index], batch['input_ids'], labels)

    def masked_batch(row: dict[str, Any]) -> tuple[Any, Any]:
        nonlocal preprocessing_seconds
        before = time.monotonic()
        result = _masked_batch(processor, row, torch, family=family, image_device=image_device)
        preprocessing_seconds += time.monotonic() - before
        return result

    def sample_batch(index: int) -> tuple[Any, Any]:
        if not cache_preprocessed:
            return masked_batch(rows[index])
        if index not in cached_batches:
            cached_batches[index] = _cpu_copy(masked_batch(rows[index]), torch)
        # BatchFeature.to() and model code may mutate their inputs, even on CPU.
        return copy.deepcopy(cached_batches[index])

    started = time.monotonic()
    initial_steps = len(losses)
    training_seconds = 0.0
    # Match the planner's bucket semantics, without requiring a plan on legacy data.
    buckets = None
    if algorithm == 'sft' and on_step is not None:
        try:
            buckets = classify(rows)
        except (KeyError, TypeError, ValueError):
            # Older datasets may have no episode/step metadata. Do not invent difficulty.
            buckets = [r.get('sft_bucket') if r.get('sft_bucket') in BUCKETS else None for r in rows]
        if sft_origins is not None and len(sft_origins) != len(rows):
            sft_origins = None
    on_cuda = getattr(accelerator.device, "type", None) == "cuda"
    if on_cuda:
        torch.cuda.reset_peak_memory_stats(accelerator.device)
    advantages: list[float] = []
    loss_weights: list[float] = []
    entropies: list[float] = []
    if plan is not None:
        print(json.dumps({'event': 'sft_plan', **plan.summary}), flush=True)
    elif algorithm == "sft" and any("sft_weight" in row for row in rows):
        # Normalize across the dataset, not the microbatch (RSI normally uses batch_size=1).
        weights = [float(row.get("sft_weight", 1)) for row in rows]
        mean_weight = math.fsum(weights) / len(weights)
        loss_weights = [w / mean_weight for w in weights]
    if algorithm in POLICY_ALGORITHMS:
        # Multi-step rollouts carry a per-step advantage; single-step rows are grouped here.
        if all("advantage" in row for row in rows):
            advantages = [float(row["advantage"]) for row in rows]
        else:
            advantages = group_advantages(rows)
        raw_weights = [float(row.get("loss_weight", 1.0)) for row in rows]
        if not all(math.isfinite(weight) and weight > 0 for weight in raw_weights):
            raise DatasetValidationError("policy loss_weight must be finite and positive")
        loss_weights = [weight * len(raw_weights) / sum(raw_weights) for weight in raw_weights]
    upper_clip = 1 + (clip_epsilon if clip_epsilon_high is None else clip_epsilon_high)
    old_logprob_seconds = 0.0
    parity = {}
    if algorithm in POLICY_ALGORITHMS and compute_old_logprob:
        before_old_logprob = time.monotonic()
        model.eval()
        with torch.no_grad():
            # Match the per-row policy forward pass so padding cannot skew the initial ratio.
            for index, row in enumerate(rows):
                if "old_token_logprobs" in row:
                    continue
                batch, labels = sample_batch(index)
                batch = _move(batch, accelerator.device)
                with replay_context(index, batch, labels), accelerator.autocast():
                    logits = model(**batch, use_cache=False).logits
                old_tokens = _sample_token_logprobs(torch, logits, labels.to(logits.device), logit_scale)
                row["old_token_logprobs"] = old_tokens.detach().cpu().tolist()
                row["old_logprob"] = float(old_tokens.sum())
                # Freed now, not when the next row's forward rebinds it: two ~3 GB full-sequence logits at once
                # OOM'd card 0 of a 2-card 35B split (run_dr_grpo_…-143311).
                del logits
        model.train()
        old_logprob_seconds = time.monotonic() - before_old_logprob
        if sampling_temperature == 1.0:
            parity = _rollout_parity(rows)
            print(json.dumps({'event': 'rollout_parity', **parity}), flush=True)
    remainder = len(dataloader) % gradient_accumulation
    for epoch in range(completed_epochs, epochs):
        if plan is not None:
            order = plan.order[epoch * len(rows):(epoch + 1) * len(rows)]
        else:
            order = list(range(len(rows)))
            if shuffle:
                random.Random(f"{seed}:{epoch}").shuffle(order)
        skip, epoch_batches = epoch_batches, 0  # Only the first resumed epoch starts part-way.
        for batch_index, indices in enumerate(dataloader):
            # Skipped batches never enter accumulate(): Accelerate's counter restarts with the epoch, and the
            # resume point is a window boundary, so the remaining windows sync exactly as uninterrupted.
            if batch_index < skip:
                continue
            indices = [order[int(index)] for index in indices]
            current_lr = learning_rate
            current_top_lr = top_layer_learning_rate
            batch_weights = [loss_weights[i] for i in indices] if loss_weights else None
            if plan is not None:
                # Advance LR only on successful optimizer updates. Sampling follows
                # consumed windows even if an update was skipped by Accelerate.
                window_index = epoch * plan.summary['updates_per_epoch'] + batch_index // gradient_accumulation
                current_lr = plan.rates[updates]
                current_top_lr = top_layer_learning_rate * (current_lr / learning_rate)
                for group_index, group in enumerate(optimizer.param_groups):
                    group['lr'] = current_top_lr if group_index == 1 and top_modules else current_lr
                batch_weights = plan.weights[len(losses):len(losses) + len(indices)]
            # Report the normalized row weight separately from memory-token weighting.
            row_weights = batch_weights
            samples = [sample_batch(index) for index in indices]
            batch, labels = samples[0] if len(samples) == 1 else _collate_sft(samples, processor, torch, family=family)
            token_weights = None
            if profile in wm.PROFILES and algorithm == 'sft':
                # Prepare on CPU before moving the batch. Padding and masked prompt tokens have no weight.
                token_weights = torch.zeros_like(labels, dtype=torch.float32)
                for offset, index in enumerate(indices):
                    row = rows[index]
                    valid = labels[offset] != -100
                    if row.get('sft_supervision') == 'action_only':
                        token_weights[offset, valid] = 1.0
                    else:
                        if index not in field_weights:
                            args = (processor.tokenizer, nt.completion(row), labels[offset, valid].tolist())
                            field_weights[index] = (_gated_loss_weights(*args, gate_scales[index]) if gate_scales is not None
                                                    else _structured_loss_weights(*args))
                        token_weights[offset, valid] = torch.tensor(field_weights[index])
                if gate_scales is not None:
                    # _sft_sample_losses divides by each row's token mass. Undo that division for
                    # reweighted gates only; retain action-only averaging and curriculum weights.
                    batch_weights = [weight * (1. if rows[i].get('sft_supervision') == 'action_only'
                                               else sum(field_weights[i]))
                                     for i, weight in zip(indices, batch_weights or [1.] * len(indices), strict=True)]
            before_training = time.monotonic()
            batch = _move(batch, accelerator.device)
            labels = labels.to(accelerator.device)
            with accelerator.accumulate(model), replay_context(indices[0], batch, labels):
                with accelerator.autocast():
                    outputs = model(**batch, use_cache=False)
                    labels = labels.to(outputs.logits.device)  # The last layers' card when the model is split.
                    if algorithm == "sft":
                        sample_losses = _sft_sample_losses(torch, outputs.logits, labels, batch_weights,
                                                          token_weights=token_weights)
                        loss = sample_losses.mean()
                    else:
                        completion = labels[..., 1:] != -100
                        token_rows = completion.nonzero()[:, 0]
                        token_counts = completion.sum(dim=1)
                        if (token_counts == 0).any():
                            raise DatasetValidationError("each policy sample must contain an assistant token")
                        current_tokens = _sample_token_logprobs(torch, outputs.logits, labels, logit_scale)
                        old_tokens = torch.cat([torch.as_tensor(rows[i]["old_token_logprobs"], dtype=torch.float32,
                                                                device=current_tokens.device) for i in indices])
                        if old_tokens.shape != current_tokens.shape:
                            raise DatasetValidationError("old_token_logprobs do not match the completion token count")
                        token_ratio = torch.exp(current_tokens - old_tokens)
                        per_sample = lambda values: torch.tensor(values, device=current_tokens.device, dtype=torch.float32)
                        advantage = per_sample([advantages[i] for i in indices])
                        token_advantage = advantage[token_rows]
                        token_losses = -per_sample([loss_weights[i] for i in indices])[token_rows] * torch.minimum(
                            token_ratio * token_advantage,
                            token_ratio.clamp(1 - clip_epsilon, upper_clip) * token_advantage)
                        sample_losses = torch.zeros(len(indices), device=current_tokens.device,
                                                    dtype=token_losses.dtype).index_add(0, token_rows, token_losses) / token_counts
                        # Metrics are means over each response's tokens, not exp(sum(log-ratio)): the latter made
                        # a tiny parameter update explode into NaN after two updates (run_grpo_…-205033).
                        ratio = torch.zeros(len(indices), device=current_tokens.device,
                                            dtype=token_ratio.dtype).index_add(0, token_rows, token_ratio) / token_counts
                        token_clipped = ((token_ratio < 1 - clip_epsilon) | (token_ratio > upper_clip)).to(token_ratio.dtype)
                        clipped = torch.zeros(len(indices), device=current_tokens.device,
                                              dtype=token_ratio.dtype).index_add(0, token_rows, token_clipped) / token_counts
                        with torch.no_grad():  # Monitoring only; the objective has no entropy term.
                            sample_entropies = [
                                float(token_entropies(torch, outputs.logits[sample, :-1, :][completion[sample]]).mean())
                                for sample in range(len(indices))]
                        loss = sample_losses.mean()
                # Accelerate divides by the configured microbatch count. Weight by actual
                # samples in this window, including a short microbatch and/or final window.
                if batch_size == 1:
                    loss_scale = gradient_accumulation / remainder if remainder and batch_index >= len(dataloader) - remainder else 1
                else:
                    window_start = (batch_index // gradient_accumulation) * gradient_accumulation * batch_size
                    window_samples = min(batch_size * gradient_accumulation, len(rows) - window_start)
                    loss_scale = gradient_accumulation * len(indices) / window_samples
                accelerator.backward(loss * loss_scale)
                grad_norm = (
                    float(accelerator.clip_grad_norm_(model.parameters(), max_grad_norm or float("inf")))
                    if accelerator.sync_gradients
                    else None
                )
                # Fail fast on divergence instead of training to completion and dying at the merge: a NaN/Inf
                # loss or grad_norm never recovers, and peft refuses to merge NaN weights at the end anyway
                # (run_dr_grpo_…-191805 burned ~25 min producing NaN weights it then could not merge).
                if algorithm in POLICY_ALGORITHMS:
                    finite_loss = all(math.isfinite(float(v)) for v in sample_losses.detach().cpu())
                    finite_grad = grad_norm is None or math.isfinite(grad_norm)
                    if not finite_loss or not finite_grad:
                        raise FloatingPointError(
                            f"policy training diverged at sample step {len(losses)} (update {updates}): "
                            f"loss finite={finite_loss}, grad_norm={grad_norm}; aborting before the merge")
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                updated = accelerator.sync_gradients and not accelerator.optimizer_step_was_skipped
                if updated:
                    updates += 1
            batch_losses = sample_losses.detach().cpu().tolist()
            training_seconds += time.monotonic() - before_training
            if (algorithm == 'sft' and max_grad_norm is not None and grad_norm is not None
                    and math.isfinite(grad_norm)):
                clip_counts['checked'] += 1
                clip_counts['triggered'] += int(grad_norm > max_grad_norm)
            for sample_index, sample_loss in enumerate(batch_losses):
                losses.append(sample_loss)
                if on_step is not None:
                    step_metrics = {"train/loss": sample_loss, "train/learning_rate": current_lr}
                    if train_top_layers:
                        step_metrics["train/top_layer_learning_rate"] = current_top_lr
                    if algorithm == 'sft':
                        sample = indices[sample_index]
                        step_metrics['train/optimizer_step'] = updates
                        step_metrics['train/progress'] = len(losses) / (epochs * len(rows))
                        step_metrics['train/loss_weight'] = row_weights[sample_index] if row_weights else 1.
                        step_metrics['train/loss_smooth'] = sum(losses[-50:]) / min(len(losses), 50)
                        if plan is not None:
                            step_metrics['train/curriculum_stage'] = plan.stages[window_index]
                        # Compare like-for-like losses across groups, independent of curriculum multipliers.
                        group_loss = sample_loss / step_metrics['train/loss_weight']
                        if buckets[sample]:
                            step_metrics[f'train/loss_bucket/{buckets[sample]}'] = group_loss
                        if sft_origins and sft_origins[sample] in ('new', 'replay'):
                            step_metrics[f'train/loss_source/{sft_origins[sample]}'] = group_loss
                    elif loss_weights:
                        step_metrics['train/loss_weight'] = loss_weights[indices[sample_index]]
                    if sample_index == len(batch_losses) - 1 and grad_norm is not None and math.isfinite(grad_norm):
                        step_metrics['train/grad_norm'] = grad_norm
                        if clip_counts['checked']:
                            step_metrics['train/grad_clip_rate'] = clip_counts['triggered'] / clip_counts['checked']
                    if algorithm in POLICY_ALGORITHMS:
                        sample = indices[sample_index]
                        ratio_value = float(ratio[sample_index].detach().cpu())
                        entropy = sample_entropies[sample_index]
                        step_metrics["train/ratio"] = ratio_value
                        step_metrics["train/advantage"] = advantages[sample]
                        step_metrics["train/clipped"] = float(clipped[sample_index].detach().cpu())
                        if math.isfinite(entropy):
                            step_metrics["train/entropy"] = entropy
                            entropies.append(entropy)
                    on_step(len(losses), step_metrics)
                if checkpoint_dir is not None and len(losses) % 50 == 0:
                    print(json.dumps({"event": "sft_progress", "step": len(losses), "total": epochs * len(rows),
                                      "loss": sample_loss, "updates": updates}), flush=True)
            # The epoch's last window is saved below with the epoch.
            if (checkpoint_dir is not None and resume_every_updates and updated
                    and updates % resume_every_updates == 0 and batch_index + 1 < len(dataloader)):
                save_resume_state(epoch, batch_index + 1)
        # Before the resume state: a pod lost mid-save redoes this epoch and saves the model again.
        if save_every and (epoch + 1) % save_every == 0 and epoch + 1 < epochs:
            _save_epoch_model(model, processor, accelerator, Path(output_dir).parent / f"epoch-{epoch + 1}",
                              policy_config, {
                                  "algorithm": algorithm, "epoch": epoch + 1, "loss": sum(losses) / len(losses),
                                  "sample_count": len(rows), "step_count": len(losses), "update_count": updates,
                                  "base_model": base_model, **policy_config,
                              })
        if checkpoint_dir is not None:
            save_resume_state(epoch + 1, 0)
    _checkpoint(model, processor, accelerator, Path(output_dir))
    metrics = {
        "algorithm": algorithm,
        "loss": sum(losses) / len(losses),
        "sample_count": len(rows),
        "update_count": updates,
        "step_count": len(losses),
        "reward_mean": sum(float(row["reward"]["total"]) for row in rows) / len(rows),
        "action_format_rate": 1.0,
        "invalid_action_rate": 0.0,
        "elapsed_seconds": time.monotonic() - started,
        "preprocessing_seconds": preprocessing_seconds,
        "training_seconds": training_seconds,
        "old_logprob_seconds": old_logprob_seconds,
        **parity,
        **({'route_replay': True, 'route_replay_rows': len(rows)} if route_dir is not None else {}),
        "samples_per_second": (len(losses) - initial_steps) / training_seconds if training_seconds else 0.0,
        "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(accelerator.device)) if on_cuda else 0,
        "batch_size": batch_size,
        "gradient_accumulation": gradient_accumulation,
        "effective_batch_size": batch_size * gradient_accumulation,
        "cache_preprocessed": cache_preprocessed,
        "gradient_checkpointing": gradient_checkpointing,
        "shuffle": shuffle,
        **({'sft_plan': plan.summary} if plan else {}),
        "base_model": base_model,
        "finetuning_method": finetuning_method,
        "train_merger_mlp": train_merger_mlp,
        **top_layer_options,
        "output_format": output_format,
        **{k: policy_config[k] for k in ('memory_profile', 'eval_memory_compat', 'tool_revision') if k in policy_config},
        "visual_views": tr.VIEWS if output_format in nt.VISUAL else "full",
        "seed": seed,
        "group_size": group_size if algorithm in POLICY_ALGORITHMS else 0,
        **({"entropy_mean": sum(entropies) / len(entropies)} if entropies else {}),
        "implementation": (
            "sft-cross-entropy"
            if algorithm == "sft"
            else f"{algorithm}-clipped-policy"
        ),
    }
    if checkpoint_dir is not None:
        metrics["completed_epochs"] = epochs
    if accelerator.is_main_process:
        Path(output_dir, "policy_config.json").write_text(json.dumps(policy_config, indent=2), encoding="utf-8")
        Path(output_dir, "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def _rollout_parity(rows: list[dict]) -> dict:
    """Compare sampled tokens only. Chat templates can append extra EOS/newline labels."""
    metrics = dict(parity_missing_rows=0, parity_input_mismatches=0, parity_token_mismatches=0,
                   parity_matched_rows=0, parity_restored_rows=0, parity_tokens=0)
    deltas = []
    for row in rows:
        trace = row.get('rollout_trace')
        if not trace or '_tokens_match' not in row:
            metrics['parity_missing_rows'] += 1
            continue
        if trace['input_digest'] != row.get('_input_digest'):
            metrics['parity_input_mismatches'] += 1
            continue
        probs = trace['logprobs']
        if not row['_tokens_match'] or not probs or len(probs) != len(trace['token_ids']):
            metrics['parity_token_mismatches'] += 1
            continue
        metrics['parity_matched_rows'] += 1
        if row.get('_restored_sampled_ids'):
            metrics['parity_restored_rows'] += 1
        deltas.extend(a - b for a, b in zip(row['old_token_logprobs'], probs))
    if deltas:
        absolute = sorted(map(abs, deltas))
        metrics.update(parity_tokens=len(deltas), parity_max_abs=absolute[-1],
                       parity_p99_abs=absolute[math.ceil(0.99 * len(absolute)) - 1])
        # A broken response must not abort training or serialize an infinite metric.
        if max(deltas) < 700:
            metrics['parity_k3'] = math.fsum((math.expm1(d) - d) / len(deltas) for d in deltas)
    return metrics


def _sft_sample_losses(torch: Any, logits: Any, labels: Any, weights: list[float] | None = None,
                       *, token_weights: Any = None) -> Any:
    """Average assistant-token loss independently for each sample, ignoring padding."""
    shifted_labels = labels[..., 1:].contiguous()
    mask = shifted_labels != -100
    counts = mask.sum(dim=-1)
    if (counts == 0).any():
        raise DatasetValidationError("each SFT sample must contain an unmasked assistant token")
    # Do not materialize full-sequence CE activations: screenshot prompts x the 248k vocabulary
    # cost GBs even though only a few assistant tokens contribute to the loss.
    token_losses = torch.nn.functional.cross_entropy(
        logits[..., :-1, :][mask], shifted_labels[mask], reduction="none",
    )
    per_sample = torch.zeros(len(counts), device=logits.device, dtype=token_losses.dtype)
    owners = mask.nonzero()[:, 0]
    if token_weights is not None:
        mass = token_weights[:, 1:].to(logits.device)[mask]
        token_losses = token_losses.float() * mass
        per_sample = per_sample.float()
        counts = per_sample.index_add(0, owners, mass)
    losses = per_sample.index_add(0, owners, token_losses) / counts
    return losses if weights is None else losses * losses.new_tensor(weights)


def _sample_token_logprobs(torch: Any, logits: Any, labels: Any, temperature: float = 1.0) -> Any:

    """Completion-token logprobs in row-major order under the model's continuous distribution.

    Only completion positions go through the fp32 log_softmax and the temperature division: over the whole
    prompt (thousands of screenshot tokens x 248k vocabulary) each such tensor is GBs per row, and autograd
    keeps it, which exhausted 80 GB at batch 4.
    """
    mask = labels[..., 1:] != -100
    selected = logits[..., :-1, :][mask].float() / temperature
    return torch.log_softmax(selected, dim=-1).gather(
        -1, labels[..., 1:][mask].unsqueeze(-1)).squeeze(-1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithm", choices=("sft", *sorted(POLICY_ALGORITHMS)), required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--checkpoint-dir", help="SFT only: save/resume training state; keep only the newest")
    parser.add_argument("--resume-every-updates", type=int,
                        help="SFT with --checkpoint-dir: also save resume state every N optimizer updates")
    parser.add_argument('--sft-plan', type=Path, help='JSON file with SFT schedule, sampling and weights')
    parser.add_argument('--preview-plan', action='store_true', help='validate SFT plan and print summary without training')
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1, help="SFT microbatch size")
    parser.add_argument("--cache-preprocessed", action="store_true", help="SFT: cache processor outputs on CPU")
    parser.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false")
    parser.add_argument("--shuffle", action="store_true", help="SFT: reshuffle rows every epoch (seeded)")
    parser.add_argument("--group-size", type=int, default=2)
    parser.add_argument("--finetuning-method", choices=("full", "lora"), default="full")
    parser.add_argument("--output-format", choices=tuple(POLICY_MAX_TOKENS), default="action-v1")
    parser.add_argument("--seed", type=int, default=20261117)
    parser.add_argument("--train-merger-mlp", action="store_true", help="fully train the vision-language merger alongside language LoRA")
    parser.add_argument("--train-top-layers", type=int, default=0, help="SFT + LoRA: fully train the final N language layers")
    parser.add_argument("--top-layer-learning-rate", type=float, default=1e-6)
    args = parser.parse_args()
    if args.checkpoint_dir is not None and args.algorithm != "sft":
        parser.error("--checkpoint-dir is supported only for SFT")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.algorithm != "sft" and args.shuffle:
        parser.error("--shuffle is supported only for SFT")
    if args.train_top_layers < 0:
        parser.error("--train-top-layers must be non-negative")
    if args.train_top_layers and (args.algorithm != "sft" or args.finetuning_method != "lora"):
        parser.error("--train-top-layers requires SFT with --finetuning-method lora")
    if args.algorithm != 'sft' and (args.sft_plan or args.preview_plan):
        parser.error('--sft-plan and --preview-plan require SFT')
    plan_config = json.loads(args.sft_plan.read_bytes()) if args.sft_plan else None
    if args.sft_plan and not isinstance(plan_config, dict):
        parser.error('--sft-plan requires a JSON object')
    rows = load_dataset(args.dataset)
    if args.preview_plan:
        validate_rows(rows, args.output_format, 'sft')
        preview = make_plan(rows, plan_config or {}, epochs=args.epochs, batch_size=args.batch_size,
                            gradient_accumulation=args.gradient_accumulation, learning_rate=args.learning_rate,
                            shuffle=args.shuffle, seed=args.seed)
        print(json.dumps(preview.summary, sort_keys=True))
        return
    metrics = train(
        args.algorithm,
        args.base_model,
        rows,
        args.output_dir,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        gradient_accumulation=args.gradient_accumulation,
        group_size=args.group_size,
        finetuning_method=args.finetuning_method,
        output_format=args.output_format,
        seed=args.seed,
        train_merger_mlp=args.train_merger_mlp,
        train_top_layers=args.train_top_layers,
        top_layer_learning_rate=args.top_layer_learning_rate,
        checkpoint_dir=args.checkpoint_dir,
        resume_every_updates=args.resume_every_updates,
        batch_size=args.batch_size,
        cache_preprocessed=args.cache_preprocessed,
        gradient_checkpointing=args.gradient_checkpointing,
        shuffle=args.shuffle,
        **({'sft_plan': plan_config} if plan_config is not None else {}),
    )
    print(json.dumps(metrics, sort_keys=True))


if __name__ == "__main__":
    main()
