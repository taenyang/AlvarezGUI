"""Shared policy prompts and strict output schemas; inference never repairs predictions."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from alvarezgui import working_memory as wm, transition as tr, native_tools as nt
from alvarezgui.action import COORDINATE_SCALE, validate_action


OUTPUT_FORMATS = ("action-v1", "thought-action-v1", "desktop-action-v1", "desktop-thought-action-v1", *wm.FORMATS)
OutputFormat = Literal[*OUTPUT_FORMATS]
# Each format fixes the prompt, the action space and the token budget. The desktop pair is the osworld
# protocol: same JSON shape, but a Linux desktop's actions. Keeping them separate formats (not a flag)
# means a checkpoint, its training rows and serving can never mix the two action spaces.
FORMAT_ACTION_SPACES = {
    **nt.SPACES, "action-v1": "android", "thought-action-v1": "android", wm.FORMAT: "android", tr.ANDROID: "android", tr.DESKTOP: "desktop",
    "desktop-action-v1": "desktop", "desktop-thought-action-v1": "desktop", wm.DESKTOP_FORMAT: "desktop",
}
THOUGHT_FORMATS = frozenset({"thought-action-v1", "desktop-thought-action-v1", *wm.FORMATS})
# A base model learns its format from the prompt, so serving picks one from the task's action space
# and the checkpoint's family (thought or not).
_FORMAT_FOR = {("android", False): "action-v1", ("android", True): "thought-action-v1",
               ("desktop", False): "desktop-action-v1", ("desktop", True): "desktop-thought-action-v1"}


def invalid_policy_output(error: str) -> bool:
    """Match decoder/invalid-control errors, not unrelated HTTP 422 validation failures."""
    detail = error.removeprefix("model service returned HTTP 422: ")
    return any(detail == prefix or detail.startswith((prefix + ";", prefix + ":"))
               for prefix in ("invalid action output", *(f"invalid {fmt} output" for fmt in OUTPUT_FORMATS)))


def format_for(action_space: str, thought: bool) -> str:
    return _FORMAT_FOR[(action_space, thought)]


def action_space_for(task_type: str) -> str:
    """The device a task runs on; every other task type is a phone."""
    return "desktop" if task_type == "osworld" else "android"
# thought-action-v1 adds one leading "thought" key: the policy states what it sees and intends before
# acting, and that sentence then appears in its own history. The action keys are identical, so a
# thought checkpoint executes through the same runtime as an action-v1 one.
POLICY_SUFFIXES = {
    "action-v1": (
        "Coordinates are normalized to the screenshot: integers 0..999 on each axis, (0,0) top-left and (999,999) bottom-right, whatever the device resolution.\n"
        "Return exactly one JSON object and nothing else. Use exactly one of these schemas: "
        '{"type":"tap","x":integer,"y":integer}, '
        '{"type":"swipe","x1":integer,"y1":integer,"x2":integer,"y2":integer,"duration_ms":integer}, '
        '{"type":"text","text":"..."}, {"type":"back"}, '
        '{"type":"wait","duration_ms":integer}, or {"type":"terminate","reason":"..."}. '
        "Never output a key named action, an action list, parentheses, Markdown, or explanation."
    ),
    "thought-action-v1": (
        "Coordinates are normalized to the screenshot: integers 0..999 on each axis, (0,0) top-left and (999,999) bottom-right, whatever the device resolution.\n"
        "Return exactly one JSON object and nothing else, starting with a \"thought\" key of at most 30 words "
        "that says what you see and what you intend. Use exactly one of these schemas: "
        '{"thought":"...","type":"tap","x":integer,"y":integer}, '
        '{"thought":"...","type":"swipe","x1":integer,"y1":integer,"x2":integer,"y2":integer,"duration_ms":integer}, '
        '{"thought":"...","type":"text","text":"..."}, {"thought":"...","type":"back"}, '
        '{"thought":"...","type":"wait","duration_ms":integer}, or {"thought":"...","type":"terminate","reason":"..."}. '
        "Never output a key named action, an action list, parentheses, Markdown, or text outside the JSON."
    ),
    "desktop-action-v1": (
        "Coordinates are normalized to the screenshot: integers 0..999 on each axis, (0,0) top-left and (999,999) bottom-right, whatever the screen resolution.\n"
        "Return exactly one JSON object and nothing else. Use exactly one of these schemas: "
        '{"type":"tap","x":integer,"y":integer}, {"type":"double_click","x":integer,"y":integer}, '
        '{"type":"right_click","x":integer,"y":integer}, '
        '{"type":"swipe","x1":integer,"y1":integer,"x2":integer,"y2":integer,"duration_ms":integer}, '
        '{"type":"scroll","x":integer,"y":integer,"dy":integer}, {"type":"text","text":"..."}, '
        '{"type":"hotkey","keys":["ctrl","s"]}, {"type":"enter"}, '
        '{"type":"wait","duration_ms":integer}, {"type":"infeasible"}, or {"type":"terminate","reason":"..."}. '
        "Use infeasible only if the task is impossible, not when finished or unsure. "
        "tap is a left click, swipe drags with the left button, and scroll dy counts wheel notches (positive scrolls down). "
        "Never output a key named action, an action list, parentheses, Markdown, or explanation."
    ),
    "desktop-thought-action-v1": (
        "Coordinates are normalized to the screenshot: integers 0..999 on each axis, (0,0) top-left and (999,999) bottom-right, whatever the screen resolution.\n"
        "Return exactly one JSON object and nothing else, starting with a \"thought\" key of at most 30 words "
        "that says what you see and what you intend. Use exactly one of these schemas: "
        '{"thought":"...","type":"tap","x":integer,"y":integer}, {"thought":"...","type":"double_click","x":integer,"y":integer}, '
        '{"thought":"...","type":"right_click","x":integer,"y":integer}, '
        '{"thought":"...","type":"swipe","x1":integer,"y1":integer,"x2":integer,"y2":integer,"duration_ms":integer}, '
        '{"thought":"...","type":"scroll","x":integer,"y":integer,"dy":integer}, {"thought":"...","type":"text","text":"..."}, '
        '{"thought":"...","type":"hotkey","keys":["ctrl","s"]}, {"thought":"...","type":"enter"}, '
        '{"thought":"...","type":"wait","duration_ms":integer}, {"thought":"...","type":"infeasible"}, '
        'or {"thought":"...","type":"terminate","reason":"..."}. '
        "Use infeasible only if the task is impossible, not when finished or unsure. "
        "tap is a left click, swipe drags with the left button, and scroll dy counts wheel notches (positive scrolls down). "
        "Never output a key named action, an action list, parentheses, Markdown, or text outside the JSON."
    ),
}
POLICY_SUFFIXES[wm.FORMAT] = (
    'Coordinates are normalized integers 0..999 over the screenshot. Return exactly one JSON object, '
    'starting with "thought" (at most 64 words describing observations and intended action), '
    'then "memory_update", then one flat Android action. Example: '
    '{"thought":"Open the folder.","memory_update":{},"type":"tap","x":300,"y":400}. '
    'Actions: tap(x,y), long_press(x,y,duration_ms), swipe(x1,y1,x2,y2,duration_ms), text(text), '
    'back, home, enter, wait(duration_ms), terminate(reason,optional answer). ' + wm.RULES
)
# A thought costs tokens before the action; action-v1 keeps its 128 so existing checkpoints are untouched.
POLICY_SUFFIXES[wm.DESKTOP_FORMAT] = (
    'Coordinates are normalized integers 0..999 over the screenshot. Return exactly one JSON object, '
    'starting with "thought" (at most 64 words describing observations and intended action), '
    'then "memory", then one flat desktop action. Actions: tap(x,y), double_click(x,y), right_click(x,y), '
    'swipe(x1,y1,x2,y2,duration_ms), scroll(x,y,dy), hotkey(keys), text(text), enter, wait(duration_ms), '
    'infeasible, terminate(reason). Use a list of key names for hotkey. Positive dy scrolls down. '
    'Use infeasible only if impossible, not when finished or unsure. '
)
POLICY_SUFFIXES[tr.ANDROID] = POLICY_SUFFIXES[wm.FORMAT]
POLICY_SUFFIXES[tr.DESKTOP] = POLICY_SUFFIXES[wm.DESKTOP_FORMAT]
POLICY_SUFFIXES.update(dict.fromkeys(nt.SPACES, nt.RULES))
MAX_TOKENS = {**dict.fromkeys(nt.VISUAL, tr.OUTPUT_TOKENS), wm.DESKTOP_FORMAT: wm.OUTPUT_TOKENS,
              wm.FORMAT: wm.OUTPUT_TOKENS, "action-v1": 128, "thought-action-v1": 256,
              "desktop-action-v1": 128, "desktop-thought-action-v1": 256}


# Formal evaluation uses the full window; training and collection follow the checkpoint.
MAX_HISTORY = 16
# The thought-action-v1 prompt asks for "at most 30 words"; training targets must obey it.
THOUGHT_MAX_WORDS = 30


# Recorded alongside an action but never executed: the reasoning behind it and what it did.
HISTORY_ANNOTATIONS = ("thought", "screen_changed", "foreground")


def format_history_action(action: dict[str, Any], history_outcomes: bool = False,
                          space: str = "android", *, allow_open_app: bool = False, allow_ask_user: bool = False) -> str:
    """One previous action as the prompt shows it: why it was taken and what it was.

    ``history_outcomes`` is opt-in per checkpoint: serving the foreground package to a checkpoint that
    never saw it made the model copy the annotation into its reply (22/84 AndroidWorld episodes, 12-01).
    """
    if not isinstance(action, dict):
        return json.dumps(validate_action(action, space), separators=(",", ":"), ensure_ascii=False)
    bare = {key: item for key, item in action.items() if key not in HISTORY_ANNOTATIONS}
    rendered = json.dumps(validate_action(bare, space, allow_open_app=allow_open_app, allow_ask_user=allow_ask_user), separators=(",", ":"), ensure_ascii=False)
    thought = action.get("thought")
    if isinstance(thought, str) and thought.strip():
        rendered = f"{thought.strip()} {rendered}"
    if history_outcomes:
        foreground = action.get("foreground")
        if isinstance(foreground, str) and foreground.strip():
            return f"{rendered} -> {foreground.strip()}"
    return rendered


def _desktop_example(output_format: str, kind: str = 'tap') -> str:
    example: dict[str, Any] = {'thought': 'Select the target.'} if output_format in THOUGHT_FORMATS else {}
    if output_format == wm.DESKTOP_FORMAT:
        example['memory'] = {}
    example['type'] = kind
    if kind == 'swipe':
        example.update(x1=320, y1=640, x2=520, y2=400, duration_ms=500)
    else:
        example.update(x=320, y=640)
    return json.dumps(example, separators=(',', ':'))


def retry_hint(raw_output: str, output_format: str = "action-v1") -> str:
    """Tell the model what was wrong with its rejected output, so a retry is not the same greedy output.

    Only for interactive and collection retries. Queue evaluations never re-ask.

    The fault is named by re-validating the rejected text with the same parser serving used, because a
    generic "the JSON was wrong" is not actionable: 41 of 160 recorded rejections were well-formed JSON
    whose coordinates were quoted strings, and the old fixed text told those replies to fix "y" -- which
    was already present. The tail is quoted rather than the head: a thought-action-v1 reply leads with
    its thought, so the first 160 characters never reach the coordinates that were actually rejected.
    """
    if output_format in nt.SPACES:
        return "\nRejected. Return observation, memory, thought and the required intent/recovery or verification. Then make exactly one valid native tool call."
    fault = ""
    try:
        # Consumers lack checkpoint metadata. Diagnose flat v3 action errors without
        # treating the write itself as the fault. This never authorizes a retry action.
        profile = None
        if output_format in wm.FORMATS:
            value = json.loads(raw_output or "")
            delta = value.get('memory_update') if isinstance(value, dict) else None
            if isinstance(value, dict) and 'memory' in value:
                profile = wm.PATCH  # diagnostic only; the server validates the actual profile
            elif wm.operations(delta, wm.GATED) is not delta:
                profile = wm.GATED
        parse_policy_output(raw_output or "", output_format, memory_profile=profile)
    except (ValueError, TypeError) as exc:
        fault = str(exc)[:120]
    if FORMAT_ACTION_SPACES.get(output_format) == 'desktop' and fault:
        # Identify the action for a syntax hint only. Never infer missing values
        # or turn a rejected prediction into an executable action.
        match = re.search(r'"type"\s*:\s*"(tap|double_click|right_click|swipe)"', raw_output or '')
        if match:
            kind = match[1]
            keys = '"x1", "y1", "x2", "y2"' if kind == 'swipe' else '"x", "y"'
            return (f'\nYour previous reply was rejected ({fault}). Write each of {keys} exactly once '
                    f'with unquoted integer values. Example syntax only: {_desktop_example(output_format, kind)}. '
                    'Use actual target coordinates. Return one JSON object.')[:400]
    preview = (raw_output or "")[-160:]
    return ("\nYour previous reply was rejected" + (f" ({fault})" if fault else "") +
            f". It ended with: {preview!r}. Reply with one corrected JSON object and nothing else.")[:400]


def policy_instruction(instruction: str, output_format: str = "action-v1",
                       history: list[dict[str, Any]] | None = None, hint: str | None = None,
                       history_outcomes: bool = False, *, memory: dict | None = None,
                       memory_profile: str | None = None, allow_open_app: bool = False, allow_ask_user: bool = False) -> str:
    """The exact user prompt: the task, then (if any) this episode's previous actions, then the schema.

    Without history and hint the prompt is unchanged, so checkpoints trained before them keep their prompts.
    ``history_outcomes`` must match the checkpoint's training data (see ``policy_history_outcomes``).
    """
    if output_format not in OUTPUT_FORMATS:
        raise ValueError(f"unsupported output format: {output_format!r}")
    wm.validate_profile(output_format, memory_profile)
    if allow_open_app and FORMAT_ACTION_SPACES[output_format] != 'android':
        raise ValueError('open_app requires Android')
    if output_format in nt.SPACES:
        instruction = nt.goal(instruction, output_format)
    if history:
        history = wm.compact_history(history, memory_profile)
    past = ""
    if history:
        lines = []
        for item in history:
            action = {k: v for k, v in item.items() if k != 'transition'} if output_format in nt.VISUAL else item
            rendered = format_history_action(action, history_outcomes, FORMAT_ACTION_SPACES[output_format],
                                             allow_open_app=allow_open_app, allow_ask_user=allow_ask_user)
            lines.append(tr.history_line(item, rendered, native=output_format in nt.SPACES) if output_format in nt.VISUAL else rendered)
        past = 'Previous actions in this task, oldest first:\n' + '\n'.join(lines) + '\n'
    if output_format in wm.FORMATS:
        past += wm.rendered({} if memory is None else memory)
    suffix = POLICY_SUFFIXES[output_format]
    if memory_profile in wm.SLOTTED:
        wm.apply({} if memory is None else memory, {}, profile=memory_profile, fmt=output_format)
        suffix = suffix.removesuffix(wm.RULES)
        if output_format in nt.SPACES:
            suffix += nt.MEMORY_RULES
            if output_format == nt.DESKTOP:
                suffix += ' For infeasible use verification {blocked_by:visible evidence of impossibility} instead.'
            elif nt.needs_answer(output_format, instruction):
                suffix += ' This question requires a nonempty answer argument to finish.'
        elif memory_profile in wm.V4:
            suffix = suffix.replace('"memory_update"', '"memory"') + wm.V4_RULES[memory_profile]
        else:
            suffix += wm.GATED_RULES
    elif memory_profile == wm.COMPACT:
        suffix += (' Keep exact cross-screen facts in source_1, source_2, etc. Replace progress or blocker '
                   'when the screen confirms a change. Delete resolved blockers. Do not log navigation.')
    if allow_ask_user and output_format == nt.DESKTOP:
        suffix += ' Use ask_user only to clarify missing information. A question costs one step.'
    if allow_open_app and output_format in nt.SPACES:
        suffix += ' Prefer open_app for launching installed apps.'
    elif allow_open_app:
        suffix = suffix.replace('Actions: tap(x,y)', 'Actions: open_app(app_name), tap(x,y)')
        suffix += ('\nTo open an app, prefer the additional flat action {"type":"open_app","app_name":"<app name>"} '
                   'with the same required fields as other actions. Choose the app yourself. Each attempt costs '
                   'one step. If the app is not installed, nothing happens. Use the drawer only if necessary.')
    if output_format in nt.VISUAL:
        if history_outcomes:
            raise ValueError('V6 must not use system foreground metadata')
        count = min(len(history or []), tr.FRAMES)
        suffix += f'\nPrior screenshots: {count}. ' + (nt.FEEDBACK if output_format in nt.SPACES else tr.RULES)
    return f"{instruction}\n{past}{suffix}{hint or ''}"


def policy_history_outcomes(policy: dict[str, Any]) -> bool:
    """Whether a checkpoint's prompts carry "-> <package>" after each past action.

    Absent means False: no dataset built so far carries them, and the checkpoints trained on those
    datasets saw history lines without them.
    """
    value = policy.get("history_outcomes", False)
    if not isinstance(value, bool):
        raise ValueError("invalid checkpoint history_outcomes")
    return value


def history_steps(policy: dict[str, Any]) -> int:
    """How many previous actions a checkpoint was trained to see (0 for checkpoints that predate history)."""
    wm.validate_profile(policy.get('output_format'), policy.get('memory_profile'))
    if policy.get('output_format') in wm.FORMATS:
        budget = MAX_TOKENS[policy['output_format']]
        if (policy.get('history_steps') != wm.WINDOW or policy.get('max_tokens', budget) != budget
                or policy.get('memory_tokens', wm.MEMORY_TOKENS) != wm.MEMORY_TOKENS
                or policy.get('thought_max_words', wm.WORDS) != wm.WORDS or policy.get('history_outcomes')):
            raise ValueError('incompatible memory policy configuration')
    steps = policy.get("history_steps", 0)
    if type(steps) is not int or not 0 <= steps <= MAX_HISTORY:
        raise ValueError("invalid checkpoint history_steps")
    return steps


def recent(history: list[dict[str, Any]], steps: int) -> list[dict[str, Any]]:
    return history[-steps:] if steps else []


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant: {value}")


def parse_policy_output(raw_output: str, output_format: str = "action-v1", *,
                        memory_profile: str | None = None, allow_open_app: bool = False,
                        allow_ask_user: bool = False, audit=None) -> dict[str, Any]:
    """Validate a complete policy prediction and return its executable action."""
    if output_format not in OUTPUT_FORMATS:
        raise ValueError(f"unsupported output format: {output_format!r}")
    if output_format == wm.DESKTOP_FORMAT or output_format in nt.VISUAL:
        wm.validate_profile(output_format, memory_profile)
        if allow_open_app and output_format not in (tr.ANDROID, nt.ANDROID):
            raise ValueError('open_app requires Android')
    if not isinstance(raw_output, str):
        raise ValueError("policy output must be a string")
    value = (nt.parse(raw_output, output_format, allow_open_app, allow_ask_user, audit=audit) if output_format in nt.SPACES else
             json.loads(raw_output, object_pairs_hook=_object, parse_constant=_reject_constant))
    action_value = value
    if not isinstance(action_value, dict) or not isinstance(action_value.get("type"), str):
        raise ValueError("action must be an object with a string type")
    thought = None
    if output_format in THOUGHT_FORMATS:
        thought = action_value.get("thought")
        if not isinstance(thought, str) or not thought.strip():
            raise ValueError(f"{output_format} requires a non-empty thought")
        action_value = {key: item for key, item in action_value.items() if key != "thought"}
    elif "thought" in action_value:
        raise ValueError(f"{output_format} does not allow a thought key")
    if output_format in wm.FORMATS:
        if len(thought.split()) > wm.WORDS:
            if output_format not in nt.SPACES or not audit:
                raise ValueError('thought exceeds 64 words')
            audit.warnings.append('thought_too_long')
        if audit:
            audit.start('memory')
        update = action_value.pop(wm.output_key(memory_profile), None)
        wm.decode_update({}, update, memory_profile, fmt=output_format)
    transition = {}
    if output_format in nt.VISUAL:
        if audit:
            audit.start('decision')
        transition['transition'] = tr.validate(action_value.pop('transition', None), warnings=[] if audit else None)
        if output_format in nt.SPACES:
            for key in nt.EXTRA:
                if key in action_value:
                    transition[key] = action_value.pop(key)
    if audit:
        audit.passed()
        audit.start('arguments')
    action = validate_action(action_value, FORMAT_ACTION_SPACES[output_format], allow_open_app=allow_open_app,
                             allow_ask_user=allow_ask_user and output_format == nt.DESKTOP)
    for key in ("x", "y", "x1", "y1", "x2", "y2", "duration_ms"):
        if key in action_value and type(action_value[key]) is not int:
            raise ValueError(f"{key} must be an integer")
        if key in action and key != "duration_ms":
            if not 0 <= action[key] < COORDINATE_SCALE:
                raise ValueError(f"{key} is outside the normalized screen")
    if audit:
        audit.passed()
    # The thought rides along so the consumer can record it; the runtime ignores unknown keys.
    if output_format in wm.FORMATS:
        return {'thought': thought, 'memory_update': update, **action, **transition}
    return {**action, "thought": thought} if thought else action
