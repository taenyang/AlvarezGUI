"""osworld tasks: app_image `osworld:<domain>/<example_id>`, graded by the task's own evaluator.

Task definitions are not vendored: the worker reads them from a pinned upstream checkout
(ALVAREZ_OSWORLD_TASKS_DIR). Only the set membership lives in osworld_task_sets.json, so the
control plane and every worker agree on a task set without sharing a directory.

The metric names and calling convention mirror the pinned checkout's desktop_env.evaluate():
`metric(result, expected, **options)`, `expected` resolved through a getter (usually `rule`,
which yields the getter's `rules` dict), `func` allowed to be a list with `conj` combining them.
"""

from __future__ import annotations

import functools
import importlib
import json
import os
import re
import sys
import threading
from pathlib import Path, PurePosixPath
from typing import Any, Callable
from urllib.parse import urlparse

from alvarezgui.node_agent import osworld_v2_tasks as v21

DEFAULT_TASKS_DIR = Path("var/osworld/evaluation_examples/examples")
_SETS_FILE = Path(__file__).with_name("osworld_task_sets.json")


class UnsupportedOsworldTask(ValueError):
    """The task's setup or evaluator needs something this runtime does not implement yet."""


def tasks_dir() -> Path:
    return Path(os.environ.get("ALVAREZ_OSWORLD_TASKS_DIR", DEFAULT_TASKS_DIR))


def parse_app_image(app_image: str) -> tuple[str, str] | None:
    if app_image.startswith(v21.PREFIX) and app_image not in v21.IMAGES:
        return None
    match = re.fullmatch(r"osworld:([A-Za-z0-9_-]+)/([A-Za-z0-9_.-]+)", app_image)
    return None if match is None else (match.group(1), match.group(2))


@functools.cache
def load_task(directory: str, domain: str, example_id: str) -> dict[str, Any]:
    path = Path(directory) / domain / f"{example_id}.json"
    try:
        task = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise UnsupportedOsworldTask(f"cannot read osworld task {domain}/{example_id}: {exc}") from exc
    for key in ("instruction", "evaluator"):
        if key not in task:
            raise UnsupportedOsworldTask(f"osworld task {domain}/{example_id} has no {key!r}")
    return task


def instruction(domain: str, example_id: str, directory: Path | None = None) -> str:
    if f'osworld:{domain}/{example_id}' in v21.IMAGES:
        # Only a label until mark_running_env stores the worker's actual task instruction.
        return f'OSWorld V2.1 · {example_id}'
    return format_instruction(load_task(str(directory or tasks_dir()), domain, example_id)["instruction"])


def format_instruction(goal: str) -> str:
    """The task goal only: the action schemas come from the desktop output format's prompt suffix,
    so recorded rows, training and serving all see one consistent action list."""
    return goal.strip()


IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"})


def image_urls(task: dict[str, Any]) -> list[str]:
    """The images the task's setup puts on the desktop: the goal is usually about one of them."""
    urls: list[str] = []
    for step in task.get("config") or []:
        if not isinstance(step, dict) or step.get("type") != "download":
            continue
        for file in (step.get("parameters") or {}).get("files") or []:
            url = file.get("url") if isinstance(file, dict) else None
            if isinstance(url, str) and PurePosixPath(urlparse(url).path).suffix.lower() in IMAGE_SUFFIXES:
                urls.append(url)
    return urls


# -- evaluator ------------------------------------------------------------------------------

GETTERS = frozenset({'literal', 'rule', 'vm_command_line', 'vm_command_error', 'vm_file', 'cloud_file', 'cache_file'})


def local_getter(spec: dict[str, Any]) -> bool:
    # The pinned image getter owns content validation/retries. Keep its strict
    # transport semantics; simple and multi-file reads share the local transport.
    return spec['type'] in GETTERS and not (
        spec['type'] == 'vm_file' and (spec.get('validate_image') or spec.get('time_suffix'))
    )

# Explicit allowlist: never dispatch arbitrary setup methods from a task JSON.
SETUP_STEPS = frozenset({
    "execute", "execute_with_verification", "launch", "open", "activate_window", "close_window",
    "change_wallpaper", "command", "sleep", "download", "chrome_open_tabs", "chrome_close_tabs",
    "chrome_inject_js", "update_browse_history", "host_reference_date", "googledrive", "login",
})
DRIVE_STEPS = frozenset({"googledrive", "login"})


def drive_settings_dir() -> Path | None:
    # A dedicated disposable account is mandatory: upstream setup may delete Drive files.
    value = os.environ.get("ALVAREZ_OSWORLD_DRIVE_SETTINGS_DIR")
    if not value:
        return None
    path = Path(value).resolve()
    return path if all((path / name).is_file() for name in ("google/settings.json", "googledrive/settings.yml")) else None


def requires_drive(task: dict[str, Any]) -> bool:
    evaluator = task["evaluator"]
    steps = (task.get("config") or []) + (evaluator.get("postconfig") or [])
    return any(step["type"] in DRIVE_STEPS for step in steps) or any(
        isinstance(spec, dict) and spec.get("type") == "googledrive_file"
        for key in ("result", "expected")
        for spec in (evaluator[key] if isinstance(evaluator.get(key), list) else [evaluator.get(key)])
    )


_import_lock = threading.RLock()


def upstream_module(name: str) -> Any:
    # An entry in sys.modules can still be under construction in another worker thread.
    # Let importlib wait for it, and serialize temporary changes to the checkout search path.
    with _import_lock:
        if name in sys.modules:
            return importlib.import_module(name)
        root = upstream_root()
        if root is None:
            raise UnsupportedOsworldTask("OSWorld checkout not found; set ALVAREZ_OSWORLD_TASKS_DIR")
        sys.path.insert(0, str(root))
        try:
            return importlib.import_module(name)
        except ImportError as exc:
            raise UnsupportedOsworldTask(f"cannot import {name}: {exc}") from exc
        finally:
            sys.path.remove(str(root))


def upstream_getter(kind: str) -> Callable[..., Any] | None:
    if kind == "replay":  # Not used by the official benchmark.
        return None
    module = upstream_module("desktop_env.evaluators.getters")
    getter = getattr(module, f"get_{kind}", None)
    return getter if callable(getter) else None


def _spec_supported(spec: Any) -> bool:
    if not isinstance(spec, dict) or "type" not in spec:
        return True
    kind = spec["type"]
    if local_getter(spec):
        return True
    return upstream_getter(kind) is not None


def steps_supported(steps: Any) -> bool:
    return all(isinstance(step, dict) and step.get("type") in SETUP_STEPS for step in steps or [])


def evaluator_supported(evaluator: Any) -> bool:
    if not isinstance(evaluator, dict) or not steps_supported(evaluator.get("postconfig")):
        return False
    funcs = evaluator.get("func")
    if funcs == "infeasible":
        return True  # Scored against the terminal action, not a getter.
    funcs = funcs if isinstance(funcs, list) else [funcs]
    if not funcs or any(not isinstance(func, str) or metric(func) is None for func in funcs):
        return False
    results = evaluator.get("result")
    results = results if isinstance(results, list) else [results]
    expected = evaluator.get("expected") or []
    expected = expected if isinstance(expected, list) else [expected]
    return ("result" in evaluator and len(results) == len(funcs)
            and (not expected or len(expected) == len(funcs))
            and all(_spec_supported(spec) for spec in results + expected))


def metric(name: str) -> Callable[..., float] | None:
    if name == "infeasible":
        return None
    # The checkout is the single source of truth. A missing dependency must
    # fail initialization, never silently change the score for that task.
    found = getattr(_upstream_metrics(), name, None)
    return found if callable(found) else None


def upstream_root() -> Path | None:
    """tasks_dir is <checkout>/evaluation_examples/examples; desktop_env sits beside it."""
    override = os.environ.get("ALVAREZ_OSWORLD_ROOT")
    candidates = [Path(override)] if override else []
    candidates += list(tasks_dir().parents[:3])
    return next((path for path in candidates if (path / "desktop_env/evaluators/metrics").is_dir()), None)


@functools.cache
def _upstream_metrics() -> Any:
    return upstream_module("desktop_env.evaluators.metrics")


def resolve(spec: Any, getter: Callable[[dict[str, Any]], Any]) -> Any:
    return getter(spec) if isinstance(spec, dict) and "type" in spec else spec


def score(evaluator: dict[str, Any], getter: Callable[[dict[str, Any]], Any]) -> float:
    funcs = evaluator["func"] if isinstance(evaluator["func"], list) else [evaluator["func"]]
    results = evaluator["result"] if isinstance(evaluator["result"], list) else [evaluator["result"]]
    expecteds = evaluator.get("expected") or []
    expecteds = expecteds if isinstance(expecteds, list) else [expecteds]
    options = evaluator.get("options") or {}
    option_list = options if isinstance(options, list) else [options] * len(funcs)
    values: list[float] = []
    for index, func in enumerate(funcs):
        metric_fn = metric(func)
        if metric_fn is None:
            raise UnsupportedOsworldTask(f"unsupported osworld metric: {func!r}")
        try:
            result = resolve(results[index], getter)
        except FileNotFoundError:
            value = 0.0  # Missing submission, not a missing reference fixture.
        else:
            args = [result]
            if index < len(expecteds) and expecteds[index]:
                args.append(resolve(expecteds[index], getter))
            value = float(metric_fn(*args, **(option_list[index] or {})))
        if evaluator.get("conj", "and") == "and" and value == 0.0:
            return 0.0
        if evaluator.get("conj") == "or" and value == 1.0:
            return 1.0
        values.append(value)
    return max(values) if evaluator.get("conj") == "or" else sum(values) / len(values)


# -- task sets ------------------------------------------------------------------------------

def _manifest() -> dict[str, list[str]]:
    try:
        return json.loads(_SETS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def no_drive_tasks() -> list[str]:
    """All official no-Drive entries, including those awaiting verification."""
    return [entry for entry in _manifest()["eval"] if parse_app_image(f"osworld:{entry}")]


DRIVE_TASKS = frozenset(_manifest().get("drive", []))


def _task_sets() -> dict[str, dict[str, Any]]:
    manifest = _manifest()
    sets: dict[str, dict[str, Any]] = {}

    def add(name: str, label: str, entries: list[str], purpose: str = "eval") -> None:
        entries = [entry for entry in entries if parse_app_image(f"osworld:{entry}")]
        if entries:
            sets[name] = {
                "label": label, "purpose": purpose,
                "tasks": [{"task_type": "osworld", "app_image": f"osworld:{entry}"} for entry in entries],
            }

    train = manifest.get("train", [])
    evaluation = manifest.get("eval", [])
    drive = manifest.get("drive", [])
    add("osworld-train", "OSWorld 训练", train, "train")
    if "pending" in manifest:
        # Keep the official ordering and store each large list only once. Drive tasks have
        # not been verified and belong exclusively to the pending half of the split.
        pending = set(manifest["pending"])
        if not pending.issubset(evaluation) or set(drive).intersection(evaluation):
            raise ValueError("invalid OSWorld verification split")
        add("osworld-eval-verified", "OSWorld 实机验收通过", [e for e in evaluation if e not in pending])
        add("osworld-eval-pending", "OSWorld 待验收（含需专用账号的 Drive 题）",
            [e for e in evaluation if e in pending] + drive)
    if drive and drive_settings_dir() and evaluation:
        add("osworld-eval-full", "OSWorld 全量评测（含专用 Drive 账号重置）", evaluation + drive)
    return sets


TASK_SETS = {**_task_sets(), v21.SET_NAME: v21.TASK_SET}
