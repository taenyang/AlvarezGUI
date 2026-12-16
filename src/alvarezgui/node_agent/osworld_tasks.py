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
from pathlib import Path, PurePosixPath
from typing import Any, Callable
from urllib.parse import urlparse

DEFAULT_TASKS_DIR = Path("var/osworld/evaluation_examples/examples")
_SETS_FILE = Path(__file__).with_name("osworld_task_sets.json")


class UnsupportedOsworldTask(ValueError):
    """The task's setup or evaluator needs something this runtime does not implement yet."""


def tasks_dir() -> Path:
    return Path(os.environ.get("ALVAREZ_OSWORLD_TASKS_DIR", DEFAULT_TASKS_DIR))


def parse_app_image(app_image: str) -> tuple[str, str] | None:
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

GETTERS = frozenset({"literal", "rule", "vm_command_line", "vm_file", "cloud_file", "cache_file"})

# Setup step types forwarded to the guest's /setup/<type> endpoint plus the three the client runs
# itself. Everything else (googledrive, login, chrome tabs, act, replay, proxy) is refused before
# the desktop is touched.
SETUP_STEPS = frozenset({
    "execute", "execute_with_verification", "launch", "open",
    "activate_window", "close_window", "change_wallpaper", "command", "sleep", "download",
})


def _exact_match(result: Any, rules: dict[str, Any]) -> float:
    return 1.0 if result == rules["expected"] else 0.0


def _literal_match(result: Any, expected: Any, **options: Any) -> float:
    kind = options.get("type", "str")
    ignore_case = options.get("ignore_case", False)
    if kind == "str":
        got, want = str(result), str(expected)
        return float(got.lower() == want.lower() if ignore_case else got == want)
    if kind == "list":
        if not isinstance(result, (list, tuple)) or not isinstance(expected, (list, tuple)):
            return 0.0
        if len(result) != len(expected):
            return 0.0
        got = [str(item) for item in result]
        want = [str(item) for item in expected]
        if ignore_case:
            got, want = [item.lower() for item in got], [item.lower() for item in want]
        return float(got == want)
    raise UnsupportedOsworldTask(f"unsupported literal_match type: {kind!r}")


def _check_include_exclude(result: Any, rules: dict[str, Any]) -> float:
    if result is None:
        return 0.0
    include = rules.get("include", [])
    exclude = rules.get("exclude", [])
    text = str(result)
    return float(all(item in text for item in include) and all(item not in text for item in exclude))


def _match_in_list(result: Any, rules: dict[str, Any]) -> float:
    return float(result in rules["expected"])


def _is_in_list(result: Any, rules: dict[str, Any]) -> float:
    return float(rules["expected"] in result)


def _check_json_settings(actual: str | None, rules: dict[str, Any]) -> float:
    if not actual:
        return 0.0
    try:
        data = json.loads(Path(actual).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0.0
    expected = rules.get("expected") or {}
    return float(all(key in data and data[key] == value for key, value in expected.items()))


def _check_direct_json_object(result: Any, rules: dict[str, Any]) -> float:
    if isinstance(result, str):
        try:
            result = json.loads(result.strip())
        except ValueError:
            # Some getters print Python dicts; accept that shape without evaluating code.
            try:
                import ast

                result = ast.literal_eval(result.strip())
            except (ValueError, SyntaxError, RecursionError):
                return 0.0
    if not isinstance(result, dict):
        return 0.0
    expected = rules.get("expected") or {}
    if any(value == "__EVALUATION_FAILED__" for value in expected.values()):
        return 0.0
    if rules.get("expect_in_result", False):
        return float(all(key in expected and expected[key] == value for key, value in result.items()))
    for key, value in expected.items():
        if rules.get("ignore_list_order", False) and isinstance(value, list):
            if sorted(value) != sorted(result.get(key) or []):
                return 0.0
        elif result.get(key) != value:
            return 0.0
    return 1.0


def _compare_text_file(actual: str | None, expected: str | None, **options: Any) -> float:
    if not actual or not expected:
        return 0.0
    try:
        got = Path(actual).read_text(encoding="utf-8", errors="replace")
        want = Path(expected).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0.0
    for pattern in options.get("ignore_lines", []):
        got = re.sub(pattern, "", got, flags=re.MULTILINE)
        want = re.sub(pattern, "", want, flags=re.MULTILINE)
    if options.get("ignore_blanks", False):
        got = re.sub(r"\s+", " ", re.sub(r"[\t\n]", " ", got).strip())
        want = re.sub(r"\s+", " ", re.sub(r"[\t\n]", " ", want).strip())
    if options.get("ignore_case", False):
        got, want = got.lower(), want.lower()
    return float(got == want)


METRICS: dict[str, Callable[..., float]] = {
    "exact_match": _exact_match,
    "literal_match": _literal_match,
    "check_include_exclude": _check_include_exclude,
    "match_in_list": _match_in_list,
    "is_in_list": _is_in_list,
    "check_json_settings": _check_json_settings,
    "check_direct_json_object": _check_direct_json_object,
    "compare_text_file": _compare_text_file,
}


def _spec_supported(spec: Any) -> bool:
    return not isinstance(spec, dict) or "type" not in spec or spec["type"] in GETTERS


def steps_supported(steps: Any) -> bool:
    return all(isinstance(step, dict) and step.get("type") in SETUP_STEPS for step in steps or [])


def evaluator_supported(evaluator: Any) -> bool:
    if not isinstance(evaluator, dict):
        return False
    funcs = evaluator.get("func")
    funcs = funcs if isinstance(funcs, list) else [funcs]
    if not funcs or any(metric(func) is None for func in funcs):
        return False
    results = evaluator.get("result")
    results = results if isinstance(results, list) else [results]
    expected = evaluator.get("expected") or []
    expected = expected if isinstance(expected, list) else [expected]
    return (all(_spec_supported(spec) for spec in results)
            and all(_spec_supported(spec) for spec in expected)
            and steps_supported(evaluator.get("postconfig")))


# `infeasible` exists upstream as a no-op; it needs the agent's give-up signal, which this
# runtime does not record yet, so those tasks stay out instead of silently scoring 0.
DEFERRED = frozenset({"infeasible"})


def metric(name: str) -> Callable[..., float] | None:
    """Local metrics first (tested here), then the pinned checkout's own implementations."""
    local = METRICS.get(name)
    if local is not None:
        return local
    if name in DEFERRED:
        return None
    upstream = _upstream_metrics()
    found = getattr(upstream, name, None) if upstream is not None else None
    return found if callable(found) else None


def upstream_root() -> Path | None:
    """tasks_dir is <checkout>/evaluation_examples/examples; desktop_env sits beside it."""
    override = os.environ.get("ALVAREZ_OSWORLD_ROOT")
    candidates = [Path(override)] if override else []
    candidates += list(tasks_dir().parents[:3])
    return next((path for path in candidates if (path / "desktop_env/evaluators/metrics").is_dir()), None)


@functools.cache
def _upstream_metrics() -> Any | None:
    # Any missing optional dependency fails the whole package import; the local metrics still work.
    name = "desktop_env.evaluators.metrics"
    if name in sys.modules:
        return sys.modules[name]
    root = upstream_root()
    if root is None:
        return None
    sys.path.insert(0, str(root))
    try:
        return importlib.import_module(name)
    except Exception:
        return None
    finally:
        sys.path.remove(str(root))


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
        args = [resolve(results[index], getter)]
        if index < len(expecteds) and expecteds[index]:
            args.append(resolve(expecteds[index], getter))
        try:
            values.append(float(metric_fn(*args, **(option_list[index] or {}))))
        except FileNotFoundError:
            values.append(0.0)  # upstream scores a missing file as a failure, not an error
    # Upstream: "and" short-circuits on a zero then averages, "or" short-circuits on a one.
    if evaluator.get("conj", "and") == "and":
        return 0.0 if any(value == 0.0 for value in values) else sum(values) / len(values)
    return 1.0 if any(value == 1.0 for value in values) else max(values)


# -- task sets ------------------------------------------------------------------------------

def _task_sets() -> dict[str, dict[str, Any]]:
    try:
        manifest = json.loads(_SETS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    sets: dict[str, dict[str, Any]] = {}
    for purpose, label in (("train", "OSWorld 训练"), ("eval", "OSWorld 评测")):
        entries = [entry for entry in manifest.get(purpose, []) if parse_app_image(f"osworld:{entry}")]
        if entries:
            sets[f"osworld-{purpose}"] = {
                "label": label,
                "purpose": purpose,
                "tasks": [{"task_type": "osworld", "app_image": f"osworld:{entry}"} for entry in entries],
            }
    return sets


TASK_SETS = _task_sets()
