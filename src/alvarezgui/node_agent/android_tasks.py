from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from alvarezgui.sokoban import LEVEL_COUNTS


class UnsupportedAndroidTask(ValueError):
    """The local Android lab has no safe implementation for this task."""


@dataclass(frozen=True, slots=True)
class AndroidTask:
    """A task whose success can be checked from Android runtime state."""

    task_kind: str
    target_package: str
    target_text: str | None = None
    # Start from the launcher's app list instead of the home screen.
    open_app_drawer: bool = False
    sokoban_level: str | None = None
    # android_world:<TaskName>:<seed>; graded by the task's own is_successful, not package/text.
    android_world: tuple[str, int] | None = None
    # osworld:<domain>/<example_id>; graded by the task's own evaluator in the runtime.
    osworld: tuple[str, str] | None = None
    # (width, height, density) the device is set to before the task starts. The fixtures were
    # calibrated on the image's native 720x1280@320, so that stays their default.
    screen: tuple[int, int, int] = (720, 1280, 320)

    def succeeded(
        self, foreground_package: str | None, ui_text: set[str] | None = None
    ) -> bool:
        return (
            foreground_package == self.target_package
            and (self.target_text is None or self.target_text in (ui_text or set()))
        )

    def reward(
        self,
        foreground_package: str | None,
        *,
        terminated: bool,
        ui_text: set[str] | None = None,
    ) -> dict[str, Any]:
        success = self.succeeded(foreground_package, ui_text)
        return {
            "total": 1.0 if success else 0.0,
            "progress": 1.0 if success else 0.0,
            "success": success,
            "invalid_action": False,
            "safety_penalty": 0.0,
            "reward_version": "android-task-v1",
            "task_kind": self.task_kind,
            "foreground_package": foreground_package,
            "target_text": self.target_text,
            "termination_requested": terminated,
        }


def resolve_android_task(task_type: str, app_image: str) -> AndroidTask:
    if task_type == "android_launch_smoke":
        if app_image not in {"builtin:settings", "android-settings-v1"}:
            raise UnsupportedAndroidTask(
                f"unsupported smoke app_image={app_image!r}; use builtin:settings"
            )
        return AndroidTask(
            task_kind="builtin_app_launch_smoke",
            target_package="com.android.settings",
        )
    if task_type == "android_launch_smoke_drawer" and app_image == "android-settings-v1":
        return AndroidTask(
            task_kind="builtin_app_launch_from_drawer",
            target_package="com.android.settings",
            open_app_drawer=True,
        )
    if task_type == "shopping" and app_image in {"android-shop-v1", "builtin:test-shop"}:
        return AndroidTask(
            task_kind="shopping_fixture",
            target_package="org.chromium.webview_shell",
            target_text="Order complete",
        )
    if task_type == "sokoban":
        base, separator, level = app_image.partition(":")
        known_levels = {
            f"{split}-{index:03d}" for split, count in LEVEL_COUNTS.items() for index in range(count)
        }
        if base == "android-sokoban-v1" and (not separator or level in known_levels):
            return AndroidTask(
                task_kind="sokoban_fixture",
                target_package="org.chromium.webview_shell",
                target_text="Sokoban complete",
                sokoban_level=level or None,
            )
    if task_type == "android_world":
        from alvarezgui.node_agent.android_world_tasks import parse_app_image

        parsed = parse_app_image(app_image)
        if parsed is not None:
            return AndroidTask(task_kind="android_world", target_package="", android_world=parsed)
    if task_type == "osworld":
        from alvarezgui.node_agent.osworld_tasks import parse_app_image

        parsed = parse_app_image(app_image)
        if parsed is not None:
            return AndroidTask(task_kind="osworld", target_package="", osworld=parsed)
    raise UnsupportedAndroidTask(
        f"no offline Android task oracle for task_type={task_type!r}, "
        f"app_image={app_image!r}"
    )


SHOPPING_INSTRUCTION = (
    "Buy the Blue Widget test item. Tap Buy test item and finish only after Order complete is visible.\n"
    "Tap/swipe coordinates are normalized 0..999 over the whole screenshot, not cropped-WebView coordinates."
)

SOKOBAN_INSTRUCTION = (
    "Push the box onto the goal to solve Sokoban. The player does not need to stand on the goal. "
    "Board legend: # is a wall, @ is the player, $ is the box, . is the goal, "
    "* is the box on the goal, and + is the player on the goal. "
    "Inspect the current board after every action and choose the next direction from the current positions. "
    "Coordinates are normalized 0..999 over the entire screenshot, with (0,0) at its top-left including Android chrome. "
    "Use only the four direction buttons above the Android navigation bar. "
    "Tap these full-screen button centers exactly: Up (500,653), Left (244,766), "
    "Down (500,766), Right (756,766). "
    "Never swipe, type, press Back, tap the board, tap the status bar, or tap Android navigation. "
    "Finish only after Sokoban complete is visible."
)

# Tasks the console offers; each entry must resolve through resolve_android_task.
TASK_CATALOG: tuple[dict[str, str], ...] = (
    {
        "task_type": "shopping",
        "app_image": "android-shop-v1",
        "label": "测试商城下单",
        "instruction": SHOPPING_INSTRUCTION,
    },
    {
        "task_type": "sokoban",
        "app_image": "android-sokoban-v1",
        "label": "推箱子小游戏",
        "instruction": SOKOBAN_INSTRUCTION,
    },
    {
        "task_type": "android_launch_smoke_drawer",
        "app_image": "android-settings-v1",
        "label": "从应用列表打开设置",
        "instruction": "Open the Android Settings app. The app list is already open: tap the Settings icon.\n"
        "Tap/swipe coordinates are normalized 0..999 over the whole screenshot.",
    },
)


# Named task sets: RL training pools and evaluation sets. A run stores the expanded task list,
# so editing this table never changes what an existing run trained or evaluated on.
# Single fixed tasks (shop, default Sokoban board, settings) stay out: RL on them repeats one
# problem every round. purpose keeps the two sides apart: training picks only "train" sets,
# evaluation (manual or a run's automatic one) only "eval" sets.
def _sokoban_levels(*splits: str) -> list[dict[str, str]]:
    return [{"task_type": "sokoban", "app_image": f"android-sokoban-v1:{split}-{index:03d}"}
            for split in splits for index in range(LEVEL_COUNTS[split])]


TASK_SETS: dict[str, dict[str, Any]] = {
    "sokoban-train": {"label": "推箱子训练关卡", "purpose": "train", "tasks": _sokoban_levels("train")},
    "sokoban-eval": {"label": "推箱子评测关卡", "purpose": "eval", "tasks": _sokoban_levels("validation", "test")},
}


def _android_world_task_sets() -> dict[str, dict[str, Any]]:
    from alvarezgui.node_agent.android_world_tasks import TASK_SETS as sets

    return sets


def _osworld_task_sets() -> dict[str, dict[str, Any]]:
    from alvarezgui.node_agent.osworld_tasks import TASK_SETS as sets

    return sets


TASK_SETS.update(_android_world_task_sets())
TASK_SETS.update(_osworld_task_sets())


def sokoban_action_allowed(action: dict[str, Any]) -> bool:
    """Keep model actions inside the fixture controls and away from Android chrome."""
    action_type = action["type"]
    if action_type in {"wait", "terminate"}:
        return True
    if action_type != "tap":
        return False
    x, y = action["x"], action["y"]
    # Normalized 0..999 bounds of the four buttons (the 720x1280 pixel boxes divided out).
    return (
        (383 <= x <= 615 and 604 <= y <= 703)
        or (128 <= x <= 360 and 716 <= y <= 816)
        or (383 <= x <= 615 and 716 <= y <= 816)
        or (639 <= x <= 871 and 716 <= y <= 816)
    )


def default_instruction(task_type: str, app_image: str) -> str:
    if task_type == "android_world":
        from alvarezgui.node_agent.android_world_tasks import instruction

        return instruction(*resolve_android_task(task_type, app_image).android_world)
    if task_type == "sokoban":
        resolve_android_task(task_type, app_image)
        return SOKOBAN_INSTRUCTION
    if task_type == "osworld":
        from alvarezgui.node_agent.osworld_tasks import instruction

        return instruction(*resolve_android_task(task_type, app_image).osworld)
    for entry in TASK_CATALOG:
        if entry["task_type"] == task_type and entry["app_image"] == app_image:
            return entry["instruction"]
    resolve_android_task(task_type, app_image)
    raise UnsupportedAndroidTask(f"no default instruction for {task_type!r}/{app_image!r}")
