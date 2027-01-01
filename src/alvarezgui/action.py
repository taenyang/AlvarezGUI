from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


# Model coordinates are normalized to the screenshot: 0..999 on each axis, (0,0) top-left,
# whatever the device resolution. The runtime maps them to device pixels at execution.
COORDINATE_SCALE = 1000
# Checkpoints record this; ones trained before it (absolute 720x1280 pixels) are refused.
COORDINATE_SPACE = "normalized-1000"


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str


class AskUserAction(Action):
    type: Literal['ask_user'] = 'ask_user'
    question: str = Field(min_length=1, max_length=2000, pattern=r'(?s).*\S.*')


class TapAction(Action):
    type: Literal["tap"] = "tap"
    x: int = Field(ge=0, lt=COORDINATE_SCALE)
    y: int = Field(ge=0, lt=COORDINATE_SCALE)


class SwipeAction(Action):
    type: Literal["swipe"] = "swipe"
    x1: int = Field(ge=0, lt=COORDINATE_SCALE)
    y1: int = Field(ge=0, lt=COORDINATE_SCALE)
    x2: int = Field(ge=0, lt=COORDINATE_SCALE)
    y2: int = Field(ge=0, lt=COORDINATE_SCALE)
    duration_ms: int = Field(default=300, ge=1, le=60_000)


class TextAction(Action):
    type: Literal["text"] = "text"
    text: str = Field(min_length=1, max_length=4_096)


class BackAction(Action):
    type: Literal["back"] = "back"


class OpenAppAction(Action):
    type: Literal["open_app"] = "open_app"
    # Upstream may pass an unmapped package name through adb shell. Accept only
    # plain app names or package identifiers, never shell syntax or options.
    app_name: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.: -]*$")


class HomeAction(Action):
    type: Literal["home"] = "home"


class EnterAction(Action):
    type: Literal["enter"] = "enter"


class LongPressAction(Action):
    type: Literal["long_press"] = "long_press"
    x: int = Field(ge=0, lt=COORDINATE_SCALE)
    y: int = Field(ge=0, lt=COORDINATE_SCALE)
    duration_ms: int = Field(default=1_000, ge=500, le=10_000)


class WaitAction(Action):
    type: Literal["wait"] = "wait"
    duration_ms: int = Field(default=1_000, ge=1, le=120_000)


class DoubleClickAction(Action):
    type: Literal["double_click"] = "double_click"
    x: int = Field(ge=0, lt=COORDINATE_SCALE)
    y: int = Field(ge=0, lt=COORDINATE_SCALE)


class RightClickAction(Action):
    type: Literal["right_click"] = "right_click"
    x: int = Field(ge=0, lt=COORDINATE_SCALE)
    y: int = Field(ge=0, lt=COORDINATE_SCALE)


class ScrollAction(Action):
    type: Literal["scroll"] = "scroll"
    x: int = Field(ge=0, lt=COORDINATE_SCALE)
    y: int = Field(ge=0, lt=COORDINATE_SCALE)
    # Wheel notches; positive scrolls down.
    dy: int = Field(ge=-100, le=100)


class HotkeyAction(Action):
    type: Literal["hotkey"] = "hotkey"
    keys: list[str] = Field(min_length=1, max_length=4)

    @field_validator("keys")
    @classmethod
    def _key_names(cls, value: list[str]) -> list[str]:
        if any(not re.fullmatch(r"[A-Za-z0-9_+-]{1,32}", key) for key in value):
            raise ValueError("hotkey keys must be single key names such as ctrl, shift, s")
        return value


class InfeasibleAction(Action):
    type: Literal["infeasible"] = "infeasible"


class TerminateAction(Action):
    type: Literal["terminate"] = "terminate"
    reason: str = Field(default="model_requested", min_length=1, max_length=500)
    # Information-retrieval tasks grade this text (android_world's interaction_cache).
    answer: str | None = Field(default=None, max_length=2_000)


# One action space per device family. Each output format names exactly one (policy_output), so a
# checkpoint, its training rows and its serving all agree on which actions exist.
ANDROID_ACTIONS: dict[str, type[Action]] = {
    "tap": TapAction,
    "swipe": SwipeAction,
    "text": TextAction,
    "back": BackAction,
    "home": HomeAction,
    "enter": EnterAction,
    "long_press": LongPressAction,
    "wait": WaitAction,
    "terminate": TerminateAction,
}
# A Linux desktop (osworld): no back/home/long_press; swipe is a left-button drag.
DESKTOP_ACTIONS: dict[str, type[Action]] = {
    "tap": TapAction,
    "double_click": DoubleClickAction,
    "right_click": RightClickAction,
    "swipe": SwipeAction,
    "scroll": ScrollAction,
    "text": TextAction,
    "hotkey": HotkeyAction,
    "infeasible": InfeasibleAction,
    "enter": EnterAction,
    "wait": WaitAction,
    "terminate": TerminateAction,
}
ACTION_SPACES: dict[str, dict[str, type[Action]]] = {"android": ANDROID_ACTIONS, "desktop": DESKTOP_ACTIONS}


def validate_action(value: Any, space: str = "android", *, allow_open_app: bool = False,
                    allow_ask_user: bool = False) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("action must be an object")
    action_type = value.get("type")
    model = ACTION_SPACES[space].get(action_type)
    if allow_open_app and space == "android" and action_type == "open_app":
        model = OpenAppAction
    if allow_ask_user and space == 'desktop' and action_type == 'ask_user':
        model = AskUserAction
    if model is None:
        raise ValueError(f"unsupported {space} action type: {action_type!r}")
    try:
        return model.model_validate(value).model_dump(mode="json", exclude_none=True)
    except ValidationError as exc:
        raise ValueError(f"invalid {action_type} action: {exc.errors()[0]['msg']}") from exc


def scale_action_to_screen(
    action: dict[str, Any], width: int, height: int
) -> dict[str, Any]:
    """Map normalized model coordinates onto a width x height device screen."""
    if width <= 0 or height <= 0:
        raise ValueError("screen dimensions must be positive")
    scaled = dict(action)
    for key in ("x", "y", "x1", "y1", "x2", "y2"):
        if key not in action:
            continue
        value = action[key]
        if not 0 <= value < COORDINATE_SCALE:
            raise ValueError(f"{key} is outside the normalized screen")
        limit = width if key.startswith("x") else height
        scaled[key] = min(limit - 1, round(value * limit / COORDINATE_SCALE))
    return scaled


def normalize_point(x: float, y: float, width: int, height: int) -> tuple[int, int]:
    """Device pixels (or any width x height frame) to normalized model coordinates."""
    clamp = lambda value, size: min(COORDINATE_SCALE - 1, max(0, round(value * COORDINATE_SCALE / size)))
    return clamp(x, width), clamp(y, height)
