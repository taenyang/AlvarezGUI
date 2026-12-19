"""Shared RSI rules for the control plane and standalone recording and audit scripts."""
import json
from pathlib import Path

POLICY = json.loads(Path(__file__).with_suffix(".json").read_text())
STAGES = {stage["key"]: stage for stage in POLICY["stages"]}
GATE1 = STAGES["gate1"]["thresholds"]
ASSEMBLE = STAGES["assemble"]["thresholds"]


def excluded_seed(seed: int) -> bool:
    for item in ASSEMBLE["replay_excluded_seeds"].split(","):
        bounds = item.strip().split("-")
        if int(bounds[0]) <= seed <= int(bounds[-1]):
            return True
    return False


def boundary_probe(task, before, action):
    """Only an upward continuation of an already productive list scroll is a possible end probe."""
    if task != "NotesTodoItemCount":
        return False
    return all(a and a.get("type") == "swipe" and a["y1"] - a["y2"] > abs(a["x1"] - a["x2"])
               for a in (before, action))


def palette_selection(task, png, action):
    """BrowserDraw changes the brush without repainting. Only exempt taps on a solid color swatch."""
    if task != "BrowserDraw" or not action or action.get("type") != "tap":
        return False
    from io import BytesIO
    from PIL import Image
    with Image.open(BytesIO(png)) as image:
        w, h = image.size
        x, y = round(action["x"] * (w - 1) / 999), round(action["y"] * (h - 1) / 999)
        if not (0.5 * h < y < 0.85 * h):
            return False
        # Swatches are small, uniform, bordered squares. Blank canvas, buttons and background are not.
        rgb = image.convert("RGB")
        color = rgb.getpixel((x, y))
        spans = []
        for dx, dy in ((1, 0), (0, 1)):
            width = 1
            for sign in (-1, 1):
                for i in range(1, round(w * 0.11) + 1):
                    a, b = x + sign * i * dx, y + sign * i * dy
                    if not (0 <= a < w and 0 <= b < h) or rgb.getpixel((a, b)) != color:
                        break
                    width += 1
            spans.append(width)
        return all(0.045 * w <= length <= 0.10 * w for length in spans) and max(spans) <= min(spans) * 1.25
