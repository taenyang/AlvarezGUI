"""V4 independent refill. Keep both parents immutable; only re-observe a blinking caret."""

from __future__ import annotations

import io
import time
from dataclasses import dataclass
from PIL import Image, ImageChops

if __package__:
    from . import osworld_teacher_v4 as office, osworld_v4_long as long
else:
    import osworld_teacher_v4 as office
    import osworld_v4_long as long

SKILLS = {
    "libreoffice_impress": office.SKILLS["libreoffice_impress"],
    "multi_apps": ("shift-roster", "dispatch-register"),
}
TEAMS = (
    "Ash",
    "Balsa",
    "Cedar",
    "Drift",
    "Elm",
    "Fig",
    "Grove",
    "Heather",
    "Ivy",
    "Juniper",
    "Kite",
    "Larch",
    "Meadow",
    "Nectar",
    "Olive",
    "Pine",
    "Quartz",
    "Rowan",
    "Spruce",
    "Tulip",
    "Vale",
)
FIRST = 11
HOLDOUT = FIRST + len(TEAMS) - 1
GUIDANCE = """
In Impress operate on the slide itself, not its internal name. Work in the left slide pane for
slide-level commands. Prefer the visible Slide menu for Duplicate Slide and movement commands
(e.g. Slide > Move if available), or cut a selected thumbnail and paste after the desired predecessor.
Avoid guessing shortcuts or dragging from text edit mode. Finish text edits before slide-level
operations. Check the thumbnails and slide count before updating memory. When no unintended
format changes are required, preserve existing text styles.
In a route board, column headings are not data. Read all visible data rows once and store the
needed ordered values in memory before switching. Count only data rows when applying exclusions.
Use Alt+Tab to switch to the already open Text Editor, not a guessed dock icon. If all needed data
is already recorded accurately, do not reopen the board or recheck it. A blinking insertion caret
in an empty editor already has focus. Use a separate Enter between lines, not after the last line.
After saving, stop when the visible result supports completion; do not reselect the contents."""


class Variant:
    def __post_init__(self):
        if (
            self.skill not in SKILLS.get(self.domain, ())
            or type(self.seed) is not int
            or not FIRST <= self.seed <= HOLDOUT
        ):
            raise ValueError("unplanned refill variant")

    @property
    def tag(self):
        return TEAMS[self.seed - FIRST]


@dataclass(frozen=True)
class Deck(Variant, office.Case):
    pass


@dataclass(frozen=True)
class Board(Variant, long.Case):
    pass


def Case(domain, skill, seed):
    return (Deck if domain == "libreoffice_impress" else Board)(domain, skill, seed)


def caret_only(before, now):
    with Image.open(io.BytesIO(before)) as a, Image.open(io.BytesIO(now)) as b:
        if a.size != (1920, 1080) or b.size != a.size:
            return False
        diff = ImageChops.difference(a.convert("RGB"), b.convert("RGB"))
        diff.paste((0, 0, 0), (805, 0, 1115, 32))  # Same clock region as the original validator.
        box = diff.getbbox()
        return bool(
            box
            and box[2] - box[0] == 1
            and box[1:4:2] == (316, 391)
            and diff.crop(box).convert("L").getextrema()[0] > 0
        )


def reobserve(before, now, snapshot, delay=time.sleep):
    # Never return the cached input, mask an execution image, or replay a GUI operation.
    for _ in range(6):
        if before == now or not caret_only(before, now):
            break
        delay(0.19)
        now = snapshot()
    return now


def install_capture(ot):
    # Scoped to this standalone refill process. Per-VM state, not a shared previous frame.
    original = ot.snapshot

    class RefillRuntime(ot.OsworldRuntime):
        resuming = False

        def resume(self, sid):
            state = super().resume(sid)
            self.resuming = True
            return state

    def snapshot(cap):
        now = original(cap)
        if not cap.r.resuming or not hasattr(cap, "before"):
            cap.r.resuming = False
            cap.before = now
            return now
        cap.r.resuming = False
        if not hasattr(cap, "impress"):
            cap.impress = ot.read(cap.folder / "case.json")["domain"] == "libreoffice_impress"
        if cap.impress:
            now = reobserve(cap.before, now, lambda: original(cap))
        return now  # The frozen perform() and validate() still require their original stable() check.

    ot.OsworldRuntime = RefillRuntime
    ot.snapshot = snapshot
