"""First-paint probe run inside the pinned Ubuntu guest, not on every observation."""
from __future__ import annotations

import subprocess
import sys
import time


def window_ready(listing: str, wm_class: str, opening_image: bool) -> bool:
    # wmctrl -lx: id, desktop, instance.class, host, title. The GIMP splash
    # has the same class as the editor. An import dialog is valid task UI.
    for line in listing.splitlines():
        fields = line.split(None, 4)
        if len(fields) != 5 or fields[2] != wm_class:
            continue
        title = fields[4].strip()
        if wm_class == 'gimp.Gimp' and (title == 'GIMP Startup' or
                (opening_image and title == 'GNU Image Manipulation Program')):
            continue
        if wm_class == 'code.Code' and title == 'Visual Studio Code':
            continue  # Electron creates an empty frame before the workbench.
        if title:
            return True
    return False


def _edges(strip) -> int:
    from PIL import ImageChops

    edges = ImageChops.difference(strip, ImageChops.offset(strip, 1, 0))
    return sum(edges.histogram()[20:])


def painted(frame, settings: bool = False) -> bool:
    # The pinned 1080p desktop is reduced to 480x270. The menu / toolbar strip
    # has many more contrast edges than the wallpaper or a blank client area.
    if _edges(frame.crop((30, 25, 470, 83))) < 300:
        return False
    # On the template VS Code restores Settings asynchronously: its toolbar
    # can stay unchanged for several seconds with an empty settings pane.
    return not settings or _edges(frame.crop((150, 45, 440, 240))) >= 250


def reference_code_painted(frame, settings: bool) -> bool:
    # Under load the search bar and left tree can be stable while the actual
    # settings form is still empty. Exclude both, and the scrollbar, from this ROI.
    return painted(frame, settings) and (not settings or _edges(frame.crop((220, 125, 395, 230))) >= 600)


def stable_frames(previous, current) -> bool:
    from PIL import ImageChops

    # Ignore small changes (caret, clock), but not document layout.
    return sum(ImageChops.difference(current, previous).histogram()[16:]) < 650


def wait_for_paint(wm_class: str, opening_image: bool, timeout: float = 15) -> bool:
    from PIL import ImageGrab

    deadline = time.monotonic() + timeout
    previous = None
    stable = 0
    while time.monotonic() < deadline:
        try:
            listing = subprocess.check_output(['wmctrl', '-lx'], text=True, errors='replace', timeout=2)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            # X clients can vanish while wmctrl is enumerating the splash.
            listing = ''
        if window_ready(listing, wm_class, opening_image):
            frame = ImageGrab.grab(xdisplay='').resize((480, 270)).convert('L')
            settings = wm_class == 'code.Code' and 'Settings - Visual Studio Code' in listing
            if painted(frame, settings):
                if previous is not None and stable_frames(previous, frame):
                    stable += 1
                    if stable >= 3:
                        return True
                else:
                    stable = 0
                previous = frame
            else:
                previous = None
        else:
            previous = None
        time.sleep(.15)
    return False


if __name__ == '__main__':
    print('ready' if wait_for_paint(sys.argv[1], sys.argv[2] == '1') else 'timeout')
