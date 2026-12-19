"""Standalone guest process for the pinned Ubuntu/X11 image (Python 3.10).

Only the standard library is imported on the host. The guest serializes X11
operations on the same thread that opened the display. No command interpreter.
"""
from __future__ import annotations

import array
import hmac
import io
import json
import sys
import time
import zlib
from http.server import BaseHTTPRequestHandler, HTTPServer

PORT = 5001


def perform(gui, action):
    """One validated, pixel-space action, including both halves of a drag."""
    kind = action['type']
    if kind in ('tap', 'double_click', 'right_click'):
        click = {'tap': gui.click, 'double_click': gui.doubleClick, 'right_click': gui.rightClick}[kind]
        click(action['x'], action['y'])
    elif kind == 'swipe':
        gui.moveTo(action['x1'], action['y1'])
        gui.dragTo(action['x2'], action['y2'], round(action['duration_ms'] / 1000, 2), button='left')
    elif kind == 'text':
        gui.write(action['text'])
    elif kind == 'hotkey':
        gui.hotkey(*action['keys'])
    elif kind == 'scroll':
        gui.scroll(-action['dy'], x=action['x'], y=action['y'])
    elif kind == 'enter':
        gui.press('enter')
    else:
        raise ValueError('unknown action')


# Minimum delay from the end of input; do not accelerate window launches,
# submission, save or arbitrary shortcuts based on a transient repaint.
_MIN_DELAY = {'text': .100, 'scroll': .160, 'tap': .150, 'right_click': .150}
_EDIT_KEYS = {('ctrl', 'a'), ('escape',), ('left',), ('right',), ('up',), ('down',),
              ('home',), ('end',), ('backspace',), ('delete',)}


def _sample():
    from PIL import ImageGrab

    # No cursor overlay: a mouse move alone isn't evidence of an application repaint.
    frame = ImageGrab.grab(xdisplay='')
    return frame.size, frame.reduce(6).tobytes()


def perform_and_settle(gui, action):
    """Perform exactly once. 'fixed' asks the host to keep its original delay."""
    minimum = _MIN_DELAY.get(action['type'])
    if action['type'] == 'hotkey' and tuple(k.lower() for k in action['keys']) in _EDIT_KEYS:
        minimum = .120
    before = None
    if minimum is not None:
        try:
            before = _sample()
        except Exception:
            pass  # unavailable sampler, not an input failure
    perform(gui, action)
    if before is None:
        return b'fixed'

    start = time.monotonic()
    previous = before
    equal = 0
    # Three matching post-action samples, separated by at least 30 ms. If
    # nothing changed, never shorten the original 300 ms. Bound animations.
    time.sleep(minimum - .060)
    while True:
        try:
            current = _sample()
        except Exception:
            return b'fixed'
        if current[0] != before[0]:
            return b'fixed'
        elapsed = time.monotonic() - start
        equal = equal + 1 if current == previous else 1
        if elapsed >= .500:
            return b'limit'
        if equal >= 3 and elapsed >= minimum:
            if current != before:
                return b'stable'
            if elapsed >= .300:
                return b'unchanged'
        previous = current
        time.sleep(.030)


def screenshot(display):
    from PIL import Image, ImageGrab

    # Match the pinned server's pyxcursor byte order (low four bytes of each
    # XFixes pixel on x86_64) and placement, not a hotspot-adjusted cursor.
    pointer = display.xfixes_get_cursor_image(display.screen().root)
    pixels = array.array('I', pointer.cursor_image).tobytes()
    cursor = Image.frombytes('RGBA', (pointer.width, pointer.height), pixels)
    frame = ImageGrab.grab(xdisplay='')  # XCB only; never spawn a screenshot utility
    frame.paste(cursor, (pointer.x, pointer.y), cursor)
    out = io.BytesIO()
    frame.save(out, 'PNG', compress_level=1, compress_type=zlib.Z_RLE)
    return out.getvalue()


class Handler(BaseHTTPRequestHandler):
    timeout = 5

    def log_message(self, *args):
        pass

    def reply(self, status, payload=b'', mime='text/plain'):
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(payload)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self):
        if not hmac.compare_digest(self.headers.get('Authorization', ''), self.server.authorization):
            return self.reply(403)
        try:
            if self.path == '/ready':
                return self.reply(200, b'desktop-v1')
            if self.path == '/screen':
                return self.reply(200, screenshot(self.server.display), 'image/png')
            if self.path not in ('/action', '/action/settle'):
                return self.reply(404)
            length = int(self.headers.get('Content-Length', 0))
            if not 0 < length <= 65536:
                return self.reply(400)
            action = json.loads(self.rfile.read(length))
            if self.path == '/action/settle':
                result = perform_and_settle(self.server.gui, action)
            else:
                perform(self.server.gui, action)
                result = b'done'
        except Exception:
            # An exception may follow a partial action. Never advise the client to replay.
            return self.reply(500)
        self.reply(200, result)


def main():
    import pyautogui as gui
    from Xlib.display import Display

    gui.FAILSAFE = False
    gui.PAUSE = 0  # either guest sampling or the host provides the post-action wait
    gui.isShiftCharacter = lambda c: c.isupper() or c in '~!@#$%^&*()_+{}|:">?'
    display = Display()
    display.xfixes_query_version()
    with HTTPServer(('', PORT), Handler) as server:
        server.display = display
        server.gui = gui
        server.authorization = 'Bearer ' + sys.argv[1]
        server.serve_forever()


if __name__ == '__main__':
    main()
