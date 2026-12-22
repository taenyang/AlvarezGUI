"""Capture evidence shared by the recorder and the dataset builder."""
from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path

from PIL import Image, ImageChops, ImageFilter

# RGB fingerprint of the VLC Video toolbar (excluding status bar) in the
# 1080x2400 pilot. A layout/theme change must fall back to strict matching.
_VLC_TOOLBAR = '21ab632c235674623b6cb8222bcb61c71908d0bc5136b83765d08b6bc60d348e'
_VLC_RING = (513, 299, 567, 352)
_VLC_LOADING = (400, 1140, 680, 1260)
# Four observed phases of the centered Loading... label, not arbitrary text.
_VLC_LABELS = {
    'afc782fdef72b874024da12e6d2af7174b4b12333a0d61cba03c97155b9b5b15',
    'c3c24dfd406c62864701f0ed0d7271e7c8cf8e2cd14977926e5dcf2c20c4a0b3',
    '566f4862113a2bfcc53cb172f9a040d7ef924f0343f5963e2349611b8879de2c',
    '35bdddc0efa574486dc70fd6a68b47c09c006903c845bcccaaef86a724ec69c0',
}
_VLC_TASKS = {'VlcCreatePlaylist', 'VlcCreateTwoPlaylists'}


def _loading_ring(image) -> bool:
    crop = image.crop(_VLC_RING)
    if crop.mode == 'RGBA' and crop.getextrema()[3] != (255, 255):
        return False
    # Only the observed orange arc and its four-level antialiasing on white.
    palette = {(255, 97, 10), (255, 137, 71), (255, 176, 132), (255, 215, 194)}
    pixels = crop.convert('RGB').load()
    orange = 0
    for y in range(crop.height):
        for x in range(crop.width):
            color = pixels[x, y]
            if color == (255, 255, 255):
                continue
            if color not in palette or not 18**2 <= (x - 26.5)**2 + (y - 26)**2 <= 28**2:
                return False
            orange += color == (255, 97, 10)
    return orange >= 32


def caret_change(original: bytes, current: bytes) -> bool:
    """A reason to re-observe, never permission to accept a changed frame."""
    with Image.open(io.BytesIO(original)) as a, Image.open(io.BytesIO(current)) as b:
        if a.size != (1080, 2400) or a.size != b.size or a.mode != b.mode:
            return False
        diff = ImageChops.difference(a, b)
        diff.paste(0, (30, 14, 119, 49))
        box = diff.getbbox(alpha_only=False)
        return bool(box and box[2] - box[0] <= 6 and 20 <= box[3] - box[1] <= 180)


def matches_review(task, original: bytes, current: bytes, *, ordinary=False) -> bool:
    """Only ignore verified display noise, never global pixel differences."""
    if original == current:
        return True
    if task not in {"MarkorChangeNoteContent", "MarkorAddNoteHeader", "SystemCopyToClipboard", "VlcCreateTwoPlaylists"}:
        if not ordinary or not task.startswith(('Markor', 'Recipe', 'Expense', 'SimpleCalendar', 'OsmAnd',
                                                'Retro', 'Browser', 'VlcCreate')) or task == 'MarkorCreateNoteAndSms':
            return False
    with Image.open(io.BytesIO(original)) as a, Image.open(io.BytesIO(current)) as b:
        if a.size != (1080, 2400) or b.size != a.size or a.mode != b.mode or a.mode not in ("RGB", "RGBA"):
            return False
        # Compare every channel, including RGB of opaque RGBA frames.
        diff = ImageChops.difference(a, b)
        diff.paste(0, (30, 14, 119, 49))
        rect = diff.getbbox(alpha_only=False)
        if not rect:
            return True
        if task not in _VLC_TASKS:
            return False
        diff.paste(0, _VLC_RING)
        if ordinary:
            for box in ((539, 298, 542, 299), (539, 352, 542, 353)):
                # Only the antialiased edge at the vertical extremes of the ring.
                if all(im.getpixel((x, 0))[:3] in {(255, 255, 255), (255, 215, 194)}
                       for im in (a.crop(box), b.crop(box)) for x in range(3)):
                    diff.paste(0, box)
            if all(hashlib.sha256(im.crop(_VLC_LOADING).convert('RGB').tobytes()).hexdigest() in _VLC_LABELS
                   for im in (a, b)):
                diff.paste(0, _VLC_LOADING)
        if diff.getbbox(alpha_only=False):
            return False
        # The toolbar is outside both masks and has already compared equal.
        toolbar = a.crop((0, 72, 1080, 280)).convert('RGB').tobytes()
        return hashlib.sha256(toolbar).hexdigest() == _VLC_TOOLBAR and _loading_ring(a) and _loading_ring(b)


# All 11 archived Audio Recorder stop frames share this RGB control strip.
_AUDIO_CONTROLS = 'fb5dc891fbb6392cf37b970b87917fab120334b85758db846798faa24edc3d15'


_CAMERA_PHOTO_UPPER = '4d6c2a8fd2ea0ed78040ddd4eac283a6ec000581faf32e8e71dcf7630d9417dd'
_CAMERA_CONTROLS = '9e5c6dbdd5cf4046c296281529624dcca06195c3476af1146be50490a30b547d'


# The emulator draws a 2x2 red touch marker on the white shutter. Verify the
# rest of the control strip independently of the precise tap location.
_CAMERA_STRIP = 'af53d1bd537e8a460a019da09a26418cefb793d7081b3cce3db6aa692369e30e'


def _camera_preview_only(original, current, action, *, photo_done=False, launch_done=False, video_swipe=False):
    # A rightward swipe inside the photo viewfinder opens the video selector.
    # Both fixed controls and the unmoving upper half must match their reference.
    if not (photo_done or launch_done or video_swipe) and (action.get('type') != 'tap' or not 854 <= action['y'] <= 956):
        return False
    with Image.open(io.BytesIO(original)) as a, Image.open(io.BytesIO(current)) as b:
        if a.size != (1080, 2400) or b.size != a.size or a.mode != b.mode or a.mode not in ('RGB', 'RGBA'):
            return False
        controls = a.crop((0, 2050, 1080, 2300)).convert('RGB')
        if photo_done:
            shutter = controls.crop((510, 100, 570, 160))
            red = {(x, y) for y in range(60) for x in range(60) if shutter.getpixel((x, y)) == (255, 0, 0)}
            if len(red) != 4:
                return False
            x, y = min(red)
            if red != {(x, y), (x+1, y), (x, y+1), (x+1, y+1)}:
                return False
            controls.paste('white', (510+x, 100+y, 512+x, 102+y))
        expected = _CAMERA_STRIP if photo_done or launch_done else _CAMERA_CONTROLS
        if video_swipe:
            upper = a.crop((0, 0, 1080, 1024)).convert('RGB').tobytes()
            if hashlib.sha256(upper).hexdigest() != _CAMERA_PHOTO_UPPER:
                return False
        if hashlib.sha256(controls.tobytes()).hexdigest() != expected:
            return False
        rect = ImageChops.difference(a, b).getbbox(alpha_only=False)
        return bool(rect and rect[1] >= 1024 and rect[3] <= 2022)


# Pixel Emulator Camera2: the video mode overlays white controls on a moving
# preview. Verify silhouettes in both frames, not just the position of a tap.
_VIDEO_MENU = '5b44d87f3f75f6873dadb3f1cc2717067de12f50b3dcf2399643153af59e49ca'
_VIDEO_MENU_STRIP = '7eb609627c7b26a15c3c29049dcdca1438e9f42c321d0e3845894c30c155c4db'
_VIDEO_UPPER = '886dd3a0c1f046bd5cbb7cb280076d028bed2e2adfcd0dbe1381d914c4ed0bc1'
_VIDEO_READY = 'c8a75bef403da3cf3de1387151f9a94484abfec95edadfcd8df00ed06e95883a'
_VIDEO_STOP = '39bd092a351320eff351faea604c26a291418a922711dd712281b7798ca98b33'


def _video_state(image):
    def digest(crop):
        return hashlib.sha256(crop.tobytes()).hexdigest()

    if digest(image.crop((0, 2050, 1080, 2300)).convert('RGB')) == _VIDEO_MENU_STRIP:
        menu = image.crop((45, 1320, 200, 1450)).convert('L').point(lambda v: 255 if v >= 245 else 0)
        return 'menu' if digest(menu) == _VIDEO_MENU else None
    if digest(image.crop((0, 410, 1080, 900)).convert('RGB')) != _VIDEO_UPPER:
        return None
    control = image.crop((420, 2050, 660, 2290)).convert('RGB')
    white = control.convert('L').point(lambda v: 255 if v > 248 else 0)
    if digest(white) == _VIDEO_STOP:
        return 'recording'
    if digest(white) == _VIDEO_READY:
        return 'ready'
    # After the stop tap, the touch overlay may cover 2x2 pixels of the icon.
    red = [(x, y) for x in range(90, 150) for y in range(135, 185)
           if control.getpixel((x, y)) == (255, 0, 0)]
    if len(red) == 4:
        x, y = red[0]
        if red == [(x, y), (x, y+1), (x+1, y), (x+1, y+1)]:
            white.paste(255, (x, y, x+2, y+2))
            if digest(white) == _VIDEO_READY:
                return 'stopped'
    return None


def _video_preview_only(original, current, action):
    with Image.open(io.BytesIO(original)) as a, Image.open(io.BytesIO(current)) as b:
        if a.size != (1080, 2400) or b.size != a.size or a.mode != b.mode or a.mode not in ('RGB', 'RGBA'):
            return False
        state = _video_state(a)
        if not state or state != _video_state(b):
            return False
        tap = action.get('type') == 'tap'
        diff = ImageChops.difference(a, b)
        if state == 'menu':
            if not (tap and 50 <= action['x'] <= 345 and 555 <= action['y'] <= 605):
                return False
            diff.paste(0, (0, 1024, 1080, 2022))
        else:
            if state == 'stopped':
                if action != {'type': 'terminate', 'reason': 'done'}:
                    return False
            elif not (tap and 465 <= action['x'] <= 535 and 895 <= action['y'] <= 945):
                return False
            if state == 'recording':
                diff.paste(0, (145, 195, 260, 255))  # elapsed time
                diff.paste(0, (875, 30, 1010, 98))   # microphone indicator
            diff.paste(0, (0, 1019, 1080, 2337))
        return not diff.getbbox(alpha_only=False)


_VLC_BROWSE_TOOLBAR = '09ef57c850267dd12fda32de5ac183e3ca9eabf2fdc8ef272eb563706d413442'
_VLC_BROWSE_LABELS = {
    'a01b6c6eb0d097e7fb2ef97570ea64af99e18b455a6f086b1b05432f47ab2e29',
    'b577961813987a0eec4db35c9c2b066267917ec712292de13d158c2ada107ef7',
    'c8811ddb25f8b256c19875fbfd4e4c16d09626ffad5a6dea9c3997dadf9694e8',
    '51650a2e1df2d367e05ff2092b9e9ac3931b1b1dbe6ad7183e70d9eec5c7e6d8',
}


def retry_vlc_loading(task, original, current, package):
    """Recognized animation permits another screenshot, never a new action exemption."""
    return (task in _VLC_TASKS and package == 'org.videolan.vlc' and original != current
            and _vlc_loading_dots(original, current, None))


def _vlc_loading_dots(original, current, action):
    # None checks only the animation for re-observation. Execution always supplies an action.
    x, y = (action.get('x', -1), action.get('y', -1)) if action is not None else (-1, -1)
    with Image.open(io.BytesIO(original)) as a, Image.open(io.BytesIO(current)) as b:
        if a.size != (1080, 2400) or a.size != b.size or a.mode != b.mode or a.mode not in ('RGB', 'RGBA'):
            return False
        toolbar = hashlib.sha256(a.crop((0, 72, 1080, 280)).convert('RGB').tobytes()).hexdigest()
        if toolbar == _VLC_BROWSE_TOOLBAR:
            if action is not None and (action.get('type') != 'tap' or not (50 <= x <= 320 and 140 <= y <= 475)):
                return False
            for top in (1380, 1364):  # Two measured toolbar insets.
                if all(hashlib.sha256(im.crop((0, top, 1080, top + 95)).convert('RGB').tobytes()).hexdigest()
                       in _VLC_BROWSE_LABELS for im in (a, b)):
                    dots = (863, top + 55, 898, top + 62)
                    break
            else:
                return False
        elif toolbar == 'dff39de2addb778c30af11b5489018adc7333c55755aefad31e23133ab5eb61a':
            if (action is not None and action.get('type') != 'wait'
                    and not (action.get('type') == 'tap' and 875 <= y <= 950)):
                return False
            if not all(hashlib.sha256(im.crop(_VLC_LOADING).convert('RGB').tobytes()).hexdigest() in _VLC_LABELS
                       for im in (a, b)):
                return False
            dots = (617, 1214, 652, 1221)
        else:
            return False
        diff = ImageChops.difference(a, b)
        diff.paste(0, dots)
        diff.paste(0, (30, 14, 119, 49))
        return not diff.getbbox(alpha_only=False)


def _transcription_prompt(original, current, action, package):
    # VLC's first-play tips animate the bottom icons under the system prompt.
    # Only allow dismissal, never a seek or a tap in the changing icon strip.
    x, y = action.get('x', -1), action.get('y', -1)
    with Image.open(io.BytesIO(original)) as a, Image.open(io.BytesIO(current)) as b:
        if a.size != (1080, 2400) or a.size != b.size or a.mode != b.mode or a.mode not in ('RGB', 'RGBA'):
            return False
        if package in (None, 'org.videolan.vlc') and 800 <= x <= 920 and 185 <= y <= 235:
            control = a.crop((0, 0, 1080, 551)).convert('RGB')
            expected = 'c33a6f40e83aba7e07fa54312c07bde7cf85b4909a7957f9181ca57fba9b5fd0'
        elif package == 'org.videolan.vlc' and 55 <= x <= 118 and 20 <= y <= 65:
            # The white X is drawn on a translucent layer over the video.
            control = a.crop((50, 50, 140, 140)).convert('L').point(lambda v: 255 if v >= 200 else 0)
            expected = '696f653cfc00bd16878c2a413804c6d80c57e3da0a123a36d0e47e7318b3a591'
        else:
            return False
        if hashlib.sha256(control.tobytes()).hexdigest() != expected:
            return False
        diff = ImageChops.difference(a, b)
        diff.paste(0, (78, 2228, 1002, 2369))
        return not diff.getbbox(alpha_only=False)


def _transcription_mask(image):
    # AndroidWorld renders yellow letters on fresh random noise in each 320x240
    # video frame. Do not accept any player chrome, subtitles or changed black bars.
    if image.size != (1080, 2400) or image.mode not in ('RGB', 'RGBA'):
        return None
    if image.mode == 'RGBA' and image.getextrema()[3] != (255, 255):
        return None
    rgb = image.convert('RGB')
    if rgb.getbbox() != (0, 795, 1080, 1605):
        return None
    video = rgb.crop((0, 795, 1080, 1605)).resize((320, 240))
    red, green, blue = video.split()
    yellow = ImageChops.subtract(ImageChops.darker(red, green), blue)
    core = yellow.point(lambda v: 255 if v > 155 else 0)
    box = core.getbbox()
    if not box or not (48 <= box[0] <= 58 and 93 <= box[1] <= 110 and 118 <= box[3] <= 131):
        return None
    if core.histogram()[255] < 100:
        return None
    # Allow one source pixel of compression noise along the stroke edges.
    support = yellow.point(lambda v: 255 if v > 85 else 0).filter(ImageFilter.MaxFilter(3))
    return core, support


def transcription_frame(data: bytes) -> bool:
    with Image.open(io.BytesIO(data)) as image:
        return _transcription_mask(image) is not None


def _same_transcription(original, current):
    with Image.open(io.BytesIO(original)) as a, Image.open(io.BytesIO(current)) as b:
        first, second = _transcription_mask(a), _transcription_mask(b)
        return bool(first and second and a.mode == b.mode
                    and not ImageChops.subtract(first[0], second[1]).getbbox()
                    and not ImageChops.subtract(second[0], first[1]).getbbox())


def match_capture(task, original: bytes, current: bytes, action: dict, *, intervention: bool,
                  foreground_package: str | None = None) -> str | None:
    if original == current:
        return 'exact'
    if matches_review(task, original, current, ordinary=not intervention):
        return 'review_match'
    if (not intervention and foreground_package == 'org.videolan.vlc'
            and (task in _VLC_TASKS or task == 'MarkorTranscribeVideo')
            and action.get('type') in ('tap', 'wait') and _vlc_loading_dots(original, current, action)):
        return 'vlc_prompt' if task == 'MarkorTranscribeVideo' else 'vlc_loading_dots'
    if not intervention and task == 'MarkorTranscribeVideo':
        if (foreground_package == 'org.videolan.vlc' and action.get('type') == 'wait'
                and _same_transcription(original, current)):
            return 'vlc_transcription'
        if action.get('type') == 'tap' and _transcription_prompt(original, current, action, foreground_package):
            return 'vlc_prompt'
    if not intervention and task in ('SimpleSmsSend', 'MarkorCreateNoteAndSms', 'SimpleSmsReply',
                                     'SimpleSmsReplyMostRecent', 'SimpleSmsResend',
                                     'SimpleSmsSendClipboardContent', 'SimpleSmsSendReceivedAddress'):
        # The official Pixel Emulator uses a taller status bar than Firecracker.
        # Only these non-time/non-radio goals can ignore clock and signal glyphs.
        with Image.open(io.BytesIO(original)) as a, Image.open(io.BytesIO(current)) as b:
            if a.size == b.size == (1080, 2400) and a.mode == b.mode and a.mode in ('RGB', 'RGBA'):
                diff = ImageChops.difference(a, b)
                diff.paste(0, (53, 46, 145, 84))
                diff.paste(0, (934, 47, 1006, 81))
                if not diff.getbbox(alpha_only=False):
                    return 'emulator_status'
    if (not intervention and task in ('OpenAppTaskEval', 'TurnOnWifiAndOpenApp')
            and action == {'type': 'terminate', 'reason': 'done'}
            and _camera_preview_only(original, current, action, launch_done=True)):
        return 'camera_preview'
    if not intervention and task == 'CameraTakeVideo' and _video_preview_only(original, current, action):
        return 'video_preview'
    if not intervention and task in ('CameraTakePhoto', 'CameraTakeVideo'):
        photo_done = task == 'CameraTakePhoto' and action == {'type': 'terminate', 'reason': 'done'}
        video_swipe = (task == 'CameraTakeVideo' and action.get('type') == 'swipe'
                       and 50 <= action['x1'] <= 400 and action['x2'] - action['x1'] >= 250
                       and 250 <= action['y1'] <= 750 and abs(action['y2'] - action['y1']) < 100)
        if _camera_preview_only(original, current, action, photo_done=photo_done, video_swipe=video_swipe):
            return 'camera_preview'
    # Ordinary teacher only. The elapsed time and waveform never freeze. Restrict
    # this exception to a tap inside the known stop control on an active recording.
    if (intervention or task not in ('AudioRecorderRecordAudio', 'AudioRecorderRecordAudioWithFileName')
            or action.get('type') != 'tap' or not 672 <= action['x'] <= 702 or not 876 <= action['y'] <= 892):
        return None
    with Image.open(io.BytesIO(original)) as a, Image.open(io.BytesIO(current)) as b:
        if a.size != (1080, 2400) or b.size != a.size or a.mode != b.mode or a.mode not in ('RGB', 'RGBA'):
            return None
        controls = a.crop((0, 1950, 1080, 2280)).convert('RGB').tobytes()
        if hashlib.sha256(controls).hexdigest() != _AUDIO_CONTROLS:
            return None
        diff = ImageChops.difference(a, b)
        for rect in ((30, 14, 119, 49), (0, 622, 1080, 1122), (350, 1630, 730, 1750), (350, 1875, 730, 1915)):
            diff.paste(0, rect)
        return None if diff.getbbox(alpha_only=False) else 'audio_stop'


def note_flags(thought: str, action: dict) -> list[str]:
    """Conservative intent checks. Never infer an action from a completed past operation."""
    if action.get('type') != 'wait':
        return []
    if re.search(r'\b(?:wait|waiting|pause|let|give|settle|delay)\b', thought, re.I):
        return []
    if re.search(r'(?:^|[.;:]\s*|\bi will\s+)(?:tap|click|press|open|swipe|type|select|long[- ]press)\b',
                 thought.strip(), re.I):
        return ['wait_action_conflict']
    return ['wait_intent_unclear']


def verify_captures(rows: list[dict]) -> None:
    """Validate both images before export. A legacy episode has no capture metadata at all."""
    if not any('capture' in row for row in rows):
        return
    for row in rows:
        meta = row.get('capture')
        if not isinstance(meta, dict) or meta.get('step_id') != row['step_id']:
            raise ValueError('missing or inconsistent capture step')
        path = Path(row['image'])
        original = path.read_bytes()
        if hashlib.sha256(original).hexdigest() != meta.get('input_sha256'):
            raise ValueError('teacher input frame mismatch')
        current = original if meta.get('match') == 'exact' else path.with_suffix('.execution.png').read_bytes()
        if hashlib.sha256(current).hexdigest() != meta.get('execution_sha256'):
            raise ValueError('execution frame mismatch')
        action = json.loads(row['conversations'][-1]['content'])
        task = row['episode_id'].rsplit(':', 1)[0]
        if 'wait_action_conflict' in note_flags(row.get('thought', ''), action) and (row.get('intervention') or {}).get('actor') != 'student':
            raise ValueError('teacher wait action conflicts with note')
        match = match_capture(task, original, current, action, intervention='intervention' in row,
                              foreground_package=row.get('foreground_package'))
        if not match or match != meta.get('match'):
            raise ValueError('unverified execution frame change')
        if meta.get('frozen_wait') and not (
                task == 'MarkorTranscribeVideo' and row.get('runtime_backend') == 'firecracker'
                and row.get('foreground_package') == 'org.videolan.vlc' and 'intervention' not in row
                and action.get('type') == 'wait' and match in ('vlc_transcription', 'exact')
                and transcription_frame(original)):
            raise ValueError('unverified frozen video wait')
        if 'intervention' in row:
            review = row['intervention']
            if (review.get('frame_sha256') != meta['input_sha256'] or
                    review.get('execution_frame_sha256', review['frame_sha256']) != meta['execution_sha256']):
                raise ValueError('intervention capture mismatch')
