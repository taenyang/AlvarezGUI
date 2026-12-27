import hashlib
import io
import json
from unittest.mock import patch

from PIL import Image

from alvarezgui import teacher_capture as capture
from scripts.recording_recovery import classify_evidence, failure_signature, next_attempt, recovery_hint, repeated_rejection
from scripts.rsi_guidance import METHODS, RECORDING_HINTS, TASK_CONVENTIONS


def test_only_fixed_stale_frame_failures_are_refunded():
    stale = [dict(seed=i, result='infra', end='stale_frame') for i in range(3) for _ in range(3)]
    args = dict(quota=2, seeds=range(5))
    assert next_attempt(stale, **args).reason == 'infra_exhausted'
    args['capture_version'] = 'dialog-1'
    history = stale + [dict(seed=0, result='accepted')] + [dict(seed=1, result='unsolved')]*2
    result = next_attempt(history, **args)
    assert result.seed == 2 and result.refunded == 6
    assert next_attempt([dict(x, capture_version='dialog-1') for x in stale], **args).reason == 'infra_exhausted'
    assert next_attempt([dict(x, end='recorder_failed') for x in stale], **args).reason == 'infra_exhausted'
    assert next_attempt(history + [dict(seed=3, result='accepted')], **args).reason == 'complete'
    assert next_attempt(history, max_failed=1, **args).reason == 'teacher_exhausted'


def test_repeat_requires_distinct_seeds_and_never_copies_untrusted_text():
    row = dict(step_id=2, conversations=[dict(content=json.dumps({'type': 'text', 'text': 'private'}))])
    sig = failure_signature({'labels': {'2': 'wrong'}}, [row])
    assert sig == ['2:text:wrong']
    hist = [dict(result='quarantine', seed=i, failure_signature=sig, issues={'wrong': 1, 'private': 3})
            for i in (1, 1, 2, 3)]
    assert not repeated_rejection(hist[:3])
    assert repeated_rejection(hist) == sig
    assert not repeated_rejection(hist + [dict(result='accepted')])
    assert not repeated_rejection(hist + [dict(hist[-1], failure_signature=['3:tap:wrong'])])
    assert 'private' not in recovery_hint(hist)
    assert 'budget' in recovery_hint([dict(result='unsolved', end='max_steps')])


def test_feedback_only_uses_vetted_methods_from_rejected_steps():
    steps = [dict(label='redundant', evidence='Dismissing the keyboard reveals nothing. Type privateTitle'),
             dict(label='wrong', evidence='The adjacent card is another activity. Tap (123, 456).'),
             dict(label='keep', evidence='Bluetooth is visible')]
    codes = classify_evidence(iter(steps))
    assert codes == ['keyboard', 'switch_app']
    hint = recovery_hint([dict(result='quarantine', method_codes=codes), dict(result='infra')])
    assert 'keyboard' in hint and 'app drawer' in hint
    assert 'privateTitle' not in hint and '123' not in hint
    assert not recovery_hint([dict(result='accepted', method_codes=codes)])


def test_recorder_and_reviewer_share_scoped_conventions():
    for task in ('FilesMoveFile', 'FilesDeleteFile', 'VlcCreatePlaylist', 'VlcCreateTwoPlaylists'):
        assert TASK_CONVENTIONS[task] in RECORDING_HINTS[task]
    assert 'VlcCreatePlaylist' not in METHODS
    assert 'VlcCreatePlaylist' in TASK_CONVENTIONS
    assert 'MarkorTranscribeVideo' not in TASK_CONVENTIONS
    assert len(METHODS['MarkorTranscribeVideo'].split()) <= 120


def test_bluetooth_only_uniform_animation_with_verified_dialog():
    def png(x, bad=None):
        im = Image.new('RGB', (1080, 2400), 'white')
        im.paste((250, 248, 255), capture._BT_STRIP)
        im.paste((232, 231, 239), (341, 1039, 740, 1050))
        im.paste((73, 93, 146), (x, 1039, x+100, 1050))
        if bad:
            im.putpixel(bad, (0, 255, 0))
        buf = io.BytesIO()
        im.save(buf, 'PNG')
        return buf.getvalue()
    a, b = png(360), png(420)
    done = dict(type='tap', x=825, y=574)
    def match(frame=b, action=done, task='SystemBluetoothTurnOn', package=None, intervention=False):
        return capture.match_capture(task, a, frame, action, intervention=intervention, foreground_package=package)
    assert not match()
    template = Image.open(io.BytesIO(a))
    template.paste(0, capture._BT_STRIP)
    key = hashlib.sha256(template.crop((0, 650, 1080, 1880)).tobytes()).hexdigest()
    with patch.object(capture, '_BT_DIALOG', key):
        assert match() == 'bluetooth_progress'
        assert match(action=dict(type='wait', duration_ms=1000)) == 'bluetooth_progress'
        assert not match(action=dict(type='terminate', reason='done'))
        assert not match(action=dict(type='tap', x=795, y=498))
        assert not match(intervention=True)
        assert not match(package='com.android.settings')
        assert not match(task='SystemBluetoothTurnOff')
        for pos in ((380, 1040), (795, 1180), (80, 2050)):
            assert not match(png(420, pos))
