import io
import json
import os
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import Mock, patch

os.environ.setdefault("TEACHER_API_KEY", "test")
os.environ.setdefault("TEACHER_GATEWAY", "http://gateway.test")

from scripts.teacher_bench import no_effect, palette_selection  # noqa: E402


class StudentOwnerTest(unittest.TestCase):
    def test_explicit_owner_and_inflight_runner(self):
        from scripts.teacher_bench import student_owner
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, ALVAREZ_DATA_DIR=tmp):
            work = Path(tmp) / 'rsi' / 'rsi_case'
            attempt = work / 'recording' / 'attempts' / 'task-1'
            attempt.mkdir(parents=True)
            self.assertIsNone(student_owner(attempt, None))
            (work / 'record.pid').write_text(str(os.getppid()))
            self.assertEqual(student_owner(attempt, None), 'rsi_case')
            self.assertIsNone(student_owner(attempt, 'public'))
            self.assertIsNone(student_owner(work / 'other', None))
            (work / 'record.pid').write_text('0')
            self.assertIsNone(student_owner(attempt, None))
            self.assertEqual(student_owner(attempt, 'rsi_case'), 'rsi_case')


class GatewayTest(unittest.TestCase):
    def test_transient_gateway_failures_retry_without_logging_response(self):
        from scripts import teacher_bench as bench
        from urllib.error import HTTPError
        replies = [HTTPError('url', status, 'secret', {}, io.BytesIO(body)) for status, body in
                   [(400, b'upstream TIMEOUT secret'), (429, b'secret'), (502, b'secret')]]
        replies.extend([TimeoutError('secret'), io.BytesIO(b'{"ok": true}')])
        with patch.object(bench.urllib.request, 'urlopen', side_effect=replies), \
             patch.object(bench.time, 'sleep') as sleep, patch.object(bench.sys, 'stderr', io.StringIO()) as log:
            self.assertEqual(bench._post('/test', {'model': 'test'}), {'ok': True})
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [10, 20, 30, 40])
        self.assertIn('400: timeout', log.getvalue())
        self.assertNotIn('secret', log.getvalue())

    def test_exhaustion_and_permanent_error_persist_safe_diagnostics(self):
        from scripts import teacher_bench as bench
        from urllib.error import HTTPError
        for status, attempts in [(400, 1), (401, 1), (408, 2), (503, 2)]:
            with self.subTest(status=status), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                frame = out / 'frame'
                frame.write_bytes(b'png')
                events = [dict(event='ready', instruction='goal'), dict(event='look', frame=str(frame)), dict(event='quit')]
                errors = [HTTPError('private', status, 'secret', {}, io.BytesIO(b'secret')) for _ in range(2)]
                proc = Mock()
                proc.stdin.write.side_effect = len
                post = bench._post
                with patch.object(bench.subprocess, 'Popen', return_value=proc), patch.object(bench.os, 'set_blocking'), \
                     patch.object(bench, 'recorder_events', return_value=iter(events)), patch.object(bench.time, 'sleep'), \
                     patch.object(bench.urllib.request, 'urlopen', side_effect=errors) as send, \
                     patch.object(bench, '_post', side_effect=lambda *args: post(*args, attempts=2)):
                    result = bench.episode('test', 'BrowserDraw', 7, out, 1, out / 'log')
                self.assertEqual(send.call_count, attempts)
                self.assertEqual((result['end'], result['format_errors']), ('gateway_failed', 0))
                error = json.loads((out / 'log').read_text())['error']
                self.assertIn(f'{status}:', error)
                self.assertIn(f'attempts={attempts} elapsed=', error)
                self.assertNotIn('secret', error)


class ProposalRepairTest(unittest.TestCase):
    done = dict(thought='Done.', memory_update={}, action={'type': 'terminate', 'reason': 'done'})
    wait = dict(thought='Wait for loading.', memory_update={}, action={'type': 'wait', 'duration_ms': 500})
    bad = dict(wait, memory_update={'source_9': 'private'})

    def record(self, turns, repair=True, profile='structured-v3'):
        from scripts import teacher_bench as bench
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ):
            os.environ.pop('ALVAREZ_MEMORY_TOKENIZER', None)
            out = Path(tmp)
            image = out / 'look.png'
            image.write_bytes(b'png')
            events = [dict(event='ready', instruction='goal')]
            replies = []
            step = 0
            for reply, event in turns:
                events.append(dict(event='look', frame=str(image), step=step))
                replies.append((json.dumps(reply), {}))
                if event == 'step':
                    done = reply['action']['type'] == 'terminate'
                    events.append(dict(event='step', done=done, invalid=False))
                    step += 1
                    if done:
                        events.append(dict(event='finished', solved=True))
                elif event:
                    events.append(dict(event=event, error='ADB action timed out: private'))
            events.append(dict(event='quit'))
            proc = Mock()
            proc.stdin.write.side_effect = len
            with patch.object(bench.subprocess, 'Popen', return_value=proc), patch.object(bench.os, 'set_blocking'), \
                 patch.object(bench, 'recorder_events', return_value=iter(events)), patch.object(bench.time, 'sleep'), \
                 patch.object(bench, 'ask', side_effect=replies) as ask:
                result = bench.episode('teacher', 'BrowserDraw', 7, out, 40, out / 'log', memory_protocol=True,
                                       memory_profile=profile, repair_proposals=repair)
            self.assertEqual(json.loads((out / 'log').read_text()), result)
            prompts = [call.args[1] for call in ask.call_args_list]
            commands = [json.loads(c.args[0]) for c in proc.stdin.write.call_args_list if c.args[0].startswith(b'{')]
            return result, prompts, commands

    def test_flat_memory_committed_on_execution(self):
        update = {'progress': 'Form open.'}
        result, _, commands = self.record([(dict(self.wait, memory_update=update), 'step'), (self.done, 'step')])
        self.assertTrue(result['solved'])
        self.assertEqual(commands[1]['memory'], update)

    def test_patch_teacher_and_export_use_only_changed_slots(self):
        from scripts.build_teacher_dataset import build
        profile = 'structured-v4-patch'
        first = dict(thought='Waiting for loading.', memory={'blocker': 'Loading'}, action=self.wait['action'])
        last = dict(thought='Done.', memory={'blocker': None}, action=self.done['action'])
        result, prompts, commands = self.record([
            (self.wait, None), (dict(first, memory={'set': {'blocker': 'Loading'}}), None),
            (first, 'stale_frame'), (first, 'step'), (first, None), (last, 'step')], profile=profile)
        self.assertTrue(result['solved'])
        self.assertEqual(result['format_errors'], 3)
        self.assertTrue(all('memory_update' not in p and 'Omitted slots stay unchanged' in p for p in prompts))
        self.assertEqual([c['memory'] for c in commands], [{}, {}, first['memory']])
        self.assertEqual(commands[-1]['memory_update'], {'delete': ['blocker']})
        rows = [dict(id=f'BrowserDraw:7:{i}', episode_id='BrowserDraw:7', group_id='BrowserDraw', step_id=i,
                     thought=c['thought'], memory=c['memory'], memory_update=c['memory_update'], memory_profile=profile,
                     conversations=[{'role': 'user', 'content': 'goal'},
                                    {'role': 'assistant', 'content': json.dumps(c['action'])}])
                for i, c in enumerate(commands[1:])]
        _, targets, _ = build({'BrowserDraw:7': rows}, 16, False, memory_protocol=True)
        answers = [json.loads(x['conversations'][-1]['content']) for x in targets]
        self.assertEqual([x['memory'] for x in answers], [first['memory'], last['memory']])
        self.assertTrue(all('memory_update' not in x for x in answers))

    def test_preflight_repairs_do_not_dispatch_or_commit_bad_proposals(self):
        missing = dict(thought='Wait.', action=self.wait['action'])
        bad_action = dict(self.wait, action={'type': 'tap', 'x': 1080, 'y': 500},
                          memory_update={'set': {'progress': 'private'}})
        result, prompts, commands = self.record([(missing, None), (self.bad, None), (bad_action, None),
                                                 (self.wait, 'step'), (self.done, 'step')])
        self.assertTrue(result['solved'])
        self.assertEqual([r['stage'] for r in result['proposal_errors']], ['memory', 'memory', 'action'])
        self.assertIn('missing memory_update', prompts[1])
        self.assertIn('expected v3 slots', prompts[2])
        self.assertIn('action.x', prompts[3])
        self.assertNotIn('Validation error:', prompts[4])
        self.assertEqual([cmd['action']['type'] for cmd in commands], ['wait', 'terminate'])
        self.assertEqual([cmd['memory'] for cmd in commands], [{}, {}])
        self.assertNotIn('private', json.dumps([result, prompts, commands]))

    def test_streak_resets_only_on_execution_and_total_is_bounded(self):
        chunk = [(self.bad, None)] * 3 + [(self.wait, 'step')]
        result, _, _ = self.record(chunk * 2 + [(self.done, 'step')])
        self.assertTrue(result['solved'])
        self.assertEqual(result['format_errors'], 6)
        result, _, _ = self.record(chunk * 3 + [(self.bad, None)] * 3)
        self.assertEqual((result['format_errors'], result['steps']), (12, 3))
        self.assertTrue(result['end'].startswith('format_errors:'))
        result, _, _ = self.record([(self.bad, None)] * 3 + [(self.wait, 'stale_frame')] + [(self.bad, None)] * 3)
        self.assertEqual(result['proposal_errors'][-1]['consecutive'], 6)
        self.assertEqual(result['steps'], 0)

    def test_uncertain_execution_is_not_retried(self):
        for event in ('runtime_failed', 'action_failed', 'bad_json'):
            result, _, commands = self.record([(self.wait, event)])
            self.assertEqual(len(commands), 1)
            self.assertEqual(result['end'], 'recorder_failed')
            self.assertEqual(result['error'], f'{event}: timed out')

    def test_first_attempt_and_other_profiles_keep_original_behavior(self):
        for repair, profile in [(False, 'structured-v3'), (True, None)]:
            result, prompts, _ = self.record(([(self.bad, None)] * 3 + [(self.wait, 'step')]) * 2, repair, profile)
            self.assertEqual((result['steps'], result['format_errors']), (1, 6))
            self.assertNotIn('proposal_errors', result)
            self.assertNotIn('Validation error:', ''.join(prompts))
            self.assertNotIn('Example delta only', ''.join(prompts))
        invalid = dict(self.wait, action={'type': 'tap', 'x': 1080, 'y': 500})
        result, _, commands = self.record([(invalid, 'action_failed')], repair=False)
        self.assertEqual(commands[0]['action'], invalid['action'])
        self.assertEqual(result['end'], 'recorder_failed')


class NoEffectTest(unittest.TestCase):
    def test_unchanged_screen_after_a_step_is_a_mistake(self):
        self.assertTrue(no_effect(b"png", b"png", "tap"))

    def test_changed_screen_is_not_a_mistake(self):
        self.assertFalse(no_effect(b"png", b"png2", "tap"))

    def test_wait_may_leave_the_screen_unchanged(self):
        self.assertFalse(no_effect(b"png", b"png", "wait"))

    def test_first_step_has_nothing_to_mark(self):
        self.assertFalse(no_effect(None, b"png", None))

    def test_browser_brush_can_change_without_repainting(self):
        import io
        from PIL import Image, ImageDraw
        screen = Image.new("RGB", (1000, 2000), "white")
        ImageDraw.Draw(screen).rectangle((460, 1160, 540, 1240), fill="green")
        out = io.BytesIO()
        screen.save(out, format="PNG")
        action = {"type": "tap", "x": 500, "y": 600}
        self.assertTrue(palette_selection("BrowserDraw", out.getvalue(), action))
        self.assertFalse(palette_selection("BrowserMaze", out.getvalue(), action))
        self.assertFalse(palette_selection("BrowserDraw", out.getvalue(), {**action, "x": 200}))
        self.assertFalse(palette_selection("BrowserDraw", out.getvalue(), {"type": "swipe"}))


class InterventionTest(unittest.TestCase):
    def test_review_requires_explicit_disagreement_and_evidence(self):
        from alvarezgui.rsi_correction import review
        proposed = {"thought": "Read", "type": "tap", "x": 1, "y": 2}
        self.assertEqual(review('{"decision":"accept","steps_needed":2}', proposed, "goal", remaining=2)[0], "student")
        self.assertEqual(review('{"decision":"uncertain"}', proposed, "goal", remaining=2)[0], "uncertain")
        fix = dict(decision="correct", steps_needed=2, thought="Return", evidence="This is the wrong page", action={"type": "back"})
        self.assertEqual(review(json.dumps(fix), proposed, "goal", remaining=3)[0], "correction")
        self.assertEqual(review(json.dumps(fix), proposed, "goal", remaining=3)[1]["error_type"], "other")
        labeled = dict(fix, error_type="wrong_navigation")
        self.assertEqual(review(json.dumps(labeled), proposed, "goal", remaining=3)[1]["error_type"], "wrong_navigation")
        with self.assertRaisesRegex(ValueError, "error_type"):
            review(json.dumps(dict(fix, error_type="invented")), proposed, "goal", remaining=3)
        for bad in (dict(fix, evidence=""), dict(fix, action={"type": "tap", "x": 1, "y": 2}),
                    dict(fix, decision="unknown"), dict(fix, mistake=True), dict(fix, action={"type": "unknown"})):
            with self.assertRaises(ValueError):
                review(json.dumps(bad), proposed, "goal", remaining=3)

    def test_review_checks_whole_route_including_terminate(self):
        from alvarezgui.rsi_correction import review
        proposal = {"thought": "Open", "type": "home"}
        def decide(remaining, **fields):
            return review(json.dumps({"decision": "accept", **fields}), proposal, "goal", remaining=remaining)
        for n in (None, True, 1, 2.5):
            with self.assertRaises(ValueError):
                decide(2, steps_needed=n)
        self.assertEqual(decide(2, steps_needed=3)[0], "uncertain")
        fix = dict(decision="correct", thought="Return", evidence="Need back and save first",
                   action={"type": "back"}, error_type="budget_planning")
        self.assertEqual(decide(2, steps_needed=3, **fix)[0], "uncertain")
        self.assertEqual(decide(3, steps_needed=3, **fix)[1]["steps_needed"], 3)
        fix["action"] = {"type": "terminate", "reason": "done"}
        self.assertEqual(decide(1, steps_needed=1, **fix)[0], "correction")
        with self.assertRaises(ValueError):
            decide(2, steps_needed=2, **fix)

    def test_vlc_spinner_requires_known_toolbar_two_rings_and_unchanged_body(self):
        import hashlib
        from PIL import Image, ImageDraw
        from scripts import teach_android_world as teach
        def png(angle, spot=None):
            im = Image.new('RGBA', (1080, 2400), 'white')
            if angle is not None:
                ImageDraw.Draw(im).arc((515, 301, 564, 349), angle, angle + 90, (255, 97, 10), width=4)
            if spot:
                im.putpixel(spot, (255, 97, 10, 255))
            data = io.BytesIO()
            im.save(data, 'PNG')
            return data.getvalue()
        a, b = png(0), png(180, (72, 24))
        task = 'VlcCreateTwoPlaylists'
        self.assertFalse(teach.matches_review(task, a, b))
        toolbar = hashlib.sha256(b'\xff' * (1080 * 208 * 3)).hexdigest()
        with patch('alvarezgui.teacher_capture._VLC_TOOLBAR', toolbar):
            self.assertTrue(teach.matches_review(task, a, b))
            self.assertTrue(teach.match_capture('VlcCreatePlaylist', a, b, {}, intervention=False))
            self.assertFalse(teach.match_capture('VlcCreatePlaylist', a, b, {}, intervention=True))
            self.assertFalse(teach.match_capture('VlcCreatePlaylist', a, png(90, (540, 1200)), {}, intervention=False))
            self.assertFalse(teach.matches_review('SystemCopyToClipboard', a, b))
            for changed in (png(None), png(90, (540, 325)), png(90, (540, 1200))):
                self.assertFalse(teach.matches_review(task, a, changed))

    def test_playlist_review_requires_known_loading_page_and_safe_action(self):
        import hashlib
        from PIL import Image, ImageDraw
        from alvarezgui import teacher_capture as capture
        def png(angle, dots=False, point=None, color='black'):
            image = Image.new('RGBA', (1080, 2400), 'white')
            if angle is not None:
                ImageDraw.Draw(image).arc((515, 301, 564, 349), angle, angle + 90, (255, 97, 10), width=4)
            if dots:
                image.putpixel((617, 1214), (117, 117, 117, 255))
            if point:
                ImageDraw.Draw(image).point(point, fill=color)
            data = io.BytesIO()
            image.save(data, 'PNG')
            return data.getvalue()
        a, b = png(0), png(180, True, (537, 298), (255, 215, 194))
        def digest(image):
            return hashlib.sha256(image.convert('RGB').tobytes()).hexdigest()
        labels = {digest(Image.open(io.BytesIO(data)).crop(capture._VLC_LOADING)) for data in (a, b)}
        static = Image.new('RGB', (1080, 2400), 'white')
        for box in ((513, 299, 567, 352), (537, 298, 543, 299), (537, 352, 543, 353),
                    (617, 1214, 652, 1221), (30, 14, 119, 49)):
            static.paste(0, box)
        browse = dict(type='tap', x=499, y=912)
        def match(current, action=browse, package='org.videolan.vlc', task='VlcCreatePlaylist'):
            return capture.match_capture(task, a, current, action, intervention=True, foreground_package=package)
        self.assertIsNone(match(b))
        with patch.object(capture, '_VLC_VIDEO_LOADING', digest(static)), patch.object(capture, '_VLC_LABELS', labels):
            self.assertEqual(match(b), 'vlc_playlist_loading')
            self.assertEqual(match(b, {'type': 'wait'}), 'vlc_playlist_loading')
            for change in [png(None, True), png(180, True, (540, 325)), png(180, True, (538, 352)),
                           png(180, True, (620, 1214)), png(180, True, (500, 2100)), png(180, True, (10, 95))]:
                self.assertIsNone(match(change))
            for action in [dict(browse, x=50), dict(browse, y=130), {'type': 'terminate'}, {'type': 'swipe'}]:
                self.assertIsNone(match(b, action))
            self.assertIsNone(match(b, package='another.app'))
            self.assertIsNone(match(b, task='VlcCreateTwoPlaylists'))

    def test_ordinary_clock_tolerance_does_not_accept_caret_or_content(self):
        from PIL import Image, ImageDraw
        from alvarezgui.teacher_capture import caret_change, match_capture
        def png(box):
            im = Image.new('RGB', (1080, 2400), 'white')
            if box:
                ImageDraw.Draw(im).rectangle(box, fill='black')
            data = io.BytesIO()
            im.save(data, 'PNG')
            return data.getvalue()
        a, clock, cursor, text = (png(b) for b in (None, (45, 20, 80, 42), (90, 320, 94, 370), (90, 320, 145, 370)))
        self.assertTrue(caret_change(a, cursor))
        self.assertFalse(caret_change(a, text))
        task = 'SimpleCalendarAddOneEventInTwoWeeks'
        self.assertTrue(match_capture(task, a, clock, {}, intervention=False))
        self.assertIsNone(match_capture(task, a, clock, {}, intervention=True))
        for b in (text, cursor):
            self.assertIsNone(match_capture(task, a, b, {}, intervention=False))

    def test_reserved_seed_and_wrong_model_blocked(self):
        from alvarezgui.model import ModelError
        from alvarezgui.rsi_correction import propose
        svc = Mock()
        for seed in (200, 1000000, 1501, -1):
            with self.assertRaises(ValueError):
                propose(svc, "base", seed, "goal", b"png", [])
        svc.infer.assert_not_called()
        with self.assertRaises(ModelError):
            propose(svc, "base", 7, "goal", b"png", [])

    def test_only_status_clock_may_change_for_time_independent_intervention(self):
        from scripts.teach_android_world import matches_review
        from PIL import Image
        def png(x, y, size=(1080, 2400)):
            im = Image.new('RGBA', size, 'white')
            im.putpixel((x, y), (0, 0, 0, 255))
            data = io.BytesIO()
            im.save(data, 'PNG')
            return data.getvalue()
        original, tick = png(96, 17), png(100, 30)
        self.assertTrue(matches_review('MarkorChangeNoteContent', original, tick))
        self.assertFalse(matches_review('SimpleCalendarAddOneEvent', original, tick))
        self.assertFalse(matches_review('MarkorChangeNoteContent', original, png(100, 50)))
        self.assertFalse(matches_review('SystemCopyToClipboard', original, png(42, 304)))
        self.assertFalse(matches_review('VlcCreateTwoPlaylists', original, png(96, 17, (540, 1200))))

    def test_same_vm_takeover_through_recorder_build_and_replay(self):
        self._takeover(False)

    def test_gated_takeover_through_recorder_build_and_replay(self):
        self._takeover(True)

    def _takeover(self, gated):
        from alvarezgui import working_memory as wm
        import base64
        import sys
        from PIL import Image
        from scripts import teacher_bench as bench, teach_android_world as teach
        from alvarezgui.model import InferenceResponse
        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
            import rsi_round as r
            from rsi_replay import ReplayPool
        task, goal, version = "VlcCreatePlaylist", "Create playlist", "base"
        eid = f"{task}:7"
        tap = {"type": "tap", "x": 100, "y": 50}
        fix = {"type": "tap", "x": 300, "y": 200}
        stop = {"type": "terminate", "reason": "done"}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            screens = [out / f"frame{i}.png" for i in range(3)]
            for i, screen in enumerate(screens):
                Image.new("RGB", (10, 10), (i, 0, 0)).save(screen)
            # The first reviewed frame goes stale. It must be re-proposed without history.
            events = [{"event": "ready", "instruction": goal}]
            for i, action in [(0, None), (0, tap), (1, fix), (2, stop)]:
                events.append({"event": "look", "frame": str(screens[i]), "step": i})
                events.append({"event": "stale_frame"} if not action else
                              {"event": "step", "action": action, "invalid": False, "done": action == stop})
            events.append({"event": "finished", "solved": True})
            proc = Mock()
            commands = []
            def write(b):
                commands.append(b.decode())
                return len(b)
            proc.stdin.write.side_effect = write
            service = Mock()
            def infer(request):
                act = dict(tap, thought="Open  list") if not request.history else dict(stop, thought="premature finish")
                if gated:
                    act['memory_update'] = {'set': {'progress': 'List visible.'}} if not request.history else {}
                return InferenceResponse(request_id=request.request_id, model_version=version, action=act,
                                         output_format=wm.FORMAT if gated else "thought-action-v1",
                                         raw_output=json.dumps(act), latency_ms=1)
            service.infer.side_effect = infer
            replies = [{"decision": "accept", "steps_needed": 3}, {"decision": "accept", "steps_needed": 3},
                       {"decision": "correct", "steps_needed": 2, "action": fix, "thought": "Save playlist", "evidence": "Save is pending"},
                       {"thought": "Playlist saved", "action": stop}]
            if gated:
                replies[2]['memory_update'] = {'set': {'progress': 'Save is visible.'}}
                replies[3]['memory_update'] = {}
            with patch.object(bench.subprocess, "Popen", return_value=proc), patch.object(bench.os, "set_blocking"), \
                 patch.object(bench, "recorder_events", return_value=iter(events)), patch.object(bench.time, "sleep"), \
                 patch.object(bench, "ask", side_effect=[(json.dumps(a), {}) for a in replies]) as ask:
                result = bench.episode("gpt-test", task, 7, out, 28, out / "log", student=(version, service),
                                       memory_protocol=gated, memory_profile=wm.GATED if gated else None)
            self.assertEqual((result["solved"], result["correction_step"], result["steps"]), (True, 1, 3))
            self.assertEqual(service.infer.call_count, 3)
            for i, call in enumerate(service.infer.call_args_list):
                request = call.args[0]
                self.assertEqual(base64.b64decode(request.image_uri.split(",")[1]), ask.call_args_list[i].args[2])
                self.assertEqual(request.history, [] if i < 2 else [dict(tap, thought="Open  list")])
            self.assertNotIn("premature finish", ask.call_args_list[-1].args[1])
            runtime = Mock(spec=teach.FirecrackerAndroidRuntime)
            runtime.config = Namespace(state_dir=out)
            runtime.initialize_task.return_value = {"instruction": goal}
            runtime.observe.side_effect = [{"image_uri": screens[i].as_uri()} for i in (0, 1, 0, 0, 1, 1, 2, 2, 2)]
            runtime.execute.side_effect = [{"done": done, "reward": {"total": int(done), "success": done}}
                                           for done in (False, False, True)]
            with patch.object(teach, "runtime_from_settings", return_value=runtime), patch.object(teach, "Settings"), \
                 patch.object(teach, "default_instruction", return_value=goal), patch.object(teach.signal, "signal"), \
                 patch.object(teach.sys, "stdin", io.StringIO(''.join(commands))), patch.object(teach, "emit") as emit:
                args = Namespace(env_file=out, rootfs=None, task=task, seed=7, out=out, commands=Path("-"), resume=False)
                self.assertEqual(teach.main(args), 0)
            self.assertIn("stale_frame", [c.kwargs["event"] for c in emit.call_args_list])
            self.assertEqual([c.args[1] for c in runtime.execute.call_args_list], [tap, fix, stop])
            runtime.create.assert_called_once()
            raw = r.load(out)
            rows, drops = r.raw_examples(raw, {}, {task}, interventions={eid: (version, "gpt-test")})
            self.assertFalse(drops)
            train = rows[eid]
            if gated:
                self.assertEqual([r['memory'] for r in train], [{'progress': 'List visible.'}, {'progress': 'Save is visible.'}])
                self.assertTrue(all(r['memory_profile'] == wm.GATED for r in raw[eid] + train))
            self.assertEqual([a["step_id"] for a in train], [1, 2])
            self.assertEqual([a.get("sft_weight", 1) for a in train], [2, 1])
            self.assertEqual(train[0]["history"], [dict(tap, thought="Open  list")])
            self.assertNotIn("premature finish", json.dumps(train))
            self.assertNotIn("Save is pending", json.dumps(train))
            replay = ReplayPool()
            replay.add("raw", [dict(t, source="gpt-teacher") for t in train], {
                "selection": "raw-v1", "corrections": {eid: {"step_id": 1}},
                "added": [{"episode_id": eid, "mistakes": [], "student_prefix_steps": 1}]})
            sampled, _ = replay.sample("next")
            self.assertEqual(len(sampled), 2)
            self.assertTrue(all("sft_weight" not in row for row in sampled))


class RecorderProtocolTest(unittest.TestCase):
    def test_normal_teacher_reasks_for_conflicting_wait_and_stale_frame(self):
        import hashlib
        from scripts import teacher_bench as bench
        from alvarezgui.teacher_capture import note_flags
        wait = {'type': 'wait', 'duration_ms': 1500}
        self.assertEqual(note_flags('Page loading. Wait before tapping.', wait), [])
        self.assertEqual(note_flags('The page is open.', wait), ['wait_intent_unclear'])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            picture = out / 'look.png'
            picture.write_bytes(b'original')
            look = dict(event='look', step=0, frame=str(picture))
            events = [dict(event='ready', instruction='goal'), look, look, dict(event='stale_frame'), look,
                      dict(event='step', done=True, invalid=False), dict(event='finished', solved=True)]
            replies = [dict(thought='Form ready; tap Save.', action=wait),
                       dict(thought='Go back.', action={'type': 'back'}),
                       dict(thought='Finished.', action={'type': 'terminate', 'reason': 'done'})]
            proc = Mock()
            proc.stdin.write.side_effect = len
            with patch.object(bench.subprocess, 'Popen', return_value=proc) as spawn, patch.object(bench.os, 'set_blocking'), \
                 patch.object(bench, 'recorder_events', return_value=iter(events)), \
                 patch.object(bench, 'ask', side_effect=[(json.dumps(item), {}) for item in replies]):
                result = bench.episode('test', 'VlcCreatePlaylist', 7, out, 1, out / 'log')
            self.assertIn('--require-capture', spawn.call_args.args[0])
            self.assertTrue(result['solved'])
            self.assertEqual((result['steps'], result['note_conflicts'], result['stale_frames']), (1, 1, 1))
            commands = [json.loads(c.args[0]) for c in proc.stdin.write.call_args_list if c.args[0].startswith(b'{')]
            self.assertEqual([c['action']['type'] for c in commands], ['back', 'terminate'])
            for cmd in commands:
                self.assertEqual(cmd['input_step'], 0)
                self.assertEqual(cmd['input_sha256'], hashlib.sha256(b'original').hexdigest())

    def test_unchanged_markor_newline_is_not_automatically_a_mistake(self):
        from scripts import teacher_bench as bench
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            picture = out / 'look.png'
            picture.write_bytes(b'unchanged')
            look = dict(event='look', step=0, frame=str(picture))
            events = [dict(event='ready', instruction='goal'), look, dict(event='step', invalid=False, done=False),
                      dict(look, step=1), dict(event='step', invalid=False, done=True), dict(event='finished', solved=True)]
            replies = [dict(thought='Add a blank line.', action={'type': 'enter'}),
                       dict(thought='Saved.', action={'type': 'terminate', 'reason': 'done'})]
            proc = Mock()
            proc.stdin.write.side_effect = len
            with patch.object(bench.subprocess, 'Popen', return_value=proc), patch.object(bench.os, 'set_blocking'), \
                 patch.object(bench, 'recorder_events', return_value=iter(events)), patch.object(bench.time, 'sleep'), \
                 patch.object(bench, 'ask', side_effect=[(json.dumps(item), {}) for item in replies]):
                result = bench.episode('test', 'MarkorMergeNotes', 7, out, 2, out / 'log')
            self.assertTrue(result['solved'])
            self.assertEqual(result['mistakes'], 0)

    def test_ordinary_capture_binds_original_and_rechecks_execution_before_export(self):
        import hashlib
        import sys
        from PIL import Image
        from scripts import teach_android_world as teach
        with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1] / 'scripts'), *sys.path]):
            from build_teacher_dataset import build, load
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            task = 'VlcCreateTwoPlaylists'
            screens = []
            for i, point in enumerate(((90, 24), (90, 1200), (95, 24))):
                im = Image.new('RGBA', (1080, 2400), 'white')
                im.putpixel(point, (0, 0, 0, 255))
                path = out / f'screen{i}.png'
                im.save(path)
                screens.append(path)
            digest = hashlib.sha256(screens[0].read_bytes()).hexdigest()
            command = dict(thought='Both playlists saved.', action={'type': 'terminate', 'reason': 'done'},
                           input_step=0, input_sha256=digest)
            lines = []
            for cmd in [dict(command, input_step=1), dict(command, input_sha256='bad'), command, command, command]:
                lines.extend(['look', json.dumps(cmd)])
            runtime = Mock(spec=teach.FirecrackerAndroidRuntime)
            runtime.config = Namespace(state_dir=out)
            runtime.initialize_task.return_value = {'instruction': 'Create playlists'}
            runtime.observe.side_effect = [dict(image_uri=screens[i].as_uri(), foreground_package='changed' if j == 7 else 'app')
                                           for j, i in enumerate((0, 0, 0, 0, 0, 1, 0, 0, 0, 2, 2))]
            runtime.execute.return_value = dict(done=True, reward={'total': 1, 'success': True})
            args = Namespace(env_file=out, rootfs=None, task=task, seed=7, out=out, commands=Path('-'),
                             resume=False, require_capture=True)
            with patch.object(teach, 'runtime_from_settings', return_value=runtime), patch.object(teach, 'Settings'), \
                 patch.object(teach, 'default_instruction', return_value='goal'), patch.object(teach.signal, 'signal'), \
                 patch.object(teach.sys, 'stdin', io.StringIO('\n'.join(lines))), patch.object(teach, 'emit') as emit:
                self.assertEqual(teach.main(args), 0)
            self.assertEqual(sum(c.kwargs['event'] == 'stale_frame' for c in emit.call_args_list), 4)
            runtime.execute.assert_called_once()
            raw = load(out)
            row = raw[task + ':7'][0]
            original = Path(row['image'])
            execution = original.with_suffix('.execution.png')
            self.assertEqual(original.read_bytes(), screens[0].read_bytes())
            self.assertEqual(execution.read_bytes(), screens[2].read_bytes())
            self.assertEqual(row['capture']['match'], 'review_match')
            plain, rich, _ = build(raw, 8, False)
            self.assertNotIn('capture', plain[0])
            self.assertNotIn('capture', rich[0])
            execution.write_bytes(screens[1].read_bytes())
            with self.assertRaisesRegex(ValueError, 'execution frame mismatch'):
                build(raw, 8, False)
            row['capture']['execution_sha256'] = hashlib.sha256(execution.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, 'unverified execution'):
                build(raw, 8, False)
            original.write_bytes(screens[1].read_bytes())
            with self.assertRaisesRegex(ValueError, 'teacher input frame mismatch'):
                build(raw, 8, False)

    def test_sms_retry_restores_observed_image_when_second_capture_matches_exactly(self):
        import hashlib
        from PIL import Image
        from scripts import teach_android_world as teach
        from alvarezgui.teacher_capture import verify_captures
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original, blink = root/'original.png', root/'blink.png'
            Image.new('RGB', (12, 20), 'white').save(original)
            Image.new('RGB', (12, 20), 'black').save(blink)
            digest = hashlib.sha256(original.read_bytes()).hexdigest()
            command = dict(input_sha256=digest, input_step=0, thought='Message sent.',
                           action={'type': 'terminate', 'reason': 'done'})
            lease = Mock(sandbox='teacher', init={'instruction':'Send the message'})
            observation = dict(image_uri=original.as_uri(), foreground_package='sms')
            lease.look.return_value = observation
            lease.observe.side_effect = [dict(observation, image_uri=blink.as_uri()), observation, observation]
            lease.execute.return_value = dict(done=True, reward=dict(total=1, success=True))
            args = Namespace(task='SimpleSmsSend', seed=7, out=root, rootfs=None, env_file=root,
                             resume=False, commands=Path('-'), require_capture=True)
            with patch.object(teach, 'TeacherLease', return_value=lease), patch.object(teach, 'Settings'), \
                    patch.object(teach.time, 'sleep'), patch.object(teach.signal, 'signal'), patch.object(teach, 'emit'), \
                    patch.object(teach.sys, 'stdin', io.StringIO('look\n' + json.dumps(command) + '\n')):
                self.assertEqual(teach.main(args), 0)
            lease.execute.assert_called_once()
            row = json.loads((root/'SimpleSmsSend-7/trajectory.jsonl').read_text())
            self.assertEqual(row['capture']['match'], 'exact')
            self.assertEqual(Path(row['image']).read_bytes(), original.read_bytes())
            verify_captures([row])

    def test_progress_recheck_is_not_a_capture_exemption(self):
        from PIL import Image
        from alvarezgui.teacher_capture import retry_progress_frame, match_capture
        def png(*points):
            im = Image.new('RGBA', (1080, 2400), 'white')
            for point in points:
                im.putpixel(point, (0, 0, 0, 255))
            buf = io.BytesIO()
            im.save(buf, 'PNG')
            return buf.getvalue()
        a, tap = png(), dict(type='tap', x=100, y=180)
        for task, pkg, pos in [('SystemBluetoothTurnOn', None, (616, 1040)),
                               ('VlcCreateTwoPlaylists', 'org.videolan.vlc', (875, 768))]:
            b = png(pos)
            self.assertTrue(retry_progress_frame(task, a, b, pkg, tap))
            self.assertFalse(retry_progress_frame(task, a, b, 'other', tap))
            self.assertFalse(retry_progress_frame(task, a, png(pos, (120, 540)), pkg, tap))
            self.assertFalse(retry_progress_frame(task, a, b, pkg, dict(type='text', text='a')))
            self.assertIsNone(match_capture(task, a, b, tap, intervention=False, foreground_package=pkg))

    def test_stopwatch_running_only_ordinary_done_on_known_clock_screen(self):
        import hashlib
        from PIL import Image
        from alvarezgui import teacher_capture as capture
        base = Image.new('RGB', (1080, 2400), (26, 35, 126))
        def png(x, bad=None):
            img = base.copy()
            img.paste('white', (x, 1080, x + 45, 1180))
            if bad:
                img.putpixel(bad, (255, 0, 0))
            buf = io.BytesIO()
            img.save(buf, 'PNG')
            return buf.getvalue()
        original, current = png(410), png(505)
        task = 'ClockStopWatchRunning'
        done = dict(type='terminate', reason='done')
        def match(frame, action=done, package='com.android.deskclock', intervention=False):
            return capture.match_capture(task, original, frame, action, intervention=intervention,
                                         foreground_package=package)
        self.assertIsNone(match(current))
        base.paste(0, (30, 14, 119, 49))
        base.paste(0, capture._STOPWATCH_DIGITS)
        fingerprint = hashlib.sha256(base.tobytes()).hexdigest()
        base.paste((26, 35, 126), (0, 0, 1080, 2400))
        with patch.object(capture, '_RUNNING_STOPWATCH', fingerprint):
            self.assertEqual(match(current), 'stopwatch_running')
            self.assertIsNone(match(current, intervention=True))
            self.assertIsNone(match(current, package='other'))
            self.assertIsNone(match(current, dict(type='tap', x=500, y=900)))
            self.assertIsNone(match(png(505, (502, 1100))))
            self.assertIsNone(match(png(505, (501, 2200))))

    def test_audio_stop_exception_never_relaxes_intervention_or_other_controls(self):
        import hashlib
        from PIL import Image
        from alvarezgui import teacher_capture as capture
        def png(point):
            image = Image.new('RGB', (1080, 2400), 'white')
            image.putpixel(point, (1, 2, 3))
            buf = io.BytesIO()
            image.save(buf, 'PNG')
            return buf.getvalue()
        a, b = png((500, 700)), png((500, 1660))
        task, tap = 'AudioRecorderRecordAudio', dict(type='tap', x=687, y=884)
        self.assertIsNone(capture.match_capture(task, a, b, tap, intervention=False))
        controls = hashlib.sha256(b'\xff' * (1080 * 330 * 3)).hexdigest()
        with patch.object(capture, '_AUDIO_CONTROLS', controls):
            self.assertTrue(capture.audio_header_settling(png((100, 300))))
            header = Image.open(io.BytesIO(a)).crop((0, 0, 1080, 320))
            header.paste(0, (30, 14, 119, 49))
            with patch.object(capture, '_AUDIO_READY_HEADER', hashlib.sha256(header.tobytes()).hexdigest()):
                self.assertFalse(capture.audio_header_settling(a))
                self.assertTrue(capture.audio_header_settling(png((100, 300))))
            self.assertEqual(capture.match_capture(task, a, b, tap, intervention=False), 'audio_stop')
            self.assertIsNone(capture.match_capture(task, a, b, tap, intervention=True))
            self.assertIsNone(capture.match_capture(task, a, b, dict(tap, x=500), intervention=False))
            self.assertIsNone(capture.match_capture(task, a, png((100, 300)), tap, intervention=False))

    def test_partial_line_times_out_and_buffered_lines_are_not_lost(self):
        from scripts import teacher_bench as bench
        reader, writer = os.pipe()
        with os.fdopen(reader, "rb") as pipe, os.fdopen(writer, "wb", buffering=0) as send:
            events = bench.recorder_events(pipe)
            send.write(b'log\n{"event":"step"}\n{"event":"finished"}\n{"event":')
            self.assertEqual(next(events)["event"], "step")
            self.assertEqual(next(events)["event"], "finished")
            with patch.object(bench, "EVENT_TIMEOUT", 0.02), self.assertRaises(TimeoutError):
                next(events)

    def test_transcription_wait_binds_visible_letters_not_random_noise(self):
        import hashlib
        from PIL import Image, ImageDraw
        from alvarezgui.teacher_capture import match_capture, verify_captures

        def frame(level, *, change=False, overlay=False):
            im = Image.new('RGB', (1080, 2400))
            video = Image.new('RGB', (320, 240), (level, level, level))
            draw = ImageDraw.Draw(video)
            for x in (52, 65, 78, 91):
                draw.rectangle((x, 100, x + 4, 119), fill='yellow')
            if change:
                draw.rectangle((71, 110, 75, 119), fill='yellow')
            im.paste(video.resize((1080, 810)), (0, 795))
            if overlay:
                im.putpixel((200, 2000), (255, 255, 255))
            data = io.BytesIO()
            im.save(data, 'PNG')
            return data.getvalue()

        task, vlc = 'MarkorTranscribeVideo', 'org.videolan.vlc'
        wait = {'type': 'wait', 'duration_ms': 5000}
        a, b = frame(120), frame(130)
        def match(image, action=wait, app=vlc, name=task, review=False):
            return match_capture(name, a, image, action, intervention=review, foreground_package=app)
        self.assertEqual(match(b), 'vlc_transcription')
        self.assertIsNone(match(frame(130, change=True)))
        self.assertIsNone(match(frame(130, overlay=True)))
        self.assertIsNone(match(b, app='net.gsantner.markor'))
        self.assertIsNone(match(b, name='VlcCreatePlaylist'))
        self.assertIsNone(match(b, review=True))
        for action in ({'type': 'terminate', 'reason': 'done'}, {'type': 'text', 'text': 'no'},
                       {'type': 'tap', 'x': 500, 'y': 500}):
            self.assertIsNone(match(b, action))
        with tempfile.TemporaryDirectory() as tmp:
            original = Path(tmp)/'000.png'
            original.write_bytes(a)
            execution = original.with_suffix('.execution.png')
            execution.write_bytes(b)
            row = dict(step_id=0, image=str(original), episode_id=task + ':7', foreground_package=vlc,
                       conversations=[dict(content=json.dumps(wait))], thought='Wait for the next word.',
                       capture=dict(step_id=0, match='vlc_transcription', input_sha256=hashlib.sha256(a).hexdigest(),
                                    execution_sha256=hashlib.sha256(b).hexdigest()))
            verify_captures([row])
            execution.write_bytes(frame(130, change=True))
            row['capture']['execution_sha256'] = hashlib.sha256(execution.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, 'unverified execution'):
                verify_captures([row])

    def test_vlc_loading_dots_are_not_a_general_animation_exemption(self):
        import hashlib
        from PIL import Image
        from alvarezgui import teacher_capture as capture
        a = Image.new('RGB', (1080, 2400), 'white')
        def png(im):
            output = io.BytesIO()
            im.save(output, 'PNG')
            return output.getvalue()
        def digest(im, box):
            return hashlib.sha256(im.crop(box).tobytes()).hexdigest()
        def match(b, action, *, intervention=False, package='org.videolan.vlc'):
            return capture.match_capture('MarkorTranscribeVideo', png(a), png(b), action,
                                         intervention=intervention, foreground_package=package)
        tap = dict(type='tap', x=180, y=200)
        b = a.copy()
        b.putpixel((880, 1437), (100, 100, 100))
        self.assertIsNone(match(b, tap))
        label = (0, 1380, 1080, 1475)
        with patch.object(capture, '_VLC_BROWSE_TOOLBAR', digest(a, (0, 72, 1080, 280))), \
             patch.object(capture, '_VLC_BROWSE_LABELS', {digest(a, label), digest(b, label)}):
            self.assertEqual(match(b, tap), 'vlc_prompt')
            self.assertIsNone(match(b, tap, intervention=True))
            self.assertIsNone(match(b, tap, package='net.gsantner.markor'))
            self.assertIsNone(match(b, dict(tap, y=600)))
            b.putpixel((180, 420), (0, 0, 0))
            self.assertIsNone(match(b, tap))

    def test_playlist_overlay_dots_and_search_caret_only_allow_recapture(self):
        import hashlib
        from PIL import Image
        from alvarezgui import teacher_capture as capture
        task, package = 'VlcCreatePlaylist', 'org.videolan.vlc'
        def frame(cursor=False, dots=False, extra=None, query=False, x=189):
            im = Image.new('RGB', (1080, 2400), 'white')
            if query:
                im.paste((20, 20, 20), (200, 125, 490, 145))
            if cursor:
                im.paste((255, 136, 0), (x, 103, x + 3, 166))
            if dots:
                im.putpixel((631, 1214), (117, 117, 117))
            if extra:
                im.putpixel(extra, (0, 0, 0))
            buf = io.BytesIO()
            im.save(buf, 'PNG')
            return buf.getvalue()
        def digest(data, box):
            return hashlib.sha256(Image.open(io.BytesIO(data)).crop(box).tobytes()).hexdigest()
        a, b, c = frame(), frame(dots=True), frame(cursor=True, dots=True)
        toolbar = (0, 72, 1080, 280)
        labels = {digest(im, capture._VLC_LOADING) for im in (a, b)}
        with patch.object(capture, '_VLC_LABELS', labels), \
             patch.object(capture, '_VLC_PLAYLIST_MENU', digest(a, toolbar)):
            self.assertTrue(capture.retry_vlc_loading(task, a, b, package))
            self.assertFalse(capture.retry_vlc_loading(task, a, c, package))
            tap = dict(type='tap', x=500, y=900)
            self.assertIsNone(capture.match_capture(task, a, b, tap, intervention=False, foreground_package=package))
        with patch.object(capture, '_VLC_LABELS', labels), \
             patch.object(capture, '_VLC_SEARCH_LEFT', digest(a, (0, 72, 180, 280))), \
             patch.object(capture, '_VLC_SEARCH_RIGHT', {digest(a, (900, 72, 1080, 280))}):
            typed = frame(query=True)
            blink = frame(cursor=True, dots=True, query=True, x=574)
            self.assertFalse(capture.retry_vlc_loading(task, a, blink, package))
            self.assertFalse(capture.retry_vlc_loading(task, typed, frame(True, True, query=True, x=950), package))
            self.assertFalse(capture.retry_vlc_loading(task, blink, frame(True, query=True, x=570), package))
            for first, second in ((a, c), (c, a), (typed, blink), (blink, typed), (typed, frame(dots=True, query=True))):
                self.assertTrue(capture.retry_vlc_loading(task, first, second, package))
                self.assertIsNone(capture.match_capture(task, first, second, dict(type='wait'),
                                                        intervention=False, foreground_package=package))
            for point in ((189, 120), (300, 1000), (630, 1214)):
                self.assertFalse(capture.retry_vlc_loading(task, a, frame(True, True, point), package))

    def test_playlist_intervention_confirms_loading_page_before_single_dispatch(self):
        import hashlib
        from scripts import teach_android_world as teach
        from alvarezgui import teacher_capture as capture
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            task = 'VlcCreatePlaylist'
            screens = []
            for name in ('original', 'animation', 'confirmed', 'changed'):
                path = out / name
                path.write_bytes(name.encode())
                screens.append(dict(image_uri=path.as_uri(), foreground_package='org.videolan.vlc'))
            digest = hashlib.sha256(b'original').hexdigest()
            command = dict(thought='Open Browse', action=dict(type='tap', x=499, y=912),
                           input_step=0, input_sha256=digest, intervention=dict(actor='correction', frame_sha256=digest))
            runtime = Mock(spec=teach.FirecrackerAndroidRuntime)
            runtime.config = Namespace(state_dir=out)
            runtime.initialize_task.return_value = {'instruction': 'Create playlist'}
            runtime.observe.side_effect = [screens[i] for i in (0, 1, 3, 0, 1, 2, 2)]
            runtime.execute.return_value = dict(done=True, reward={'total': 1, 'success': True})
            args = Namespace(env_file=out, rootfs=None, task=task, seed=7, out=out, commands=Path('-'),
                             resume=False, require_capture=True)
            lines = ['look', json.dumps(command)] * 2
            with patch.object(teach, 'runtime_from_settings', return_value=runtime), patch.object(teach, 'Settings'), \
                 patch.object(teach, 'default_instruction', return_value='goal'), patch.object(teach.signal, 'signal'), \
                 patch.object(teach.sys, 'stdin', io.StringIO('\n'.join(lines))), patch.object(teach, 'emit') as emit, \
                 patch.object(teach, 'retry_vlc_loading', return_value=False), patch.object(teach.time, 'sleep'), \
                 patch.object(capture, '_playlist_loading_frame', side_effect=lambda data: data != b'changed'):
                self.assertEqual(teach.main(args), 0)
                self.assertEqual(sum(c.kwargs['event'] == 'stale_frame' for c in emit.call_args_list), 1)
                runtime.execute.assert_called_once()
                row = json.loads((out / f'{task}-7' / 'steps.jsonl').read_text())
                self.assertEqual(row['capture']['match'], 'vlc_playlist_loading')
                self.assertEqual(Path(row['image']).read_bytes(), b'original')
                self.assertEqual(Path(row['image']).with_suffix('.execution.png').read_bytes(), b'confirmed')
                capture.verify_captures([row])
                row['intervention']['execution_frame_sha256'] = digest
                with self.assertRaisesRegex(ValueError, 'intervention capture mismatch'):
                    capture.verify_captures([row])

    def test_playlist_loading_retry_requires_a_matching_recapture_before_terminate(self):
        import hashlib
        from PIL import Image
        from scripts import teach_android_world as teach
        from alvarezgui import teacher_capture as capture
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task, package = 'VlcCreatePlaylist', 'org.videolan.vlc'
            screens = []
            labels = set()
            for i, point in enumerate((None, (880, 1437), (180, 420))):
                im = Image.new('RGB', (1080, 2400), 'white')
                if point:
                    im.putpixel(point, (90, 90, 90))
                path = root / f'{i}.png'
                im.save(path)
                screens.append(dict(image_uri=path.as_uri(), foreground_package=package))
                labels.add(hashlib.sha256(im.crop((0, 1380, 1080, 1475)).tobytes()).hexdigest())
            toolbar = hashlib.sha256(im.crop((0, 72, 1080, 280)).tobytes()).hexdigest()
            a, b, changed = [(root / f'{i}.png').read_bytes() for i in range(3)]
            done = dict(type='terminate', reason='done')
            command = dict(thought='Playlist saved.', action=done, input_step=0, input_sha256=hashlib.sha256(a).hexdigest())
            runtime = Mock(spec=teach.FirecrackerAndroidRuntime)
            runtime.config = Namespace(state_dir=root)
            runtime.initialize_task.return_value = {'instruction': 'Create playlist'}
            runtime.observe.side_effect = [screens[i] for i in (0, 1, 2, 0, 1, 0, 0)]
            runtime.execute.return_value = dict(done=True, reward={'total': 1, 'success': True})
            args = Namespace(env_file=root, rootfs=None, task=task, seed=7, out=root, commands=Path('-'),
                             resume=False, require_capture=True)
            lines = ('look\n' + json.dumps(command) + '\n') * 2
            with patch.object(capture, '_VLC_BROWSE_TOOLBAR', toolbar), patch.object(capture, '_VLC_BROWSE_LABELS', labels), \
                 patch.object(teach, 'runtime_from_settings', return_value=runtime), patch.object(teach, 'Settings'), \
                 patch.object(teach, 'default_instruction', return_value='goal'), patch.object(teach.signal, 'signal'), \
                 patch.object(teach.sys, 'stdin', io.StringIO(lines)), patch.object(teach, 'emit') as emit, \
                 patch.object(teach.time, 'sleep'):
                self.assertTrue(capture.retry_vlc_loading(task, a, b, package))
                self.assertFalse(capture.retry_vlc_loading(task, a, changed, package))
                self.assertFalse(capture.retry_vlc_loading(task, a, b, 'other'))
                self.assertFalse(capture.retry_vlc_loading('MarkorTranscribeVideo', a, b, package))
                self.assertIsNone(capture.match_capture(task, a, b, done, intervention=False, foreground_package=package))
                self.assertEqual(teach.main(args), 0)
            self.assertEqual([c.kwargs['rechecks'] for c in emit.call_args_list if c.kwargs['event'] == 'stale_frame'], [1])
            runtime.execute.assert_called_once()
            row = json.loads(next(root.rglob('steps.jsonl')).read_text())
            self.assertEqual(row['capture']['match'], 'exact')
            self.assertEqual(Path(row['image']).read_bytes(), a)
            capture.verify_captures([row])

    def test_transcription_prompt_requires_the_close_control_and_unchanged_body(self):
        from PIL import Image
        from alvarezgui.teacher_capture import match_capture
        def png(dot=None):
            im = Image.new('RGB', (1080, 2400), 'black')
            # Recorded Pixel VLC tips X fingerprint, mocked only in this fixture.
            if dot:
                im.putpixel(dot, (255, 255, 255))
            data = io.BytesIO()
            im.save(data, 'PNG')
            return data.getvalue()
        a, b = png(), png((400, 2280))
        def check(current, x=87, y=40, intervention=False):
            return match_capture('MarkorTranscribeVideo', a, current, dict(type='tap', x=x, y=y),
                                 intervention=intervention, foreground_package='org.videolan.vlc')
        self.assertIsNone(check(b))
        with patch('alvarezgui.teacher_capture.hashlib.sha256') as sha:
            sha.return_value.hexdigest.return_value = '696f653cfc00bd16878c2a413804c6d80c57e3da0a123a36d0e47e7318b3a591'
            self.assertEqual(check(b), 'vlc_prompt')
            self.assertIsNone(check(b, intervention=True))
            self.assertIsNone(check(b, 500, 500))
            self.assertIsNone(check(png((400, 1200))))
            self.assertIsNone(check(png((95, 95))))

    def test_frozen_video_wait_uses_confirmed_pair_and_resumes_before_wait(self):
        import hashlib
        from PIL import Image, ImageDraw
        from scripts import teach_android_world as teach
        from alvarezgui.teacher_capture import verify_captures
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            observations = []
            for index in range(3):
                im = Image.new('RGB', (1080, 2400))
                draw = ImageDraw.Draw(im)
                draw.rectangle((0, 795, 1079, 1604), fill=(120+index, 120, 120))
                draw.rectangle((175, 1132, 260 + 70 * (index == 2), 1198), fill='yellow')
                path = root / f'input{index}.png'
                im.save(path)
                observations.append(dict(image_uri=path.as_uri(), foreground_package='org.videolan.vlc'))
            rt = Mock(spec=teach.FirecrackerAndroidRuntime)
            rt.config = Namespace(state_dir=root)
            rt.initialize_task.return_value = {'instruction': 'Transcribe the video'}
            rt.observe.side_effect = observations[:2]
            rt.execute.return_value = dict(done=False, reward={'total': 0})
            rt.health.side_effect = lambda sid: Namespace(sandbox_id=sid, healthy=True, state=teach.SandboxState.PAUSED)
            digest = hashlib.sha256((root/'input0.png').read_bytes()).hexdigest()
            command = dict(input_step=0, input_sha256=digest, thought='Wait for next word.',
                           action={'type':'wait', 'duration_ms':1000})
            args = Namespace(task='MarkorTranscribeVideo', seed=7, env_file=root, rootfs=None,
                             out=root, commands=Path('-'), require_capture=True, resume=False)
            with patch.object(teach, 'runtime_from_settings', return_value=rt), patch.object(teach, 'Settings'), \
                 patch.object(teach, 'default_instruction', return_value='goal'), patch.object(teach.signal, 'signal'), \
                 patch.object(teach.sys, 'stdin', io.StringIO('look\n' + json.dumps(command))), patch.object(teach, 'emit'):
                self.assertEqual(teach.main(args), 1)
            row = json.loads((root/'MarkorTranscribeVideo-7/steps.jsonl').read_text())
            self.assertTrue(row['capture']['frozen_wait'])
            self.assertEqual([c[0] for c in rt.method_calls][-7:],
                             ['observe', 'observe', 'pause', 'health', 'resume', 'execute', 'destroy'])
            verify_captures([row])
            rt.observe.side_effect = observations[2:]
            self.assertEqual(teach._freeze_video(rt, 's', observations[0]), (observations[2], None))
            self.assertFalse(teach._is_video_wait(json.dumps(dict(command, intervention={}))))

    def test_bound_video_freezes_thinking_but_rechecks_before_execution(self):
        import hashlib
        from PIL import Image
        from scripts import teach_android_world as teach
        for end in ('quit', 'wait', 'switch'):
            with self.subTest(end=end), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                img = root/'example.png'
                Image.new('RGB', (30, 40), 'white').save(img)
                vlc = dict(foreground_package='org.videolan.vlc', image_uri=img.as_uri())
                cmd = dict(input_step=0, input_sha256=hashlib.sha256(img.read_bytes()).hexdigest(),
                           thought='Wait for another word.', action=dict(type='wait', duration_ms=4000))
                rt = Mock(spec=teach.FirecrackerAndroidRuntime)
                rt.config = Namespace(state_dir=root)
                rt.initialize_task.return_value = {'instruction': 'Transcribe the video'}
                rt.observe.side_effect = [vlc, vlc, dict(vlc, foreground_package='new') if end == 'switch' else vlc]
                rt.execute.return_value = {'done': False, 'reward': {'total': 0}}
                lines = ['look', 'look', 'quit' if end == 'quit' else json.dumps(cmd)]
                args = Namespace(task='MarkorTranscribeVideo', seed=7, env_file=root, rootfs=None,
                                 out=root, commands=Path('-'), require_capture=True, resume=False)
                with patch.object(teach, 'runtime_from_settings', return_value=rt), patch.object(teach, 'Settings'), \
                     patch.object(teach, 'default_instruction', return_value='goal'), patch.object(teach.signal, 'signal'), \
                     patch.object(teach.sys, 'stdin', io.StringIO('\n'.join(lines))), patch.object(teach, 'emit'):
                    self.assertEqual(teach.main(args), 1)
                self.assertEqual(rt.pause.call_count, 2)
                self.assertEqual(rt.resume.call_count, 1 if end == 'quit' else 2)
                self.assertEqual(rt.execute.call_count, int(end == 'wait'))
                rt.destroy.assert_called_once()

    def test_quit_and_parent_eof_destroy_vm_without_screenshot(self):
        from scripts import teach_android_world as teach
        for command in ("quit\n", ""):
            runtime = Mock(spec=teach.FirecrackerAndroidRuntime)
            runtime.initialize_task.return_value = {"instruction": "test"}
            with tempfile.TemporaryDirectory() as tmp, patch.object(teach, "runtime_from_settings", return_value=runtime), \
                    patch.object(teach, "default_instruction", return_value="test"), patch.object(teach, "Settings"), \
                    patch.object(teach.signal, "signal"), patch.object(teach.sys, "stdin", io.StringIO(command)), \
                    patch.object(teach, "emit"):
                args = Namespace(env_file=Path(tmp), rootfs=None, task="T", seed=974, out=Path(tmp),
                                 commands=Path("-"), resume=False)
                runtime.config = Namespace(state_dir=Path(tmp))
                self.assertEqual(teach.main(args), 1)
            runtime.observe.assert_not_called()
            runtime.destroy.assert_called_once_with(runtime.create.call_args.args[0])

    def test_transient_capture_does_not_emit_extra_reply(self):
        from scripts import teach_android_world as teach
        runtime = Mock()
        error = teach.RuntimeOperationError("screen down")
        runtime.observe.side_effect = [error, {"image_uri": "ok"}, error, error, error]
        with patch.object(teach.time, "sleep"), patch.object(teach, "emit") as emit:
            self.assertEqual(teach.observe(runtime, "vm"), {"image_uri": "ok"})
            emit.assert_not_called()
            self.assertIsNone(teach.observe(runtime, "vm", attempts=2))
            self.assertIsNone(teach.observe(runtime, "vm", attempts=1, optional=True))
            emit.assert_called_once_with(event="observe_failed", attempt=2, error="screen down")

    def test_boundary_probe_requires_termination_or_marks_slip(self):
        from scripts import teacher_bench as bench
        swipe = {"type": "swipe", "x1": 500, "x2": 500, "y1": 900, "y2": 100}
        answer = {"type": "terminate", "reason": "done", "answer": "3"}
        for repeat in (False, True):
            with self.subTest(repeat=repeat), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                (out / "first").write_bytes(b"first")
                (out / "last").write_bytes(b"last")
                look = {"event": "look", "frame": str(out / "last")}
                step = {"event": "step", "done": False, "invalid": False}
                events = [{"event": "ready", "instruction": "Count"}, dict(look, frame=str(out / "first")),
                          step, look, step, look]
                actions = [swipe, swipe]
                if repeat:
                    events.extend([{"event": "mistake"}, look])
                    actions.append(swipe)
                events.extend([dict(step, done=True), {"event": "finished", "solved": True}])
                actions.append(answer)
                proc = Mock()
                proc.stdin.write.side_effect = len
                with patch.object(bench.subprocess, "Popen", return_value=proc), patch.object(bench.os, "set_blocking"), \
                     patch.object(bench, "recorder_events", return_value=iter(events)), patch.object(bench.time, "sleep"), \
                     patch.object(bench, "ask", side_effect=[(json.dumps({"action": a}), {}) for a in actions]):
                    result = bench.episode("test", "NotesTodoItemCount", 17, out, 4, out / "log")
                self.assertTrue(result["solved"])
                self.assertEqual(result["mistakes"], int(repeat))
                self.assertEqual(result["steps"], 3)

    def test_bench_recovers_from_silent_and_failed_recorders(self):
        import subprocess
        import sys
        from scripts import teacher_bench as bench
        spawn = subprocess.Popen
        for reply, expected in [('print(\'{"event":"observe_failed","error":"503"}\', flush=True)', 'observe_failed'),
                                ('import time; time.sleep(30)', 'recorder_failed')]:
            def fake(cmd, **kwargs):
                code = ('import sys\nprint(\'{"event":"ready","instruction":"test"}\', flush=True)\n'
                        'assert input() == "look"\n' + reply + '\nassert sys.stdin.read() == ""')
                return spawn([sys.executable, '-c', code], **kwargs)
            with tempfile.TemporaryDirectory() as tmp, patch.object(bench.subprocess, "Popen", side_effect=fake), \
                    patch.object(bench, "EVENT_TIMEOUT", 0.2):
                log = Path(tmp) / "results.jsonl"
                stats = bench.episode("test", "T", 974, Path(tmp), 1, log)
                self.assertEqual(stats["end"], expected)
                self.assertEqual(json.loads(log.read_text())["end"], expected)


if __name__ == "__main__":
    unittest.main()
