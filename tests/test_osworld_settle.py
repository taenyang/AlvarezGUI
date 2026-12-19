import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from alvarezgui.node_agent import osworld_desktop as desktop
from alvarezgui.node_agent.osworld import OsworldConfig, OsworldRuntime
from alvarezgui.node_agent.runtime import RuntimeOperationError


class DesktopSettleTest(unittest.TestCase):
    def run_action(self, samples, action=None):
        # No real clock or display. Represent a sample by (size, pixels).
        clock = Mock()
        self.elapsed = 0

        def advance(seconds):
            self.elapsed += seconds

        clock.monotonic.side_effect = lambda: self.elapsed
        clock.sleep.side_effect = advance
        gui = Mock()
        with patch.object(desktop, 'time', clock), patch.object(desktop, '_sample', side_effect=samples):
            result = desktop.perform_and_settle(gui, action or {'type': 'text', 'text': 'once'})
        self.assertEqual(len(gui.mock_calls), 1)
        return result

    def test_repaint_must_stabilize_before_early_return(self):
        self.assertEqual(self.run_action(['0a', '0b', '0c', '0c', '0d', '0d', '0d']), b'stable')
        self.assertGreaterEqual(self.elapsed, .19)
        self.assertLess(self.elapsed, .3)

    def test_unchanged_or_transient_frame_cannot_finish_early(self):
        for frames in (['0a'] * 20, ['0a', '0b'] + ['0a'] * 20):
            self.assertEqual(self.run_action(frames), b'unchanged')
            self.assertGreaterEqual(self.elapsed, .3)
        self.assertEqual(self.run_action(['0a'] * 7 + ['0b'] * 4), b'stable')
        self.assertGreaterEqual(self.elapsed, .28)

    def test_animation_has_bounded_wait(self):
        self.assertEqual(self.run_action(['0a', '0b'] * 12), b'limit')
        self.assertTrue(.5 <= self.elapsed < .54)

    def test_capture_failure_and_resize_fall_back_without_replay(self):
        for samples in ([OSError()], ['0a', OSError()], ['0a', '1b']):
            self.assertEqual(self.run_action(samples), b'fixed')

    def test_async_actions_keep_fixed_wait_without_sampling(self):
        for action in ({'type': 'hotkey', 'keys': ['ctrl', 's']}, {'type': 'enter'},
                       {'type': 'double_click', 'x': 10, 'y': 10}):
            with patch.object(desktop, '_sample') as sample:
                self.assertEqual(desktop.perform_and_settle(Mock(), action), b'fixed')
                sample.assert_not_called()

    def test_perform_error_propagates(self):
        gui = Mock()
        gui.write.side_effect = RuntimeError('input failed')
        with patch.object(desktop, '_sample'), self.assertRaisesRegex(RuntimeError, 'input failed'):
            desktop.perform_and_settle(gui, {'type': 'text', 'text': 'once'})
        gui.write.assert_called_once_with('once')

    def runtime(self, **options):
        return OsworldRuntime(OsworldConfig(binary='docker', state_dir=Path('var'), tasks_dir=Path('tasks'),
                                            capacity=8, **options))

    def test_canary_slot_is_stable_across_resize_and_disabled_by_default(self):
        r = self.runtime(desktop_agent=True, desktop_agent_slots=1)
        for capacity in (8, 1, 16):
            r.set_capacity(capacity)
            self.assertEqual([p for p in r._free_ports if r._desktop_slot(p)], [r.config.port_base])
        self.assertFalse(self.runtime(desktop_agent_slots=1)._desktop_slot(r.config.port_base))
        self.assertTrue(self.runtime(desktop_agent=True)._desktop_slot(r.config.port_base + 21))

    def test_host_waits_only_for_fixed_or_legacy_ack(self):
        r = self.runtime(desktop_agent=True, adaptive_settle=True)
        client = r._desktops['s'] = Mock()
        action = {'type': 'text', 'text': 'once'}
        with patch('alvarezgui.node_agent.osworld.time.sleep') as sleep:
            for result in (b'stable', b'unchanged', b'limit'):
                client.request.return_value = result
                self.assertEqual(r._desktop_action('s', action), result)
                client.request.assert_called_with('/action/settle', r.config.api_timeout, action)
            sleep.assert_not_called()
            client.request.return_value = b'fixed'
            r._desktop_action('s', action)
            sleep.assert_called_once_with(.3)
            for outcome in (b'done', b'', RuntimeOperationError('timeout')):
                client.request.reset_mock()
                client.request.side_effect = [outcome]
                with self.assertRaises(RuntimeOperationError):
                    r._desktop_action('s', action)
                client.request.assert_called_once()
            sleep.assert_called_once_with(.3)
