import subprocess
import unittest
from unittest.mock import patch

from alvarezgui.node_agent.osworld import _first_window
from alvarezgui.node_agent.osworld_ready import painted, reference_code_painted, wait_for_paint, window_ready


class FirstPaintTest(unittest.TestCase):
    def test_only_eligible_single_app_setup_is_gated(self):
        launch = {'type': 'launch', 'parameters': {'command': ['gimp', '/tmp/image.png']}}
        self.assertEqual(_first_window('gimp', [launch]), ('gimp.Gimp', True))
        self.assertIsNone(_first_window('gimp', []))
        self.assertIsNone(_first_window('gimp', [{'type': 'download'}]))
        self.assertIsNone(_first_window('multi_apps', [launch]))
        self.assertIsNone(_first_window('libreoffice_calc', [{'type': 'open'}, {'type': 'execute'}]))
        impress = {'type': 'launch', 'parameters': {'command': ['libreoffice', '--impress']}}
        self.assertEqual(_first_window('libreoffice_impress', [impress]), ('libreoffice.libreoffice-impress', False))
        self.assertIsNone(_first_window('libreoffice_impress', [impress, {'type': 'execute'}]))
        code = {'type': 'launch', 'parameters': {'command': ['code']}}
        self.assertEqual(_first_window('vs_code', [code, {'type': 'activate_window'}]), ('code.Code', False))

    def test_ignore_splash_and_empty_frame_but_accept_import_dialog(self):
        empty = '0x01 0 gimp.Gimp host GNU Image Manipulation Program'
        self.assertFalse(window_ready('0x01 0 gimp.Gimp host GIMP Startup', 'gimp.Gimp', False))
        self.assertTrue(window_ready(empty, 'gimp.Gimp', False))
        self.assertFalse(window_ready(empty, 'gimp.Gimp', True))
        self.assertTrue(window_ready(empty + '\n0x02 0 gimp.Gimp host Convert to RGB Working Space?',
                                     'gimp.Gimp', True))
        self.assertFalse(window_ready('0x01 0 code.Code host Visual Studio Code', 'code.Code', False))
        self.assertFalse(window_ready('0x01 0 other.App host code.Code', 'code.Code', False))

    def test_wait_requires_stable_paint_and_settings_content(self):
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            self.skipTest('guest probe needs Pillow')
        blank = Image.new('L', (480, 270), 128)
        toolbar = blank.copy()
        for x in range(40, 140, 4):
            ImageDraw.Draw(toolbar).line((x, 35, x, 56), fill=0)
        body = toolbar.copy()
        for x in range(200, 330, 4):
            ImageDraw.Draw(body).line((x, 100, x, 200), fill=255)
        self.assertFalse(painted(blank))
        self.assertTrue(painted(toolbar))
        self.assertFalse(painted(toolbar, settings=True))
        self.assertTrue(painted(body, settings=True))
        # Under contention the upper half can remain unchanged for several samples.
        partial = body.copy()
        ImageDraw.Draw(partial).rectangle((150, 120, 440, 240), fill=128)
        self.assertTrue(painted(partial, settings=True))
        self.assertFalse(reference_code_painted(partial, settings=True))
        self.assertTrue(reference_code_painted(body, settings=True))
        self.assertTrue(reference_code_painted(toolbar, settings=False))
        listing = '0xff 0 code.Code host Settings - Visual Studio Code'
        with patch('subprocess.check_output', side_effect=[subprocess.CalledProcessError(1, 'wmctrl')] + [listing]*9), \
                patch('PIL.ImageGrab.grab', side_effect=[toolbar]*4 + [body, body, body, body, body]) as grab, \
                patch('time.sleep'):
            self.assertTrue(wait_for_paint('code.Code', False))
            self.assertEqual(grab.call_count, 8)
            self.assertFalse(wait_for_paint('code.Code', False, timeout=0))
