import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from alvarezgui.action import scale_action_to_screen, validate_action
from alvarezgui.node_agent import osworld_tasks as ow
from alvarezgui.node_agent.osworld import _guest_commands

try:
    from PIL import Image
except ImportError:
    Image = None


@unittest.skipUnless(Image, 'trajectory comparison requires Pillow')
class TrajectoryTest(unittest.TestCase):
    def setUp(self):
        from scripts import check_osworld_trajectories as replay
        self.replay = replay

    def test_fixed_traces_have_a_single_verified_non_drive_target(self):
        catalog = ow._task_sets()['osworld-eval-verified']['tasks']
        for key, actions in self.replay.TRACES.items():
            with self.subTest(task=key):
                entry, = [t['app_image'][8:] for t in catalog if t['app_image'].split('/')[1].startswith(key)]
                self.assertIn(entry, ow.no_drive_tasks())
                self.assertTrue(0 < len(actions) <= 15)
                for index, action in enumerate(actions):
                    normalized = validate_action(action, 'desktop')
                    if action['type'] == 'terminate':
                        self.assertEqual(index, len(actions) - 1)
                    else:
                        self.assertTrue(_guest_commands(scale_action_to_screen(normalized, 1920, 1080)))

    def test_skip_incomplete_rows_and_refuse_different_actions(self):
        a = dict(stage='complete', actions=[{'type': 'enter'}], frames=['a'], score=0.5, arm='upstream')
        b = dict(a, score=1, arm='reference')
        self.assertIsNone(self.replay.differences(None, '', a, dict(b, stage='grade')))
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            self.replay.differences(None, '', a, dict(b, actions=[]))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for row, color in ((a, 0), (b, 16)):
                (root / row['arm']).mkdir()
                Image.new('L', (480, 270), color).save(root / row['arm'] / '0.png')
            self.assertEqual(self.replay.differences(root, '', a, b), dict(score_delta=0.5, changed_pct=[100]))

    def test_report_never_turns_failed_grading_into_a_zero_or_a_match(self):
        row = dict(key='test', runs={
            'upstream': dict(stage='complete', score=0, volumes_removed=1),
            'reference': dict(stage='complete', score=1, volumes_removed=1),
            'fast': dict(stage='grade', volumes_removed=1),
        }, comparisons={'fast': None, 'reference': dict(score_delta=1, changed_pct=[0.5, 2, 6])})
        result = self.replay.summarize([row])
        self.assertEqual(result['arms']['fast']['scores'], [None])
        self.assertEqual(result['vs_upstream']['fast']['comparable'], 0)
        self.assertEqual(result['vs_upstream']['fast']['incomplete'], ['test'])
        self.assertEqual(result['vs_upstream']['reference']['score_mismatch'], ['test'])
        self.assertEqual(result['vs_upstream']['reference']['action_frames_over_5pct'], 1)

    def test_content_fingerprint_separates_metadata_from_main_document(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'test.docx'
            self.assertEqual(self.replay.document_parts(p), {})
            with zipfile.ZipFile(p, 'w') as archive:
                archive.writestr('word/document.xml', 'body')
                archive.writestr('docProps/core.xml', 'timestamp')
            self.assertEqual(self.replay.document_parts(p), {'word/document.xml': self.replay.sha(b'body')})

    def test_asset_manifest_rejects_changed_cached_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            from alvarezgui.node_agent.osworld import OsworldConfig
            root = Path(tmp)
            url = 'https://huggingface.co/datasets/xlangai/ubuntu_osworld_file_cache/example'
            task = {'config': [], 'evaluator': {'expected': {'type': 'cloud_file', 'path': url, 'dest': 'gold'}}}
            ident = self.replay.sha(url.encode())
            (root / 'manifest.json').write_text(json.dumps({ident: self.replay.sha(b'original')}))
            (root / ident).write_bytes(b'changed')
            cfg = OsworldConfig(binary='docker', state_dir=root, tasks_dir=root)
            with self.assertRaisesRegex(ValueError, 'changed fixture'):
                self.replay.prepare_assets(cfg, [task], root)
