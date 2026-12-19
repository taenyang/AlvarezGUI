import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from alvarezgui.node_agent.osworld_template import launch
from scripts import osworld_hotset as hot


class OfficeHotsetTest(unittest.TestCase):
    def test_only_clone_base_file_has_cache_option(self):
        kwargs = dict(cpus=4, memory='4g', disable_thp=True, desktop_agent=True)
        for control in (None, Path('control')):
            default = launch(Path('template'), 'img', control=control, **kwargs)
            actual = launch(Path('template'), 'img', control=control, keep_base_cache=True, **kwargs)
            self.assertNotIn('drop-cache', ' '.join(default))
            expected = list(default)
            if control:
                expected[expected.index('-drive') + 1] += ',backing.backing.file.drop-cache=off'
            self.assertEqual(actual, expected)

    def test_filter_trace_by_file_node_and_setup_boundary(self):
        opens = ['bdrv_open_common bs 0x1 filename "/System.qcow2" flags 0x1 format_name "file"\n',
                 'bdrv_open_common bs 0x2 filename "/System.qcow2" flags 0x1 format_name "qcow2"\n',
                 'bdrv_open_common bs 0x3 filename "/boot.qcow2" flags 0x1 format_name "file"\n']
        boot = ['bdrv_co_preadv_part bs 0x1 offset 0 bytes 4096 flags 0x0\n']
        reads = ['bdrv_co_preadv_part bs 0x2 offset 0 bytes 65536 flags 0x0\n',
                 'bdrv_co_preadv_part bs 0x3 offset 0 bytes 32768 flags 0x0\n',
                 'bdrv_co_preadv_part bs 0x1 offset 8191 bytes 2 flags 0x0\n',
                 'bdrv_co_preadv_part bs 0x1 offset 8192 bytes 1 flags 0x0\n']
        self.assertEqual(hot.base_pages(opens + boot + reads, len(''.join(opens + boot)), 12000), {1, 2})
        with self.assertRaises(ValueError):
            hot.base_pages(opens + reads, 0, 8192)
        with self.assertRaises(ValueError):
            hot.base_pages(reads, 0, 12000)

    def test_ranges_merge_adjacent_pages_and_clip_tail(self):
        self.assertEqual(hot.ranges({0, 1, 3}, 14000), [[0, 8192], [12288, 14000]])

    def test_manifest_rejects_wrong_disk_and_unbounded_reads(self):
        runtime = Mock()
        inputs = {'disk': 'base', 'size': hot.MAX_BYTES + 1}
        runtime._template_inputs.return_value = inputs
        path = Mock()
        for spans in ([], [[0, 0]], [[-1, 1]], [[0, 10], [5, 15]], [[0, 1.5]],
                      [[1, inputs['size'] + 1]], [[0, inputs['size']]]):
            path.read_text.return_value = json.dumps(dict(inputs=inputs, ranges=spans))
            with self.assertRaises(ValueError):
                hot.load_hotset(path, runtime)
        path.read_text.return_value = json.dumps(dict(inputs=inputs, ranges=[[1, 4]]))
        self.assertEqual(hot.load_hotset(path, runtime), [[1, 4]])
        runtime._template_inputs.return_value = {**inputs, 'disk': 'different'}
        with self.assertRaisesRegex(ValueError, 'changed'):
            hot.load_hotset(path, runtime)

    def test_warm_reads_only_ranges_and_rejects_short_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / 'disk'
            base.write_bytes(bytes(4096))
            with patch.object(hot.os, 'pread', wraps=hot.os.pread) as read:
                hot.warm_base(base, [[100, 150], [250, 400]])
                self.assertEqual([c.args[1:] for c in read.call_args_list], [(50, 100), (150, 250)])
            with self.assertRaisesRegex(OSError, 'short'):
                hot.warm_base(base, [[4095, 4100]])
