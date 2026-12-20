import socket
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from alvarezgui.node_agent.osworld import OsworldConfig
from alvarezgui.node_agent.osworld_template import launch
from scripts import bench_osworld as bench


class OsworldBenchmarkTest(unittest.TestCase):
    def setUp(self):
        self.config = OsworldConfig(binary='docker', state_dir=Path('var'), tasks_dir=Path('tasks'),
                                    image='test', template_dir=Path('template'))

    def test_host_stats_use_deltas_and_separate_cpu_wait(self):
        a = dict(t=5, total=100, idle=20, iowait=10, compact_stall=100, io_some_us=40, memory_some_us=90)
        b = dict(t=7, total=300, idle=120, iowait=20, compact_stall=103, io_some_us=200040, memory_some_us=100090)
        metrics = bench.interval(a, b)
        self.assertEqual(metrics['host_busy_pct'], 45)
        self.assertEqual(metrics['host_iowait_pct'], 5)
        self.assertEqual(metrics['host_compact_stall'], 3)
        self.assertEqual(metrics['host_io_psi_pct'], 10)
        self.assertEqual(metrics['host_memory_psi_pct'], 5)

    @patch.object(bench, 'host', return_value={'available_mib': 100000})
    def test_preflight_rejects_overlapping_listener_and_low_memory(self, host):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            sock.listen()
            with self.assertRaises(OSError):
                bench.preflight(sock.getsockname()[1] - 2, 1, '4g')
        with self.assertRaisesRegex(RuntimeError, 'headroom'):
            bench.preflight(29700, 16, '4096M')

    @patch.object(bench, 'host', return_value={'available_mib': 32768 + 2 * (4096 + 512)})
    def test_tmpfs_preflight_counts_the_full_limit_per_clone(self, host):
        with patch.object(bench.socket, 'socket') as sock:
            bench.preflight(29700, 2, '4g')
            sock.reset_mock()
            with self.assertRaisesRegex(RuntimeError, 'headroom'):
                bench.preflight(29700, 2, '4g', tmpfs_overlay=True)
            sock.assert_not_called()
            host.return_value['available_mib'] += 2 * bench.OVERLAY_TMPFS_MIB
            bench.preflight(29700, 2, '4g', tmpfs_overlay=True)

    def test_tmpfs_overlay_is_private_bounded_and_never_changes_builder(self):
        kwargs = dict(cpus=4, memory='4g', control=Path('qmp'))
        default = launch(Path('template'), 'test', **kwargs)
        self.assertNotIn('--tmpfs', default)
        args = launch(Path('template'), 'test', tmpfs_overlay=True, **kwargs)
        self.assertEqual(args[args.index('--tmpfs') + 1], '/volatile:rw,nosuid,nodev,noexec,size=1024m,mode=0700')
        self.assertIn(f"{Path('template').resolve()}:/template:ro", args)
        script = args[args.index('-ec') + 1]
        self.assertIn('-b /template/disk.qcow2 /volatile/boot.qcow2', script)
        self.assertIn('cp /template/uefi.rom /volatile/uefi.rom', script)
        self.assertIn('file=/volatile/boot.qcow2,format=qcow2,if=ide', args)
        self.assertIn('file=/volatile/uefi.rom,format=raw,if=pflash', args)
        kwargs['control'] = None
        self.assertEqual(launch(Path('template'), 'test', tmpfs_overlay=True, **kwargs),
                         launch(Path('template'), 'test', **kwargs))

    def test_tmpfs_sampling_rejects_wrong_mount_capacity_or_nearly_full_layer(self):
        import tempfile
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp)
            (proc / 'root/volatile').mkdir(parents=True)
            (proc / 'root/volatile/boot.qcow2').touch()
            (proc / 'mountinfo').write_text('1 2 0:3 / /volatile rw - ext4 /dev/sdc rw\n')
            with self.assertRaisesRegex(RuntimeError, 'missing'):
                bench.overlay_stats(proc, True)
            (proc / 'mountinfo').write_text('1 2 0:3 / /volatile rw - tmpfs tmpfs rw\n')
            fs = SimpleNamespace(f_blocks=2048, f_frsize=bench.MIB, f_bavail=800)
            with patch.object(bench.os, 'statvfs', return_value=fs):
                with self.assertRaisesRegex(RuntimeError, 'capacity'):
                    bench.overlay_stats(proc, True)
                fs.f_blocks = 1024
                self.assertEqual(bench.overlay_stats(proc, True), {'overlay_free_mib': 800, 'cow_mib': 0})
                fs.f_bavail = 90
                with self.assertRaisesRegex(RuntimeError, '10%'):
                    bench.overlay_stats(proc, True)

    def test_editor_rejects_stale_observation_even_when_saved_file_is_correct(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest('editor benchmark requires Pillow')
        import tempfile

        runtime = Mock()
        runtime._guest_file.return_value = b'Replacement line 2\n'
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'unchanged.png'
            Image.new('RGB', (1920, 1080), 'white').save(path)
            with self.assertRaisesRegex(RuntimeError, 'repaint'):
                bench.check_editor(runtime, 'test', [path] * 6)
        runtime._guest_file.return_value = b'wrong file\n'
        with self.assertRaisesRegex(RuntimeError, 'save mismatch'):
            bench.check_editor(runtime, 'test', [])

    def test_scroll_checks_first_frames_and_both_edit_positions(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest('scroll benchmark requires Pillow')
        import tempfile

        runtime = Mock()
        lines = list(bench.SCROLL_LINES)
        lines[23] += ' first'
        lines[45] += ' second'
        runtime._guest_file.return_value = ('\n'.join(lines) + '\n').encode()
        with tempfile.TemporaryDirectory() as tmp:
            top, down = Path(tmp) / 'top.png', Path(tmp) / 'down.png'
            Image.new('L', (700, 450), 'white').save(top)
            Image.new('L', (700, 450), 'black').save(down)
            frames = [top, top, top, down, down, down, top]
            result = bench.check_scroll(runtime, 'sid', frames)
            self.assertEqual(result['edited_rows'], [23, 45])
            for i, stale in ((3, top), (4, top), (6, down)):
                with self.subTest(i=i), self.assertRaisesRegex(RuntimeError, 'repaint mismatch'):
                    bench.check_scroll(runtime, 'sid', frames[:i] + [stale] + frames[i+1:])
            for bad in (b'', runtime._guest_file.return_value.replace(b' second', b''),
                        runtime._guest_file.return_value.replace(b' first', b' second')):
                runtime._guest_file.return_value = bad
                with self.assertRaisesRegex(RuntimeError, 'edit mismatch'):
                    bench.check_scroll(runtime, 'sid', frames)

    def test_scroll_rejects_mixed_workload_or_wrong_steps(self):
        for options in (['--scroll', '--editor'], ['--scroll', '--steps', '6'], ['--sample-agents']):
            with patch('sys.argv', ['bench', '--report', 'unused', *options]), patch('sys.stderr'):
                with self.assertRaises(SystemExit) as error:
                    bench.main()
                self.assertEqual(error.exception.code, 2)

    def test_larger_batches_repeat_only_the_pinned_mixed_tasks(self):
        self.assertEqual(bench.fixture_prefixes(8, False), list(bench.MIXED[:8]))
        self.assertEqual(bench.fixture_prefixes(24, False), list(bench.MIXED + bench.MIXED[:8]))
        self.assertEqual(bench.fixture_prefixes(32, False), list(bench.MIXED) * 2)
        self.assertEqual(bench.fixture_prefixes(6, True), list(bench.OFFICE) * 2)

    def test_agent_sample_requires_exactly_one_process(self):
        runtime = Mock()
        runtime._command.return_value = '[{"pid": 42, "rss_kib": 12345, "fds": 8}]'
        self.assertEqual(bench.agent_sample(runtime, 'sid')['pid'], 42)
        script = runtime._command.call_args.args[1][2]
        compile(script, '<guest probe>', 'exec')
        for output in ('[]', '[{}, {}]'):
            runtime._command.return_value = output
            with self.assertRaisesRegex(RuntimeError, 'expected one'):
                bench.agent_sample(runtime, 'sid')

    def test_canary_checks_port_slot_not_creation_order(self):
        config = replace(self.config, desktop_agent=True, desktop_agent_slots=1)
        runtime = bench.TimedRuntime(config, True)
        runtime._port_for = {'a': config.port_base + 3, 'b': config.port_base}
        runtime._desktops = {'b': Mock()}
        self.assertEqual(bench.check_agent_slots(runtime, ['a', 'b'], 'startup'), [False, True])
        for actual in ({}, {'a': Mock()}, {'a': Mock(), 'b': Mock()}):
            runtime._desktops = actual
            with self.assertRaisesRegex(RuntimeError, 'agent capture fallback'):
                bench.check_agent_slots(runtime, ['a', 'b'], 'capture')

    def test_volume_check_only_considers_this_batch(self):
        runtime = Mock()
        runtime._docker.return_value.stdout = b'other\nleftover\n'
        bench.check_volumes_removed(runtime, {'gone'})
        with self.assertRaisesRegex(RuntimeError, '1 leftover benchmark volumes'):
            bench.check_volumes_removed(runtime, {'gone', 'leftover'})
        runtime._docker.assert_called_with('volume', 'ls', '-q')

    def test_signal_defers_exit_until_checkpoint_and_restores_handlers(self):
        import signal

        for sig in (signal.SIGINT, signal.SIGTERM):
            previous = signal.getsignal(sig)
            with self.assertRaises(SystemExit) as exit_code:
                with bench.graceful_stop() as check_stop:
                    check_stop()
                    signal.getsignal(sig)(sig, None)
                    self.assertNotEqual(signal.getsignal(sig), previous)
                    check_stop()
                    self.fail('stop request ignored')
            self.assertEqual(exit_code.exception.code, 128 + sig)
            self.assertIs(signal.getsignal(sig), previous)

    def test_boot_batch_size_requires_a_positive_value(self):
        with self.assertRaisesRegex(ValueError, 'boot batch size'):
            bench.batch(self.config, 2, 1, False, boot_batch_size=0)
        for size in ('0', '33'):
            with patch('sys.argv', ['bench', '--report', 'unused', '--boot-batch-size', size]), patch('sys.stderr'):
                with self.assertRaises(SystemExit) as error:
                    bench.main()
                self.assertEqual(error.exception.code, 2)

    @patch.object(bench.tempfile, 'TemporaryDirectory')
    @patch.object(bench, 'preflight')
    @patch.object(bench, 'TimedRuntime')
    def test_boot_waves_wait_for_the_whole_wave_and_clean_up_after_fallback(self, constructor, preflight, temp):
        import threading

        temp.return_value.__enter__.return_value = 'unused'
        runtime = constructor.return_value
        runtime.restored = set()
        runtime._sandboxes = {}
        runtime.times = {}
        runtime._docker.return_value.stdout = b''
        barrier = threading.Barrier(2, timeout=3)
        finished = set()

        def create(sid):
            i = int(sid.rsplit('-', 1)[1])
            runtime._sandboxes[sid] = Mock()
            if i < 2:
                barrier.wait()
            else:
                self.assertEqual(finished, {0, 1})
                self.assertLess(i, 4)
                return  # cold fallback in wave two: do not create the last slot
            runtime.times[sid].update(qmp_running=1, docker_done=0)
            runtime.restored.add(sid)
            finished.add(i)

        runtime.create.side_effect = create
        with self.assertRaisesRegex(RuntimeError, 'cold fallback'):
            bench.batch(self.config, 5, 1, False, boot_batch_size=2)
        self.assertEqual(runtime.create.call_count, 4)
        self.assertEqual({c.args[0] for c in runtime.destroy.call_args_list}, set(runtime._sandboxes))
        runtime.initialize_task.assert_not_called()

    def test_agent_slot_cli_rejects_missing_agent_or_invalid_count(self):
        for options in (['--desktop-agent-slots', '1'], ['--desktop-agent', '--desktop-agent-slots', '0']):
            with patch('sys.argv', ['bench', '--report', 'unused', *options]), patch('sys.stderr'):
                with self.assertRaises(SystemExit) as error:
                    bench.main()
                self.assertEqual(error.exception.code, 2)

    def test_legacy_kernel_needs_explicit_launcher_evidence(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp)
            (proc / 'status').write_text('Name:\tqemu-system-x86\n')
            self.assertEqual(bench.thp_status(proc), (None, 'unavailable'))
            marker = proc / 'root/run/ow-thp-disabled'
            marker.parent.mkdir(parents=True)
            marker.write_text('0\n')
            self.assertEqual(bench.thp_status(proc), (None, 'unavailable'))
            marker.write_text('1\n')
            self.assertEqual(bench.thp_status(proc), (0, 'launcher_prctl'))
            for value in (0, 1):
                (proc / 'status').write_text(f'THP_enabled:\t{value}\n')
                self.assertEqual(bench.thp_status(proc), (value, 'proc_status'))

    def test_qmp_stop_and_cont_require_confirmed_state(self):
        from alvarezgui.node_agent import osworld_template as tpl
        from alvarezgui.node_agent.runtime import RuntimeOperationError

        for paused, op, status in ((True, 'stop', 'paused'), (False, 'cont', 'running')):
            for reply in ({'status': status, 'running': not paused}, {'status': status, 'running': paused},
                          {'status': 'io-error', 'running': False}, {}, TimeoutError('lost status')):
                with self.subTest(op=op, reply=reply), patch.object(tpl, '_qmp') as channel:
                    command = channel.return_value.__enter__.return_value
                    command.side_effect = [{}, reply]
                    if reply == {'status': status, 'running': not paused}:
                        tpl.set_paused(Path('control'), paused, 2)
                    else:
                        with self.assertRaisesRegex(RuntimeOperationError, 'QMP ' + op):
                            tpl.set_paused(Path('control'), paused, 2)
                    self.assertEqual([c.args for c in command.call_args_list], [(op,), ('query-status',)])

    def test_qmp_skips_async_events_and_never_replays_on_disconnect(self):
        import io
        from alvarezgui.node_agent import osworld_template as tpl
        from alvarezgui.node_agent.runtime import RuntimeOperationError

        with patch.object(tpl.socket, 'socket') as factory:
            sock = factory.return_value.__enter__.return_value
            sock.makefile.return_value = io.BytesIO(
                b'{"QMP": {}}\r\n{"return": {}}\r\n{"event": "STOP"}\r\n{"return": {}}\r\n')
            with self.assertRaisesRegex(RuntimeOperationError, 'disconnected during query-status'):
                tpl.set_paused(Path('control'), True, 2)
            self.assertEqual(sock.sendall.call_count, 3)
            self.assertEqual(sum(b'"stop"' in c.args[0] for c in sock.sendall.call_args_list), 1)

    def test_no_thp_only_wraps_the_template_clone(self):
        kwargs = dict(cpus=4, memory='4g', control=Path('qmp'))
        args = launch(Path('template'), 'test', **kwargs)
        self.assertFalse(bench.TimedRuntime(self.config, False).config.disable_thp)
        self.assertTrue(bench.TimedRuntime(self.config, True).config.disable_thp)
        wrapped = launch(Path('template'), 'test', disable_thp=True, **kwargs)
        i = args.index('--entrypoint')
        self.assertEqual(wrapped[:i], args[:i])
        self.assertEqual(wrapped[i + 1:i + 3], ['/usr/bin/perl', 'test'])
        wrapper = wrapped[i + 4]
        self.assertLess(wrapper.index('syscall(157,41,'), wrapper.index('syscall(157,42,'))
        self.assertLess(wrapper.index('syscall(157,42,'), wrapper.index('/run/ow-thp-disabled'))
        self.assertLess(wrapper.index('/run/ow-thp-disabled'), wrapper.index('exec @ARGV'))
        self.assertEqual(wrapped[i + 5:], ['/bin/sh', *args[i + 3:]])
        builder = launch(Path('template'), 'test', disable_thp=True, control=None, cpus=4, memory='4g')
        self.assertNotIn('/usr/bin/perl', builder)

    @patch.object(bench.tempfile, 'TemporaryDirectory')
    @patch.object(bench, 'preflight')
    @patch.object(bench, 'TimedRuntime')
    def test_qmp_benchmark_rejects_missing_control_before_setup(self, constructor, preflight, temp):
        temp.return_value.__enter__.return_value = 'unused'
        runtime = constructor.return_value
        runtime.restored = set()
        runtime._qmp_controls = {}
        runtime.times = {}

        def create(sid):
            runtime.restored.add(sid)
            runtime.times[sid].update(qmp_running=1, docker_done=0)

        runtime.create.side_effect = create
        runtime._docker.return_value.stdout = b''
        with self.assertRaisesRegex(RuntimeError, 'missing QMP control'):
            bench.batch(replace(self.config, qmp_pause=True), 1, 1, False)
        runtime.destroy.assert_called_once()
        runtime.initialize_task.assert_not_called()

    @patch.object(bench.tempfile, 'TemporaryDirectory')
    @patch.object(bench, 'preflight')
    @patch.object(bench, 'TimedRuntime')
    def test_agent_fallback_rejects_sample_and_destroys_clone(self, constructor, preflight, temp):
        temp.return_value.__enter__.return_value = 'unused'
        runtime = constructor.return_value
        runtime.restored = set()
        runtime._desktops = {}
        runtime.config = replace(self.config, desktop_agent=True)
        runtime._port_for = {}
        runtime.times = {}
        def create(sid):
            runtime.restored.add(sid)
            runtime._port_for[sid] = self.config.port_base
            runtime.times[sid].update(qmp_running=1, docker_done=0)
        runtime.create.side_effect = create
        runtime._docker.return_value.stdout = b''
        with self.assertRaisesRegex(RuntimeError, 'agent startup fallback'):
            bench.batch(replace(self.config, desktop_agent=True), 1, 1, False)
        runtime.destroy.assert_called_once()
        runtime.initialize_task.assert_not_called()

    @patch.object(bench.tempfile, 'TemporaryDirectory')
    @patch.object(bench, 'preflight')
    @patch.object(bench, 'TimedRuntime')
    def test_cold_fallback_does_not_publish_timings_and_cleans_all_slots(self, constructor, preflight, temp):
        temp.return_value.__enter__.return_value = 'unused'
        runtime = constructor.return_value
        runtime.restored = set()
        runtime._sandboxes = {}
        runtime.create.side_effect = lambda sid: runtime._sandboxes.update({sid: Mock()})
        runtime._docker.return_value.stdout = b''
        with self.assertRaisesRegex(RuntimeError, 'cold fallback'):
            bench.batch(self.config, 2, 1, False)
        self.assertEqual(runtime.destroy.call_count, 2)
        self.assertEqual({c.args[0] for c in runtime.destroy.call_args_list}, set(runtime._sandboxes))
        runtime.initialize_task.assert_not_called()
