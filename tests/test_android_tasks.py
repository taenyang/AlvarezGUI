import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from alvarezgui.node_agent.android import parse_screen, AndroidRuntime
from alvarezgui.node_agent.runtime import RuntimeOperationError, Sandbox, SandboxState
from alvarezgui.action import normalize_point, scale_action_to_screen
from alvarezgui.node_agent.android import _png_dimensions
from alvarezgui.node_agent.android_tasks import (
    UnsupportedAndroidTask,
    resolve_android_task,
)


class AndroidTaskTest(unittest.TestCase):
    def test_only_explicit_settings_smoke_is_available(self) -> None:
        task = resolve_android_task("android_launch_smoke", "builtin:settings")
        self.assertTrue(task.succeeded("com.android.settings"))
        self.assertFalse(task.succeeded("com.android.launcher3"))

    def test_drawer_variant_opens_app_list_with_same_oracle(self) -> None:
        task = resolve_android_task("android_launch_smoke_drawer", "android-settings-v1")
        self.assertTrue(task.open_app_drawer)
        self.assertTrue(task.succeeded("com.android.settings"))
        self.assertFalse(resolve_android_task("android_launch_smoke", "android-settings-v1").open_app_drawer)

    def test_shopping_fixture_requires_order_complete(self) -> None:
        task = resolve_android_task("shopping", "android-shop-v1")
        self.assertFalse(task.succeeded("org.chromium.webview_shell", {"Buy test item"}))
        self.assertTrue(task.succeeded("org.chromium.webview_shell", {"Order complete"}))

    def test_png_dimensions_are_read_from_the_screenshot_header(self) -> None:
        png = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\x0dIHDR" + (1080).to_bytes(4, "big") + (1920).to_bytes(4, "big")
        self.assertEqual(_png_dimensions(png), (1080, 1920))

    def test_normalized_coordinates_map_to_any_screen(self) -> None:
        self.assertEqual(
            scale_action_to_screen({"type": "tap", "x": 500, "y": 500}, 1080, 2400),
            {"type": "tap", "x": 540, "y": 1200},
        )
        self.assertEqual(
            scale_action_to_screen(
                {"type": "swipe", "x1": 0, "y1": 250, "x2": 999, "y2": 750, "duration_ms": 5}, 720, 1280),
            {"type": "swipe", "x1": 0, "y1": 320, "x2": 719, "y2": 960, "duration_ms": 5},
        )
        self.assertEqual(normalize_point(540, 1200, 1080, 2400), (500, 500))

    def test_coordinates_outside_the_normalized_range_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "outside"):
            scale_action_to_screen({"type": "tap", "x": 1000, "y": 100}, 720, 1280)

    def test_task_sets_the_device_display_before_starting(self) -> None:
        self.assertEqual(parse_screen("1080x2400@420"), (1080, 2400, 420))
        with self.assertRaises(ValueError):
            parse_screen("1080x2400")
        runtime = AndroidRuntime(SimpleNamespace(api_timeout=1, android_world_screen="1080x2400@420"))
        runtime._sandboxes["test"] = Sandbox("test", SandboxState.READY, datetime.now(timezone.utc))
        runtime._adb = Mock(return_value=b"")
        frames = iter([(720, 1280), (1080, 2400)])  # screencap lags `wm size` by a frame or so

        def observe(sandbox_id):
            runtime._screen_sizes[sandbox_id] = next(frames)
            return {"screen_width": runtime._screen_sizes[sandbox_id][0]}

        runtime.observe = Mock(side_effect=observe)
        with patch("alvarezgui.node_agent.android.time.sleep"):
            runtime._set_screen("test", (1080, 2400, 420))
        self.assertEqual(runtime._adb.call_args_list, [
            call("test", "shell", "wm", "size", "1080x2400"),
            call("test", "shell", "wm", "density", "420"),
        ])
        self.assertEqual(runtime.observe.call_count, 2)  # Waited until the screenshot had the new size.
        self.assertEqual(runtime._screen_sizes["test"], (1080, 2400))
        runtime._set_screen = Mock()
        # Fixtures keep their calibrated display; android_world takes the configured one.
        self.assertEqual(resolve_android_task("shopping", "android-shop-v1").screen, (720, 1280, 320))
        runtime._initialize_android_world = Mock(return_value={})
        runtime.initialize_task("test", "android_world", "android_world:MarkorCreateFolder:0", "x")
        self.assertEqual(runtime._initialize_android_world.call_args.args[1].screen, (1080, 2400, 420))

    def test_android_world_task_starts_inside_its_app(self) -> None:
        runtime = AndroidRuntime(SimpleNamespace(network_enabled=True, api_timeout=1))
        runtime._adb = Mock()
        runtime._foreground_package = Mock(return_value="net.gsantner.markor")
        env = Mock()
        for app_names, launches in ((("markor", "vlc"), ["markor"]), ((), [])):
            env.reset.reset_mock()
            with patch.object(AndroidRuntime, "_wait_for_app_content"), \
                 patch("alvarezgui.node_agent.android_world_env.make_env", return_value=env), \
                 patch("alvarezgui.node_agent.android_world_tasks.instantiate",
                       return_value=SimpleNamespace(app_names=app_names, goal="Create a note.")), \
                 patch("android_world.env.adb_utils.launch_app") as launch_app:
                result = runtime._initialize_android_world(
                    "test", resolve_android_task("android_world", "android_world:MarkorCreateNote:0"))
            self.assertEqual([c.args[0] for c in launch_app.call_args_list], launches)
            # The goal actually in effect comes back: some tasks only decide it during initialize_task.
            self.assertTrue(result["instruction"].startswith("Create a note.\n"))
            env.reset.assert_called_once_with(go_home=True)

    def test_android_world_waits_for_app_content_after_launch(self) -> None:
        # The first screenshot used to be the app's splash (35/86 blank), and capable models terminated.
        element = lambda **kw: SimpleNamespace(**{"is_visible": True, "text": None, "content_description": None,
                                                  "is_clickable": False, **kw})
        splash = [element(), element(content_description="logo")]
        loaded = splash + [element(text=f"row {i}") for i in range(4)]
        env = Mock()
        env.controller.get_ui_elements.side_effect = [RuntimeError("dump while drawing"), splash, loaded]
        with patch("alvarezgui.node_agent.android.time.sleep") as sleep:
            AndroidRuntime._wait_for_app_content(env)
        self.assertEqual(env.controller.get_ui_elements.call_count, 3)
        self.assertEqual(sleep.call_args_list[-1], call(1.0))  # one quiet second once content is there
        env.controller.get_ui_elements.side_effect = None
        env.controller.get_ui_elements.return_value = splash
        with patch("alvarezgui.node_agent.android.time.sleep"), \
             patch("alvarezgui.node_agent.android.time.monotonic", side_effect=[0, 1, 2, 99]):
            AndroidRuntime._wait_for_app_content(env, deadline_seconds=10)  # a sparse screen times out quietly

    def test_only_the_bridge_sized_display_uses_the_screen_bridge(self) -> None:
        runtime = AndroidRuntime(SimpleNamespace(network_enabled=True, api_timeout=1))
        runtime._sandboxes["test"] = Sandbox("test", SandboxState.READY, datetime.now(timezone.utc))
        runtime._adb, runtime._screen_bridge_request = Mock(), Mock()
        runtime._screen_sizes["test"] = (1080, 2400)
        runtime.execute("test", {"type": "tap", "x": 500, "y": 500})
        runtime._adb.assert_called_once_with(
            "test", "shell", "input", "swipe", "540", "1200", "540", "1200", "100"
        )
        runtime._screen_bridge_request.assert_not_called()
        runtime._screen_sizes["test"] = (720, 1280)
        runtime.execute("test", {"type": "tap", "x": 500, "y": 500})
        runtime._screen_bridge_request.assert_called_once_with(
            "POST", "/input", {"action": "swipe", "x1": 360, "y1": 640,
                               "x2": 360, "y2": 640, "duration": 100}, sandbox_id="test")

    def test_adb_error_preserves_operation_and_diagnostic_without_text_input(self) -> None:
        runtime = AndroidRuntime(SimpleNamespace(adb_binary="adb", api_timeout=10))
        runtime._adb_target = Mock(return_value="127.0.0.1:5555")
        failed = SimpleNamespace(returncode=1, stdout=b"", stderr=b"ERROR: could not get idle state")
        with patch("alvarezgui.node_agent.android.subprocess.run", return_value=failed):
            with self.assertRaisesRegex(RuntimeOperationError, "shell uiautomator dump.*exit 1.*idle state"):
                runtime._adb("test", "shell", "uiautomator", "dump", "/sdcard/window.xml")
            failed.stderr = b"failed input: private-text"
            with self.assertRaises(RuntimeOperationError) as caught:
                runtime._adb("test", "shell", "input", "text", "private-text")
            self.assertNotIn("private-text", str(caught.exception))
            self.assertIn("text input omitted", str(caught.exception))

    def test_unknown_shopping_fixture_is_rejected(self) -> None:
        with self.assertRaises(UnsupportedAndroidTask):
            resolve_android_task("shopping", "missing-shop")

    def test_fixture_wait_retries_failed_dumps_until_its_deadline(self) -> None:
        runtime = AndroidRuntime(SimpleNamespace(api_timeout=30))
        loaded = b'<hierarchy><node text="Alvarez Test Shop" /></hierarchy>'
        missing = RuntimeOperationError("ADB action failed: shell cat /sdcard/window.xml (exit 1)")
        # A timed-out dump, a dump that wrote no file, a truncated file, then the page.
        runtime._adb = Mock(side_effect=[RuntimeOperationError("ADB action timed out"), b"", missing,
                                         b"", b"<hierarchy><node", b"", loaded])
        with patch("alvarezgui.node_agent.android.time.monotonic", side_effect=[0, 1, 4, 7, 10]), patch(
            "alvarezgui.node_agent.android.time.sleep"
        ):
            runtime._wait_for_ui_text("test", "Alvarez Test Shop")  # 5 s alone would have given up

        runtime._adb = Mock(side_effect=[b"", missing] * 3)
        with patch("alvarezgui.node_agent.android.time.monotonic", side_effect=[0, 1, 7, 13, 16]), patch(
            "alvarezgui.node_agent.android.time.sleep"
        ):
            with self.assertRaisesRegex(RuntimeOperationError, "fixture did not load: Alvarez Test Shop") as raised:
                runtime._wait_for_ui_text("test", "Alvarez Test Shop")
        self.assertIs(raised.exception.__cause__, missing)

    def test_ui_text_collects_visible_text_and_accessibility_descriptions(self) -> None:
        description = "Blue Widget"
        runtime = AndroidRuntime(SimpleNamespace())
        runtime._adb = Mock(side_effect=[b"", (
            '<hierarchy><node text="Alvarez Test Shop">'
            f'<node text="Product" content-desc="{description}" />'
            '<node text="Buy test item" content-desc="Buy test item" />'
            '<node text="" content-desc="Cart" /><node /><node text="" content-desc="" />'
            '</node></hierarchy>'
        ).encode()])
        self.assertEqual(runtime._ui_text("test"), {
            "Alvarez Test Shop", "Product", description, "Buy test item", "Cart",
        })
        runtime._adb.assert_has_calls([
            call("test", "shell", "uiautomator", "dump", "/sdcard/window.xml"),
            call("test", "shell", "cat", "/sdcard/window.xml"),
        ])


if __name__ == "__main__":
    unittest.main()
