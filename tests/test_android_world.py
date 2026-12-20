import subprocess
from unittest.mock import patch
import tempfile
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from pathlib import Path

try:
    import android_world  # noqa: F401
except ImportError:  # The worker venv installs it; other environments skip.
    android_world = None


@unittest.skipIf(android_world is None, "android_world is not installed")
class AndroidWorldTest(unittest.TestCase):
    def test_app_image_resolves_only_whitelisted_tasks(self) -> None:
        from alvarezgui.node_agent.android_tasks import UnsupportedAndroidTask, resolve_android_task

        task = resolve_android_task("android_world", "android_world:ExpenseDeleteSingle:7")
        self.assertEqual(task.android_world, ("ExpenseDeleteSingle", 7))
        for bad in ("android_world:NoSuchTask:1", "android_world:ExpenseDeleteSingle:x"):
            with self.assertRaises(UnsupportedAndroidTask):
                resolve_android_task("android_world", bad)

    def test_hard_coded_whitelist_matches_registry_and_sets_split_seeds(self) -> None:
        from alvarezgui.node_agent.android_tasks import TASK_SETS
        from alvarezgui.node_agent.android_world_tasks import SUPPORTED_TASKS, supported_tasks
        from alvarezgui.registry import TrainingConfig

        self.assertEqual(sorted(SUPPORTED_TASKS), supported_tasks())
        train = [t["app_image"] for t in TASK_SETS["android_world-train"]["tasks"]]
        evaluation = [t["app_image"] for t in TASK_SETS["android_world-eval"]["tasks"]]
        names = lambda images: sorted(image.split(":")[1] for image in images)
        from alvarezgui.node_agent.android_world_tasks import DOCKER_TASKS, EVAL_GOALS, NOOP_EVAL_TASKS
        # Only evaluation combines operations, no-ops and device-backed tasks.
        operation_tasks = sorted(set(EVAL_GOALS) - NOOP_EVAL_TASKS - DOCKER_TASKS)
        self.assertEqual(names(train), operation_tasks)
        self.assertEqual(names(evaluation), sorted(EVAL_GOALS))
        self.assertEqual(len(evaluation), 116)
        self.assertNotIn("android_world-eval-noop", TASK_SETS)
        self.assertNotIn("android_world-docker-emulator-eval", TASK_SETS)
        docker_train = [t["app_image"] for t in TASK_SETS["android_world-docker-emulator-train"]["tasks"]]
        self.assertEqual(names(docker_train), sorted(DOCKER_TASKS))
        self.assertEqual(len(docker_train), 14)
        self.assertFalse(set(docker_train) & set(evaluation))
        self.assertEqual(set(EVAL_GOALS), set(SUPPORTED_TASKS))
        self.assertEqual({n for n in EVAL_GOALS if n.endswith("Verify")}, NOOP_EVAL_TASKS)
        self.assertFalse(set(train) & set(evaluation))
        config = TrainingConfig(train_set="android_world-train", eval_set="android_world-eval", tasks_per_round=8)
        TrainingConfig(**config.model_dump())

    def test_instruction_is_seeded_goal(self) -> None:
        from alvarezgui.node_agent.android_tasks import default_instruction

        first = default_instruction("android_world", "android_world:ExpenseDeleteSingle:1")
        self.assertEqual(first, default_instruction("android_world", "android_world:ExpenseDeleteSingle:1"))
        self.assertTrue(first.startswith("Delete the following expenses"))
        self.assertIn('"answer"', first)

    def test_docker_instruction_matches_official_suite_seed(self) -> None:
        from android_world import suite_utils
        from alvarezgui.node_agent.android_world_tasks import format_instruction, instruction, task_registry

        suite = suite_utils.create_suite(task_registry(), n_task_combinations=1, seed=42)
        self.assertEqual(instruction("SimpleSmsSend", 42), format_instruction(suite["SimpleSmsSend"][0].goal))

    def test_non_emulator_rejects_device_backed_task(self) -> None:
        from alvarezgui.node_agent.android import AndroidRuntime
        from alvarezgui.node_agent.android_tasks import resolve_android_task
        from alvarezgui.node_agent.runtime import InvalidStateError

        runtime = AndroidRuntime(SimpleNamespace(api_timeout=1, android_world_emulator=False))
        task = resolve_android_task("android_world", "android_world:SimpleSmsSend:42")
        with self.assertRaisesRegex(InvalidStateError, "requires Docker/Emulator"):
            runtime._initialize_android_world("s", task)

    def test_aosp_package_mapping_covers_launch_and_open_app_oracle(self) -> None:
        from android_world.env import adb_utils
        from android_world.task_evals.single import system
        from alvarezgui.node_agent import android_world_env  # noqa: F401

        self.assertEqual(adb_utils.get_adb_activity("clock"), "com.android.deskclock/.DeskClock")
        self.assertEqual(adb_utils.get_adb_activity("contacts"), "com.android.contacts/.activities.PeopleActivity")
        self.assertEqual(adb_utils.get_adb_activity("files"), "com.android.documentsui/.LauncherActivity")
        self.assertEqual(adb_utils.get_adb_activity("chrome"),
                         "org.chromium.webview_shell/.WebViewBrowserActivity")
        self.assertEqual(set(system._APP_NAME_TO_PACKAGE_NAME), {"camera", "clock", "contacts", "settings"})
        self.assertEqual(system.OpenAppTaskEval.app_names, ())

    def test_clock_paused_setup_opens_the_stopwatch_tab(self) -> None:
        from android_world.task_evals.single import clock
        from alvarezgui.node_agent import android_world_env

        task = clock.ClockStopWatchPausedVerify({})
        env = SimpleNamespace(controller=object())
        with patch.object(android_world_env, "_original_clock_paused_initialize") as initialize, \
             patch("android_world.env.adb_utils.launch_app") as launch, \
             patch("android_world.env.actuation.find_and_click_element") as click, \
             patch("alvarezgui.node_agent.android_world_env.time.sleep"):
            task.initialize_task(env)
        initialize.assert_called_once_with(task, env)
        launch.assert_called_once_with("clock", env.controller)
        click.assert_called_once_with("Stopwatch", env.controller)
        self.assertEqual(clock.ClockStopWatchPausedVerify.app_names, ())
        from android_world.env.representation_utils import UIElement
        elements = [UIElement(content_description="Start"), UIElement(text="STOPWATCH"),
                    UIElement(content_description="Stopwatch")]
        self.assertTrue(clock._is_stopwatch_paused(elements, "com.android.deskclock/.DeskClock"))
        self.assertFalse(clock._is_stopwatch_paused(elements[:2], "com.android.deskclock/.DeskClock"))

    def test_clock_running_accepts_aosp_text_labels(self) -> None:
        from android_world.env.representation_utils import UIElement
        from android_world.task_evals.single import clock
        from alvarezgui.node_agent import android_world_env  # noqa: F401

        elements = [UIElement(content_description="Pause"), UIElement(text="LAP")]
        self.assertTrue(clock._is_stopwatch_running(elements, "com.android.deskclock/.DeskClock"))
        self.assertFalse(clock._is_stopwatch_running(elements[:1], "com.android.deskclock/.DeskClock"))

    def test_clock_running_uses_aosp_live_runnable_when_ui_dump_is_stale(self) -> None:
        from android_world.task_evals.single import clock
        from alvarezgui.node_agent import android_world_env

        task = clock.ClockStopWatchRunning({})
        task.initialized = True
        env = SimpleNamespace(controller=SimpleNamespace(_env=object()))
        response = SimpleNamespace(generic=SimpleNamespace(output=b"StopwatchFragment$TimeUpdateRunnable"))
        with patch("android_world.env.adb_utils.get_current_activity",
                   return_value=("com.android.deskclock/.DeskClock", "")), \
             patch.object(android_world_env.adb_utils, "issue_generic_request", return_value=response), \
             patch.object(android_world_env, "_original_clock_running_success", return_value=0.0) as original:
            self.assertEqual(task.is_successful(env), 1.0)
            original.assert_not_called()

    def test_webview_browser_opens_an_app_owned_copy_of_the_seeded_html(self) -> None:
        from android_world.task_evals.single import browser
        from alvarezgui.node_agent import android_world_env

        task = browser.BrowserMaze({"browser_task_seed": 1})
        env = SimpleNamespace(controller=object())
        with patch.object(android_world_env, "_original_browser_initialize") as initialize, \
             patch.object(android_world_env.adb_utils, "grant_permissions") as grant, \
             patch.object(android_world_env.adb_utils, "issue_generic_request") as request:
            task.initialize_task(env)
        initialize.assert_called_once_with(task, env)
        self.assertIn("android.permission.READ_EXTERNAL_STORAGE",
                      [call.args[1] for call in grant.call_args_list])
        script = request.call_args_list[0].args[0][1]
        self.assertIn("cp /storage/emulated/0/Download/task.html", script)
        self.assertIn("chown -R $(stat -c %u:%g", script)
        self.assertEqual(request.call_args_list[-1].args[0][-1],
                         "file:///data/data/org.chromium.webview_shell/files/task.html")

    def test_webview_browser_preserves_the_success_oracle(self) -> None:
        from android_world.task_evals.single import browser
        from alvarezgui.node_agent import android_world_env

        task = browser.BrowserMaze({"browser_task_seed": 1})
        task.initialized = True
        states = iter([SimpleNamespace(ui_elements=[SimpleNamespace(text="")]),
                       SimpleNamespace(ui_elements=[SimpleNamespace(text="Success!")])])
        env = SimpleNamespace(controller=SimpleNamespace(_env=object()), get_state=lambda: next(states))
        with patch("android_world.env.adb_utils.get_current_activity",
                   return_value=("org.chromium.webview_shell/.WebViewBrowserActivity", "")), \
             patch.object(android_world_env.adb_utils, "issue_generic_request") as refresh, \
             patch.object(android_world_env.time, "sleep"):
            self.assertEqual(task.is_successful(env), 1.0)
            env.get_state = lambda: SimpleNamespace(ui_elements=[SimpleNamespace(text="Try again")])
            with patch.object(android_world_env.time, "monotonic", side_effect=[0, 6]), \
                 patch.object(android_world_env.time, "sleep"):
                self.assertEqual(task.is_successful(env), 0.0)
        self.assertEqual(refresh.call_args_list[0].args[0],
                         "shell rm -f /sdcard/window_dump.xml")

    def test_clipper_setup_only_tolerates_the_absent_ok_button(self) -> None:
        from android_world.env.setup_device import apps
        from alvarezgui.node_agent import android_world_env

        with patch.object(android_world_env, "_original_clipper_setup",
                          side_effect=ValueError('Target text "OK" not found.')):
            apps.ClipperApp.setup(object())
        with patch.object(android_world_env, "_original_clipper_setup", side_effect=ValueError("broken")):
            with self.assertRaisesRegex(ValueError, "broken"):
                apps.ClipperApp.setup(object())

    def test_contact_draft_oracle_uses_uiautomator_fields_and_hints(self) -> None:
        from android_world.env import representation_utils
        from android_world.task_evals.single import contacts
        from alvarezgui.node_agent import android_world_env  # noqa: F401

        xml = ("<hierarchy><node><node resource-id='first' text='Bob' hint='First name' "
               "bounds='[0,0][1,1]'/></node></hierarchy>")
        self.assertEqual(representation_utils.xml_dump_to_ui_elements(xml)[1].hint_text, "First name")
        task = contacts.ContactsNewContactDraft({"first": "Bob", "last": "Brown",
                                                 "phone": "143-229-6711", "phone_label": "Home"})
        task.initialized = True
        elements = [
            SimpleNamespace(text="Bob", hint_text="First name", content_description=None),
            SimpleNamespace(text="Brown", hint_text="Last name", content_description=None),
            SimpleNamespace(text="143-229-6711", hint_text="Phone", content_description=None),
            SimpleNamespace(text="Home", hint_text=None, content_description="Home Phone"),
        ]
        env = SimpleNamespace(get_state=lambda: SimpleNamespace(ui_elements=elements))
        self.assertEqual(task.is_successful(env), 1.0)
        elements[1].text = "Wrong"
        self.assertEqual(task.is_successful(env), 0.0)

    def test_constrained_recipe_always_has_a_target(self) -> None:
        from alvarezgui.node_agent.android_world_tasks import EVAL_SEEDS, instantiate

        task = instantiate("RecipeDeleteMultipleRecipesWithConstraint", EVAL_SEEDS.start)
        self.assertTrue(task.params["row_objects"])
        self.assertEqual(task.goal, instantiate("RecipeDeleteMultipleRecipesWithConstraint", EVAL_SEEDS.start).goal)

    def test_seeded_setup_matches_parallel_prompts_and_restores_random(self) -> None:
        from concurrent.futures import ThreadPoolExecutor
        import random
        from unittest.mock import patch
        from alvarezgui.node_agent.android_world_tasks import instantiate, instruction, task_registry

        names = ["SaveCopyOfReceiptTaskEval", "ExpenseDeleteSingle", "MarkorCreateFolder"] * 4
        seed = 7  # Exercise the live upstream generator rather than the frozen eval manifest.
        expected = {name: instruction(name, seed) for name in set(names)}
        self.assertIn("folder_7", expected["MarkorCreateFolder"])
        state = random.getstate()
        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(list(pool.map(lambda name: instruction(name, seed), names)), [expected[n] for n in names])
        cls = task_registry()["ExpenseDeleteSingle"]
        with patch.object(cls, "initialize_task", side_effect=lambda env: random.seed(0)):
            instantiate("ExpenseDeleteSingle", seed, env=object())
        self.assertEqual(random.getstate(), state)

    def test_parallel_initialization_uses_thread_local_randomness(self) -> None:
        from concurrent.futures import ThreadPoolExecutor
        import random
        import threading
        from alvarezgui.node_agent.android_world_tasks import instantiate

        barrier = threading.Barrier(2)
        values = {}

        class FakeTask:
            def __init__(self, seed):
                self.seed = seed

            def initialize_task(self, env):
                barrier.wait(timeout=3)  # A process-wide setup lock would deadlock here.
                values[self.seed] = random.random()

        def fake_instantiate(cls, params, seed):
            random.seed(seed)
            return FakeTask(seed)

        with patch("android_world.suite_utils._instantiate_task", side_effect=fake_instantiate):
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(lambda value: instantiate("ExpenseDeleteSingle", value, env=object()), (11, 22)))
        self.assertEqual(values, {11: random.Random(11).random(), 22: random.Random(22).random()})

    def test_initialized_goal_replaces_preinitialization_date_wording(self) -> None:
        from android_world.task_evals import task_eval
        from android_world.task_evals.information_retrieval import task_app_utils
        from alvarezgui.node_agent.android_world_tasks import format_instruction, instantiate, instruction

        name, seed = "TasksCompletedTasksForDate", 0
        with patch.object(task_eval.TaskEval, "initialize_task"), \
                patch.object(task_app_utils, "setup_task_state"):
            initialized = instantiate(name, seed, env=SimpleNamespace(interaction_cache=""))
        self.assertIn("Tuesday", initialized.goal)
        self.assertNotEqual(format_instruction(initialized.goal), instruction(name, seed))

    def test_push_creates_missing_parent_directories(self) -> None:
        # Task setup clears a directory and then pushes into it; `adb push` would recreate the
        # parent, so the shell-redirect fallback has to as well or the seed files are lost.
        from alvarezgui.node_agent import android_world_env

        calls: list[list[str]] = []

        def run(args, timeout=None, input=None):
            calls.append(args)
            if args[:1] == ["shell"] and args[1].startswith("wc -c"):
                return subprocess.CompletedProcess(args, 0, b"5", b"")
            return subprocess.CompletedProcess(args, 0, b"", b"")

        with tempfile.NamedTemporaryFile(suffix=".txt") as local:
            local.write(b"hello")
            local.flush()
            android_world_env.AdbCommand(run, 10).execute_command(
                ["push", local.name, "/storage/emulated/0/Documents/markor/seed.txt"]
            )

        mkdirs = [c[1] for c in calls if c[:1] == ["shell"] and c[1].startswith("mkdir -p")]
        self.assertEqual(mkdirs, ["mkdir -p '/storage/emulated/0/Documents/markor'"])

    def test_adb_command_streams_push_and_reads_pull(self) -> None:
        from android_env.proto import adb_pb2
        from alvarezgui.node_agent.android_world_env import AdbAndroidEnv, AdbCommand

        device: dict[str, bytes] = {}
        calls = []

        def run(args, timeout=None, input=None):
            calls.append(args)
            command = args[1] if len(args) > 1 else ""
            if args[0] == "shell" and command.startswith("cat > "):
                device[command[7:-1]] = input
                return subprocess.CompletedProcess(args, 0, b"", b"")
            if args[0] == "shell" and command.startswith("wc -c < "):
                return subprocess.CompletedProcess(args, 0, str(len(device[command[9:-1]])).encode(), b"")
            if args[0] == "exec-out":
                return subprocess.CompletedProcess(args, 0, device[command[5:-1]], b"")
            return subprocess.CompletedProcess(args, 1, b"", b"unexpected")

        env = AdbAndroidEnv(AdbCommand(run, 5))
        payload = bytes(range(256)) * 10
        push = env.execute_adb_call(adb_pb2.AdbRequest(push=adb_pb2.AdbRequest.Push(path="/sdcard/a b", content=payload)))
        self.assertEqual(push.status, adb_pb2.AdbResponse.Status.OK)
        self.assertEqual(device["/sdcard/a b"], payload)
        pull = env.execute_adb_call(adb_pb2.AdbRequest(pull=adb_pb2.AdbRequest.Pull(path="/sdcard/a b")))
        self.assertEqual(pull.pull.content, payload)
        env.execute_adb_call(adb_pb2.AdbRequest(generic=adb_pb2.AdbRequest.GenericRequest(
            args=["shell", "monkey", "-p", "pkg", "1"])))
        self.assertIn(["shell", "monkey", "--pct-syskeys", "0", "-p", "pkg", "1"], calls)
        emu = env.execute_adb_call(adb_pb2.AdbRequest(generic=adb_pb2.AdbRequest.GenericRequest(args=["emu", "sms"])))
        self.assertNotEqual(emu.status, adb_pb2.AdbResponse.Status.OK)
        self.assertNotIn(["emu", "sms"], calls)

    def test_adb_root_reconnects_until_shell_is_root(self) -> None:
        from alvarezgui.node_agent.android_world_env import AdbCommand

        calls = []
        whoami = iter([b"", b"root\n"])  # Offline right after adbd restarts, then back as root.

        def run(args, timeout=None, input=None):
            calls.append(args)
            out = next(whoami) if args == ["shell", "whoami"] else b""
            return subprocess.CompletedProcess(args, 0, out, b"")

        reconnects = []
        with patch("alvarezgui.node_agent.android_world_env.time.sleep"):
            AdbCommand(run, 5, reconnect=lambda: reconnects.append(1)).execute_command(["root"])
        self.assertEqual(calls, [["root"], ["shell", "whoami"], ["reconnect"], ["shell", "whoami"]])
        self.assertEqual(reconnects, [1])  # full disconnect + connect alongside `adb reconnect`

    def test_make_env_retries_an_offline_adb_transport(self) -> None:
        from alvarezgui.node_agent import android_world_env

        calls = []
        def run(args, timeout=None, input=None):
            calls.append(args)
            output = b"error: device offline" if len(calls) == 1 else b"root"
            return subprocess.CompletedProcess(args, 1 if len(calls) == 1 else 0, output, b"")

        reconnects = []
        with patch("android_world.env.adb_utils.set_root_if_needed"):
            env = android_world_env.make_env(run, 5, reconnect=lambda: reconnects.append(1))
        self.assertEqual(env.controller._env._adb.execute_command(["shell", "whoami"]), b"root")
        self.assertEqual(calls, [["shell", "whoami"]] * 2)
        self.assertEqual(reconnects, [1])

    def test_ui_dump_waits_out_an_empty_hierarchy_then_fails_clearly(self) -> None:
        from alvarezgui.node_agent import android_world_env

        controller = android_world_env.AdbController.__new__(android_world_env.AdbController)
        controller._env = object()
        dumps = iter(["", "", "<hierarchy><node text='ok' bounds='[0,0][1,1]'/></hierarchy>"])
        with patch.object(android_world_env.adb_utils, "uiautomator_dump", lambda env: next(dumps)), \
             patch.object(android_world_env.time, "sleep"):
            self.assertEqual([e.text for e in controller.get_ui_elements()], ["ok"])
        clock = iter(range(0, 1000, 10))
        with patch.object(android_world_env.adb_utils, "uiautomator_dump", lambda env: ""), \
             patch.object(android_world_env.time, "sleep"), \
             patch.object(android_world_env.time, "monotonic", lambda: next(clock)), \
             self.assertRaisesRegex(RuntimeError, "no UI hierarchy"):
            controller.get_ui_elements()

    def test_adb_root_keeps_trying_until_its_deadline(self) -> None:
        from alvarezgui.node_agent import android_world_env

        offline = lambda args, timeout=None, input=None: subprocess.CompletedProcess(args, 0, b"", b"")
        clock = iter(range(0, 1000, 5))  # each loop "takes" 5 s
        with patch.object(android_world_env.time, "monotonic", lambda: next(clock)), \
             patch.object(android_world_env.time, "sleep"), self.assertRaises(subprocess.CalledProcessError):
            reconnects = []
            android_world_env.AdbCommand(offline, 5, reconnect=lambda: reconnects.append(1)).execute_command(["root"])
        self.assertGreaterEqual(len(reconnects), 10)  # ~60 s of retries, not a fixed handful

    def test_concurrent_fixture_writes_are_private_and_cleaned_up(self):
        import threading
        from concurrent.futures import ThreadPoolExecutor
        from alvarezgui.node_agent import android_world_env as aw
        from android_world.task_evals.utils import user_data_generation as data
        barrier = threading.Barrier(2)
        def write(value):
            with aw.fixture_directory():
                path = Path(data.file_utils.convert_to_posix_path(data._TMP, 'same.mp3'))
                path.write_text(value)
                barrier.wait(timeout=5)
                self.assertEqual(path.read_text(), value)
                return path
        with ThreadPoolExecutor(2) as pool:
            paths = list(pool.map(write, ('a', 'b')))
        self.assertNotEqual(*paths)
        self.assertFalse(any(p.parent.exists() for p in paths))

    def test_runtime_grades_only_on_terminate_with_answer(self) -> None:
        from alvarezgui.node_agent.android import AndroidRuntime
        from alvarezgui.node_agent.android_tasks import resolve_android_task
        from alvarezgui.node_agent.runtime import Sandbox, SandboxState
        from unittest.mock import Mock

        runtime = AndroidRuntime(Mock(api_timeout=1, network_enabled=False, state_dir=Path(tempfile.mkdtemp())))
        runtime._sandboxes["s"] = Mock(spec=Sandbox, state=SandboxState.RUNNING)
        runtime._adb = Mock(return_value=b"")
        env = Mock(interaction_cache="")
        task_eval = Mock(name="t")
        task_eval.name = "SimpleCalendarEventsOnDate"
        task_eval.is_successful.side_effect = lambda e: 1.0 if e.interaction_cache == "Scrum meeting" else 0.0
        runtime._tasks["s"] = resolve_android_task("android_world", "android_world:SimpleCalendarEventsOnDate:1")
        runtime._android_world["s"] = (env, task_eval)

        step = runtime.execute("s", {"type": "home"})
        self.assertFalse(step["done"])
        task_eval.is_successful.assert_not_called()
        runtime._adb.assert_called_with("s", "shell", "input", "keyevent", "3")
        runtime.execute("s", {"type": "text", "text": "Sleepytime Songs 865's"})
        runtime._adb.assert_called_with("s", "shell", "input", "text", "'Sleepytime%sSongs%s865'\"'\"'s'")
        runtime._adb.reset_mock()
        runtime.execute('s', {'type': 'text', 'text': 'Sauté onions'})
        self.assertEqual([c.args[3:] for c in runtime._adb.call_args_list], [
            ('text', 'Saut'), ('keycombination', 'KEYCODE_ALT_LEFT', 'KEYCODE_E'),
            ('keyevent', 'KEYCODE_E'), ('text', '%sonions')])
        runtime._adb.reset_mock()
        runtime.execute("s", {"type": "text", "text": "x" * 120})
        self.assertEqual([c.args[4] for c in runtime._adb.call_args_list], ["x" * 50, "x" * 50, "x" * 20])
        wrong = runtime.execute("s", {"type": "terminate", "answer": "nope"})
        self.assertEqual((wrong["done"], wrong["reward"]["success"]), (True, False))
        right = runtime.execute("s", {"type": "terminate", "answer": "Scrum meeting"})
        self.assertEqual(right["reward"]["reward_version"], "android-world-v1")
        self.assertTrue(right["reward"]["success"])


if __name__ == "__main__":
    unittest.main()


class BridgeRejectionTest(unittest.TestCase):
    def test_bridge_400_scores_invalid_action_instead_of_failing_the_sandbox(self) -> None:
        from unittest.mock import patch
        from alvarezgui.node_agent.android import AndroidRuntime
        from alvarezgui.node_agent.android_tasks import resolve_android_task
        from alvarezgui.node_agent.firecracker import FirecrackerAndroidRuntime
        from alvarezgui.node_agent.runtime import RejectedActionError

        # Out-of-range coordinates never reach the bridge (validate_action rejects them first);
        # the bridge refuses newline, empty and non-ASCII text, which a weak model does emit.

        from alvarezgui.node_agent.runtime import Sandbox, SandboxState

        runtime = FirecrackerAndroidRuntime.__new__(FirecrackerAndroidRuntime)
        runtime._sandboxes = {"s": Sandbox(sandbox_id="s", state=SandboxState.READY, created_at=datetime.now(timezone.utc))}
        runtime._tasks = {"s": resolve_android_task("android_world", "android_world:SystemWifiTurnOn:1000000")}
        runtime._screen_sizes = {"s": (720, 1280)}
        runtime._ui_texts = {}
        runtime.config = SimpleNamespace(network_enabled=True, api_timeout=5.0)
        with patch.object(FirecrackerAndroidRuntime, "_screen_bridge_request",
                          side_effect=RejectedActionError("screen bridge POST /input returned 400")):
            result = AndroidRuntime.execute(runtime, "s", {"type": "text", "text": "a\nb"})
        self.assertFalse(result["done"])
        self.assertTrue(result["reward"]["invalid_action"])
        self.assertEqual(result["reward"]["reward_version"], "android-world-v1")


class MarkorNotebookPathTest(unittest.TestCase):
    def test_markor_data_matches_the_directory_the_app_uses(self) -> None:
        # Sandbox storage is case-sensitive, so Documents/Markor and Documents/markor are two
        # directories; seeding and grading have to use the one Markor itself writes.
        from alvarezgui.node_agent import android_world_env  # noqa: F401  (imported for its patch)
        from android_world.env import device_constants

        self.assertEqual(device_constants.MARKOR_DATA, "/storage/emulated/0/Documents/markor")
