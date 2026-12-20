import json
import unittest

from alvarezgui.policy_output import OUTPUT_FORMATS, parse_policy_output, policy_instruction, retry_hint


class PolicyOutputTest(unittest.TestCase):
    def test_action_instruction_is_the_exact_prompt(self):
        expected = (
            "task\n"
            "Coordinates are normalized to the screenshot: integers 0..999 on each axis, "
            "(0,0) top-left and (999,999) bottom-right, whatever the device resolution.\n"
            "Return exactly one JSON object and nothing else. Use exactly one of these schemas: "
            '{"type":"tap","x":integer,"y":integer}, '
            '{"type":"swipe","x1":integer,"y1":integer,"x2":integer,"y2":integer,"duration_ms":integer}, '
            '{"type":"text","text":"..."}, {"type":"back"}, '
            '{"type":"wait","duration_ms":integer}, or {"type":"terminate","reason":"..."}. '
            "Never output a key named action, an action list, parentheses, Markdown, or explanation."
        )
        self.assertEqual(policy_instruction("task"), expected)
        self.assertEqual(OUTPUT_FORMATS, ("action-v1", "thought-action-v1",
                                          "desktop-action-v1", "desktop-thought-action-v1", "thought-memory-action-v2"))
        with self.assertRaises(ValueError):
            policy_instruction("task", "unknown")

    def test_whole_json_and_strict_action_validation(self):
        action = {"type": "tap", "x": 300, "y": 400}
        raw = json.dumps(action)
        self.assertEqual(parse_policy_output(" \n" + raw + "\n"), action)
        for invalid in (
            "Answer: " + raw, "```json\n" + raw + "\n```", raw + " trailing", raw + raw,
            '[{"type":"back"}]', '{"type":"back","type":"back"}',
            '{"type":"tap","x":NaN,"y":10}', '{"type":"tap","x":true,"y":10}',
            '{"type":"tap","x":"10","y":10}', '{"type":"tap","x":10.0,"y":10}',
            '{"type":"tap","x":1000,"y":10}', '{"type":"tap","x":10,"y":1000}',
            '{"type":"tap","x":-1,"y":10}', '{"type":[],"x":10,"y":10}',
            '{"type":"back","extra":1}', '{"type":"wait","duration_ms":0}',
        ):
            with self.subTest(raw=invalid), self.assertRaises(ValueError):
                parse_policy_output(invalid)
        with self.assertRaises(ValueError):
            parse_policy_output(raw, "unknown")
        with self.assertRaises(ValueError):
            parse_policy_output(json.dumps({"action": action}))


class RetryHintTest(unittest.TestCase):
    def test_hint_names_the_fault_and_shows_the_rejected_tail(self) -> None:
        # A thought-action-v1 reply leads with its thought, so the first 160 characters never reach the
        # coordinates -- the only part that was actually rejected. Seen 25x in eval_58f65ec6: well-formed
        # JSON whose x was a quoted string, answered with a hint telling it to include "y", which it had.
        raw = ('{\n  "thought": "' + "x" * 150 +
               '",\n  "type": "tap",\n  "x": "443",\n  "y": "173"\n}')
        hint = retry_hint(raw, "thought-action-v1")
        self.assertIn("x must be an integer", hint)
        self.assertIn('"x": "443"', hint)
        self.assertIn('"y": "173"', hint)
        self.assertNotIn("including \"y\"", hint)
        self.assertLessEqual(len(hint), 400)  # InferenceRequest.hint cap

    def test_a_valid_reply_is_not_second_guessed(self) -> None:
        self.assertEqual(retry_hint('{"type":"back"}'), retry_hint('{"type":"back"}', "action-v1"))


if __name__ == "__main__":
    unittest.main()


class ActionHistoryTest(unittest.TestCase):
    def test_history_prompt_is_shared_by_training_rows_and_serving(self) -> None:
        from alvarezgui.policy_training import _validate_protocol
        from alvarezgui.policy_output import history_steps, recent

        self.assertEqual(policy_instruction("task", history=[]), policy_instruction("task"))  # old checkpoints
        actions = [{"type": "tap", "x": 1, "y": 2}, {"type": "text", "text": "hi"}]
        row = {"output_format": "action-v1", "instruction": "Do it.", "history": actions, "history_steps": 2,
               "conversations": [{"role": "user", "content": policy_instruction("Do it.", history=actions)},
                                 {"role": "assistant", "content": json.dumps({"type": "back"})}]}
        _validate_protocol(row, "action-v1")
        # Serving: the consumer sends the stored actions (any key order); the checkpoint keeps its last window.
        stored = [{"y": 2, "x": 1, "type": "tap"}, {"text": "hi", "type": "text"}]
        served = policy_instruction("Do it.", history=recent(stored, history_steps({"history_steps": 2})))
        self.assertEqual(served, row["conversations"][0]["content"])
        self.assertIn('{"type":"tap","x":1,"y":2}\n{"type":"text","text":"hi"}\n', served)
        self.assertEqual(recent(stored, 0), [])
        with self.assertRaises(ValueError):
            _validate_protocol({**row, "history": actions[:1]}, "action-v1")

    def test_history_outcomes_render_only_when_the_checkpoint_was_trained_with_them(self) -> None:
        from alvarezgui.policy_training import DatasetValidationError, _validate_protocol
        from alvarezgui.policy_output import format_history_action, policy_history_outcomes

        # screen_changed is legacy runtime metadata too: never execute it or send it to the model.
        annotated = {"type": "tap", "x": 1, "y": 2, "screen_changed": True,
                     "foreground": "com.arduia.expense"}
        # A checkpoint without the flag sees the plain line its rows were built with. Serving the
        # annotation anyway made the 12-01 action model copy " -> com.arduia.expense" into its reply.
        self.assertFalse(policy_history_outcomes({}))
        self.assertEqual(format_history_action(annotated), '{"type":"tap","x":1,"y":2}')
        served = policy_instruction("Do it.", history=[annotated])
        self.assertNotIn("com.arduia.expense", served)
        self.assertIn('{"type":"tap","x":1,"y":2}\n', served)
        self.assertIn("com.arduia.expense", policy_instruction("Do it.", history=[annotated], history_outcomes=True))
        with self.assertRaises(ValueError):
            policy_history_outcomes({"history_outcomes": "yes"})
        # The training validator recomputes each prompt with the flags the dataset declares, so a prompt
        # carrying an annotation the flags do not cover is rejected instead of silently trained on.
        row = {"output_format": "action-v1", "instruction": "Do it.", "history": [annotated], "history_steps": 1,
               "conversations": [{"role": "user",
                                  "content": policy_instruction("Do it.", history=[annotated], history_outcomes=True)},
                                 {"role": "assistant", "content": json.dumps({"type": "back"})}]}
        _validate_protocol(row, "action-v1", history_outcomes=True)
        with self.assertRaises(DatasetValidationError):
            _validate_protocol(row, "action-v1")


class ThoughtActionFormatTest(unittest.TestCase):
    def test_thought_format_round_trips_and_stays_separate_from_action_v1(self) -> None:
        from alvarezgui.policy_output import format_history_action, parse_policy_output

        thought = '{"thought":"Drawer open; tap Audio Recorder.","type":"tap","x":125,"y":209}'
        parsed = parse_policy_output(thought, "thought-action-v1")
        self.assertEqual(parsed, {"type": "tap", "x": 125, "y": 209,
                                  "thought": "Drawer open; tap Audio Recorder."})
        # Neither format may serve the other's shape: a missing thought, or one where none is allowed.
        for raw, fmt in ((json.dumps({"type": "tap", "x": 1, "y": 2}), "thought-action-v1"),
                         ('{"thought":" ","type":"tap","x":1,"y":2}', "thought-action-v1"),
                         (thought, "action-v1")):
            with self.subTest(fmt=fmt), self.assertRaises(ValueError):
                parse_policy_output(raw, fmt)
        # History shows the reasoning with the action; an action recorded without one is unchanged.
        self.assertEqual(format_history_action({"thought": "Tap it.", "type": "tap", "x": 1, "y": 2}),
                         'Tap it. {"type":"tap","x":1,"y":2}')
        self.assertEqual(format_history_action({"type": "tap", "x": 1, "y": 2}), '{"type":"tap","x":1,"y":2}')


class ActionSpaceProtocolTest(unittest.TestCase):
    """The desktop formats are a separate protocol; adding them must not move the phone one."""

    def test_android_prompts_are_byte_identical_to_the_trained_checkpoints(self):
        import hashlib

        from alvarezgui.policy_output import POLICY_SUFFIXES

        # sha256 of the suffixes every existing checkpoint and dataset row was built with.
        self.assertEqual(hashlib.sha256(POLICY_SUFFIXES["action-v1"].encode()).hexdigest(),
                         "dec3d8df8c09198d4f43a74ba8dc7e952347dbcc366c5e1f97fdac163972a399")
        self.assertEqual(hashlib.sha256(POLICY_SUFFIXES["thought-action-v1"].encode()).hexdigest(),
                         "dc204404142e24344da25871603dbc46aff9f59fb04bbc91c7811549bf357d56")

    def test_each_format_accepts_only_its_own_action_space(self):
        desktop_only = ['{"type":"double_click","x":1,"y":2}', '{"type":"right_click","x":1,"y":2}',
                        '{"type":"scroll","x":1,"y":2,"dy":3}', '{"type":"hotkey","keys":["ctrl","s"]}']
        android_only = ['{"type":"back"}', '{"type":"home"}', '{"type":"long_press","x":1,"y":2}']
        for raw in desktop_only:
            parse_policy_output(raw, "desktop-action-v1")
            with self.assertRaises(ValueError):
                parse_policy_output(raw, "action-v1")
        for raw in android_only:
            parse_policy_output(raw, "action-v1")
            with self.assertRaises(ValueError):
                parse_policy_output(raw, "desktop-action-v1")
        for shared in ('{"type":"tap","x":1,"y":2}', '{"type":"enter"}', '{"type":"terminate","reason":"done"}'):
            parse_policy_output(shared, "action-v1")
            parse_policy_output(shared, "desktop-action-v1")

    def test_desktop_thought_format_requires_a_thought_like_its_phone_twin(self):
        parse_policy_output('{"thought":"Save.","type":"hotkey","keys":["ctrl","s"]}', "desktop-thought-action-v1")
        with self.assertRaises(ValueError):
            parse_policy_output('{"type":"hotkey","keys":["ctrl","s"]}', "desktop-thought-action-v1")
        with self.assertRaises(ValueError):
            parse_policy_output('{"thought":"Save.","type":"hotkey","keys":["ctrl","s"]}', "desktop-action-v1")

    def test_desktop_examples_are_for_base_models_only_and_never_repair_predictions(self):
        for fmt in ('desktop-action-v1', 'desktop-thought-action-v1'):
            prompt = policy_instruction('Edit', fmt, base_model=True)
            self.assertNotIn('Example syntax', policy_instruction('Edit', fmt))
            example = prompt.split('Example syntax only: ')[1].split('}.')[0] + '}'
            self.assertEqual(parse_policy_output(example, fmt)['y'], 640)
            for raw in ('{"type":"tap","x":499,217}', '{"type":"tap","x":":45","y":":70"}'):
                with self.assertRaises(ValueError):
                    parse_policy_output(raw, fmt)
                hint = retry_hint(raw, fmt)
                self.assertIn(example, hint)
                self.assertNotIn(raw, hint)
                self.assertLessEqual(len(hint), 400)
        for fmt in ('action-v1', 'thought-action-v1'):
            self.assertEqual(policy_instruction('Edit', fmt), policy_instruction('Edit', fmt, base_model=True))

    def test_desktop_retries_keep_the_original_action_kind(self):
        for kind, raw in [('double_click', '{"type":"double_click","x":963,837}'),
                          ('right_click', '{"type":"right_click","x":2}'),
                          ('swipe', '{"type":"swipe","x1":1,"y1":2,"x2":3,"y1":4,"duration_ms":500}')]:
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                parse_policy_output(raw, 'desktop-action-v1')
            hint = retry_hint(raw, 'desktop-action-v1')
            example = hint.split('Example syntax only: ')[1].split('}.')[0] + '}'
            self.assertEqual(parse_policy_output(example, 'desktop-action-v1')['type'], kind)
            self.assertNotIn(raw, hint)
        self.assertNotIn('Example syntax only', retry_hint('{"type":"text"}', 'desktop-action-v1'))

    def test_desktop_prompt_lists_every_desktop_action_and_no_phone_one(self):
        from alvarezgui.action import DESKTOP_ACTIONS

        for fmt in ("desktop-action-v1", "desktop-thought-action-v1"):
            prompt = policy_instruction("Open the file.", fmt)
            for name in DESKTOP_ACTIONS:
                self.assertIn(f'"type":"{name}"', prompt, (fmt, name))
            for name in ("back", "home", "long_press"):
                self.assertNotIn(f'"type":"{name}"', prompt, (fmt, name))

    def test_history_renders_in_the_formats_action_space(self):
        prompt = policy_instruction("Open it.", "desktop-action-v1", [{"type": "double_click", "x": 3, "y": 4}])
        self.assertIn('{"type":"double_click","x":3,"y":4}', prompt)
        with self.assertRaises(ValueError):  # A phone row can never carry a desktop step.
            policy_instruction("Open it.", "action-v1", [{"type": "double_click", "x": 3, "y": 4}])

    def test_task_type_picks_the_action_space_and_format(self):
        from alvarezgui.policy_output import action_space_for, format_for

        self.assertEqual(action_space_for("osworld"), "desktop")
        self.assertEqual(action_space_for("android_world"), "android")
        self.assertEqual(format_for("desktop", False), "desktop-action-v1")
        self.assertEqual(format_for("desktop", True), "desktop-thought-action-v1")
        self.assertEqual(format_for("android", True), "thought-action-v1")
