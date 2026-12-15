import os
import unittest

os.environ.setdefault("TEACHER_API_KEY", "test")

from scripts.teacher_bench import MAX_MISTAKES, no_effect  # noqa: E402


class NoEffectTest(unittest.TestCase):
    def test_unchanged_screen_after_a_step_is_a_mistake(self):
        self.assertTrue(no_effect(b"png", b"png", "tap"))

    def test_changed_screen_is_not_a_mistake(self):
        self.assertFalse(no_effect(b"png", b"png2", "tap"))

    def test_wait_may_leave_the_screen_unchanged(self):
        self.assertFalse(no_effect(b"png", b"png", "wait"))

    def test_first_step_has_nothing_to_mark(self):
        self.assertFalse(no_effect(None, b"png", None))

    def test_mistake_budget_matches_the_audit(self):
        self.assertEqual(MAX_MISTAKES, 1)


if __name__ == "__main__":
    unittest.main()
