import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts.collect_recoveries import mark_mistakes, screen_digest, stuck_reason


class CollectRecoveriesTest(unittest.TestCase):
    def test_loop_detection_ignores_thoughts_and_requires_leaving_a_screen(self) -> None:
        tap = {"type": "tap", "x": 1, "y": 2}
        actions = [{**tap, "thought": str(i)} for i in range(3)]
        self.assertEqual(stuck_reason(actions, ["a", "b", "c", "d"], 3), "repeated_action")
        self.assertEqual(stuck_reason([tap], ["a", "b", "a"], 3), "screen_revisit")
        self.assertIsNone(stuck_reason([tap, tap], ["a", "a", "a"], 3))
        self.assertIsNone(stuck_reason([tap], ["a", "a", "b"], 3))

    def test_screen_digest_ignores_status_bar_and_mistakes_cover_every_step(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = Image.new("RGB", (100, 200), "white")
            second = Image.new("RGB", (100, 200), "white")
            for x in range(100):
                for y in range(10):
                    second.putpixel((x, y), (x, y, 0))
            first.save(root / "first.png")
            second.save(root / "second.png")
            self.assertEqual(screen_digest(root / "first.png"), screen_digest(root / "second.png"))
            second.putpixel((50, 100), (0, 0, 0))
            second.save(root / "changed.png")
            self.assertNotEqual(screen_digest(root / "first.png"), screen_digest(root / "changed.png"))

            log = root / "steps.jsonl"
            log.write_text('{"step_id":0,"thought":"a"}\n{"step_id":1,"thought":"b"}\n', encoding="utf-8")
            self.assertEqual(mark_mistakes(log), 2)
            rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["mistake"] for row in rows], [True, True])

    def test_fake_done_handoff_drops_only_a_trailing_terminate(self) -> None:
        from scripts.collect_recoveries import drop_trailing_terminate

        def row(step_id: int, content: str) -> str:
            return json.dumps({"step_id": step_id, "conversations": [{"role": "user", "content": "t"},
                                                                      {"role": "assistant", "content": content}]})
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "steps.jsonl"
            log.write_text("\n".join([row(0, '{"type":"tap","x":1,"y":2}'),
                                      row(1, '{"type":"terminate","reason":"done"}')]) + "\n", encoding="utf-8")
            kept, dropped = drop_trailing_terminate(log)
            self.assertTrue(dropped)
            self.assertEqual([r["step_id"] for r in kept], [0])
            self.assertEqual(len(log.read_text().splitlines()), 1)

            # A terminate that is not last (a mid-episode one) stays; the episode already resumed past it.
            log.write_text("\n".join([row(0, '{"type":"terminate","reason":"done"}'),
                                      row(1, '{"type":"tap","x":3,"y":4}')]) + "\n", encoding="utf-8")
            kept, dropped = drop_trailing_terminate(log)
            self.assertFalse(dropped)
            self.assertEqual([r["step_id"] for r in kept], [0, 1])

            # A first-step terminate leaves nothing: the teacher cannot resume an empty episode.
            log.write_text(row(0, '{"type":"terminate","reason":"done"}') + "\n", encoding="utf-8")
            kept, dropped = drop_trailing_terminate(log)
            self.assertTrue(dropped)
            self.assertEqual(kept, [])


if __name__ == "__main__":
    unittest.main()
