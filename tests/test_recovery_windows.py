import json
import sys
from pathlib import Path


def test_recovery_window_rewrites_target_and_later_history(tmp_path) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from build_recovery_windows import rebuild

    episode = tmp_path / "Task-200"
    episode.mkdir()

    def row(step, actor, action, **extra):
        return {"id": f"Task:200:{step}", "episode_id": "Task:200", "group_id": "Task", "step_id": step,
                "image": "unused.png", "thought": actor, "reward": {"total": 1.0, "success": step == 2},
                "done": step == 2, "conversations": [{"role": "user", "content": "Do it."},
                {"role": "assistant", "content": json.dumps(action)}], **extra}

    student = row(0, "wrong", {"type": "tap", "x": 1, "y": 1}, mistake=True)
    teacher = row(1, "old continuation", {"type": "back"}, corrects_step=0)
    done = row(2, "Done", {"type": "terminate", "reason": "done"})
    for name, rows in (("student-steps.jsonl", [student]), ("trajectory.jsonl", [student, teacher, done])):
        episode.joinpath(name).write_text("".join(json.dumps(item) + "\n" for item in rows))
    episode.joinpath("probe.json").write_text(json.dumps(
        {"task": "Task", "seed": 200, "status": "stuck", "reason": "repeated_action"}))

    diagnosis = "The first tap missed; go Back and take the visible path instead."
    actions, thoughts, manifest, report = rebuild(tmp_path, {"Task:200:1": diagnosis})

    assert len(actions) == len(thoughts) == 2
    assert json.loads(thoughts[0]["conversations"][-1]["content"])["thought"] == diagnosis
    assert thoughts[1]["history"][-1]["thought"] == diagnosis
    assert manifest[0]["kept_teacher_steps"] == [1, 2]
    assert manifest[0]["mistake_steps"] == [0]
    assert report["recovery_anchors"] == 1 and report["ordinary_suffix_rows"] == 0
    assert "mistake_rows" not in report and report["raw_mistake_rows"] == 1
    assert json.loads(episode.joinpath("trajectory.jsonl").read_text().splitlines()[1])["thought"] == "old continuation"
