"""Teacher trajectories become SFT rows the training loader accepts."""

import json


def test_mistakes_are_history_not_targets_and_half_trajectories_are_dropped() -> None:
    """A marked mistake trains its recovery, never itself; an episode that never terminates is dropped."""
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from build_teacher_dataset import build
    from alvarezgui.policy_training import DatasetValidationError, _validate_protocol

    def step(i, action, **extra):
        return {"id": f"e:{i}", "episode_id": extra.pop("ep", "e"), "group_id": "g", "step_id": i,
                "image": "/x.png", "reward": {"total": 1.0}, "done": False, "thought": f"t{i}",
                "conversations": [{"role": "user", "content": "Do it."},
                                  {"role": "assistant", "content": json.dumps(action)}], **extra}

    done = {"type": "terminate", "reason": "done"}
    episodes = {
        # step 1 went wrong; step 2 is the recovery that follows it
        "e": [step(0, {"type": "tap", "x": 1, "y": 1}),
              step(1, {"type": "tap", "x": 9, "y": 9}, mistake=True),
              step(2, {"type": "back"}, corrects_step=1),
              step(3, done)],
        "half": [step(0, {"type": "tap", "x": 2, "y": 2}, ep="half")],  # never terminates
    }
    plain, rich, report = build(episodes, steps=8, allow_unfinished=False)
    assert (report["episodes"], report["dropped_unfinished"]) == (1, 1)
    assert (report["target_rows"], report["mistake_rows"], report["correction_rows"]) == (3, 1, 1)

    targets = [json.loads(r["conversations"][-1]["content"]) for r in plain]
    assert {"type": "tap", "x": 9, "y": 9} not in targets  # the mistake is never imitated
    assert targets[1] == {"type": "back"}  # the recovery is
    # ...but the mistake IS in the recovery row's history: that is the state the policy must recover from.
    assert '{"type":"tap","x":9,"y":9}' in plain[1]["conversations"][0]["content"]
    assert len(plain[1]["history"]) == 2

    for row, fmt in ((plain[1], "action-v1"), (rich[1], "thought-action-v1")):
        _validate_protocol(row, fmt)
        assert "mistake" not in row and "corrects_step" not in row
    # The trainer itself refuses a mistake row, so a hand-built dataset cannot smuggle one in.
    import pytest

    from alvarezgui import policy_training

    with pytest.raises(DatasetValidationError, match="mistake rows"):
        policy_training.train("sft", "base", [{**plain[1], "mistake": True}], "out")
    # Evaluation seeds are reserved for evaluation; the trainer refuses them whatever built the dataset.
    with pytest.raises(DatasetValidationError, match="evaluation seed"):
        policy_training.train("sft", "base", [{**plain[1], "app_image": "android_world:SystemWifiTurnOn:1000000"}], "out")
    long_thought = {**rich[1], "conversations": [rich[1]["conversations"][0], {"role": "assistant",
                    "content": json.dumps({"thought": "word " * 31, "type": "back"})}]}
    with pytest.raises(DatasetValidationError, match="exceeds 30 words"):
        policy_training.train("sft", "base", [long_thought], "out", output_format="thought-action-v1")
    # RL rows are the policy's own executed samples (run_dr_grpo_…-122527 died on one): the limit is not theirs.
    with pytest.raises(Exception) as rl_error:
        policy_training.train("dr_grpo", "base", [long_thought], "out", output_format="thought-action-v1")
    assert "exceeds 30 words" not in str(rl_error.value)
    with pytest.raises(ValueError, match="exceeds 30 words"):
        build({"e": [step(0, done, thought="word " * 31)]}, steps=8, allow_unfinished=False)



def test_length_and_task_row_caps_drop_whole_episodes() -> None:
    """Over-budget episodes are removed whole; no successful terminate step is truncated away."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from build_teacher_dataset import build

    def episode(task, seed, steps):
        rows = []
        for i in range(steps):
            action = {"type": "tap", "x": 1, "y": 1} if i + 1 < steps else {"type": "terminate", "reason": "done"}
            rows.append({"id": f"{task}:{seed}:{i}", "episode_id": f"{task}:{seed}",
                         "group_id": task, "step_id": i, "image": "x.png", "thought": "next",
                         "conversations": [{"role": "user", "content": "Do it"},
                                           {"role": "assistant", "content": json.dumps(action)}]})
        return rows

    episodes = {"Short:1": episode("Short", 1, 2), "Long:1": episode("Long", 1, 4),
                "Short:2": episode("Short", 2, 2)}
    plain, _, report = build(episodes, 8, False, max_episode_steps=3, max_task_rows=2)
    assert {row["episode_id"] for row in plain} == {"Short:1"}
    assert (report["dropped_overlong"], report["dropped_task_cap"]) == (1, 1)
    assert json.loads(plain[-1]["conversations"][-1]["content"])["type"] == "terminate"


def test_teacher_terminate_contract_is_checked_before_a_row_is_built() -> None:
    """Free-text reasons and unanswered questions are rejected with a correction the teacher can send."""
    import sys
    from pathlib import Path

    import pytest

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from build_teacher_dataset import build
    from alvarezgui.node_agent.android_world_tasks import validate_teacher_action

    def episode(instruction, action):
        row = {"id": "T:1:0", "episode_id": "T:1", "group_id": "T", "step_id": 0,
               "image": "x.png", "thought": "Verified", "conversations": [
                   {"role": "user", "content": instruction},
                   {"role": "assistant", "content": json.dumps(action)}]}
        return {"T:1": [row]}

    with pytest.raises(ValueError, match='reason="done".*answer'):
        build(episode("Save the note.", {"type": "terminate", "reason": "Note saved"}), 8, False)
    with pytest.raises(ValueError, match="non-empty answer"):
        build(episode("What tasks are due? Answer with titles.",
                      {"type": "terminate", "reason": "done"}), 8, False)
    action = validate_teacher_action(
        {"type": "terminate", "reason": "done", "answer": "Prepare agenda"},
        "What tasks are due? Answer with titles.")
    assert action["answer"] == "Prepare agenda"
    assert build(episode("Save the note.", {"type": "terminate", "reason": "done"}), 8, False)[2]["episodes"] == 1


def test_publish_copies_images_and_tags_source_and_screen(tmp_path) -> None:
    """Published rows point at the dataset's own image dir and carry source + real PNG size."""
    import struct
    import sys
    import zlib
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from build_teacher_dataset import publish

    def png(path, w, h):
        chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
                         + chunk(b"IDAT", zlib.compress(b"\0" * (w + 1) * h)) + chunk(b"IEND", b""))

    png(tmp_path / "000.png", 1080, 2400)
    rows = [{"episode_id": "Task:1", "step_id": 0, "image": str(tmp_path / "000.png")} for _ in range(2)]
    rows.append({"episode_id": "Task:1", "step_id": 0, "image": str(tmp_path / "000.png"), "source": "hcompai"})
    publish(rows, tmp_path / "images", "opus-teacher")
    copied = tmp_path / "images" / "Task-1-000.png"
    assert copied.is_file() and all(row["image"] == str(copied) for row in rows)
    assert [row["source"] for row in rows] == ["opus-teacher", "opus-teacher", "hcompai"]
    assert {row["screen"] for row in rows} == {"1080x2400"}


def test_thought_punctuation_is_folded_but_typed_text_is_not():
    """Teachers differ in punctuation style; targets must not. Typed text stays literal."""
    from build_teacher_dataset import build, fold

    assert fold("I’ll tap “Save” – café → done") == "I'll tap \"Save\" - cafe -> done"
    assert fold("Success with 3×2×9") == "Success with 3x2x9"
    row = {
        "id": "T:1:0", "episode_id": "T:1", "step_id": 0, "image": "x.png",
        "thought": "I’ll type the café note",
        "conversations": [{"role": "user", "content": "goal"},
                          {"role": "assistant", "content": json.dumps({"type": "text", "text": "café — naive"})}],
    }
    done = {**row, "id": "T:1:1", "step_id": 1, "thought": "Done",
            "conversations": [row["conversations"][0],
                              {"role": "assistant", "content": json.dumps({"type": "terminate", "reason": "done"})}]}
    _, thought_rows, _ = build({"T:1": [row, done]}, steps=8, allow_unfinished=False)
    target = json.loads(thought_rows[0]["conversations"][1]["content"])
    assert target["thought"] == "I'll type the cafe note"
    assert thought_rows[0]["thought"] == target["thought"]
    assert target["text"] == "café — naive"  # Typed into a real field: never folded.


def test_audit_rejects_noisy_episodes_and_flags_non_visual_thoughts() -> None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from audit_teacher_episodes import audit

    def ep(eid, actions, thoughts=None, mistakes=(), success=True):
        rows = []
        for i, a in enumerate(actions):
            rows.append({"step_id": i, "thought": (thoughts or {}).get(i, f"look at screen {eid} {i}"),
                         "mistake": i in mistakes, "done": i == len(actions) - 1,
                         "reward": {"success": success and i == len(actions) - 1},
                         "conversations": [{"role": "assistant", "content": json.dumps(a)}]})
        return rows

    tap = lambda x: {"type": "tap", "x": x, "y": 1}
    end = {"type": "terminate", "reason": "done"}
    report = audit({
        "T:1": ep("a", [tap(1), tap(2), end]),
        "T:2": ep("b", [tap(1)] * 3 + [tap(i) for i in range(2, 10)] + [end]),  # 12 steps > 1.5x median
        "T:3": ep("c", [tap(1), tap(2), end], {1: "tap the calibrated offset"}),
        "T:4": ep("d", [tap(1), tap(2), tap(3), tap(4), end], mistakes={1, 2}),
        "T:5": ep("e", [tap(1), end], success=False),
    })
    assert {k: v["verdict"] for k, v in report.items()} == {
        "T:1": "keep", "T:2": "reject", "T:3": "fix", "T:4": "reject", "T:5": "reject"}
    assert any("3x" in i for i in report["T:2"]["issues"])
    # Standalone audit keeps its median check. RSI uses only the official step budget.
    rsi = audit({"T:1": ep("a", [end]), "T:2": ep("b", [end]),
                 "T:3": ep("c", [tap(i) for i in range(10)] + [end])}, check_median=False)
    assert rsi["T:3"]["verdict"] == "keep"
