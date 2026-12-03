"""Build short, explicitly diagnosed teacher recovery windows from the pilot trajectories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from alvarezgui.policy_output import THOUGHT_MAX_WORDS
from build_teacher_dataset import build, load, publish


DIAGNOSES = {
    "AudioRecorderRecordAudio:200:10": "Recording is already saved; repeated playback is unnecessary, so terminate instead of continuing the loop.",
    "ExpenseAddMultiple:200:7": "Repeated swipes did not reveal more categories; Others is now visible, so tap it instead of swiping again.",
    "MarkorCreateNote:200:10": "The note was saved with an extra .md suffix; long-press it to rename the file instead of reopening the editor.",
    "MarkorDeleteAllNotes:200:2": "The editor does not show deletion controls; back at the file list, long-press the sole note to select it for deletion.",
    "OsmAndFavorite:200:4": "Typing the same query again will not help; expand the search radius to find Balzers rather than only Liechtenstein.",
    "RecipeAddMultipleRecipes:200:22": "The new recipe form is already open; stop tapping plus and focus the title field for Salmon with Dill Sauce.",
    "RecipeAddSingleRecipe:200:14": "Changes were kept after dismissing the dialog; continue by focusing Ingredients instead of repeating navigation.",
    "RecipeDeleteDuplicateRecipes:200:4": "Repeatedly opening duplicates does not identify all copies; return to the list and scroll to inspect every recipe.",
    "RetroCreatePlaylist:200:17": "The search field is already open; type Endless Summer rather than tapping search again so it can be added first.",
    "RetroCreatePlaylist:200:31": "The earlier completion claim was wrong because the playlist order is not persistent; reopen its menu and correct it.",
    "RetroPlayingQueue:200:21": "The song menu will not fix an incorrect queue; dismiss it and inspect the existing queue before adding tracks.",
    "RetroSavePlaylist:200:15": "Scrolling cannot repair the playlist order; open the playlist, remove Under the Sky, and rebuild the required sequence.",
    "SimpleCalendarAddOneEvent:200:13": "The end-time minute picker is open; select 15 instead of repeating 00 to create the required fifteen-minute event.",
    "SimpleCalendarAddOneEventTomorrow:200:10": "The end-time minute picker is open; select 15 instead of repeating 00 to create the required fifteen-minute event.",
    "SimpleCalendarAddOneEventTomorrow:200:15": "The earlier completion claim was wrong because the event date and reminder need correction; reopen the event instead of terminating.",
    "SimpleCalendarAddRepeatingEvent:200:11": "The end-time minute picker is already open; choose 15 rather than repeating the previous zero-minute selection.",
    "SystemBrightnessMin:200:5": "The brightness slider is already open; drag its thumb fully left instead of tapping the percentage again.",
    "TasksDueNextWeek:200:3": "The sorting sheet still covers the task list; dismiss it with Back again, then inspect every due date.",
    "VlcCreatePlaylist:200:3": "Waiting for Video loading is unnecessary; open Browse directly to reach Internal Memory and VLCVideos.",
    "VlcCreateTwoPlaylists:200:3": "Waiting again will not load the videos; open Browse directly to reach Internal Memory and VLCVideos.",
}


def _action(row: dict) -> dict:
    return json.loads(row["conversations"][-1]["content"])


def _student_ids(raw_dir: Path) -> set[str]:
    ids = set()
    for path in raw_dir.glob("*-200/student-steps.jsonl"):
        ids.update(json.loads(line)["id"] for line in path.read_text().splitlines() if line.strip())
    return ids


def _reasons(raw_dir: Path) -> dict[str, str]:
    reasons = {}
    for path in raw_dir.glob("*-200/probe.json"):
        probe = json.loads(path.read_text())
        if probe.get("status") == "stuck":
            reasons[f"{probe['task']}:{probe['seed']}"] = probe["reason"]
    return reasons


def _mistake_steps(members: list[dict], anchor: dict, student_ids: set[str], reason: str) -> list[int]:
    wrong = anchor["corrects_step"]
    steps = [wrong]
    if reason == "repeated_action" and members[wrong]["id"] in student_ids:
        action = _action(members[wrong])
        index = wrong - 1
        while index >= 0 and members[index]["id"] in student_ids and _action(members[index]) == action:
            steps.insert(0, index)
            index -= 1
    return steps


def rebuild(raw_dir: Path, diagnoses: dict[str, str]) -> tuple[list[dict], list[dict], list[dict], dict]:
    episodes = load(raw_dir)
    student_ids = _student_ids(raw_dir)
    reasons = _reasons(raw_dir)
    anchors = {row["id"] for members in episodes.values() for row in members
               if not row.get("mistake") and row.get("corrects_step") is not None}
    if anchors != set(diagnoses):
        raise ValueError(f"diagnoses do not match correction anchors: missing={anchors - set(diagnoses)}, extra={set(diagnoses) - anchors}")
    for diagnosis in diagnoses.values():
        if len(diagnosis.split()) > THOUGHT_MAX_WORDS:
            raise ValueError(f"diagnosis exceeds {THOUGHT_MAX_WORDS} words: {diagnosis}")

    # Change the in-memory teacher rows before build(), so the new diagnosis appears both in the anchor
    # target and in every later history window that refers to it. The recorded trajectories stay immutable.
    for members in episodes.values():
        for row in members:
            if row["id"] in diagnoses:
                row["thought"] = diagnoses[row["id"]]
    action_rows, thought_rows, report = build(episodes, steps=8, allow_unfinished=False)

    selected_ids = set()
    manifest = []
    for episode_id, members in sorted(episodes.items()):
        targets = [row for row in members if not row.get("mistake")]
        final = targets[-1]
        if _action(final).get("type") != "terminate" or not final["reward"].get("success"):
            raise ValueError(f"recovery episode did not finish successfully: {episode_id}")
        for index, anchor in enumerate(targets):
            if anchor["id"] not in diagnoses:
                continue
            previous_id = members[anchor["corrects_step"]]["id"]
            reason = reasons[episode_id] if previous_id in student_ids else "teacher_mistake"
            window = targets[index:index + 2]
            selected_ids.update(row["id"] for row in window)
            manifest.append({
                "episode_id": episode_id,
                "failure_type": reason,
                "student_prefix_steps": sum(row["id"] in student_ids for row in members),
                "mistake_steps": _mistake_steps(members, anchor, student_ids, reason),
                "correction_step": anchor["step_id"],
                "kept_teacher_steps": [row["step_id"] for row in window],
                "diagnosis": diagnoses[anchor["id"]],
                "episode_success": True,
            })

    action_rows = [row for row in action_rows if row["id"] in selected_ids]
    thought_rows = [row for row in thought_rows if row["id"] in selected_ids]
    if len(selected_ids) != len(action_rows) or len(action_rows) != len(thought_rows):
        raise AssertionError("action/thought recovery windows diverged")
    raw_mistake_rows = report.pop("mistake_rows")
    report = {
        **report,
        "raw_mistake_rows": raw_mistake_rows,
        "recovery_anchors": len(manifest),
        "recovery_targets": len(action_rows),
        "ordinary_suffix_rows": report["target_rows"] - len(action_rows),
        "false_completion_corrections": sum("completion claim" in row["diagnosis"] for row in manifest),
        "marked_mistake_steps": sum(len(row["mistake_steps"]) for row in manifest),
        "target_rows": len(action_rows),
        "thought_rows": len(thought_rows),
    }
    return action_rows, thought_rows, manifest, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--name", default="teacher-recovery-v2")
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    images = args.out_dir / args.name / "images"
    outputs = [args.out_dir / f"{args.name}-{suffix}" / "train.jsonl" for suffix in ("action", "thought")]
    if any(path.exists() for path in outputs) or images.exists():
        raise SystemExit(f"refusing to overwrite an existing recovery dataset under {args.out_dir}")

    action_rows, thought_rows, manifest, report = rebuild(args.raw_dir, DIAGNOSES)
    if (len(manifest), len(action_rows), report["false_completion_corrections"]) != (20, 39, 2):
        raise AssertionError(f"unexpected pilot recovery shape: {report}")
    publish(action_rows + thought_rows, images, args.source)
    for rows, path in ((action_rows, outputs[0]), (thought_rows, outputs[1])):
        path.parent.mkdir(parents=True, exist_ok=False)
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    images.parent.joinpath("manifest.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in manifest))
    images.parent.joinpath("report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
