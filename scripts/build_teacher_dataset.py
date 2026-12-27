"""Turn recorded teacher trajectories into an SFT dataset, keeping the recoveries.

Two things make this different from reading `trajectory.jsonl` directly:

* **Mistake steps are never training targets.** A step the teacher marked `mistake` stays in the
  episode's *history*, so the row after it is trained as "this is how you recover from that", but the
  mistake itself is dropped from the targets. Imitating it would teach the behaviour it exists to fix.
* **Incomplete trajectories are dropped.** An episode that does not end in `terminate` teaches
  "stop halfway"; 88 of the 217 episodes in the previous dataset had that shape.

Both output formats are written (same steps, differing only in the target), so a thought/action
comparison stays controlled. Thought rows are only written if every kept step has one.

    scripts/build_teacher_dataset.py TEACHER_DIR OUT_DIR [--steps 8] [--allow-unfinished] \
        [--images /home/alvarez-datasets/NAME/images] --source opus-teacher

``--images`` copies every screenshot there and rewrites ``image``: H800 staging only syncs paths under
``/home/alvarez-datasets``. Each row also gets ``source`` and ``screen`` (read from the PNG) so mixed
datasets can be filtered by origin and resolution.
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import unicodedata
from collections import defaultdict
from pathlib import Path

from alvarezgui.node_agent.android_world_tasks import validate_teacher_action
from alvarezgui import working_memory as wm
from alvarezgui.teacher_capture import verify_captures
from alvarezgui.policy_output import MAX_HISTORY, THOUGHT_MAX_WORDS, parse_policy_output, policy_instruction


# Typographic punctuation mapped before the NFKD fold below: U+2019 and friends have no decomposition,
# so "ignore" would delete them outright and turn "I’ll" into "Ill".
_PUNCTUATION = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                              "–": "-", "—": "-", "…": "...", "→": "->", "≈": "~", "×": "x"})


def fold(thought: str) -> str:
    """ASCII thought text. Teachers differ in punctuation style (one model wrote 213 curly apostrophes,
    another 4), and a mixed dataset would teach the student both. Only thoughts are folded: ``text``
    actions are typed into real fields and must stay literal."""
    return unicodedata.normalize("NFKD", thought.translate(_PUNCTUATION)).encode("ascii", "ignore").decode()


def load(teacher_dir: Path) -> dict[str, list[dict]]:
    """Every `<task>-<seed>/trajectory.jsonl` under ``teacher_dir``, grouped by episode."""
    episodes: dict[str, list[dict]] = defaultdict(list)
    for path in sorted(teacher_dir.glob("*/trajectory.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                episodes[row["episode_id"]].append(row)
    for members in episodes.values():
        members.sort(key=lambda row: row["step_id"])
    return episodes


def build(episodes: dict[str, list[dict]], steps: int, allow_unfinished: bool,
          max_episode_steps: int | None = None, max_task_rows: int | None = None, *, preserve_thought: bool = False, memory_protocol: bool = False
          ) -> tuple[list[dict], list[dict], dict]:
    if not 1 <= steps <= MAX_HISTORY:
        raise ValueError(f"--steps must be in 1..{MAX_HISTORY}")
    if max_episode_steps is not None and max_episode_steps < 1:
        raise ValueError("--max-episode-steps must be positive")
    if max_task_rows is not None and max_task_rows < 1:
        raise ValueError("--max-task-rows must be positive")
    if memory_protocol and steps != wm.WINDOW:
        raise ValueError('memory protocol requires 16 history steps')
    fmt_thought = wm.FORMAT if memory_protocol else 'thought-action-v1'
    word_limit = wm.WORDS if memory_protocol else THOUGHT_MAX_WORDS
    normalize = str if preserve_thought or memory_protocol else fold
    action_rows: list[dict] = []
    thought_rows: list[dict] = []
    task_rows: defaultdict[str, int] = defaultdict(int)
    report = {"episodes": 0, "dropped_unfinished": 0, "dropped_overlong": 0,
              "dropped_task_cap": 0, "target_rows": 0, "mistake_rows": 0,
              "correction_rows": 0, "history_steps": steps,
              "max_episode_steps": max_episode_steps, "max_task_rows": max_task_rows}

    def supervised(row):
        return not row.get("mistake") and (row.get("intervention") or {}).get("actor") != "student"

    for members in episodes.values():
        verify_captures(members)
        targets = [row for row in members if supervised(row)]
        if not targets:
            continue
        last = json.loads(targets[-1]["conversations"][-1]["content"])
        if last.get("type") != "terminate" and not allow_unfinished:
            report["dropped_unfinished"] += 1
            continue
        if max_episode_steps is not None and len(members) > max_episode_steps:
            report["dropped_overlong"] += 1
            continue
        task = members[0].get("group_id") or members[0]["episode_id"].rsplit(":", 1)[0]
        # Cap by whole episodes: a truncated trajectory would remove its successful termination.
        if max_task_rows is not None and task_rows[task] + len(targets) > max_task_rows:
            report["dropped_task_cap"] += 1
            continue
        task_rows[task] += len(targets)
        report["episodes"] += 1
        report["mistake_rows"] += sum(bool(row.get("mistake")) for row in members)
        report["student_rows"] = report.get("student_rows", 0) + sum(
            (row.get("intervention") or {}).get("actor") == "student" for row in members)

        # History spans every step that really happened, mistakes included: that is the screen state a
        # policy lands in after a wrong tap, and the reason the correction row is worth training on.
        actions = [json.loads(row["conversations"][-1]["content"]) for row in members]
        memory = {}
        profile = members[0].get('memory_profile')
        wm.validate_profile(fmt_thought, profile)
        for index, row in enumerate(members):
            if row.get('memory_profile') != profile:
                raise ValueError('inconsistent recorded memory profile')
            before = memory
            if memory_protocol:
                if row.get('step_id') != index or row.get('memory') != before or not row.get('thought', '').strip():
                    raise ValueError('missing or inconsistent recorded memory')
                memory = wm.apply(before, row.get('memory_update'), profile=profile)
            elif 'memory_update' in row or 'memory' in row:
                raise ValueError('memory rows cannot be exported as v1')
            if not supervised(row):
                continue
            if row.get("corrects_step") is not None:
                report["correction_rows"] += 1
            instruction = row.get("instruction", row["conversations"][-2]["content"])
            try:
                validate_teacher_action(actions[index], instruction)
            except ValueError as exc:
                raise ValueError(f"{row['id']}: {exc}") from exc
            window = range(max(0, index - steps), index)
            plain = [actions[i] for i in window]
            rich = [{**actions[i], **({"thought": normalize(members[i]["thought"].strip())}
                                      if (members[i].get("thought") or "").strip() else {})} for i in window]
            thought = normalize((row.get("thought") or "").strip())
            if len(thought.split()) > word_limit:  # The prompt promises a short thought; so must the targets.
                raise ValueError(f"{row['id']}: thought exceeds {word_limit} words")
            for out, fmt, history, content in (
                (action_rows, "action-v1", plain, actions[index]),
                (thought_rows, fmt_thought, rich, {"thought": thought,
                    **({'memory_update': wm.target_update(row['memory_update'], profile)} if memory_protocol else {}),
                    **actions[index]} if thought else None),
            ):
                if content is None:
                    continue
                if fmt == wm.FORMAT and profile in wm.V4:
                    content = wm.v4_target(before, content, profile)
                text = json.dumps(content, separators=(",", ":"), ensure_ascii=False)
                parse_policy_output(text, fmt, memory_profile=profile if fmt == wm.FORMAT else None)
                out.append({key: value for key, value in row.items() if key not in ("mistake", "corrects_step", "intervention", "capture", "sft_weight", "foreground_package", "episode_uid", "memory", "memory_update", "memory_profile")}
                           | {"output_format": fmt, "instruction": instruction, "history": history,
                              **({"thought": thought} if fmt == fmt_thought else {}),
                              **({'memory_profile': profile} if fmt == wm.FORMAT and profile else {}),
                              **({'memory': before} if fmt == wm.FORMAT else {}),
                              "history_steps": steps,
                              "conversations": [
                                  {"role": "user", "content": policy_instruction(
                                      instruction, fmt, history, memory=before,
                                      memory_profile=profile if fmt == wm.FORMAT else None)},
                                  {"role": "assistant", "content": text}]})

    report["target_rows"] = len(action_rows)
    report["thought_rows"] = len(thought_rows)
    return action_rows, thought_rows, report


def png_size(path: Path) -> str:
    """``WxH`` from the PNG IHDR chunk (bytes 16..24), without decoding the image."""
    with path.open("rb") as f:
        header = f.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path} is not a PNG")
    width, height = struct.unpack(">II", header[16:24])
    return f"{width}x{height}"


def publish(rows: list[dict], images: Path | None, source: str) -> None:
    """Tag rows with source/screen and, with ``images``, copy screenshots there and point rows at the copies.

    The action and thought files hold the same steps, so one copy per screenshot serves both."""
    for row in rows:
        original = Path(row["image"])
        row.setdefault("source", source)
        row["screen"] = png_size(original)
        if images is not None:
            target = images / f"{row['episode_id'].replace(':', '-')}-{row['step_id']:03d}.png"
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(original, target)
            row["image"] = str(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("teacher_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--name", default="teacher-v2")
    parser.add_argument("--steps", type=int)
    parser.add_argument('--memory', action='store_true', help='export recorded v2 memory with 16 steps')
    parser.add_argument("--allow-unfinished", action="store_true",
                        help="keep episodes that do not end in terminate (they teach stopping halfway)")
    parser.add_argument("--max-episode-steps", type=int,
                        help="drop whole episodes longer than this; never truncate them")
    parser.add_argument("--max-task-rows", type=int,
                        help="per-task training-row cap, applied to whole episodes in input order")
    parser.add_argument("--images", type=Path, help="copy screenshots here (under /home/alvarez-datasets for H800)")
    # Required, not defaulted: a wrong source tag is silent and unrecoverable once datasets are mixed,
    # and it is the only record of which teacher produced a row.
    parser.add_argument("--source", required=True, help="teacher that recorded these traces, e.g. opus-teacher")
    args = parser.parse_args()
    action_rows, thought_rows, report = build(
        load(args.teacher_dir), args.steps if args.steps is not None else (wm.WINDOW if args.memory else 8),
        args.allow_unfinished, memory_protocol=args.memory,
        max_episode_steps=args.max_episode_steps, max_task_rows=args.max_task_rows,
    )
    if args.memory:
        action_rows = []
    publish(action_rows + thought_rows, args.images, args.source)
    for suffix, out in (("action", action_rows), ("thought", thought_rows)):
        if not out:
            continue
        path = args.out_dir / f"{args.name}-{suffix}" / "train.jsonl"
        if path.exists():
            raise SystemExit(f"{path} already exists")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in out), encoding="utf-8")
        print(path)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
