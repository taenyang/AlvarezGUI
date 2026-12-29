"""Drive one AndroidWorld task by hand (or by a teacher model) and record an SFT trajectory.

Reads one JSON action per line from stdin and writes the screenshot the policy would see to
`<out>/<task>-<seed>/NNN.png` before each action. The episode is graded by the task's own
is_successful, and rows are kept only when the task is actually solved, so a trajectory that
goes wrong costs nothing but the time spent on it.

    mkfifo /tmp/teach.in
    scripts/teach_android_world.py --env-file var/platform.env --task MarkorCreateFolder \
        --seed 0 --out var/teacher --commands /tmp/teach.in &
    echo '{"type":"swipe","x1":360,"y1":1100,"x2":360,"y2":300,"duration_ms":300}' > /tmp/teach.in
    echo '{"type":"terminate","reason":"done"}' > /tmp/teach.in

`look` saves the current screen to look.png without acting.
A line may also be {"thought": "...", "action": {...}}; the thought is kept with the row.

A step that went wrong is marked by sending `mistake` on the next line: the step just taken keeps its
screenshot but is flagged `mistake: true`, and the step that follows it becomes the correction. Both are
written. Training then sees "this screen, this wrong action, and the action that recovers from it" —
the state a policy actually lands in, which a perfect demonstration never contains.
Every step is appended to `<out>/<task>-<seed>/steps.jsonl` as soon as it runs, so an
interrupted manual session can use --resume to replay legacy steps in a fresh sandbox.
The bench requires a digest-bound look per action. Never replay these in another VM.
"""
import argparse
import dataclasses
import fcntl
import hashlib
import itertools
import json
import os
import shutil
import signal
import sys
import time
import uuid
import warnings
from pathlib import Path
from urllib.parse import unquote, urlsplit

from alvarezgui import working_memory as wm
from alvarezgui.action import validate_action
from alvarezgui.config import Settings
from alvarezgui.teacher_capture import (caret_change, matches_review, match_capture, note_flags,
                                        retry_progress_frame, retry_vlc_loading, transcription_frame)
from alvarezgui.node_agent.android_tasks import default_instruction
from alvarezgui.node_agent.android_world_tasks import runtime_for_task, validate_teacher_action
from alvarezgui.node_agent.teacher_broker import TeacherLease
from alvarezgui.node_agent.factory import runtime_from_settings
from alvarezgui.node_agent.firecracker import FirecrackerAndroidRuntime
from alvarezgui.node_agent.runtime import RuntimeOperationError, SandboxState


def emit(**payload) -> None:
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def observe(runtime, sandbox: str, attempts: int = 4, *, optional: bool = False) -> dict | None:
    """A screenshot, retrying transient runtime errors (adb hiccup, screen bridge 503).

    Losing one of these used to end the session, and at the end of a solved episode it threw the whole
    trajectory away, so every observe retries before giving up.
    """
    for attempt in range(attempts):
        try:
            return runtime.observe(sandbox)
        except RuntimeOperationError as exc:
            # stdout is the command protocol: exactly one response, not one per retry.
            print(f"{sandbox} observe {attempt + 1}/{attempts}: {exc}", file=sys.stderr, flush=True)
            if attempt + 1 == attempts:
                if not optional:
                    emit(event="observe_failed", attempt=attempts, error=str(exc)[:200])
                return None
            time.sleep(2 * (attempt + 1))
    return None


def _is_video_wait(line: str) -> bool:
    try:
        proposed = json.loads(line)
    except json.JSONDecodeError:
        return False
    return (isinstance(proposed, dict) and 'intervention' not in proposed
            and isinstance(proposed.get('action'), dict) and proposed['action'].get('type') == 'wait')


def _freeze_video(runtime, sandbox, observation):
    """Collect a fresh confirmation before freezing; VLC can jump on thaw."""
    if observation.get('foreground_package') != 'org.videolan.vlc':
        runtime.pause(sandbox)
        return observation, None
    first = Path(unquote(urlsplit(observation['image_uri']).path)).read_bytes()
    if not transcription_frame(first):
        runtime.pause(sandbox)
        return observation, None
    second = observe(runtime, sandbox, attempts=1)
    if second is None:
        return None, None
    runtime.pause(sandbox)
    current = Path(unquote(urlsplit(second['image_uri']).path)).read_bytes()
    if (second.get('foreground_package') == 'org.videolan.vlc'
            and match_capture('MarkorTranscribeVideo', first, current, {'type': 'wait'}, intervention=False,
                              foreground_package='org.videolan.vlc') in ('exact', 'vlc_transcription')):
        return observation, second
    return second, None  # A changed word must be shown to the teacher.


def _rewrite_log(log: Path, rows: list[dict]) -> None:
    """Rewrite steps.jsonl so --resume replays the mistake flags too."""
    log.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def main(args) -> int:
    warnings.filterwarnings("ignore")
    env_files = (Path(__file__).resolve().parents[1] / ".env", args.env_file)
    settings = Settings(_env_file=env_files)
    backend = runtime_for_task(args.task)
    emulator = backend == 'emulator'
    if emulator and (args.rootfs is not None or args.resume):
        raise SystemExit('Emulator recording requires a fresh shared lease, not --rootfs/--resume')
    home = getattr(args, 'home_open_app', False)
    if home and (emulator or args.resume or not args.require_capture):
        raise SystemExit('Home/OpenApp requires a fresh frame-bound Firecracker session')
    image = f"android_world:{args.task}:{args.seed}"
    instruction = None if emulator else default_instruction('android_world', image)
    out = args.out / f"{args.task}-{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    sandbox = f"teach-{uuid.uuid4().hex[:12]}"
    episode_uid = f"ep_{uuid.uuid4().hex}"
    rows: list[dict] = []
    log = out / "steps.jsonl"
    replay = [json.loads(x) for x in log.read_text().splitlines() if x.strip()] if args.resume and log.exists() else []
    if replay and replay[0].get("episode_uid"):
        episode_uid = replay[0]["episode_uid"]
    if any('intervention' in row or 'capture' in row for row in replay):
        raise SystemExit('frame-bound recordings cannot be replayed; start a new attempt')
    if not args.resume:
        if (out / "trajectory.jsonl").exists() or log.exists():
            raise SystemExit(f"{out} already has a recording; use --resume or another seed")
        log.unlink(missing_ok=True)
        (out / "trajectory.jsonl").unlink(missing_ok=True)
    def stop_bench(signum, _frame):
        raise SystemExit(128 + signum)  # Unwind through runtime.destroy even during a blocked screenshot.

    # Separate teacher processes otherwise can both see the same free /30 before
    # either publishes its route. Only serialize VM creation, not task setup or steps.
    if emulator:
        runtime = TeacherLease(settings.data_dir, args.task, args.seed)
        sandbox = runtime.sandbox
    else:
        runtime = runtime_from_settings(settings)
        if not isinstance(runtime, FirecrackerAndroidRuntime):
            raise SystemExit('RUNTIME_BACKEND is not firecracker')
        if args.rootfs is not None:
            runtime.config = dataclasses.replace(runtime.config, rootfs_image=args.rootfs.resolve(strict=True))
        runtime.config.state_dir.mkdir(parents=True, exist_ok=True)
        with (runtime.config.state_dir / 'teacher-create.lock').open('a') as guard:
            fcntl.flock(guard, fcntl.LOCK_EX)
            runtime.create(sandbox)
    try:
        if args.commands == Path("-"):
            signal.signal(signal.SIGTERM, stop_bench)
        # Empty expected instruction: tasks whose goal is only decided during setup would fail the
        # runtime's match check, so the goal actually in effect is read back and used for every row.
        if home:
            initialized = runtime.initialize_task(sandbox, 'android_world', image, '', home_open_app=True)
        else:
            initialized = runtime.init if emulator else runtime.initialize_task(sandbox, 'android_world', image, '')
        instruction = initialized.get('instruction') or instruction
        emit(event='ready', task=args.task, seed=args.seed, instruction=instruction, sandbox=sandbox, runtime_backend=backend)
        # A dedicated bench pipe must see EOF if its parent dies. Hand-driven FIFOs
        # stay open across the separate shell commands used to write each action.
        commands = sys.stdin if args.commands == Path("-") else os.fdopen(os.open(args.commands, os.O_RDWR), "r")
        replayed = itertools.chain.from_iterable(
            ([json.dumps({"thought": r.get("thought", ""), "action": json.loads(r["conversations"][1]["content"])})]
             + (["mistake"] if r.get("mistake") else []))
            for r in replay)
        memory = {}
        looked = None
        video_paused = False
        frozen_pair = None
        freeze_video = args.task == 'MarkorTranscribeVideo' and getattr(args, 'require_capture', False)
        for line in itertools.chain(replayed, commands):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line == "quit":
                emit(event="quit")
                return 1
            if line == "mistake":
                if not rows:
                    emit(event="bad_mistake", error="no step to mark")
                    continue
                # Marks the step just taken, so the teacher can judge it after seeing its effect.
                rows[-1]["mistake"] = True
                if len(rows) >= len(replay):  # Mid-replay the log still holds steps rows has not reached.
                    _rewrite_log(log, rows)
                emit(event="mistake", step=rows[-1]["step_id"])
                continue
            is_replay = len(rows) < len(replay)
            if is_replay:
                time.sleep(3)  # Live steps had seconds between them; back-to-back replay taps land mid-transition.
            # Firecracker already retries each screen request four times. A wedged
            # guest needs a fresh sandbox, not another queue of screencap processes.
            # Only a passive wait can start directly from a frozen, double-observed
            # video. Resuming *before* committing the wait lets VLC catch up to
            # wall time and drops the word the teacher has just read.
            frozen_wait = _is_video_wait(line) if video_paused and frozen_pair else False
            if video_paused and not frozen_wait:
                runtime.resume(sandbox)
                video_paused = False
            if frozen_wait:
                health = runtime.health(sandbox)
                if not health.healthy or health.sandbox_id != sandbox or health.state != SandboxState.PAUSED:
                    raise RuntimeOperationError('video sandbox no longer frozen')
                observation = frozen_pair
            elif emulator and line == 'look':
                observation = runtime.look()  # Freeze guest while the teacher considers the proposal.
            else:
                observation = observe(runtime, sandbox, attempts=2 if args.commands == Path('-') else 4)
                if (freeze_video and line == 'look' and observation is not None
                        and observation.get('foreground_package') in (None, 'org.videolan.vlc')):
                    # Android's immersive-mode prompt can temporarily hide the resumed package.
                    observation, frozen_pair = _freeze_video(runtime, sandbox, observation)
                    video_paused = observation is not None
            if observation is None:
                continue  # No screenshot, so no row to record; the teacher can look again.
            source = urlsplit(observation["image_uri"])
            frame = out / ("look.png" if line == "look" else f"{len(rows):03d}.png")
            shutil.copyfile(unquote(source.path), frame)
            if line == "look":
                looked = (len(rows), hashlib.sha256(frame.read_bytes()).hexdigest(), observation.get('foreground_package'))
                emit(event="look", step=len(rows), frame=str(frame))
                continue
            try:
                action = json.loads(line)
            except json.JSONDecodeError as exc:
                emit(event="bad_json", error=str(exc), frame=str(frame))
                continue
            update = profile = None
            thought = ""
            intervention = capture = None
            viewed, looked = looked, None  # A look authorizes at most one proposal.
            bound = isinstance(action, dict) and 'action' in action and 'input_sha256' in action
            if getattr(args, 'require_capture', False) and (not bound or action.get('input_step') != len(rows)):
                emit(event='stale_frame', step=len(rows))
                continue
            if isinstance(action, dict) and "action" in action:
                if 'memory' in action or 'memory_update' in action:
                    if not bound or action.get('memory') != memory or not isinstance(action.get('memory_update'), dict):
                        emit(event='stale_frame', step=len(rows))
                        continue
                    update = action['memory_update']
                    profile = action.get('memory_profile')
                intervention = action.get("intervention")
                expected = action.get('input_sha256')
                thought, action = action.get("thought", ""), action["action"]
            try:
                if home and isinstance(action, dict) and action.get('type') == 'open_app':
                    action = validate_action(action, allow_open_app=True)
                else:
                    action = validate_teacher_action(action, instruction)
                if update is not None:
                    wm.validate_profile(wm.FORMAT, profile)
                    next_memory = wm.apply(memory, update, profile=profile)
                if bound or intervention is not None:
                    original = (out / 'look.png').read_bytes() if viewed else b''
                    digest = hashlib.sha256(original).hexdigest()
                    if (is_replay or not viewed or viewed[:2] != (len(rows), digest)
                            or (bound and expected != digest)
                            or (intervention is not None and (not isinstance(intervention, dict)
                                                           or intervention.get('frame_sha256') != digest))):
                        emit(event='stale_frame', step=len(rows))
                        continue
                    current = frame.read_bytes()
                    # A text caret may blink during inference. Retry observations only;
                    # never resend the proposed input or ignore changed text pixels.
                    # For ordinary Firecracker demonstrations retry a changing frame
                    # (including blinking carets) without relaxing the pixel comparison.
                    retry_caret = (not emulator and intervention is None and current != original
                                   and caret_change(original, current)) or args.task in {
                        'MarkorAddNoteHeader', 'MarkorChangeNoteContent', 'SystemCopyToClipboard',
                        'SimpleSmsSend', 'SimpleSmsReply', 'SimpleSmsReplyMostRecent', 'SimpleSmsResend',
                        'SimpleSmsSendClipboardContent', 'SimpleSmsSendReceivedAddress', 'MarkorCreateNoteAndSms',
                    }
                    match = None
                    for attempt in range(4):
                        if attempt:
                            time.sleep(0.25)
                            observation = observe(runtime, sandbox, attempts=1, optional=True)
                            if observation is None:
                                break
                            current = Path(unquote(urlsplit(observation['image_uri']).path)).read_bytes()
                        if observation.get('foreground_package') != viewed[2]:
                            break
                        match = match_capture(args.task, original, current, action, intervention=intervention is not None,
                                              foreground_package=observation.get('foreground_package'))
                        if match == 'vlc_playlist_loading' and not attempt:
                            # Confirm the screen again before acting, not just a pair of
                            # screenshots spanning a long model request. Never retry the action.
                            match = None
                            continue
                        if match or attempt == 3:
                            break
                        if not emulator and intervention is None and retry_progress_frame(
                                args.task, original, current, viewed[2], action):
                            continue  # re-observe only; never execute against an unmatched frame
                        if not retry_caret and (emulator or (intervention is not None and args.task != 'VlcCreatePlaylist')
                                                or not retry_vlc_loading(args.task, original, current, viewed[2])):
                            break
                    if not match:
                        emit(event='stale_frame', step=len(rows), action_type=action.get('type'), rechecks=attempt)
                        continue
                    execution_hash = hashlib.sha256(current).hexdigest()
                    capture = dict(step_id=len(rows), input_sha256=digest, execution_sha256=execution_hash,
                                   match=match, flags=note_flags(thought, action))
                    if frozen_wait:
                        capture['frozen_wait'] = True
                    if current != original:
                        frame.with_suffix('.execution.png').write_bytes(current)
                        if intervention is not None:
                            intervention['execution_frame_sha256'] = execution_hash
                    # The numbered file initially holds the FIRST execution capture.
                    # A retry may match the original exactly even when that file does not.
                    frame.write_bytes(original)
                if frozen_wait:
                    runtime.resume(sandbox)
                    video_paused = False
                    frozen_pair = None
                result = runtime.execute(sandbox, action)
            except (RuntimeOperationError, ValueError) as exc:
                # A transient adb failure, or an action the schema rejects (a coordinate outside 0..999),
                # used to end the session and lose the episode; the step simply did not happen, so report
                # it and let the teacher look and retry. The error names the exact terminate correction.
                if emulator and isinstance(exc, RuntimeOperationError):
                    emit(event='runtime_failed', step=len(rows), error=str(exc)[:300])
                    return 1
                emit(event="action_failed", step=len(rows), error=str(exc)[:300], frame=str(frame))
                continue
            reward = result["reward"]
            rows.append({
                "id": f"{args.task}:{args.seed}:{len(rows)}", "episode_uid": episode_uid,
                "episode_id": f"{args.task}:{args.seed}", "group_id": args.task, "step_id": len(rows),
                'runtime_backend': backend,
                "image": str(frame.resolve()), "foreground_package": observation.get("foreground_package"),
                "conversations": [
                    {"role": "user", "content": instruction},
                    {"role": "assistant", "content": json.dumps(action, separators=(",", ":"))},
                ],
                "reward": reward, "done": result["done"], "app_image": image, "thought": thought,
                **({'memory_profile': profile} if profile else {}),
                **({'memory': memory, 'memory_update': update} if update is not None else {}),
                **({'capture': capture} if capture is not None else {}),
                **({"intervention": intervention} if intervention is not None else {}),
                # A correction: the recovery the teacher chose after marking the previous step wrong.
                **({"corrects_step": rows[-1]["step_id"]} if rows and rows[-1].get("mistake") else {}),
            })
            if update is not None and not reward.get('invalid_action'):
                memory = next_memory
            if not is_replay:
                with log.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
            emit(event="replay" if is_replay else "step", step=len(rows) - 1, frame=str(frame), action=action,
                 invalid=bool(reward.get("invalid_action")), done=result["done"],
                 reward=reward.get("total"), success=reward.get("success"))
            if result["done"]:
                break
        else:
            return 1  # Driver disconnected, not a terminal action. Release the VM without another screenshot.
        # A trajectory whose last step is a marked mistake has no correction after it; drop that tail so
        # the file never ends on a wrong action.
        while rows and rows[-1].get("mistake"):
            rows.pop()
        solved = bool(rows and rows[-1]["reward"].get("success"))
        final = observe(runtime, sandbox, attempts=1, optional=True)
        if final is not None:  # Only a picture for the record; never worth losing the trajectory over.
            shutil.copyfile(unquote(urlsplit(final["image_uri"]).path), out / "final.png")
        if solved and not all((r.get("intervention") or {}).get("actor") == "student" for r in rows):
            # Student-only successes are not demonstrations; keep steps.jsonl for diagnosis.
            (out / "trajectory.jsonl").write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        with (args.out / "episodes.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"task": args.task, "seed": args.seed, "solved": solved, "steps": len(rows),
                                "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}) + "\n")
        emit(event="finished", solved=solved, steps=len(rows),
             mistakes=sum(1 for row in rows if row.get("mistake")),
             saved=str(out / "trajectory.jsonl") if (out / "trajectory.jsonl").is_file() else None)
        return 0 if solved else 1
    finally:
        runtime.destroy(sandbox)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--commands", type=Path, required=True, help="FIFO or - for the bench's stdin pipe")
    parser.add_argument("--rootfs", type=Path)
    parser.add_argument('--require-capture', action='store_true', help='require the step and frame digest from look')
    parser.add_argument('--home-open-app', action='store_true', help='fresh Home start with open_app enabled')
    parser.add_argument("--resume", action="store_true", help="replay legacy unbound steps only")
    args = parser.parse_args()
    if args.require_capture and args.resume:
        parser.error('bound attempts cannot be resumed')
    raise SystemExit(main(args))
