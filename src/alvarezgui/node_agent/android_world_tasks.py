"""android_world tasks: app_image `android_world:<TaskName>:<seed>`, graded by the task's own is_successful."""

from __future__ import annotations

import functools
import json
import random
import re
import threading
from pathlib import Path
from typing import Any

# Device-backed tasks use the official Docker/Emulator runtime. Firecracker rejects them.
DOCKER_TASKS = frozenset({
    "CameraTakePhoto", "CameraTakeVideo",
    "SimpleSmsReply", "SimpleSmsReplyMostRecent", "SimpleSmsResend", "SimpleSmsSend",
    "SimpleSmsSendClipboardContent", "SimpleSmsSendReceivedAddress", "MarkorCreateNoteAndSms",
    # Radio tasks: Firecracker sandboxes have no radio hardware ("turn on" only writes settings/global),
    # the official emulator has a real virtual radio, so they run and grade here instead.
    "SystemBluetoothTurnOff", "SystemWifiTurnOff", "TurnOffWifiAndTurnOnBluetooth",
    # Formal eval seed asks for the camera; Firecracker has no camera device, the app never starts.
    "OpenAppTaskEval", "TurnOnWifiAndOpenApp",
})


@functools.cache
def task_registry() -> dict[str, Any]:
    from android_world import registry

    return dict(registry.TaskRegistry().get_registry(registry.TaskRegistry.ANDROID_WORLD_FAMILY))


def supported_tasks() -> list[str]:
    return sorted(task_registry())


# Upstream Android World task names, hard-coded so the control plane can list task sets without
# importing android_world (about 0.6 s and 60+ packages). The worker checks these against the real
# registry when it resolves a task.
SUPPORTED_TASKS = (
    "AudioRecorderRecordAudio", "AudioRecorderRecordAudioWithFileName",
    "BrowserDraw", "BrowserMaze", "BrowserMultiply",
    "CameraTakePhoto", "CameraTakeVideo",
    "ClockStopWatchPausedVerify", "ClockStopWatchRunning", "ClockTimerEntry",
    "ContactsAddContact", "ContactsNewContactDraft",
    "ExpenseAddMultiple", "ExpenseAddMultipleFromGallery", "ExpenseAddMultipleFromMarkor", "ExpenseAddSingle",
    "ExpenseDeleteDuplicates", "ExpenseDeleteDuplicates2", "ExpenseDeleteMultiple", "ExpenseDeleteMultiple2",
    "ExpenseDeleteSingle", "FilesDeleteFile", "FilesMoveFile",
    "MarkorAddNoteHeader", "MarkorChangeNoteContent", "MarkorCreateFolder", "MarkorCreateNote",
    "MarkorCreateNoteAndSms", "MarkorCreateNoteFromClipboard", "MarkorDeleteAllNotes", "MarkorDeleteNewestNote", "MarkorDeleteNote", "MarkorEditNote", "MarkorMergeNotes",
    "MarkorMoveNote", "MarkorTranscribeReceipt", "MarkorTranscribeVideo",
    "NotesIsTodo", "NotesMeetingAttendeeCount", "NotesRecipeIngredientCount", "NotesTodoItemCount",
    "OpenAppTaskEval", "OsmAndFavorite", "OsmAndMarker", "OsmAndTrack",
    "RecipeAddMultipleRecipes", "RecipeAddMultipleRecipesFromImage", "RecipeAddMultipleRecipesFromMarkor",
    "RecipeAddMultipleRecipesFromMarkor2", "RecipeAddSingleRecipe", "RecipeDeleteDuplicateRecipes",
    "RecipeDeleteDuplicateRecipes2", "RecipeDeleteDuplicateRecipes3", "RecipeDeleteMultipleRecipes",
    "RecipeDeleteMultipleRecipesWithConstraint", "RecipeDeleteMultipleRecipesWithNoise",
    "RecipeDeleteSingleRecipe", "RecipeDeleteSingleWithRecipeWithNoise",
    "RetroCreatePlaylist", "RetroPlayingQueue", "RetroPlaylistDuration", "RetroSavePlaylist",
    "SaveCopyOfReceiptTaskEval", "SimpleDrawProCreateDrawing",
    "SimpleCalendarAddOneEvent", "SimpleCalendarAddOneEventInTwoWeeks", "SimpleCalendarAddOneEventRelativeDay",
    "SimpleCalendarAddOneEventTomorrow", "SimpleCalendarAddRepeatingEvent", "SimpleCalendarDeleteEvents",
    "SimpleCalendarDeleteEventsOnRelativeDay", "SimpleCalendarDeleteOneEvent",
    "SimpleCalendarAnyEventsOnDate", "SimpleCalendarEventOnDateAtTime", "SimpleCalendarEventsInNextWeek",
    "SimpleCalendarEventsInTimeRange", "SimpleCalendarEventsOnDate", "SimpleCalendarFirstEventAfterStartTime",
    "SimpleCalendarLocationOfEvent", "SimpleCalendarNextEvent", "SimpleCalendarNextMeetingWithPerson",
    "SimpleSmsReply", "SimpleSmsReplyMostRecent", "SimpleSmsResend", "SimpleSmsSend",
    "SimpleSmsSendClipboardContent", "SimpleSmsSendReceivedAddress",
    "SportsTrackerActivitiesCountForWeek", "SportsTrackerActivitiesOnDate", "SportsTrackerActivityDuration",
    "SportsTrackerLongestDistanceActivity", "SportsTrackerTotalDistanceForCategoryOverInterval",
    "SportsTrackerTotalDurationForCategoryThisWeek",
    "SystemBluetoothTurnOff", "SystemBluetoothTurnOffVerify", "SystemBluetoothTurnOn", "SystemBluetoothTurnOnVerify",
    "SystemBrightnessMax", "SystemBrightnessMaxVerify", "SystemBrightnessMin", "SystemBrightnessMinVerify",
    "SystemCopyToClipboard", "SystemWifiTurnOff", "SystemWifiTurnOffVerify", "SystemWifiTurnOn", "SystemWifiTurnOnVerify",
    "TasksCompletedTasksForDate", "TasksDueNextWeek", "TasksDueOnDate", "TasksHighPriorityTasks",
    "TasksHighPriorityTasksDueOnDate", "TasksIncompleteTasksOnDate",
    "TurnOffWifiAndTurnOnBluetooth", "TurnOnWifiAndOpenApp", "VlcCreatePlaylist", "VlcCreateTwoPlaylists",
)
# Seeds split by range so a task's training and evaluation parameters never coincide.
TRAIN_SEEDS = range(0, 1000)
EVAL_SEEDS = range(1_000_000, 1_001_000)


def parse_app_image(app_image: str) -> tuple[str, int] | None:
    match = re.fullmatch(r"android_world:([A-Za-z0-9]+):(\d{1,9})", app_image)
    if match is None or match.group(1) not in SUPPORTED_TASKS:
        return None
    return match.group(1), int(match.group(2))


# Upstream calls the random module from many files. Give each setup thread its own Random instance
# instead of serializing device I/O behind a process-wide lock. ponytail: a small compatibility shim
# avoids forking upstream; drop it if upstream accepts an explicit RNG.
_THREAD_RANDOM = threading.local()
_RANDOM_METHODS = (
    "seed", "random", "getstate", "setstate", "getrandbits", "randrange", "randint", "choice",
    "choices", "shuffle", "sample", "uniform", "randbytes", "triangular", "betavariate",
    "expovariate", "gammavariate", "gauss", "lognormvariate", "normalvariate", "vonmisesvariate",
    "paretovariate", "weibullvariate",
)


def _thread_random() -> random.Random:
    try:
        return _THREAD_RANDOM.value
    except AttributeError:
        _THREAD_RANDOM.value = random.Random()
        return _THREAD_RANDOM.value


if not getattr(random, "_alvarez_thread_local", False):
    for _name in _RANDOM_METHODS:
        setattr(random, _name,
                lambda *args, _name=_name, **kwargs: getattr(_thread_random(), _name)(*args, **kwargs))
    random._alvarez_thread_local = True


def instantiate(name: str, seed: int, *, env: Any = None) -> Any:
    from android_world import suite_utils

    previous = random.getstate()
    try:
        # Upstream uses wall-clock seconds as the folder name. Supply the task parameter
        # explicitly so the controller and worker still agree when runs are hours apart.
        params = {"folder_name": f"folder_{seed}", "seed": seed} if name == "MarkorCreateFolder" else None
        if name == "RecipeDeleteMultipleRecipesWithConstraint":
            # Upstream may decrement the target count to zero for rare ingredients, making termination
            # an immediate success. Resample the same seeded generator until there is a real target.
            random.seed(seed)
            for _ in range(100):
                params = task_registry()[name].generate_random_params()
                if params["row_objects"]:
                    break
            else:
                raise RuntimeError("could not generate a non-empty constrained recipe task")
            params["seed"] = seed
        task = suite_utils._instantiate_task(task_registry()[name], params=params, seed=seed)
        if env is not None:
            # InformationRetrieval may reword dates while initializing. Its resulting goal is
            # authoritative; the caller persists it before the policy sees the first screenshot.
            task.initialize_task(env)
        return task
    finally:
        random.setstate(previous)


# Goals captured from initialized sandboxes by scripts/check_android_world_eval.py at
# EVAL_SEEDS.start, so an evaluation needs neither android_world nor a device to build its
# prompt. Only preflighted tasks are in the file, and only those enter the formal eval sets.
EVAL_GOALS: dict[str, str] = json.loads(
    (Path(__file__).with_name("android_world_eval_goals.json")).read_text(encoding="utf-8")
)


def instantiate_docker(name: str, seed: int) -> Any:
    """Match the official HTTP server's suite-seeded task instance."""
    from android_world import suite_utils

    return suite_utils.create_suite(task_registry(), n_task_combinations=1, seed=seed)[name][0]


def instruction(name: str, seed: int) -> str:
    if seed == EVAL_SEEDS.start and name in EVAL_GOALS:
        return format_instruction(EVAL_GOALS[name])
    task = instantiate_docker(name, seed) if name in DOCKER_TASKS else instantiate(name, seed)
    return format_instruction(task.goal)


def format_instruction(goal: str) -> str:
    return (
        f"{goal}\n"
        "Tap/swipe coordinates are normalized 0..999 over the whole screenshot. "
        # The shared action-v1 suffix stays the legacy text; these extras are android_world-only.
        'Besides the actions below you may also use {"type":"home"}, {"type":"enter"}, and '
        '{"type":"long_press","x":integer,"y":integer}. '
        'When the task asks a question, finish with {"type":"terminate","reason":"done","answer":"..."}.'
    )


def validate_teacher_action(action: dict[str, Any], instruction: str) -> dict[str, Any]:
    """Reject teacher terminations that would supervise an invalid output contract."""
    from alvarezgui.action import validate_action

    action = validate_action(action)
    if action["type"] != "terminate":
        return action
    if action["reason"] != "done":
        raise ValueError('terminate requires reason="done"; put completion details in thought '
                         'and any textual answer in "answer"')
    goal = instruction.split("\n", 1)[0]
    if re.search(r"\b(answer|respond)\b", goal, re.IGNORECASE) and not (action.get("answer") or "").strip():
        raise ValueError('this question requires a non-empty answer; use '
                         '{"type":"terminate","reason":"done","answer":"..."}')
    return action


def _tasks(names, seeds) -> list[dict[str, str]]:
    return [{"task_type": "android_world", "app_image": f"android_world:{name}:{seed}"}
            for seed in seeds for name in names]


# Official no-op tasks: initialization already satisfies the goal. They measure whether the policy
# avoids unnecessary actions, so keep them in an independent eval set and out of RL training.
NOOP_EVAL_TASKS = frozenset({
    "ClockStopWatchPausedVerify",
    "SystemBluetoothTurnOffVerify", "SystemBluetoothTurnOnVerify",
    "SystemBrightnessMaxVerify", "SystemBrightnessMinVerify",
    "SystemWifiTurnOffVerify", "SystemWifiTurnOnVerify",
})

# Preflighted tasks keep their position in SUPPORTED_TASKS, so A/B membership is stable as
# candidates are added. The operation-only train/eval split does not include no-op tasks.
_GRADEABLE = [
    name for name in SUPPORTED_TASKS
    if name in EVAL_GOALS and name not in NOOP_EVAL_TASKS and name not in DOCKER_TASKS
]
_DOCKER_GRADEABLE = [name for name in SUPPORTED_TASKS if name in DOCKER_TASKS and name in EVAL_GOALS]

EASY_TASKS = frozenset({
    "AudioRecorderRecordAudio", "ExpenseAddSingle", "ExpenseDeleteDuplicates", "ExpenseDeleteSingle",
    "MarkorAddNoteHeader", "MarkorChangeNoteContent", "MarkorCreateFolder", "MarkorDeleteNewestNote",
    "MarkorDeleteNote", "MarkorEditNote", "RecipeDeleteDuplicateRecipes", "RecipeDeleteSingleRecipe",
    "SimpleCalendarDeleteEventsOnRelativeDay", "SimpleCalendarDeleteOneEvent", "SystemBluetoothTurnOn",
    "SystemBrightnessMax", "SystemBrightnessMin", "SystemWifiTurnOn",
})


def is_formal_eval_image(image: str) -> bool:
    parsed = parse_app_image(image)
    return parsed is not None and parsed[0] in EVAL_GOALS and image == f"android_world:{parsed[0]}:{EVAL_SEEDS.start}"


TASK_SETS: dict[str, dict] = {
    "android_world-train": {"label": "Android World 训练", "purpose": "train",
                            "tasks": _tasks(_GRADEABLE, TRAIN_SEEDS[:1])},
    "android_world-eval": {"label": "Android World 评测", "purpose": "eval",
                           "tasks": _tasks(_GRADEABLE, EVAL_SEEDS[:1])},
    "android_world-docker-emulator-train": {
        "label": "Android World Docker Emulator 训练", "purpose": "train",
        "tasks": _tasks(_DOCKER_GRADEABLE, TRAIN_SEEDS[:1]),
    },
    "android_world-docker-emulator-eval": {
        "label": "Android World Docker Emulator 评测", "purpose": "eval",
        "tasks": _tasks(_DOCKER_GRADEABLE, EVAL_SEEDS[:1]),
    },
    "android_world-eval-noop": {"label": "Android World 评测（无需操作）", "purpose": "eval",
                                "tasks": _tasks([name for name in SUPPORTED_TASKS
                                                 if name in NOOP_EVAL_TASKS and name in EVAL_GOALS],
                                                EVAL_SEEDS[:1])},
    # Fast signal while the full set scores 0: upstream complexity <= 1.2 and an action to take, not a
    # question to answer (those need an exact typed answer). A subset of android_world-eval, same seed.
    "android_world-eval-easy": {"label": "Android World 评测（简单题）", "purpose": "eval",
                                "tasks": _tasks([name for name in _GRADEABLE if name in EASY_TASKS], EVAL_SEEDS[:1])},
}
