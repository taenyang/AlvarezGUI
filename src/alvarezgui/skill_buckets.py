"""Step-level sampling rules shared by Clean Skills and new AndroidWorld RSI rounds."""
from collections import Counter, defaultdict

# Task families describe what a demonstration exercises, not empirical success rates.
FAMILIES = {
    'cross_app': {'ExpenseAddMultipleFromGallery', 'ExpenseAddMultipleFromMarkor', 'MarkorTranscribeReceipt',
                  'MarkorCreateNoteAndSms', 'TurnOnWifiAndOpenApp', 'MarkorCreateNoteFromClipboard',
                  'MarkorTranscribeVideo', 'RecipeAddMultipleRecipesFromImage',
                  'RecipeAddMultipleRecipesFromMarkor', 'RecipeAddMultipleRecipesFromMarkor2'},
    'messaging': {'SimpleSmsSend', 'SimpleSmsReply', 'SimpleSmsReplyMostRecent'},
    'message_transfer': {'SimpleSmsResend', 'SimpleSmsSendClipboardContent', 'SimpleSmsSendReceivedAddress'},
    'radio_sequence': {'TurnOffWifiAndTurnOnBluetooth'},
    'ordered_objects': {'VlcCreateTwoPlaylists', 'VlcCreatePlaylist', 'MarkorMergeNotes', 'OsmAndTrack',
                        'RetroCreatePlaylist', 'RetroPlayingQueue', 'RetroSavePlaylist'},
    'multi_object': {'ExpenseAddMultiple', 'ExpenseDeleteMultiple', 'ExpenseDeleteMultiple2',
                     'RecipeAddMultipleRecipes', 'RecipeDeleteMultipleRecipes',
                     'RecipeDeleteMultipleRecipesWithNoise', 'MarkorDeleteAllNotes'},
    'constraint_filter': {'RecipeDeleteMultipleRecipesWithConstraint', 'ExpenseDeleteDuplicates',
                          'ExpenseDeleteDuplicates2', 'RecipeDeleteDuplicateRecipes', 'RecipeDeleteDuplicateRecipes2',
                          'MarkorDeleteNewestNote', 'RetroPlaylistDuration', 'RecipeDeleteDuplicateRecipes3'},
    'aggregate': {'SportsTrackerLongestDistanceActivity', 'SportsTrackerTotalDistanceForCategoryOverInterval',
                  'SportsTrackerTotalDurationForCategoryThisWeek', 'SportsTrackerActivitiesCountForWeek',
                  'BrowserMultiply', 'NotesMeetingAttendeeCount', 'NotesRecipeIngredientCount', 'NotesTodoItemCount'},
    'spatial': {'BrowserDraw', 'BrowserMaze', 'SimpleDrawProCreateDrawing', 'OsmAndFavorite', 'OsmAndMarker'},
    'file_editing': {'FilesMoveFile', 'MarkorAddNoteHeader', 'FilesDeleteFile', 'MarkorCreateFolder', 'MarkorCreateNote', 'MarkorDeleteNote',
                     'MarkorEditNote', 'MarkorMoveNote', 'MarkorChangeNoteContent', 'SaveCopyOfReceiptTaskEval'},
    'form_entry': {'ContactsAddContact', 'ContactsNewContactDraft', 'ExpenseAddSingle', 'RecipeAddSingleRecipe', 'ClockTimerEntry'},
    'single_delete': {'ExpenseDeleteSingle', 'RecipeDeleteSingleRecipe', 'RecipeDeleteSingleWithRecipeWithNoise'},
    'device_control': {'ClockStopWatchRunning', 'SystemBluetoothTurnOn', 'SystemBrightnessMax', 'SystemBrightnessMin', 'SystemWifiTurnOn',
                       'SystemWifiTurnOff', 'SystemBluetoothTurnOff', 'CameraTakePhoto', 'CameraTakeVideo', 'OpenAppTaskEval',
                       'AudioRecorderRecordAudio', 'AudioRecorderRecordAudioWithFileName', 'SystemCopyToClipboard'},
    'lookup': {'NotesIsTodo', 'SportsTrackerActivityDuration', 'SportsTrackerActivitiesOnDate'},
}
COMPOSITE = {'cross_app', 'ordered_objects', 'multi_object', 'constraint_filter', 'aggregate',
             'message_transfer', 'radio_sequence'}


def family(task):
    for name, members in FAMILIES.items():
        if task in members:
            return name
    if task.startswith(('SimpleCalendar', 'Tasks')):
        return 'calendar_and_tasks'
    raise ValueError(f'unclassified task: {task}')


def bucket(task, action, tags, recovery):
    """Exactly one sampling bucket, with separate non-exclusive skill tags."""
    if recovery:
        return 'recovery', 'anchored_recovery'
    kind = action['type']
    if kind in ('home', 'wait', 'enter', 'back'):
        return 'basic', 'navigation_or_key'
    if 'answer' in action:
        return 'hard', 'grounded_answer'
    if kind == 'terminate':
        return 'standard', 'completion_check'
    if kind == 'swipe' and 'spatial' not in tags:
        return 'basic', 'list_gesture'
    if COMPOSITE.intersection(tags):
        return 'hard', 'composite_task'
    if task in {'MarkorChangeNoteContent', 'SimpleCalendarAddRepeatingEvent', 'BrowserDraw', 'BrowserMaze'}:
        return 'hard', 'precision_or_sequence'
    if kind == 'tap' and 'device_control' in tags:
        return 'basic', 'device_control'
    return 'standard', 'business_operation'


def annotate_round(dataset, rows):
    """Classify eligible targets only, never teacher notes or history-only mistakes.

    Assembly has already verified the intervention and recovery markers. Replay
    keeps its published skill label, but not a prior round's correction status.
    """
    steps = {s['step_uid']: s for s in dataset.steps}
    by_role = defaultdict(Counter)
    for sample, row in zip(dataset.sampling, rows, strict=True):
        if sample['sample_id'] != row['id']:
            raise ValueError('skill sampling order mismatch')
        role = sample['role']
        if role in ('new_demo', 'new_correction') or 'sft_bucket' not in sample:
            step = steps[sample['step_uid']]
            task = row['group_id']
            action = step['decision']['action']
            tags = {action['type'], family(task)}
            if 'answer' in action:
                tags.add('grounded_answer')
            if step['step_id'] == 0:
                tags.add('entry')
            if role == 'new_correction':
                key, reason = 'correction', 'verified_intervention'
            else:
                recovery = role == 'new_demo' and step['supervision']['kind'] == 'recovery'
                key, reason = bucket(task, action, tags, recovery)
            if key in ('recovery', 'correction'):
                tags.add(key)
            sample['curriculum'] = dict(skills=sorted(tags), reason=reason)
            sample['sft_bucket'] = row['sft_bucket'] = key
        by_role[role][sample['sft_bucket']] += 1
    return {role: dict(counts) for role, counts in by_role.items()}
