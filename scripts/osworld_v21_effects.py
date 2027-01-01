"""Read-only observations for five pinned WAIT graders. Never run a grader here."""
from contextlib import contextmanager
import hashlib
from pathlib import Path
import re
import sys
import time

# Target in the disposable guest, filename already fetched by the official
# evaluator, and entry points that may export to that target.
TARGETS = {
    '003': ('Desktop/weather_of_hongkong.pptx', 'res.pptx', ()),
    '004': ('Desktop/stanford-nlp-seminar-talk-v2.pptx', 'stanford-nlp-seminar-talk-v2.pptx', ()),
    '053': ('Videos/hogwarts_legacy_spiders_masked.mp4', 'task053_hogwarts_legacy_spiders_masked.mp4', ('shotcut',)),
    '054': ('Pictures/group_photo_2022_modified.jpg', 'group_photo_2022_modified.jpg', ('gimp',)),
    '061': ('Pictures/IMG_7318_edited.jpg', 'IMG_7318_edited.jpg', ('darktable', 'gimp')),
}
INPUTS = {'003': 'task_003/weather_hongkong.pptx', '004': 'task_004/stanford-nlp-seminar-talk-v2_2.pptx'}


def sample(env, task):
    path = '/home/user/' + TARGETS[task][0]
    result = env.controller.execute_python_command(
        'import hashlib; from pathlib import Path; '
        f'p = Path({path!r}); print(hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "missing")')
    value = (result or {}).get('output', '').strip()
    if value == 'missing':
        return None
    if not re.fullmatch('[0-9a-f]{64}', value):
        raise RuntimeError('invalid target digest')
    return value


def slide_text(path):
    """Slide XML text by paragraph; ignore run splitting and ZIP metadata."""
    import zipfile
    from defusedxml import ElementTree

    ns = '{http://schemas.openxmlformats.org/drawingml/2006/main}'
    with zipfile.ZipFile(path) as deck:
        slides = {}
        for name in deck.namelist():
            if re.fullmatch(r'ppt/slides/slide[1-9][0-9]*\.xml', name):
                root = ElementTree.fromstring(deck.read(name))
                slides[name] = [''.join(t.text or '' for t in p.iter(ns + 't')) for p in root.iter(ns + 'p')]
        if not slides:
            raise ValueError('no slides')
        return slides


def ordered_text(path):
    """Resolve slide order from the presentation, not ZIP order or generated part IDs."""
    import posixpath
    import zipfile
    from defusedxml import ElementTree

    slides = slide_text(path)
    with zipfile.ZipFile(path) as deck:
        rels = ElementTree.fromstring(deck.read('ppt/_rels/presentation.xml.rels'))
        parts = {rel.attrib['Id']: posixpath.normpath(posixpath.join('ppt', rel.attrib['Target'])).lstrip('/')
                 for rel in rels if rel.get('Type', '').endswith('/slide') and rel.get('TargetMode') != 'External'}
        presentation = ElementTree.fromstring(deck.read('ppt/presentation.xml'))
        key = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'
        order = [parts[node.attrib[key]] for node in presentation.findall('./{*}sldIdLst/{*}sldId')]
    if len(order) != len(slides) or set(order) != set(slides):
        raise ValueError('inconsistent presentation order')
    return [slides[name] for name in order]


def compare_text(source, result):
    """Report counts only. Never retain the actual paragraphs or their positions."""
    from collections import Counter
    from itertools import zip_longest
    import unicodedata

    def normalize(slide):
        return [' '.join(unicodedata.normalize('NFC', text).split()) for text in slide if text.strip()]

    def without_category(text, prefix):
        return ''.join(c for c in text if not unicodedata.category(c).startswith(prefix))

    counts = Counter()
    for left, right in zip_longest(source, result):
        if left is None or right is None:
            counts['unpaired'] += 1
        elif left == right:
            counts['exact'] += 1
        elif [s for s in left if s] == [s for s in right if s]:
            counts['empty_paragraphs'] += 1
        else:
            a, b = normalize(left), normalize(right)
            if a == b:
                counts['normalized'] += 1
            elif Counter(a) == Counter(b):
                counts['reordered'] += 1
            elif ''.join(''.join(a).split()) == ''.join(''.join(b).split()):
                counts['boundaries'] += 1
            else:
                # Separate character reordering and punctuation from changes to
                # letters, digits or symbols. Neither implies semantic equivalence.
                x, y = ''.join(''.join(a).split()), ''.join(''.join(b).split())
                if Counter(x) == Counter(y):
                    counts['character_order'] += 1
                elif without_category(x, 'Cf') == without_category(y, 'Cf'):
                    counts['format_controls'] += 1
                elif without_category(x, 'P') == without_category(y, 'P'):
                    counts['punctuation'] += 1
                elif unicodedata.normalize('NFKC', x) == unicodedata.normalize('NFKC', y):
                    counts['compatibility'] += 1
                elif x.casefold() == y.casefold():
                    counts['case'] += 1
                elif ''.join(c for c in x if c.isalnum()) == ''.join(c for c in y if c.isalnum()):
                    counts['non_alphanumeric'] += 1
                elif ''.join(c for c in x if c.isalpha()) == ''.join(c for c in y if c.isalpha()):
                    counts['numeric_or_symbol'] += 1
                else:
                    counts['other_text'] += 1
    return dict(counts)


def locked_text_check(env, assets):
    """Compare using the pinned 004 extractor after grading; don't rerun evaluation."""
    from pptx import Presentation

    original = Presentation(assets / INPUTS['004'])
    graded = Presentation(Path(env.cache_dir) / TARGETS['004'][1])
    if len(original.slides) != 24 or len(graded.slides) != 24:
        raise ValueError('unexpected 004 slide count')
    task = env.task_config
    locked = set(task.LOCKED_SLIDES)
    if locked != set(range(1, 18)):
        raise ValueError('unexpected 004 locked range')
    counts = {'locked': 0, 'mutable': 0}
    for index, (left, right) in enumerate(zip(original.slides, graded.slides), 1):
        if task._extract_slide_text(left) != task._extract_slide_text(right):
            counts['locked' if index in locked else 'mutable'] += 1
    return counts


def inspect_copy(env, task, assets):
    """Only retain a comparison or decode flag, never document text or pixels."""
    path = Path(env.cache_dir) / TARGETS[task][1]
    if not path.is_file():
        return 'absent'
    if task in INPUTS:
        return 'text_equal' if slide_text(path) == slide_text(assets / INPUTS[task]) else 'text_differs'
    if task == '053':
        import cv2
        cap = cv2.VideoCapture(str(path))
        try:
            ok, frame = cap.read()
            return 'frame_decoded' if ok and frame is not None and frame.size else 'unreadable'
        finally:
            cap.release()
    from PIL import Image
    try:
        with Image.open(path) as image:
            image.load()
            return 'image_decoded' if image.format == 'JPEG' else 'unexpected_format'
    except OSError:
        return 'unreadable'


def cached(env, task):
    path = Path(env.cache_dir) / TARGETS[task][1]
    if not path.is_file():
        return None
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


@contextmanager
def document_timing(env, row):
    """Observe the pinned 015 getter returns, without extra guest requests or sleeps."""
    codes = {env.setup_controller._execute_setup.__code__: 'execute',
             env.controller.get_file.__code__: 'fetch'}
    events = row['document_events'] = []
    start = time.monotonic_ns()
    mon = sys.monitoring
    tool = mon.COVERAGE_ID

    def record(code, phase):
        event = dict(call=codes[code], phase=phase, elapsed_ns=time.monotonic_ns() - start)
        events.append(event)
        return event

    def entered(code, offset):
        record(code, 'start')

    def returned(code, offset, value):
        event = record(code, 'return')
        if event['call'] == 'fetch':
            event['digest'] = hashlib.sha256(value).hexdigest() if isinstance(value, bytes) else None

    mon.use_tool_id(tool, 'osworld-document-timing')
    try:
        mon.register_callback(tool, mon.events.PY_START, entered)
        mon.register_callback(tool, mon.events.PY_RETURN, returned)
        for code in codes:
            mon.set_local_events(tool, code, mon.events.PY_START | mon.events.PY_RETURN)
        yield
    finally:
        for code in codes:
            mon.set_local_events(tool, code, 0)
        mon.register_callback(tool, mon.events.PY_START, None)
        mon.register_callback(tool, mon.events.PY_RETURN, None)
        mon.free_tool_id(tool)


@contextmanager
def monitor(env, task, trace):
    """Count Python entries only during finish_at_step_limit, not during setup."""
    controller = env.setup_controller
    funcs = {'evaluate': env.task_config.evaluate, 'postconfig': controller.setup,
             'execute': controller._execute_setup}
    for app in TARGETS[task][2]:
        funcs[app] = getattr(env.task_config, '_try_export_from_' + app)
    codes = {method.__code__: name for name, method in funcs.items()}
    calls = trace['calls'] = dict.fromkeys(funcs, 0)
    mon = sys.monitoring
    tool = mon.COVERAGE_ID  # model call accounting uses PROFILER_ID concurrently

    def entered(code, offset):
        calls[codes[code]] += 1

    mon.use_tool_id(tool, 'osworld-grade-effects')
    try:
        mon.register_callback(tool, mon.events.PY_START, entered)
        for code in codes:
            mon.set_local_events(tool, code, mon.events.PY_START)
        yield
    finally:
        for code in codes:
            mon.set_local_events(tool, code, 0)
        mon.register_callback(tool, mon.events.PY_START, None)
        mon.free_tool_id(tool)


def summarize(task, trace):
    if task not in TARGETS or not isinstance(trace, dict) or set(trace) != {'before', 'pregrade', 'after', 'cache', 'calls'}:
        raise ValueError('incomplete grade trace')
    calls = trace['calls']
    if (not isinstance(calls, dict) or set(calls) != {'evaluate', 'postconfig', 'execute', *TARGETS[task][2]}
            or any(type(n) is not int or n < 0 for n in calls.values()) or calls['evaluate'] != 1):
        raise ValueError('invalid grade calls')
    before, pregrade, after, cache = (trace[k] for k in ('before', 'pregrade', 'after', 'cache'))
    if any(v is not None and (not isinstance(v, str) or not re.fullmatch('[0-9a-f]{64}', v))
           for v in (before, pregrade, after, cache)):
        raise ValueError('invalid grade digest')
    if pregrade is None:
        effect = 'absent' if after is None else 'created'
    else:
        effect = 'removed' if after is None else 'unchanged' if after == pregrade else 'changed'
    return dict(grade_effect=effect, wait_file_unchanged=before == pregrade,
                grade_cache='absent' if cache is None else 'matches' if cache == after else 'different',
                grade_calls=';'.join(f'{key}:{calls[key]}' for key in sorted(calls)))


def needs_review(task, trace):
    summary = summarize(task, trace)
    if not summary['wait_file_unchanged']:
        return True
    if task in INPUTS:
        return (summary['grade_effect'] != 'unchanged' or summary['grade_cache'] != 'matches'
                or not trace['calls']['execute'])
    return summary['grade_effect'] != 'absent' or summary['grade_cache'] != 'absent'
