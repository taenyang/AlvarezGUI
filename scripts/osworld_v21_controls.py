"""Offline grader controls for disposable diagnostic guests only, never Worker inputs."""
import hashlib
import math
from pathlib import Path

SCOPE = 'private-docker-grader-control-only'
# (guest basename, official grader cache basename, expected score before application round trip)
CASES = {
    '004': ('stanford-nlp-seminar-talk-v2.pptx', 'stanford-nlp-seminar-talk-v2.pptx', .8333),
    '015': ("Young's_Modulus_Experimental_Report.docx", "Young's_Modulus_Experimental_Report.docx", 1.),
    '076': ('Rainforest_Monitoring_Draft.pptx', 'Rainforest_Monitoring_Draft_result_0.pptx', .15),
    '092': ('control.pptx', 'presentation_file', .30),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(task, assets, work):
    # The probe has verified the entire pinned asset index before reaching here.
    if task == '004':
        return assets / 'task_004/stanford-nlp-seminar-talk-v2.pptx'
    if task == '015':
        return assets / 'task_015/gt_Young’s_Modulus_Experimental_Report.docx'
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.text import PP_ALIGN
    from pptx.util import Inches

    if task == '076':
        deck = Presentation(assets / 'task_076/Rainforest_Monitoring.pptx')
        tables = [s.table for s in deck.slides[5].shapes if s.has_table]
        if len(tables) != 1:
            raise ValueError('expected one budget table')
        for cell in tables[0].iter_cells():
            for paragraph in cell.text_frame.paragraphs:
                paragraph.alignment = PP_ALIGN.LEFT
    elif task == '092':
        from evaluation_examples.task_class.task_092 import Task092
        deck = Presentation()
        slide = deck.slides.add_slide(deck.slide_layouts[6])
        fill = slide.background.fill
        fill.solid()
        fill.fore_color.rgb = RGBColor(51, 51, 51)
        box = slide.shapes.add_textbox(Inches(1), Inches(5), Inches(8), Inches(2))
        box.text_frame.word_wrap = True
        box.text = Task092.EXPECTED_TEXT
        box.text_frame.paragraphs[0].font.color.rgb = RGBColor(255, 255, 255)
    else:
        raise ValueError('unsupported control')
    path = work / 'control.pptx'
    deck.save(path)
    return path


def attach(runtime, row, assets, work):
    task = row['task']
    if row['scope'] != SCOPE or task not in CASES or row.get('model') is not None:
        raise ValueError('not a private grader control')
    target = '/home/user/Desktop/' + CASES[task][0]
    fixture = prepare(task, assets, work)
    row['control_sha256'] = digest(fixture)

    class ControlEnv(runtime.env_class):
        def _call_task_setup(self, task_config, use_proxy):
            if task_config['id'] != task or use_proxy:
                raise ValueError('control dispatch mismatch')
            controller = self.setup_controller
            download = controller.download
            uploads = 0

            def install():
                nonlocal uploads
                if uploads:
                    raise RuntimeError('duplicate control upload')
                controller._upload_file_setup([{'local_path': str(fixture), 'path': target}])
                uploads += 1

            def download_then_install(files):
                download(files)
                if any(f['path'] == target for f in files):
                    install()

            # Change only the disposable guest document before the application opens it.
            # Do not intercept evaluation, reference downloads or the grader cache.
            controller.download = download_then_install
            try:
                super()._call_task_setup(task_config, use_proxy)
            finally:
                del controller.download
            if task == '092':  # No initial deck. Leave the system template intact.
                install()
            if uploads != 1:
                raise RuntimeError('control input was not installed')

    runtime.env_class = ControlEnv


def inspect(env, row):
    task = row['task']
    _, cache_name, expected = CASES[task]
    row['expected_score'] = expected
    row['graded_sha256'] = digest(Path(env.cache_dir) / cache_name)
    if task in ('076', '092') and row['graded_sha256'] != row['control_sha256']:
        raise ValueError('unexpected cached document')
    if task == '015' and row['graded_document']['reference'] != row['control_sha256']:
        raise ValueError('unexpected reference')
    if task == '004' and row['grade_trace']['before'] != row['control_sha256']:
        raise ValueError('unexpected initial deck')
    if task in ('015', '076') and row['baseline_before'] != row['control_sha256']:
        raise ValueError('unexpected initial document')
    if row['done'] is not True or row['model_calls'] != {'generate_chat': 0, 'generate_text': 0}:
        raise ValueError('unexpected control termination or model calls')
    score = row.pop('wait_score')
    if type(score) not in (int, float) or not 0 <= score <= 1:
        raise ValueError('invalid control score')
    row['control_score'] = score
    row['matches_expected'] = math.isclose(score, expected, abs_tol=1e-9)
