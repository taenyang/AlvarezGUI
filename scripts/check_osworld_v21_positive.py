"""Local component controls for the three nonzero WAITs, never submissions or VM results."""
import argparse
from contextlib import redirect_stdout
import io
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import zipfile

if __package__:
    from . import check_osworld_v21_initial as initial
else:
    import check_osworld_v21_initial as initial


def compare(component, before, after, expected_delta):
    if not (0 <= before < after <= 1 and math.isclose(after - before, expected_delta, abs_tol=1e-9)):
        raise ValueError(f'{component}: unexpected score change {before} -> {after}')
    return dict(component=component, before=before, after=after, delta=round(after - before, 10))


def report_control(docs, source, reference, work):
    # The template gives 9.790 N for two identical weights. Fill only the missing forces.
    doc = docs.Document(source)
    table = doc.tables[1]
    if table.cell(3, 1).text != '9.790' or len(table.rows) != 9:
        raise ValueError('unexpected original measurement table')
    for i in range(1, 8):
        if i != 2:
            cell = table.cell(i + 1, 1)
            if cell.text or table.cell(i + 1, 0).text != str(i):
                raise ValueError('unexpected force row')
            cell.text = f'{i * 9.790 / 2:.3f}'
    result = work / 'forces.docx'
    doc.save(result)
    # Only the scorer reads the reference, never the edit above.
    score = docs.score_young_modulus_report
    return compare('force_column', score(str(source), str(reference)), score(str(result), str(reference)),
                   0.8 * 6 * 0.1 / 13)


def alignment_control(metric, source, work):
    from pptx import Presentation
    from pptx.enum.text import PP_ALIGN
    deck = Presentation(str(source))
    table, = [shape.table for shape in deck.slides[5].shapes if shape.has_table]
    for cell in table.iter_cells():
        for paragraph in cell.text_frame.paragraphs:
            paragraph.alignment = PP_ALIGN.LEFT
    output = work / 'aligned.pptx'
    deck.save(output)
    with zipfile.ZipFile(source) as original, zipfile.ZipFile(output) as result:
        if metric._check_slide6(original) != 0 or metric._check_slide6(result) != 1:
            raise ValueError('unexpected budget table alignment')
        for slide in (1, 2, 4, 5):
            check = getattr(metric, f'_check_slide{slide}_details')
            if check(original, original)[0] != check(result, original)[0]:
                raise ValueError('unrelated slide score changed')
        if metric._notes_penalty(original) != metric._notes_penalty(result):
            raise ValueError('notes penalty changed')
        return compare('slide_6_alignment_unweighted', metric._check_slide6(original), metric._check_slide6(result), 1.)


def presentation_control(metric, work):
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.util import Inches, Pt
    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    original = work / 'blank.pptx'
    deck.save(original)
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = RGBColor(51, 51, 51)
    text = slide.shapes.add_textbox(Inches(.5), deck.slide_height - Inches(1.5),
                                    deck.slide_width - Inches(1), Inches(1.25)).text_frame
    text.word_wrap = True
    # Use the public instruction, not an evaluator's answer field.
    text.text = metric.instruction.split('following phrase to the text box: "', 1)[1].split('"', 1)[0]
    font = text.paragraphs[0].font
    font.name, font.size = 'Bauhaus 93', Pt(22)
    font.color.rgb = RGBColor(255, 255, 255)
    output = work / 'caption.pptx'
    deck.save(output)
    with redirect_stdout(io.StringIO()):
        return compare('presentation_text_and_background', metric._evaluate_pptx(str(original)),
                       metric._evaluate_pptx(str(output)), .25)


def tutorial_control(env, row, images):
    """Exercise the visible 015 card in an evaluation-free, disposable site session."""
    from playwright.sync_api import sync_playwright
    from urllib.parse import urlsplit
    if __package__:
        from . import osworld_v21_sites as sites
    else:
        import osworld_v21_sites as sites
    if row['task'] != '015' or row['scope'] != 'private-docker-partial-positive-only':
        raise ValueError('tutorial check requires an isolated 015 positive')
    names = row['sites']
    before = sites.inspect_tabs(env, names, task='015', images=images)['pages']['streamview']
    row['initial_player'] = before
    if (before.get('tutorialCard') != 'visible' or before.get('playerRoute') != 'home'
            or before.get('verifiedRanges') != 2 or before.get('playerReady') is not False):
        raise RuntimeError('unexpected tutorial starting state')
    source, = sites.stream_samples(Path(os.environ['OSWORLD_FILE_BASE_URL']), '015')
    with sync_playwright() as driver:
        browser = driver.chromium.connect_over_cdp(f'http://{env.vm_ip}:{env.chromium_port}', timeout=15000)
        page, = [p for p in browser.contexts[0].pages if urlsplit(p.url).netloc == 'streamview.' + sites.SUFFIX]
        index = page.evaluate('''async source => {
            const response = await fetch('/api/streamview/bootstrap');
            const targets = (await response.json()).data.videos.filter(v => v.videoUrl === source);
            if (targets.length !== 1) return -1;
            const cards = [...document.querySelectorAll('.home-page .video-card')];
            const matches = cards.filter(c => c.querySelector('.video-title')?.textContent === targets[0].title &&
                c.querySelector('img.video-thumbnail')?.getAttribute('src') === targets[0].thumbnail);
            return matches.length === 1 ? cards.indexOf(matches[0]) : -1;
        }''', source)
        if index < 0:
            raise RuntimeError('missing or ambiguous tutorial card')
        page.locator('.home-page .video-card').nth(index).locator('img.video-thumbnail').click(timeout=10000)
        player = page.locator('video.video-player')
        player.wait_for(state='visible', timeout=15000)
        page.wait_for_function('''src => {
            const v = document.querySelector('video.video-player');
            return location.pathname.startsWith('/watch/') && v?.currentSrc === location.origin + src &&
                v.videoWidth > 0 && !v.error && v.readyState >= 2;
        }''', arg=source, timeout=20000)
        if player.evaluate('v => v.paused'):
            player.click(timeout=10000)
        page.wait_for_function('''src => {
            const v = document.querySelector('video.video-player');
            return v?.currentSrc === location.origin + src && !v.paused && !v.error &&
                v.currentTime >= 1 && v.getVideoPlaybackQuality().totalVideoFrames > 1;
        }''', arg=source, timeout=20000)
        row['playback'] = player.evaluate('''v => ({seconds: v.currentTime,
            frames: v.getVideoPlaybackQuality().totalVideoFrames, width: v.videoWidth, height: v.videoHeight})''')


def guest_control(runtime, directory, row, image, work, *, images=None):
    """Upload a partial submission after reset. No policy, WAIT, or modified evaluator."""
    import hashlib
    import shutil
    from urllib.parse import unquote, urlsplit
    task = row['task']
    if task not in ('015', '076', '092') or row['scope'] != 'private-docker-partial-positive-only':
        raise ValueError('unexpected control scope')
    sid = 'control'
    row['stage'] = 'boot'
    runtime.create(sid, reference_timing=True, app_image=image)
    try:
        row['stage'] = 'setup'
        runtime.initialize_task(sid, 'osworld', image, '', reference_timing=True)
        env = runtime._environments[sid]
        obs = runtime.observe(sid)
        row.update(resolution=[obs['screen_width'], obs['screen_height']], screen_hash=obs['screen_hash'])
        shutil.copyfile(unquote(urlsplit(obs['image_uri']).path), directory / 'initial.png')
        row['stage'] = 'fixture'
        if task == '015':
            row['stage'] = 'tutorial'
            tutorial_control(env, row, images)
            row['stage'] = 'fixture'
            from desktop_env.evaluators.metrics import docs
            assets = Path(os.environ['OSWORLD_FILE_BASE_URL'])
            src = assets / initial.INPUTS[task]
            row['component'] = report_control(docs, src, assets / initial.REFERENCE, work)
            fixture, name = work / 'forces.docx', "Young's_Modulus_Experimental_Report.docx"
            expected, prior = row['component']['after'], hashlib.sha256(src.read_bytes()).hexdigest()
            env.setup_controller._close_window_setup(window_name=name + ' - LibreOffice Writer')
        elif task == '076':
            from evaluation_examples.task_class import task_076
            src = Path(os.environ['OSWORLD_FILE_BASE_URL']) / initial.INPUTS[task]
            row['component'] = alignment_control(task_076, src, work)
            fixture, name = work / 'aligned.pptx', 'Rainforest_Monitoring_Draft.pptx'
            expected, prior = .15, hashlib.sha256(src.read_bytes()).hexdigest()
        else:
            from evaluation_examples.task_class import task_092
            row['component'] = presentation_control(task_092.Task092(), work)
            fixture, name = work / 'caption.pptx', 'caption.pptx'
            expected, prior = .30, 'missing'
        path = '/home/user/Desktop/' + name

        def digest():
            command = ('import hashlib; from pathlib import Path; '
                       f'p=Path({path!r}); print(hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "missing")')
            return env.controller.execute_python_command(command)['output'].strip()

        if digest() != prior:
            raise ValueError('unexpected starting file')
        row['fixture_hash'] = hashlib.sha256(fixture.read_bytes()).hexdigest()
        env.setup_controller._upload_file_setup([{'local_path': str(fixture), 'path': path}])
        if digest() != row['fixture_hash']:
            raise ValueError('fixture transfer failed')
        if task == '015':
            env.setup_controller._open_setup(path=path)
            env.setup_controller._sleep_setup(5)
            if digest() != row['fixture_hash']:
                raise ValueError('document changed before grading')
        row['stage'] = 'grade'
        result = runtime.finish_at_step_limit(sid)
        score = result['reward']['total']
        row['after_hash'] = digest()
        if task == '015':
            # Official Writer save can reserialize the fixture. Verify the graded copy and all six cells.
            cached = Path(env.cache_dir) / name
            if hashlib.sha256(cached.read_bytes()).hexdigest() != row['after_hash']:
                raise ValueError('graded copy differs from post-save file')
            original, graded = docs.Document(fixture).tables[1], docs.Document(cached).tables[1]
            if any(original.cell(i, 1).text != graded.cell(i, 1).text for i in range(1, 9)):
                raise ValueError('graded force column differs')
            row['graded_column_verified'] = True
        elif row['after_hash'] != row['fixture_hash']:
            raise ValueError('fixture changed while grading')
        if not result['done'] or not math.isclose(score, expected, abs_tol=1e-9):
            raise ValueError('unexpected fixture score or file change')
        row.update(done=True, control_score=score)
    finally:
        runtime.destroy(sid)


def check(base):
    root = base / 'release'
    assets = root / 'cache/osworld_v2_assets'
    hashes = initial.verify_release(root)
    for task in ('015', '076', '092'):
        initial.task_path(root, hashes, initial.v21.PREFIX + task)
    release = json.loads((root / 'benchmark_releases/osworld-v2.1.json').read_bytes())
    index = initial.asset_index(json.loads(assets.with_suffix('.index.json').read_bytes()), release['assets']['commit'])
    for name in (*initial.INPUTS.values(), initial.REFERENCE):
        initial.verify_asset(assets / name, *index[name])
    os.environ.update(OSWORLD_FILE_BASE_URL=str(assets), WEBSITE_HOST_SUFFIX='ow21.test', HF_HUB_OFFLINE='1')
    sys.path.insert(0, str(root))
    from desktop_env.evaluators.metrics import docs
    from evaluation_examples.task_class import task_076, task_092
    with TemporaryDirectory(dir=base) as tmp:
        work = Path(tmp)
        controls = {'015': report_control(docs, assets / initial.INPUTS['015'], assets / initial.REFERENCE, work),
                    '076': alignment_control(task_076, assets / initial.INPUTS['076'], work),
                    '092': presentation_control(task_092.Task092(), work)}
    return dict(scope='local-partial-positive-components-only', release=initial.v21.COMMIT, controls=controls)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.base.resolve()), indent=2, allow_nan=False))
