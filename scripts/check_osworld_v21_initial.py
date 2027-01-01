"""Explain nonzero local WAIT scores without changing the ledger or regrading submissions."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import zipfile

from alvarezgui.node_agent import osworld_v2_tasks as v21
from alvarezgui.node_agent.osworld_v2 import asset_index, task_path, verify_asset, verify_release

if __package__:
    from .report_osworld_v2 import collect
else:
    from report_osworld_v2 import collect


INPUTS = {'015': 'task_015/Young’s_Modulus_Experimental_Report.docx',
          '076': 'task_076/Rainforest_Monitoring.pptx'}
REFERENCE = 'task_015/gt_Young’s_Modulus_Experimental_Report.docx'


def validate_attempt(item, row, expected_digest=None):
    digest = row.get('baseline_before')
    if (item.get('status') != 'review' or item.get('baseline_file') != 'unchanged'
            or not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest)
            or digest != row.get('baseline_after') or (expected_digest is not None and digest != expected_digest)
            or item.get('generate_chat') != 0 or item.get('generate_text') != 0
            or not math.isclose(item['wait_score'], 0.05, abs_tol=1e-9)):
        raise ValueError('expected an unchanged, monitored 0.05 WAIT baseline')


def template_score(log):
    lines = [line for line in log.splitlines() if line.startswith('[EVAL]')]
    expected = ['Blender file: None', 'WebM video: None',
                'Presentation file: /home/user/Templates/PPTX Presentation.pptx',
                'PPTX text content: False', 'PPTX dark background: False', 'PPTX embedded media: False',
                '========== FINAL: 0.05 ==========']
    if lines != ['[EVAL] ' + line for line in expected]:
        raise ValueError('unexpected 092 evaluation trace')
    return {'preexisting_presentation': 0.05}


def document_score(docs, source, reference):
    score = docs.score_young_modulus_report(str(source), str(reference))
    original = docs.Document(source)
    if (not docs._young_modulus_structure_matches(original, docs.Document(reference))
            or docs._young_modulus_has_fit_figure(original) or not math.isclose(score, 0.05, abs_tol=1e-9)):
        raise ValueError('unexpected 015 components')
    return {'structure': 0.05, 'tables': 0.0, 'figure': 0.0}


def deck_score(metric, source):
    with zipfile.ZipFile(source) as draft, zipfile.ZipFile(source) as original:
        parts = {}
        for slide, weight in [(1, .1), (2, .1), (4, .5), (5, .2)]:
            raw, _ = getattr(metric, f'_check_slide{slide}_details')(draft, original)
            parts[f'slide_{slide}'] = raw * weight
        parts['slide_6'] = metric._check_slide6(draft) * .1
        parts['notes_adjustment'] = -metric._notes_penalty(draft)
    return parts


def validate_graded_copy(item, row, source_digest, reference_digest):
    """Separate 015 evidence class: the original persisted until grading, not beyond."""
    doc = row.get('graded_document') or {}
    after = row.get('baseline_after')
    if (row.get('task') != '015' or item.get('status') != 'review' or item.get('wait_score') != .05
            or item.get('generate_chat') != 0 or item.get('generate_text') != 0
            or item.get('baseline_file') != 'changed' or row.get('baseline_before') != source_digest
            or row.get('baseline_pregrade') != source_digest or after == source_digest
            or not isinstance(after, str) or not re.fullmatch('[0-9a-f]{64}', after)
            or doc.get('result') != after or doc.get('reference') != reference_digest
            or doc.get('structure') is not True or doc.get('figure') is not False):
        raise ValueError('015 grade-time change is not fully documented')


def check(base, *, include_grade_change=False):
    root = base / 'release'
    assets = root / 'cache/osworld_v2_assets'
    hashes = verify_release(root)
    for uid in (*INPUTS, '092'):
        task_path(root, hashes, v21.PREFIX + uid)
    release = json.loads((root / 'benchmark_releases/osworld-v2.1.json').read_bytes())
    index = asset_index(json.loads(assets.with_suffix('.index.json').read_bytes()), release['assets']['commit'])
    for name in (*INPUTS.values(), REFERENCE):
        verify_asset(assets / name, *index[name])
    rows = {image.removeprefix(v21.PREFIX): {'attempts': []} for image in v21.IMAGES}
    collect(base, rows)
    results = {}
    for uid in (*INPUTS, '092'):
        item = rows[uid]['latest']
        folder = base / item['source']
        row = json.loads((folder / 'result.json').read_bytes())
        digest = hashlib.sha256((assets / INPUTS[uid]).read_bytes()).hexdigest() if uid in INPUTS else None
        changed = uid == '015' and include_grade_change and item.get('baseline_file') == 'changed'
        if changed:
            validate_graded_copy(item, row, digest, hashlib.sha256((assets / REFERENCE).read_bytes()).hexdigest())
        else:
            validate_attempt(item, row, digest)
            if uid == '015' and 'baseline_pregrade' in row:
                doc = row['graded_document']
                if (row['baseline_pregrade'] != digest or doc['result'] != digest
                        or doc['reference'] != hashlib.sha256((assets / REFERENCE).read_bytes()).hexdigest()
                        or doc['structure'] is not True or doc['figure'] is not False):
                    raise ValueError('015 grader inputs differ from original baseline')
        results[uid] = {'source': item['source'], 'wait_score': item['wait_score'], 'unchanged': not changed}
        if changed:
            results[uid].update(change_stage='grading', component_basis='original_input',
                                graded_structure=True, graded_figure=False)
        if uid == '092':
            results[uid]['components'] = template_score((folder / 'probe.log').read_text(errors='replace'))
    os.environ.update(OSWORLD_FILE_BASE_URL=str(assets), WEBSITE_HOST_SUFFIX='ow21.test', HF_HUB_OFFLINE='1')
    sys.path.insert(0, str(root))
    from desktop_env.evaluators.metrics import docs
    from evaluation_examples.task_class import task_076

    results['015']['components'] = document_score(docs, assets / INPUTS['015'], assets / REFERENCE)
    results['076']['components'] = deck_score(task_076, assets / INPUTS['076'])
    for uid, result in results.items():
        if not math.isclose(sum(result['components'].values()), result['wait_score'], abs_tol=1e-9):
            raise ValueError(f'component total disagrees with WAIT: {uid}')
    return {'release': v21.COMMIT, 'scope': 'local-wait-attribution-only', 'results': results}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('--include-grade-change', action='store_true',
                        help='Report a verified 015 grading-time rewrite separately from unchanged files')
    args = parser.parse_args()
    print(json.dumps(check(args.base.resolve(), include_grade_change=args.include_grade_change),
                     indent=2, allow_nan=False))
