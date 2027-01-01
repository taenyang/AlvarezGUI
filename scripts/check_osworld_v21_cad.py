"""Host-only CAD grader self-test. No VM, agent, episode or batch evidence."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import subprocess
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from alvarezgui.node_agent import osworld_v2_tasks as v21
from alvarezgui.node_agent.osworld_v2 import asset_index, task_path, verify_asset, verify_release


def check(root, python):
    hashes = verify_release(root)
    assets = root / 'cache/osworld_v2_assets'
    release = json.loads((root / 'benchmark_releases/osworld-v2.1.json').read_bytes())
    index = asset_index(json.loads(assets.with_suffix('.index.json').read_bytes()), release['assets']['commit'])
    os.environ['OSWORLD_FILE_BASE_URL'] = str(assets)
    sys.path.insert(0, str(root))
    # Use an independent, intentionally unrelated solid. The reference is
    # scorer-only input; matching its bytes is correctly rejected as leakage.
    with tempfile.TemporaryDirectory(dir=root.parent) as work:
        subprocess.run([str(python), '-c', 'import FreeCAD, Part; Part.makeBox(40,50,60).exportStep("box.step")'],
                       cwd=work, env=dict(os.environ, HOME=work, TMPDIR=work), capture_output=True,
                       check=True, timeout=30)
        data = (Path(work) / 'box.step').read_bytes()
    results = {}
    for uid in ('103', '104'):
        task_path(root, hashes, v21.PREFIX + uid)
        folder = assets / f'task_{uid}'
        for name in ('reference.step', 'spec.json', 'cad_freecad_extract.py', 'score_cad_artifact.py'):
            verify_asset(folder / name, *index[f'task_{uid}/{name}'])
        module = importlib.import_module(f'evaluation_examples.task_class.task_{uid}')
        os.environ[f'TASK_{uid}_FREECAD_PYTHON'] = str(python)
        # Only the file transport is simulated; no guest or agent is involved.
        with patch.object(module.requests, 'post') as post:
            response = post.return_value
            response.json.return_value = {'returncode': 0, 'output': json.dumps({'regular': True, 'size': len(data)})}
            response.__enter__.return_value.iter_content.return_value = [data]
            env = SimpleNamespace(controller=SimpleNamespace(http_server='fixture://local'))
            report = module.evaluate_cad_step(env, task_id=uid, submission='self-test.step',
                                              asset_source=lambda name: str(folder / name))
        if (report.get('submission_sha256') != hashlib.sha256(data).hexdigest()
                or report.get('evaluation_execution') != 'host_frozen_step' or report.get('evaluation_error')
                or not report.get('partial_scores') or not 0 <= report['score'] < 1
                or not report.get('metrics', {}).get('global', {}).get('surface_distance', {}).get('available')):
            raise RuntimeError(f'{uid}: incomplete box self-test')
        results[uid] = {'synthetic_box_score': report['score'], 'surface_distance_available': True}
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--freecad-python', type=Path, required=True)
    args = parser.parse_args()
    # Limit native geometry threads under the upstream 4 GiB extractor limit.
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
    results = check(args.root.resolve(), args.freecad_python.absolute())
    print(json.dumps({'scope': 'host-cad-synthetic-box', 'results': results}))
