"""CPU-only offline self-test of the pinned task 057 visual metric, not a model score."""
import argparse
import contextlib
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys

from alvarezgui.node_agent import osworld_v2_tasks as v21
from alvarezgui.node_agent.osworld_v2 import task_path, verify_release


ALEXNET = '7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02'
LPIPS_ALEX = 'df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0'


def verify_weight(path, expected):
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
            raise ValueError(f'unexpected visual metric weight: {path.name}')


def measure(score_pair, image, other):
    results = {}
    for name, candidate in [('same', image), ('different', other)]:
        score, distance, _, fallback = score_pair(image, candidate)
        if distance is None or fallback is not None:
            raise RuntimeError('LPIPS unavailable or fallback used')
        if not math.isfinite(distance) or not 0 <= score <= 1:
            raise RuntimeError('invalid visual metric output')
        results[name] = {'lpips': float(distance), 'style': float(score)}
    same, different = results['same'], results['different']
    if (abs(same['lpips']) > 1e-6 or different['lpips'] <= 1e-6 or
            abs(same['style'] - 1) > 1e-6 or different['style'] >= same['style']):
        raise RuntimeError('visual metric did not distinguish the synthetic pair')
    return results


def check(root, torch_home):
    task_path(root, verify_release(root), v21.PREFIX + '057')
    verify_weight(torch_home / 'hub/checkpoints/alexnet-owt-7be5be79.pth', ALEXNET)
    spec = importlib.util.find_spec('lpips')
    if not spec or not spec.origin:
        raise RuntimeError('install lpips==0.1.4 in the isolated vision environment')
    verify_weight(Path(spec.origin).parent / 'weights/v0.1/alex.pth', LPIPS_ALEX)
    os.environ.update(TORCH_HOME=str(torch_home), CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1',
                      OSWORLD_FILE_BASE_URL=str(root / 'cache/osworld_v2_assets'), WEBSITE_HOST_SUFFIX='ow21.test')
    sys.path.insert(0, str(root))
    import numpy as np
    import torch
    import torchvision
    from evaluation_examples.task_class import task_057

    torch.set_num_threads(1)
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    with contextlib.redirect_stdout(sys.stderr):
        results = measure(task_057._style_similarity_for_pair, image, 255 - image)
    return {'scope': 'host-synthetic-057', 'torch': torch.__version__, 'torchvision': torchvision.__version__,
            'results': results}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--torch-home', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(check(args.root.resolve(), args.torch_home.resolve()), allow_nan=False))
