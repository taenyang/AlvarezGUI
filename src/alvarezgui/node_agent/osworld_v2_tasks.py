"""Public OSWorld 2.1 metadata only. Never import the gated tasks in the control plane."""
from __future__ import annotations

RELEASE = 'osworld-v2.1'
COMMIT = '3d778a3c9a34a079316f70df023b166700445792'
PREFIX = 'osworld:v2_1/'
SET_NAME = f'{RELEASE}-eval'
# test_v2.json is exactly 001..108. scripts/check_osworld_v2.py checks both lists
# against the release. The partition is fixed, not derived from available workers.
IMAGES = tuple(f'{PREFIX}{n:03}' for n in range(1, 109))
ONLINE = frozenset(f'{PREFIX}{n:03}' for n in (
    6, 9, 11, 14, 16, 17, 23, 27, 32, 33, 36, 37, 39, 41, 55, 62, 71, 74, 75,
    78, 83, 86, 95, 96, 97, 99,
))
LANES = {'offline': frozenset(IMAGES) - ONLINE, 'online': ONLINE}
TASK_SET = {
    'label': 'OSWorld V2.1', 'purpose': 'eval',
    'tasks': [{'task_type': 'osworld', 'app_image': image} for image in IMAGES],
}


def node_images(node: dict) -> list[str]:
    """Intersect an operator-validated subset with the worker's fixed network lane."""
    resources = node['resources']
    images = resources.get('osworld_images')
    lane = resources.get('osworld_v21_lane')
    slots = node['capacity'].get('sandboxes')
    if (node['role'] != 'docker' or node['status'] != 'READY' or type(slots) is not int or slots <= 0
            or resources.get('runtime_backend') != 'osworld' or resources.get('osworld_release') != COMMIT
            or not isinstance(lane, str) or not isinstance(images, list) or not all(isinstance(i, str) for i in images)):
        return []
    return sorted(LANES.get(lane, frozenset()).intersection(images))
