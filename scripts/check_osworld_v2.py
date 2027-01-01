"""Static OSWorld 2.1 checks by default; only --smoke executes a task and starts a VM."""
import argparse
import hashlib
import json
import os
import uuid
import zipfile
from importlib.util import find_spec
from pathlib import Path

from alvarezgui.node_agent import osworld_v2_tasks as v21
from alvarezgui.node_agent.osworld_v2 import UBUNTU_DISK_SHA256, asset_index, task_path, verify_assets, verify_disk, verify_release


def fetch_guest_wheels(directory: Path):
    """Prepare the offline probe inputs on a connected host. Never install them here."""
    import requests
    from alvarezgui.node_agent.osworld_v2_compat import PLANNER_WHEELS, WEBSOCKET_WHEELS, WHEELS, verify_wheels

    directory.mkdir(parents=True, exist_ok=True)
    wheels = {**WHEELS, **PLANNER_WHEELS, **WEBSOCKET_WHEELS}
    for name, digest in wheels.items():
        target = directory / name
        if target.exists():
            continue  # Verify existing artifacts below; never overwrite them.
        project, version = name.split('-', 2)[:2]
        info = requests.get(f'https://pypi.org/pypi/{project}/{version}/json', timeout=30)
        info.raise_for_status()
        matches = [f['url'] for f in info.json()['urls'] if f['filename'] == name
                   and f['digests']['sha256'] == digest and f['url'].startswith('https://files.pythonhosted.org/')]
        if len(matches) != 1:
            raise ValueError(f'cannot locate pinned wheel: {name}')
        response = requests.get(matches[0], timeout=60)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != digest:
            raise ValueError(f'wheel digest mismatch: {name}')
        with target.open('xb') as dest:
            dest.write(response.content)
    verify_wheels(directory, wheels)
    print(f'Verified {len(wheels)} guest wheels: {directory}')


def fetch_planner_web(directory: Path):
    """Cache only the pinned scripts, stylesheets and fonts, not application data."""
    import requests
    from alvarezgui.node_agent.osworld_v2_compat import PLANNER_WEB, verify_planner_web

    directory.mkdir(parents=True, exist_ok=True)
    for url, digest in PLANNER_WEB.items():
        target = directory / Path(url).name
        if target.exists():
            continue
        response = requests.get(url, timeout=60, allow_redirects=False)
        if response.status_code != 200 or hashlib.sha256(response.content).hexdigest() != digest:
            raise ValueError(f'unexpected planner resource: {target.name}')
        with target.open('xb') as dest:
            dest.write(response.content)
    verify_planner_web(directory)
    print(f'Verified {len(PLANNER_WEB)} planner resources: {directory}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--code-only', action='store_true')
    mode.add_argument('--fetch-guest-wheels', action='store_true', help='Prepare pinned guest wheels for 002 and 022')
    mode.add_argument('--fetch-planner-web', action='store_true', help='Prepare pinned web dependencies for 002')
    mode.add_argument('--fetch-asset-index', action='store_true', help='Fetch pinned metadata only, not gated files')
    mode.add_argument('--smoke', metavar='ID', help='Run one local reset, WAIT, grade and destroy (e.g. 054)')
    parser.add_argument('--vm-dir', type=Path)
    args = parser.parse_args()
    hashes = verify_release(args.root)
    print(f'{v21.RELEASE} {v21.COMMIT}: {len(v21.IMAGES)} tasks, {len(hashes)} official hashes, '
          f"{len(v21.LANES['offline'])}/{len(v21.ONLINE)} internal routing OK")
    if args.fetch_planner_web:
        fetch_planner_web(args.root / 'cache/planner-web')
        return 0
    if args.fetch_guest_wheels:
        fetch_guest_wheels(args.root / 'cache/guest-wheels')
        return 0
    if args.smoke:
        from alvarezgui.config import Settings
        from alvarezgui.node_agent.factory import osworld_config
        from alvarezgui.node_agent.osworld_v2 import worker_runtime
        settings = Settings(osworld_v21_root=args.root.resolve())
        image = v21.PREFIX + args.smoke
        runtime = worker_runtime(settings, osworld_config(settings), probe_image=image)
        sid = 'probe_' + uuid.uuid4().hex
        runtime.create(sid, reference_timing=True, app_image=image)
        try:
            runtime.initialize_task(sid, 'osworld', image, '', reference_timing=True)
            obs = runtime.observe(sid)
            print('Initial frame:', obs['screen_width'], obs['screen_height'], obs['image_uri'])
            runtime.execute(sid, {'type': 'wait', 'duration_ms': 1000})
            result = runtime.finish_at_step_limit(sid)
            if not result['done']:
                raise RuntimeError('multi-phase probe incomplete; run a dedicated phase acceptance test')
            print('Grader returned:', result['reward']['total'], '(probe, not a model score)')
        finally:
            runtime.destroy(sid)
        return 0
    if args.code_only:
        return 0
    release = json.loads((args.root / 'benchmark_releases/osworld-v2.1.json').read_bytes())
    assets = Path(os.environ.get('OSWORLD_FILE_BASE_URL', ''))
    revision = release['assets']['commit']
    if args.fetch_asset_index:
        import requests
        if not assets.is_absolute() or not assets.name:
            parser.error('set OSWORLD_FILE_BASE_URL to the absolute gated asset directory')
        repo = release['assets']['repository']
        response = requests.get(f'https://huggingface.co/api/datasets/{repo}/revision/{revision}',
                                params={'blobs': 'true'}, timeout=30)
        response.raise_for_status()
        data = response.json()
        metadata = {'sha': data['sha'], 'files': data['siblings']}
        index = asset_index(metadata, revision)
        target = assets.with_name(assets.name + '.index.json')
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(metadata, sort_keys=True))
        print(f'Verified {len(index)} asset metadata entries: {target}')
        return 0
    missing = []
    for image in v21.IMAGES:
        try:
            task_path(args.root, hashes, image)
        except FileNotFoundError:
            missing.append(image)
    print(f'Python tasks verified: {len(v21.IMAGES) - len(missing)}/{len(v21.IMAGES)}')
    errors = []
    if missing:
        errors.append('missing gated task files')
    deps = [name for name in ('gymnasium', 'docker', 'websockets', 'playwright') if not find_spec(name)]
    if deps:
        errors.append('missing Python packages: ' + ', '.join(deps))
    if not assets.is_absolute() or not assets.is_dir() or not any(assets.iterdir()):
        errors.append('OSWORLD_FILE_BASE_URL must point to the local gated asset snapshot')
    else:
        try:
            verify_assets(assets, revision)
            print('Gated asset snapshot verified')
        except ValueError as exc:
            errors.append(str(exc))
    if not os.environ.get('WEBSITE_HOST_SUFFIX'):
        errors.append('missing WEBSITE_HOST_SUFFIX for full evaluation')
    ubuntu = release['provider_images']['docker']['ubuntu']
    archive = (args.vm_dir or args.root / 'docker_vm_data') / ubuntu['artifact_path']
    disk = archive.with_suffix('')
    if not disk.is_file():
        errors.append(f'missing VM disk: {disk}')
    else:
        verify_disk(disk)
        print('VM disk verified')
    if archive.is_file():
        with archive.open('rb') as stream:
            if 'sha256:' + hashlib.file_digest(stream, 'sha256').hexdigest() != ubuntu['artifact_sha256']:
                raise ValueError('VM archive digest mismatch')
        with zipfile.ZipFile(archive) as bundle, bundle.open(disk.name) as source:
            if hashlib.file_digest(source, 'sha256').hexdigest() != UBUNTU_DISK_SHA256:
                raise ValueError('pinned VM disk hash does not match the release')
        print('VM archive verified')
    for error in errors:
        print('BLOCKED:', error)
    print('Static checks only; require live setup, service isolation and grading acceptance before scheduling.')
    return int(bool(errors))


if __name__ == '__main__':
    raise SystemExit(main())
