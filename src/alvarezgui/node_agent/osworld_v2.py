"""OSWorld 2.1 worker. Official task code is imported only in a dedicated worker process."""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

from alvarezgui.action import scale_action_to_screen, validate_action
from alvarezgui.node_agent import osworld_v2_compat as compat, osworld_v2_tasks as v21
from alvarezgui.node_agent.android import _png_dimensions
from alvarezgui.node_agent.osworld import OsworldRuntime, _guest_commands
from alvarezgui.node_agent.runtime import RuntimeOperationError


def verify_release(root: Path) -> dict:
    """Validate the exported release without importing or executing it."""
    manifest = (root / 'benchmark_releases/osworld-v2.1.json').read_bytes()
    if hashlib.sha256(manifest).hexdigest() != '978686683bdf9f946703c1d316cbbd29c0e3ea97396e48d940ee92c597806ecf':
        raise ValueError('unexpected OSWorld 2.1 release manifest')
    release = json.loads(manifest)
    examples = root / 'evaluation_examples'
    for name, expected in [('test_v2', v21.IMAGES), ('test_v2_offline_no_internet', sorted(v21.LANES['offline']))]:
        ids = json.loads((examples / f'{name}.json').read_bytes())['tasks']
        if [v21.PREFIX + i for i in ids] != list(expected):
            raise ValueError(f'OSWorld 2.1 task index mismatch: {name}')
    files = [root / 'task_loader.py', *(root / 'desktop_env').rglob('*.py'),
             examples / 'task_class/generated_task_utils.py', examples / 'task_class/__init__.py']
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(str(path.relative_to(root)).encode() + b'\0' + hashlib.sha256(path.read_bytes()).digest())
    if digest.hexdigest() != 'f09e1f372ccc64ac26943df5ec8553d76520e74c53487800fc2bad048c986e60':
        raise ValueError(f'expected unmodified OSWorld 2.1 runtime at {v21.COMMIT}')
    index = release['task_hash_manifest']
    hashes = (root / index['path']).read_bytes()
    if 'sha256:' + hashlib.sha256(hashes).hexdigest() != index['sha256']:
        raise ValueError('invalid OSWorld 2.1 task hash manifest')
    return json.loads(hashes)['files']


def task_path(root, hashes, image):
    if image not in v21.IMAGES:
        raise ValueError('unknown OSWorld 2.1 task')
    path = root / 'evaluation_examples/task_class' / f'task_{image.removeprefix(v21.PREFIX)}.py'
    if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[path.name]['sha256']:
        raise ValueError(f'OSWorld 2.1 task hash mismatch: {path.name}')
    return path


# Measured from the sole qcow2 member of the SHA256-verified Ubuntu x86 release ZIP.
# The publisher pins the compressed archive; workers need only keep the extracted disk.
UBUNTU_DISK_SHA256 = '28b617987f3edf14edd835069cdde6a6e4708be8e4ae4eb957200d5da335186a'


def verify_disk(path: Path) -> None:
    with path.open('rb') as disk:
        if hashlib.file_digest(disk, 'sha256').hexdigest() != UBUNTU_DISK_SHA256:
            raise ValueError('OSWorld 2.1 Ubuntu disk digest mismatch')


# SHA256 of canonical {path: [size, LFS SHA256 or git blob id]} from the gated
# repository's public metadata at 384b3834. Do not redistribute the file listing.
ASSET_INDEX_SHA256 = 'c06428dfe612187dc1baab97793180cf17bb468ede2c7e00c6e9edb831eaa669'


def asset_index(metadata: dict, revision: str) -> dict:
    index = {f['rfilename']: [f['size'], f['lfs']['sha256'] if f.get('lfs') else f['blobId']]
             for f in metadata['files']}
    digest = hashlib.sha256(json.dumps(index, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if metadata['sha'] != revision or digest != ASSET_INDEX_SHA256:
        raise ValueError('OSWorld 2.1 asset index mismatch')
    return index


def verify_asset(path: Path, size: int, expected: str) -> None:
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError(f'missing or incomplete OSWorld asset: {path.name}')
    with path.open('rb') as stream:
        if len(expected) == 40:
            # Git's blob object id includes its type and byte length.
            actual = hashlib.file_digest(stream, lambda: hashlib.sha1(f'blob {size}\0'.encode(), usedforsecurity=False))
        else:
            actual = hashlib.file_digest(stream, 'sha256')
    if actual.hexdigest() != expected:
        raise ValueError(f'OSWorld asset digest mismatch: {path.name}')


def verify_assets(directory: Path, revision: str) -> None:
    index_path = directory.with_name(directory.name + '.index.json')
    if not index_path.is_file():
        raise ValueError(f'missing OSWorld asset index: {index_path}')
    index = asset_index(json.loads(index_path.read_bytes()), revision)
    for name, (size, expected) in index.items():
        verify_asset(directory / name, size, expected)


# Docker save/load drops RepoDigests. This is the immutable linux/amd64 config
# ID verified against the pinned registry digest, including all six rootfs layers.
UBUNTU_IMAGE_ID = 'sha256:fe8d9a5e5ad6c593d059887ea2c790481b3f32dd42fa961f2441cdbbe2c70cf4'


def verify_runtime_image(runtime):
    details, = json.loads(runtime._docker('image', 'inspect', runtime.config.image).stdout)
    if (details.get('Id') != UBUNTU_IMAGE_ID or details.get('Os') != 'linux'
            or details.get('Architecture') != 'amd64'):
        raise ValueError('OSWorld 2.1 requires the pinned linux/amd64 image')


def worker_runtime(settings, config, *, probe_image=None):
    root, report = settings.osworld_v21_root, settings.osworld_v21_acceptance
    if (root is None or (report is None and not probe_image) or settings.server_mode != 'worker'
            or settings.osworld_eval_timing != 'reference' or config.screen != (1920, 1080)
            or config.template_dir or config.fixture_dir or config.fixture_cache_dir or config.desktop_agent
            or config.guest_proxy or config.desktop_proxy or not config.kvm):
        raise ValueError('OSWorld 2.1 requires a dedicated reference worker without V1 overrides')
    if probe_image is not None:
        if probe_image not in v21.IMAGES:
            raise ValueError('unknown OSWorld 2.1 smoke task')
        images = {probe_image}
        lane = None  # Local probe only. Never advertise unaccepted tasks in a heartbeat.
    else:
        acceptance = json.loads(report.read_bytes())
        lane = acceptance['lane']
        ids = acceptance['tasks']
        if (acceptance['commit'] != v21.COMMIT or acceptance['node_id'] != settings.node_id
                or lane not in v21.LANES or not isinstance(ids, list) or not ids):
            raise ValueError('invalid OSWorld 2.1 worker acceptance report')
        images = frozenset(v21.PREFIX + i for i in ids)
        if not images <= v21.LANES[lane] or len(images) != len(ids):
            raise ValueError('invalid OSWorld 2.1 task partition')
    assets = Path(os.environ.get('OSWORLD_FILE_BASE_URL', ''))
    if not assets.is_absolute() or not assets.is_dir() or not any(assets.iterdir()):
        raise ValueError('set OSWORLD_FILE_BASE_URL to the local gated asset snapshot')
    hashes = verify_release(root)
    manifest = json.loads((root / 'benchmark_releases/osworld-v2.1.json').read_bytes())
    ubuntu = manifest['provider_images']['docker']['ubuntu']
    if (config.image not in (ubuntu['runtime_image'], UBUNTU_IMAGE_ID)
            or not config.vm_image or not config.vm_image.is_file()
            or config.vm_image.name != ubuntu['artifact_path'].removesuffix('.zip')
            or (not probe_image and acceptance['assets_commit'] != manifest['assets']['commit'])):
        raise ValueError('OSWorld 2.1 requires the pinned Ubuntu VM, Docker runtime and asset revision')
    roles = set()
    if probe_image is None:
        from alvarezgui.node_agent.osworld_v2_services import verify_worker_services
        roles = verify_worker_services((task_path(root, hashes, image) for image in sorted(images)), os.environ)
    verify_assets(assets, manifest['assets']['commit'])
    verify_disk(config.vm_image)
    runtime = OsworldV21Runtime(config, root, images, hashes)
    verify_runtime_image(runtime)
    if 'judge' in roles:
        from desktop_env.evaluators import model_client
        runtime.grading_client = model_client
    runtime.lane = lane
    return runtime


def score_of(result):
    value = result['score'] if isinstance(result, dict) else result
    if isinstance(value, bool) or not math.isfinite(float(value)) or not 0 <= float(value) <= 1:
        raise ValueError('invalid OSWorld 2.1 score')
    json.dumps(result, allow_nan=False)
    return float(value)


class Episode:
    """Follow lib_run_single.py's phase gates and per-phase step budget in one VM."""
    def __init__(self, env, task, *, grading_client=None):
        self.env = env
        self.grading_client = grading_client
        self.phases = getattr(task, 'get_phases', lambda: [])() or []
        self.results = []
        self.phase_start = 0
        self.steps = 0
        self.finished = False
        env.reset(task_config=task)
        time.sleep(60)
        self._start_phase()

    def _start_phase(self):
        if self.phases:
            phase = self.phases[len(self.results)]
            if self.results:
                self.env._step_no = 0
                self.env.action_history.clear()
                self.env._traj_no += 1
                phase['setup'](self.env.setup_controller, use_proxy=False)
                self.env.is_environment_used = True
                time.sleep(phase.get('pause_after_setup_seconds', 5) or 0)
            self.env.instruction = phase['instruction']
        if not isinstance(self.env.instruction, str) or not self.env.instruction.strip():
            raise RuntimeOperationError('missing OSWorld 2.1 instruction')
        self.phase_index = len(self.results) + 1
        self.dialogue = []
        self.phase_start = self.steps
        self.frame = self.env._get_obs()['screenshot']

    def ask(self, question):
        if self.finished:
            raise RuntimeOperationError('OSWorld 2.1 episode already graded')
        simulator = self.env.user_simulator
        # lib_run_single.DEFAULT_USER_RESPONSE; do not disclose which tasks use the simulator.
        answer = (simulator.respond(question) if simulator is not None else
                  'I have no further information to provide. '
                  'I trust you can figure it out based on the current observation and the instruction. '
                  'Please proceed with the next action. DO NOT ask me any more questions for this task.')
        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeOperationError('OSWorld user simulator did not answer')
        self.steps += 1
        self.dialogue.append({'question': question, 'user_response': answer})
        return {'done': False, 'reward': {'total': 0.0, 'success': False, 'user_response': answer}}

    def step(self, command, pause=0):
        if self.finished:
            raise RuntimeOperationError('OSWorld 2.1 episode already graded')
        obs, _, done, _ = self.env.step(command, pause=pause)
        self.steps += 1
        self.frame = obs['screenshot']
        if done:
            return self.grade('infeasible' if command == 'FAIL' else 'terminate')
        return {'done': False, 'reward': {'total': 0.0, 'success': False}}

    def _evaluate(self, evaluate, *args):
        if self.grading_client is None:
            return evaluate(*args)
        from alvarezgui.node_agent.osworld_v2_services import checked_grading
        with checked_grading(self.grading_client):
            return evaluate(*args)

    def grade(self, reason):
        if self.finished:
            raise RuntimeOperationError('OSWorld 2.1 episode already graded')
        self.finished = True
        if self.phases:
            phase = self.phases[len(self.results)]
            score = score_of(self._evaluate(phase['evaluate'], self.env))
            index = len(self.results) + 1
            self.results.append(dict(phase_index=index, phase_name=phase.get('name', f'Phase {index}'),
                                     instruction=self.env.instruction, score=score, termination_reason=reason))
            threshold = phase.get('gate_min_score')
            stop = (threshold is not None and score < float(threshold)) or (phase.get('gate') and score <= 0)
            if not stop and index < len(self.phases):
                self._start_phase()
                self.finished = False
                return {'done': False, 'reward': {'total': 0.0, 'success': False, 'phase': self.results[-1]}}
            result = dict(score=round(min(1.0, sum(p['score'] for p in self.results)), 4), phase_results=self.results)
        else:
            result = self._evaluate(self.env.evaluate)
        score = score_of(result)
        return {'done': True, 'reward': dict(total=score, progress=score, success=score >= 1,
                reward_version=v21.RELEASE, osworld_timing='reference', termination_reason=reason,
                osworld_result=result)}


def attached_env(root):
    # desktop_env has the same import name in V1. Never swap modules under a live worker.
    for name in ('desktop_env', 'task_loader'):
        if name in sys.modules and not Path(sys.modules[name].__file__).resolve().is_relative_to(root):
            raise RuntimeOperationError('OSWorld 2.1 needs a separate worker process')
    # The pinned SetupController otherwise logs HTTP failures (including guest
    # command timeouts) and continues, allowing an uninitialized VM to score 0.
    # Set only inside the dedicated V2 process, before any task can be loaded.
    os.environ['OSWORLD_STRICT_SETUP_TRANSPORT'] = '1'
    sys.path.insert(0, str(root))
    from desktop_env.desktop_env import DesktopEnv, PythonController, SetupController
    from desktop_env.providers.volume import verify_linux_guest_volume
    from task_loader import load_task_from_file

    class CheckedController(PythonController):
        # DesktopEnv.step discards the transport result. A failed action is not a measured zero.
        def execute_python_command(self, command):
            result = super().execute_python_command(command)
            if not isinstance(result, dict) or result.get('returncode') != 0 or result.get('status') == 'error':
                raise RuntimeOperationError('OSWorld 2.1 desktop action failed or outcome unknown')
            return result

    class AttachedEnv(DesktopEnv):
        """Only replace VM ownership/port allocation; upstream reset, step and grade stay intact."""
        def __init__(self, runtime, sid, task):
            self.runtime, self.sid = runtime, sid
            super().__init__(provider_name='docker', path_to_vm=str(runtime.config.vm_image),
                             cache_dir=str(runtime._cache_dir(sid).resolve()), headless=True,
                             require_a11y_tree=False, force_disable_recording=True,
                             screen_size=runtime.config.screen, volume_size=task.get('volume_size'))

        def _start_emulator(self):
            port = self.runtime._port_for[self.sid]
            self.vm_ip = '127.0.0.1'
            self.server_port, self.chromium_port, self.vlc_port = port, port + 1, port + 2
            self.controller = CheckedController(vm_ip=self.vm_ip, server_port=port)
            self.setup_controller = SetupController(vm_ip=self.vm_ip, server_port=port, chromium_port=port + 1,
                vlc_port=port + 2, cache_dir=self.cache_dir_base, client_password=self.client_password,
                screen_width=self.screen_width, screen_height=self.screen_height)
            self._finalize_volume()
            if self.volume_size is not None:
                verify_linux_guest_volume(self.setup_controller, self.volume_size)

        def _call_task_setup(self, task_config, use_proxy):
            if self.runtime.setup_profile is None:
                return super()._call_task_setup(task_config, use_proxy)
            controller = compat.OfflineSetup(self.setup_controller, task_config['id'], self.runtime.root / 'cache/guest-wheels')
            task_config.setup(controller, use_proxy=use_proxy)
            controller.verify()

        def _revert_to_snapshot(self):
            # Upstream retries failed setups only after a clean boot.
            self.runtime._remove_container(self.runtime._container_name(self.sid))
            self.runtime._docker_run(self.sid, self.runtime._port_for[self.sid])
            self.runtime._wait_ready(self.sid)

    return AttachedEnv, load_task_from_file


class OsworldV21Runtime(OsworldRuntime):
    def __init__(self, config, root, images, hashes, *, setup_profile=None):
        if setup_profile is not None:
            allowed = {v21.PREFIX + task for task in compat.COMMANDS}
            if setup_profile != compat.PROFILE or not images or not set(images) <= allowed:
                raise ValueError('unsupported offline setup profile or task')
            for image in images:
                compat.verify_inputs(root, image.removeprefix(v21.PREFIX))
        self.setup_profile = setup_profile
        super().__init__(config)
        self.root = root.resolve()
        self.images = images
        self.hashes = hashes
        for image in images:
            task_path(self.root, self.hashes, image)
        self.env_class, self.loader = attached_env(self.root)
        self.episodes = {}
        self.pending = {}
        self.grading_client = None
        self.lane = None  # Only worker_runtime assigns an accepted lane, never a diagnostic probe.

    def create(self, sandbox_id, *, reference_timing=False, app_image=None):
        if not reference_timing or app_image not in self.images:
            raise RuntimeOperationError('OSWorld 2.1 requires an accepted evaluation task on its assigned lane')
        task = self.loader(str(task_path(self.root, self.hashes, app_image)))
        if (task.get('id') != app_image.removeprefix(v21.PREFIX)
                or (task.get('platform') or 'linux').strip().lower() not in ('linux', 'ubuntu')):
            raise RuntimeOperationError('OSWorld 2.1 task identity or platform mismatch')
        self.pending[sandbox_id] = task
        try:
            return super().create(sandbox_id, reference_timing=True)
        except BaseException:
            self.pending.pop(sandbox_id, None)
            raise

    def _screenshot(self, sandbox_id, timeout=None):
        # The V2 guest answers /screenshot at 1280x800 during login. The inherited
        # readiness loop retries RuntimeOperationError, including after reset retries.
        frame = super()._screenshot(sandbox_id, timeout)
        size = _png_dimensions(frame)
        if size != self.config.screen:
            raise RuntimeOperationError(f'OSWorld 2.1 desktop still starting: {size}, expected {self.config.screen}')
        return frame

    def _cold_boot_args(self, sandbox_id: str) -> list[str]:
        size = self.pending[sandbox_id].get('volume_size')
        # The pinned Ubuntu system disk is 50 GiB. Never shrink it. DISK_SIZE
        # controls a different disk in /storage, not the root filesystem.
        if size is None or int(size) <= 50:
            return super()._cold_boot_args(sandbox_id)
        # install.sh detects /boot.qcow2 directly when /System.qcow2 is absent.
        # Only the disposable container layer is writable, including on reset.
        script = ('qemu-img create -f qcow2 -F qcow2 -b /base.qcow2 /boot.qcow2 "$1"\n'
                  'exec /run/entry.sh')
        return ['-v', f'{self.config.vm_image}:/base.qcow2:ro', '--entrypoint', '/usr/bin/tini',
                self.config.image, '-s', '--', '/bin/sh', '-ec', script, 'osworld-v21', f'{int(size)}G']

    def initialize_task(self, sandbox_id, task_type, app_image, instruction, *, reference_timing=False):
        task = self.pending[sandbox_id]
        if not reference_timing or task_type != 'osworld' or app_image != v21.PREFIX + task['id']:
            raise RuntimeOperationError('OSWorld 2.1 dispatch changed during allocation')
        env = self.env_class(self, sandbox_id, task)
        self._environments[sandbox_id] = env
        episode = Episode(env, task, grading_client=self.grading_client)
        if self.lane == 'online':
            from alvarezgui.node_agent.osworld_v2_pages import require_public_tabs
            require_public_tabs(env, task['id'])
        self.episodes[sandbox_id] = episode
        return {'instruction': env.instruction}

    def observe(self, sandbox_id):
        episode = self.episodes[sandbox_id]
        if not episode.frame or _png_dimensions(episode.frame) != self.config.screen:
            raise RuntimeOperationError('missing or unexpected OSWorld 2.1 frame')
        return dict(self._save_frame(self._get(sandbox_id), episode.frame, *self.config.screen),
                    phase_start=episode.phase_start, phase_index=episode.phase_index,
                    phase_instruction=episode.env.instruction, user_dialogue=list(episode.dialogue))

    def execute(self, sandbox_id, action):
        episode = self.episodes[sandbox_id]
        try:
            action = validate_action({k: v for k, v in action.items() if k != 'thought'}, 'desktop', allow_ask_user=True)
        except ValueError:
            return {'done': False, 'reward': {'total': 0.0, 'success': False, 'invalid_action': True}}
        kind = action['type']
        if kind == 'ask_user':
            return episode.ask(action['question'])
        if kind == 'wait':
            # DesktopEnv.step sleeps twice for WAIT.
            return episode.step('WAIT', min(action['duration_ms'], 30000) / 2000)
        if kind in ('terminate', 'infeasible'):
            return episode.step('DONE' if kind == 'terminate' else 'FAIL')
        commands = _guest_commands(scale_action_to_screen(action, *self.config.screen))
        if not commands:
            raise RuntimeOperationError('unsupported OSWorld 2.1 desktop action')
        return episode.step('; '.join(commands))

    def finish_at_step_limit(self, sandbox_id):
        return self.episodes[sandbox_id].grade('max_steps')

    def destroy(self, sandbox_id):
        self.pending.pop(sandbox_id, None)
        self.episodes.pop(sandbox_id, None)
        env = self._environments.pop(sandbox_id, None)
        try:
            if env is not None:
                env.close()
        finally:
            sandbox = super().destroy(sandbox_id)
        return sandbox
