"""Private Docker/KVM diagnostics. Online tasks require a separate explicit mode."""
import argparse
from contextlib import contextmanager, ExitStack, nullcontext, suppress
from ipaddress import IPv4Address
import socket
import socketserver
import hashlib
import math
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import tempfile
import time

from alvarezgui.node_agent import osworld_v2_tasks as v21
from alvarezgui.node_agent.osworld import OsworldConfig
from alvarezgui.node_agent.osworld_v2 import UBUNTU_IMAGE_ID as IMAGE_ID, OsworldV21Runtime, verify_disk, verify_release, verify_assets

if __package__:
    from . import check_osworld_v2_batch as batch, osworld_v21_hosted as hosted, osworld_v21_slots as slots
else:
    import check_osworld_v2_batch as batch
    import osworld_v21_hosted as hosted
    import osworld_v21_slots as slots

# Local archive of the pinned linux/amd64 runtime.
ARCHIVE = 'f12fc773cf11bd15377e53abfc63d84acf29342d7dfcf645b5aa528d2f00e182'


# Keep no-mirror controls separate, including Studio's original hidden logo.
PLAIN_SITES = ('013', '019', '020', '052', '065', '068', '098', '100', '101')
IMAGE_SITES = ('005', '007', '008', '018', '021', '028', '031', '038', '043', '046', '069',
               '070', '073', '091', '102')
WEB_TASKS = (*PLAIN_SITES, *IMAGE_SITES, *batch.web.TASK_STREAMS)
APP_TASKS = ('002', '022', '024', '029', '030', '047', '061', '064', '089', '093', '094',
             '103', '104', '105', '106', '107')
HOSTED_PROFILES = {'026': batch.web.IMAGE_PROFILE, '057': batch.web.PROFILE, '072': batch.web.IMAGE_PROFILE,
                   '081': batch.web.PROFILE, '082': batch.aws.PROFILE}
REQUESTED_GIB = {'023': 32, '030': 50, '033': 50, '047': 60, '048': 64, '057': 80, '059': 60,
                 '061': 50, '064': 50, '071': 50, '076': 60, '077': 60, '080': 60, '082': 100,
                 '088': 60, '091': 60, '107': 80, '108': 80}
ONLINE_TASKS = tuple(sorted(image.removeprefix(v21.PREFIX) for image in v21.LANES['online']))
ONLINE_SITES = set(ONLINE_TASKS).intersection(batch.web.SITES)
SETUP_SCOPE = 'private-docker-online-setup-only'
ONLINE_SCOPE = 'private-docker-online-wait-only'
JUDGE_SCOPE = 'private-docker-live-judge-wait-only'
INPUT_SCOPE = 'private-docker-judge-input-only'
JUDGE_TASKS = tuple(sorted(batch.judge.TASKS))
DESKTOP_TASKS = ('001', '003', '004', '010', '012', '025', '034', '040', '042', '044', '045', '048',
                 '049', '051', '053', '054', '059', '063', '066', '067', '076', '080', '084', '085',
                 '088', '092', '108')
TASKS = (*DESKTOP_TASKS, *WEB_TASKS, *APP_TASKS, *HOSTED_PROFILES)
INSTALL_MEDIA = {
    '061': (batch.compat.DARKTABLE, '/ow21-darktable.squashfs'),
    '064': (batch.libero.PACKAGE_MEDIA, '/ow21-libero.tar'),
    '082': (batch.aws.MEDIA, '/ow21-guest-aws.tar'),
    '093': (batch.compat.KDE_SNAP, '/ow21-kde.snap'),
}
CLAIM_READY = 'isolated-web-v3-images-chrome-ready'


def attach_claim_ready(runtime, row):
    """005-only diagnostic: wait for first Chrome startup before its one official new-tab launch."""
    import requests

    class ReadyEnv(runtime.env_class):
        def _call_task_setup(self, task_config, use_proxy):
            if task_config['id'] != '005' or use_proxy:
                raise RuntimeError('unexpected Chrome readiness profile')
            controller = self.setup_controller
            launch = controller.launch
            row.pop('chrome_ready_ms', None)

            def launch_when_ready(command, *args, **kwargs):
                if command[:2] == ['google-chrome', '--new-tab']:
                    if 'chrome_ready_ms' in row:
                        raise RuntimeError('unexpected second new-tab launch')
                    start = time.monotonic()
                    with requests.Session() as session:
                        session.trust_env = False

                        def ready():
                            response = session.get(f'http://127.0.0.1:{self.chromium_port}/json/version',
                                                   timeout=2, allow_redirects=False)
                            return response.status_code == 200 and bool(response.json().get('webSocketDebuggerUrl'))

                        hosted.wait_ready(ready, 'Chrome', 30)
                    row['chrome_ready_ms'] = round((time.monotonic() - start) * 1000)
                return launch(command, *args, **kwargs)

            controller.launch = launch_when_ready
            try:
                super()._call_task_setup(task_config, use_proxy)
                if 'chrome_ready_ms' not in row:
                    raise RuntimeError('missing new-tab launch')
            finally:
                del controller.launch

    runtime.env_class = ReadyEnv


@contextmanager
def mock_sites(base, work, row, vm_stack):
    task = row['task']
    if task == '029':
        # Classify external image sources only. No mirror or website router.
        yield batch.web.verified_images(*batch.image_catalog(base / 'release')), None
        return
    if task not in WEB_TASKS and task not in HOSTED_PROFILES and task not in batch.judge.WEB_TASKS and task not in ONLINE_SITES:
        yield None, None
        return
    web = batch.web
    names = web.SITES[task]
    sites_dir = base / 'isolated-web'
    web.verify_builds(sites_dir, names)
    assets, index = batch.image_catalog(base / 'release')
    images = web.verified_images(assets, index)
    os.environ['WEBSITE_HOST_SUFFIX'] = web.SUFFIX
    profile = HOSTED_PROFILES.get(task, web.PROFILE)
    if task == '082':
        batch.aws.verify_media(base / 'release')
    if (task in IMAGE_SITES or task in web.TASK_STREAMS or task in batch.judge.WEB_TASKS
            or profile == web.IMAGE_PROFILE or row.get('setup_profile') == batch.net.SITE_IMAGES):
        batch.save(work / 'images.json', {url: str(path) for url, path in images.items()})
        os.environ['OW21_IMAGES'] = '1'
        profile = web.IMAGE_PROFILE
    if task in web.TASK_STREAMS:
        streams = web.verified_streams(assets, index, task)
        batch.save(work / 'streams.json', {url: str(path) for url, path in streams.items()})
        os.environ['OW21_STREAMS'] = '1'
        profile = web.STREAM_PROFILE
    with web.isolated_sites(sites_dir, task, work, vm_stack=vm_stack) as docker:
        if task in ONLINE_SITES:
            profile = row['setup_profile']
        row.update(sites=names, setup_profile=profile, site_sessions_checked=True)
        if docker is not None:
            service, = hosted.SITES.intersection(names)
            row['hosted_service'] = service
        if task == '081':
            row['compiler_pdf_verified'] = True
        yield images, docker


SERVICE_CONTAINERS = {'gitlab': ['gitlab'], 'overleaf': ['mongo', 'overleaf', 'redis']}


def running_services(docker, service):
    names = sorted(docker('ps', '--format', '{{.Names}}').stdout.decode().split())
    if names != SERVICE_CONTAINERS[service]:
        raise RuntimeError('unexpected running service containers')
    return names


@contextmanager
def private_services(base, work, row):
    # Keep the daemon alive through site teardown. Never start a second daemon on the same socket.
    with ExitStack() as vm_stack:
        with mock_sites(base, work, row, vm_stack) as (images, docker):
            if docker is None:
                docker = vm_stack.enter_context(hosted.daemon(work, vm_bridge=True, nested_docker=row['task'] == '082'))
            service = row.get('hosted_service')
            if service:
                row['services_before'] = running_services(docker, service)
            yield images, docker
            row['stage'] = 'cleanup'
            if service:
                row['services_after'] = running_services(docker, service)
        if docker('ps', '-aq').stdout.strip() or docker('volume', 'ls', '-q').stdout.strip():
            raise RuntimeError('probe resources remain')
        row['docker_empty'] = True


class SiteBridge(socketserver.BaseRequestHandler):
    def handle(self):
        # Only the local mock HTTP router, which itself checks the Host allowlist.
        with suppress(OSError), socket.create_connection(('127.0.0.1', 80), timeout=30) as upstream:
            self.request.settimeout(30)
            batch.net.relay(self.request, upstream)


@contextmanager
def bridge_sites(docker, runtime, row):
    online = row.get('lane') == 'online'
    if not row.get('sites') and not online:
        yield
        return
    network = json.loads(docker('network', 'inspect', 'bridge').stdout)[0]
    gateway = IPv4Address(network['IPAM']['Config'][0]['Gateway'])
    if network['Driver'] != 'bridge' or not gateway.is_private or gateway.is_loopback or gateway.is_unspecified:
        raise RuntimeError('expected a private Docker gateway')
    with ExitStack() as stack:
        if row.get('sites'):
            batch.web.attach_guest(runtime, row['sites'], site_ip=str(gateway))
            stack.enter_context(batch.net.serving(socketserver.ThreadingTCPServer((str(gateway), 80), SiteBridge), None))
        if row.get('task') == '082':
            if str(gateway) != hosted.NESTED_BRIDGE.split('/')[0]:
                raise RuntimeError('unexpected outer 082 gateway')
            row['aws_outer_gateway'] = str(gateway)
            batch.aws.attach_guest(runtime, row)
        if online:
            blocked = row['scope'] == SETUP_SCOPE
            stack.enter_context(batch.net.bridge(os.environ['TMPDIR'], address=str(gateway), blocked=blocked))
            batch.net.attach_guest(runtime, row, proxy_host=str(gateway), blocked=blocked)
            row['proxy_gateway'] = str(gateway)
        yield


def aws_run_args(args):
    # The official 082 controller contacts vm_ip:3000. Keep the extra forward private to this probe.
    ports = 'USER_PORTS=5000,9222,8080'
    if args[0] != 'run' or args.count(ports) != 1:
        raise RuntimeError('unexpected 082 VM ports')
    i = args.index(ports)
    return [*args[:i], ports + ',3000', '-p', '127.0.0.1:3000:3000', *args[i + 1:]]


def verify_container(data, disk, port, *, expanded=False, aws=False):
    destination = '/base.qcow2' if expanded else '/System.qcow2'
    mounts = [m for m in data['Mounts'] if m['Destination'] == destination]
    if (data['Image'] != IMAGE_ID or not data['State']['Running'] or len(mounts) != 1
            or mounts[0]['Source'] != str(disk) or mounts[0]['RW'] is not False
            or not any(d['PathInContainer'] == '/dev/kvm' for d in data['HostConfig']['Devices'])):
        raise RuntimeError('unexpected VM image, device or mount')
    expected = {'5000/tcp': port, '9222/tcp': port + 1, '8080/tcp': port + 2}
    if aws:
        expected['3000/tcp'] = 3000
    actual = {key: entries for key, entries in data['NetworkSettings']['Ports'].items() if entries}
    if actual != {k: [{'HostIp': '127.0.0.1', 'HostPort': str(v)}] for k, v in expected.items()}:
        raise RuntimeError('unexpected published VM endpoints')


def guest_storage(env, task):
    # Probe the mounted root, not Docker's additional /storage disk. Use a
    # boot ID hash rather than leaving a marker on the benchmark desktop.
    size = env.task_config.get('volume_size')
    if size != REQUESTED_GIB.get(task):
        raise RuntimeError('unexpected task volume request')
    # A 50 GiB virtual disk does not imply a 50 GiB mounted filesystem.
    # The pinned guest has a smaller partition until expansion is requested.
    reply = env.controller.execute_python_command(
        'import hashlib, os, json, subprocess; from pathlib import Path; '
        's=os.statvfs("/"); dev=subprocess.check_output(["findmnt","-no","SOURCE","/"],text=True).strip(); '
        'device=subprocess.check_output(["lsblk","-no","PKNAME",dev],text=True).strip(); '
        'print(json.dumps([hashlib.sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes()).hexdigest(),'
        's.f_blocks*s.f_frsize, int((Path("/sys/class/block")/device/"size").read_text())*512]))')
    boot, root_bytes, disk_bytes = json.loads(reply['output'])
    if len(boot) != 64 or any(c not in '0123456789abcdef' for c in boot):
        raise RuntimeError('invalid guest boot identity')
    # 023 requests 32 GiB, but the pinned 50 GiB system disk must never shrink.
    if (disk_bytes != max(size or 0, 50) * 1024**3 or not 0 < root_bytes <= disk_bytes
            or ((size or task == '093') and root_bytes < (size or 50) * 1024**3 * .95)):
        raise RuntimeError('unexpected root disk or incomplete filesystem expansion')
    return dict(root_bytes=root_bytes, disk_bytes=disk_bytes, requested_gib=size, boot_hash=boot)


def verify_first_gate(ep, result):
    """Require the actual 069 WAIT to stop at the first gate. Export no instructions."""
    if (len(ep.phases) != 4 or ep.phase_index != 1 or ep.steps != 1 or ep.phase_start != 0
            or not ep.finished or not result['done'] or len(ep.results) != 1):
        raise RuntimeError('unexpected 069 phase progression')
    phase = ep.results[0]
    gate = ep.phases[0]['gate_min_score']
    if (gate != .35 or phase['phase_index'] != 1 or phase['termination_reason'] != 'max_steps'
            or not 0 <= phase['score'] < gate or result['reward']['total'] != round(phase['score'], 4)):
        raise RuntimeError('unexpected 069 gate result')
    return dict(phase_count=4, graded_phases=1, steps=ep.steps, first_gate=gate, stopped_at_gate=True)


def judge_profile(task):
    if task not in JUDGE_TASKS:
        raise ValueError('unexpected judge task')
    return batch.judge.profile(batch.web.IMAGE_PROFILE if task in batch.judge.WEB_TASKS else 'strict')


def child(base, disk, output, task, *, shared=False, shared_web=False, recovery=False, claim_ready=False,
          live_judge=False, judge_input=False, online=False, setup_only=False, mirror_site_images=False,
          positive=False):
    if os.getpid() != 1 or not output.is_relative_to('/home') or not output.is_relative_to(base):
        raise RuntimeError('requires isolated probe directory')
    work = Path(os.environ['HOME']).resolve()
    root, archive = base / 'release', base / 'docker-v21/runtime.tar'
    if claim_ready and task != '005':
        raise ValueError('Chrome readiness is restricted to 005')
    lane = 'online' if online or setup_only else 'offline'
    if (task not in (*TASKS, *JUDGE_TASKS, *ONLINE_TASKS) or v21.PREFIX + task not in v21.LANES[lane]
            or int(live_judge) + int(judge_input) != int(task in JUDGE_TASKS)
            or (online and setup_only) or (mirror_site_images and task not in batch.net.IMAGE_TASKS)):
        raise ValueError('unsupported task or probe mode')
    row = dict(scope='private-docker-wait-only', task=task, release=v21.COMMIT, model=None, stage='verify',
               namespaces={name: os.readlink('/proc/self/ns/' + name) for name in ('net', 'mnt', 'pid')})
    if positive:
        if task not in ('015', '076', '092') or shared or shared_web or recovery or claim_ready:
            raise ValueError('unsupported positive control')
        row['scope'] = 'private-docker-partial-positive-only'
    if lane == 'online':
        profile = batch.net.SITE_IMAGES if mirror_site_images else batch.net.PROFILE
        if online and task == '075':
            profile = batch.net.FIGMA_PROFILE
        row.update(lane=lane, scope=SETUP_SCOPE if setup_only else ONLINE_SCOPE, setup_profile=profile)
    if judge_input:
        row.update(scope=INPUT_SCOPE, setup_profile='strict')
    if live_judge:
        row.update(scope=JUDGE_SCOPE, judge_id=os.environ['OW21_JUDGE_ID'])
    if recovery:
        if shared or shared_web or task != '001':
            raise ValueError('recovery requires the fixed desktop cohort')
        shared = True
    if shared or shared_web:
        # 038 uses the union of the sites needed by the whole web cohort.
        if task != ('038' if shared_web else '001') or (shared and shared_web):
            raise ValueError('shared slots require the fixed offline cohort')
        row['scope'] = slots.RECOVERY_SCOPE if recovery else slots.WEB_SCOPE if shared_web else 'private-docker-shared-slots'
    if task in batch.effects.TARGETS:
        row['grade_trace'] = {}
    try:
        subprocess.run(['ip', 'link', 'set', 'lo', 'up'], check=True)
        hashes = verify_release(root)
        manifest = json.loads((root / 'benchmark_releases/osworld-v2.1.json').read_bytes())
        row['image_ref'] = manifest['provider_images']['docker']['ubuntu']['runtime_image']
        verify_disk(disk)
        verify_assets(Path(os.environ['OSWORLD_FILE_BASE_URL']), manifest['assets']['commit'])
        hosted.verify(archive, ARCHIVE)
        row['stage'] = 'private_services'
        batch.save(output / 'status.json', row)
        with private_services(base, work, row) as (images, docker):
            if Path(docker('info', '--format', '{{.DockerRootDir}}').stdout.decode().strip()) != work / 'docker':
                raise RuntimeError('unexpected Docker root')
            for family in ('-4', '-6'):
                if subprocess.check_output(['ip', family, 'route', 'show', 'default']).strip():
                    raise RuntimeError('unexpected default route')
            if lane == 'online':
                row['no_default_route'] = True
            row['stage'] = 'image_load'
            docker('load', '-i', str(archive))
            actual = docker('image', 'inspect', '--format', '{{.Id}}', 'ow21/runtime:locked').stdout.decode().strip()
            if actual != IMAGE_ID:
                raise RuntimeError('image identity mismatch')
            row['image_id'] = actual
            os.environ['DOCKER_HOST'] = hosted.SOCKET
            row['stage'] = 'runtime'
            image = v21.PREFIX + row['task']
            config = OsworldConfig('docker', work / 'state', root, image=IMAGE_ID, vm_image=disk, port_base=26400)

            if task in INSTALL_MEDIA:
                name, mount = INSTALL_MEDIA[task]
                media = root / 'cache' / name

            class Probe(OsworldV21Runtime):
                def _cold_boot_args(self, sandbox_id):
                    args = super()._cold_boot_args(sandbox_id)
                    if task not in INSTALL_MEDIA:
                        return args
                    return ['-v', f'{media}:{mount}:ro', '-e',
                            f'ARGUMENTS=-drive file={mount},format=raw,if=virtio,readonly=on', *args]

                def _docker(self, *args, **kwargs):
                    if task == '082' and args[0] == 'run':
                        args = aws_run_args(args)
                    return super()._docker(*args, **kwargs)

                def _docker_run(self, sandbox_id, port, **kwargs):
                    super()._docker_run(sandbox_id, port, **kwargs)
                    data = json.loads(docker('inspect', self._container_name(sandbox_id)).stdout)[0]
                    verify_container(data, disk, port, expanded=REQUESTED_GIB.get(task, 50) > 50, aws=task == '082')
                    if task == '082':
                        row['aws_loopback_port'] = 3000
                    if task in INSTALL_MEDIA:
                        mounts = [m for m in data['Mounts'] if m['Destination'] == mount]
                        if len(mounts) != 1 or mounts[0]['RW'] is not False or mounts[0]['Source'] != str(media):
                            raise RuntimeError('unexpected installer media mount')
                        row['readonly_media'] = True
                    upper = Path(data['GraphDriver']['Data']['UpperDir']).resolve()
                    if not upper.is_relative_to(work / 'docker'):
                        raise RuntimeError('unexpected writable layer')
                    row.update(container_verified=True, container_id=data['Id'], port_base=port,
                               upper_hash=hashlib.sha256(str(upper).encode()).hexdigest(),
                               started_ns=time.monotonic_ns())
                    batch.save(output / 'status.json', row)

                def initialize_task(self, sandbox_id, *args, **kwargs):
                    result = super().initialize_task(sandbox_id, *args, **kwargs)
                    row.update(guest_storage(self._environments[sandbox_id], task))
                    return result

                def finish_at_step_limit(self, sandbox_id):
                    if judge_input:
                        with batch.judge.inspect_input(row):
                            super().finish_at_step_limit(sandbox_id)
                        raise RuntimeError('no judge input observed')
                    if task == '015':
                        with batch.effects.document_timing(self._environments[sandbox_id], row):
                            return super().finish_at_step_limit(sandbox_id)
                    result = super().finish_at_step_limit(sandbox_id)
                    if task == '069':
                        ep = self.episodes[sandbox_id]
                        row['phase_probe'] = verify_first_gate(ep, result)
                    return result

                def destroy(self, sandbox_id):
                    row['destroy_started_ns'] = time.monotonic_ns()
                    return super().destroy(sandbox_id)

            if shared or shared_web:
                row.pop('task')
                slots.run(sys.modules[__name__], docker, config, hashes, output, row, site_images=images)
            else:
                profile = batch.compat.PROFILE if task in APP_TASKS and task != '064' else None
                if profile:
                    row['setup_profile'] = profile
                runtime = Probe(config, root, {image}, hashes, setup_profile=profile)
                if task == '064':
                    batch.libero.verify_media(root)
                    row['setup_profile'] = batch.libero.PROFILE
                    batch.libero.attach_guest(runtime, row)
                if claim_ready:
                    row['setup_profile'] = CLAIM_READY
                    attach_claim_ready(runtime, row)
                from desktop_env.evaluators import model_client
                if live_judge:
                    row['setup_profile'] = judge_profile(task)
                try:
                    with bridge_sites(docker, runtime, row), batch.monitor_model_calls(row, model_client):
                        if positive:
                            if __package__:
                                from .check_osworld_v21_positive import guest_control
                            else:
                                from check_osworld_v21_positive import guest_control
                            guest_control(runtime, output, row, image, work, images=images)
                        else:
                            batch.run_wait(runtime, output, row, image, images=images, setup_only=setup_only)
                except batch.judge.InputObserved:
                    if (not judge_input or row['stage'] != 'grade' or 'judge_input' not in row
                            or row['model_calls'] != {'generate_chat': 0, 'generate_text': 1}):
                        raise RuntimeError('unexpected judge input boundary') from None
                if judge_input and ('judge_input' not in row or 'wait_score' in row or 'done' in row):
                    raise RuntimeError('input-only probe must stop before any judgment')
                if (not row.get('container_verified') or row['resolution'] != [1920, 1080]
                        or hashlib.sha256((output / 'initial.png').read_bytes()).hexdigest() != row['screen_hash']):
                    raise RuntimeError('invalid initial frame')
        if positive:
            if (row.get('model_calls') != {'generate_chat': 0, 'generate_text': 0}
                    or not row.get('done') or 'wait_score' in row or 'control_score' not in row):
                raise RuntimeError('invalid positive evidence')
            row['stage'] = 'positive_observed'
        elif setup_only:
            if 'done' in row or 'wait_score' in row or row.get('egress_denied') is not True:
                raise RuntimeError('unexpected online setup evidence')
            row['stage'] = 'setup_observed'
        elif judge_input:
            row['stage'] = 'input_observed'
        else:
            row['stage'] = 'complete' if shared or shared_web else batch.verdict(row)
    except Exception as exc:
        row['error'] = type(exc).__name__
        row.pop('control_score', None)
        row.pop('wait_score', None)
        if task in JUDGE_TASKS:
            raise RuntimeError('judge probe failed: ' + row['error']) from None
        raise
    finally:
        # Only the parent can seal a live score, after checking its own delivery count.
        batch.save(output / ('status.json' if positive or task in JUDGE_TASKS or lane == 'online' else 'result.json'), row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('--disk', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--task', choices=(*TASKS, *JUDGE_TASKS, *ONLINE_TASKS))
    network = parser.add_mutually_exclusive_group()
    network.add_argument('--online-setup', action='store_true', help='Online lane with local denial only, no action or score')
    network.add_argument('--online', action='store_true', help='Online WAIT via the explicit OW21_HTTP_PROXY only')
    parser.add_argument('--mirror-site-images', action='store_true', help='016/036/039 only: verified local site images')
    judge_mode = parser.add_mutually_exclusive_group()
    judge_mode.add_argument('--judge-input', action='store_true', help='Stop at the first judge input, without a response or score')
    judge_mode.add_argument('--live-judge', action='store_true', help='Send official grading material to the configured dedicated judge')
    mode.add_argument('--shared-slots', action='store_true', help='Exercise three slots and one replacement in a single daemon')
    mode.add_argument('--shared-web', action='store_true', help='Rotate three Docker slots against one set of offline mock sites')
    mode.add_argument('--recovery', action='store_true', help='Interrupt the disposable 001 slot before WAIT and reuse its port triple')
    parser.add_argument('--claim-ready', action='store_true', help='005 only: await Chrome readiness before the official new-tab command')
    parser.add_argument('--child', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--positive', action='store_true', help='015/076/092: isolated partial submission, no WAIT')
    args = parser.parse_args()
    if (args.task in JUDGE_TASKS) != (args.live_judge or args.judge_input):
        parser.error('035/077/079/087/090 require --judge-input or --live-judge; other tasks forbid both')
    online_lane = args.online_setup or args.online
    if (args.task in ONLINE_TASKS) != online_lane:
        parser.error('online tasks require --online-setup or --online; offline tasks forbid both')
    if args.mirror_site_images and args.task not in batch.net.IMAGE_TASKS:
        parser.error('--mirror-site-images requires 016/036/039')
    proxy = None
    if args.online and not args.child:
        try:
            proxy = batch.net.docker_upstream(os.environ)
        except (ValueError, OSError):
            parser.error('invalid OW21_HTTP_PROXY or proxy settings; separate credentials require verified HTTPS')
    config = None
    if args.live_judge and not args.child:
        try:
            config = batch.judge.configuration(os.environ)
        except ValueError as exc:
            parser.error(str(exc))
    if args.claim_ready and args.task != '005':
        parser.error('--claim-ready requires --task 005')
    base, disk, output = args.base.resolve(), args.disk.resolve(), args.output.resolve()
    if not base.is_relative_to('/home') or not output.is_relative_to(base) or output.name.startswith('batch-'):
        parser.error('use a fresh non-batch directory inside the /home probe base')
    if args.positive and (args.task not in ('015', '076', '092') or output.name != args.task
                          or output.parent.parent != base or not output.parent.name.startswith('positive-')):
        parser.error('positive controls require positive-*/015, positive-*/076 or positive-*/092')
    if online_lane and output.relative_to(base).parts[:1] and not output.relative_to(base).parts[0].startswith('online-'):
        parser.error('keep online evidence under a separate online-* directory')
    os.umask(0o077)
    if args.child:
        child(base, disk, output, '038' if args.shared_web else args.task or '001',
              shared=args.shared_slots, shared_web=args.shared_web, recovery=args.recovery, claim_ready=args.claim_ready,
              live_judge=args.live_judge, judge_input=args.judge_input, online=args.online,
              setup_only=args.online_setup, mirror_site_images=args.mirror_site_images, positive=args.positive)
        return 0
    return run_parent(args, base, disk, output, proxy=proxy, config=config)


def run_parent(args, base, disk, output, *, proxy=None, config=None, quiet=False):
    online_lane = args.online_setup or args.online
    positive = getattr(args, 'positive', False)
    slow_judge = bool(config) and os.environ.get('OW21_SLOW_LOCAL_JUDGE') == '1'
    if slow_judge:
        from urllib.parse import urlsplit
        if urlsplit(config[batch.judge.PREFIX + 'BASE_URL']).hostname not in ('127.0.0.1', '::1'):
            raise ValueError('slow judge requires explicit loopback service')
    output.mkdir(mode=0o700)
    with tempfile.TemporaryDirectory(dir=output) as folder:
        env = dict(HOME=folder, TMPDIR=folder, TMP=folder, TEMP=folder, XDG_CACHE_HOME=folder,
                   DOCKER_CONFIG=folder + '/client', PYTHONDONTWRITEBYTECODE='1', PATH=os.environ['PATH'],
                   PLAYWRIGHT_NODEJS_PATH=shutil.which('node') or 'node',
                   PYTHONPATH=str(Path(__file__).resolve().parents[1] / 'src'), HF_HUB_OFFLINE='1',
                   OSWORLD_FILE_BASE_URL=str(base / 'release/cache/osworld_v2_assets'),
                   PROBE_PARENT_net=os.readlink('/proc/self/ns/net'), PROBE_PARENT_mnt=os.readlink('/proc/self/ns/mnt'))
        cmd = ['unshare', '--net', '--pid', '--fork', '--mount-proc', '--propagation', 'private', '--',
               sys.executable, '-u', str(Path(__file__).resolve()), str(base), '--disk', str(disk),
               '--output', str(output), '--child']
        if args.recovery:
            cmd.append('--recovery')
        elif args.shared_web or args.shared_slots:
            cmd.append('--shared-web' if args.shared_web else '--shared-slots')
        else:
            cmd.extend(['--task', args.task or '001'])
            if args.claim_ready:
                cmd.append('--claim-ready')
        if online_lane:
            cmd.append('--online-setup' if args.online_setup else '--online')
            if args.mirror_site_images:
                cmd.append('--mirror-site-images')
        if positive:
            cmd.append('--positive')
        if args.judge_input:
            cmd.append('--judge-input')
        if config:
            cmd.append('--live-judge')
            env.update(OW21_JUDGE_NAME=config[batch.judge.PREFIX + 'NAME'], OW21_JUDGE_ID=batch.judge.identity(config))
            if slow_judge:
                env['OW21_SLOW_LOCAL_JUDGE'] = '1'
        # Bound the whole diagnostic, including verification, boot and upstream setup retries.
        # This does not change the guest command deadlines or the one-WAIT budget.
        deadline = 1800 if config or online_lane or args.task in HOSTED_PROFILES or args.task in ('093', '107') else 900
        timed_out = False
        with ((output / 'probe.log').open('xb') as log,
              batch.net.gateway(folder, proxy, task=args.task) if proxy else nullcontext(),
              batch.judge.gateway(folder, config, read_timeout=600 if slow_judge else 120) if config else nullcontext() as service):
            with subprocess.Popen(cmd, cwd=folder, env=env, stdout=log, stderr=log, start_new_session=True) as result:
                try:
                    result.wait(timeout=deadline)
                except BaseException as exc:
                    os.killpg(result.pid, signal.SIGKILL)
                    result.wait()
                    if not isinstance(exc, subprocess.TimeoutExpired):
                        raise
                    timed_out = True
    status_only = positive or timed_out or online_lane or args.task in JUDGE_TASKS
    result_path = output / ('status.json' if status_only else 'result.json')
    row = json.loads(result_path.read_bytes()) if result_path.exists() else {'stage': 'launch', 'error': 'no_result'}
    if timed_out:
        row.update(error='TimeoutExpired', timeout_seconds=deadline)
    row['scratch_removed'] = not Path(folder).exists()
    if config:
        row['judge_delivered'] = service.delivered
        if (result.returncode or not row['scratch_removed'] or row.get('task') != args.task
                or row.get('scope') != JUDGE_SCOPE or row.get('judge_id') != batch.judge.identity(config)
                or row.get('setup_profile') != judge_profile(args.task) or not batch.judge.verified(row)
                or row.get('done') is not True or row.get('stage') not in ('complete', 'review')):
            row.setdefault('error', 'judge_incomplete')
    if online_lane and (result.returncode or not row['scratch_removed'] or row.get('docker_empty') is not True
                        or row.get('egress_denied' if args.online_setup else 'https_verified') is not True):
        row.setdefault('error', 'online_incomplete')
    if row.get('error') or args.judge_input or args.online_setup:
        row.pop('wait_score', None)
    filename = 'setup.json' if args.online_setup else 'input.json' if args.judge_input else 'result.json'
    if positive:
        filename = 'positive.json'
        expected_score = {'015': .05 + .8 * 6 * .1 / 13, '076': .15, '092': .30}[args.task]
        if (result.returncode or row.get('stage') != 'positive_observed' or row.get('error')
                or row.get('scope') != 'private-docker-partial-positive-only' or row.get('task') != args.task
                or row.get('docker_empty') is not True or not row['scratch_removed'] or 'wait_score' in row
                or (args.task == '015' and (row.get('graded_column_verified') is not True
                    or row.get('playback', {}).get('seconds', 0) < 1 or row.get('playback', {}).get('frames', 0) < 2))
                or not math.isclose(row.get('control_score', -1), expected_score, abs_tol=1e-9)):
            row.setdefault('error', 'positive_incomplete')
            row.pop('control_score', None)
    batch.save(output / filename, row)
    if not quiet:
        print(json.dumps(row))
    expected = 'positive_observed' if positive else 'setup_observed' if args.online_setup else 'input_observed' if args.judge_input else 'complete'
    return int(bool(row.get('error')) or result.returncode != 0 or row['stage'] != expected or not row['scratch_removed'])


if __name__ == '__main__':
    raise SystemExit(main())
