"""Opt-in offline setup adjustments for pinned OSWorld 2.1 tasks only.

Never rewrite task sources, model actions or evaluator calls. Only the controller
passed to the initial setup receives these overrides, including on fresh retries.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from alvarezgui.node_agent.runtime import RuntimeOperationError

PROFILE = 'offline-setup-v15'
GRAPH = 'graph-030.tar'
GRAPH_SHA256 = '37858e1d196016a02b82f4be6fab27656cf816d6d20494bb46f7ea12f468fe31'
GRAPH_SETUP = (
    '80a64f29d8a6dc4745979646f6848218135dcaa9350ae68364f1f6ce45f5ddb2',
    '8c982b4cb1e7db167c1e5c4090fd00edc321f3ca2309b0409ec1ac54e90d10de',
    'de928c7d4c8003fc51be0e96aa42c123c5e25f84e8ee2a9f574c5faa8c9021a5',
    '83e0139c3885cecdc23f8a6fd1a589dbbe8a5ed22b5242092f32477c1b947597',
)
DARKTABLE = 'darktable-ostree.squashfs'
DARKTABLE_SHA256 = 'b0ec4082843a04b22cccce8f77e70b6f64f02f8e91628c030d381d21b4bb7073'
DARKTABLE_REMOTE = 'db17b92bc0ff918cb9e3f5f92cc5dde990543f67c4e3df8fd24888435d40c19b'
DARKTABLE_REFS = {
    'org.gnome.Platform': '18d6cb3c63a9e3578f1ae8607f67c8889bce00df7d7b57b60b282a9947a3bc1a',
    'org.freedesktop.Platform.GL.default': '6e13eeacd3ed93efc87c7650b7eceae608b0cf9b755508f93fa855604c0e50f1',
    'org.darktable.Darktable': '9c57c48cb8a5252c2fa41766dffbc0cd4a0004e1a0697004a9e90ab3fb8495b6',
}
KDE_SNAP = 'kf6-69/kf6-core24_69.snap'
KDE_SHA256 = '9ccc17a680e0a5c6cae861212aaa572ce13b995f4eb7a110954966ec60427ece'
# Local archives are separate from the gated input snapshot. Snap assertions
# are additionally checked by snapd against its built-in trust store.
APP_FILES = {
    '047': {'wine11-amd64.tar': '06364e4d13205a171c7f7560652f778be4cc5feabd02ea95eaf79c9b19e0b2ec'},
    '024': {'guest-react-024.tar.gz': '8f18534f1ec3fc4fdcd919517e20b0cb3f6202f1ce682c0357e4a3dd11d4da96'},
    '093': {
        KDE_SNAP: KDE_SHA256,
        'lxqt-21/account.assert': '4d4ceb67bf5974a7bc8ea0ac705266d94ac2d67d75d66f8a3d9fba3fc5a1c364',
        'lxqt-21/snap-declaration.assert': '66be4f5ad1cfc2b0786bc0cd06c7319e55fea3fba084d5c26b842f8dbae4cb9a',
        'lxqt-21/snap-revision.assert': '3f5e34a4f9ed75791c676ccffc03188f2f9c01e2ab072649ec29d6972edaadf9',
        'lxqt-21/lxqt-support-core24_21.snap': '9d7166e3ce66de9a80bdbf18603c8ebcb14988e9b712880a4810f27750115731',
        'kf6-69/account.assert': '66444f70c3ad8cf6f5d202933004351da9a64ff119292da36716defd20653f68',
        'kf6-69/snap-declaration.assert': '806952395d67a8ac267cff89defd19d2faf37980b866a4ae10ca932b96b1e373',
        'kf6-69/snap-revision.assert': '9bf187390749cc913b9e7e83dcb5326b5217cf30e40914c3c0482a6900a59c27',
        'openboard-27/account-key.assert': 'a1182464402e4e7c8ee10650eb2ec247ffd2496216c9a4f3d40eac39a928b340',
        'openboard-27/account.assert': '388796725c405f679e390198d519ee254ef8cc4829b4c7be044485b9b1ad048f',
        'openboard-27/snap-declaration.assert': 'b997c544a6a70f519bb16181bab78b1e7e6c16da87c8612f110cd49cb50ab0c9',
        'openboard-27/snap-revision.assert': '38312e1617207065c7e902b75e164b2bc060024bed61879f77697f2d17120f5a',
        'openboard-27/openboard_27.snap': '0a5ba594a09b4c2384b8d72052257d6b20c82b9396d632115cfac66ecf1700c2',
    },
    '094': {'solvespace-jammy.tar': '5bdb948ad22adcea4aa3113f25a9bbef0bad25c6ac30e3b3cf7c4d7ba97071c6'},
}
APP_ARGS = {'024': {'timeout': 600, 'check': True}, '047': {'quiet': True, 'timeout': 2400},
            '093': {'timeout': 600}, '094': {'shell': True, 'timeout': 600}}
CAD_TASKS = {'103', '104'}
FREECAD = 'freecad-jammy.tar'
FREECAD_SHA256 = '52b5eecab811106e4aa4272fcf0df9d3c480139cd5876c122b9c70cccac65a52'
CAD_SETUP = 'daef18eef7a96ad781ed943e77796791ee2ee8ecfb2845ff97981e425a553e54'
SLICER_TASKS = {'105', '106'}
SLICER = 'Slicer-5.6.2-linux-amd64.tar.gz'
SLICER_SHA512 = ('45bef9c4e46dabcc8e9917a891a7c4a5e447458e920005e70368a1d18028edfd'
                 'abdf69489b30cdea83d63cf31047d7c1bbf0758c980dfe33e84f4c23f1f767a8')
WEBSOCKET_WHEELS = {
    'websocket_client-1.8.0-py3-none-any.whl': '17b44cc997f5c498e809b22cdf2d9c7a9e71c02c8cc2b6c56e7c2d1239bfa526',
}
PLANNER_START = '3aa6de9667f03412f2100d24af6a885ae993e0e75d951235989ba04243488e68'
# Fingerprints of setup commands from the verified release. Fail closed
# if the expected call disappears, occurs twice or changes its arguments.
COMMANDS = {
    '047': 'a5bd66fff3711ee8c4eff77ba5d32f5107bb45b4024716c708b9609f4e298683',
    '030': GRAPH_SETUP[0],
    '061': 'eeca6c949056703729542a1442f5662ec90427c0fce8405621c1897308fb8b3e',
    '024': '2cbca16c92022daaf96aab127edf21a2cd49bff2ffd9f3e834e23521ef03761e',
    '093': 'cbf3f329e7125ce1e144b91d4f2b5aa8874c00d231d782480bc74e9c911113a6',
    '094': 'a09af35bc775bb57670a1186a0e1acd957b824d916d5bf0739db101fe3daa58f',
    '103': CAD_SETUP, '104': CAD_SETUP,
    '105': '1d71b956fac435abd7f580e3a35144a02776b558610e7efb9352d1113d9d1923',
    '106': '23c51127fc0aa084d316ec602af049cbac61e12c2e6842bacabc955894666916',
    '002': 'f27c66570631caa7d159db153e3cae1bf53d0d167c543822af29c9f3562c237e',
    '107': '2ff46658d583323594b7ac22519f8b8a9c1bca6f6d78b9bef47771993c498628',
    '089': '4e07c82b86e25015fd3d2bad52bd562ea90ed34fcd4845613e12cef96df905fc',
    '022': '0ee98bb200d0f950c8415028b4befd4367cf1b6e9067d21d9c6cdb3899dace10',
    '029': '552eef8f0d0dfb943f660617e3ae44662382a53c9c31fe36b4ce46e61f28ab6a',
}
WHEELS = {
    'defusedxml-0.7.1-py2.py3-none-any.whl': 'a352e7e428770286cc899e2542b6cdaedb2b4953ff269a210103ec58f6198a61',
    'fonttools-4.58.5-py3-none-any.whl': 'e48a487ed24d9b611c5c4b25db1e50e69e9854ca2670e39a3486ffcd98863ec4',
    'fpdf2-2.8.5-py3-none-any.whl': '2356b94e2a5fcbd1fe53ac5cbb83494e9003308860ab180050255ba50961d913',
}


PLANNER_WHEELS = {
    'et_xmlfile-2.0.0-py3-none-any.whl':
        '7a91720bc756843502c3b7504c77b8fe44217c85c537d85037f0f536151b2caa',
    'numpy-1.26.4-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl':
        'ffa75af20b44f8dba823498024771d5ac50620e6915abac414251bd971b4529f',
    'openpyxl-3.1.5-py2.py3-none-any.whl':
        '5282c12b107bffeef825f4617dc029afaf41d0ea60823bbb665ef3079dc79de2',
    'pandas-2.2.3-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl':
        '86976a1c5b25ae3f8ccae3a5306e443569ee3c3faf444dfd0f41cda24667ad57',
    'python_dateutil-2.9.0.post0-py2.py3-none-any.whl':
        'a8b2bc7bffae282281c8140a97d3aa9c14da0b136dfe83f850eea9a5f7470427',
    'pytz-2025.2-py2.py3-none-any.whl':
        '5ddf76296dd8c44c26eb8f4b6f35488f3ccbf6fbbd7adee0b7262d43f0ec2f00',
    'six-1.17.0-py2.py3-none-any.whl':
        '4721f391ed90541fddacab5acf947aa0d3dc7d27b2e1e8eda2be8970586c3274',
    'tzdata-2025.2-py2.py3-none-any.whl':
        '1a403fada01ff9221ca8044d701868fa132215d84beb92242d9acd2147f667a8',
}
KICAD = 'kicad-10.0.6-ubuntu22.04-amd64-offline.zip'
KICAD_SHA256 = '823a6d47496e8deb6d5938b427c8bec6a960455c56cb2207cdf9a0cf38e429f3'


# Exact upstream URLs from the pinned planner template. Keep the CSS relative
# webfonts/ layout, and change only resource origins on the disposable guest.
_BOOTSTRAP = 'https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/'
_FONTAWESOME = 'https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/'
PLANNER_HTML = 'f51bc1ee0b11809470ca9d9c4304a3ebfcb2a1ad165568b4d7831af1f9e17cb7'
PLANNER_WEB = {
    'https://code.jquery.com/jquery-3.6.0.min.js':
        'ff1523fb7389539c84c65aba19260648793bb4f5e29329d2ee8804bc37a3fe6e',
    _BOOTSTRAP + 'js/bootstrap.bundle.min.js':
        'f5210fa3e7f0245a4c51eb7f280092c0ef99fdd28c45e17dab8cc5854fdf4fd3',
    _BOOTSTRAP + 'css/bootstrap.min.css':
        '62f74b1cf824a89f03554c638e719594c309b4d8a627a758928c0516fa7890ab',
    _FONTAWESOME + 'css/all.min.css':
        '8d321d88cb97fdedc3189506c25de9292c6e73a60ebaab496243346c6404480e',
    _FONTAWESOME + 'webfonts/fa-solid-900.woff2':
        '1b099f88c06ed0869872561c157f0ec9cbe133a0939d9ece4ee1e1f54bd4683d',
    _FONTAWESOME + 'webfonts/fa-regular-400.woff2':
        'fa79fc4f2559112ff3dd27cf5be216d9b5f88066ceef728264f5a3a1a195fc1e',
    _FONTAWESOME + 'webfonts/fa-brands-400.woff2':
        '29bc44694c394921d1f00271128a2e4cd8293516216e24eac07a73fa821fc1f5',
    _FONTAWESOME + 'webfonts/fa-v4compatibility.woff2':
        'b3abfccce275536beaaeba990e900a0c08ed2fefbabf4a8bcbb2e2ffe3f2431f',
}


def verify_planner_web(directory: Path) -> None:
    for url, digest in PLANNER_WEB.items():
        path = directory / Path(url).name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeOperationError(f'missing or invalid planner resource: {path.name}')


def verify_wheels(directory: Path, wheels=None) -> None:
    for name, digest in (WHEELS if wheels is None else wheels).items():
        path = directory / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeOperationError(f'missing or invalid OSWorld 2.1 guest wheel: {name}')


def task_wheels(task_id):
    return {'002': PLANNER_WHEELS, '022': WHEELS, '089': WEBSOCKET_WHEELS}[task_id]


def verify_inputs(root: Path, task_id: str) -> None:
    if task_id in APP_FILES:
        for name, expected in APP_FILES[task_id].items():
            path = root / 'cache' / name
            if not path.is_file():
                raise RuntimeOperationError(f'missing offline application input: {name}')
            with path.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                    raise RuntimeOperationError(f'invalid offline application input: {name}')
        return
    if task_id == '002':
        verify_planner_web(root / 'cache/planner-web')
    if task_id in ('002', '022', '089'):
        verify_wheels(root / 'cache/guest-wheels', task_wheels(task_id))
    elif task_id == '030':
        with (root / 'cache' / GRAPH).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != GRAPH_SHA256:
                raise RuntimeOperationError('invalid offline graph bundle')
    elif task_id == '061':
        with (root / 'cache' / DARKTABLE).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != DARKTABLE_SHA256:
                raise RuntimeOperationError('invalid offline Darktable bundle')
    elif task_id in CAD_TASKS:
        with (root / 'cache' / FREECAD).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != FREECAD_SHA256:
                raise RuntimeOperationError('invalid offline FreeCAD bundle')
    elif task_id in SLICER_TASKS:
        with (root / 'cache' / SLICER).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha512').hexdigest() != SLICER_SHA512:
                raise RuntimeOperationError('invalid offline Slicer archive')
    elif task_id == '107':
        bundle = root / 'cache/osworld_v2_assets/task_108' / KICAD
        with bundle.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != KICAD_SHA256:
                raise RuntimeOperationError('invalid offline KiCad bundle')


class OfflineSetup:
    def __init__(self, controller, task_id, wheels):
        self.controller = controller
        self.task_id = task_id
        self.wheels = wheels
        self.applied = False
        self.planner_started = False
        self.flathub_checked = False
        self.graph_step = 0

    def __getattr__(self, name):
        return getattr(self.controller, name)

    def execute(self, command, *args, **kwargs):
        digest = hashlib.sha256(json.dumps(command, separators=(',', ':')).encode()).hexdigest()
        if self.task_id == '030' and (not self.applied or digest in GRAPH_SETUP):
            if args or kwargs or self.applied or digest != GRAPH_SETUP[self.graph_step]:
                raise RuntimeOperationError('unexpected graph setup invocation')
            if self.graph_step == 0:
                self._install_graph()
            self.graph_step += 1
            self.applied = self.graph_step == len(GRAPH_SETUP)
            return
        if self.task_id == '061' and digest == DARKTABLE_REMOTE:
            if args or kwargs or self.flathub_checked or self.applied:
                raise RuntimeOperationError('unexpected Flatpak remote setup')
            # The pinned guest already has Flathub. Do not refresh it over the network.
            self.controller.execute(['bash', '-ec', 'flatpak remotes --system --columns=name | grep -Fx flathub'],
                                    check=True, timeout=30)
            self.flathub_checked = True
            return
        if self.task_id == '002' and digest == PLANNER_START:
            if args or kwargs or not self.applied or self.planner_started:
                raise RuntimeOperationError('unexpected planner startup invocation')
            self._stage_planner_web()
            # Keep the original working directory and interpreter but let the
            # guest manage the process, not the synchronous /execute request.
            self.controller.launch(['bash', '-c', 'cd /tmp/Class-Planner && exec python -u run.py '
                                    '</dev/null >/tmp/class-planner.log 2>&1'])
            self.controller.execute(['bash', '-c',
                'for i in {1..30}; do curl -fsS --max-time 2 http://127.0.0.1:8080/ '
                '>/dev/null && exit 0; sleep 1; done; exit 1'], check=True, timeout=95)
            self.planner_started = True
            return
        if digest != COMMANDS[self.task_id]:
            return self.controller.execute(command, *args, **kwargs)
        if self.task_id == '061':
            if args or kwargs or self.applied or not self.flathub_checked:
                raise RuntimeOperationError('unexpected Darktable installation order')
            self._install_darktable()
            self.applied = True
            return
        if self.task_id in APP_FILES:
            if args or kwargs != APP_ARGS[self.task_id] or self.applied:
                raise RuntimeOperationError('unexpected offline application setup invocation')
            self._install_application()
            self.applied = True
            return
        if self.task_id in CAD_TASKS:
            if args or kwargs != {'shell': True, 'timeout': 600} or self.applied:
                raise RuntimeOperationError('unexpected FreeCAD setup invocation')
            target = '/home/user/.cache/osworld-v21-cad'
            self.controller.execute(['mkdir', '-p', target], check=True)
            self.controller.download([{'url': str(self.wheels.parent / FREECAD), 'path': f'{target}/{FREECAD}'}])
            self.controller.execute(['bash', '-ec',
                f'cd {target}; echo "{FREECAD_SHA256}  {FREECAD}" | sha256sum -c -; '
                f'tar -xf {FREECAD}; echo "{{CLIENT_PASSWORD}}" | sudo -S -p "" env DEBIAN_FRONTEND=noninteractive '
                'dpkg -i ./*.deb; '
                'command -v freecad; dpkg-query -W -f=\'${Version}\' freecad | grep -Fx 0.19.2+dfsg1-3ubuntu1; '
                f'rm -f ./*.deb {FREECAD}'], check=True, quiet=True, timeout=600)
            self.applied = True
            return
        if self.task_id in SLICER_TASKS:
            if args or kwargs != {'quiet': True, 'timeout': 180} or self.applied:
                raise RuntimeOperationError('unexpected Slicer setup invocation')
            target = '/home/user/.local/opt'
            self.controller.execute(['mkdir', '-p', target, '/home/user/.local/bin'], check=True)
            self.controller.download([{'url': str(self.wheels.parent / SLICER), 'path': f'{target}/{SLICER}'}])
            self.controller.execute(['bash', '-ec',
                f'cd {target}; echo "{SLICER_SHA512}  {SLICER}" | sha512sum -c -; '
                f'tar -xzf {SLICER}; rm -f {SLICER}; test -x Slicer-5.6.2-linux-amd64/Slicer; '
                'ln -sfn Slicer-5.6.2-linux-amd64 Slicer; '
                'ln -sf /home/user/.local/opt/Slicer/Slicer /home/user/.local/bin/Slicer'], check=True, timeout=300)
            # Preserve the upstream launch, file arguments and application checks.
            self.controller.execute(command, **kwargs, check=True)
            self.applied = True
            return
        expected = {'shell': True, 'timeout': 2400} if self.task_id == '107' else {}
        if args or kwargs != expected or self.applied:
            raise RuntimeOperationError('unexpected offline setup invocation')
        if self.task_id == '107':
            self._install_kicad()
        elif self.task_id in ('002', '022', '089'):
            self._install_packages()
        elif self.task_id == '029':
            # This disposable guest only needs localhost. Like the isolated site
            # probes, fail external lookups locally instead of stalling navigation.
            self.controller.execute(['bash', '-ec',
                "echo '{CLIENT_PASSWORD}' | sudo -S sh -ec 'echo nameserver 127.0.0.1 > /etc/resolv.conf.ow21; "
                "echo options attempts:1 timeout:1 >> /etc/resolv.conf.ow21; "
                "mv -Tf /etc/resolv.conf.ow21 /etc/resolv.conf'"], check=True, quiet=True, timeout=15)
            # Backgrounding the entire `cd && server` pipeline in a captured shell
            # leaves its output pipes open. Launch the server as a separate guest
            # process, and require its actual page to be ready before opening Chrome.
            self.controller.launch(['python3', '-m', 'http.server', '8080', '--directory',
                                    '/home/user/Desktop/event-booking'])
            self.controller.execute(['bash', '-c',
                'for i in {1..30}; do curl -fsS --max-time 2 http://localhost:8080/index.html '
                '>/dev/null && exit 0; sleep 0.3; done; exit 1'], check=True, timeout=75)
        else:
            raise RuntimeOperationError('unsupported offline setup')
        self.applied = True

    def _install_graph(self):
        # The pinned 50 GiB volume was already expanded and checked by AttachedEnv.
        # Supply an offline wheel source for both the README and the evaluator's
        # own fresh venv. Do not populate the project, output or exam directories.
        target = '/home/user/.cache/osworld-v21-graph'
        self.controller.execute(['mkdir', '-p', target], check=True)
        self.controller.download([{'url': str(self.wheels.parent / GRAPH), 'path': f'{target}/{GRAPH}'}])
        self.controller.execute(['bash', '-ec',
            f'cd {target}; echo "{GRAPH_SHA256}  {GRAPH}" | sha256sum -c -; tar -xf {GRAPH}; '
            'echo "{CLIENT_PASSWORD}" | sudo -S -p "" dpkg -i ./cloud-guest-utils.deb; '
            'command -v growpart; command -v curl; python3.10 -m pip --version; '
            'python3.10 -m pip install --user --no-index --no-deps --no-cache-dir ./uv-*.whl; '
            'echo "{CLIENT_PASSWORD}" | sudo -S -p "" ln -sf /home/user/.local/bin/uv /usr/local/bin/uv; '
            'mkdir -p "$HOME/.config/uv"; test ! -e "$HOME/.config/uv/uv.toml"; '
            f'printf \'offline = true\\nno-index = true\\nfind-links = ["{target}"]\\n\' > "$HOME/.config/uv/uv.toml"; '
            'probe=$(mktemp -d); trap \'rm -rf -- "$probe"\' EXIT; '
            'uv venv --python python3.10 "$probe/env"; '
            'uv pip install --python "$probe/env/bin/python" "numpy<2" "pandas>=1.5.3" "networkx>=2.8.4" "torch==1.12.0" tqdm; '
            '"$probe/env/bin/python" -c \'import torch, numpy, pandas, networkx, tqdm; '
            'from importlib.metadata import version; assert version("torch") == "1.12.0+cpu"; '
            'assert torch.ones(2).sum().item() == 2\''],
            check=True, quiet=True, timeout=360)

    def _install_darktable(self):
        from desktop_env.providers.volume import expand_guest_volume

        expand_guest_volume(os_type='Ubuntu', controller=None, setup_controller=self.controller,
                            client_password=self.controller.client_password, expected_size_gb=50)
        # Verify before mounting; never duplicate the archive and its contents on
        # the guest disk. The only writable copy is Flatpak's own object store.
        sudo = 'echo "{CLIENT_PASSWORD}" | sudo -S -p "" '
        install = [
            'test -b /dev/vda && test "$(cat /sys/block/vda/ro)" = 1 || exit 1',
            'work=$(mktemp -d /home/user/.ow21-flatpak.XXXXXXXX)',
            'step=verify',
            'cleanup() { status=$?; set +e; if mountpoint -q "$work"; then sudo -n umount "$work"; fi; '
            'rmdir "$work"; if [ "$status" != 0 ]; then echo "darktable-stage=$step" >&2; '
            'df -k / >&2; sudo -n dmesg | grep -Ei "I/O error|EXT4-fs error|blk_update_request" | tail -5 >&2; fi; }',
            'trap cleanup EXIT',
            f'test "$({sudo}sha256sum /dev/vda | cut -d" " -f1)" = {DARKTABLE_SHA256}',
            'step=mount',
            sudo + 'mount -t squashfs -o ro,nodev,nosuid /dev/vda "$work"',
        ]
        refs = ('runtime/org.gnome.Platform/x86_64/51 runtime/org.freedesktop.Platform.GL.default/x86_64/26.08 '
                'app/org.darktable.Darktable/x86_64/stable')
        # Verify with the guest's existing Flathub key, not a key from the media.
        install.extend([
            'step=import',
            sudo + '"$work/ostree" pull-local --repo=/var/lib/flatpak/repo --remote=flathub '
                   '--gpg-verify --untrusted "$work/repo" ' + refs,
            'step=install',
            sudo + 'flatpak install --system -y --no-pull --no-related flathub ' + refs,
            'step=commits',
        ])
        # Older GNOME/GL branches are preinstalled; never rely on a default branch.
        for ref in refs.split():
            commit = DARKTABLE_REFS[ref.split('/')[1]]
            install.append(f'test "$(flatpak info --system --show-commit {ref})" = {commit}')
        install.extend(['step=cli', 'flatpak run --command=darktable-cli org.darktable.Darktable --version',
                        'step=unmount', sudo + 'umount "$work"'])
        self.controller.execute(['bash', '-ec', '; '.join(install)], quiet=True, check=True, timeout=600)

    def _install_application(self):
        target = '/home/user/.cache/osworld-v21-' + self.task_id
        files = {name: digest for name, digest in APP_FILES[self.task_id].items() if name != KDE_SNAP}
        if self.task_id == '093':
            # Grow the mounted root to the existing disposable disk's capacity.
            from desktop_env.providers.volume import expand_guest_volume
            expand_guest_volume(os_type='Ubuntu', controller=None, setup_controller=self.controller,
                                client_password=self.controller.client_password, expected_size_gb=50)
        self.controller.execute(['mkdir', '-p', target], check=True)
        self.controller.download([{'url': str(self.wheels.parent / name), 'path': f'{target}/{name.replace("/", "-")}'}
                                  for name in files])
        checks = ''.join(f'echo "{digest}  {name.replace("/", "-")}" | sha256sum -c -; ' for name, digest in files.items())
        sudo = 'echo "{CLIENT_PASSWORD}" | sudo -S -p "" '
        if self.task_id == '093':
            install = (
                'test -b /dev/vda; test "$(cat /sys/block/vda/ro)" = 1; '
                + sudo + 'dd if=/dev/vda bs=4M status=none > kf6-core24_69.snap; '
                f'echo "{KDE_SHA256}  kf6-core24_69.snap" | sha256sum -c -; '
                'for f in openboard-27-account-key.assert {kf6-69,lxqt-21,openboard-27}-{account,snap-declaration,snap-revision}.assert; do '
                + sudo + 'snap ack "$f"; done; ' + sudo + 'snap install ./kf6-core24_69.snap; '
                + sudo + 'snap install ./lxqt-21-lxqt-support-core24_21.snap; '
                + sudo + 'snap install ./openboard-27-openboard_27.snap; '
                'rm -f kf6-core24_69.snap lxqt-21-lxqt-support-core24_21.snap openboard-27-openboard_27.snap; '
                'test -x /snap/bin/openboard; snap list openboard | grep -Eq "^openboard +1[.]7[.]7 +27 "')
        elif self.task_id == '047':
            # The upstream input is a 64-bit Unity build. Extract only the signed
            # WineHQ amd64 runtime, without registering a partial multiarch install.
            install = ('tar -xf wine11-amd64.tar; ' + sudo + 'dpkg -i cabextract_*.deb fonts-wine_*.deb; '
                       'for f in wine-stable*.deb; do ' + sudo + 'dpkg-deb -x "$f" /; done; '
                       'for name in wine wineboot wineserver; do ' + sudo +
                       'ln -s /opt/wine-stable/bin/$name /usr/local/bin/$name; done; '
                       'wine --version | grep -E "^wine-11[.]0"; command -v wineboot; command -v wineserver; '
                       'rm -f ./*.deb wine11-amd64.tar')
        elif self.task_id == '094':
            install = ('tar -xf solvespace-jammy.tar; ' + sudo + 'env DEBIAN_FRONTEND=noninteractive dpkg -i ./*.deb; '
                       'command -v solvespace; command -v solvespace-cli; command -v mpv')
        else:
            # Unpack only dependencies. Keep the original project and npm start.
            project = '/home/user/ds2019-request/ds2019-request'
            install = (f'tar -xzf guest-react-024.tar.gz -C {project}; '
                       f'test "$({project}/node_modules/.bin/node -v)" = v22.16.0; '
                       f'test -x {project}/node_modules/.bin/react-scripts')
        self.controller.execute(['bash', '-ec', f'cd {target}; ' + checks + install],
                                quiet=True, check=True, timeout=600)

    def _stage_planner_web(self):
        directory = self.wheels.parent / 'planner-web'
        verify_planner_web(directory)
        guest = '/tmp/Class-Planner'
        urls = {}
        files = []
        for url in PLANNER_WEB:
            name = Path(url).name
            subdir = 'webfonts' if name.endswith('.woff2') else name.rsplit('.', 1)[1]
            path = f'/static/ow21/{subdir}/{name}'
            files.append({'url': str(directory / name), 'path': guest + path})
            if subdir != 'webfonts':
                urls[url] = path
        self.controller.execute(['mkdir', '-p', *(f'{guest}/static/ow21/{d}' for d in ('js', 'css', 'webfonts'))],
                                check=True)
        self.controller.download(files)
        self.controller.execute(['python3', '-c', '''
import hashlib, json, sys
from pathlib import Path
page = Path(sys.argv[1])
if hashlib.sha256(page.read_bytes()).hexdigest() != sys.argv[2]:
    raise ValueError('unexpected planner template')
text = page.read_text()
for url, local in json.loads(sys.argv[3]).items():
    if text.count(url) != 1:
        raise ValueError('unexpected planner resource')
    text = text.replace(url, local)
page.write_text(text)
''', f'{guest}/templates/base.html', PLANNER_HTML, json.dumps(urls)], check=True)

    def _install_kicad(self):
        # Only use the verified installer archive, not any of the other task's project files.
        bundle = self.wheels.parent / 'osworld_v2_assets/task_108' / KICAD
        target = '/home/user/.cache/osworld-v21-kicad'
        self.controller.execute(['mkdir', '-p', target], check=True)
        self.controller.download([{'url': str(bundle), 'path': f'{target}/{KICAD}'}])
        self.controller.execute(['bash', '-ec',
            f'cd {target}; echo "{KICAD_SHA256}  {KICAD}" | sha256sum -c -; '
            f'unzip -q {KICAD}; echo "{{CLIENT_PASSWORD}}" | sudo -S -p "" python3 install.py; '
            'test "$(kicad-cli version)" = 10.0.6'], check=True, timeout=600, quiet=True)

    def _install_packages(self):
        wheels = task_wheels(self.task_id)
        verify_wheels(self.wheels, wheels)
        target = '/home/user/.cache/osworld-v21-wheels'
        self.controller.execute(['mkdir', '-p', target], check=True)
        self.controller.download([{'url': str(self.wheels / name), 'path': f'{target}/{name}'} for name in wheels])
        # The guest already contains Flask and Pillow. Pin external wheels and
        # disallow dependency resolution against the network or a local pip cache.
        self.controller.execute(['pip3', 'install', '-q', '--no-index', '--no-cache-dir', '--no-deps',
                                 *(f'{target}/{name}' for name in wheels)], check=True)
        if self.task_id == '089':
            self.controller.execute(['python3', '-c', 'import websocket; assert websocket.__version__ == "1.8.0"'], check=True)
        elif self.task_id == '002':
            self.controller.execute(['python', '-c', 'import flask, pandas, openpyxl, pytz'], check=True)
        else:
            self.controller.execute(['python3', '-c',
                'from fpdf import FPDF; from PIL import Image; import fontTools, defusedxml; '
                'pdf=FPDF(); pdf.add_page(); assert pdf.output().startswith(b"%PDF")'], check=True)
        self.controller.execute(['rm', '-f', *(f'{target}/{name}' for name in wheels)], check=True)

    def verify(self):
        if not self.applied or (self.task_id == '002' and not self.planner_started):
            raise RuntimeOperationError('pinned offline setup command was not applied')
        if self.task_id == '030':
            self.controller.execute(['bash', '-ec',
                'cd /home/user/Desktop; test -s graph/requirements.txt; test -s graph/train.py; '
                'test -s 90/path_graph.graphml; test -s 90/test.txt; test -s 90/train_20.txt; '
                'test -s LLM_Graph_meeting_note.docx; uv --version'], check=True)
        elif self.task_id == '047':
            self.controller.execute(['bash', '-ec', 'test -s /home/user/Desktop/HerTreesWin/HerTreesFirstPuzzle.exe; '
                'test -s /home/user/.wine-task047/system.reg; for i in {1..45}; do '
                'wmctrl -l | grep -qi HerTreesFirstPuzzle && exit 0; sleep 1; done; exit 1'], check=True, timeout=60)
        elif self.task_id == '061':
            self.controller.execute(['bash', '-ec',
                'cd /home/user/Pictures; test -s IMG_7318_original.jpg; test -s IMG_7328_original.jpg; '
                'test -s IMG_7328_edited.jpg; test ! -e IMG_7318_edited.jpg; '
                'for i in {1..60}; do wmctrl -lx | grep -qi gimp && exit 0; sleep 1; done; exit 1'],
                check=True, timeout=75)
        elif self.task_id == '024':
            self.controller.execute(['curl', '-fsS', '--max-time', '5', '-o', '/dev/null', 'http://localhost:3000/'], check=True)
        elif self.task_id == '093':
            # Upstream starts and then closes OpenBoard before launching Impress.
            self.controller.execute(['bash', '-ec', 'test -x /snap/bin/openboard; wmctrl -l | grep -qi impress'], check=True)
        elif self.task_id == '094':
            self.controller.execute(['bash', '-ec', 'for i in {1..45}; do wmctrl -lx | grep -qi solvespace && exit 0; '
                                     'sleep 1; done; exit 1'], check=True, timeout=60)
        elif self.task_id in CAD_TASKS:
            self.controller.execute(['bash', '-ec', 'for i in {1..60}; do wmctrl -lx | grep -qi freecad && exit 0; '
                                     'sleep 1; done; exit 1'], check=True, timeout=75)
        elif self.task_id in SLICER_TASKS:
            self.controller.execute(['bash', '-ec', 'test -x /home/user/.local/bin/Slicer; '
                'wmctrl -l | grep -qi slicer'], check=True, timeout=15)
        elif self.task_id == '107':
            self.controller.execute(['bash', '-ec', 'test "$(kicad-cli version)" = 10.0.6; '
                'test -s /home/user/Desktop/heart_rate_project/heart_rate_power.kicad_pro'], check=True)
        elif self.task_id == '002':
            self.controller.execute(['bash', '-ec', 'test -s /home/user/Desktop/degree_audit_report.pdf; '
                'test -s /home/user/Desktop/Syllabus-CS-4Y.pdf; '
                'curl -fsS --max-time 5 http://127.0.0.1:8080/ >/dev/null'], check=True)
        elif self.task_id == '089':
            # The task itself verifies both local reference files byte-for-byte at setup.
            self.controller.execute(['python3', '-c', 'import websocket; assert websocket.__version__ == "1.8.0"'], check=True)
        elif self.task_id == '022':
            self.controller.execute(['python3', '-c',
                'from pathlib import Path; from urllib.request import urlopen; '
                'assert any(Path("/home/user/Documents/LoanDocs").rglob("*.pdf")); '
                'assert all(urlopen(f"http://localhost:{p}/" + ("dashboard.html" if p==8081 else "index.html"), '
                'timeout=3).status == 200 for p in range(8081,8087))'], check=True, timeout=30)
        else:
            self.controller.execute(['bash', '-c',
                'test -s /home/user/Desktop/QA_CHECKLIST.md && '
                'curl -fsS --max-time 3 http://localhost:8080/index.html >/dev/null'], check=True)
