"""Local, network-isolated task 064 setup. Keep upstream polling, trusted runtime and evaluation."""
from __future__ import annotations

import hashlib
import shlex

PROFILE = 'offline-libero-v3'
PACKAGE_MEDIA = 'guest-064.tar'
MEDIA = {
    'mesa-jammy.tar': '653626fdf67c42d528c0d0a63032d55234922eb5fb1a60a7ab4918bb531b4fd8',
    'guest-064.tar': 'dec25eedd9a06a9eddfcd587094606c3dcc979cbd4db96cfd3e10e3d091a5f04',
    'LIBERO64.tar.gz': '05ffcf8349b2e7ef31b038451253d76ca757debbf88c3a0c1de569ca38a80b14',
}
# Exact official command strings, scoped to setup only. No access to the judge's commands.
INSTALL = (
    '518d99cf070bb9cb47b1df5a038f6e1995d0efa665660473df221cad6ce64234',
    'fe9cbce28dda4fd296f3d8781875beedd56f1dfd2632405b7d4f646c1d4a8ea1',
    'ea100b88e82ebe28cc1cc96f9ffb7724237f9a149bb63bffb126b5873d5fd546',
    '8089c7b4b4590a6be25421d6d172a5450027c47368893bc573edec9164d19c5c',
)
PACKAGES = '/home/user/.ow21-packages'


def verify_media(root):
    for name, expected in MEDIA.items():
        with (root / 'cache' / name).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                raise ValueError(f'invalid task 064 installation media: {name}')


def setup(task, controller, root, use_proxy):
    if task['id'] != '064' or use_proxy or '_execute_checked' in vars(task):
        raise RuntimeError('unexpected LIBERO task or environment')
    execute = task._execute_checked
    stage = 0

    def unpack(name, dest, strip=0):
        path = '/home/user/' + name
        controller.download([{'url': str(root / 'cache' / name), 'path': path}])
        controller.execute(['bash', '-ec', f'echo "{MEDIA[name]}  {path}" | sha256sum -c -; '
                            f'mkdir -p {dest}; tar -xf {path} -C {dest} --strip-components={strip}; rm -f {path}'],
                           check=True, timeout=240)

    def checked(current, command, *args, **kwargs):
        nonlocal stage
        if stage >= 6:
            return execute(current, command, *args, **kwargs)
        if current is not controller or len(command) != 3 or command[:2] != ['bash', '-c']:
            raise RuntimeError('unexpected task 064 install invocation')
        script = command[2]
        if stage == 0:
            sudo = "printf '%s\\n' " + shlex.quote(controller.client_password) + " | sudo -S -p '' "
            if script != sudo + ("bash -c 'apt-get update -qq && DEBIAN_FRONTEND=noninteractive "
                                  "apt-get install -y --no-install-recommends libosmesa6'"):
                raise RuntimeError('unexpected renderer install')
            unpack('mesa-jammy.tar', '/home/user/.ow21-mesa')
            script = ('set -e; cd /home/user/.ow21-mesa; ' + sudo +
                      'env DEBIAN_FRONTEND=noninteractive dpkg -i ./*.deb; rm -f ./*.deb')
        elif stage == 1:
            if not script.endswith(' | sudo -S rm -rf /usr/lib/python3/dist-packages/packaging'):
                raise RuntimeError('unexpected packaging setup')
        else:
            if hashlib.sha256(script.encode()).hexdigest() != INSTALL[stage - 2]:
                raise RuntimeError('unexpected LIBERO install sequence')
            if stage == 2:
                controller.execute(['bash', '-ec',
                    'test -b /dev/vda; test "$(cat /sys/block/vda/ro)" = 1; '
                    "echo '{CLIENT_PASSWORD}' | sudo -S dd if=/dev/vda bs=4M status=none > guest-064.tar; "
                    f'echo "{MEDIA[PACKAGE_MEDIA]}  guest-064.tar" | sha256sum -c -; '
                    f'mkdir -p {PACKAGES}; tar -xf guest-064.tar -C {PACKAGES}; rm guest-064.tar'],
                    check=True, timeout=240, quiet=True)
            if stage == 5:
                unpack('LIBERO64.tar.gz', '/home/user/LIBERO', strip=1)
                script = f'set -e; test -d /home/user/LIBERO/libero/libero/assets; rm -rf {PACKAGES}'
            else:
                # Toppra is an sdist. Build it against the requested NumPy, not the host ABI.
                if stage == 4:
                    # The preceding official cleanup removes the distro packaging module
                    # but leaves its dist-info behind; do not let pip treat it as installed.
                    script = ('pip install --ignore-installed --no-deps packaging==23.2 Cython==0.29.37 && '
                              + script)
                # pip 22 treats the negative build-isolation environment flag differently
                # from the CLI; use the explicit flag on each install, including reinstallation.
                script = script.replace('pip install ', 'pip install --no-build-isolation ')
                script = (f'export PIP_NO_INDEX=1 PIP_FIND_LINKS={PACKAGES} PIP_NO_CACHE_DIR=1 '
                          'PATH="$HOME/.local/bin:$PATH"; ' + script)
        result = execute(current, ['bash', '-c', script], *args, **kwargs)
        stage += 1
        return result

    # The official task posts installs directly to /execute; a SetupController proxy
    # would miss them. Restore the instance before the evaluator can see it.
    task._execute_checked = checked
    try:
        task.setup(controller, use_proxy=False)
        if stage != 6:
            raise RuntimeError('incomplete task 064 setup')
    finally:
        del task._execute_checked


def attach_guest(runtime, row):
    class IsolatedLibero(runtime.env_class):
        def _call_task_setup(self, task_config, use_proxy):
            row.pop('libero_setup_checked', None)
            setup(task_config, self.setup_controller, runtime.root, use_proxy)
            row['libero_setup_checked'] = True
    runtime.libero_media = True
    runtime.env_class = IsolatedLibero
