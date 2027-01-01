"""Offline setup transport for 082. The actual simulated services run inside the disposable VM."""
from __future__ import annotations

import hashlib

PROFILE = 'offline-guest-aws-v2'
MEDIA = 'guest-082.tar'
DIGEST = '0ac74d74e5876dd1d38131b86b7af987a574d5103c0304a5549852d2a4022544'
INSTALL = '2505dfe7d26fd57599cbed94b5c1cd5fdea42b771d8f98030eb3c2b81b320f8b'
PULL = '7a0cb2b45abb424f165c0acb1e0a1c6b5a4d72eaaa2759346f15e01d7cc4de59'
COMPOSE = '79dd509f5fe6bd808302cb183df9721046b379bca699530e28ad379a311cb0f5'
IMAGES = {
    'adlsdztony/awsconsole-web:task082-v1': '96ab27e6986c63a6d3467ac86b0ce662ba630c113cdf3f64320c738ea1b80ee9',
    'adlsdztony/awsmock-ami:amazon-linux-2023-v1': 'd566ffec2e325d1107844a4a387ec5a8b751fc5f77326d4a4a7d605291f2c0d1',
    'adlsdztony/awsmock-ami:ubuntu-22.04-v1': '79e6a1a5f2d52f8ffad542c7b9061dd46f6bf1bf0b7e104eadb2406c12db6609',
    'adlsdztony/awsmock-ami:incident-response-ubuntu-v1': '589e0f960c47c05ea68d9359b2b57d2b1accb59a1a36d5393b049fcdd5118598',
}


def verify_media(root):
    with (root / 'cache' / MEDIA).open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != DIGEST:
            raise ValueError('invalid task 082 media')


class GuestSetup:
    def __init__(self, controller):
        self.controller = controller
        self.stage = 0

    def __getattr__(self, key):
        return getattr(self.controller, key)

    def _checked(self, command, timeout):
        # Even with quiet=True the controller can include expanded guest credentials
        # in exceptions. Keep only the failed stage in the persistent probe log.
        try:
            self.controller.execute(command, quiet=True, check=True, timeout=timeout)
        except Exception as exc:
            reason = 'Setup command transport failed' if 'Setup command transport failed' in str(exc) else 'command failed'
            raise RuntimeError(f'082 stage {self.stage}: {reason}') from None

    def execute(self, command, *args, **kwargs):
        if self.stage == 1 and command == ['mkdir', '-p', '/home/user/awsconsole_runtime']:
            return self.controller.execute(command, *args, **kwargs)
        if self.stage == 3:
            return self.controller.execute(command, *args, **kwargs)
        expected, timeout = ((INSTALL, 1800), (PULL, 2400), (COMPOSE, 2400))[self.stage]
        if (args or kwargs != {'timeout': timeout} or not isinstance(command, list) or len(command) != 3
                or command[:2] != ['bash', '-lc'] or not isinstance(command[2], str)
                or hashlib.sha256(command[2].encode()).hexdigest() != expected):
            raise RuntimeError('unrecognized 082 setup command')
        if self.stage == 2:
            # Keep the official Compose launch, but surface any failure.
            self._checked(command, timeout)
            self.stage = 3
            return
        if self.stage == 0:
            script = f'''test -b /dev/vda; test "$(cat /sys/block/vda/ro)" = 1
mkdir -p /home/user/.ow21-docker; cd /home/user/.ow21-docker
echo '{DIGEST}  /dev/vda' | sha256sum -c -
tar -xf /dev/vda
command -v curl unzip ssh; test -s /etc/ssl/certs/ca-certificates.crt
# Docker 29's containerd store uses manifest IDs; our pinned IDs are config hashes.
# Select the classic image store before the first daemon start on this clean disk.
install -d /etc/docker
test ! -e /etc/docker/daemon.json
echo '{{"features":{{"containerd-snapshotter":false}}}}' > /etc/docker/daemon.json
env DEBIAN_FRONTEND=noninteractive dpkg -i ./*.deb
install -Dm755 docker-compose /usr/local/lib/docker/cli-plugins/docker-compose
systemctl enable --now docker
docker info >/dev/null; docker compose version'''
        else:
            script = 'cd /home/user/.ow21-docker; docker load -i images.tar\n'
            for tag, digest in IMAGES.items():
                script += f'''test "$(docker image inspect -f '{{{{.Id}}}}' {tag})" = sha256:{digest}\n'''
                if tag.startswith('adlsdztony/awsmock-ami:'):
                    script += f'docker tag {tag} {tag.split("/")[1].removesuffix("-v1")}\n'
            script += 'rm -f -- *.deb images.tar docker-compose; cd ..; rmdir .ow21-docker'
        self._checked(['bash', '-ec', "echo '{CLIENT_PASSWORD}' | sudo -S -p '' bash -ec \"$1\"",
                       'setup', script], timeout)
        self.stage += 1
        print('082 verified:', 'guest runtime' if self.stage == 1 else 'four guest images', flush=True)


def attach_guest(runtime, row):
    if (row.get('task') != '082' or row.get('lane', 'offline') != 'offline'
            or tuple(row.get('sites', ())) != ('mailhub',) or row.get('setup_profile') != PROFILE):
        raise ValueError('082 requires isolated MailHub and offline media')

    class WithAWS(runtime.env_class):
        def _call_task_setup(self, task_config, use_proxy):
            row.pop('guest_aws_verified', None)
            if task_config['id'] != '082' or use_proxy:
                raise RuntimeError('unexpected 082 environment')
            setup = GuestSetup(self.setup_controller)
            task_config.setup(setup, use_proxy=False)
            if setup.stage != 3:
                raise RuntimeError('incomplete guest AWS setup')
            setup.execute(['curl', '--noproxy', '*', '-fsS', '--max-time', '10', '-o', '/dev/null',
                           'http://localhost:3000/health'], check=True, timeout=15)
            row['guest_aws_verified'] = True

    runtime.aws_media = True
    runtime.env_class = WithAWS
