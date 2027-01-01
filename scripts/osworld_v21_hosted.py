"""Per-probe GitLab/Overleaf. Never use the machine's Docker socket or remote services."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import requests

SITES = {'gitlab', 'overleaf'}
ARCHIVES = {
    'gitlab-ce': '984448186b24aa59a9ccc4e8fbb9de2937949f8cbf0a3dbb6415709c8e580635',
    'mongo': 'a337ad8255340462f8a1726887ac9112faf191c14565c431c1efc537b6f52efe',
    'redis': 'a49ae082796c44ea092b56eff8389a2d9e5ad3e4180b05b3b26d0e880c736bde',
    'sharelatex': '23464868ec2270d97c63da3b710ba36d95c6864d4c9333999eccf7ecff4a870e',
}
COMPOSE = '3542983b5e179b6f0a7ddb4ad421fa859122a207ecffdb9105fbf2a27649b1da'
TEX_LOCK = '209d89b534ed5195c1e841861dd75cc2eb390cf01a42cdc721a29496be3ae0c4'
SOCKET = 'unix:///run/ow.sock'
# 082: keep the outer MailHub route separate from the guest's docker0 and Compose networks.
NESTED_BRIDGE = '10.82.0.1/24'


def verify(path, expected, algo='sha256'):
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, algo).hexdigest() != expected:
            raise ValueError('unexpected hosted service input: ' + path.name)


def images(name):
    return ('gitlab-ce',) if name == 'gitlab' else ('mongo', 'redis', 'sharelatex')


def verify_inputs(root, name):
    if name not in SITES:
        raise ValueError('unknown hosted service')
    for image in images(name):
        verify(root / (image + '.tar'), ARCHIVES[image])
    if name == 'overleaf':
        verify(root / 'web-compose.yml', COMPOSE)
        verify(root / 'tex.lock', TEX_LOCK)
        for pkg, digest in json.loads((root / 'tex.lock').read_bytes()).items():
            verify(root / (pkg + '.tar.xz'), digest, 'sha512')


def wait_ready(test, label, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if test():
                return
        except requests.RequestException:
            pass
        time.sleep(2)
    raise RuntimeError(label + ' not ready')


@contextmanager
def daemon(scratch, *, vm_bridge=False, nested_docker=False):
    if os.getpid() != 1 or not scratch.resolve().is_relative_to('/home'):
        raise RuntimeError('private probe namespace required')
    for ns in ('mnt', 'net'):
        parent = os.environ.get('PROBE_PARENT_' + ns)
        if not parent or os.readlink('/proc/self/ns/' + ns) == parent:
            raise RuntimeError('refusing shared Docker namespace')
    for family in ('-4', '-6'):
        if subprocess.check_output(['ip', family, 'route']).strip():
            raise RuntimeError('unexpected network route')
    for target in ('run', 'tmp', 'var/tmp'):
        directory = scratch / target
        directory.mkdir(mode=0o700, parents=True)
        subprocess.run(['mount', '-n', '--bind', str(directory), '/' + target], check=True)
    config = scratch / 'daemon.json'
    if nested_docker and not vm_bridge:
        raise ValueError('nested Docker requires the private VM bridge')
    config.write_text(json.dumps({'bip': NESTED_BRIDGE} if nested_docker else {}))
    env = dict(PATH=os.environ['PATH'], HOME=str(scratch), TMPDIR=str(scratch), TMP=str(scratch),
               TEMP=str(scratch), DOCKER_CONFIG=str(scratch / 'client'))
    # All Docker state (including /run and anonymous volumes) belongs to this attempt.
    proc = subprocess.Popen(['dockerd', '--config-file', str(config), '--host', SOCKET,
        '--exec-root=/run/ow', '--pidfile=/run/ow.pid', '--data-root', str(scratch / 'docker'),
        *([] if vm_bridge else ['--bridge=none']), '--iptables=false', '--ip6tables=false', '--ip-forward=false', '--ip-masq=false',
        '--storage-driver=overlay2', '--exec-opt', 'native.cgroupdriver=cgroupfs'], env=env,
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)

    def docker(*args, data=None, timeout=400, check=True, extra=None):
        if proc.poll() is not None:
            raise RuntimeError('private daemon exited')
        result = subprocess.run(['docker', '--host', SOCKET, *args], input=data, env={**env, **(extra or {})},
                                 capture_output=True, timeout=timeout)
        if check and result.returncode:
            # No raw service output or environment variables in the probe evidence.
            raise RuntimeError(f'private docker {args[0]} failed ({result.returncode})')
        return result

    try:
        wait_ready(lambda: Path('/run/ow.sock').is_socket() and not docker('info', check=False).returncode,
                   'private daemon', 40)
        yield docker
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=45)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def start_gitlab(docker, port):
    host = 'gitlab.ow21.test'
    settings = f"""external_url 'http://{host}'
nginx['listen_port'] = {port}
nginx['listen_addresses'] = ['127.0.0.1']
prometheus_monitoring['enable'] = false
puma['worker_processes'] = 2
sidekiq['concurrency'] = 5
letsencrypt['enable'] = false
gitlab_rails['gitlab_email_enabled'] = false
"""
    docker('run', '-d', '--pull=never', '--name', 'gitlab', '--network=host', '--shm-size=256m',
           '-e', 'GITLAB_DISABLE_OPENSSH=true', '-e', 'GITLAB_OMNIBUS_CONFIG', 'ow21/gitlab-ce:locked',
           extra={'GITLAB_OMNIBUS_CONFIG': settings})
    url = f'http://127.0.0.1:{port}'
    wait_ready(lambda: docker('inspect', '-f', '{{.State.Running}}', 'gitlab').stdout.strip() == b'true'
               and requests.get(url + '/-/readiness', headers={'Host': host}, timeout=5).status_code == 200,
               'GitLab', 600)
    # Bootstrap the API of our own new database, never use a pre-existing account/token.
    script = """user = User.find_by_username!('root')
pat = user.personal_access_tokens.create!(name: 'ow21-probe', scopes: [:api], expires_at: Date.tomorrow)
puts pat.token
"""
    reply = docker('exec', '-i', 'gitlab', 'gitlab-rails', 'runner', '-', data=script.encode(), timeout=150)
    token = reply.stdout.decode().strip().splitlines()[-1]
    if not token.startswith('glpat-'):
        raise RuntimeError('GitLab API initialization failed')
    response = requests.get(url + '/api/v4/user', headers={'Host': host, 'PRIVATE-TOKEN': token},
                            allow_redirects=False, timeout=10)
    if response.status_code != 200 or response.json().get('is_admin') is not True:
        raise RuntimeError('GitLab API not ready')
    return {'GITLAB_URL': 'http://' + host, 'GITLAB_PRIVATE_TOKEN': token}


def start_overleaf(docker, port, root, scratch, *, vm_bridge=False):
    import tarfile
    import yaml

    # Compose command arguments are strings, including Redis's unquoted `yes`.
    spec = yaml.load((root / 'web-compose.yml').read_bytes(), Loader=yaml.BaseLoader)
    services = spec['services']
    env = {k: v.replace('${HOST_SUFFIX:-localhost}', 'ow21.test') for k, v in spec['x-overleaf-env'].items()}
    network = ['--network=host', '--pull=never', '--add-host=overleaf_web_mongo:127.0.0.1',
               '--add-host=overleaf_web_redis:127.0.0.1']
    for name in ('mongo', 'redis'):
        command = services['overleaf_web_' + name]['command']
        if vm_bridge:
            # These services use the private namespace's host network. Never listen on the VM bridge.
            if name == 'mongo':
                i = command.index('--bind_ip_all')
                command[i:i + 1] = ['--bind_ip', '127.0.0.1']
            else:
                command += ['--bind', '127.0.0.1']
        docker('run', '-d', '--name', name, *network, f'ow21/{name}:locked', *command)
    print('checking private databases', flush=True)
    wait_ready(lambda: docker('exec', 'mongo', *services['overleaf_web_mongo_init']['command'],
                              check=False, timeout=30).returncode == 0, 'Mongo replica set', 100)
    wait_ready(lambda: docker('exec', 'redis', 'redis-cli', 'ping', check=False).stdout.strip() == b'PONG',
               'Redis', 40)
    flags = [flag for key in env for flag in ('-e', key)]
    bootstrap = services['overleaf_web_admin_bootstrap']
    print('provisioning local Overleaf', flush=True)
    docker('run', '--rm', *network, *flags, '-w', bootstrap['working_dir'], '--entrypoint', 'sh',
           'ow21/sharelatex:locked', *(arg.replace('$$', '$') for arg in bootstrap['entrypoint'][1:]),
           extra=env, timeout=180)
    tex = scratch / 'tex'
    tex.mkdir()
    for package in json.loads((root / 'tex.lock').read_bytes()):
        with tarfile.open(root / (package + '.tar.xz')) as archive:
            archive.extractall(tex, filter='data')
    # Same frozen TeX packages as the release Dockerfile, without a networked tlmgr run.
    script = f'''set -eu
cp -a /probe-tex/. /usr/local/texlive/2025/texmf-dist/
mktexlsr /usr/local/texlive/2025/texmf-dist
for pkg in algorithm2e booktabs caption float ifoddpage listings pdfcol pgf ragged2e relsize tcolorbox tikzfill titlesec xcolor; do
  kpsewhich "$pkg.sty" >/dev/null
done
sed -i 's/listen  *80;/listen 127.0.0.1:{port};/' /etc/nginx/sites-enabled/overleaf.conf
exec /sbin/my_init'''
    docker('run', '-d', '--name', 'overleaf', *network, *flags, '-v', str(tex) + ':/probe-tex:ro',
           '--entrypoint', 'bash', 'ow21/sharelatex:locked', '-ec', script, extra=env)
    print('checking Overleaf login', flush=True)
    wait_ready(lambda: requests.get(f'http://127.0.0.1:{port}/login', headers={'Host': 'overleaf.ow21.test'},
                                    timeout=5).status_code == 200, 'Overleaf', 200)
    return {}


@contextmanager
def service(base, name, port, scratch, *, vm_docker=None):
    root = base / 'overleaf'
    verify_inputs(root, name)
    # Docker probes own a single private daemon for the entire attempt, including cleanup.
    with (daemon(scratch) if vm_docker is None else nullcontext(vm_docker)) as docker:
        for image in images(name):
            print('loading verified image:', image, flush=True)
            docker('load', '-i', str(root / (image + '.tar')))
        print('starting isolated service:', name, flush=True)
        # Startup can fail after creating containers (e.g. the Overleaf login
        # check). Clean those up too, before the private daemon is stopped.
        try:
            if name == 'gitlab':
                settings = start_gitlab(docker, port)
            else:
                settings = start_overleaf(docker, port, root, scratch, vm_bridge=vm_docker is not None)
            # DesktopEnv constructs its Docker SDK client even for an attached VM.
            yield {**settings, 'DOCKER_HOST': SOCKET}
        finally:
            docker('rm', '-f', '-v', *(['gitlab'] if name == 'gitlab' else ['overleaf', 'redis', 'mongo']),
                   check=False, timeout=60)
