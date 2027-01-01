"""Opt-in public HTTPS transport for V2.1 WAIT diagnostics only.

Each private VM namespace can reach a short-lived, per-attempt CONNECT
bridge. No inherited proxy credentials, generic forwarding or host network.
"""
from __future__ import annotations

import base64
import contextlib
from dataclasses import dataclass, field
import hashlib
import os
from ipaddress import IPv4Address
from pathlib import Path
import selectors
import socket
import socketserver
import ssl
import threading
from urllib.parse import urlsplit

from alvarezgui.node_agent.osworld_v2_pages import PUBLIC_TABS, inspect_public_tabs

PROFILE = 'online-https-v11'
FIGMA_PROFILE = 'online-https-v12-figma-static'
SITE_IMAGES = 'online-https-v10-site-images'
IMAGE_TASKS = {'016', '036', '039'}
LATEX_TOOLS = ('latexmk', 'pdflatex', 'bibtex', 'project', 'extension')
TEX_SHA256 = 'ad330f54f82658bd0fba6529708e656d7cfd75ea0cdb2ff455450750b4e81965'
VSIX_SHA256 = '4be29f1e9ab461064ba9c1c1d255a894903422f028543becf096c954f70b8a9f'
ADAPTED = {'006', '023', '033', '037', '086'}
LIBERO_SHA256 = 'fdec8c6a203a24a43368246128b91cbd3d622c1116baebc5d471925f37df8c37'
PACKAGES_SHA256 = 'c001d00c01e874e215b20313abb369464ddd05debb9cf77b14fb1042225b03d3'
LIBERO_INSTALL = ('pip install opencv-python==4.6.0.66 h5py robosuite==1.4.0 mujoco==2.3.7 bddl==1.0.1 '
                  'termcolor easydict cloudpickle==2.1.0 gym==0.25.2')
ROBOX_SHA256 = 'ceabb98b1bca1f30150b2eb99d44a8a4b6748ca2038e12f2917b5321f75cc608'
SITE_BUNDLE = 'guest-086.tar.gz'
SITE_SHA256 = '26491d4d4f6bca61fe7d5b3ede19ae41af7dbac9b4ee37e54f098f7542f68605'
SITE_ROOT = '/home/user/Downloads/website/.cache/task086data'
SITE_DIRS = ('website1', 'website2', 'website3/course-website')
GUEST_PROXY = 'http://10.0.2.2:18080'
# Only public endpoints needed for the audited smoke tests. This is NOT
# unrestricted internet and is not an acceptance policy for model runs.
PUBLIC = {'www.google.com', 'google.com', 'taoyds.github.io', 'investmentpolicy.unctad.org',
          'os-world.github.io', 'osworld-v1.xlang.ai', 'toolathlon.xyz', 'www.figma.com',
          'arxiv.org', 'www.gstatic.com', 'maps.gstatic.com', 'maps.googleapis.com',
          'fonts.googleapis.com', 'fonts.gstatic.com', 'github.com', 'api.github.com',
          'codeload.github.com', 'raw.githubusercontent.com', 'api.semanticscholar.org',
          'openai.com', 'cdn.openai.com', 'lifelong-robot-learning.github.io'}


def endpoint(value):
    parsed = urlsplit(value)
    if (parsed.scheme != 'http' or not parsed.hostname or not parsed.port or parsed.username is not None
            or parsed.path not in ('', '/') or parsed.query or parsed.fragment):
        raise ValueError('use an explicit credential-free http://host:port egress proxy')
    return parsed.hostname, parsed.port


@dataclass(frozen=True)
class Upstream:
    address: tuple[str, int]
    tls: ssl.SSLContext | None = field(default=None, repr=False)
    authorization: bytes = field(default=b'', repr=False)

    def __post_init__(self):
        if self.authorization and self.tls is None:
            raise ValueError('proxy authentication requires TLS')
        if self.tls is not None and (not self.tls.check_hostname or self.tls.verify_mode != ssl.CERT_REQUIRED):
            raise ValueError('proxy TLS verification required')


def docker_upstream(env):
    """Read only explicitly injected Docker settings. Neither URL nor credentials go to the guest."""
    value = env.get('OW21_HTTP_PROXY', '')
    user, password = env.get('OW21_PROXY_USERNAME'), env.get('OW21_PROXY_PASSWORD')
    if any(c.isspace() or not c.isprintable() for c in value):
        raise ValueError('invalid proxy URL')
    parsed = urlsplit(value)
    if parsed.scheme == 'http' and user is None and password is None:
        return Upstream(endpoint(value))
    if (parsed.scheme != 'https' or not parsed.hostname or not parsed.port or parsed.username is not None
            or parsed.path not in ('', '/') or parsed.query or parsed.fragment):
        raise ValueError('expected HTTPS proxy without userinfo')
    auth = b''
    if user is not None or password is not None:
        if not user or not password or ':' in user or not (user + password).isprintable():
            raise ValueError('incomplete or invalid proxy credentials')
        auth = b'Proxy-Authorization: Basic ' + base64.b64encode(f'{user}:{password}'.encode()) + b'\r\n'
    return Upstream((parsed.hostname, parsed.port), verified_tls(), auth)


def verified_tls():
    tls = ssl.create_default_context()
    if not tls.get_ca_certs() and not os.environ.get('SSL_CERT_FILE') and not os.environ.get('SSL_CERT_DIR'):
        for bundle in ('/etc/ssl/certs/ca-certificates.crt', '/etc/pki/tls/certs/ca-bundle.crt'):
            if Path(bundle).is_file():
                tls.load_verify_locations(cafile=bundle)
                break
    return tls


def destination(line, *, task=None):
    # Figma loads its renderer and design data dynamically. Only the 075
    # Docker gateway needs this origin; never mutate the shared host set.
    hosts = PUBLIC | {'static.figma.com'} if task == '075' else PUBLIC
    for host in hosts:
        if line in (f'CONNECT {host}:443 HTTP/1.1'.encode(), f'CONNECT {host}:443 HTTP/1.0'.encode()):
            return host
    return None


def relay(left, right):
    with selectors.DefaultSelector() as selector:
        selector.register(left, selectors.EVENT_READ, right)
        selector.register(right, selectors.EVENT_READ, left)
        while events := selector.select(45):
            for key, _ in events:
                data = key.fileobj.recv(65536)
                if not data:
                    return
                key.data.sendall(data)
                # Decrypted bytes already buffered by OpenSSL may not trigger a new socket event.
                if isinstance(key.fileobj, ssl.SSLSocket):
                    while key.fileobj.pending():
                        key.data.sendall(key.fileobj.recv(65536))


class Gateway(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.settimeout(30)
        with contextlib.suppress(OSError):
            data = bytearray()
            while b'\r\n\r\n' not in data:
                chunk = self.request.recv(4096)
                if not chunk or len(data) + len(chunk) > 16384:
                    return
                data.extend(chunk)
            host = destination(data.partition(b'\r\n')[0], task=self.server.task)
            if not host or not data.endswith(b'\r\n\r\n'):
                self.request.sendall(b'HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n')
                return
            # Rebuild the request. Never forward guest headers or expose upstream authentication errors.
            target = self.server.endpoint
            with contextlib.ExitStack() as stack:
                upstream = stack.enter_context(socket.create_connection(target.address, timeout=20))
                if target.tls is not None:
                    upstream = stack.enter_context(target.tls.wrap_socket(upstream, server_hostname=target.address[0]))
                upstream.sendall(f'CONNECT {host}:443 HTTP/1.1\r\nHost: {host}:443\r\n'.encode()
                                 + target.authorization + b'\r\n')
                reply = bytearray()
                while b'\r\n\r\n' not in reply:
                    chunk = upstream.recv(4096)
                    if not chunk or len(reply) + len(chunk) > 16384:
                        return
                    reply.extend(chunk)
                headers, _, rest = reply.partition(b'\r\n\r\n')
                status = headers.partition(b'\r\n')[0].split()[:2]
                if status not in ([b'HTTP/1.0', b'200'], [b'HTTP/1.1', b'200']):
                    self.request.sendall(b'HTTP/1.1 502 Bad Gateway\r\nConnection: close\r\n\r\n')
                    return
                self.request.sendall(b'HTTP/1.1 200 Connection established\r\n\r\n' + rest)
                relay(self.request, upstream)


class LocalBridge(socketserver.BaseRequestHandler):
    def handle(self):
        with contextlib.suppress(OSError), socket.socket(socket.AF_UNIX) as channel:
            channel.settimeout(30)
            self.request.settimeout(30)
            channel.connect(self.server.endpoint)
            relay(self.request, channel)


@contextlib.contextmanager
def serving(server, target):
    with server:
        server.endpoint = target
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, args=(0.2,), daemon=True)
        thread.start()
        try:
            yield
        finally:
            server.shutdown()
            thread.join()


def gateway(tmp, proxy, *, task=None):
    target = proxy if isinstance(proxy, Upstream) else Upstream(endpoint(proxy))
    server = socketserver.ThreadingUnixStreamServer(str(Path(tmp) / 'egress'), Gateway)
    server.task = task
    return serving(server, target)


class NoEgress(socketserver.StreamRequestHandler):
    """Setup-only probe: no upstream socket, no destination logging, never acknowledge a tunnel."""
    timeout = 5

    def handle(self):
        with contextlib.suppress(OSError):
            for _ in range(64):
                line = self.rfile.readline(4096)
                if not line:
                    return
                if line == b'\r\n':
                    self.wfile.write(b'HTTP/1.1 403 Forbidden\r\nConnection: close\r\nContent-Length: 0\r\n\r\n')
                    return


def bridge(tmp, *, address='127.0.0.1', blocked=False):
    path = Path(tmp) / 'egress'
    ip = IPv4Address(address)
    if (os.getpid() != 1 or not ip.is_private or ip.is_unspecified or ip.is_link_local or ip.is_reserved
            or (path.exists() if blocked else not path.is_socket())):
        raise RuntimeError('online probe requires private namespace and matching egress bridge')
    handler = NoEgress if blocked else LocalBridge
    return serving(socketserver.ThreadingTCPServer((str(ip), 18080), handler), None if blocked else str(path))


class OnlineSetup:
    """Only replace blocking setup operations, never actions or evaluator calls."""
    def __init__(self, controller, task, root, *, guest_proxy=GUEST_PROXY):
        self.controller, self.task, self.root = controller, task, root
        self.guest_proxy = guest_proxy
        self.applied = 0

    def __getattr__(self, name):
        return getattr(self.controller, name)

    def _upload(self, name, digest):
        archive = self.root / 'cache' / name
        with archive.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                raise RuntimeError(f'{self.task} dependencies failed verification')
        path = f'/home/user/{name}'
        self.controller.download([{'url': str(archive), 'path': path}])
        self.controller.execute(['bash', '-ec', f'echo "{digest}  {path}" | sha256sum -c -'], check=True)
        return path

    def _unpack(self, name, digest, directory, *, strip=0):
        path = self._upload(name, digest)
        self.controller.execute(['bash', '-ec',
            f'mkdir -p {directory}; tar -xf {path} -C {directory} --strip-components={strip}; rm -f {path}'],
            check=True, timeout=180)

    def launch(self, command, *args, **kwargs):
        if self.task in PUBLIC_TABS and command == ['google-chrome', '--remote-debugging-port=1337']:
            command = [*command, f'--proxy-server={self.guest_proxy}',
                       '--proxy-bypass-list=localhost;127.0.0.1;[::1];*.ow21.test']
        return self.controller.launch(command, *args, **kwargs)

    def execute(self, command, *args, **kwargs):
        if self.task == '037':
            if args or kwargs != {'shell': True}:
                raise RuntimeError('unexpected LaTeX setup options')
            if self.applied == 0 and command == 'unzip /home/user/Downloads/project.zip -d /home/user/Desktop/project':
                self.controller.execute(command, shell=True, check=True)
            elif self.applied == 1 and command == 'code --install-extension james-yu.latex-workshop --force':
                path = self._upload('latex-workshop-9.17.0.vsix', VSIX_SHA256)
                self.controller.execute(['bash', '-ec', f'code --install-extension {path} --force; rm -f {path}'],
                                        check=True, timeout=180)
            elif self.applied == 2 and command == (
                "set -eu; echo '{CLIENT_PASSWORD}' | sudo -S apt-get update -qq; "
                "echo '{CLIENT_PASSWORD}' | sudo -S apt-get install -y --no-install-recommends "
                'latexmk texlive texlive-latex-extra texlive-fonts-recommended texlive-publishers texlive-science'
            ):
                self._unpack('tex-jammy.tar', TEX_SHA256, '/home/user/.ow21-tex')
                self.controller.execute(['bash', '-ec', "cd /home/user/.ow21-tex; echo '{CLIENT_PASSWORD}' | "
                    'sudo -S env DEBIAN_FRONTEND=noninteractive dpkg -i ./*.deb; rm -f ./*.deb'],
                    check=True, timeout=600, quiet=True)
            else:
                raise RuntimeError('unexpected LaTeX setup command')
            self.applied += 1
            return
        if self.task == '033' and self.applied < 2:
            if args or kwargs:
                raise RuntimeError('unexpected LIBERO setup options')
            if self.applied == 0 and command == ['bash', '-c', LIBERO_INSTALL]:
                directory = '/home/user/.ow21-packages'
                self._unpack('guest-033.tar', PACKAGES_SHA256, directory)
                self.controller.execute(['bash', '-ec', f'PIP_NO_INDEX=1 PIP_FIND_LINKS={directory} '
                    f'PIP_NO_BUILD_ISOLATION=1 PIP_NO_CACHE_DIR=1 {LIBERO_INSTALL} --no-build-isolation; '
                    f'rm -rf {directory}'], check=True, timeout=450)
            elif self.applied == 1 and command == ['git', 'clone', 'https://github.com/ThisisXXZ/LIBERO.git']:
                self._unpack('LIBERO33.tar.gz', LIBERO_SHA256, '/home/user/LIBERO', strip=1)
            else:
                raise RuntimeError('unexpected LIBERO setup command')
            self.applied += 1
            return
        if self.task == '023':
            if args or kwargs != {'quiet': True}:
                raise RuntimeError('unexpected ROBOX setup options')
            if command == ['git', 'clone', 'https://github.com/ThisisXXZ/ROBOX.git']:
                if self.applied:
                    raise RuntimeError('duplicate ROBOX source')
                # The next official command removes .git. Use the pinned working tree only.
                self._unpack('ROBOX.tar.gz', ROBOX_SHA256, '/home/user/ROBOX', strip=1)
                self.applied = 1
                return
            if command == ['bash', 'Miniconda3-latest-Linux-x86_64.sh', '-b', '-p', '~/miniconda3',
                           '>/dev/null', '2>&1']:
                # execve does not interpret shell redirects or the home shortcut.
                command = [*command[:4], '/home/user/miniconda3']
            if command == ['bash', '-c', 'rm -f ~/Miniconda3-latest-Linux-x86_64.sh && conda clean --all -y 2>/dev/null ']:
                command = ['bash', '-c', 'source ~/miniconda3/etc/profile.d/conda.sh && ' + command[2]]
            return self.controller.execute(command, check=True, timeout=300, **kwargs)
        if self.task == '006' and command == ['libreoffice', '--calc', '/home/user/internal_application.xlsx']:
            if args or kwargs or self.applied:
                raise RuntimeError('unexpected Calc launch')
            self.controller.launch(command)
            self.applied = 1
            return
        if self.task == '086' and isinstance(command, list) and any('npm install' in part for part in command):
            if args or kwargs or self.applied >= len(SITE_DIRS) or command != [
                    'bash', '-c', f'cd {SITE_ROOT}/{SITE_DIRS[self.applied]} && npm install --silent']:
                raise RuntimeError('unexpected website install command')
            if self.applied == 0:
                self._unpack(SITE_BUNDLE, SITE_SHA256, SITE_ROOT)
            self.applied += 1
            return
        return self.controller.execute(command, *args, **kwargs)

    def verify(self):
        if self.task == '006' and self.applied == 1:
            self.controller.execute(['bash', '-ec', 'test -s /home/user/internal_application.xlsx; '
                'test -d /home/user/.thunderbird; for i in {1..60}; do '
                'wmctrl -lx | grep -i calc | grep -qi internal_application && exit 0; sleep 1; done; exit 1'],
                check=True, timeout=75)
        elif self.task == '037' and self.applied == 3:
            self.controller.execute(['bash', '-ec', 'command -v latexmk pdflatex bibtex; '
                'kpsewhich article.cls; kpsewhich amsmath.sty'], check=True)
        elif self.task == '033' and self.applied == 2:
            self.controller.execute(['bash', '-ec', 'cd /home/user/LIBERO; test -s ~/.libero/config.yaml; '
                'test -d libero/libero/assets; python3 -c "import cv2,h5py,mujoco,robosuite,bddl,termcolor,'
                'easydict,cloudpickle,gym; assert mujoco.__version__ == \'2.3.7\'"'], check=True, timeout=90)
        elif self.task == '023' and self.applied == 1:
            self.controller.execute(['bash', '-ec', 'cd /home/user; test -s ROBOX/requirements.txt; '
                'test -d ROBOX/robox; test ! -e ROBOX/.git; test ! -e Miniconda3-latest-Linux-x86_64.sh; '
                'test "$(stat -c %s /tmp/tmp_file)" = 1887436800; miniconda3/bin/conda --version'], check=True)
        elif self.task == '086' and self.applied == len(SITE_DIRS):
            self.controller.execute(['bash', '-ec', 'test -s /home/user/Desktop/student_card.png; '
                'for port in 3000 3002 3003; do curl --noproxy localhost -fsS --max-time 5 '
                '"http://localhost:$port/" -o /dev/null; done'], check=True, timeout=25)
        else:
            raise RuntimeError('incomplete online setup adaptation')


def inspect_latex(env):
    import json
    result = env.controller.execute_python_command(
        'import json, shutil, subprocess, pathlib; '
        'tools = {name: bool(shutil.which(name)) for name in ("latexmk", "pdflatex", "bibtex")}; '
        'tools["project"] = any(pathlib.Path("/home/user/Desktop/project").rglob("*.tex")); '
        'tools["extension"] = "james-yu.latex-workshop" in subprocess.run(["code", "--list-extensions"], '
        'text=True, capture_output=True, timeout=15, check=True).stdout.lower().splitlines(); '
        'print(json.dumps(tools))')
    return json.loads(result['output'])


def attach_guest(runtime, row, *, proxy_host='10.0.2.2', blocked=False):
    ip = IPv4Address(proxy_host)
    if not ip.is_private or ip.is_loopback or ip.is_unspecified or ip.is_link_local or ip.is_reserved:
        raise ValueError('expected a private guest proxy address')
    proxy = f'http://{ip}:18080'

    class WithEgress(runtime.env_class):
        def _call_task_setup(self, task_config, use_proxy):
            if row['task'] not in ADAPTED and row['task'] not in PUBLIC_TABS:
                return super()._call_task_setup(task_config, use_proxy)
            if task_config['id'] != row['task']:
                raise RuntimeError('unexpected online task')
            controller = OnlineSetup(self.setup_controller, row['task'], runtime.root, guest_proxy=proxy)
            task_config.setup(controller, use_proxy=use_proxy)
            if row['task'] in ADAPTED:
                controller.verify()
                row['online_setup_checked'] = True

        def _start_emulator(self):
            super()._start_emulator()
            row.pop('https_verified', None)
            row.pop('egress_denied', None)
            row.pop('online_setup_checked', None)
            # The proxy resolves its destinations. No direct resolver is available
            # in this namespace; avoid exhausting slirp sockets on DNS retries.
            if not row.get('sites'):
                self.setup_controller.execute(['bash', '-ec',
                    "echo '{CLIENT_PASSWORD}' | sudo -S sh -ec 'echo nameserver 127.0.0.1 > /etc/resolv.conf.ow21; "
                    "echo options attempts:1 timeout:1 >> /etc/resolv.conf.ow21; "
                    "mv -Tf /etc/resolv.conf.ow21 /etc/resolv.conf'"], check=True, quiet=True, timeout=15)
            if blocked:
                # Exercise the guest-to-bridge path without a DNS lookup or a real destination.
                test = f'''test "$(curl -s --max-time 10 --proxy {proxy} -o /dev/null -w '%{{http_connect}}' https://probe.invalid/)" = 403'''
            else:
                test = f'''test "$(curl -fsS --max-time 30 --retry 1 --proxy {proxy} -o /dev/null -w '%{{http_code}}' https://www.google.com/generate_204)" = 204'''
            self.setup_controller.execute(['bash', '-ec', f'''
                gsettings set org.gnome.system.proxy ignore-hosts "['localhost','127.0.0.1','::1','*.ow21.test']"
                for proto in http https; do
                    gsettings set org.gnome.system.proxy.$proto host {ip}
                    gsettings set org.gnome.system.proxy.$proto port 18080
                done
                gsettings set org.gnome.system.proxy mode manual
                test "$(gsettings get org.gnome.system.proxy mode)" = "'manual'"
                {test}
                '''], check=True, timeout=80, quiet=True)
            row['egress_denied' if blocked else 'https_verified'] = True
    runtime.env_class = WithEgress
