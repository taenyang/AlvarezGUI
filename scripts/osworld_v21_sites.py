"""Short-lived OSWorld-web services for the local, network-isolated WAIT probe only."""
from __future__ import annotations

import asyncio
import base64
from contextlib import contextmanager, ExitStack
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.parse import urlsplit

import requests

if __package__:
    from . import osworld_v21_hosted as hosted
else:
    import osworld_v21_hosted as hosted

SUFFIX = 'ow21.test'
PROFILE = 'isolated-web-v2'
IMAGE_PROFILE = 'isolated-web-v3-images'
STREAM_PROFILE = 'isolated-web-v2-stream-history'
STREAM_ROUTE = '/_ow21_stream/'
STREAM_VIEW = '/api/streamview/bootstrap'
ARTICLE = '/2024/02/12/multitrack-audio-for-podcast-mixing-practice/'
DOWNLOAD = '/downloads/INTERFACINGLINUX-PODMIX-FREE-03.zip'
# Both validated state files reference these exact three URLs, not the
# similarly named task_060 file. Never expose an entire task directory.
STREAM_FILES = ('task_058/golden_ratio.mp4', 'task_058/task_182.mp4', 'task_058/task_184.mp4')
TASK_STREAMS = {
    '015': ('shared/labplot.mp4',),
    '050': ('task_050/reaper.mp4', 'task_050/reaper_ducking_sidechain.mp4', 'shared/labplot.mp4'),
    '056': ('task_056/shotcut_cinematic_titles_tutorial.mp4', 'shared/labplot.mp4'),
    '058': STREAM_FILES, '060': STREAM_FILES,
}
STREAM_LOCK = 'db26f4f3a4e0e96eae2760ebaba98456bd628d386b7b16091f7dd26e14283174'
IMAGE_PREFIX = 'https://huggingface.co/datasets/xlangai/osworld_v2_assets/resolve/main/'
IMAGE_ROUTE = '/_ow21_images/'
# Render endpoints only. In particular /api/state and all writes must pass unchanged.
IMAGE_VIEWS = {'mailhub': '/api/mail', 'teamchat': '/api/teamchat/workspace',
               'careerlink': '/api/linkedin/bootstrap', 'studio.streamview': STREAM_VIEW,
               'cloudcrm': '/api/crm/workspace', 'eventix': '/api/eventix/catalog'}
# Explicitly audited launch dependencies, not separate evaluation sets. No task
# instructions, user identities, reference states or scores belong here.
SITES = {
    '026': ('gitlab', 'teamchat'), '041': ('gitlab',),
    '057': ('overleaf',), '072': ('overleaf', 'teamchat', 'wandb'),
    '005': ('insurance-claim',), '007': ('mailhub',), '008': ('mailhub', 'vaultbank', 'expenseflow'),
    '013': ('formcraft',), '018': ('mailhub',), '020': ('budgetwise',), '028': ('mailhub',),
    '015': ('streamview',), '019': ('studio.streamview',), '056': ('streamview',),
    '016': ('careerlink', 'mailhub'), '036': ('teamchat',), '039': ('studio.streamview',),
    '050': ('streamview', 'interfacinglinux'),
    '031': ('teamchat',), '035': ('teamchat',),
    '073': ('teamchat', 'mailhub', 'reviewsphere'), '077': ('mailhub',), '079': ('mailhub',),
    '021': ('teamchat', 'eventix'), '038': ('cloudcrm', 'teamchat', 'mailhub'),
    '043': ('calendar', 'teamchat'), '046': ('mailhub', 'vaultbank', 'teamchat'),
    '052': ('travelhubpro',), '058': ('streamview',), '060': ('streamview',),
    '065': ('trippza',), '068': ('dinogame',), '098': ('visaapplication',),
    '069': ('mailhub', 'calendar'), '070': ('teamchat', 'awsconsole'),
    '081': ('overleaf-collab',), '082': ('mailhub',), '091': ('mailhub',), '100': ('slidepuzzle',),
    '101': ('glbviewer',), '102': ('mailhub',),
}
NEXT_SITES = {'calendar', 'travelhubpro', 'trippza', 'dinogame', 'slidepuzzle', 'glbviewer', 'reviewsphere',
              'awsconsole', 'wandb', 'visaapplication', 'careerlink', 'overleaf-collab'}
COLLAB_LOCK = 'ecd6df3f61b03120ed8aea13743da2e94eb93b4eb17043fc41f72a7aa9bd159d'
COMPILER_LOCK = '18d9602d45af1ed5affc68bca63ed63f7e84a47f8c323b84d33412f3e370f5a7'
COMPILER_URL = 'http://127.0.0.1:3001'
# The release embeds their entire initial state in the Python class.
INLINE_STATE = {'052', '070', '072', '073', '082', '100'}
BACKEND_LOCK = 'a255ac4cdabc98499980bff65598bfa158af6b33b42843da962c39eeccfed161'


def site_root(base, site):
    return base / {'mailhub': 'mail', 'studio.streamview': 'streamview'}.get(site, site)


EVENTIX_LOCK = '871c9b4a80158e2979a8b73172500e4f6a898ff4b37c3a0adab3ed115a7debce'
EVENTIX_DATA = ('cities.json', 'concerts.json', 'venues.json', 'sphere-seats.json', 'dolby-live-seats.json')


CLAIM_LOCK = '4d3dc8e5fa9294f07bc9befb5c2a7f3e4c187b53c48529cf91864e1f16537ae9'


def backend_python(base, name):
    # Only the audited ASGI apps with matching locks share MailHub's interpreter.
    if name in ('eventix', 'insurance-claim', 'streamview', 'studio.streamview'):
        return site_root(base, name) / 'backend/.venv/bin/python'
    return base / 'mail/backend/.venv/bin/python'


def frontend_root(base, name):
    root = site_root(base, name) / 'frontend'
    return root if name == 'insurance-claim' else root / 'dist'


def verify_compiler(tree):
    digest = hashlib.sha256()
    for path in sorted(tree.rglob('*')):
        if path.is_symlink():
            value = 'link:' + os.readlink(path)
        elif path.is_file():
            with path.open('rb') as stream:
                value = hashlib.file_digest(stream, 'sha256').hexdigest()
        elif path.is_dir():
            continue
        else:
            raise ValueError('unexpected compiler file')
        digest.update(f'{path.relative_to(tree)}:{value}\n'.encode())
    if digest.hexdigest() != COMPILER_LOCK:
        raise ValueError('unexpected Overleaf Collab compiler build')


def verify_builds(base, names):
    """Check the interpreter's lock against the server to be launched."""
    inputs = set()
    for name in names:
        root = site_root(base, name)
        if name in hosted.SITES:
            hosted.verify_inputs(base / 'overleaf', name)
            inputs.add(Path(hosted.__file__))
        elif name == 'interfacinglinux':
            public = root / 'public'
            inputs.update([public / 'index.html', public / 'styles.css'])
            inputs.update((public / 'assets').glob('*.svg'))
        elif name in NEXT_SITES:
            if name == 'overleaf-collab':
                if hashlib.sha256((root / 'package-lock.json').read_bytes()).hexdigest() != COLLAB_LOCK:
                    raise ValueError('unexpected Overleaf Collab lock')
                verify_compiler(root / 'tex-root')
            app = root / '.next/standalone'
            inputs.update([app / 'server.js', app / '.next/BUILD_ID', root / 'package-lock.json'])
            if not (app / '.next/static').is_dir():
                raise ValueError(f'missing {name} static build')
        else:
            python = backend_python(base, name)
            lock = {'eventix': EVENTIX_LOCK, 'insurance-claim': CLAIM_LOCK,
                    'streamview': STREAM_LOCK, 'studio.streamview': STREAM_LOCK}.get(name, BACKEND_LOCK)
            for backend in {root / 'backend', python.parents[2]}:
                if hashlib.sha256((backend / 'uv.lock').read_bytes()).hexdigest() != lock:
                    raise ValueError(f'unexpected web backend lock: {name}')
            if name == 'eventix':
                inputs.update(root / 'data' / file for file in EVENTIX_DATA)
            front = frontend_root(base, name)
            inputs.update([python, root / 'backend/app/main.py', front / 'index.html'])
            inputs.update((root / 'backend/app').rglob('*.py'))
            if name == 'insurance-claim':  # Upstream serves plain HTML/JS, no npm build.
                inputs.update([front / 'js/app.js', front / 'success.html', front / 'sw.js'])
            else:
                inputs.add(root / 'frontend/package-lock.json')
            inputs.update(p for p in front.rglob('*') if p.is_file())
    for path in inputs:
        if not path.is_file():
            raise ValueError(f'missing web build input: {path}')
    return sorted(inputs)


def verified_images(assets, index):
    from alvarezgui.node_agent.osworld_v2 import verify_asset

    images = {}
    for name, spec in index.items():
        if re.fullmatch(r'shared/external_images/[a-z0-9.-]+/[0-9a-f]{20}\.(jpg|png|webp)', name):
            path = assets / name
            verify_asset(path, *spec)
            images[IMAGE_PREFIX + name] = path
    return images


def verified_streams(assets, index, task):
    from alvarezgui.node_agent.osworld_v2 import verify_asset

    videos = {}
    for name in TASK_STREAMS[task]:
        verify_asset(assets / name, *index[name])
        videos[IMAGE_PREFIX + name] = assets / name
    return videos


def stream_samples(assets, task):
    """Boundary bytes for the verified task-specific files, never written to evidence."""
    samples = {}
    for name in TASK_STREAMS[task]:
        route = STREAM_ROUTE + hashlib.sha256((IMAGE_PREFIX + name).encode()).hexdigest() + '.mp4'
        with (assets / name).open('rb') as stream:
            start = stream.read(16)
            size = stream.seek(0, os.SEEK_END)
            if size < 32:
                raise ValueError('incomplete video file')
            stream.seek(-16, os.SEEK_END)
            samples[route] = {'size': size, 'first': list(start), 'last': list(stream.read(16))}
    return samples


def render_streams(payload, videos, images, served):
    for video in payload.get('data', {}).get('videos', []):
        for field in ('videoUrl', 'watchUrl', 'thumbnail', 'channelAvatar'):
            value = video.get(field)
            is_image = field in ('thumbnail', 'channelAvatar')
            path = (images if is_image else videos).get(value) if isinstance(value, str) else None
            if path:
                prefix = IMAGE_ROUTE if is_image else STREAM_ROUTE
                route = prefix + hashlib.sha256(value.encode()).hexdigest() + path.suffix
                served[route] = path
                video[field] = route


def image_asset(url, images, *, source_host='picsum.photos'):
    if url in images:
        return images[url]
    # Some initial states use original URLs. The release keys snapshots by
    # source host and the first 20 hex digits of the full URL hash.
    if not url.startswith(f'https://{source_host}/'):
        return None
    prefix = IMAGE_PREFIX + f'shared/external_images/{source_host}/' + hashlib.sha256(url.encode()).hexdigest()[:20]
    matches = [images[prefix + ext] for ext in ('.jpg', '.png', '.webp') if prefix + ext in images]
    return matches[0] if len(matches) == 1 else None


def mirror_field(item, key, images, served):
    value = item.get(key)
    source_host = 'img.youtube.com' if key == 'thumbnail' else 'picsum.photos'
    asset = image_asset(value, images, source_host=source_host) if isinstance(value, str) else None
    if asset:
        route = IMAGE_ROUTE + hashlib.sha256(value.encode()).hexdigest() + asset.suffix
        served[route] = asset
        item[key] = route


def render_images(payload, images, served, *, site=None):
    """Expose only exact URLs already visible in this site's successful view response."""
    if site == 'careerlink':
        feed = payload.get('linkedin') or {}
        mirror_field(feed.get('currentUser') or {}, 'banner', images, served)
        for post in feed.get('posts') or []:
            mirror_field(post, 'image', images, served)
    elif site == 'studio.streamview':
        data = payload.get('data') or {}
        for video in data.get('videos') or []:
            mirror_field(video, 'thumbnail', images, served)
        for thread in (data.get('comments') or {}).values():
            for comment in thread:
                mirror_field(comment, 'userAvatar', images, served)
                for reply in comment.get('replies') or []:
                    mirror_field(reply, 'userAvatar', images, served)
    if isinstance(payload, list):
        for item in payload:
            render_images(item, images, served)
    elif isinstance(payload, dict):
        for key, value in payload.items():
            if key in ('avatar', 'icon', 'imageUrl') and isinstance(value, str):
                mirror_field(payload, key, images, served)
            elif isinstance(value, (dict, list)):
                render_images(value, images, served)


def stream_projection(name, method, path):
    # The player replaces the initial projection with the response to its own
    # history update. Never generate the update, rewrite its body or touch /state.
    return name == 'streamview' and (method, path) in {
        ('GET', STREAM_VIEW), ('POST', '/api/streamview/history'),
    }


def article_file(base, assets, path):
    """Only the upstream static routes and the single indexed download for 050."""
    root = site_root(base, 'interfacinglinux') / 'public'
    if path == DOWNLOAD:
        return assets / 'task_050' / Path(DOWNLOAD).name
    if path in ('/', ARTICLE, '/index.html'):
        return root / 'index.html'
    if path == '/styles.css' or re.fullmatch(r'/assets/[a-z0-9-]+\.svg', path):
        return root / path[1:]
    return None


async def router(base, sites):
    from aiohttp import ClientSession, ClientTimeout, DummyCookieJar, web

    images = {url: Path(path) for url, path in json.loads(Path('images.json').read_bytes()).items()} if os.getenv('OW21_IMAGES') == '1' else {}
    videos = {url: Path(path) for url, path in json.loads(Path('streams.json').read_bytes()).items()} if os.getenv('OW21_STREAMS') == '1' else {}
    served = {name: {} for name, _ in sites.values()}
    async with ClientSession(auto_decompress=False, cookie_jar=DummyCookieJar(), timeout=ClientTimeout(total=45)) as client:
        async def route(request):
            if request.host not in sites:
                raise web.HTTPNotFound()
            name, port = sites[request.host]
            if name == 'interfacinglinux':
                if request.method not in ('GET', 'HEAD'):
                    raise web.HTTPMethodNotAllowed(request.method, ['GET', 'HEAD'])
                if request.path == ARTICLE.rstrip('/'):
                    raise web.HTTPMovedPermanently(location=ARTICLE)
                path = article_file(base, Path(os.environ['OSWORLD_FILE_BASE_URL']), request.path)
                if not path or not path.is_file():
                    raise web.HTTPNotFound()
                headers = {'Content-Disposition': 'attachment'} if request.path == DOWNLOAD else {}
                return web.FileResponse(path, headers=headers)
            if request.path.startswith((IMAGE_ROUTE, STREAM_ROUTE)):
                if request.method not in ('GET', 'HEAD') or request.path not in served[name]:
                    raise web.HTTPNotFound()
                return web.FileResponse(served[name][request.path])
            if name not in NEXT_SITES | hosted.SITES and not request.path.startswith(('/api', '/mcp')):
                root = frontend_root(base, name).resolve()
                path = (root / request.path.lstrip('/')).resolve()
                if not path.is_relative_to(root):
                    raise web.HTTPForbidden()
                return web.FileResponse(path if path.is_file() else root / 'index.html')
            omit = {'connection', 'keep-alive', 'transfer-encoding', 'upgrade', 'content-length'}
            headers = {k: v for k, v in request.headers.items() if k.lower() not in omit}
            stream_view = videos and stream_projection(name, request.method, request.path)
            mirror = stream_view or (request.method == 'GET' and images and request.path == IMAGE_VIEWS.get(name))
            if mirror:
                headers['Accept-Encoding'] = 'identity'
            async with client.request(request.method, f'http://127.0.0.1:{port}' + request.raw_path,
                                      headers=headers, data=await request.read(), allow_redirects=False) as reply:
                body = await reply.read()
                if mirror and reply.status == 200 and reply.content_type == 'application/json':
                    payload = json.loads(body)
                    if stream_view:
                        render_streams(payload, videos, images, served[name])
                    render_images(payload, images, served[name], site=name)
                    body = json.dumps(payload, separators=(',', ':'), ensure_ascii=False).encode()
                    omit.update(('etag', 'content-md5', 'content-encoding'))
                response = web.Response(status=reply.status, body=body)
                for key, value in reply.headers.items():
                    if key.lower() not in omit:
                        response.headers.add(key, value)
                return response

        app = web.Application(client_max_size=40 * 1024**2)
        app.router.add_route('*', '/{tail:.*}', route)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        await web.TCPSite(runner, '127.0.0.1', 80).start()
        await asyncio.Event().wait()


def routes(names):
    return {f'{name}.{SUFFIX}': (name, 8100 + i) for i, name in enumerate(names)}


def check_isolation():
    if os.getpid() != 1 or any(os.readlink('/proc/self/ns/' + ns) == os.environ.get('PROBE_PARENT_' + ns, '')
                               or not os.environ.get('PROBE_PARENT_' + ns) for ns in ('mnt', 'net')):
        raise RuntimeError('private network and mount namespaces required')
    if [line.split()[1] for line in subprocess.check_output(['ip', '-o', 'link', 'show', 'up'], text=True).splitlines()] != ['lo:']:
        raise RuntimeError('only loopback may be up')


def check_site(host, processes):
    url = 'http://' + host
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        if any(p.poll() is not None for p in processes):
            raise RuntimeError('web service stopped during startup')
        try:
            with requests.Session() as session:
                if host in {name + '.' + SUFFIX for name in hosted.SITES}:
                    path = '/users/sign_in' if host.startswith('gitlab.') else '/login'
                    page = session.get(url + path, timeout=5, allow_redirects=False)
                    page.raise_for_status()
                    if page.status_code != 200 or 'password' not in page.text.lower():
                        raise RuntimeError('missing login page: ' + host)
                    return
                if host == 'interfacinglinux.' + SUFFIX:
                    page = session.get(url + ARTICLE, timeout=5)
                    page.raise_for_status()
                    if DOWNLOAD not in page.text:
                        raise RuntimeError('missing official download link')
                    return
                first = session.get(url + '/api/state', timeout=3)
                first.raise_for_status()
                user = first.json()['user_id']
                second = session.get(url + '/api/state', timeout=3)
                fresh = requests.get(url + '/api/state', timeout=3)
                second.raise_for_status()
                fresh.raise_for_status()
                if not user or second.json()['user_id'] != user or fresh.json()['user_id'] == user:
                    raise RuntimeError('site does not isolate fresh sessions: ' + host)
                session.get(url, timeout=5).raise_for_status()
                return
        except requests.RequestException:
            time.sleep(.25)
    raise RuntimeError('site failed readiness: ' + host)


def start_compiler(src, scratch):
    # Dedicated filesystem; no checkout, assets, sockets or host environment inside.
    root = scratch / 'tex-root'
    shutil.copytree(src / 'tex-root', root, symlinks=True)
    verify_compiler(root)
    # Node opens /dev/null for ignored stdio in the compiler's health probe.
    # Only bind that device, never the host's /dev tree, in the probe mount namespace.
    (root / 'dev').mkdir()
    (root / 'dev').chmod(0o755)
    (root / 'dev/null').touch()
    subprocess.run(['mount', '-n', '--bind', '/dev/null', str(root / 'dev/null')], check=True)
    work = root / 'home/compiler'
    work.chmod(0o700)
    os.chown(work, 12001, 12001)
    # Use a separate interpreter rather than preexec_fn in the multithreaded probe.
    setup = '''import os, resource
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
os.chroot('.')
os.chdir('/home/compiler')
os.setgroups([])
os.setgid(12001)
os.setuid(12001)
os.execve('/bin/node', ['node', '/server.mjs'], dict(PATH='/bin:/tex/bin/x86_64-linux',
    HOME='/home/compiler', TMPDIR='/home/compiler', PORT='3001', TEXMFROOT='/tex'))
'''
    return subprocess.Popen([sys.executable, '-I', '-S', '-c', setup], cwd=root,
                            stdin=subprocess.DEVNULL, env={'PYTHONDONTWRITEBYTECODE': '1'})


def check_compiler(process):
    # Compile an independent fixture, never the seeded project or a solution.
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline and process.poll() is None:
        try:
            if requests.get(COMPILER_URL + '/health', timeout=3).json().get('ok') is True:
                break
        except requests.RequestException:
            pass
        time.sleep(.25)
    else:
        raise RuntimeError('Overleaf compiler not ready')
    source = (r'\documentclass{article}\usepackage{times,amsmath,booktabs,graphicx,tcolorbox}'
              r'\begin{document}Compiler probe: $1+1=2$.\end{document}')
    reply = requests.post(COMPILER_URL + '/compile', timeout=100, json={
        'main_file': 'probe.tex', 'files': [{'path': 'probe.tex', 'content': source}]})
    reply.raise_for_status()
    data = reply.json()
    if (data.get('success') is not True or data.get('engine') != 'pdfLaTeX'
            or not base64.b64decode(data.get('pdf_base64', ''), validate=True).startswith(b'%PDF-')):
        raise RuntimeError('Overleaf compiler failed fixture: ' + str(data.get('log', ''))[-450:])


@contextmanager
def isolated_sites(base: Path, task: str, scratch: Path, *, vm_stack=None):
    check_isolation()
    names = SITES[task]
    sites = routes(names)
    hosts = scratch / 'hosts'
    hosts.write_text('127.0.0.1 localhost ' + ' '.join(sites) + '\n::1 localhost\n')
    subprocess.run(['mount', '-n', '--bind', str(hosts), '/etc/hosts'], check=True)
    children = []
    services = ExitStack()
    settings = {}
    vm_docker = None
    try:
        for name, port in sites.values():
            if name in hosted.SITES:
                if vm_stack is not None:
                    # Start only after the loopback preflight. The caller keeps this daemon
                    # alive long enough to check for leftovers after service teardown.
                    vm_docker = vm_stack.enter_context(hosted.daemon(scratch, vm_bridge=True))
                settings = services.enter_context(hosted.service(base, name, port, scratch, vm_docker=vm_docker))
                continue
            if name == 'interfacinglinux':
                continue  # Static files only, served by the per-probe router.
            src = site_root(base, name)
            work = scratch / name
            if name in NEXT_SITES:
                shutil.copytree(src / '.next/standalone', work, symlinks=True)
                cmd = ['node', 'server.js']
            else:
                shutil.copytree(src / 'backend/app', work / 'app')
                if name == 'eventix':
                    shutil.copytree(src / 'data', work / 'data')
                cmd = [str(backend_python(base, name)), '-m', 'uvicorn', 'app.main:app',
                       '--host', '127.0.0.1', '--port', str(port), '--no-access-log']
            env = dict(os.environ, PORT=str(port), HOSTNAME='127.0.0.1', NODE_ENV='production', ENV='production',
                       API_PREFIX='/api', NEXT_TELEMETRY_DISABLED='1', FILES_DIR=str(work / 'files'))
            if name == 'overleaf-collab':
                children.append(start_compiler(src, scratch))
                check_compiler(children[-1])
                # This namespace serves only HTTP on its own *.ow21.test loopback.
                env['COOKIE_SECURE'] = 'false'
                env['TEX_COMPILER_URL'] = COMPILER_URL
                env['STATE_DIR'] = str(work / 'state')
            if name == 'eventix':
                env['DATA_DIR'] = str(work / 'data')
            children.append(subprocess.Popen(cmd, cwd=work, env=env, stdin=subprocess.DEVNULL))
        children.append(subprocess.Popen([sys.executable, str(Path(__file__).resolve()), str(base), task],
                                         cwd=scratch, stdin=subprocess.DEVNULL))
        for host in sites:
            check_site(host, children)
        os.environ.update(settings)
        yield vm_docker
    finally:
        for key in settings:
            os.environ.pop(key, None)
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        services.close()


def attach_guest(runtime, names, *, site_ip='10.0.2.2'):
    """Set up private DNS in the disposable guest before upstream setup, also on reset."""
    from ipaddress import IPv4Address
    address = IPv4Address(site_ip)
    if not address.is_private or address.is_loopback or address.is_link_local or address.is_reserved or address.is_unspecified:
        raise ValueError('expected a private guest site address')
    hosts = ' '.join(routes(names))

    class WithSites(runtime.env_class):
        def _start_emulator(self):
            super()._start_emulator()
            self.setup_controller.execute(['bash', '-c',
                # No upstream DNS exists in the isolated network. Sending DNS retries
                # through slirp can exhaust QEMU's sockets and stall /screenshot.
                # Only the disposable guest is changed; the test sites use /etc/hosts.
                "echo '{CLIENT_PASSWORD}' | sudo -S sh -ec 'echo " + str(address) + " " + hosts + " >> /etc/hosts; "
                "echo nameserver 127.0.0.1 > /etc/resolv.conf.ow21; "
                "echo options attempts:1 timeout:1 >> /etc/resolv.conf.ow21; "
                "mv -Tf /etc/resolv.conf.ow21 /etc/resolv.conf'"],
                check=True, quiet=True, timeout=15)
            state_hosts = [host for host, (site, _) in routes(names).items() if site not in hosted.SITES | {'interfacinglinux'}]
            for host, (site, _) in routes(names).items():
                if site in hosted.SITES:
                    path = '/users/sign_in' if site == 'gitlab' else '/login'
                    self.setup_controller.execute(['curl', '--noproxy', '*', '-fsS', '--max-time', '15',
                        '-o', '/dev/null', 'http://' + host + path], check=True, timeout=20)
            self.setup_controller.execute(['python3', '-c',
                'import requests,sys; [requests.get("http://" + h + "/api/state", timeout=5).raise_for_status() '
                'for h in sys.argv[1:]]', *state_hosts], check=True, timeout=30)
            if 'interfacinglinux' in names:
                # Only check the article and response headers, never download the task's inputs for the user.
                self.setup_controller.execute(['python3', '-c',
                    'import requests,sys; base,article,zip_path=sys.argv[1:]; '
                    'page=requests.get(base+article,timeout=8); page.raise_for_status(); '
                    'assert zip_path in page.text; r=requests.head(base+zip_path,timeout=8); '
                    'assert r.status_code==200 and int(r.headers["Content-Length"])>0 '
                    'and r.headers.get("Content-Disposition")=="attachment"',
                    'http://interfacinglinux.' + SUFFIX, ARTICLE, DOWNLOAD], check=True, timeout=30)

    runtime.env_class = WithSites


def missing_source(src, images):
    """Classify a broken DOM image locally, never persist its URL or query."""
    if not src:
        return 'empty'
    if src.startswith(IMAGE_ROUTE):
        return 'mirror'
    if not src.startswith(('http://', 'https://')):
        return 'local_or_inline'
    try:
        host = urlsplit(src).hostname
    except ValueError:
        return 'other'
    if src in images:
        return 'indexed'
    if host in ('picsum.photos', 'img.youtube.com', 'images.unsplash.com'):
        if image_asset(src, images, source_host=host):
            return 'indexed'
        return {'picsum.photos': 'picsum', 'img.youtube.com': 'youtube', 'images.unsplash.com': 'unsplash'}[host]
    if host == 'randomuser.me':
        return 'randomuser'
    if host in ('images.eventhub.invalid', 'cdn.eventhub.fake'):
        return 'invalid_domain'
    return 'other'


def inspect_images(page, images, *, site=None):
    # Take a single DOM snapshot so late image loads cannot invalidate the totals.
    info = page.evaluate('''site => {
        const role = i => {
            if (site === 'teamchat') {
                if (i.matches('.rail-workspace img')) return 'workspace_icon';
                if (i.matches('.rail-user-avatar img, .message-avatar, .member-avatar, .dm-avatar, .dm-user-avatar'))
                    return 'avatar';
            }
            if (site === 'mailhub' && i.matches('header img[alt="Profile"]')) return 'avatar';
            if (site === 'calendar' && i.matches('header img[alt="User"]')) return 'avatar';
            if (site === 'event-booking') {
                if (i.matches('.event-image img')) return 'event_card';
                if (i.matches('.hero-img')) return 'event_banner';
            }
            if (site === 'travelhubpro') {
                const link = i.closest('a[href^="/search?destination="], a[href^="/search?type="]');
                const label = link?.querySelector('h3');
                if (label && i.alt.trim() && label.innerText.trim() === i.alt.trim() &&
                    label.getClientRects().length && label.checkVisibility({checkOpacity:true, checkVisibilityCSS:true}))
                    return 'labeled_search_card';
            }
            return 'unknown';
        };
        const all = [...document.images];
        const broken = all.filter(i => !i.naturalWidth);
        const local = i => i.src.startsWith(location.origin + '/');
        return {ready: document.readyState, text: document.body?.innerText.trim().length || 0,
            chromeError: !!document.querySelector('#main-frame-error'),
            localImages: all.filter(i => i.naturalWidth && i.src.startsWith(location.origin + '/_ow21_images/')).length,
            missingImages: broken.length,
            missingRemoteImages: broken.filter(i => /^https?:/.test(i.src) && !local(i)).length,
            missingRoles: broken.reduce((counts, i) => {
                const kind = role(i);
                counts[kind] = (counts[kind] || 0) + 1;
                return counts;
            }, {}),
            sources: broken.map(i => !i.getAttribute('src')?.trim() ? '' :
                local(i) ? i.src.slice(location.origin.length) : /^https?:/.test(i.src) ? i.src : 'inline')};
    }''', site)
    counts = {}
    for src in info.pop('sources'):
        kind = missing_source(src, images)
        counts[kind] = counts.get(kind, 0) + 1
    info['missingSources'] = counts
    return info


def inspect_tabs(env, names, *, task=None, images=None):
    """Return aggregate render checks only. Never pass page content to a model."""
    from playwright.sync_api import sync_playwright

    expected = routes(names)
    pages = {}
    guide = 'file:///home/user/Desktop/tutorial_website/website.html'
    # 050 only opens the two players. The static article is a later user action.
    required = set(names) - {'interfacinglinux'}
    if task == '082':
        required.add('awsconsole')
    players = set()
    if 'visaapplication' in names:
        required.add('guide')
    with sync_playwright() as driver:
        browser = driver.chromium.connect_over_cdp(f'http://{env.vm_ip}:{env.chromium_port}', timeout=15000)
        for page in browser.contexts[0].pages:
            url = urlsplit(page.url)
            host = url.hostname
            guest_aws = task == '082' and url.scheme == 'http' and url.netloc == 'localhost:3000'
            if guest_aws or host in expected or ('guide' in required and page.url == guide):
                site = 'awsconsole' if guest_aws else (expected[host][0] if host in expected else 'guide')
                previous = pages.get(site)
                pages[site] = inspect_images(page, images or {}, site=site)
                if site == 'studio.streamview':
                    # Count the upstream hidden error fallback separately; it still
                    # contributes to missingImages and must not clear review.
                    pages[site]['hiddenBrokenLogo'] = page.evaluate('''() => [...document.images].some(i =>
                        i.src === location.origin + '/youtube_studio_logo.png' && i.complete &&
                        !i.naturalWidth && getComputedStyle(i).display === 'none')''')
                if site == 'streamview' and os.getenv('OW21_STREAMS') == '1':
                    # Read only the display response in the existing browser session.
                    # A range request checks that the actual guest can seek each file.
                    tutorial = None
                    if task == '015':
                        tutorial = STREAM_ROUTE + hashlib.sha256((IMAGE_PREFIX + TASK_STREAMS[task][0]).encode()).hexdigest() + '.mp4'
                    samples = stream_samples(Path(os.environ['OSWORLD_FILE_BASE_URL']), task)
                    counts = page.evaluate('''async ([tutorial, samples]) => {
                        const response = await fetch('/api/streamview/bootstrap');
                        const videos = (await response.json()).data.videos;
                        const paths = new Set(videos.map(v => v.videoUrl).filter(url => url?.startsWith('/_ow21_stream/')));
                        let readable = 0;
                        for (const path of paths) {
                            const sample = samples[path];
                            if (!sample) continue;
                            let matches = 0;
                            for (const [start, expected] of [[0, sample.first], [sample.size - 16, sample.last]]) {
                                const range = `${start}-${start + 15}`;
                                const r = await fetch(path, {headers: {Range: `bytes=${range}`},
                                    cache: 'no-store', redirect: 'error', signal: AbortSignal.timeout(15000)});
                                if (r.status !== 206 || r.headers.get('Content-Range') !== `bytes ${range}/${sample.size}`) {
                                    await r.body?.cancel();
                                    continue;
                                }
                                const bytes = new Uint8Array(await r.arrayBuffer());
                                if (bytes.length === 16 && bytes.every((value, i) => value === expected[i])) matches++;
                            }
                            if (matches === 2) readable++;
                        }
                        const result = {localVideos: paths.size, seekableVideos: readable, verifiedRanges: readable * 2};
                        if (tutorial && location.pathname === '/') {
                            const targets = videos.filter(v => v.videoUrl === tutorial);
                            const [target] = targets;
                            // HomePage uses clickable cards, not anchors. Compare within the
                            // browser; return no titles, thumbnail paths or coordinates.
                            result.tutorialCard = 'ambiguous';
                            if (targets.length === 1 && target.title && target.thumbnail &&
                                videos.filter(v => v.title === target.title && v.thumbnail === target.thumbnail).length === 1) {
                                const matches = [...document.querySelectorAll('.home-page .video-card')].filter(card =>
                                    card.querySelector('.video-title')?.textContent === target.title &&
                                    card.querySelector('img.video-thumbnail')?.getAttribute('src') === target.thumbnail);
                                if (!matches.length) result.tutorialCard = 'absent';
                                if (matches.length === 1) {
                                    const img = matches[0].querySelector('img.video-thumbnail');
                                    const box = img.getBoundingClientRect();
                                    const x = box.left + box.width / 2, y = box.top + box.height / 2;
                                    const visible = document.visibilityState === 'visible' && img.naturalWidth > 0 &&
                                        box.width > 0 && box.height > 0 && img.checkVisibility({checkOpacity: true,
                                            checkVisibilityCSS: true}) && document.elementFromPoint(x, y) === img;
                                    result.tutorialCard = visible ? 'visible' : 'not_verified_visible';
                                }
                            }
                        }
                        return result;
                    }''', [tutorial, samples])
                    expected_count = len(TASK_STREAMS[task])
                    if counts['localVideos'] != expected_count or counts['seekableVideos'] != expected_count:
                        raise RuntimeError('incomplete local StreamView media')
                    if task in ('015', '050', '056'):
                        # Check distinct tutorial sources without playing, seeking or opening tabs.
                        wanted = TASK_STREAMS[task][:2 if task == '050' else 1]
                        routes_wanted = [STREAM_ROUTE + hashlib.sha256((IMAGE_PREFIX + name).encode()).hexdigest()
                                         + '.mp4' for name in wanted]
                        current = page.evaluate('''routes => routes.find(route =>
                            [...document.querySelectorAll('video')].some(v => v.currentSrc === location.origin + route &&
                                !v.error && v.readyState >= 1 && v.videoWidth > 0 && v.duration > 0)) || null''', routes_wanted)
                        if current:
                            players.add(current)
                        counts.update(playerReady=len(players) == len(wanted), readyPlayers=len(players))
                        if task == '015':
                            counts['playerRoute'] = 'home' if url.path == '/' else (
                                'watch' if url.path.startswith('/watch/') else 'other')
                    pages[site].update(counts)
                if previous:
                    current_page = pages[site]
                    for field in ('localImages', 'missingImages', 'missingRemoteImages'):
                        current_page[field] += previous[field]
                    for field in ('missingSources', 'missingRoles'):
                        counts = current_page[field]
                        for kind, count in previous[field].items():
                            counts[kind] = counts.get(kind, 0) + count
                    current_page['chromeError'] |= previous['chromeError']
                    current_page['text'] = min(current_page['text'], previous['text'])
                    if previous['ready'] != 'complete':
                        current_page['ready'] = previous['ready']
    if set(pages) != required or any(p['chromeError'] or not p['text'] for p in pages.values()):
        raise RuntimeError('missing or empty website tab')
    return {'pages': pages}


if __name__ == '__main__':
    if os.getpid() == 1 or not os.environ.get('PROBE_PARENT_net') or os.readlink('/proc/self/ns/net') == os.environ['PROBE_PARENT_net']:
        raise SystemExit('only run via isolated batch probe')
    asyncio.run(router(Path(sys.argv[1]), routes(SITES[sys.argv[2]])))
