"""Local website diagnostic contracts. No private data, external network or VM required."""
import hashlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import osworld_v21_sites as sites


def test_collab_rejects_modified_compiler_and_incomplete_pdf(tmp_path, monkeypatch):
    (tmp_path / 'server.mjs').write_text('unexpected')
    with pytest.raises(ValueError, match='compiler build'):
        sites.verify_compiler(tmp_path)
    process = Mock()
    process.poll.return_value = None
    get, post = Mock(), Mock()
    get.return_value.json.return_value = {'ok': True}
    monkeypatch.setattr(sites.requests, 'get', get)
    monkeypatch.setattr(sites.requests, 'post', post)
    reply = {'success': True, 'engine': 'pdfLaTeX', 'pdf_base64': 'eA=='}
    post.return_value.json.return_value = reply
    with pytest.raises(RuntimeError, match='failed fixture'):
        sites.check_compiler(process)
    reply['pdf_base64'] = 'JVBERi0xLjc='
    sites.check_compiler(process)
    assert post.call_args.kwargs['json']['main_file'] == 'probe.tex'
    assert post.call_args.args[0] == 'http://127.0.0.1:3001/compile'


def test_eventix_has_independent_backend_and_data(tmp_path, monkeypatch):
    site = tmp_path / 'eventix'
    python = sites.backend_python(tmp_path, 'eventix')
    assert python == site / 'backend/.venv/bin/python'
    assert sites.backend_python(tmp_path, 'vaultbank') == sites.backend_python(tmp_path, 'mailhub')
    for f in [python, site / 'backend/app/main.py', site / 'backend/uv.lock',
              site / 'frontend/dist/index.html', site / 'frontend/package-lock.json']:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b'test')
    with pytest.raises(ValueError, match='backend lock'):
        sites.verify_builds(tmp_path, ['eventix'])
    monkeypatch.setattr(sites, 'EVENTIX_LOCK', hashlib.sha256(b'test').hexdigest())
    with pytest.raises(ValueError, match='missing web build input'):
        sites.verify_builds(tmp_path, ['eventix'])
    (site / 'data').mkdir()
    for name in sites.EVENTIX_DATA:
        (site / 'data' / name).write_text('{}')
    assert site / 'data/concerts.json' in sites.verify_builds(tmp_path, ['eventix'])


def test_claim_static_site_requires_its_own_lock_and_assets(tmp_path, monkeypatch):
    name = 'insurance-claim'
    root = tmp_path / name
    python = sites.backend_python(tmp_path, name)
    assert python == root / 'backend/.venv/bin/python'
    assert sites.frontend_root(tmp_path, name) == root / 'frontend'
    for path in [python, root / 'backend/app/main.py', root / 'backend/uv.lock', root / 'frontend/index.html',
                 root / 'frontend/js/app.js', root / 'frontend/success.html', root / 'frontend/sw.js']:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'test')
    monkeypatch.setattr(sites, 'CLAIM_LOCK', hashlib.sha256(b'test').hexdigest())
    assert root / 'frontend/js/app.js' in sites.verify_builds(tmp_path, [name])
    (root / 'frontend/js/app.js').unlink()
    with pytest.raises(ValueError, match='missing web build input'):
        sites.verify_builds(tmp_path, [name])


def test_guest_dns_only_changes_temporary_guest_before_check():
    class Env:
        def _start_emulator(self):
            self.setup_controller = Mock()

    runtime = SimpleNamespace(env_class=Env)
    sites.attach_guest(runtime, ('mailhub', 'teamchat'))
    env = runtime.env_class()
    env._start_emulator()
    setup, check = env.setup_controller.execute.call_args_list
    command = setup.args[0][-1]
    assert 'nameserver 127.0.0.1' in command and '10.0.2.2 mailhub.ow21.test teamchat.ow21.test' in command
    assert setup.kwargs['check'] and setup.kwargs['quiet']
    assert check.args[0][-2:] == ['mailhub.ow21.test', 'teamchat.ow21.test']


def test_missing_source_counts_hide_urls_and_require_exact_index_keys(tmp_path):
    src = 'https://picsum.photos/25?random=123'
    prefix = sites.IMAGE_PREFIX + 'shared/external_images/picsum.photos/'
    key = prefix + hashlib.sha256(src.encode()).hexdigest()[:20] + '.jpg'
    page = Mock()
    page.evaluate.return_value = {'missingImages': 9, 'missingRoles': {'unknown': 9}, 'sources': [
        src, src + '0', key, '', '/_ow21_images/broken', 'https://randomuser.me/private',
        'https://images.eventhub.invalid/banner', '/icon.png', 'https://other.test/?private']}
    info = sites.inspect_images(page, {key: tmp_path / 'official.jpg'})
    assert info == {'missingImages': 9, 'missingRoles': {'unknown': 9}, 'missingSources': {
        'indexed': 2, 'picsum': 1, 'empty': 1, 'mirror': 1, 'randomuser': 1,
        'invalid_domain': 1, 'local_or_inline': 1, 'other': 1}}


def test_streamview_limits_media_to_pinned_video_fields(tmp_path):
    spec = [3, hashlib.sha256(b'mp4').hexdigest()]
    index = {name: spec for name in sites.STREAM_FILES}
    for name in index:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b'mp4')
    videos = sites.verified_streams(tmp_path, index, '058')
    url = next(iter(videos))
    avatar = 'https://example.test/a.jpg'
    images = {avatar: tmp_path / 'a.jpg'}
    item = dict(videoUrl=url, watchUrl=url, channelAvatar=avatar, thumbnail=avatar, text=url)
    external = dict(videoUrl=url + '?modified', watchUrl=avatar, thumbnail=url)
    body = {'data': {'videos': [item, external], 'comments': [{'videoUrl': url}]}}
    served = {}
    sites.render_streams(body, videos, images, served)
    assert item['videoUrl'] == item['watchUrl'] and item['videoUrl'].startswith(sites.STREAM_ROUTE)
    assert item['thumbnail'] == item['channelAvatar'] and item['thumbnail'].startswith(sites.IMAGE_ROUTE)
    assert served == {item['videoUrl']: videos[url], item['thumbnail']: images[avatar]}
    assert item['text'] == url and body['data']['comments'] == [{'videoUrl': url}]
    assert external == dict(videoUrl=url + '?modified', watchUrl=avatar, thumbnail=url)
    videos[url].write_bytes(b'bad')
    with pytest.raises(ValueError, match='digest mismatch'):
        sites.verified_streams(tmp_path, index, '058')


def test_studio_uses_streamview_build_with_a_distinct_host(tmp_path):
    name = 'studio.streamview'
    assert sites.site_root(tmp_path, name) == sites.site_root(tmp_path, 'streamview')
    assert sites.backend_python(tmp_path, name) == sites.backend_python(tmp_path, 'streamview')
    assert set(sites.routes(sites.SITES['019'])) == {'studio.streamview.ow21.test'}


def test_studio_original_thumbnail_requires_exact_url_and_field(tmp_path):
    url = 'https://img.youtube.com/vi/example/default.jpg'
    digest = hashlib.sha256(url.encode()).hexdigest()[:20]
    key = sites.IMAGE_PREFIX + f'shared/external_images/img.youtube.com/{digest}.jpg'
    images = {key: tmp_path / 'thumb.jpg'}
    served = {}
    videos = [dict(thumbnail=url, avatar=url, watchUrl=url), dict(thumbnail=url + '?other')]
    sites.render_images({'data': {'videos': videos}}, images, served, site='studio.streamview')
    assert served == {videos[0]['thumbnail']: images[key]}
    assert videos[0]['avatar'] == videos[0]['watchUrl'] == url
    assert videos[1]['thumbnail'] == url + '?other'
    assert sites.image_asset(url, images) is None


def test_site_specific_images_stay_on_their_display_paths(tmp_path):
    url = sites.IMAGE_PREFIX + 'shared/external_images/picsum.photos/' + '1' * 20 + '.jpg'
    images = {url: tmp_path / 'official.jpg'}
    served = {}
    user = dict(banner=url, image=url)
    post = dict(image=url, text=url, attachment=dict(image=url))
    reply = dict(userAvatar=url)
    comment = dict(userAvatar=url, replies=[reply], image=url)
    video = dict(thumbnail=url, videoUrl=url)
    body = dict(linkedin=dict(currentUser=user, posts=[post, dict(image=url + '?other')]),
                data=dict(videos=[video], comments={'a': [comment]}))
    sites.render_images(body, images, served, site='mailhub')
    assert not served
    sites.render_images(body, images, served, site='careerlink')
    route = user['banner']
    assert route.startswith(sites.IMAGE_ROUTE) and served[route] == images[url]
    assert post == dict(image=route, text=url, attachment=dict(image=url))
    assert body['linkedin']['posts'][1]['image'] == url + '?other'
    assert video['thumbnail'] == comment['userAvatar'] == user['image'] == url
    assert sites.IMAGE_VIEWS['studio.streamview'] == sites.STREAM_VIEW
    sites.render_images(body, images, served, site='studio.streamview')
    assert video['thumbnail'] == comment['userAvatar'] == reply['userAvatar'] == route
    assert video['videoUrl'] == comment['image'] == url


def test_article_routes_only_serve_public_files_and_one_download(tmp_path):
    assets = tmp_path / 'assets'
    public = tmp_path / 'interfacinglinux/public'
    assert sites.article_file(tmp_path, assets, sites.ARTICLE) == public / 'index.html'
    assert sites.article_file(tmp_path, assets, '/assets/logo.svg') == public / 'assets/logo.svg'
    assert sites.article_file(tmp_path, assets, sites.DOWNLOAD) == assets / 'task_050' / sites.Path(sites.DOWNLOAD).name
    for route in ('/api/state', '/downloads/other.zip', '/assets/../logo.svg', '/task_050/reaper.RPP'):
        assert sites.article_file(tmp_path, assets, route) is None


def test_projection_only_mirrors_bootstrap_and_automatic_history_response():
    check = sites.stream_projection
    assert check('streamview', 'GET', sites.STREAM_VIEW)
    assert check('streamview', 'POST', '/api/streamview/history')
    for path in ('/api/state', '/api/streamview/videos', '/api/streamview/comments'):
        assert not check('streamview', 'POST', path)
    assert not check('streamview', 'DELETE', '/api/streamview/history')
    assert not check('studio.streamview', 'POST', '/api/streamview/history')


def test_range_samples_use_task_specific_verified_boundaries(tmp_path):
    path = tmp_path / 'shared/labplot.mp4'
    path.parent.mkdir()
    path.write_bytes(bytes(range(100)))
    samples = sites.stream_samples(tmp_path, '015')
    key = hashlib.sha256((sites.IMAGE_PREFIX + 'shared/labplot.mp4').encode()).hexdigest()
    assert samples == {sites.STREAM_ROUTE + key + '.mp4': {
        'size': 100, 'first': list(range(16)), 'last': list(range(84, 100))}}
    path.write_bytes(b'short')
    with pytest.raises(ValueError, match='incomplete video'):
        sites.stream_samples(tmp_path, '015')


def test_tutorial_only_serves_the_shared_reference(tmp_path):
    name = 'shared/labplot.mp4'
    duplicate = 'task_015/labplot.mp4'
    spec = [3, hashlib.sha256(b'mp4').hexdigest()]
    for relative in (name, duplicate):
        path = tmp_path / relative
        path.parent.mkdir()
        path.write_bytes(b'mp4')
    index = {name: spec, duplicate: spec}
    assert sites.verified_streams(tmp_path, index, '015') == {sites.IMAGE_PREFIX + name: tmp_path / name}
    (tmp_path / name).unlink()
    with pytest.raises(ValueError, match='missing or incomplete'):
        sites.verified_streams(tmp_path, index, '015')


def test_picsum_mapping_requires_exact_host_hash_and_unique_verified_asset(tmp_path):
    source = 'https://picsum.photos/seed/unit/80?size=1'
    name = hashlib.sha256(source.encode()).hexdigest()[:20]
    prefix = sites.IMAGE_PREFIX + 'shared/external_images/picsum.photos/' + name
    approved = {prefix + '.jpg': tmp_path / 'original.jpg'}
    body = {'avatar': source, 'url': source, 'icon': source + '0'}
    served = {}
    sites.render_images(body, approved, served)
    assert served[body['avatar']] == tmp_path / 'original.jpg'
    assert body['url'] == source and body['icon'] == source + '0'
    assert sites.image_asset(source, {prefix.replace('picsum.photos', 'other.org') + '.jpg': tmp_path}) is None
    assert sites.image_asset(source, {**approved, prefix + '.png': tmp_path}) is None


def test_only_verified_shared_images_and_exact_view_urls(tmp_path):
    path = 'shared/external_images/photos.example/0123456789abcdef1234.jpg'
    other = 'task_018/image.jpg'
    image = tmp_path / path
    image.parent.mkdir(parents=True)
    image.write_bytes(b'jpg')
    spec = [3, hashlib.sha256(b'jpg').hexdigest()]
    index = {path: spec, other: spec, 'shared/external_images/photos.example/0123456789abcdef1234.pdf': spec}
    approved = sites.verified_images(tmp_path, index)
    url = sites.IMAGE_PREFIX + path
    assert approved == {url: image}
    served = {}
    body = {'user': {'avatar': url}, 'items': [{'icon': url}, {'imageUrl': url}],
            'attachment': {'url': url}, 'other': {'avatar': url + '?different'}, 'text': url}
    sites.render_images(body, approved, served)
    route = body['user']['avatar']
    assert route.startswith(sites.IMAGE_ROUTE) and served == {route: image}
    assert body['items'] == [{'icon': route}, {'imageUrl': route}]
    assert body['attachment'] == {'url': url} and body['text'] == url
    assert body['other']['avatar'] == url + '?different'
    assert '/api/state' not in sites.IMAGE_VIEWS.values()
    image.write_bytes(b'bad')
    with pytest.raises(ValueError, match='digest mismatch'):
        sites.verified_images(tmp_path, index)
