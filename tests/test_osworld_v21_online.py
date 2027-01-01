from unittest.mock import Mock

import pytest

from scripts import osworld_v21_libero as libero, osworld_v21_online as net


def test_https_gateway_only_fixed_destinations():
    assert net.endpoint('http://proxy.test:8910') == ('proxy.test', 8910)
    for value in ('http://u:p@proxy.test:8910', 'https://proxy.test:8910', 'http://proxy.test:8910/a'):
        with pytest.raises(ValueError):
            net.endpoint(value)
    assert net.destination(b'CONNECT github.com:443 HTTP/1.1') == 'github.com'
    for host in (b'127.0.0.1:443', b'github.com:80', b'github.com.invalid:443', b'github.com:443/other'):
        assert net.destination(b'CONNECT ' + host + b' HTTP/1.1') is None


def test_figma_static_is_exact_and_scoped_to_075():
    request = b'CONNECT static.figma.com:443 HTTP/1.1'
    assert net.destination(request, task='075') == 'static.figma.com'
    assert net.destination(request) is None
    assert net.destination(request, task='011') is None
    assert net.destination(b'CONNECT www.figma.com:443 HTTP/1.1', task='075') == 'www.figma.com'
    for host in (b'static.figma.com:80', b'static.figma.com.invalid:443', b'other.figma.com:443'):
        assert net.destination(b'CONNECT ' + host + b' HTTP/1.1', task='075') is None


@pytest.mark.parametrize('status', ['challenge', 'loading', 'browser_error', 'access_error', 'short_text', 'ready'])
def test_public_tabs_keep_boolean_verdict_and_no_page_content(monkeypatch, status):
    from contextlib import nullcontext
    import sys
    from types import SimpleNamespace

    driver = Mock()
    page = Mock(url='https://www.figma.com/design/private')
    page.evaluate.return_value = status
    browser = driver.chromium.connect_over_cdp.return_value
    browser.contexts = [Mock(pages=[Mock(url='http://www.figma.com/'), page])]
    monkeypatch.setitem(sys.modules, 'playwright.sync_api', SimpleNamespace(sync_playwright=lambda: nullcontext(driver)))
    details = {}
    assert net.inspect_public_tabs(Mock(), '075', details=details) == {'www.figma.com': status == 'ready'}
    assert details == {'www.figma.com': status}
    assert net.inspect_public_tabs(Mock(), '011') == {'investmentpolicy.unctad.org': False}
    page.evaluate.assert_called_once()


@pytest.mark.parametrize('task,urls,status,canvas,notice,error', [
    ('009', ['https://taoyds.github.io/'], 'ready', False, False, None),
    ('011', ['https://investmentpolicy.unctad.org/'], 'challenge', False, False, 'challenge'),
    ('011', ['https://investmentpolicy.unctad.org/'], 'ready', False, True, 'access_error'),
    ('075', ['https://www.figma.com/design/private'], 'short_text', True, False, 'short_text'),
    ('075', ['https://www.figma.com/design/private'], 'ready', False, False, 'canvas'),
    ('075', ['https://www.figma.com/design/private'], 'ready', True, False, None),
    ('074', ['https://osworld-v1.xlang.ai/'], 'ready', False, False, 'target_missing'),
    ('074', ['https://osworld-v1.xlang.ai/', 'https://toolathlon.xyz/introduction'], 'ready', False, False, None),
    ('017', ['https://www.google.com/'], 'ready', False, False, 'target_missing'),
])
def test_worker_requires_all_preopened_targets(monkeypatch, task, urls, status, canvas, notice, error):
    from contextlib import nullcontext
    import sys
    from types import SimpleNamespace
    from alvarezgui.node_agent.osworld_v2_pages import require_public_tabs
    from alvarezgui.node_agent.runtime import RuntimeOperationError

    driver = Mock()
    pages = [Mock(url=url) for url in urls]
    for page in pages:
        page.evaluate.side_effect = [status, dict(canvas=canvas, frame=False, accessNotice=notice)]
    driver.chromium.connect_over_cdp.return_value.contexts = [Mock(pages=pages)]
    monkeypatch.setitem(sys.modules, 'playwright.sync_api', SimpleNamespace(sync_playwright=lambda: nullcontext(driver)))
    with pytest.raises(RuntimeOperationError, match=error) if error else nullcontext():
        require_public_tabs(Mock(), task)
    for page in pages:
        page.goto.assert_not_called()
        page.reload.assert_not_called()


def test_public_inspection_exception_redacted_and_other_tasks_skipped(monkeypatch):
    from alvarezgui.node_agent import osworld_v2_pages as pages
    from alvarezgui.node_agent.runtime import RuntimeOperationError
    inspect = Mock(side_effect=RuntimeError('private page details'))
    monkeypatch.setattr(pages, 'inspect_public_tabs', inspect)
    pages.require_public_tabs(Mock(), '006')
    inspect.assert_not_called()
    with pytest.raises(RuntimeOperationError, match='inspection failed') as exc:
        pages.require_public_tabs(Mock(), '009')
    assert 'private' not in str(exc.value)


def test_browser_proxy_preserves_launch_and_excludes_mock_sites(tmp_path):
    controller = Mock()
    adapter = net.OnlineSetup(controller, '009', tmp_path)
    chrome = ['google-chrome', '--remote-debugging-port=1337']
    adapter.launch(chrome)
    command = controller.launch.call_args.args[0]
    assert command[:2] == chrome and len(chrome) == 2
    assert f'--proxy-server={net.GUEST_PROXY}' in command
    assert 'localhost' in command[-1] and '*.ow21.test' in command[-1]
    adapter.launch(['socat', 'a', 'b'])
    controller.launch.assert_called_with(['socat', 'a', 'b'])


def test_robox_fails_before_upload_on_corrupt_archive(tmp_path):
    (tmp_path / 'cache').mkdir()
    (tmp_path / 'cache/ROBOX.tar.gz').write_bytes(b'not the pinned archive')
    controller = Mock()
    adapter = net.OnlineSetup(controller, '023', tmp_path)
    with pytest.raises(RuntimeError, match='verification'):
        adapter.execute(['git', 'clone', 'https://github.com/ThisisXXZ/ROBOX.git'], quiet=True)
    controller.download.assert_not_called()
    controller.execute.assert_not_called()
    with pytest.raises(RuntimeError, match='incomplete'):
        adapter.verify()


def test_libero_requires_exact_order_and_imports(tmp_path, monkeypatch):
    controller = Mock()
    adapter = net.OnlineSetup(controller, '033', tmp_path)
    upload = Mock()
    monkeypatch.setattr(adapter, '_unpack', upload)
    clone = ['git', 'clone', 'https://github.com/ThisisXXZ/LIBERO.git']
    with pytest.raises(RuntimeError, match='unexpected'):
        adapter.execute(clone)
    adapter.execute(['bash', '-c', net.LIBERO_INSTALL])
    assert 'PIP_NO_INDEX=1' in controller.execute.call_args.args[0][2]
    with pytest.raises(RuntimeError, match='incomplete'):
        adapter.verify()
    adapter.execute(clone)
    adapter.verify()
    assert upload.call_count == 2
    assert 'import cv2' in controller.execute.call_args.args[0][2]
    assert controller.execute.call_args.kwargs['check']


def test_latex_setup_rejects_changed_install(tmp_path):
    controller = Mock()
    adapter = net.OnlineSetup(controller, '037', tmp_path)
    with pytest.raises(RuntimeError, match='unexpected'):
        adapter.execute('unzip something-else -d /home/user/Desktop/project', shell=True)
    controller.execute.assert_not_called()


def test_offline_libero_restores_original_on_failure(tmp_path):
    class Task(dict):
        _execute_checked = staticmethod(Mock())

        def setup(self, controller, use_proxy):
            self._execute_checked(controller, ['bash', '-c', 'unexpected'])

    task = Task(id='064')
    original = task._execute_checked
    with pytest.raises(RuntimeError, match='renderer'):
        libero.setup(task, Mock(client_password='unused'), tmp_path, False)
    assert task._execute_checked is original
    original.assert_not_called()
    with pytest.raises(RuntimeError, match='environment'):
        libero.setup(task, Mock(), tmp_path, True)
