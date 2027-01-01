"""Offline setup compatibility probes. No upstream or gated files required."""
import hashlib
import json
from unittest.mock import Mock

import pytest

from alvarezgui.node_agent import osworld_v2_compat as compat
from alvarezgui.node_agent.osworld_v2 import OsworldV21Runtime
from alvarezgui.node_agent.runtime import RuntimeOperationError


def test_compat_rejects_unrelated_or_mixed_task_sets(tmp_path):
    for images in (set(), {'osworld:v2_1/054'}, {'osworld:v2_1/029', 'osworld:v2_1/006'}):
        with pytest.raises(ValueError, match='unsupported offline setup'):
            OsworldV21Runtime(None, tmp_path, images, {}, setup_profile=compat.PROFILE)


def test_precheck_rejects_missing_and_corrupt_wheels(tmp_path, monkeypatch):
    name = 'guest.whl'
    monkeypatch.setattr(compat, 'WHEELS', {name: hashlib.sha256(b'valid').hexdigest()})
    for content in (None, b'corrupt'):
        if content:
            (tmp_path / name).write_bytes(content)
        with pytest.raises(RuntimeOperationError, match='invalid'):
            compat.verify_wheels(tmp_path)
    (tmp_path / name).write_bytes(b'valid')
    compat.verify_wheels(tmp_path)


def test_pdf_setup_installs_exact_local_wheels_and_probes_documents(tmp_path, monkeypatch):
    controller = Mock()
    name = 'guest.whl'
    (tmp_path / name).write_bytes(b'valid')
    monkeypatch.setattr(compat, 'WHEELS', {name: hashlib.sha256(b'valid').hexdigest()})
    setup = compat.OfflineSetup(controller, '022', tmp_path)
    cmd = ['pip3', 'install', '-q', 'fpdf2', 'Pillow']
    setup.execute(cmd)
    controller.download.assert_called_once()
    uploaded = controller.download.call_args.args[0][0]
    assert uploaded['url'] == str(tmp_path / name)
    install = next(c for c in controller.execute.call_args_list if c.args[0][0] == 'pip3')
    assert '--no-index' in install.args[0] and '--no-deps' in install.args[0]
    assert install.args[0][-1] == uploaded['path'] and install.kwargs['check']
    setup.verify()
    assert controller.execute.call_args.kwargs['check']
    with pytest.raises(RuntimeOperationError, match='unexpected'):
        setup.execute(cmd)


def test_websocket_only_installs_pinned_wheel(tmp_path, monkeypatch):
    wheel = 'test.whl'
    controller = Mock()
    setup = compat.OfflineSetup(controller, '089', tmp_path)
    cmd = ['install']
    monkeypatch.setitem(compat.COMMANDS, '089', hashlib.sha256(json.dumps(cmd).encode()).hexdigest())
    monkeypatch.setattr(compat, 'WEBSOCKET_WHEELS', {wheel: hashlib.sha256(b'valid').hexdigest()})
    with pytest.raises(RuntimeOperationError, match='invalid'):
        setup.execute(cmd)
    controller.download.assert_not_called()
    (tmp_path / wheel).write_bytes(b'valid')
    setup.execute(cmd)
    setup.verify()
    assert len(controller.download.call_args.args[0]) == 1
    assert 'websocket.__version__' in controller.execute.call_args.args[0][-1]
    assert '--no-index' in controller.execute.call_args_list[1].args[0]
    with pytest.raises(RuntimeOperationError, match='unexpected'):
        setup.execute(cmd)


def test_planner_requires_both_install_and_service_in_order(tmp_path, monkeypatch):
    controller = Mock()
    setup = compat.OfflineSetup(controller, '002', tmp_path)
    start = ['planner-start']
    monkeypatch.setattr(compat, 'PLANNER_START', hashlib.sha256(json.dumps(start).encode()).hexdigest())
    monkeypatch.setattr(setup, '_install_packages', Mock())
    monkeypatch.setattr(setup, '_stage_planner_web', Mock())
    with pytest.raises(RuntimeOperationError, match='startup'):
        setup.execute(start)
    setup.execute(['bash', '-c', 'pip install flask pandas openpyxl'])
    setup._install_packages.assert_called_once()
    with pytest.raises(RuntimeOperationError, match='not applied'):
        setup.verify()
    setup.execute(start)
    setup.verify()
    setup._stage_planner_web.assert_called_once()
    controller.launch.assert_called_once()
    with pytest.raises(RuntimeOperationError, match='startup'):
        setup.execute(start)


def test_planner_web_integrity_is_checked_before_upload(tmp_path, monkeypatch):
    web = tmp_path / 'planner-web'
    web.mkdir()
    monkeypatch.setattr(compat, 'PLANNER_WEB', {'https://example.org/lib.js': hashlib.sha256(b'good').hexdigest()})
    controller = Mock()
    setup = compat.OfflineSetup(controller, '002', tmp_path / 'guest-wheels')
    (web / 'lib.js').write_bytes(b'bad')
    with pytest.raises(RuntimeOperationError, match='planner resource'):
        setup._stage_planner_web()
    controller.download.assert_not_called()
    (web / 'lib.js').write_bytes(b'good')
    setup._stage_planner_web()
    assert controller.download.call_args.args[0][0]['path'].endswith('/static/ow21/js/lib.js')
    assert controller.execute.call_args.kwargs['check']


@pytest.mark.parametrize('task', ['105', '106'])
def test_slicer_preserves_launch_and_checks_archive(tmp_path, monkeypatch, task):
    cache = tmp_path / 'cache'
    cache.mkdir()
    archive = cache / compat.SLICER
    archive.write_bytes(b'wrong')
    with pytest.raises(RuntimeOperationError, match='Slicer archive'):
        compat.verify_inputs(tmp_path, task)
    monkeypatch.setattr(compat, 'SLICER_SHA512', hashlib.sha512(b'archive').hexdigest())
    archive.write_bytes(b'archive')
    compat.verify_inputs(tmp_path, task)
    cmd = ['bash', '-lc', 'launch']
    monkeypatch.setitem(compat.COMMANDS, task, hashlib.sha256(json.dumps(cmd, separators=(',', ':')).encode()).hexdigest())
    controller = Mock()
    setup = compat.OfflineSetup(controller, task, cache / 'guest-wheels')
    with pytest.raises(RuntimeOperationError, match='unexpected'):
        setup.execute(cmd, timeout=180)
    controller.download.assert_not_called()
    setup.execute(cmd, quiet=True, timeout=180)
    assert controller.download.call_args.args[0][0]['url'] == str(archive)
    assert 'sha512sum -c' in controller.execute.call_args_list[1].args[0][-1]
    controller.execute.assert_called_with(cmd, quiet=True, timeout=180, check=True)
    setup.verify()
    assert 'wmctrl' in controller.execute.call_args.args[0][-1]
    with pytest.raises(RuntimeOperationError, match='unexpected'):
        setup.execute(cmd, quiet=True, timeout=180)


@pytest.mark.parametrize('task', ['103', '104'])
def test_cad_requires_local_bundle_and_window(tmp_path, monkeypatch, task):
    cache = tmp_path / 'cache'
    cache.mkdir()
    archive = cache / compat.FREECAD
    archive.write_bytes(b'test')
    with pytest.raises(RuntimeOperationError, match='FreeCAD bundle'):
        compat.verify_inputs(tmp_path, task)
    monkeypatch.setattr(compat, 'FREECAD_SHA256', hashlib.sha256(b'test').hexdigest())
    compat.verify_inputs(tmp_path, task)
    controller = Mock()
    setup = compat.OfflineSetup(controller, task, cache / 'guest-wheels')
    cmd = 'install'
    monkeypatch.setitem(compat.COMMANDS, task, hashlib.sha256(json.dumps(cmd).encode()).hexdigest())
    with pytest.raises(RuntimeOperationError, match='unexpected'):
        setup.execute(cmd, shell=True)
    controller.download.assert_not_called()
    setup.execute(cmd, shell=True, timeout=600)
    assert controller.download.call_args.args[0][0]['url'] == str(archive)
    install = controller.execute.call_args.args[0][-1]
    assert install.index('sha256sum -c') < install.index('dpkg -i') and 'apt-get' not in install
    assert controller.execute.call_args.kwargs['check']
    setup.verify()
    assert 'wmctrl' in controller.execute.call_args.args[0][-1]
    with pytest.raises(RuntimeOperationError, match='unexpected'):
        setup.execute(cmd, shell=True, timeout=600)


@pytest.mark.parametrize('task', ['024', '047', '093', '094'])
def test_application_setup_checks_digest_arguments_and_prerequisites(tmp_path, monkeypatch, task):
    import sys
    from types import SimpleNamespace

    volume = Mock()
    monkeypatch.setitem(sys.modules, 'desktop_env.providers.volume', SimpleNamespace(expand_guest_volume=volume))
    files = compat.APP_FILES[task]
    with pytest.raises(RuntimeOperationError, match='missing offline application input'):
        compat.verify_inputs(tmp_path, task)
    cache = tmp_path / 'cache'
    for name in files:
        path = cache / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'fixture')
    with pytest.raises(RuntimeOperationError, match='invalid offline application input'):
        compat.verify_inputs(tmp_path, task)
    monkeypatch.setitem(compat.APP_FILES, task, dict.fromkeys(files, hashlib.sha256(b'fixture').hexdigest()))
    compat.verify_inputs(tmp_path, task)
    controller = Mock()
    setup = compat.OfflineSetup(controller, task, cache / 'guest-wheels')
    cmd = 'pinned-install'
    monkeypatch.setitem(compat.COMMANDS, task, hashlib.sha256(json.dumps(cmd).encode()).hexdigest())
    with pytest.raises(RuntimeOperationError, match='unexpected'):
        setup.execute(cmd)
    controller.download.assert_not_called()
    setup.execute(cmd, **compat.APP_ARGS[task])
    uploaded = controller.download.call_args.args[0]
    assert len({file['path'] for file in uploaded}) == len(files) - int(task == '093')
    command = controller.execute.call_args.args[0][-1]
    assert controller.execute.call_args.kwargs['check'] and 'sha256sum -c' in command
    if task == '093':
        volume.assert_called_once()
        assert all(not file['url'].endswith(compat.KDE_SNAP) for file in uploaded)
        assert '/sys/block/vda/ro' in command and '--dangerous' not in command
        assert command.index('snap ack') < command.index('snap install ./kf6') < command.index('snap install ./lxqt') < command.index('snap install ./openboard')
    elif task == '047':
        assert 'wine --version' in command and 'apt-get' not in command
        assert 'dpkg-deb -x' in command and 'wineboot' in command
    elif task == '024':
        assert 'node_modules/.bin/node' in command and 'npm install' not in command
    else:
        assert 'dpkg -i' in command and 'solvespace-cli' in command and 'mpv' in command
    setup.verify()
    with pytest.raises(RuntimeOperationError, match='unexpected'):
        setup.execute(cmd, **compat.APP_ARGS[task])


def test_darktable_requires_verified_media_remote_and_original_cli(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    volume = Mock()
    monkeypatch.setitem(sys.modules, 'desktop_env.providers.volume', SimpleNamespace(expand_guest_volume=volume))
    cache = tmp_path / 'cache'
    cache.mkdir()
    archive = cache / compat.DARKTABLE
    archive.write_bytes(b'fixture')
    with pytest.raises(RuntimeOperationError, match='Darktable bundle'):
        compat.verify_inputs(tmp_path, '061')
    monkeypatch.setattr(compat, 'DARKTABLE_SHA256', hashlib.sha256(b'fixture').hexdigest())
    compat.verify_inputs(tmp_path, '061')
    controller = Mock()
    setup = compat.OfflineSetup(controller, '061', cache / 'guest-wheels')
    remote, install = 'remote', 'install'
    monkeypatch.setattr(compat, 'DARKTABLE_REMOTE', hashlib.sha256(json.dumps(remote).encode()).hexdigest())
    monkeypatch.setitem(compat.COMMANDS, '061', hashlib.sha256(json.dumps(install).encode()).hexdigest())
    with pytest.raises(RuntimeOperationError, match='order'):
        setup.execute(install)
    setup.execute(remote)
    with pytest.raises(RuntimeOperationError, match='remote'):
        setup.execute(remote)
    setup.execute(install)
    volume.assert_called_once()
    controller.download.assert_not_called()
    cmd = controller.execute.call_args.args[0][-1]
    assert '/sys/block/vda/ro' in cmd and cmd.index('sha256sum /dev/vda') < cmd.index('mount -t squashfs')
    assert 'ro,nodev,nosuid' in cmd and 'umount' in cmd and 'trap cleanup EXIT' in cmd
    assert 'tar -xf' not in cmd and 'dd if=' not in cmd
    assert cmd.index('step=import') < cmd.index('step=install') < cmd.index('step=cli')
    assert '--gpg-verify --untrusted' in cmd and '--no-gpg-verify' not in cmd
    assert '--no-pull' in cmd and '--remote=flathub' in cmd
    assert all(commit in cmd for commit in compat.DARKTABLE_REFS.values())
    assert '--show-commit runtime/org.gnome.Platform/x86_64/51' in cmd
    assert '--show-commit runtime/org.freedesktop.Platform.GL.default/x86_64/26.08' in cmd
    assert 'flatpak run --command=darktable-cli org.darktable.Darktable --version' in cmd
    assert controller.execute.call_args.kwargs['check']
    setup.verify()
    assert 'test ! -e IMG_7318_edited.jpg' in controller.execute.call_args.args[0][-1]
    with pytest.raises(RuntimeOperationError, match='order'):
        setup.execute(install)


def test_kicad_reuses_only_pinned_installer(tmp_path, monkeypatch):
    folder = tmp_path / 'cache/osworld_v2_assets/task_108'
    folder.mkdir(parents=True)
    archive = folder / compat.KICAD
    archive.write_bytes(b'wrong')
    with pytest.raises(RuntimeOperationError, match='KiCad'):
        compat.verify_inputs(tmp_path, '107')
    monkeypatch.setattr(compat, 'KICAD_SHA256', hashlib.sha256(b'installer').hexdigest())
    archive.write_bytes(b'installer')
    compat.verify_inputs(tmp_path, '107')
    controller = Mock()
    setup = compat.OfflineSetup(controller, '107', tmp_path / 'cache/guest-wheels')
    cmd = 'test-install'
    monkeypatch.setitem(compat.COMMANDS, '107', hashlib.sha256(json.dumps(cmd).encode()).hexdigest())
    with pytest.raises(RuntimeOperationError, match='unexpected'):
        setup.execute(command=cmd)
    setup.execute(command=cmd, shell=True, timeout=2400)
    assert [f['url'] for f in controller.download.call_args.args[0]] == [str(archive)]
    assert 'sha256sum -c' in controller.execute.call_args.args[0][-1]
    assert controller.execute.call_args.kwargs['check']
    setup.verify()


def test_fetch_planner_web_pins_content_and_preserves_existing_cache(tmp_path, monkeypatch):
    from scripts.check_osworld_v2 import fetch_planner_web

    url = 'https://example.org/planner.js'
    monkeypatch.setattr(compat, 'PLANNER_WEB', {url: hashlib.sha256(b'valid').hexdigest()})
    response = Mock(status_code=200, content=b'bad')
    get = Mock(return_value=response)
    monkeypatch.setattr('requests.get', get)
    with pytest.raises(ValueError, match='unexpected planner'):
        fetch_planner_web(tmp_path)
    path = tmp_path / 'planner.js'
    assert not path.exists()
    response.content = b'valid'
    fetch_planner_web(tmp_path)
    get.assert_called_with(url, timeout=60, allow_redirects=False)
    get.reset_mock()
    fetch_planner_web(tmp_path)
    get.assert_not_called()
    path.write_bytes(b'corrupt')
    with pytest.raises(RuntimeOperationError, match='invalid planner resource'):
        fetch_planner_web(tmp_path)
    assert path.read_bytes() == b'corrupt'


def test_server_setup_only_replaces_one_pinned_call(tmp_path, monkeypatch):
    controller = Mock()
    setup = compat.OfflineSetup(controller, '029', tmp_path)
    cmd = ['start-local-service']
    monkeypatch.setitem(compat.COMMANDS, '029', hashlib.sha256(json.dumps(cmd).encode()).hexdigest())
    setup.execute(['other'], timeout=3)
    controller.execute.assert_called_once_with(['other'], timeout=3)
    with pytest.raises(RuntimeOperationError, match='not applied'):
        setup.verify()
    with pytest.raises(RuntimeOperationError, match='unexpected'):
        setup.execute(cmd, check=False)
    setup.execute(cmd)
    dns = controller.execute.call_args_list[-2]
    assert 'nameserver 127.0.0.1' in dns.args[0][-1]
    assert dns.kwargs['check'] and dns.kwargs['quiet']
    controller.launch.assert_called_once()
    assert controller.execute.call_args.kwargs['check']
    setup.verify()
    assert controller.execute.call_args.kwargs['check']
    assert setup.cache_dir is controller.cache_dir


def test_readiness_failure_is_not_a_completed_setup(tmp_path, monkeypatch):
    controller = Mock()
    controller.execute.side_effect = RuntimeError('unavailable')
    monkeypatch.setitem(compat.COMMANDS, '029', hashlib.sha256(b'[]').hexdigest())
    setup = compat.OfflineSetup(controller, '029', tmp_path)
    with pytest.raises(RuntimeError, match='unavailable'):
        setup.execute([])
    assert not setup.applied
