"""Local-only CONNECT fixtures. No benchmark data, live proxy or public destination."""
import base64
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from ipaddress import IPv4Address
import socket
import socketserver
import ssl

import pytest

from scripts import osworld_v21_online as net


@pytest.mark.parametrize('url, user, password', [
    ('http://localhost:123', 'user', 'password'), ('https://user:password@localhost:123', None, None),
    ('https://localhost:123', 'user', None), ('https://localhost:123', '', 'password'),
    ('https://localhost:123', 'user:extra', 'password'), ('https://localhost:123', 'user', 'bad\nvalue'),
    ('https://localhost:123/path', None, None), ('https://localhost', None, None), ('', None, None),
])
def test_proxy_configuration_fails_closed(url, user, password):
    with pytest.raises(ValueError):
        net.docker_upstream(dict(OW21_HTTP_PROXY=url, OW21_PROXY_USERNAME=user, OW21_PROXY_PASSWORD=password))


def test_config_does_not_use_global_proxy_or_display_auth():
    with pytest.raises(ValueError):
        net.docker_upstream({'HTTPS_PROXY': 'https://fixture.invalid:443'})
    plain = net.docker_upstream({'OW21_HTTP_PROXY': 'http://fixture.invalid:8891'})
    assert not plain.authorization and plain.tls is None
    target = net.docker_upstream(dict(OW21_HTTP_PROXY='https://fixture.invalid:8893',
                                      OW21_PROXY_USERNAME='example', OW21_PROXY_PASSWORD='synthetic:only'))
    assert target.tls.check_hostname and target.tls.verify_mode == ssl.CERT_REQUIRED
    assert 'example' not in repr(target) and 'synthetic' not in repr(target)
    assert 'Authorization' not in repr(target) and base64.b64encode(b'example:synthetic:only').decode() not in repr(target)


def server_tls(folder, name):
    pytest.importorskip('cryptography')
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, name)])
    alt = x509.IPAddress(IPv4Address(name)) if name == '127.0.0.1' else x509.DNSName(name)
    now = datetime.now(timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(subject).issuer_name(subject).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - timedelta(minutes=1))
            .not_valid_after(now + timedelta(hours=1)).add_extension(x509.SubjectAlternativeName([alt]), False)
            .sign(key, hashes.SHA256()))
    pem, private = folder / (name + '.pem'), folder / (name + '.key')
    pem.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    private.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                          serialization.NoEncryption()))
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(pem, private)
    private.unlink()
    return context, pem


def read_header(sock):
    data = bytearray()
    while not data.endswith(b'\r\n\r\n'):
        chunk = sock.recv(4096)
        if not chunk or len(data) + len(chunk) > 16384:
            raise OSError('bad fixture request')
        data.extend(chunk)
    return bytes(data)


@contextmanager
def fixture_proxy(folder, *, https=True, reject=False):
    outer, proxy_cert = server_tls(folder, '127.0.0.1')
    inner, origin_cert = server_tls(folder, 'fixture.invalid')
    events = []

    class Origin(socketserver.BaseRequestHandler):
        def handle(self):
            with inner.wrap_socket(self.request, server_side=True) as conn:
                data = read_header(conn)
                if data.startswith(b'GET /generate_204 HTTP/1.1\r\n') and b'authorization:' not in data.lower():
                    events.append('origin')
                    conn.sendall(b'HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n')

    class Proxy(socketserver.BaseRequestHandler):
        def handle(self):
            self.request.settimeout(5)
            try:
                conn = outer.wrap_socket(self.request, server_side=True) if https else self.request
            except ssl.SSLError:
                return
            with conn:
                data = read_header(conn)
                expected = b'CONNECT fixture.invalid:443 HTTP/1.1\r\nHost: fixture.invalid:443\r\n'
                if https:
                    expected += b'Proxy-Authorization: Basic ' + base64.b64encode(b'fake:synthetic') + b'\r\n'
                if data != expected + b'\r\n':
                    return
                events.append('proxy')
                if reject:
                    conn.sendall(b'HTTP/1.1 407 Proxy Authentication Required\r\nX-Private: test\r\n\r\n')
                    return
                with socket.create_connection(origin.server_address, timeout=5) as dest:
                    conn.sendall(b'HTTP/1.1 200 OK\r\nX-Private: test\r\n\r\n')
                    net.relay(conn, dest)

    origin = socketserver.ThreadingTCPServer(('127.0.0.1', 0), Origin)
    server = socketserver.ThreadingTCPServer(('127.0.0.1', 0), Proxy)
    port = server.server_address[1]
    config = {'OW21_HTTP_PROXY': f'http://127.0.0.1:{port}'}
    if https:
        config.update(OW21_HTTP_PROXY=f'https://127.0.0.1:{port}', OW21_PROXY_USERNAME='fake',
                      OW21_PROXY_PASSWORD='synthetic')
    with net.serving(origin, None), net.serving(server, None):
        yield config, proxy_cert, origin_cert, events


def test_concurrent_gateways_keep_static_access_local(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ('design', 'other'):
        (tmp_path / name).mkdir()
    # A local fixture accepts CONNECT headers only, never contacts a public host.
    class Upstream(socketserver.BaseRequestHandler):
        def handle(self):
            if read_header(self.request).startswith(b'CONNECT static.figma.com:443 HTTP/1.1\r\n'):
                self.request.sendall(b'HTTP/1.1 200 OK\r\n\r\n')

    proxy = socketserver.ThreadingTCPServer(('127.0.0.1', 0), Upstream)
    target = net.Upstream(proxy.server_address)
    with (net.serving(proxy, None), net.gateway('design', target, task='075'),
          net.gateway('other', target, task='011')):
        for name, status in [('other', b'403'), ('design', b'200'), ('other', b'403')]:
            with socket.socket(socket.AF_UNIX) as client:
                client.settimeout(5)
                client.connect(name + '/egress')
                client.sendall(b'CONNECT static.figma.com:443 HTTP/1.1\r\n\r\n')
                assert read_header(client).split()[1] == status


def test_batch_preflight_uses_verified_tunnel(tmp_path, monkeypatch):
    from scripts import run_osworld_v21_online as runner
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(net, 'PUBLIC', {'fixture.invalid'})
    monkeypatch.setattr(runner, 'TARGET', 'fixture.invalid')
    with fixture_proxy(tmp_path) as (env, cert, origin, events):
        target = net.docker_upstream(env)
        target.tls.load_verify_locations(cafile=cert)
        monkeypatch.setattr(net, 'verified_tls', lambda: ssl.create_default_context(cafile=origin))
        # tempfile resolves its dir to an absolute path; pytest's tmp_path can exceed AF_UNIX's limit.
        from contextlib import nullcontext
        monkeypatch.setattr(runner, 'TemporaryDirectory', lambda **kw: nullcontext('.'))
        runner.preflight(tmp_path, target)
        assert events == ['proxy', 'origin']


@pytest.mark.parametrize('mode', ['plain', 'tls', 'untrusted', 'reject'])
def test_local_transport(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(net, 'PUBLIC', {'fixture.invalid'})
    with fixture_proxy(tmp_path, https=mode != 'plain', reject=mode == 'reject') as (env, cert, origin, events):
        target = net.docker_upstream(env)
        if mode in ('tls', 'reject'):
            target.tls.load_verify_locations(cafile=cert)
        bridge = socketserver.ThreadingTCPServer(('127.0.0.1', 0), net.LocalBridge)
        # The full pytest parameterized directory can exceed Linux's Unix socket limit.
        monkeypatch.chdir(tmp_path)
        with net.gateway('.', target), net.serving(bridge, 'egress'):
            with socket.create_connection(bridge.server_address, timeout=5) as client:
                client.sendall(b'CONNECT not-allowed.invalid:443 HTTP/1.1\r\n\r\n')
                assert read_header(client).startswith(b'HTTP/1.1 403')
                assert events == []
            with socket.create_connection(bridge.server_address, timeout=5) as client:
                client.sendall(b'CONNECT fixture.invalid:443 HTTP/1.1\r\nProxy-Authorization: ignored\r\n\r\n')
                if mode == 'untrusted':
                    assert client.recv(512) == b'' and events == []
                    return
                response = read_header(client)
                assert b'X-Private' not in response
                if mode == 'reject':
                    assert response.startswith(b'HTTP/1.1 502') and events == ['proxy']
                    return
                assert response.startswith(b'HTTP/1.1 200')
                ctx = ssl.create_default_context(cafile=origin)
                with ctx.wrap_socket(client, server_hostname='fixture.invalid') as wrapped:
                    wrapped.sendall(b'GET /generate_204 HTTP/1.1\r\nHost: fixture.invalid\r\n\r\n')
                    assert read_header(wrapped).startswith(b'HTTP/1.1 204')
                assert events == ['proxy', 'origin']
