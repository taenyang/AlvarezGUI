"""Standalone Basic-auth proxy adapter for a disposable Linux desktop (stdlib only)."""

import asyncio
import base64
import os
import socket
import ssl
import sys
from pathlib import Path
from urllib.parse import unquote_to_bytes, urlsplit


async def _copy(reader, writer):
    while data := await reader.read(65536):
        writer.write(data)
        await writer.drain()


async def _forward(client, downstream, proxy, auth, tls):
    upstream = None
    try:
        # A tunnel carries opaque bytes after CONNECT. For ordinary HTTP request a
        # fresh connection per request so every request gets its own auth header.
        raw = await asyncio.wait_for(client.readuntil(b'\r\n\r\n'), 30)
        first, *headers = raw[:-4].split(b'\r\n')
        method, target, version = first.split(b' ')
        if method != b'CONNECT' and not target.startswith(b'http://'):
            raise ValueError('expected absolute HTTP request')
        if version not in (b'HTTP/1.0', b'HTTP/1.1'):
            raise ValueError('expected HTTP/1.x')
        drop = {b'proxy-authorization', b'proxy-connection', b'connection'}
        headers = [h for h in headers if h.partition(b':')[0].strip().lower() not in drop]
        if method != b'CONNECT':
            headers.append(b'Connection: close')
        server, upstream = await asyncio.wait_for(
            asyncio.open_connection(proxy.hostname, proxy.port, ssl=tls), 30)
        upstream.write(b'\r\n'.join([first, *headers, auth, b'', b'']))
        await upstream.drain()
        transfers = [asyncio.create_task(_copy(client, upstream)), asyncio.create_task(_copy(server, downstream))]
        try:
            await asyncio.wait(transfers, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in transfers:
                task.cancel()
            await asyncio.gather(*transfers, return_exceptions=True)
    except (OSError, asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError, ValueError):
        if upstream is None:
            downstream.write(b'HTTP/1.1 502 Bad Gateway\r\nConnection: close\r\nContent-Length: 0\r\n\r\n')
    finally:
        if upstream is not None:
            upstream.close()
        downstream.close()


async def serve(listener, proxy):
    credentials = unquote_to_bytes(proxy.username) + b':' + unquote_to_bytes(proxy.password)
    auth = b'Proxy-Authorization: Basic ' + base64.b64encode(credentials)
    tls = None
    if proxy.scheme == 'https':
        tls = ssl.create_default_context()
        # Some custom Python builds have an empty OpenSSL default trust store.
        if not tls.get_ca_certs() and not os.environ.get('SSL_CERT_FILE'):
            for bundle in ('/etc/ssl/certs/ca-certificates.crt', '/etc/pki/tls/certs/ca-bundle.crt'):
                if Path(bundle).is_file():
                    tls.load_verify_locations(cafile=bundle)
                    break
    server = await asyncio.start_server(
        lambda r, w: _forward(r, w, proxy, auth, tls), sock=listener)
    async with server:
        await server.serve_forever()


def main(path):
    # The guest server logs commands. Accept the URL only through a private tmpfs
    # file, unlink it before detaching, and return only the bound port to /execute.
    try:
        proxy = urlsplit(path.read_text(encoding='ascii'))
    finally:
        path.unlink(missing_ok=True)
        path.parent.rmdir()
    listener = socket.create_server(('127.0.0.1', 0))
    if os.fork():
        print(listener.getsockname()[1])
        return
    os.setsid()
    with open(os.devnull, 'r+b') as null:
        for fd in (0, 1, 2):
            os.dup2(null.fileno(), fd)
    asyncio.run(serve(listener, proxy))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
