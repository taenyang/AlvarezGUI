import asyncio
import base64
import socket
import unittest
from contextlib import suppress
from urllib.parse import urlsplit

from alvarezgui.node_agent import osworld_proxy


class GuestProxyTest(unittest.IsolatedAsyncioTestCase):
    async def test_basic_auth_for_http_and_connect(self):
        requests = asyncio.Queue()

        async def upstream(reader, writer):
            try:
                request = await reader.readuntil(b'\r\n\r\n')
                await requests.put(request)
                if request.startswith(b'CONNECT '):
                    writer.write(b'HTTP/1.1 200 Connection established\r\n\r\n')
                    await writer.drain()
                    writer.write(await reader.readexactly(4))
                else:
                    writer.write(b'HTTP/1.1 204 No Content\r\n\r\n')
                await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        async with await asyncio.start_server(upstream, '127.0.0.1', 0) as server:
            upstream_port = server.sockets[0].getsockname()[1]
            proxy = urlsplit(f'http://name%40org:pass%3A%23%24@127.0.0.1:{upstream_port}')
            expected = b'Proxy-Authorization: Basic ' + base64.b64encode(b'name@org:pass:#$')
            with socket.create_server(('127.0.0.1', 0)) as listener:
                adapter = asyncio.create_task(osworld_proxy.serve(listener, proxy))
                try:
                    async with asyncio.timeout(5):
                        for first in (b'GET http://example.test/path HTTP/1.1', b'CONNECT example.test:443 HTTP/1.1'):
                            reader, writer = await asyncio.open_connection(*listener.getsockname())
                            try:
                                writer.write(first + b'\r\nHost: example.test\r\nproxy-authorization: ignored\r\n\r\n')
                                await writer.drain()
                                response = await reader.readuntil(b'\r\n\r\n')
                                request = (await requests.get()).split(b'\r\n')
                                self.assertEqual(request[0], first)
                                self.assertIn(expected, request)
                                self.assertNotIn(b'proxy-authorization: ignored', request)
                                if first.startswith(b'CONNECT'):
                                    self.assertIn(b'200', response)
                                    writer.write(b'ping')
                                    await writer.drain()
                                    self.assertEqual(await reader.readexactly(4), b'ping')
                                else:
                                    self.assertIn(b'204', response)
                                    self.assertIn(b'Connection: close', request)
                            finally:
                                writer.close()
                                await writer.wait_closed()
                finally:
                    adapter.cancel()
                    with suppress(asyncio.CancelledError):
                        await adapter
