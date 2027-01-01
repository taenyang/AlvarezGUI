"""Preflight and run the private Docker online WAIT cohort. No global proxy fallback."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import getpass
import http.client
import json
import os
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit
import warnings

if __package__:
    from . import report_osworld_v21_online as report
else:
    import report_osworld_v21_online as report

probe, net = report.probe, report.net
GAP = 'https://gap.proxy.baidu-int.com:8893'
TARGET = 'www.google.com'


def upstream(args):
    if args.gap_env:
        # Only the explicit flag may import an existing authenticated GAP URL.
        url = urlsplit(os.environ.get('https_proxy', ''))
        if (url.scheme != 'https' or url.hostname != 'gap.proxy.baidu-int.com' or url.port != 8893
                or url.path not in ('', '/') or url.query or url.fragment or not url.username or not url.password):
            raise ValueError('expected authenticated GAP https_proxy')
        user, password = unquote(url.username, errors='strict'), unquote(url.password, errors='strict')
    elif args.gap:
        if not sys.stdin.isatty():
            raise ValueError('interactive terminal required')
        with warnings.catch_warnings():
            warnings.simplefilter('error', getpass.GetPassWarning)
            user = getpass.getpass('GAP username (hidden): ')
            password = getpass.getpass('GAP password (hidden): ')
    else:
        return net.docker_upstream(os.environ)
    return net.docker_upstream(dict(OW21_HTTP_PROXY=GAP, OW21_PROXY_USERNAME=user, OW21_PROXY_PASSWORD=password))


def preflight(base, proxy):
    # Same private CONNECT gateway as a VM. The origin still has its own TLS verification.
    tls = net.verified_tls()
    with TemporaryDirectory(dir=base) as tmp, net.gateway(tmp, proxy), socket.socket(socket.AF_UNIX) as channel:
        channel.settimeout(30)
        channel.connect(str(Path(tmp) / 'egress'))
        channel.sendall(f'CONNECT {TARGET}:443 HTTP/1.1\r\nHost: {TARGET}:443\r\n\r\n'.encode())
        response = http.client.HTTPResponse(channel)
        response.begin()
        response.close()
        if response.status != 200:
            raise RuntimeError('CONNECT failed')
        with tls.wrap_socket(channel, server_hostname=TARGET) as origin:
            origin.sendall(f'GET /generate_204 HTTP/1.1\r\nHost: {TARGET}\r\nConnection: close\r\n\r\n'.encode())
            with http.client.HTTPResponse(origin) as reply:
                reply.begin()
                if reply.status != 204:
                    raise RuntimeError('expected HTTP 204')


def run(base, disk, out, proxy, jobs):
    preflight(base, proxy)
    print('CONNECT 200, verified origin TLS and HTTP 204', flush=True)
    if out is None:
        return 0
    out.mkdir(mode=0o700)

    def attempt(task):
        args = argparse.Namespace(task=task, online=True, online_setup=False, mirror_site_images=task in net.IMAGE_TASKS,
                                  recovery=False, shared_slots=False, shared_web=False, claim_ready=False, judge_input=False)
        # A confirmed review can have a nonzero CLI exit. Always validate the sealed evidence.
        probe.run_parent(args, base, disk, out / task, proxy=proxy, quiet=True)
        return report.check(out / task, task, setup_only=False)

    # Check one actual guest before committing the other 25 allocations.
    pilot = '009'
    remaining = [t for t in probe.ONLINE_TASKS if t != pilot]
    remaining.sort(key=lambda t: t not in ('041', '023', '033', '037'))
    try:
        pilot_row = attempt(pilot)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError):
        print('009 unverified; remaining guests not started', flush=True)
    else:
        print(pilot, pilot_row['status'], flush=True)
        if pilot_row.get('public_tabs') is not True or pilot_row['page_open_timeout']:
            print('009 public page not ready; remaining guests not started', flush=True)
            remaining.clear()
        with ThreadPoolExecutor(jobs) as pool:
            pending = {pool.submit(attempt, t): t for t in remaining}
            for future in as_completed(pending):
                try:
                    status = future.result()['status']
                except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError):
                    status = 'unverified'
                print(pending[future], status, flush=True)
    data = report.audit(out, setup_only=False)
    probe.batch.save(out / 'report.json', data)
    print(json.dumps(dict(directory=str(out), counts=data['counts'], measured=data['measured'])))
    return int(data['measured'] != len(probe.ONLINE_TASKS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('--disk', type=Path, default=Path('/home/github/osworld-vm/v2.1/osworld-v2-ubuntu-x86.qcow2'))
    parser.add_argument('--jobs', type=int, choices=range(1, 7), default=5)
    auth = parser.add_mutually_exclusive_group()
    auth.add_argument('--gap', action='store_true', help='Prompt on a terminal for GAP credentials without echo')
    auth.add_argument('--gap-env', action='store_true', help='Explicitly read an already exported GAP https_proxy')
    parser.add_argument('--preflight-only', action='store_true', help='Check CONNECT and TLS/204 without any tasks')
    args = parser.parse_args()
    base = args.base.resolve()
    disk = args.disk.resolve()
    if not base.is_relative_to('/home') or not base.is_dir():
        parser.error('provide the local /home probe base')
    os.umask(0o077)
    out = None
    if not args.preflight_only:
        if not disk.is_file() or not (base / 'inventory/report.json').is_file():
            parser.error('missing pinned disk or KVM inventory')
        out = base / datetime.now().strftime('online-live-%Y%m%d-%H%M%S')
    try:
        proxy = upstream(args)
    except (ValueError, OSError, EOFError, getpass.GetPassWarning):
        parser.error('invalid configuration; use --gap from an interactive terminal or inject OW21 settings')
    try:
        return run(base, disk, out, proxy, args.jobs)
    except (OSError, http.client.HTTPException, RuntimeError, ValueError) as exc:
        print('online batch stopped:', type(exc).__name__, file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
