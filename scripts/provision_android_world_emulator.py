#!/usr/bin/env python3
"""Provision one host-local pool of official AndroidWorld Emulator containers."""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from dotenv import set_key

NETWORK = "androidworld-ipv6"
SUBNET = "fd00:414c:5641::/64"
SERVICE = "alvarez-emulator.service"
PROXY = "http://agent.baidu.com:8891"
NO_PROXY = "localhost,127.0.0.1,::1"


def run(args: list[str], *, capture: bool = False, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, check=check, text=True, capture_output=capture)


def ssh_run(host: str, key: str, command: str, *, capture: bool = False, check: bool = True) -> subprocess.CompletedProcess[str]:
    return run(["ssh", "-i", key, "-o", "BatchMode=yes", host, command], capture=capture, check=check)


def slot_specs(count: int, http_port: int, prefix: str) -> list[tuple[str, str, int]]:
    return [
        (prefix if index == 0 else f"{prefix}-{index + 1}", f"http://127.0.0.1:{http_port + index}", http_port + index)
        for index in range(count)
    ]


def render_unit(repo_dir: Path) -> str:
    return f"""[Unit]
Description=AlvarezGUI official Docker Emulator pool worker
Wants=network-online.target
Requires=docker.service
After=docker.service network-online.target

[Service]
Type=simple
WorkingDirectory={repo_dir}
Environment=PYTHONPATH={repo_dir / 'src'}
EnvironmentFile={repo_dir / 'var' / 'emulator.env'}
ExecStart={repo_dir / '.venv' / 'bin' / 'python'} -m alvarezgui.server
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
"""


def wait_health(name: str, url: str, timeout: int) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url + "/health", timeout=3) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(2)
    logs = run(["docker", "logs", "--tail", "60", name], capture=True, check=False)
    raise RuntimeError(f"{name} did not become healthy:\n{logs.stdout}{logs.stderr}")


def configure_device(name: str) -> None:
    commands = (
        "cmd role add-role-holder android.app.role.SMS com.simplemobiletools.smsmessenger",
        "pm grant com.simplemobiletools.smsmessenger android.permission.READ_CONTACTS",
        "pm grant com.simplemobiletools.smsmessenger android.permission.READ_PHONE_STATE",
        "pm disable-user --user 0 com.google.androidenv.accessibilityforwarder",
        "input keyevent KEYCODE_BACK",
    )
    for command in commands:
        run(["docker", "exec", name, "adb", "-s", "emulator-5554", "shell", command])


def provision_local(args: argparse.Namespace) -> None:
    repo_dir = Path(__file__).resolve().parents[1]
    slots = slot_specs(args.slots, args.http_port, args.container_prefix)
    network = run(["docker", "network", "inspect", NETWORK], check=False)
    if network.returncode:
        run(["docker", "network", "create", "--ipv6", "--subnet", SUBNET, NETWORK])
    for name, url, port in slots:
        inspected = run(["docker", "inspect", "-f", "{{.State.Running}}", name], capture=True, check=False)
        if inspected.returncode:
            command = [
                # 4 CPUs = the AVD's hw.cpu.ncore: ~1.5x step time of unlimited for ~40% of the CPU (12-16 sweep).
                "run", "-d", "--name", name, "--privileged", "--device", "/dev/kvm", "--cpus", "4",
                "--network", NETWORK, "-p", f"127.0.0.1:{port}:5000",
            ]
            for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
                command.extend(["-e", f"{key}={PROXY}"])
            command.extend([
                "-e", f"NO_PROXY={NO_PROXY}", "-e", f"no_proxy={NO_PROXY}",
                "-e", "EMULATOR_TIMEOUT=600", args.image,
            ])
            run(["docker", *command])
        elif inspected.stdout.strip() != "true":
            run(["docker", "start", name])
        wait_health(name, url, args.start_timeout)
        configure_device(name)

    env_path = repo_dir / "var" / "emulator.env"
    env_path.parent.mkdir(parents=True, exist_ok=True)
    source = Path(args.source_env)
    if source.is_file() and source != env_path:
        env_path.write_bytes(source.read_bytes())
    else:
        env_path.touch()
    slot_value = ",".join(f"{name}={url}" for name, url, _ in slots)
    values = {
        "ALVAREZ_SERVER_MODE": "worker",
        "RUNTIME_BACKEND": "docker_emulator",
        "ALVAREZ_RUNTIME_BACKEND": "docker_emulator",
        "ALVAREZ_SCHEDULER_BACKENDS": "docker_emulator",
        "NODE_ID": args.node_id,
        "NODE_ADDRESS": args.node_address,
        "CONSOLE_PORT": str(args.console_port),
        "FIXTURE_PORT": str(args.fixture_port),
        "SANDBOX_CAPACITY": str(args.slots),
        "ALVAREZ_DATA_DIR": args.data_dir,
        "ALVAREZ_DOCKER_EMULATOR_SLOTS": slot_value,
        "MODEL_BACKEND": "http",
    }
    for key, value in values.items():
        set_key(env_path, key, value, quote_mode="always")
    env_path.chmod(0o600)
    Path(args.data_dir).mkdir(parents=True, exist_ok=True)
    Path("/etc/systemd/system", SERVICE).write_text(render_unit(repo_dir))
    run(["systemctl", "daemon-reload"])
    run(["systemctl", "enable", SERVICE])
    run(["systemctl", "restart", SERVICE])
    print(json.dumps({
        "node_id": args.node_id,
        "capacity": args.slots,
        "slots": [{"container": name, "url": url} for name, url, _ in slots],
        "service": SERVICE,
    }, indent=2), flush=True)


def sync_code(host: str, key: str, repo_dir: Path) -> None:
    source = Path(__file__).resolve().parents[1]
    run([
        "rsync", "-az", "--delete", "--exclude=.git", "--exclude=.venv", "--exclude=var",
        "--exclude=__pycache__", "--exclude=.pytest_cache", "--exclude=*.pyc",
        f"{source}/", f"{host}:{repo_dir}/", "-e", f"ssh -i {key} -o BatchMode=yes",
    ])
    ssh_run(host, key, f"ln -sfn /home/github/AlvarezGUI/.venv {shlex.quote(str(repo_dir / '.venv'))}")


def transfer_image(host: str, key: str, image: str) -> None:
    local_id = run(["docker", "image", "inspect", image, "--format", "{{.Id}}"], capture=True).stdout.strip()
    remote = ssh_run(host, key, f"docker image inspect {shlex.quote(image)} --format '{{{{.Id}}}}'", capture=True, check=False)
    if remote.returncode == 0 and remote.stdout.strip() == local_id:
        print("image already current", flush=True)
        return
    with subprocess.Popen(["docker", "save", image], stdout=subprocess.PIPE) as save:
        assert save.stdout is not None
        with subprocess.Popen(["gzip", "-1"], stdin=save.stdout, stdout=subprocess.PIPE) as compress:
            save.stdout.close()
            assert compress.stdout is not None
            with subprocess.Popen([
                "ssh", "-i", key, "-o", "BatchMode=yes", host, "gzip -d | docker load"
            ], stdin=compress.stdout) as remote_load:
                remote_code = remote_load.wait()
            compress.stdout.close()
            compress_code = compress.wait()
        save_code = save.wait()
    if save_code or compress_code or remote_code:
        raise RuntimeError(f"image transfer failed: save={save_code} gzip={compress_code} ssh={remote_code}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true", help="run provisioning on this host")
    parser.add_argument("--ssh", help="root@host for remote provisioning")
    parser.add_argument("--ssh-key", help="private key used for remote provisioning")
    parser.add_argument("--repo-dir", type=Path, default=Path("/home/github/AlvarezGUI-emulator"))
    parser.add_argument("--data-dir", default="/home/github/AlvarezGUI-emulator-var")
    parser.add_argument("--source-env", default="/home/github/AlvarezGUI/var/worker.env")
    parser.add_argument("--image", default="android_world:runtime")
    parser.add_argument("--slots", type=int, default=1)
    parser.add_argument("--node-id", required=True)
    parser.add_argument("--node-address", required=True)
    parser.add_argument("--http-port", type=int, default=5000)
    parser.add_argument("--console-port", type=int, default=8601)
    parser.add_argument("--fixture-port", type=int, default=18092)
    parser.add_argument("--container-prefix", default="androidworld-official")
    parser.add_argument("--start-timeout", type=int, default=600)
    args = parser.parse_args()
    if args.slots < 1:
        parser.error("--slots must be positive")
    if args.local:
        provision_local(args)
        return
    if not args.ssh or not args.ssh_key:
        parser.error("remote provisioning requires --ssh and --ssh-key")
    sync_code(args.ssh, args.ssh_key, args.repo_dir)
    transfer_image(args.ssh, args.ssh_key, args.image)
    command = (
        f"cd {shlex.quote(str(args.repo_dir))} && "
        f".venv/bin/python -I {shlex.quote(str(args.repo_dir / 'scripts' / Path(__file__).name))} --local "
        f"--slots {args.slots} --node-id {shlex.quote(args.node_id)} "
        f"--node-address {shlex.quote(args.node_address)} --image {shlex.quote(args.image)} "
        f"--http-port {args.http_port} --console-port {args.console_port} "
        f"--fixture-port {args.fixture_port} --container-prefix {shlex.quote(args.container_prefix)} "
        f"--data-dir {shlex.quote(args.data_dir)} --source-env {shlex.quote(args.source_env)} "
        f"--start-timeout {args.start_timeout}"
    )
    ssh_run(args.ssh, args.ssh_key, command)


if __name__ == "__main__":
    main()
