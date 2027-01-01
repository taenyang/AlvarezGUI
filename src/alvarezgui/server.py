"""AlvarezGUI control plane and runtime worker entrypoint."""

from __future__ import annotations

import functools
import json
import logging
import os
import shutil
import threading
from collections.abc import Callable
from datetime import timedelta
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import redis
import uvicorn

from alvarezgui.app import create_app
from alvarezgui.config import MAX_SANDBOXES, Settings
from alvarezgui.console_store import ConsoleStore, NodeHeartbeat
from alvarezgui.consumer import Consumer
from alvarezgui.db import connect
from alvarezgui.model import ModelService
from alvarezgui.node_agent.factory import runtime_from_settings
from alvarezgui.node_agent.runtime import Runtime
from alvarezgui.queue import client, osworld_node_stream
from alvarezgui.scheduler import Scheduler

log = logging.getLogger("alvarezgui.server")
FIXTURE_DIR = Path(__file__).resolve().parents[2] / "fixtures"
HEARTBEAT_SECONDS = 10


def node_resources(settings: Settings) -> dict[str, object]:
    meminfo = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            name, value = line.split(":", 1)
            meminfo[name] = int(value.split()[0]) * 1024
    except OSError:
        pass
    try:
        load_1m = os.getloadavg()[0]
    except (AttributeError, OSError):
        load_1m = None
    disk = shutil.disk_usage(settings.data_dir)
    return {
        "cpu_count": os.cpu_count(),
        "load_1m": load_1m,
        "memory_total_bytes": meminfo.get("MemTotal"),
        "memory_available_bytes": meminfo.get("MemAvailable"),
        "disk_total_bytes": disk.total,
        "disk_free_bytes": disk.free,
        "kvm_available": os.path.exists("/dev/kvm"),
        "runtime_backend": settings.runtime_backend,
    }


def sandbox_ceiling(settings: Settings, runtime_config: Any, resources: dict[str, Any]) -> dict[str, int | None]:
    """Sandboxes each host resource allows (None: not a limit); the console limit is the smallest."""
    if settings.runtime_backend == "emulator":
        if runtime_config.elastic:
            cpus, memory_mib, network = 4, 4608, runtime_config.max_instances
        else:
            cpus, memory_mib, network = 1, 2048, len(runtime_config.slots) or 1
    elif settings.runtime_backend == "osworld":
        # The desktop container's own reservations are what Docker enforces; mirror them here.
        memory_gib = int(runtime_config.memory.rstrip("gGmM")) * (1024 if runtime_config.memory[-1] in "gG" else 1)
        cpus, memory_mib, network = runtime_config.cpus, memory_gib, None
    else:
        cpus, memory_mib = runtime_config.vcpu_count, runtime_config.mem_size_mib
        # The pool's last /30 is reserved for building templates.
        network = (2 ** (runtime_config.network_sandbox_prefix_len - runtime_config.network_prefix_len) - 1
                   if runtime_config.network_enabled else None)
    cpu_count, memory = resources.get("cpu_count"), resources.get("memory_total_bytes")
    return {
        "platform": MAX_SANDBOXES,
        "cpu": int(cpu_count // cpus) if cpu_count else None,
        "memory": int(memory // (memory_mib * 2**20)) if memory else None,
        "network": network,
    }


def heartbeat(settings: Settings, consumer: Consumer) -> None:
    resources = node_resources(settings)
    if settings.runtime_backend == 'osworld' and getattr(consumer, 'osworld_images', None) is not None:
        resources['osworld_images'] = consumer.osworld_images
        if settings.osworld_v21_root is not None:
            from alvarezgui.node_agent.osworld_v2_tasks import COMMIT
            resources.update(osworld_release=COMMIT, osworld_v21_lane=consumer.runtime.lane)
    bounds = sandbox_ceiling(settings, consumer.runtime.config, resources)
    resources["sandbox_ceiling"] = bounds
    pool = consumer.runtime.pool if settings.runtime_backend == "emulator" else None
    if pool:
        resources["emulator_pool"] = pool.stats()
    # An explicit SANDBOX_CAPACITY above the estimate is the operator's call; keep it reachable.
    ceiling = max(settings.sandbox_capacity, min(value for value in bounds.values() if value is not None))
    with connect(settings) as connection:
        capacity = ConsoleStore(connection).heartbeat_node(
            settings.node_id,
            NodeHeartbeat(
                role="docker" if settings.runtime_backend in {"emulator", "osworld"} else "microvm",
                address=settings.node_address,
                capacity={"sandboxes": settings.sandbox_capacity, "max_sandboxes": ceiling},
                resources=resources,
                heartbeat_interval_seconds=HEARTBEAT_SECONDS,
            ),
        )
    if settings.runtime_backend == "osworld":
        consumer.runtime.set_capacity(capacity["sandboxes"])
    if pool:
        pool.resize(capacity["sandboxes"])
    consumer.worker_count = capacity["sandboxes"]


def forever(name: str, step: Callable[[], object], interval: float, *,
            stop: threading.Event | None = None) -> threading.Thread:
    stop = stop or threading.Event()

    def loop() -> None:
        while not stop.is_set():
            try:
                step()
            except Exception:
                log.exception("%s loop failed; retrying", name)
                stop.wait(5)
            stop.wait(interval)

    thread = threading.Thread(target=loop, name=name, daemon=True)
    thread.start()
    return thread


def serve_fixture(port: int) -> ThreadingHTTPServer:
    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(FIXTURE_DIR))
    # Bound on all interfaces because the guest-facing TAP address only exists while a sandbox runs.
    server = ThreadingHTTPServer(("0.0.0.0", port), handler)
    threading.Thread(target=server.serve_forever, name="fixture", daemon=True).start()
    return server


def destroy_active_sandboxes(settings: Settings, runtime: Runtime) -> None:
    with connect(settings) as connection:
        rows = ConsoleStore(connection).list_sandboxes()
    for row in rows:
        if row["runtime_backend"] != settings.runtime_backend or row["node_id"] != settings.node_id:
            continue
        try:
            runtime.destroy(row["sandbox_id"])
        except Exception:
            log.exception("failed to destroy %s on shutdown", row["sandbox_id"])


def consumer_for_settings(
    settings: Settings,
    redis_client: redis.Redis,
    model_service: ModelService | None,
) -> Consumer:
    runtime = runtime_from_settings(settings)
    images = None
    if settings.runtime_backend == 'osworld' and settings.osworld_v21_root is not None:
        images = sorted(runtime.images)
    elif settings.runtime_backend == 'osworld' and settings.osworld_fixture_dir is not None:
        from alvarezgui.node_agent.osworld_tasks import TASK_SETS
        # Offline workers opt into a private stream. Refuse to accidentally consume
        # the unrestricted queue with an incomplete or absent asset index.
        index = json.loads((settings.osworld_fixture_dir / 'tasks.json').read_bytes())
        verified = {t['app_image'] for t in TASK_SETS['osworld-eval-verified']['tasks']}
        if not isinstance(index, dict) or not index or not set(index) <= verified:
            raise ValueError('invalid offline OSWorld task list')
        if any(not isinstance(ids, list) or not set(ids) <= runtime._fixture_hashes.keys() for ids in index.values()):
            raise ValueError('missing OSWorld task fixtures')
        images = sorted(index)
    consumer = Consumer(
        settings,
        runtime,
        redis_client,
        stream=osworld_node_stream(settings.node_id) if images else None,
        node_id=settings.node_id,
        model_service=model_service,
        # Inference may include loading a new checkpoint; the lease must outlive the slowest request.
        lease_ttl=timedelta(seconds=settings.model_request_timeout_seconds + (900 if settings.osworld_v21_root else 120)),
        worker_count=settings.sandbox_capacity,
    )
    consumer.osworld_images = images
    return consumer


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = Settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    if settings.console_password is None:
        raise SystemExit("CONSOLE_PASSWORD must be set before exposing the console")
    redis_client = client(settings)
    consumer = None
    pool = None
    teacher_broker = None
    fixture = None
    stop = threading.Event()
    workers = []

    def shutdown() -> None:
        if stop.is_set():
            return
        stop.set()
        try:
            if teacher_broker is not None:
                teacher_broker.close()
            if consumer is not None:
                # A capacity-one consumer runs the episode inline, outside its executor.
                if pool:
                    for worker in workers:
                        worker.join()
                consumer.close()
                if workers:
                    destroy_active_sandboxes(settings, consumer.runtime)
        finally:
            if fixture is not None:
                fixture.shutdown()
            if pool:
                pool.close()

    try:
        if settings.server_mode != "control_plane":
            consumer = consumer_for_settings(settings, redis_client, None)
            if settings.runtime_backend == "emulator":
                pool = consumer.runtime.pool
                if pool:
                    pool.start(settings.node_id)
                    if settings.emulator_elastic:
                        from alvarezgui.node_agent.teacher_broker import TeacherBroker
                        teacher_broker = TeacherBroker(consumer.runtime, settings.data_dir)
            elif settings.runtime_backend == "osworld":
                consumer.runtime.start_worker(settings.node_id)
            consumer.runtime.prefetch_template()
            fixture = serve_fixture(settings.fixture_port)
            if pool or settings.runtime_backend == "osworld":
                # Apply an existing console limit before consuming the first batch.
                heartbeat(settings, consumer)
            forever("heartbeat", lambda: heartbeat(settings, consumer), HEARTBEAT_SECONDS, stop=stop)
            workers.append(forever(f"consumer-{settings.runtime_backend}", consumer.run_once, 0.5, stop=stop))
            workers.append(forever(f"lifecycle-{settings.runtime_backend}", consumer.run_lifecycle_once, 0.1, stop=stop))
        if settings.server_mode != "worker":
            scheduler = Scheduler(
                settings,
                redis_client,
                runtime_backends=settings.scheduler_backend_list,
                use_node_capacity=True,
            )
            forever("scheduler", scheduler.run_until_idle, 1.0, stop=stop)
        app = create_app(settings, consumer.runtime if consumer else None, redis_client=redis_client)
        if pool:
            # Uvicorn re-raises SIGTERM after lifespan shutdown, bypassing Python's outer finally.
            app.router.add_event_handler("shutdown", shutdown)
        uvicorn.run(
            app,
            host=settings.console_host,
            port=settings.console_port,
            log_level="info",
        )
    finally:
        shutdown()


if __name__ == "__main__":
    main()
