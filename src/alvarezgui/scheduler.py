from __future__ import annotations

import json
import logging
import time
from datetime import timedelta
from typing import Any

import redis

from alvarezgui.config import Settings
from alvarezgui.console_store import ConsoleStore
from alvarezgui.db import connect
from alvarezgui.node_agent import osworld_v2_tasks as v21
from alvarezgui.queue import TASK_CONSUMER_GROUP, client, ensure_group, osworld_node_stream, publish, stream_for_backend
from alvarezgui.task_store import TaskStore


class Scheduler:
    def __init__(
        self,
        settings: Settings | None = None,
        redis_client: redis.Redis | None = None,
        *,
        stream: str | None = None,
        group: str = TASK_CONSUMER_GROUP,
        stale_after: timedelta = timedelta(minutes=5),
        max_active: int | None = None,
        runtime_backends: tuple[str, ...] | None = None,
        use_node_capacity: bool = False,
    ) -> None:
        self.settings = settings or Settings()
        self._next_retry_sweep = 0.0
        self.redis = redis_client or client(self.settings)
        self.stream = stream
        self.group = group
        self.stale_after = stale_after
        self.max_active = max_active
        self.use_node_capacity = use_node_capacity
        self.runtime_backends = runtime_backends or (self.settings.runtime_backend,)
        if not self.runtime_backends or any(
            backend not in {"firecracker", "emulator", "osworld"} for backend in self.runtime_backends
        ):
            raise ValueError("runtime_backends must contain firecracker, emulator and/or osworld")

        # Pin the partition at startup. Deriving it from live capacity would silently
        # change a trial's network environment when the last offline worker disappears.
        self._offline_images: list[str] | None = None
        path = self.settings.osworld_strict_offline_index
        if path is not None and 'osworld' in self.runtime_backends:
            from alvarezgui.node_agent.osworld_tasks import TASK_SETS

            if not use_node_capacity or stream is not None:
                raise ValueError('strict OSWorld routing requires node capacity and per-backend streams')
            index = json.loads(path.read_bytes())
            verified = {t['app_image'] for t in TASK_SETS['osworld-eval-verified']['tasks']}
            if not isinstance(index, dict) or not index or not index.keys() <= verified or not all(
                isinstance(ids, list) and all(isinstance(item, str) for item in ids) for ids in index.values()
            ):
                raise ValueError('invalid strict OSWorld offline index')
            self._offline_images = sorted(index)
            logging.getLogger(__name__).info(
                'Strict OSWorld routing: %d offline, %d general verified tasks, index=%s',
                len(index), len(verified) - len(index), path,
            )

    def _osworld_dispatch(self, store, nodes):
        # A worker cannot run a task whose assets are absent. A private stream also
        # prevents another host reclaiming a message during the 60s reference setup.
        lanes = []
        unrestricted = 0
        for node in nodes:
            if (node['role'] != 'docker' or node['status'] != 'READY'
                    or node['resources'].get('runtime_backend') != 'osworld'):
                continue
            slots = node['capacity'].get('sandboxes')
            if type(slots) is not int or slots <= 0:
                continue
            images = node['resources'].get('osworld_images')
            if 'osworld_release' in node['resources'] or 'osworld_v21_lane' in node['resources']:
                verified = v21.node_images(node)
                if verified:
                    lanes.append((osworld_node_stream(node['node_id']), slots, verified))
            elif images is None:
                unrestricted += slots
            elif isinstance(images, list) and images and all(isinstance(x, str) for x in images):
                images = [i for i in images if not i.startswith(v21.PREFIX)]
                if not images:
                    continue
                if self._offline_images is not None:
                    images = sorted(set(images).intersection(self._offline_images))
                    if not images:
                        continue
                lanes.append((osworld_node_stream(node['node_id']), slots, images))
        if unrestricted:
            lanes.append((stream_for_backend('osworld'), unrestricted, None))
        for stream, slots, images in lanes:
            ensure_group(self.redis, stream, self.group)
            group = next(g for g in self.redis.xinfo_groups(stream) if g['name'] == self.group)
            # Pending includes each running episode until teardown; lag covers
            # work already sent to this stream but not yet picked up.
            if group.get('lag') is None or group['pending'] + group['lag'] >= slots:
                continue
            dispatch = store.claim_next_queued(
                'osworld', allowed_images=images,
                excluded_images=self._offline_images if images is None else None,
            )
            if dispatch:
                return stream, dispatch
        return None, None

    def run_once(self) -> dict[str, Any] | None:
        if self.stream is not None:
            ensure_group(self.redis, self.stream, self.group)
        with connect(self.settings) as connection:
            store = TaskStore(connection)
            store.requeue_expired_leases()
            store.requeue_stale_allocating(self.stale_after)
            now = time.monotonic()
            if now >= self._next_retry_sweep:
                ConsoleStore(connection).retry_errored_trials()
                self._next_retry_sweep = now + 15  # The per-call batch cap must survive run_until_idle's tight loop.
            nodes = ConsoleStore(connection).list_nodes() if self.use_node_capacity else []
        for backend in self.runtime_backends:
            capacity = self.max_active
            if self.use_node_capacity:
                role = "microvm" if backend == "firecracker" else "docker"
                # The official Emulator and OSWorld share the docker role but not capacity.
                capacity = sum(
                    node["capacity"]["sandboxes"]
                    for node in nodes
                    if node["role"] == role and node["status"] == "READY"
                    and node["resources"].get("runtime_backend", backend) == backend
                    and type(node["capacity"].get("sandboxes")) is int
                    and node["capacity"]["sandboxes"] > 0
                )
                if self.max_active is not None:
                    capacity = min(capacity, self.max_active)
            with connect(self.settings) as connection:
                store = TaskStore(connection)
                if capacity is not None and store.count_active(backend) >= capacity:
                    # Leave work QUEUED so priorities still apply and stale-ALLOCATING recovery never churns.
                    continue
                if (backend == 'osworld' and self.use_node_capacity and not self.stream
                        and (self._offline_images is not None or any('osworld_images' in n['resources'] for n in nodes))):
                    stream, dispatch = self._osworld_dispatch(store, nodes)
                else:
                    stream = self.stream or stream_for_backend(backend)
                    dispatch = store.claim_next_queued(backend)
            if dispatch is None:
                continue
            ensure_group(self.redis, stream, self.group)
            publish(self.redis, dispatch["task_id"], dispatch["episode_id"], stream)
            return dispatch
        return None

    def run_until_idle(self) -> int:
        """Dispatch until the queue or every backend's capacity runs out; returns the count.

        A batch (an evaluation, a rollout group) then starts together instead of one task per tick.
        """
        dispatched = 0
        while self.run_once() is not None:
            dispatched += 1
        return dispatched

    def run_forever(self, interval: float = 1.0) -> None:
        while True:
            self.run_until_idle()
            time.sleep(interval)


def main() -> None:
    Scheduler().run_forever()


if __name__ == "__main__":
    main()
