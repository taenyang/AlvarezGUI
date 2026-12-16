from __future__ import annotations

from alvarezgui.config import Settings
from alvarezgui.node_agent.runtime import Runtime


def runtime_from_settings(settings: Settings) -> Runtime:
    if settings.runtime_backend == "docker_emulator":
        from alvarezgui.node_agent.docker_emulator import (
            DockerEmulatorConfig, DockerEmulatorRuntime, DockerEmulatorSlot,
        )

        slots = []
        for raw in settings.docker_emulator_slots.split(","):
            if raw.strip():
                container, separator, url = raw.strip().partition("=")
                if not separator or not container or not url:
                    raise ValueError("Emulator slots must look like container=http://127.0.0.1:5000")
                slots.append(DockerEmulatorSlot(container, url))
        return DockerEmulatorRuntime(
            DockerEmulatorConfig(
                binary=settings.docker_binary,
                state_dir=settings.data_dir,
                container_name=settings.docker_emulator_container,
                base_url=settings.docker_emulator_url,
                slots=tuple(slots),
                api_timeout=settings.lifecycle_timeout_seconds,
                guest_ready_timeout=settings.docker_startup_timeout_seconds,
                android_world_screen=settings.android_world_screen,
            )
        )
    if settings.runtime_backend == "osworld":
        from alvarezgui.node_agent.osworld import OsworldConfig, OsworldRuntime

        width, height = (int(part) for part in settings.osworld_screen.split("x"))
        return OsworldRuntime(
            OsworldConfig(
                binary=settings.docker_binary,
                image=settings.osworld_image,
                state_dir=settings.data_dir,
                tasks_dir=settings.osworld_tasks_dir,
                port_base=settings.osworld_port_base,
                capacity=settings.sandbox_capacity,
                api_timeout=settings.docker_startup_timeout_seconds,
                ready_timeout=settings.docker_startup_timeout_seconds,
                screen=(width, height),
                kvm=settings.osworld_kvm,
                cpus=settings.osworld_cpus,
                memory=settings.osworld_memory,
                shm_size=settings.osworld_shm_size,
                vm_image=settings.osworld_vm_image,
                disk_size=settings.osworld_disk_size,
                download_proxy=settings.osworld_download_proxy,
            )
        )
    if settings.runtime_backend != "firecracker":
        raise ValueError(f"unsupported runtime backend: {settings.runtime_backend}")
    from alvarezgui.node_agent.firecracker import FirecrackerAndroidRuntime, FirecrackerConfig

    return FirecrackerAndroidRuntime(
        FirecrackerConfig(
            binary=settings.firecracker_binary,
            kernel_image=settings.microvm_kernel_image,
            rootfs_image=settings.microvm_rootfs_image,
            state_dir=settings.microvm_state_dir,
            boot_args=settings.firecracker_boot_args,
            network_enabled=settings.firecracker_network_enabled,
            network_iface_id=settings.firecracker_network_iface_id,
            network_host_ip=settings.firecracker_network_host_ip,
            network_prefix_len=settings.firecracker_network_prefix_len,
            network_sandbox_prefix_len=settings.firecracker_network_sandbox_prefix_len,
            template_enabled=settings.firecracker_template_enabled,
            ip_binary=settings.firecracker_ip_binary,
            guest_adb_port=settings.guest_adb_port,
            guest_screen_bridge_port=settings.guest_screen_bridge_port,
            console_port=settings.console_port,
            shopping_fixture_url=settings.shopping_fixture_url,
            adb_binary=settings.adb_binary,
            adb_serial_prefix=settings.adb_serial_prefix,
            android_world_screen=settings.android_world_screen,
        )
    )
