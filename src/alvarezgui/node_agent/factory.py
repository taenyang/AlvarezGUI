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
                grpc_screenshot=settings.docker_emulator_grpc_screenshot,
                golden_reset=settings.docker_emulator_golden_reset,
                template_dir=settings.docker_emulator_template_dir,
                elastic=settings.docker_emulator_elastic,
                capacity=settings.sandbox_capacity,
                min_warm=settings.docker_emulator_min_warm,
                max_instances=settings.docker_emulator_max_instances,
                idle_seconds=settings.docker_emulator_idle_seconds,
                start_limit=settings.docker_emulator_start_limit,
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
                template_dir=settings.osworld_template_dir,
                disable_thp=settings.osworld_disable_thp,
                keep_base_cache=settings.osworld_keep_base_cache,
                desktop_agent=settings.osworld_desktop_agent,
                desktop_agent_slots=settings.osworld_desktop_agent_slots,
                adaptive_settle=settings.osworld_adaptive_settle,
                disk_size=settings.osworld_disk_size,
                download_proxy=settings.osworld_download_proxy,
                fixture_dir=settings.osworld_fixture_dir,
                fixture_cache_dir=settings.osworld_fixture_cache_dir,
                guest_proxy=settings.osworld_guest_proxy,
                desktop_proxy=settings.osworld_desktop_proxy,
                offline_vscode=settings.osworld_offline_vscode,
                grading_proxy=settings.osworld_grading_proxy,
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
            action_settle_seconds=settings.firecracker_action_settle_seconds,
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
