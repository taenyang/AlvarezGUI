from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import AliasChoices, BeforeValidator, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

MAX_SANDBOXES = 64  # Per runtime node; the real ceiling is the smallest of this, CPU, memory and network.


# Pre-031 installations, immutable teacher archives and idempotency keys use the former spelling.
LEGACY_EMULATOR = "docker_emulator"


def canonical_backend(value: Any) -> Any:
    return "emulator" if value == LEGACY_EMULATOR else value


RuntimeBackend = Annotated[Literal["firecracker", "emulator", "osworld"], BeforeValidator(canonical_backend)]


def _emulator_env(option: str) -> AliasChoices:
    return AliasChoices(f"ALVAREZ_EMULATOR_{option}", f"ALVAREZ_DOCKER_EMULATOR_{option}")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
        hide_input_in_errors=True,
    )

    data_dir: Path = Field(default=Path("./var"), validation_alias="ALVAREZ_DATA_DIR")
    checkpoint_cleanup_root: Path | None = Field(
        default=None,
        validation_alias="ALVAREZ_CHECKPOINT_ROOT",
    )
    postgres_db: str = "alvarez"
    postgres_user: str = "alvarez"
    postgres_password: SecretStr = Field(min_length=1)
    postgres_host: str = "127.0.0.1"
    postgres_port: int = Field(default=15432, ge=1, le=65535)
    redis_host: str = "127.0.0.1"
    redis_port: int = Field(default=16379, ge=1, le=65535)
    minio_root_user: str = Field(default="alvarez", min_length=3)
    minio_root_password: SecretStr = Field(min_length=8)
    minio_host: str = "127.0.0.1"
    minio_port: int = Field(default=19000, ge=1, le=65535)
    minio_bucket: str = "alvarez"
    runtime_backend: RuntimeBackend = Field(
        default="firecracker",
        validation_alias=AliasChoices("ALVAREZ_RUNTIME_BACKEND", "RUNTIME_BACKEND"),
    )
    server_mode: Literal["all", "control_plane", "worker"] = Field(
        default="all",
        validation_alias="ALVAREZ_SERVER_MODE",
    )
    scheduler_backends: str = Field(
        default="",
        validation_alias="ALVAREZ_SCHEDULER_BACKENDS",
    )
    osworld_strict_offline_index: Path | None = Field(
        default=None, validation_alias="ALVAREZ_OSWORLD_STRICT_OFFLINE_INDEX",
    )
    docker_binary: str = Field(
        default="docker",
        validation_alias=AliasChoices("ALVAREZ_DOCKER_BINARY", "DOCKER_BINARY"),
    )
    emulator_container: str = Field(
        default="androidworld-official", validation_alias=_emulator_env("CONTAINER")
    )
    emulator_url: str = Field(
        default="http://127.0.0.1:5000", validation_alias=_emulator_env("URL")
    )
    emulator_slots: str = Field(
        default="", validation_alias=_emulator_env("SLOTS")
    )
    emulator_grpc_screenshot: bool = Field(
        default=False, validation_alias=_emulator_env("GRPC_SCREENSHOT")
    )
    emulator_golden_reset: bool = Field(
        default=False, validation_alias=_emulator_env("GOLDEN_RESET")
    )
    emulator_template_dir: Path | None = Field(
        default=None, validation_alias=_emulator_env("TEMPLATE_DIR")
    )
    emulator_elastic: bool = Field(default=False, validation_alias=_emulator_env("ELASTIC"))
    emulator_min_warm: int = Field(
        default=2, ge=0, le=MAX_SANDBOXES, validation_alias=_emulator_env("MIN_WARM")
    )
    emulator_max_instances: int = Field(
        default=16, ge=1, le=MAX_SANDBOXES, validation_alias=_emulator_env("MAX_INSTANCES")
    )
    emulator_idle_seconds: float = Field(
        default=300, ge=0, allow_inf_nan=False, validation_alias=_emulator_env("IDLE_SECONDS")
    )
    emulator_start_limit: int = Field(
        default=4, ge=1, le=MAX_SANDBOXES, validation_alias=_emulator_env("START_LIMIT")
    )
    # osworld: one desktop container per episode, driven over the guest's HTTP server.
    # Only set on a separate 2.1 worker. The acceptance file pins its network lane and task ids.
    osworld_v21_root: Path | None = Field(default=None, validation_alias="ALVAREZ_OSWORLD_V21_ROOT")
    osworld_v21_acceptance: Path | None = Field(default=None, validation_alias="ALVAREZ_OSWORLD_V21_ACCEPTANCE")
    osworld_image: str = Field(default="", validation_alias="ALVAREZ_OSWORLD_IMAGE")
    # Pinned upstream checkout with evaluation_examples/examples/<domain>/<id>.json.
    osworld_tasks_dir: Path = Field(
        default=Path("var/osworld/evaluation_examples/examples"),
        validation_alias="ALVAREZ_OSWORLD_TASKS_DIR",
    )
    osworld_port_base: int = Field(default=15000, ge=1, le=65000,
                                   validation_alias="ALVAREZ_OSWORLD_PORT_BASE")
    osworld_screen: str = Field(default="1920x1080", pattern=r"^\d{3,4}x\d{3,4}$",
                                validation_alias="ALVAREZ_OSWORLD_SCREEN")
    osworld_cpus: int = Field(default=4, ge=1, le=64, validation_alias="ALVAREZ_OSWORLD_CPUS")
    osworld_memory: str = Field(default="4g", pattern=r"^\d{1,3}[gGmM]$",
                                validation_alias="ALVAREZ_OSWORLD_MEMORY")
    osworld_shm_size: str = Field(default="2g", pattern=r"^\d{1,3}[gGmM]$",
                                  validation_alias="ALVAREZ_OSWORLD_SHM_SIZE")
    # Pass /dev/kvm through to the container; without it the guest desktop runs under TCG.
    osworld_kvm: bool = Field(default=True, validation_alias="ALVAREZ_OSWORLD_KVM")
    # Ubuntu qcow2 the container boots as /System.qcow2 (upstream xlangai/ubuntu_osworld).
    osworld_vm_image: Path | None = Field(default=None, validation_alias="ALVAREZ_OSWORLD_VM_IMAGE")
    osworld_template_dir: Path | None = Field(default=None, validation_alias="ALVAREZ_OSWORLD_TEMPLATE_DIR")
    osworld_disable_thp: bool = Field(default=False, validation_alias="ALVAREZ_OSWORLD_DISABLE_THP")
    osworld_keep_base_cache: bool = Field(default=False, validation_alias="ALVAREZ_OSWORLD_KEEP_BASE_CACHE")
    osworld_desktop_agent: bool = Field(default=False, validation_alias="ALVAREZ_OSWORLD_DESKTOP_AGENT")
    osworld_desktop_agent_slots: int | None = Field(default=None, ge=1,
                                                   validation_alias="ALVAREZ_OSWORLD_DESKTOP_AGENT_SLOTS")
    osworld_adaptive_settle: bool = Field(default=False, validation_alias="ALVAREZ_OSWORLD_ADAPTIVE_SETTLE")
    # Queue evaluations only. Reference timing is not a claim of full benchmark equivalence.
    osworld_eval_timing: Literal["reference", "fast"] = Field(
        default="reference", validation_alias="ALVAREZ_OSWORLD_EVAL_TIMING"
    )
    osworld_disk_size: str = Field(default="32G", pattern=r"^\d{1,3}[gG]$",
                                   validation_alias="ALVAREZ_OSWORLD_DISK_SIZE")
    # Task fixtures live on huggingface.co. Only those downloads use the proxy: a process-wide
    # HTTP(S)_PROXY would also capture the H800 model endpoint (a pod IP the proxy cannot reach).
    osworld_download_proxy: str = Field(default="", repr=False, validation_alias="ALVAREZ_OSWORLD_DOWNLOAD_PROXY")
    # Optional pinned, offline source for worker-side fixture downloads only.
    osworld_fixture_dir: Path | None = Field(default=None, validation_alias="ALVAREZ_OSWORLD_FIXTURE_DIR")
    # General queue: pin known fixtures locally, without opting into offline-only routing.
    osworld_fixture_cache_dir: Path | None = Field(default=None, validation_alias="ALVAREZ_OSWORLD_FIXTURE_CACHE_DIR")
    # Optional proxy only for package installation during scoring, not for the agent's browser.
    osworld_grading_proxy: str = Field(default="", repr=False, validation_alias="ALVAREZ_OSWORLD_GRADING_PROXY")
    # Passed to selected processes inside the disposable desktop, never to the worker itself.
    osworld_guest_proxy: str = Field(default="", repr=False, validation_alias="ALVAREZ_OSWORLD_GUEST_PROXY")
    osworld_desktop_proxy: bool = Field(default=False, validation_alias="ALVAREZ_OSWORLD_DESKTOP_PROXY")
    osworld_offline_vscode: bool = Field(default=False, validation_alias="ALVAREZ_OSWORLD_OFFLINE_VSCODE")
    docker_startup_timeout_seconds: float = Field(
        default=180.0,
        gt=0,
        le=900,
        validation_alias=AliasChoices("ALVAREZ_DOCKER_STARTUP_TIMEOUT_SECONDS", "DOCKER_STARTUP_TIMEOUT_SECONDS"),
    )
    firecracker_binary: Path = Path("/usr/local/bin/firecracker")
    microvm_kernel_image: Path = Path("./var/microvm/images/vmlinux")
    microvm_rootfs_image: Path = Path("./var/microvm/images/android-rootfs.ext4")
    microvm_state_dir: Path = Path("./var/microvm")
    firecracker_boot_args: str = (
        "console=ttyS0 reboot=k panic=1 pci=off root=/dev/vda "
        "rootfstype=ext4 rootwait rw"
    )
    firecracker_network_enabled: bool = True
    firecracker_network_iface_id: str = "eth0"
    firecracker_network_host_ip: str = "192.168.100.1"
    firecracker_network_prefix_len: int = Field(default=24, ge=1, le=30)
    firecracker_network_sandbox_prefix_len: int = Field(default=30, ge=30, le=30)
    firecracker_template_enabled: bool = True
    firecracker_action_settle_seconds: float = Field(
        default=0.5, ge=0, le=5.0, validation_alias="ALVAREZ_FIRECRACKER_ACTION_SETTLE_SECONDS"
    )
    firecracker_ip_binary: str = "ip"
    guest_adb_port: int = Field(default=5555, ge=1, le=65535)
    guest_screen_bridge_port: int = Field(default=8080, ge=1, le=65535)
    shopping_fixture_url: str = "http://192.168.100.1:18090/shopping/"
    adb_binary: str = "adb"
    adb_serial_prefix: str = "alvarez-"
    # Device display for android_world tasks, "<width>x<height>@<density>". The default matches
    # the official AndroidWorld device (Pixel 6, 1080x2400, 420 dpi). Fixtures keep the image's
    # calibrated 720x1280@320 regardless.
    android_world_screen: str = Field(default="1080x2400@420", pattern=r"^\d{3,4}x\d{3,4}@\d{2,3}$")
    # http: every task infers on its H800 endpoint (evaluation pod, rollout service or online deployment).
    model_backend: str = Field(default="fake_policy", pattern="^(fake_policy|http)$")
    model_request_timeout_seconds: float = Field(default=30.0, gt=0, le=300)
    lifecycle_timeout_seconds: int = Field(default=60, ge=1, le=300)
    lifecycle_command_ttl_seconds: int = Field(default=300, ge=1, le=3600)
    artifact_retention_days: int = Field(default=30, ge=1, le=3650)
    console_password: SecretStr | None = None
    mac_api_token: SecretStr | None = Field(
        default=None, min_length=32, validation_alias="ALVAREZ_MAC_API_TOKEN"
    )
    phone_api_token: SecretStr | None = Field(
        default=None, min_length=32, validation_alias="ALVAREZ_PHONE_API_TOKEN"
    )
    console_host: str = "0.0.0.0"
    console_port: int = Field(default=8600, ge=1, le=65535)
    node_id: str = "node-local"
    node_address: str = ""
    sandbox_capacity: int = Field(default=4, ge=1, le=MAX_SANDBOXES)  # Default; the console may change it.
    fixture_port: int = Field(default=18090, ge=1, le=65535)

    @property
    def scheduler_backend_list(self) -> tuple[str, ...]:
        configured = tuple(
            canonical_backend(backend.strip())
            for backend in self.scheduler_backends.split(",")
            if backend.strip()
        )
        backends = configured or (self.runtime_backend,)
        if any(backend not in {"firecracker", "emulator", "osworld"} for backend in backends):
            raise ValueError("ALVAREZ_SCHEDULER_BACKENDS must contain firecracker, emulator and/or osworld")
        return tuple(dict.fromkeys(backends))

    @property
    def minio_endpoint(self) -> str:
        return f"http://{self.minio_host}:{self.minio_port}"
