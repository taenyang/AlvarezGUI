# 非控制节点：代码、环境和滚动发布

这里的 Worker 指执行沙箱、请求模型、回写轨迹的 CPU/KVM 节点。H800 训练或推理 Pod 使用 Launcher 的独立快照和 GPU 环境，见 [RL](rl.md) 与 [SFT](sft.md)。更新 H800 快照**不会**更新任何沙箱消费者。

## 进程与目录

每个后端独立进程。`ALVAREZ_SERVER_MODE=worker` 禁用调度器，**不禁用 HTTP 服务**。每个进程使用唯一 `NODE_ID`、独立 `CONSOLE_PORT` 和 `FIXTURE_PORT`，只在受限网络开放所需端口。启动入口为工作目录下的 `.venv/bin/python -m alvarezgui.server`，不要用系统 Python。

**2026-12-28 生效：`20261228-em31`**。209、212、213 的三类 Worker 和 215 的 Emulator、OSWorld（共 11 个）通过 `99-em31.conf` 追加 `/home/alvarez-worker-releases/20261228-em31/{fc,em,ow}.env`，均从该发行目录下的 `src` 导入，不再从工作目录或 `strict1` 导入。215 的平台（兼任 Firecracker）与 H800 Launcher 仍用仓库源码，`99-em31.conf` 只覆盖调度后端列表。原解释器、工作目录、素材、模板、严格评测协议、OSWorld 分流和端口不变。查看运行进程的实际导入路径，勿只改下表中的旧目录。

生产库已执行 `031_emulator_runtime.sql`，模拟器任务流为 `alvarez:tasks:emulator`，生命周期流为 `alvarez:lifecycle:emulator:<node_id>`。旧流已排空保留，不再用于接单。不要仅回退一个服务：回滚前先停止接单、排空并备份，协调恢复数据库约束和后端值、控制面、Launcher 与全部 Worker；切换后的新数据不能用旧库直接覆盖。验收、备份摘要与原包清单见 `var/deployments/20261228-em31/`。

以下为原始目录和历次覆盖关系（新增机器使用独立节点 ID 和数据目录）：

| 机器 | systemd 单元 | 工作目录、包来源 | HTTP / Fixture |
|---|---|---|---|
| 209、212、213 | `alvarez-firecracker-worker` | `/home/github/AlvarezGUI`，`var/worker.env`，editable `src` | 28600 / 18090 |
| 209、212、213 | `alvarez-emulator` | `/home/github/AlvarezGUI-emulator`，`var/emulator.env`，`PYTHONPATH` 指向此目录的 `src`；`.venv` 指向同机 Firecracker 虚拟环境 | 8601 / 18092 |
| 215 | `alvarez-emulator` | `/home/github/AlvarezGUI`，`var/emulator.env` + 独立发行包 | 8601 / 18091 |
| 215 | `alvarez-osworld-worker` | `/home/github/AlvarezGUI`，`var/osworld.env` + 独立发行包 | 8602 / 18092 |
| 209、212、213 | `alvarez-osworld-worker` | 工作目录保留 `/home/alvarez-worker-releases/20261226-ow4` 与原 `worker.env`，解释器为 `/home/github/AlvarezGUI-osworld/.venv`；实际代码与素材覆盖见下文 | 8602（回环） / 9803 |

2026-12-27 `strict1` 之后，四台 OSWorld 和 215 Emulator 用 `98-strict1.conf` 追加 `/home/alvarez-worker-releases/20261227-strict1/{ow,em}/strict.env`，从对应的 `{ow,em}/src` 导入。三台远端 Android 仍从上表的双目录导入；只替换 `consumer.py` 和 `policy_output.py`，旧版在同机 `20261227-strict1/{fc,em}/backup/`。215 控制面与 H800 Launcher 从仓库加载，正式评测每步只接收一次模型回答，不纠错重问。恢复旧协议要在全平台空闲时协调回退消费端和推理服务；不能只改一个节点。验收见 `var/deployments/20261227-strict1/complete.json`。

四台 OSWorld Worker 保留 `92-ow7.conf`、`90-ow5.conf`、`91-ow6.conf`；`98-strict1.conf` 仅覆盖代码路径，素材与来宾配置仍来自 `/home/alvarez-worker-releases/20261227-ow7/ow7.env`。209、212、213 使用 `/home/disk2/osworld/offline-1227-v4` 的 274 题白名单，开启 `ALVAREZ_OSWORLD_OFFLINE_VSCODE`。215 使用 `/home/alvarez-datasets/osworld-assets/20261227-static-v3/assets` 作为普通流缓存，开启来宾代理与 GNOME 桌面代理，保留独立判分代理。均为 Reference，不向宿主导出 HTTP 代理变量。

215 控制面 `alvarez-platform` 的 `92-ow8.conf` 将 `ALVAREZ_OSWORLD_STRICT_OFFLINE_INDEX` 固定到 `/home/alvarez-datasets/osworld-assets/20261227-static-v3/assets/tasks.json`。控制面严格分流，Worker 沿用 ow7 素材配置：274 题仅 209/212/213，73 道其余正式题仅 215。控制面日志应出现 `Strict OSWorld routing: 274 offline, 73 general verified tasks`。若回滚分流，先检查全平台空闲（控制面也带 Firecracker），撤回控制面的 `92-ow8.conf`，重载 systemd、重启 `alvarez-platform` 并确认队列、题集及心跳。切换或回滚 Worker 清单前必须同步调整控制面索引，否则可能有题持续等待。

回滚至上版须先排空普通流、专属流和租约，再逐台撤回 `92-ow7.conf`，重载 systemd 并重启 `alvarez-osworld-worker`，核对实际进程回到 ow5 代码和 ow6 素材配置（远端 `offline-1226-v3`、257 题；215 `20261226-static-v2/assets`、无来宾代理）。核对两次心跳和容量后再更新本机素材 `current` 索引；单独修改该链接不会切换服务。

三台远端 OSWorld 的只读盘和各自模板在 `/home/disk1/osworld`，状态、离线素材和验收报告在 `/home/disk2/osworld`。端口从 9300 起，避开远端临时端口范围。维护前检查 [离线分流](osworld.md#配置) 的专属流、普通流和数据库租约；不要将仅供验证用的 `audit/preflight.env` 当正式配置。

215 的 Firecracker 由 `alvarez-platform` 兼任，发布时单独核对，不要重启它来替代其他 Worker 的重启。215 的两个独立包通过各自 systemd drop-in `80-worker-release.conf` 追加 `EnvironmentFile` 覆盖 `PYTHONPATH`，运行包位于 `/home/alvarez-worker-releases/<发布号>/{em,ow}/src`。不能只看 `var/*.env`；以运行中进程为准。远端 Emulator 的状态目录另设为 `/home/github/AlvarezGUI-emulator-var`。普通节点的发布、模板、缓存、日志都放在 `/home`。

## 必须部署什么

**新机器**从经过验证的同一版本构建完整应用包（`src/alvarezgui`，含子模块、JSON、`console/` 静态资源；Shopping 还要 `fixtures/shopping/`）。当前 [server.py](../src/alvarezgui/server.py) 顶层导入 `app`、`console_store`、`scheduler`，`worker` 模式仍调用 `create_app`。只复制 `consumer.py` 或 `node_agent/` 不能独立运行。没有必要启动第二个控制面、数据库、Launcher、训练进程或本地模型服务；不需要 GPU、模型权重、全量数据集、CFS 挂载或 Kubernetes 凭据。数据库迁移由控制面统一执行。

**已有发行包增量升级**须先比较差异并保留后端特有改动，不将开发目录整树覆盖到线上。以下为这次采样协议的更新集合（相对 `src/alvarezgui/`，不是全新安装包）：

- `server.py`、`config.py`、`db.py`、`queue.py`、`artifacts.py`：启动、心跳、存储和消息流。
- `consumer.py`、`task_store.py`、`model.py`、`model_http.py`：任务上下文、端点归属、请求、成功/非法动作响应与步骤持久化必须兼容。先确认数据库有 `model_deployments.rsi_owner`。不要回退到同版本的其他实验服务。
- `action.py`、`policy_output.py`、`working_memory.py`：坐标与动作格式、历史窗口、记忆协议。
- `node_agent/` 下所有 `.py` 和 `.json`，以及 `rsi_policy.py`、`rsi_policy.json`：Runtime、题目清单、判分、模板、弹性池和本机 Teacher Broker。不能因只启动 Android 就删除 OSWorld 模块，`consumer.py` 直接导入了 `OsworldRuntime`。
- 若这次改动还触及上面模块以外的导入或应用启动依赖，也要一起构建、测试。不要同步 `.env`、数据目录、虚拟环境、`__pycache__` 或其他主机的密钥。

## 环境清单

- Linux，Python 3.12（当前 3.12.8）。按 [README](../README.md) 在新环境安装 `pyproject.toml` 所列项目基础包，确认 `python-multipart`、`requests`、Pillow 可用；**另装后端依赖**。不应假定 `uv.lock` 是完整启动环境。`requests` 是 OSWorld 模块直接导入的基础依赖。用与服务相同的解释器、目录和 `PYTHONPATH` 做导入检查；不要在共享虚拟环境在线执行会删除额外包的同步。
- `ALVAREZ_SERVER_MODE=worker`、`RUNTIME_BACKEND` 或 `ALVAREZ_RUNTIME_BACKEND`、`NODE_ID`、`NODE_ADDRESS`、`ALVAREZ_DATA_DIR`、`MODEL_BACKEND=http`、`SANDBOX_CAPACITY`。当前共享服务：PostgreSQL `10.41.51.215:15432`、Redis `10.41.51.215:16379`、MinIO `10.41.51.215:19000`，以及动态分配的模型 HTTP 端点。配置对应的主机、端口、库、桶与授权，不能使用回环默认地址。密码、MinIO 凭据和 `CONSOLE_PASSWORD` 由本机受限环境文件提供；不要打印进程完整环境。确认普通内网流量不经过公网代理。
- Android 两种后端：固定兼容的 `android_world`（现从 `/home/github/android_world` 导入）、`android_env` 及其依赖；核验 `numpy`、`Pillow`、`pydub`、`imageio-ffmpeg`、`grpcio`。三台现场版本分别为 1.26.3、12.2.0、0.25.1、0.7.0、1.85.4，作为排查基线，不是所有后端的统一版本约束。
- [Firecracker](sandbox.md#firecracker)：`/dev/kvm`、运行权限、`dm_snapshot`、loop 设备、`dmsetup`、`ip`、`iptables`/conntrack、可用网段、ADB、Firecracker 二进制、匹配的 kernel/rootfs 和启动模板。现场 `MICROVM_STATE_DIR` 位于 `var/microvm`，`ADB_BINARY` 为其下的 `adb-host-wrapper`，依赖相应的 ADB 宿主运行环境，不能只检查 `which adb`。
- [Emulator](sandbox.md#弹性-emulator-设备池可选默认关闭)：Docker、KVM、`androidworld-ipv6`、官方镜像、Golden Reset 和匹配的 AVD COW 模板。静态槽位和弹性池二选一。弹性池由本机唯一 Worker 管理；Teacher Broker 在该进程 `ALVAREZ_DATA_DIR` 下监听 `rsi-emulator.sock`，不跨主机共享。核验预热、容量和模板 manifest。
- [OSWorld](osworld.md#配置)：固定可信 checkout、Ubuntu qcow2、Docker 镜像、KVM、桌面任务目录和对应的控制器/判分依赖。独立核验 `ALVAREZ_OSWORLD_EVAL_TIMING`，必要时指定兼容的 `PLAYWRIGHT_NODEJS_PATH`。

## 控制机截图回收（不在 Worker 上跑）

`alvarez-artifact-gc.timer` 每天 03:30 起随机延迟最多 15 分钟。预演需在控制机仓库根目录，使用与服务相同的 `var/platform.env` 和项目虚拟环境，运行 `.venv/bin/python -m alvarezgui.artifact_maintenance gc --dry-run`。默认保留 30 天，只处理 `screenshots/sandbox_task_<32 位十六进制 ID>/<SHA256>-<UUID>.png`。不删除迁移对象、非标准键、本地图片或备份。`referenced` 为在线库命中，`external` 为外部保护，`unmanaged` 为未纳管，`candidates` 为通过初筛的对象，并非已删除数量。

- 依赖生产库迁移 026、同端点的 `alvarez_test` 只读访问、可用的 `pg_restore`（或本机 `alvarezgui-postgres-1` 容器）和 `zstd`。检查 `ALVAREZ_DATA_DIR`（含 `backups`）、`ALVAREZ_GC_HOME`（默认 `/home`）下的 `alvarez-{archives,datasets,h800-stage-data,worker-releases}` 及 `ALVAREZ_CFS_ROOT` 下的 `alvarez-{data,archives,runs,serving,checkpoints,merges}`。根目录缺失、解码或读取失败时停止，不要建空目录绕过。
- 按 [扫描规则](../src/alvarezgui/screenshot_roots.py) 检查清单、日志、COPY、PostgreSQL 转储和压缩归档。保留独立文件名引用，命中截图或运行目录时保留整个沙箱。目录软链接不跟随，嵌套压缩包、其他库和私有格式中的引用需另存为受扫描的 JSONL 清单。外部发布不受生产库写入保护：归档、恢复、迁移或生成新引用期间须避开回收窗口，确认服务已退出后再切换文件。
- `--apply` 在生产库写入保护下按 ETag 条件删除。LIST 和 HEAD 的时间均需过期，HEAD 仅接受相同时间或截去小数的整秒，大小和 ETag 必须一致。查看 `journalctl -u alvarez-artifact-gc.service` 中的 `changed`、`busy`、`active`、`errors` 和服务退出码；不要直接清理 MinIO 数据目录。

## 发布验收和回滚

1. 按数据库新鲜心跳和 systemd 枚举所有可能接单的进程，不按物理机器数推断。先检查待部署文件及其哈希，备份上一个运行包、原有 `node_agent/` 和环境覆盖关系，在独立目录预发布。不要直接覆盖仍在执行任务的代码。
2. 用服务环境测试 `Settings()`、`runtime_from_settings`、`create_app`，验证 Redis `PING`、只读查询 `TaskStore.get_execution_context` 和真实后端依赖导入。这里不调用 `pool.start()` 或 `start_worker()`，避免接管设备。
3. 确认无新调度、队列无积压/未确认消息、无在途任务和租约。Teacher Broker 不一定写入 `sandbox_leases`，还要核对录制进程、池的 `active`、`waiting`、`teacher_waiting` 和本机日志；不能只靠 `active` 持续时间判定孤儿。无法确认就暂停发布。按节点逐个切换、重启，上一台验收后再切下一台。
4. 对比重启前后 `MainPID`，验证 HTTP 端口、日志、`nodes.last_heartbeat_at` 晚于本次启动、后端和容量正确，弹性池预热恢复。只读取必要环境字段，例如：

   ```sh
   unit=alvarez-emulator
   pid=$(systemctl show "$unit" -p MainPID | cut -d= -f2)
   test "$pid" -gt 0 && readlink -f "/proc/$pid/cwd"
   tr '\0' '\n' < "/proc/$pid/environ" | grep -E '^(PYTHONPATH|NODE_ID|RUNTIME_BACKEND|ALVAREZ_RUNTIME_BACKEND)='
   ```

5. 在相同目录和导入路径验证实际模块 `__file__`、更新清单哈希。用模拟 HTTP 正常响应和 400 非法动作响应验证 `InferenceRequest.trace_rollout=True` 被发出、`rollout_trace`（含 `route_key`）两边都能保留。此项不是 GPU 端到端测试。正式 R³ 实验前还要验证本 run 的 SGLang 开关、采样步记录、入训行及路由文件一一对应；任何节点不兼容均不提交。评测则确认不请求训练 Trace。
6. 失败时先停止后续发布。确保无在途任务，再恢复上一版包或撤回本次的 systemd 覆盖、`daemon-reload` 并重启对应单元。重新核验进程、端口和心跳；只恢复磁盘文件不算回滚完成。
