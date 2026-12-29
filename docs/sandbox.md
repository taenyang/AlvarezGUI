# Sandbox：运行环境、调度与运维

**Sandbox 是一次交互独占的设备环境**。它可能是 Android microVM、官方 Android Emulator 的一个槽位，或 Docker 内的 Ubuntu/QEMU 桌面。`sandbox_id` 是这次使用的标识，不等于容器名、物理主机、模型 Pod 或可跨进程恢复的设备句柄。

- [选后端](#选后端) · [节点配置](#节点配置) · [任务与租约](#任务与租约) · [生命周期接口](#生命周期接口)
- [Firecracker](#firecracker) · [Emulator](#emulator) · [OSWorld](#osworld)
- [手动交互与教师录制](#手动交互与教师录制) · [验收与排障](#验收与排障)

本文讲节点共用的契约和 Android 设备池。首次安装先完成 [控制面与存储初始化](../README.md#快速开始)。[Firecracker](#firecracker) 一节介绍节点配置与模板预检，[OSWorld 专题](osworld.md) 说明桌面配置、判分和差分测试。

## 选后端

| `runtime_backend` | 对象与资源 | 任务范围 | 模型等待时 | 中途快照 |
|---|---|---|---|---|
| `firecracker` | 每次一台 KVM microVM；2 vCPU、2 GiB，独立 COW 盘与网络命名空间 | Android fixtures，95 道操作题 + 7 道 no-op | 暂停，回复后恢复 | 支持 `snapshot_stop` / `restore` |
| `emulator` | 官方 Emulator 容器，静态或弹性槽位，一槽一题 | 14 道依赖虚拟相机、SMS、无线电或指定 App 的题 | 暂停当前设备，不释放槽位 | 不支持；Golden Reset 只还原干净起点 |
| `osworld` | 每题独立容器和 Ubuntu 虚拟机；默认 4 CPU、4g 内存 | `osworld:<domain>/<example_id>` | Reference 评测不暂停；Fast 队列任务暂停 | 不支持；QEMU 模板仅加速新建 |

上表指队列 Worker 的默认推理路径。`auto` 只用于评测请求；`mixed` 只用于跨后端的评测汇总。旧的 `docker`（Redroid）和 `fake` 不能作为节点后端，`fake_policy` 也不会虚拟出一台设备。Emulator 和 OSWorld 在节点表中同属 `docker` 角色，但不能互借容量。

| 入口 | 谁选后端 | 是否使用调度队列和数据库租约 |
|---|---|---|
| 手动评测、训练后评测 | `EvaluationRequest.backend_for` 逐题决定；指定不匹配的手动评测后端会被拒绝 | 是 |
| 独立 `POST /api/v1/tasks` | 调用方选择一个实际后端，默认 Firecracker | 是 |
| 在线 RL rollout | 训练 run 固定一个后端；训练池需与之匹配 | 是 |
| Device Lab | 手机默认 Emulator，可选 Firecracker；电脑 OSWorld | 否，本地会话 |
| RSI 录制 | `runtime_for_task`；本机 Firecracker 或同机弹性池的教师连接 | 否，不产生普通评测租约 |

AndroidWorld 的 `app_image` 是任务标识，不是要拉取的 Docker 镜像。比如 `android_world:ExpenseDeleteSingle:1000000` 走 Firecracker，而 `android_world:OpenAppTaskEval:1000000` 走 Emulator（这道题需要相机）。不要从名字猜路由，尤其是 `Verify` 和无线开关题。可在干净的项目环境离线查看：

```bash
.venv/bin/python - <<'PY'
from collections import Counter
from alvarezgui.node_agent.android_world_tasks import TASK_SETS, DOCKER_TASKS, runtime_for_task
for key, spec in TASK_SETS.items():
    print(key, Counter(runtime_for_task(t['app_image'].split(':')[1]) for t in spec['tasks']))
print('Emulator:', sorted(DOCKER_TASKS))
PY
```

正式评测预期 `firecracker=102`、`emulator=14`。平台为正式评测固定题面 seed `1000000`；`seed=0` 和后续 trial 编号控制采样重跑，两者不能混用。详见 [README 评测口径](../README.md#评测口径)。

## 节点配置

每个进程从仓库根目录运行 `.venv/bin/python -m alvarezgui.server`。配置示例是 **dotenv / systemd EnvironmentFile 片段**，并非在终端粘贴后自动导出的 shell 命令。服务入口只自动读取当前目录 `.env` 与进程环境；单独的 Worker 文件由服务管理器注入。不要让多个进程各自使用不同的数据库或 MinIO 桶。

| 配置 | 默认 / 约束 | 说明 |
|---|---|---|
| `ALVAREZ_SERVER_MODE` | 代码默认 `all` | `all` 兼任 Scheduler 与一个本地 Worker；`control_plane` 不建 Runtime；`worker` 不启动 Scheduler，仍运行 HTTP 服务 |
| `ALVAREZ_SCHEDULER_BACKENDS` | 空时仅本进程 backend | 控制面可设 `firecracker,emulator,osworld`，按逗号分隔 |
| `ALVAREZ_RUNTIME_BACKEND` | 旧别名 `RUNTIME_BACKEND`，默认 `firecracker` | 一个进程一种，避免两种名字写冲突值 |
| `NODE_ID`、`NODE_ADDRESS` | `node-local`、空 | 全平台唯一、稳定的 Worker 标识和展示地址；同一台主机上不同 Worker 也必须区分 |
| `ALVAREZ_DATA_DIR` | `./var` | 节点本地状态与截图暂存。生产运行资产放 `/home`；Firecracker 的 `MICROVM_STATE_DIR` 等路径需要另配 |
| `CONSOLE_HOST`、`CONSOLE_PORT`、`FIXTURE_PORT` | 代码默认 `0.0.0.0:8600`、`18090` | 每个 Worker 也启动 fixture HTTP 服务；同机每个进程使用不同端口。所有服务都要求 `CONSOLE_PASSWORD` |
| `MODEL_BACKEND` | `fake_policy` 或 `http` | 真实 Worker 用 `http`。有任务 endpoint 时优先调用它；无 endpoint 的固定策略仅用来测试环境 |
| `MODEL_REQUEST_TIMEOUT_SECONDS` | 30 秒，最大 300 | 单次模型请求超时；不是模型重新就绪的总等待时间 |
| `ALVAREZ_DOCKER_STARTUP_TIMEOUT_SECONDS` | 180 秒，最大 900 | Emulator 来宾就绪超时，OSWorld 的就绪与 API 预算 |
| `SANDBOX_CAPACITY` | 4，范围 1–64 | 初始任务并发，不是预分配数量。不要超过实际端口、槽位或设备资源 |

共享服务使用 `POSTGRES_HOST/PORT`、`REDIS_HOST/PORT`、`MINIO_HOST/PORT/BUCKET` 及相应凭据（如 `POSTGRES_HOST` 和 `POSTGRES_PORT` 是两个字段）。Worker 片段与 `.env.example` 组合时应覆盖其中的 `ALVAREZ_SERVER_MODE=control_plane`。先确认 Worker 能直连模型 endpoint，并能写入 MinIO。Compose 默认仅本机绑定；跨机部署使用受限内网与访问控制，不要直接对公网开放 Redis、Docker、ADB、设备 HTTP、模型或控制台端口。

**心跳与容量**：Worker 每 10 秒上报 CPU、内存、磁盘、KVM、实际后端与 `resources.sandbox_ceiling`。超过三个心跳周期未更新标为 `UNREACHABLE`。Scheduler 只累加同后端 `READY` 节点的有效并发，减去该后端活动任务；满载时任务留在 `QUEUED`，并非丢失。

- 估算上限取平台、CPU、内存和地址/实例约束的最小值；显式初始并发可把上报上限抬高，**不会**增加实际资源。多 Worker 共用一台机器时，宿主机资源会分别上报，不要重复分配。
- 在「资源总览」修改，或 `PUT /api/v1/nodes/{node_id}/limits` 发送 `{"sandboxes":2}`；范围为 1 到该节点上报的 `max_sandboxes`，不能用 0 停机。DB 中 `nodes.limits` 持久覆盖初始容量，下次心跳同步给 Consumer、弹性池或桌面端口池。缩容不强杀在途任务。
- `GET /api/v1/overview` 看节点和队列，`GET /api/v1/sandboxes?node_id=...` 看租约关联的任务。远程 `state=REMOTE, healthy=null` 表示当前进程没有句柄，不表示机器故障。`GET /api/v1/catalog` 的 `runtime_capabilities` 只描述本地 Runtime。

## 任务与租约

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant Q as Redis Streams
    participant W as Consumer
    participant D as PostgreSQL
    participant A as Sandbox
    participant M as Model
    S->>D: QUEUED → ALLOCATING
    S->>Q: task_id + episode_id
    Q->>W: 按 backend 消费
    W->>A: create / initialize_task
    W->>D: RUNNING_ENV，登记 sandbox 和 lease
    loop 每个模型步
        W->>D: 检查状态与续租
        W->>A: observe
        W->>D: WAITING_MODEL
        W->>M: 截图、题面、历史、动作空间
        M-->>W: 单个 JSON 动作
        W->>D: 校验租约，回到 RUNNING_ENV
        W->>A: execute
        W->>D: 写入已上传截图的 URI、动作、模型输出和奖励
    end
    W->>A: destroy 或归还独占槽位
    W->>Q: ACK
```

1. **分配**：Scheduler 认领 DB 中可运行的任务，发布到 `alvarez:tasks:<backend>`，消息不携带设备或租约。评测和在线训练可能先等模型 endpoint。Consumer 有空位才读或认领消息，复查任务、episode、状态和后端，避免旧消息启动重复设备。
2. **初始化**：创建 `sandbox_<task_id>`，初始化环境及实际题面，成功后写入运行状态和 `sandbox_leases`。因此初始化中的设备可能已占用资源但尚未出现在租约列表。分配失败先清理设备，再记录错误。Scheduler 回收过期租约及长时间未更新的 `ALLOCATING`（默认 5 分钟），Consumer 跟踪分配中的任务以减少误回收。
3. **推理**：服务入口设置租约 TTL 为 `MODEL_REQUEST_TIMEOUT_SECONDS + 120` 秒（默认 150）。在步骤及模型调用边界续租、校验。通常暂停来宾，Reference 桌面评测除外；暂停仍占并发。模型服务暂不可用时每 10 秒检查，最长约 1,800 秒，等待 Launcher 重新发布 endpoint；这不是重新执行已提交动作。
4. **动作**：输出先按 [policy_output.py](../src/alvarezgui/policy_output.py) 解析，再按 [action.py](../src/alvarezgui/action.py) 校验。正式队列评测不提供格式提示或额外回答机会。首次无效时保存原始输出及 `invalid_output` 占位动作，不在设备上执行占位终止；被运行时判为无效的动作也记策略错误。
5. **记录与结束**：持久化动作前截图，`done` 时尽量再取一张末帧。末帧采集失败不撤销已得判分，截图存储失败则属于基础设施错误。常规结束清理租约和 sandbox；取消由 Worker 清理。`error` 的自动补跑是新尝试，不是恢复旧 VM。

### 动作和评分

| 约束 | Android | Linux 桌面 |
|---|---|---|
| 输出格式 | `action-v1`、`thought-action-v1`、`thought-memory-action-v2` | `desktop-action-v1`、`desktop-thought-action-v1` |
| 共同动作 | `tap`、`swipe`、`text`、`enter`、`wait`、`terminate` | 同左；`tap` 为左键、`swipe` 为左键拖动 |
| 专用动作 | `back`、`home`、`long_press` | `double_click`、`right_click`、`scroll`、`hotkey`、`infeasible` |
| 终止 | AndroidWorld 用 `terminate` 调用任务判分，问答用 `answer` | `terminate` 对应 DONE，`infeasible` 对应 FAIL；最后一个合法动作达到上限也判一次 |

归一化坐标在整个画面上取 `0..999`，由 Runtime 转为像素；不传绝对坐标。`swipe` 用 `x1/y1/x2/y2`，`wait` 的 `duration_ms` 为 1–120000，桌面 `scroll.dy` 正数向下。模型的 `thought` 保留在历史中，不作为设备指令执行。[记忆版](sft.md#android-增量记忆协议)的 `memory_update` 也不传给设备，Worker 将执行后的 `memory_after` 与本步记录一起保存。教师的 AndroidWorld 终止另要求 `reason="done"`。

AndroidWorld 默认 `ANDROID_WORLD_SCREEN=1080x2400@420`，Android fixtures 为 `720x1280@320`。启动任务时通常预打开首个 App，`OpenAppTaskEval` 等有例外；这和上游统一从主屏起步不同。Firecracker 本地调用上游 evaluator；Emulator 通过官方任务 HTTP 服务初始化、获取题面、取分和 teardown。原始浮点 `total` 大于等于 1 才标记成功；未显式终止就耗尽步数不自动补做 AndroidWorld 判分。桌面覆盖与均分另见 [判分规则](osworld.md#评测时序与判分)。

## 生命周期接口

普通用户优先通过控制台取消任务或销毁设备。以下内部接口用于协调掌握租约的管理程序，不是暂停训练实验的接口。手动干预正在执行的 Consumer 可能导致动作失败，暂停不冻结租约时钟，也不会令调度器停止推进。

| 方法与路径 | 语义 |
|---|---|
| `POST /api/v1/tasks/{task_id}/cancel` | 带 `{"reason":"operator_cancel"}` 取消任务，Worker 回收设备 |
| `POST /api/v1/sandboxes/{sandbox_id}/destroy` | 控制台通过取消关联任务请求销毁，不等于同步调用虚拟机管理器 |
| `POST /internal/v1/sandboxes/{sandbox_id}/lifecycle` | 请求 `lease_id` 与 `operation`，可选 `pause`、`resume`、`snapshot_stop`、`restore`、`destroy`；恢复另需 `snapshot_id` |
| `GET /internal/v1/sandboxes/{sandbox_id}/lifecycle/{command_id}` | 查询远程生命周期命令；本机直接执行没有远程命令号 |
| `POST /internal/v1/sandboxes/{sandbox_id}/heartbeat` | 维护有效租约的专用入口，`lease_id` 与可选 `ttl_seconds`（默认 120，1–3600） |

例如同一台 Firecracker 的两次独立调用：先发送 `{"operation":"snapshot_stop","lease_id":"<当前租约>"}`，保留返回的快照 ID；确认仍持有租约后发送 `{"operation":"restore","lease_id":"<当前租约>","snapshot_id":"<返回值>"}`。`snapshot_stop` 会先暂停再做 Full 快照并停止进程。只能恢复该 sandbox 的最新快照；不能用其他 sandbox 的快照迁移设备。

- 控制面验证租约，本地直接调用；远端发往 `alvarez:lifecycle:<backend>:<node_id>`，由属主再校验租约、节点、后端及截止时间。`LIFECYCLE_TIMEOUT_SECONDS=60` 是 HTTP 等待时间，`LIFECYCLE_COMMAND_TTL_SECONDS=300` 是命令执行资格，**不延长租约**。
- 远端返回 504 时先取 `detail.command_id` 查询，不要直接重发。`PENDING` 等待执行，`STARTED` 不代表成功，`EXPIRED` 表示未启动且已过期，`COMPLETED` 还需检查 `result.ok`。缺少快照 ID 返回 422，状态冲突、过期租约或不支持快照一般返回 409，找不到设备、快照或命令为 404。
- Worker 按 Stream 取得 PostgreSQL 事务咨询锁，优先认领空闲满 1 秒的 pending 命令，不越过未处理请求。执行结果先缓存再回复、ACK；请求和结果各保留 24 小时，回复队列 60 秒，空闲命令流在两倍命令 TTL 后过期。已开始但无结果的快照操作重投时返回冲突，需要人工核对。
- **不保证恰好执行一次**。动作副作用和 Redis 日志不在同一事务。Worker 重启可回放缓存结果，不能接管旧进程的 Runtime 句柄。别把 AOF、平台租约或模板当成在途任务的持久存档。

## Firecracker

适合普通 AndroidWorld 题和内置 Settings / Shopping 冒烟。需 Linux、KVM、root 权限、`dm_snapshot`、`losetup`、`dmsetup`、`ip`、`iptables`（conntrack）、ADB、Firecracker 二进制、匹配的内核和带 ADB/截图桥的 Android rootfs。真实任务另需 `android_world`、`android_env`、NumPy、`imageio-ffmpeg`、`pydub` 等上游依赖，以及镜像内配套 App。示例是单独 Worker，沿用共享存储和认证设置：

```dotenv
ALVAREZ_SERVER_MODE=worker
ALVAREZ_RUNTIME_BACKEND=firecracker
NODE_ID=fc-example
CONSOLE_PORT=8610
FIXTURE_PORT=18090
MODEL_BACKEND=http
SANDBOX_CAPACITY=2
FIRECRACKER_BINARY=/usr/local/bin/firecracker
MICROVM_STATE_DIR=/home/github/AlvarezGUI/var/microvm
MICROVM_KERNEL_IMAGE=/home/github/AlvarezGUI/var/microvm/images/vmlinux
MICROVM_ROOTFS_IMAGE=/home/github/AlvarezGUI/var/microvm/images/android-rootfs.ext4
FIRECRACKER_NETWORK_ENABLED=true
FIRECRACKER_TEMPLATE_ENABLED=true
ALVAREZ_FIRECRACKER_ACTION_SETTLE_SECONDS=0.5
```

Firecracker 的 AndroidWorld 任务在成功发送输入后默认等 500 ms，再返回给调用方，避免下一帧仍显示操作前的界面。`wait` 只等指定时长，`terminate` 直接判分。该配置单位为秒，范围 0–5，设为 0 可关闭；不影响内置冒烟任务或 Emulator。修改后重启对应 Worker，并保持评测节点配置一致。

默认地址池 `192.168.100.0/24` 每台使用一个 `/30`，末段保留给构建器，不能和内部 `192.168.250.0/30` 或主机其他路由冲突。更改 `FIXTURE_PORT` 时同步修改 `SHOPPING_FIXTURE_URL` 的端口。Device Lab APK 还要求本节点的 `CONSOLE_PORT` 可由 veth 侧访问；仅回环监听的控制台不满足。仅在受限网络开放所需服务。

有可用 AndroidWorld 镜像后，可以先做单题冷启动预检，再构建启动模板。`--env-file` 指向本机真实 Worker 文件，输出报告必须是新路径；示例使用上面的根盘布局。

```bash
.venv/bin/python scripts/check_android_world_eval.py --env-file var/worker.env \
  --rootfs var/microvm/images/android-rootfs.ext4 --task ExpenseDeleteSingle \
  --output var/fc-expense-check.jsonl
.venv/bin/python scripts/build_firecracker_template.py --env-file var/worker.env
```

预检直接终止，验证初始化、截图与判分可达，预期 `stage=passed` 通常意味着**初始得 0 分**，不是模型成功。模板不存在或 ID 不匹配就冷启动；加载阶段失败则清理、冷启一次并在本进程跳过坏模板。镜像和模板不要原地覆盖。变更前先排空节点，回滚时恢复原配置和对应的不可变镜像。

## Emulator

需要 Docker、KVM、官方 AndroidWorld 任务服务镜像、配套 Python `android_world` 注册表以及 Pillow。用隔离的虚拟 Android 设备，不能套用物理手机。以下三种配置选一种：已有普通静态槽位、绑定 Golden 的静态槽位、基于 COW Golden 的弹性池。**设备题 RSI 借用只支持第三种**。

### 静态槽位

14 道 Camera/SMS/无线电题使用独立的 Emulator Worker。下面以单个 Worker 管理两个实例为例：

```dotenv
ALVAREZ_SERVER_MODE=worker
ALVAREZ_RUNTIME_BACKEND=emulator
NODE_ID=node-emulator-example
MODEL_BACKEND=http
CONSOLE_PORT=8601
FIXTURE_PORT=18091
ALVAREZ_EMULATOR_SLOTS=androidworld-official=http://127.0.0.1:5000,androidworld-official-2=http://127.0.0.1:5001
SANDBOX_CAPACITY=2
```

主控制面 8600 配置 `ALVAREZ_SCHEDULER_BACKENDS=firecracker,emulator,osworld` 并作为唯一控制台，8601 为 Worker 的 HTTP 入口。每台主机只运行一个 pool worker，由它管理多个 Emulator slot；单实例可省略 `ALVAREZ_EMULATOR_SLOTS`，继续使用 `ALVAREZ_EMULATOR_CONTAINER/URL`。控制台 capacity 可在 1 到实际 slot 数之间调整。`create()` 分配空闲 slot、`destroy()` teardown 后释放，模型推理只 pause/resume 当前 sandbox 的容器。该 backend 复用已配置的官方容器，不负责构建镜像；IPv6 网络、UIAUTOMATOR 和 SMS role 的配置记录见 `WORKLOG.md` 12-10。

Emulator 总并发为各可用 Worker 的有效容量之和。Scheduler 按节点实际 backend 过滤容量，OSWorld 槽位不会计入 Emulator。扩容先增加容器/AVD/slot，再把该主机 capacity 调到不超过 slot 数。多机部署要求每台主机有 KVM、独立代码/数据目录和唯一 `NODE_ID`，共享 PostgreSQL/Redis/MinIO。

### 截图、反馈与判分

`ALVAREZ_EMULATOR_GRPC_SCREENSHOT=true` 可选用 Emulator 原生 PNG 截图（默认关闭）。宿主机 Worker 必须能访问容器唯一的 Docker bridge IPv4，需安装 AndroidEnv 的 gRPC 客户端。无需发布未鉴权的 8554 端口；仅在可信隔离网络中使用。初始画面以及 Home / Back 后会先丢弃一张 ADB 过渡帧，再取 gRPC 截图，因此首步和切屏可能更慢。启动失败、超时或帧格式错误时本次 episode 改回 ADB；动作和官方判分通道不变。槽位分配检查 HTTP 和 ADB 开机状态，任务初始化检查实际截图尺寸。清理失败的槽位冷却后必须先重试清理，再接收新题；记录仅在当前 Worker 进程内有效。

**隔离压测**：用 `scripts/bench_emulator.py` 指定独立的已配置实验容器，不能和 Worker 共用。容器创建时加 `--label alvarez.experiment=docker-emulator-pilot` 并将 5000 仅映射到宿主机回环地址。脚本会变更测试设备状态，结束后暂停容器。以下两次分别对同一组实例跑 ADB 和 gRPC，后者一旦降级即报错：

```bash
.venv/bin/python scripts/bench_emulator.py --transport adb --steps 10 bench-1 bench-2
.venv/bin/python scripts/bench_emulator.py --transport grpc --steps 10 bench-1 bench-2
```

默认用 `SimpleSmsSend` 的空列表点击，不发短信。`step` 包含截图、前台包名、暂停、恢复和点击，不含模型、数据库、截图上传或启动/判分。`capture` 还包括首帧和结束截图，以及未被其他工作抵消的动作后等待。`episode_batch_cpu_s` 是整批容器 CPU 秒（包含初始化、判分、清理）；`paused_pss_mib` 是各容器暂停后的进程 PSS。此基准只测环境，不能当作模型成绩。

**动作反馈与判分**：Emulator 的 AndroidWorld 任务在动作返回后按剩余时间等待，再取下一张 ADB 或 gRPC 截图。普通输入 300 ms，滑动 450 ms，Home/Back 1250 ms；上次观测前台为设置、System UI 或无前台包时，点击/长按等待 2 秒（通知栏可能没有前台包）。相机前台点击/长按后，若很快 `terminate`，会等到相机累计有 9 秒运行时间再调用一次官方判分。已用的截图、显式 `wait`、数据持久化时间计入等待，设备暂停时间不计入。该策略不检查任务答案，不轮询得分，也不保证所有设备在时限内完成保存。

Camera2 初始启动还需确认快门控件已启用且可点击（最多 3 次 UI 层级检查，单次不超过 15 秒，总预算为 30 秒和 Runtime API 超时中较小者）。日志按 sandbox 记录控件读取失败类型、重试次数和首帧绘制耗时，不记录 XML 内容。首帧按控件边界检查 API 33 快门图标是否实际绘制（需 Pillow），未出现时只重取截图，最多 3 帧；不重放动作，不检查相册，仍未就绪则报环境错误。官方任务服务器每次请求使用独立连接，避免复用设备冻结前的空闲连接；即使是 GET，断连后也不自动重放有副作用的任务请求。

用独立 Golden AVD 复验，输出目录必须不存在。`--delays` 指额外的动作后等待（毫秒），不含 Runtime 自身等待；两组均做暂停/不暂停对照，非模型评测。

```bash
.venv/bin/python scripts/audit_emulator_feedback.py --output var/feedback-radio --tasks wifi bluetooth --delays 0 100 300
.venv/bin/python scripts/audit_emulator_feedback.py --output var/feedback-photo --early-photo --delays 0 1000 2000 0 300 0 --seed 1000004
```

另用 `.venv/bin/python scripts/bench_emulator_feedback.py --output var/feedback-mixed --rounds 3` 验证 8 台独立模拟器并发的动作反馈。每轮同步执行拍照×2、WiFi×2、蓝牙通知栏×2、录像和模拟短信发送；脚本预先打开目标页面、填入合成短信，仅在模拟器内点击。各回合只调用一次官方判分，记录截图哈希、开关区域与末帧的差值、媒体库状态和设备 PSS。`report.jsonl` 中 `failed` 包括环境错误、判分失败和反馈不符合预期；准备阶段仅对无法读取的 UI XML 最多重试两次，不重放动作。此脚本衡量功能正确性，纯交互吞吐用 `scripts/bench_emulator_pool.py` 单独测量。

### Golden AVD（可选，默认关闭）

适用本机 KVM、已有 `androidworld-ipv6` 网络和 `android_world:runtime` 镜像（Pixel_6_API_33）。在目标节点用相同的本地镜像创建独立槽位，不要在旧池上直接打开开关。模板包含设备内存和应用存储，放在私有目录，不上传、不写入 Git，使用期间不要更改、移动或删除。完整模板和转换后的共享模板各约 4.8 GiB；旧格式每槽复制完整 AVD，增量格式每槽初始私有 AVD 约 445 MiB，均要预留后续写入空间。

```bash
# 目标目录必须不存在，已有完整模板可跳过第一步。
.venv/bin/python scripts/build_emulator_template.py var/golden-avd-v1
.venv/bin/python scripts/build_emulator_template.py var/golden-avd-cow-v1 --from-full var/golden-avd-v1
.venv/bin/python scripts/build_emulator_template.py var/golden-avd-cow-v1 --create-slot aw-golden-1 --port 5100
```

转换通过镜像内的 `qemu-img convert -l alvarez_clean_v1` 导出与内存快照同时刻的用户盘，不能直接用退出时的磁盘顶层。模板以只读方式挂载，容器创建私有 QCOW2 写层和同名内部快照，独立复制含虚拟机状态的 cache 盘、加密盘和配置。共用 `ram.bin` **文件**，不代表 Guest RAM 共享。不要加 Emulator `-read-only`：37.3.10 实测该模式禁止运行中的 `snapshot load`。

`ALVAREZ_EMULATOR_TEMPLATE_DIR` 可指定与专用槽位挂载一致的本机模板绝对路径，配合 `ALVAREZ_EMULATOR_GOLDEN_RESET=true` 在 Worker 启动时后台预读一次。未配置或预读失败不阻塞 Worker，预读不改变槽位实际挂载。

隔离混合压测只创建和回收自己的容器，不使用线上槽位。报告路径必须不存在，记录每轮分阶段耗时、暂停后进程 PSS、私有 AVD 用量、容器 CPU 和写入隔离检查。每步为截图、暂停恢复、滑动，不含模型和上传。`ready` 是整批容器到 HTTP 就绪时间，`prepare_s` 包括另一次每题快照恢复和初始化；终止只验证判分链路，不代表模型成绩。

```bash
.venv/bin/python scripts/bench_emulator_pool.py var/golden-avd-cow-v1 --prefetch \
    --levels 1 4 8 16 --steps 3 --rounds 1 --report var/avd-mixed.jsonl
```

构建时先让官方服务安装配置应用，设置短信角色，保存 `alvarez_clean_v1`，正常关闭模拟器后导出完整 AVD。全新容器使用固定镜像 ID，启动时加载快照、核对内核启动 ID，跳过重复安装。验证两次恢复、临时文件回滚和首帧尺寸后才发布。创建槽位时也会执行验证，成功后暂停待用，不修改 Worker 配置或注册节点。

将**专用 Worker** 的 `ALVAREZ_EMULATOR_SLOTS` 设为脚本输出的 `aw-golden-1=http://127.0.0.1:5100`，`SANDBOX_CAPACITY=1`，`ALVAREZ_EMULATOR_GOLDEN_RESET=true`。每次 `create()` 都先恢复并核对快照名、启动 ID、磁盘标记、开机状态和默认 SMS 应用。恢复失败或上次清理状态不明时，只对标签和回环端口匹配的专用容器尝试一次重启，从模板重建私有盘和官方服务；再次失败隔离，不带脏状态接题。每步推理仍用 pause/resume，不支持任意步骤快照。回滚时先排空任务，恢复旧槽位列表、容量并关闭开关，再重启该 Worker。

### 弹性 Emulator 设备池（可选，默认关闭）

与上述静态槽位二选一。先在目标宿主机准备 KVM、`androidworld-ipv6`、manifest 指向的本地镜像和**增量**模板，不需要执行 `--create-slot`。以下是专用 Worker 的示例配置，节点 ID、端口、数据目录及平台连接参数按实际环境单独设置：

```dotenv
ALVAREZ_SERVER_MODE=worker
ALVAREZ_RUNTIME_BACKEND=emulator
NODE_ID=emulator-elastic-example
CONSOLE_PORT=8601
FIXTURE_PORT=18091
MODEL_BACKEND=http
ALVAREZ_EMULATOR_SLOTS=
ALVAREZ_EMULATOR_ELASTIC=true
ALVAREZ_EMULATOR_GOLDEN_RESET=true
ALVAREZ_EMULATOR_TEMPLATE_DIR=/home/github/AlvarezGUI/var/golden-avd-cow-v1
ALVAREZ_EMULATOR_MIN_WARM=2
ALVAREZ_EMULATOR_MAX_INSTANCES=16
ALVAREZ_EMULATOR_IDLE_SECONDS=300
ALVAREZ_EMULATOR_START_LIMIT=4
SANDBOX_CAPACITY=8
```

- `SANDBOX_CAPACITY` 是初始容量，不是开机创建数。控制台已有设置优先，心跳同步给 Consumer 和池；上限按宿主机资源（每台 4 核、估算 4.5 GiB）、平台限制及 `MAX_INSTANCES` 计算，显式初始容量可覆盖资源估算但不能超过实例上限。缩容先回收超限空闲容器，在用任务自然排空，模型推理暂停不算空闲。
- 启动时后台预读并补齐热备。先分配已暂停的热实例，不足时创建；每题执行 Golden Reset。初始化或清理失败的坏设备不再分配。归还立即暂停，容量允许时保留 `MIN_WARM` 个**空闲**热备，超额部分按最后归还时间回收。将 `MIN_WARM` 设为 0 后，空闲实例可缩到零，节点并发上限仍至少为 1。新建和故障重启共用启动限流。心跳 `resources.emulator_pool` 提供 `capacity/active/warm/cold/starting/retiring/waiting`。
- 仅在回环地址随机映射任务端口。池使用本地数据目录与 `NODE_ID` 确定归属，加独占锁，退出清理本池，崩溃后用相同目录和节点 ID 重启清理遗留实例。不要让两个 Worker 共用同一身份，或在未排空时切换身份。回滚：排空并停止弹性 Worker，关闭 `ELASTIC`，还原原有静态槽位、容量和 Golden 配置后启动；旧静态容器不会被自动接管或释放。

弹性模式下，推理暂停先执行 `adb emu avd stop` 再冻结容器；恢复时先解冻，再执行 `adb emu avd start`。这是暂停与继续同一个 Guest，不是重新加载快照。取消时也先恢复再清理；暂停或恢复失败的实例直接淘汰，不重放动作。空闲热备只冻结容器。故障重启后重新查询该容器的回环端口并校验 Golden 身份，避免访问旧端口。

资源总览 → 节点 → 展开 `emulator` 可查看各弹性池上次心跳的容量条。在用包含初始化和等待推理的设备，不等同于右侧有数据库租约的 Sandbox 数量；等待分配的请求不占容量。控制台新限额与上报值不同会提示待确认，缩容期间在用数量可以暂时超过限额。失联节点显示灰色历史数据，不代表实时可用容量。

可用以下命令单独验证弹性管理器的持续复用，不启动平台服务、不注册 Worker。测试先按启动限流填满容量，再固定同一批容器反复执行任务，遇到实例替换、跨题标记污染或清理错误即停止。此处 `ready` 包括冻结，`prepare_s` 包含分配、快照恢复和任务初始化。报告文件必须不存在。

```bash
.venv/bin/python scripts/bench_emulator_pool.py var/golden-avd-cow-v1 --elastic \
    --levels 8 --steps 3 --rounds 50 --report var/elastic-8x50.jsonl
```

`cold` 是容量扣除在用、热备、启动中和回收中之后的空位，**不是已经启动的冷设备**。`teacher_waiting` 是 `waiting` 的子集。弹性池必须开启 Golden Reset，目录格式必须为 `userdata-overlay-v1`，`MIN_WARM` 和 `SANDBOX_CAPACITY` 都不能超过 `MAX_INSTANCES`。本例替代静态池，若两者在不同环境同时运行，不能共用同一节点身份或同机端口。

### 静态池自动部署

以下命令会操作远端主机，**不是只读预检**。脚本使用带 `--delete` 的 rsync 同步专用工作目录，可能同步 `.env`，链接远端已有 `.venv`，复制 `--source-env`，并写入、启用及重启 systemd 服务。先确认目标目录专用、源目录无不应分发的凭据、节点可信且已授权和排空。远端默认代码目录 `/home/github/AlvarezGUI-emulator`、数据目录 `/home/github/AlvarezGUI-emulator-var`，不用于升级运行中的弹性池。

新 KVM 节点可用一条命令完成独立代码目录同步、镜像传输（相同 image ID 跳过）、IPv6 网络、N 个容器、SMS role/权限、健康检查和 pool worker 注册：

先设置 `WORKER_HOST`（节点地址）、`SSH_KEY_PATH`（密钥路径）、`EMULATOR_SLOTS`（实例数）和 `NODE_ID`（唯一节点标识）。

```bash
.venv/bin/python -I scripts/provision_android_world_emulator.py \
  --ssh "root@${WORKER_HOST}" \
  --ssh-key "${SSH_KEY_PATH}" \
  --slots "${EMULATOR_SLOTS}" \
  --node-id "${NODE_ID}" \
  --node-address "${WORKER_HOST}"
```

脚本的 fixture 端口默认 18092，与下文桌面示例同机时请通过 `--fixture-port` 改成空闲值。默认 HTTP 端口从 5000 起分配，可用 `--http-port` 指定起始端口。重复执行会复用健康容器，只有全部 slot 健康后才启动 worker。当前分发的是已验证 golden image；从 upstream 可重复构建基础镜像和内部 registry 发布仍未实现。

## OSWorld

这是每题新建桌面的独立 Worker，不依赖 Android ADB 或 Golden AVD。下列参数中的镜像和绝对路径替换为已验收的本地资产。控制面也要将 `ALVAREZ_OSWORLD_TASKS_DIR` 作为进程环境导出，以便读取固定版本题面。

```dotenv
ALVAREZ_SERVER_MODE=worker
ALVAREZ_RUNTIME_BACKEND=osworld
NODE_ID=desktop-example
CONSOLE_PORT=8602
FIXTURE_PORT=18092
MODEL_BACKEND=http
SANDBOX_CAPACITY=2
ALVAREZ_OSWORLD_IMAGE=happysixd/osworld-docker
ALVAREZ_OSWORLD_VM_IMAGE=/home/github/osworld-vm/ubuntu.qcow2
ALVAREZ_OSWORLD_TASKS_DIR=/home/github/OSWorld/evaluation_examples/examples
ALVAREZ_OSWORLD_KVM=true
ALVAREZ_OSWORLD_PORT_BASE=15000
ALVAREZ_OSWORLD_SCREEN=1920x1080
ALVAREZ_OSWORLD_EVAL_TIMING=reference
```

- `base + 3*i` 开始的三个回环端口分别服务 guest HTTP、Chrome CDP、VLC。示例两槽用 15000–15005，扩容前预留最大容量所需范围。可选 Desktop Agent 另用随机回环映射，不占这三个端口。
- `reference` 只影响带 `eval_id` 的队列桌面任务，使用上游 PythonController、初始化后等待 60 秒、最终判分前等待 20 秒，模型推理期间保持来宾运行。`fast` 面向调试，可选模板克隆、常驻 Desktop Agent 和自适应等待。Device Lab 和普通冒烟不验证 Reference 时序。
- 只运行可信的固定 checkout，任务可启动来宾命令、下载素材，部分 Python 代码会在 Worker 上导入。不要把宿主机全局代理当成来宾代理。详见 [完整部署与验收](osworld.md)。

## 手动交互与教师录制

- **Device Lab** 调用 `/api/v1/devices` 创建进程内会话，在 `/api/v1/devices/{sandbox_id}` 后加 `/screen` 取画面、`/action` 操作、`/agent` 启动模型、`/destroy` 销毁。自由模式不提供任务判分。当前进程没有 Runtime 时创建返回 409。会话上限 4 不代表额外预留了 4 个槽位。
- **全双工指令**：手机和电脑的 Console 模型运行时，可在指令框继续输入，点击「发送指令」或按 Ctrl / ⌘ + Enter。「追加要求」保留当前目标和上下文；「更换目标」从当前画面重新规划，不再使用上一目标的动作和工作记忆。两者都保留执行记录和剩余步数。未下发的过期推理结果会被丢弃，已下发的设备动作不可撤回。手机 APK Agent 运行中不支持追加。接口 `POST /api/v1/devices/{sandbox_id}/agent/instruction` 接收 `instruction`、`mode`（`append` / `replace`）与 `version`（当前 `instruction_version`），版本过期返回 409。`GET /api/v1/devices/{sandbox_id}/agent/events` 通过 SSE 推送状态和画面版本，断线回退到轮询。
- **语音输入**：通过 HTTPS 或 localhost 访问，使用支持 Web Speech API 的浏览器并允许麦克风。点击「语音输入」开始中文听写，点击「停止听写」后可编辑，再手动发送。平台只接收提交的文字，不接收音频；浏览器可能使用在线语音识别服务，请勿口述敏感信息。离开设备页即停止听写。
- **教师轨迹**：手机和电脑都可录制。在「模型操作」填写示范指令，不启动模型，手动操作后依次点击「完成任务」「保存教师轨迹」。选择「读取并重放轨迹」会在当前设备依次执行操作，不会恢复初始画面。只有纯手动记录可保存，动作前截图和指令随轨迹保存。手机仍用 `teacher-console`，电脑用 `teacher-console-desktop`（`desktop-action-v1`），两者互不混用。通过 `POST /api/v1/devices/{sandbox_id}/recording` 保存，`GET /api/v1/devices/{sandbox_id}/recordings` 列出当前设备类型的示范，追加 `/{episode}` 获取动作。旧 `GET /api/v1/device-recordings` 仅列出手机记录。
- **启动一台手机** 默认使用 `emulator`，也可选 `firecracker`（手机 APK Agent 需要）。手机和电脑启动表单均固定为自由模式，不预填指令；启动成功后在「模型操作」中输入指令，点击「让模型操作」。主控制台从本进程配置或 `${ALVAREZ_DATA_DIR}/emulator.env` 读取弹性池与 Golden AVD 模板设置；仅共享只读模板，按需创建实测专属实例，不占用评测或教师槽位，不保留热备。模板缺失时明确报错，不自动改用其他后端。
- **启动一台电脑** 在「真机实测」展开，直接进入 Ubuntu 自由桌面。创建时传 `runtime_backend: "osworld"`。鼠标点击、拖动、右键和 Shift + 点击（双击）操作桌面，快捷键输入如 `ctrl+s` 后按回车。关闭网页不会释放资源，用完请销毁。
- OSWorld 节点直接用本地 Runtime；手机节点按需创建独立桌面 Runtime，使用平台的 `ALVAREZ_OSWORLD_*` 配置，镜像未配齐时读取 `${ALVAREZ_DATA_DIR}/osworld.env`。需有本机 Docker、KVM 和镜像。桌面容器使用独立归属标记，回环端口从 `ALVAREZ_OSWORLD_PORT_BASE + 3 × 64` 起（默认 15192–15203），不要与其他服务重叠。手机和电脑共用 4 个会话名额。
- **RSI 普通题** 在控制机本地创建 Firecracker，需有镜像、网络、上游依赖和创建权限。控制机只有 `control_plane` 服务不等于机器具备录制条件。
- **RSI 设备题** 通过 `${ALVAREZ_DATA_DIR}/rsi-emulator.sock`（0600）向同机弹性 Worker 借设备。一个连接独占一个 sandbox，最多 2 个教师连接；仅允许指定设备题和合规训练 seed。普通消费者排队时优先，教师准入等待上限 45 秒，连接空闲 900 秒或断开时销毁。不能通过另一个节点的普通任务 API 代替。教师观察时暂停，执行前恢复核对画面；[截图绑定与重试](rsi.md#3-并发录制与重试) 不改变官方判分。

## 验收与排障

**上新顺序**：隔离目录做预检 → 单槽跑通建机、初始化、截图、执行、判分、清理 → 在资源页核对两次心跳 → 小批真实任务 → 逐步放大并发。基准脚本不验证模型、队列、DB 或 MinIO；正式验收必须再看一条完整的已落库轨迹。

| 现象 | 优先核对 |
|---|---|
| 节点未出现或 `UNREACHABLE` | `ALVAREZ_SERVER_MODE`、唯一 ID、10 秒心跳、数据库连通性、工作目录、控制台与 fixture 端口冲突 |
| 一部分评测一直 `QUEUED` | 对照 trial 后端、Scheduler 白名单、对应 READY 容量与模型 endpoint；只有 Firecracker 时 14 道设备题不会自动改路由 |
| `ALLOCATING` 很久，租约数低 | 看 Worker 初始化日志，KVM、磁盘、模板预读、上游依赖、题面生成和端口。初始化完成前没有普通运行租约 |
| 弹性池 `waiting` 持续增加 | 联看 `active/warm/starting/retiring`、容器健康、镜像 ID 与模板，区分教师排队、启动限流和坏设备隔离 |
| 步骤报 503 | 先区分模型不可用、截图桥、Emulator 任务服务、MinIO 写入。检查截图尺寸与最后一次成功动作，不要靠重放输入修复 |
| `WAITING_MODEL` 或模型重启 | 核对服务地址、Worker 到 Pod 的直连、模型版本和 Launcher 日志。设备暂停仍占容量，不能当成空闲热备 |
| 成绩突然下降 | 分别对比 `requested_runtime_backend`、`actual_runtime_backend`、预算、首帧、最终 `reward` 与基础设施错误；OSWorld 还要看时序和未判分比例 |
| 重启后残留容器或磁盘 | 先核对 `NODE_ID`、状态目录、锁、归属标签、在途任务与教师连接。不要全局清容器、删卷或手工删在用 COW；按相同身份启动所属 Worker 走受控回收 |

变更或回滚前先停止新任务来源、等待队列与在途工作结束、关闭实验室会话和教师录制。保留旧配置、镜像与不可变模板；同一后端多节点逐台更新并核对实际加载的代码与配置，尤其是同机有多个独立 checkout 时。数据库无租约不能单独证明机器空闲。

**实现索引**：[Runtime 协议](../src/alvarezgui/node_agent/runtime.py) · [工厂](../src/alvarezgui/node_agent/factory.py) · [服务与心跳](../src/alvarezgui/server.py) · [调度](../src/alvarezgui/scheduler.py) · [执行](../src/alvarezgui/consumer.py) · [设备池](../src/alvarezgui/node_agent/emulator_pool.py) · [教师连接](../src/alvarezgui/node_agent/teacher_broker.py)。
