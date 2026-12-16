# AlvarezGUI

AlvarezGUI 是一个 GUI Agent 训练与评测平台：在隔离的 Android 沙箱里跑 AndroidWorld 任务（另接入 OSWorld 桌面任务），用视觉语言模型（MiniCPM-V、Qwen3-VL、Qwen3.6）看截图、输出一个 JSON 动作，记录完整轨迹，再用这些轨迹做 SFT 和在线强化学习（GRPO、DAPO、Dr. GRPO、GiGPO），训练后自动在留出的评测题上打分。

主任务是 [AndroidWorld](https://github.com/google-research/android_world)：95 道跨 20 多个真实 App 的操作题（Expense、Markor、Simple Calendar、Tasks、Retro、Vlc、Audio Recorder、Sports Tracker、系统设置……），另附一个同构的 18 题简单子集、7 道只评测不训练的 no-op 题，以及 14 道需要相机、短信或无线电、使用官方 Docker/Emulator 的题。每个任务自带 `is_successful` 判分，平台只读这个 oracle，不自己编标准。

下面是 v8 模型的一次真实成功评测：`eval_988088465f064509a5ba762914d6ec1b`，模型 `run_sft_teacher-v8-thought_20261206-221018-final`，任务是「删掉 Simple Calendar Pro 里 2023-10-17 的全部事件」。完整轨迹 19 步，最终 `reward=1.0`；中途误进了 New Event，模型自己返回并恢复，最后删光 3 个事件。这里截取关键画面，最后一张是终止后的最终截图。

| 第 0 步 | 第 2 步 | 第 3 步 | 第 5 步 |
|---|---|---|---|
| ![](docs/images/aw-v8-delete-events-step00.png) | ![](docs/images/aw-v8-delete-events-step02.png) | ![](docs/images/aw-v8-delete-events-step03.png) | ![](docs/images/aw-v8-delete-events-step05.png) |
| 月视图，打开 10-17 | 日视图有 3 个事件，尝试找删除入口 | 误进 New Event，返回 | 回到月视图，重新打开事件 |

| 第 9 步 | 第 10 步 | 第 11 步 | 最终画面 |
|---|---|---|---|
| ![](docs/images/aw-v8-delete-events-step09.png) | ![](docs/images/aw-v8-delete-events-step10.png) | ![](docs/images/aw-v8-delete-events-step11.png) | ![](docs/images/aw-v8-delete-events-final.png) |
| 长按第一个事件 | 出现垃圾桶，点击删除 | 确认删除 | 10-17 已空，输出 terminate |

这些 1080×2400 的 Firecracker 真实截图就是模型每一步看到的输入。对应的模型原始输出如下：

| 步 | 模型原始输出 | 结果 |
|---|---|---|
| 0 | `{"thought":"Need to delete all events on Oct 17. Open that day to see them.","type":"tap","x":356,"y":577}` | 打开 10-17 |
| 2 | `{"thought":"Tap the overflow menu to find Delete.","type":"tap","x":899,"y":61}` | 找删除入口，但点错了 |
| 3 | `{"thought":"That opened New Event, not the overflow. Tap the back arrow to return.","type":"tap","x":67,"y":61}` | 发现错误并返回 |
| 5 | `{"thought":"Back on the month view. Tap the first event chip on Oct 17.","type":"tap","x":356,"y":593}` | 重新进入正确事件 |
| 9 | `{"thought":"Back on day view. Long press the first event to open its context menu.","type":"long_press","x":500,"y":200,"duration_ms":1000}` | 长按事件 |
| 10 | `{"thought":"Long press opened the detail view, not a context menu. Tap the trash icon at top right.","type":"tap","x":941,"y":61}` | 点击垃圾桶 |
| 11 | `{"thought":"Deletion confirmation dialog. Tap Yes.","type":"tap","x":779,"y":522}` | 确认删除 |
| 18 | `{"thought":"Appointment for Annual Report deleted. October 17 is empty, all three events removed. Done.","type":"terminate","reason":"done"}` | 三个事件全部删除，成功结束 |

坐标归一化到 0..999，与设备分辨率无关。模型只输出一个 JSON 动作，平台严格解析，不合法就结束 episode 并记为 `invalid_output`，不会替模型猜测或修复动作。

- [整体架构](#整体架构)
- [功能](#功能)
- [快速开始](#快速开始)
- [使用教程](#使用教程)
- [RSI 迭代](#6-rsi-迭代)
- [数据从哪来](#数据从哪来)
- [训练设计](#训练设计)
- [策略优化算法](#策略优化算法)
- [Firecracker 优化](#firecracker-优化)
- [其他优化](#其他优化)
- [已知限制](#已知限制)
- [相关文档](#相关文档)

## 整体架构

架构图按职责划分，不绑定具体主机。`× N` 表示各类 Worker 可独立扩容，不代表每类实例数相同，也不是单个 Worker 的沙箱并发数。

```mermaid
flowchart TB
    Console["实验控制台"] --> API
    subgraph CP["控制面"]
        API["FastAPI"] --> PG[("PostgreSQL<br/>任务、轨迹与实验状态")]
        Sched["Scheduler"] <--> PG
        Sched --> Queue[("Redis Streams<br/>按运行时分流任务")]
        API --> RSI["RSI 迭代<br/>诊断、复核与裁决"]
        Launcher["训练与部署 Launcher"] <--> API
    end

    subgraph Runtime["沙箱执行池"]
        FC["Firecracker Worker × N<br/>Android microVM"]
        DK["Docker Emulator Worker × N<br/>官方 Android Emulator 实例池"]
        OW["OSWorld Worker × N<br/>Ubuntu 桌面容器"]
    end
    Queue -->|firecracker| FC
    Queue -->|docker_emulator| DK
    Queue -->|osworld| OW
    Runtime -->|上传截图| MinIO[("MinIO")]
    Runtime <-->|截图、指令与动作| Model

    subgraph GPU["H800 集群"]
        Model["模型服务<br/>评测、常驻推理与 rollout"]
        Train["训练 Worker × N<br/>按需 SFT、在线 RL"]
    end
    Launcher -->|部署| Model
    Launcher -->|提交训练| Train
    Train <-->|数据集与检查点| CFS[("CFS")]
    Launcher --> Merge["LoRA 合并容器"]
    Merge <-->|读取增量、写入完整权重| CFS

    RSI --> Teacher["教师录制 Worker × N<br/>独立 Firecracker 沙箱"]
    Teacher <-->|截图与动作| Gateway["教师模型网关"]
    Teacher -->|成功示范| Review["逐帧复核、联合选样与人工抽查"]
    Review -->|发布续训集| CFS
```

- **评测与在线 rollout**：Scheduler 按运行时派发任务。各执行池独立消费队列，将步骤和判分写入 PostgreSQL，截图存入 MinIO。
- **RSI 录制**：教师录制不走评测队列。`RSI_RECORD_WORKERS` 控制每轮同时录制的题数；抽查通过后构建数据集，提交 SFT，再对新旧完整模型做同场评测。
- **训练与部署**：Launcher 调度 H800 训练和推理。在线 RL 每个 run 使用常驻训练进程和 rollout 服务；LoRA 合并在集群外的 Docker 容器中执行，不占 H800。

下面以 Firecracker 执行一个 AndroidWorld 评测 episode 为例。调度器把任务派给执行池中的一个 Worker：

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant W as Firecracker Worker × N（选中其一）
    participant A as Android 沙箱
    participant M as 模型服务
    participant DB as PostgreSQL / MinIO
    S->>W: 派发任务（Redis Stream，带 lease）
    W->>A: create（模板克隆约 1 秒）
    W->>A: 打开任务对应的 App 和页面（seed 决定初始状态）
    loop 每一步，直到完成或到步数上限
        W->>A: 截图
        W->>M: 截图 + 指令 + 历史动作
        M-->>W: 一个 JSON 动作（tap/swipe/text/back/wait/terminate）
        W->>A: 执行动作
        W->>DB: 记录 step，上传截图
    end
    W->>A: 任务自带的 is_successful 判分
    W->>DB: 写 reward，释放 lease
    W->>A: destroy
```

## 功能

| 模块 | 说明 |
|---|---|
| 任务与调度 | 幂等创建、查询、取消任务；PostgreSQL 持久化 task/episode/step/lease；Redis consumer group 按 backend 分流；lease 超期回收；每个节点的并发上限在控制台调，约 10 秒生效 |
| Android runtime | **Firecracker**（默认）：microVM、模板快照克隆、pause/resume、snapshot/restore。**Docker Emulator**：复用官方 Android Emulator，每实例串行，可多实例/多机扩展。**OSWorld**：每个 episode 起一个 Ubuntu 桌面 Docker 容器，经 guest 内 HTTP 服务截图、执行动作，用任务自带的 evaluator 判分。episode 记录实际使用的 backend，不静默切换 |
| 任务 | **AndroidWorld**：`android_world-train` / `android_world-eval`（各 95 道操作题），`android_world-eval-noop`（7 道只评测、不训练的 no-op 题），`android_world-eval-easy`（复杂度 ≤1.2 且是操作题的 18 题子集，用于快速看信号）。`android_world-docker-emulator-train/eval` 是独立的 14 道 Camera/SMS/无线电题，只能在 Docker Emulator 上跑。**OSWorld**：`osworld-eval`（235 题，只评测）。另有两个 fixture 任务用于 runtime 和调度冒烟：Settings（检查前台包）、商城（检查 `Order complete`）。训练只能选训练集，评测（含训练后自动评测）只能选评测集 |
| 模型服务 | 四个基座：MiniCPM-V-4.7-1B、Qwen3-VL-8B-Instruct、Qwen3.6-35B-A3B、MiniCPM-V-4.7-35B-A3B。要求输出单个 JSON 动作，格式错误返回 422；load/unload；LoRA 合并成完整权重（训练成功后自动合并，在独立的 Docker 容器里跑，不占 H800）；上报每次生成的采样熵。全部跑在 H800：评测按模型起 Pod，也可「上线到 H800」常驻（每个版本一个 Pod，该版本的评测、rollout 和设备实验室直接复用它）。按模型权重大小自动申请卡数，35B 用 2 张 |
| SFT | 全参数或 LoRA（rank 16、alpha 32，覆盖全部语言注意力层，converter/merger 全量训练）、micro-batch、预处理缓存、每 epoch 打乱、按 epoch 断点续训、可选训练顶部 N 层。见 [docs/sft.md](docs/sft.md) |
| 在线强化学习 | GRPO、DAPO、Dr. GRPO、GiGPO 共用同一套在线 rollout：每轮用上一轮策略在真实沙箱里采样，按算法计算每一步的 advantage 和 loss 权重，PPO-clip 更新；在 H800 训练，每个 run 常驻一个训练 worker 和一个 sglang rollout 服务，每轮热更新权重，pod 挂了由 livenessProbe 原地重启或 launcher 重建；运行错误用同一 seed 重试最多 3 次。见 [docs/rl.md](docs/rl.md) |
| RSI 迭代 | 从 AndroidWorld 正式评测找出 0/4 的弱题，并发补录、复核、人工抽查，再用 SFT 续训和同场成对评测决定是否替换底座。见 [RSI 操作手册](docs/rsi.md) |
| 评测 | 选模型（可多选）、runtime、H800 推理（每个模型一个按需 Pod，哪个模型先就绪就先跑）、单题或题目集，逐题记录成功、步数和输出格式 |
| 模型与数据管理 | 模型 / LoRA / checkpoint 三类分开管理，每个实验一个正式模型；离线轨迹数据集注册；截图存 MinIO，每日按引用 GC |

## 快速开始

依赖：Python 3.12、[uv](https://docs.astral.sh/uv/)、Docker Compose。跑 Firecracker 还需要宿主机有 `/dev/kvm`、root、`dm_snapshot` 模块和 `iptables`。

```bash
# 1. 配置（密码等只放在未提交的 .env）
cp .env.example .env

# 2. 基础服务：PostgreSQL :15432、Redis :16379、MinIO :19000
docker compose up -d

# 3. 按编号顺序执行 migrations/ 下尚未应用的 SQL，包含 023_rsi_rounds.sql 和 024_evaluation_step_budget.sql

# 4. Python 环境与服务
uv sync
.venv/bin/python -m alvarezgui.server
```

浏览器打开 `http://<主机>:8600/`，用 `.env` 里的 `CONSOLE_PASSWORD` 登录。

常用配置：

| 变量 | 作用 |
|---|---|
| `ALVAREZ_SERVER_MODE` | `all`（默认，控制面 + worker）、`control_plane`、`worker` |
| `RUNTIME_BACKEND` | 本 worker 消费的 backend：`firecracker`、`docker_emulator` 或 `osworld` |
| `ALVAREZ_SCHEDULER_BACKENDS` | 控制面调度哪些 backend，如 `firecracker,docker_emulator,osworld` |
| `MODEL_BACKEND` | `http`：每个任务用它的 H800 模型服务（评测 Pod、rollout 服务或常驻上线 Pod），没有时任务等待；`fake_policy` 只用于测试 |
| `FIRECRACKER_TEMPLATE_ENABLED` | 默认 `true`：有模板就克隆启动，没有就冷启动 |
| `SANDBOX_CAPACITY` | 节点默认并发，控制台可覆盖 |
| `TEACHER_GATEWAY` / `TEACHER_API_KEY` | RSI 诊断、教师录制和复核使用的模型网关及凭据，部署时配置在未提交的 `var/platform.env` |
| `RSI_RECORD_WORKERS` | 每轮同时录制的题数，默认 4，范围 1–8；与节点任务并发分开配置 |
| `ALVAREZ_OSWORLD_IMAGE` / `ALVAREZ_OSWORLD_VM_IMAGE` / `ALVAREZ_OSWORLD_TASKS_DIR` | OSWorld worker 的容器镜像、Ubuntu qcow2 和上游任务定义目录 |

Firecracker 首次使用前先制作模板（约 2.5 分钟，worker 运行时也可以做，下一个 sandbox 自动用上）：

```bash
.venv/bin/python scripts/build_firecracker_template.py --env-file var/platform.env
```

多节点部署时，控制面用 `ALVAREZ_SERVER_MODE=control_plane`，每个 worker 用 `ALVAREZ_SERVER_MODE=worker`，配一个 backend 和唯一的 `NODE_ID`，共享同一套 PostgreSQL、Redis 和 MinIO。

14 道 Camera/SMS/无线电题使用独立的 Docker Emulator Worker。下面以单个 Worker 管理两个实例为例：

```bash
ALVAREZ_SERVER_MODE=worker
RUNTIME_BACKEND=docker_emulator
NODE_ID=node-emulator-example
CONSOLE_PORT=8601
FIXTURE_PORT=18091
ALVAREZ_DOCKER_EMULATOR_SLOTS=androidworld-official=http://127.0.0.1:5000,androidworld-official-2=http://127.0.0.1:5001
SANDBOX_CAPACITY=2
```

主控制面 8600 配置 `ALVAREZ_SCHEDULER_BACKENDS=firecracker,docker_emulator,osworld` 并作为唯一控制台，8601 仅提供 worker API。每台主机只运行一个 pool worker，由它管理多个 Emulator slot；单实例可省略 `ALVAREZ_DOCKER_EMULATOR_SLOTS`，继续使用 `ALVAREZ_DOCKER_EMULATOR_CONTAINER/URL`。控制台 capacity 可在 1 到实际 slot 数之间调整。`create()` 分配空闲 slot、`destroy()` teardown 后释放，模型推理只 pause/resume 当前 sandbox 的容器。该 backend 复用已配置的官方容器，不负责构建镜像；IPv6 网络、UIAUTOMATOR 和 SMS role 的配置记录见 `WORKLOG.md` 12-10。

Emulator 总并发为各可用 Worker 的有效容量之和。Scheduler 按节点实际 backend 过滤容量，OSWorld 槽位不会计入 Emulator。扩容先增加容器/AVD/slot，再把该主机 capacity 调到不超过 slot 数。多机部署要求每台主机有 KVM、独立代码/数据目录和唯一 `NODE_ID`，共享 PostgreSQL/Redis/MinIO。

### Emulator provision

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

默认 HTTP 端口从 5000 起分配，可用 `--http-port` 指定起始端口。重复执行会复用健康容器，只有全部 slot 健康后才启动 worker。当前分发的是已验证 golden image；从 upstream 可重复构建基础镜像和内部 registry 发布仍未实现。

### 真实手机 Agent（内网测试版）

`android-agent/` 提供原生 Android APK：通过无障碍服务截图并执行动作，模型继续运行在 H800，控制面用独立的 `ALVAREZ_PHONE_API_TOKEN` 鉴权，不需要 root 或 ADB 连接。构建、安装和当前安全边界见 [android-agent/README.md](android-agent/README.md)。真机实测页也可在 Firecracker sandbox 中一键安装并启动 APK，token 由服务端注入、不进入浏览器或执行记录；APK 与 Console 模型两种控制模式互斥。

## 使用教程

控制台有六个栏目：资源总览、数据管理、训练实验、模型评测、真机实测、RSI 迭代。内置教程渲染的就是本文件。

真机实测栏目从 sandbox 启动一台可交互的 Android 手机：在网页画面上直接点击 / 拖动 / 输入文本操作，或选一个已上线的模型、填 prompt 让它自动执行并逐步回放。会话存活于本节点进程内（`/api/v1/devices/*`），不入库，平台重启即失；每节点最多 4 台，用完手动销毁。

```mermaid
flowchart LR
    A["1 准备模型与数据<br/>资源 / 数据管理"] --> B["2 训练<br/>SFT 或在线强化学习"]
    B --> C["3 观察 rollout<br/>轨迹页逐步看截图和动作"]
    C --> D["4 评测<br/>选模型和题目集"]
    D --> E["5 真机实测<br/>交互或回放"]
    D --> F["6 RSI 迭代<br/>诊断弱题、补录与抽查"]
    F -->|构建后提交 SFT| B
```

### 1. 准备模型与数据

- **资源**页：查看各节点心跳、并发上限、运行中的 sandbox；模型分「模型」「LoRA」「Checkpoint」三栏。训练、评测和 RSI 迭代只接受完整权重，不可直接选择 LoRA adapter（含中间 checkpoint）。LoRA 训练成功后自动合并，也可以一键合并成完整权重（`POST /api/v1/model-versions/{v}/merge`，launcher 启动 Docker 容器合并到 CFS `alvarez-checkpoints/merged/`，不申请 GPU，完成后自动注册）。每行的「上线到 H800」给这个版本起一个常驻 Pod（占卡，直到手动下线），此后它的评测、rollout 和设备实验室直接复用这个服务。
- **数据管理**页：查看离线轨迹数据集和题目集，能逐条看截图和对应的 prompt / 目标输出。当前数据集的构成见[数据从哪来](#数据从哪来)。

### 2. 新建训练

在**训练实验**页展开「新建训练实验」，或在已有实验上点「复用配置」：

| 字段 | 说明 |
|---|---|
| 算法 | `sft`，或在线策略算法 `grpo`、`dapo`、`dr_grpo`、`gigpo`（区别见[策略优化算法](#策略优化算法)） |
| 基础模型 | 只选完整权重。LoRA SFT 在普通基座上新建 adapter，选择合并版则由后台追溯原 adapter 续训；全参数训练直接加载所选完整权重 |
| SFT 专用 | 数据集、merger、输出格式、打乱 |
| 在线算法专用 | `train_set`、`tasks_per_round`（1–16）、group 大小、轮数（1–100）、采样 temperature、`clip_epsilon`、runtime；零方差组补采 `mixed_group_resamples`、无进展重复动作惩罚 `stuck_penalty`；DAPO 另有 `clip_epsilon_high`（默认 0.28） |
| 通用 | LoRA / 全参数、学习率、epoch、梯度累积、梯度裁剪（`max_grad_norm`）、micro-batch、预处理缓存、梯度检查点、seed |
| `eval_set` | 训练成功后自动在这个题目集上评测 |
| `checkpoint_every` | 每 N 轮 / N 个 epoch 保留一个 checkpoint |

SFT 从头训练的 AndroidWorld 配方是 `run_sft_teacher-v8-thought_20261206-221018`：

| 设置 | 值 | 依据 |
|---|---|---|
| 数据 / 输出格式 | `teacher-v8-thought` + `thought-action-v1` | 8498 行 / 504 episode；多轮教师录制与 recovery，压缩 Recipe、提高短任务权重 |
| 微调 / 学习率 | LoRA + merger / 5e-5 | 语言注意力 LoRA，视觉-语言 merger 全量训练 |
| epoch / 有效 batch | 2 / 32（gradient_accumulation 32） | 16996 个 sample step、532 次更新 |
| 梯度裁剪 | `max_grad_norm=1.0` | 未裁剪的同数据训练在约 14k 步发生梯度爆炸，最终仅 1/84；裁剪后 raw grad norm 最大 4.55，后段 loss 继续下降 |
| checkpoint | `checkpoint_every=1` | 保留 epoch-1 和 final，避免只留训坏的最终模型 |
| 预处理缓存 / 梯度检查点 | 开 / 开 | 本次训练 11597 秒，含预处理与导出 13297 秒，2 张 H800 |
| 评测 | `android_world-eval` 84 题，50 步，temperature 0 | 对比模型必须放进同一个评测请求 |

12-09 题目集扩到 100 题时的同请求对照 `eval_ff2711fbe7cc4e50b205b30fc692225b` 覆盖 100 题 × seeds 1000000/1000001、temperature 0、50 步，共 400 trial，基础设施 error 为 0：

| 模型 | pass@1 | pass@2 | 剩余基础设施 error |
|---|---:|---:|---:|
| **`run_sft_teacher-v8-thought_20261206-221018-final-merged-s5g`** | **99/200（49.5%）** | **62/100（62.0%）** | 0 |
| `rl-hard-v8-dapo-v2-r2` | 105/200（52.5%） | 58/100（58.0%） | 0 |

200 个逐题逐 seed 配对中，SFT 独有成功 14、DAPO 独有成功 20，McNemar p=0.392，**没有可靠成功率收益**。新增 16 题上两者分别为 5/32、6/32，均只有 4/16 题在两次 trial 中至少成功一次；Browser 3、System TurnOff 2、Recipe 约束题两模型均未成功，说明接入通过不代表策略已经掌握这些题型。历史 84 题结果和未训练的 **Qwen3.6-35B-A3B base 7/84 基线**只作参照，不与本批直接计算提升幅度。

历史实验 `sft-v15-cont`：当时从 v8 LoRA 续训，数据 `teacher-v15-cont`（2500 行：针对弱题补录的新题 ×3，加 v8 每题 20% episode 回放），lr 2e-5、1 epoch，其余同 v8。两次同请求对照（97 题，基础设施 error 均为 0）中，`eval_73da1d08` 的 pass@2 为 v8 59/97、v15 64/97；`eval_3aae88ba` 的 pass@4 为 v8 62/97、v15 70/97。Firecracker 正式评测集现为 95 题，各节点代码一致后的 95 题基线 `eval_2bc94d26`（4 trial）中 v8 为 201/380 trial、pass@4 62/95，v15 为 213/380、69/95，基础设施 error 为 0。

在线 RL 的表单默认值（20 轮 × 8 题 × group 8）在 AndroidWorld 上没有同等规模的实测依据。首次运行时，建议参考[策略优化算法](#怎么选)调整参数：`max_steps` 建议 50，`tasks_per_round` 建议 8–16（题目集只有 95 题，抽题不重复优先）。

评测表单默认在 H800 上用 `android_world-eval`、每题 1 次、50 步、temperature 0，与训练后自动评测一致。每个输入框下的说明写了它的作用和取值依据。

训练配置是白名单字段，路径和命令只在服务端解析，客户端不能传任意命令。

### 3. 观察 rollout 和轨迹

训练详情页有指标曲线（reward、`rollout/entropy`、`train/entropy`、grad norm 等）和 rollout 表（含重试次数）。**轨迹**页可以逐步看每一步的截图、模型原始输出和动作。

### 4. 评测

在**模型评测**页展开「新建模型评测」，选模型（checkpoint 默认折叠，最多 6 个）、runtime、推理资源和题目（单个任务或题目集）。

建议主评测用 `temperature=0` 减少采样随机性，但它**不保证跨 Pod 逐 token 一致**：不同服务实例、动态 batching、初始化并发和设备状态仍可能让首步输出不同，50 步长轨迹会把微小差异级联放大。按「今天」生成初始状态的任务跨天后也会变化。要比较两个模型，把它们放进**同一个评测请求**成对跑；跨天、跨批次的绝对分数只作参考，必要时用同 checkpoint 两个别名做 A/A 对照来量化剩余波动。

基础设施 `error`（沙箱、ADB、截图上传等）不是策略结果：**不进入 `scored`、成功率、pass@k、mean reward/steps 的分母**，但仍显示在 `trials`、`finished` 和 `outcomes.error` 中。`invalid_output`、`max_steps`、`unsuccessful` 仍计入分母。调度器对 error 按相同 seed 自动补跑，最多 6 次总尝试，采用指数退避和全局熔断，避免故障窗口内快速耗尽次数；评测结束后也可点「重跑出错的 trial」继续补跑，手动操作不受自动次数、退避和熔断限制，结果按每个 slot 的最后一次 attempt 计算。

选 H800 时每个模型一个按需 Pod；已经「上线到 H800」的版本不再起 Pod，直接用它的常驻服务。

### 5. 真机实测

在**真机实测**页启动一台 sandbox 手机，网页画面上直接点击、拖动即下发 tap / swipe，也可以选一个已上线的模型按生产同款 prompt 自动操作并逐步回放。目前功能还不完整，**准备作为轨迹采集的一种方式，用来补充教师数据**；接口见 `/api/v1/devices*`。

### 6. RSI 迭代

已有完整模型和正式评测，想针对弱题补数据时，打开 **RSI 迭代**（`/console/#/rsi`）。如果已有训练集，只想直接跑一次微调，使用「训练实验」即可。

1. **诊断并新建一轮**：选择当前最佳完整权重和包含它的已结束评测。使用 `android_world-eval`、官方步数、温度 0、每题 4 次。只有四次都有判分且全部失败的题才进入补录清单。
2. **核对靶题，开始录制**：确认缺失技能、直接示范和恢复示范的配额。默认 4 题并发，同题串行。录制完成后自动复核和有限补录，停在 `REVIEWED` 等待抽查。录制成功不等于入集。
3. **抽查后构建**：打开拟入集轨迹，核对截图、动作和改写，点「确认已抽查本条」。至少确认 1 条，有恢复或降级复核时各覆盖 1 条，可重叠。**点击「构建数据集」会继续提交 H800 训练和成对评测。**
4. **裁决**：评测结束后按题比较新旧模型。只有正式轮通过验收才会更新下一轮底座；另选底座的实验轮不会晋级。

[RSI 操作手册](docs/rsi.md) 说明失败 seed 与环境重试的区别、暂停恢复、复核改判、数据集组成和晋级条件。

### 7. API 示例

```bash
# 创建任务（幂等）
curl -X POST http://<主机>:8600/api/v1/tasks -H 'Content-Type: application/json' -d '{...}'
curl http://<主机>:8600/api/v1/tasks/<task_id>

# 训练与评测
curl http://<主机>:8600/api/v1/training/runs/<run_id>/metrics
curl -X POST http://<主机>:8600/api/v1/evaluations -d '{...}'
```

完整路由见 `src/alvarezgui/app.py`。

## 数据从哪来

AndroidWorld 的 SFT 示范来自教师在 Firecracker 沙箱中操作真实 App。教师看截图、输出动作，环境用任务自带的 `is_successful` 判分。失败尝试用于诊断，不直接进训练集。

```mermaid
flowchart LR
    T["教师看截图操作"] --> A["逐步保存 PNG 和 steps.jsonl"]
    A -->|成功| S["trajectory.jsonl"]
    A -->|失败| F["分析失败原因或重试"]
    S --> Q["自动审计、逐帧复核、联合选样"]
    Q -->|人工抽查| B["构建新增训练行"]
    H["底座血缘中的合格历史示范"] -->|按题回放| D["train.jsonl + qc.json"]
    B -->|新增行 ×3| D
    D --> G["SFT 续训与同场成对评测"]
```

- **教师录制**：`scripts/teacher_bench.py` 调用模型，`scripts/teach_android_world.py` 驱动沙箱。手工操作可用 FIFO，批量录制走专用管道。`mistake` 标记的误操作保留在后续步骤的 history 中，不作为训练目标。
- **RSI 补录**：只提取同题合格历史示范的操作方法，不把旧答案当新目标。正常失败和环境异常分开计数。自动审计、跨模型逐帧复核、同题联合复核和人工抽查的分工见 [RSI 操作手册](docs/rsi.md)。
- **学生恢复**：`scripts/collect_recoveries.py` 让当前学生模型在训练用的题目上自己跑，检测到连续 3 次相同动作或回到已离开的屏幕就停机，再由教师用 `--resume` 接手。学生的步骤全部标成 `mistake` 进 history，教师目标才进训练。
- **构建**：`scripts/build_teacher_dataset.py` 丢弃不以 `terminate` 结尾的轨迹（教「中途放弃」）、拒绝超长 thought、把 typographic 标点折成 ASCII（`’` → `'`），并把 `history_steps`（默认 8）写进每一行。教师来源必须用 `--source` 显式标注，否则混进数据集后无法追溯。
- **版本**：基础集 `teacher-v8-thought` 由多轮教师正例与 recovery 构成，包含 51 条 r4 Kimi 教师成功 episode；Recipe 每题最多保留 3 条差异性正例，Tasks、SportsTracker、Notes、System、AudioRecorder、SaveCopy 的行 ×2，最终 8498 行 / 504 episode，共享图片保留在早期 `teacher-v2/images`。之后先诊断弱题再补录，组装成续训集：`teacher-v15-cont`（2500 行）、`teacher-v16-cont`（3030 行），都是新题 ×3 加老题 20% episode 回放。RSI 选择当前最佳完整模型，后台追溯原 LoRA adapter 续训；合并新权重后再与底座成对评测。数据集的训练/评测 split 见 [docs/sft.md](docs/sft.md)。

硬约束（训练器强制执行，绕过不了）：训练行不能使用评测专用的 seed，否则之后的评测分数全部失效；thought 超过 30 词直接拒绝；`mistake` 行不能当训练目标。

## 训练设计

- **[docs/rsi.md](docs/rsi.md)** — 从正式评测出发，补录弱题、复核与抽查、构建续训集、验收和恢复。
- **[docs/sft.md](docs/sft.md)** — 监督微调：数据契约、prompt 与 loss 掩码、LoRA 配方、多卡、断点续训、checkpoint 元数据、服务与评测。
- **[docs/rl.md](docs/rl.md)** — 在线强化学习：rollout 采样、reward、advantage 与 loss 权重、常驻 Pod 状态机、失败模式，以及现在还缺什么。

## 策略优化算法

平台实现了 4 种在线策略优化算法。它们共用同一套流程：每轮从题目集抽题，每题采样 group 大小那么多条 rollout，用 PPO-clip 更新，都没有 KL 项。区别只在两处：每一步（一张截图对应一个动作）的 **advantage** 怎么算，以及每一步在 loss 里的**权重**。实现在 `training_agent.step_advantages`，训练器（`policy_training.train`）按每步的 `advantage` 和 `loss_weight` 计算 loss。

每种算法其实是一组组件的预设（`training_agent.ALGORITHM_PRESETS`），见下面的[算法组件](#算法组件)。不改组件时，各算法的行为和下文描述一致。

4 种算法都会跳过 advantage 为 0 的步骤：不下载截图，也不做前向。组内 reward 全相同且没有步级 shaping 时，GRPO、DAPO、Dr. GRPO 这一组每一步的 advantage 都是 0，整组被跳过；`mixed_group_resamples` 可以在训练前给这些组追加新 seed 的一整组 rollout，原轨迹仍保留。GiGPO 不一定整组跳过：组内都通关时，经过同一个状态的步骤如果后续步数不同，折扣回报也不同，步骤级 advantage 就不为 0。`stuck_penalty` 也能让失败轨迹中已确认的无进展重复步产生非零 advantage。

把一条 rollout 看成论文里的一条回答，把其中每一步看成一个 token，各算法就能直接对应到这个平台上。

### 公式对比

记组内第 i 条 rollout 的最终 reward 为 R_i（AndroidWorld 任务的 `is_successful` 为 1 或 0），步数为 |o_i|，组大小为 G，每步的重要性比为 r_{i,t}。

| 算法 | 每步 advantage | 每步 loss 权重 | clip 范围 | 额外机制 |
|---|---|---|---|---|
| **GRPO** | (R_i − mean R) / std R | 1 / (G · \|o_i\|)，每条 rollout 总权重相同；G 只数参与训练的 rollout | [1−ε, 1+ε] | 无 |
| **DAPO** | (R_i − mean R) / std R | 1 / Σ\|o_i\|，所有步骤一视同仁 | [1−ε, 1+ε_high]，默认 ε=0.2、ε_high=0.28 | 截断过滤：到 `max_steps` 的 rollout 不参与 loss，但仍计入组均值。可用补采预算追加零方差组，但不保证补到满 batch |
| **Dr. GRPO** | R_i − mean R（不除 std） | 1 / (G · `max_steps`)，用常数代替 \|o_i\| | [1−ε, 1+ε] | 无 |
| **GiGPO** | A_E(i) + ω · A_S(i, t)，ω=1 | 1 / Σ\|o_i\| | [1−ε, 1+ε] | 步骤级优势 A_S：同一组里画面相同的步骤（anchor state）比较折扣回报 γ^(T−t)·R_i，γ=0.95 |

- 训练器把一轮里所有步骤的权重缩放到平均为 1，各步之间的相对权重不变。这样不同算法在同样的学习率下，每次参数更新的幅度相近。
- GiGPO 的 A_E 和 A_S 都不除 std（论文里的 F_norm = 1）。anchor state 按动作前页面的无障碍文本判断，在 AndroidWorld 中即当前页面的控件文本。不用截图哈希是因为状态栏时钟会变，同一页面的截图哈希也会不同。只出现一次的状态没有可比的对象，A_S 为 0。
- 4 种算法都用 `clip_epsilon` 作为下界。上界默认：DAPO 为 0.28，其余同 `clip_epsilon`（对称）；任何算法都可以用 `clip_epsilon_high` 单独设置上界。

### 算法组件

训练配置里的下列字段都可以单独设置，留空（`null`）就用所选算法的预设。控制台训练表单在「高级：算法组件」里，默认折叠、全部留空。

| 字段 | 取值 | GRPO | DAPO | Dr. GRPO | GiGPO |
|---|---|---|---|---|---|
| `advantage_std`：优势除以组内 std | `true` / `false` | 是 | 是 | 否 | 否 |
| `drop_zero_variance_groups`：舍弃 reward 全相同的组 | `true` / `false` | 否 | 是 | 否 | 否 |
| `clip_epsilon_high`：clip 上界 1 + 这个值 | 0–1 | 同 `clip_epsilon` | 0.28 | 同 `clip_epsilon` | 同 `clip_epsilon` |
| `overlong`：到 `max_steps` 的 rollout | `fail` / `mask` / `penalty` | 当作失败 | 屏蔽 | 当作失败 | 当作失败 |
| `overlong_penalty`：`penalty` 时的 reward | −1–0，默认 −0.1 | – | – | – | – |
| `loss_normalization`：每步权重的分母 | `per_rollout` / `batch_steps` / `constant` | 每条轨迹步数 \|o_i\| | 整批总步数 Σ\|o_i\| | 常数 | 整批总步数 |
| `loss_normalization_constant`：`constant` 的分母 | 1–1000，默认 `max_steps` | – | – | `max_steps` | – |
| `step_advantage_omega`：步级优势权重 ω | 0–10，0 关闭 | 0 | 0 | 0 | 1 |
| `step_advantage_gamma`：步级折扣 γ | 0–1，默认 0.95 | – | – | – | 0.95 |
| `invalid_output_reward`：无效输出轨迹的 reward | −1–0，默认 −0.2 | −0.2 | −0.2 | −0.2 | −0.2 |

- `mixed_group_resamples`：在线算法共用，默认 0、最多 3。终局 reward 全相同的组追加一整组新 seed，原轨迹不丢弃、仍进入基线；有运行时错误的组不补采。它是有预算的整组补采，不是 DAPO 论文的「持续补到满 batch」。
- `stuck_penalty`：−1–0，默认 0。连续 3 个模型步动作相同（忽略 thought）且 UI 文本或 screen hash 未变，从第三步起给该步额外负 advantage；成功轨迹不罚，终局 reward 和评测成功率不变。全失败组因此只训练有证据的卡住步，不虚构任务进度 reward。
- `drop_zero_variance_groups` 和「跳过 advantage 为 0 的步骤」不同：后者所有算法都会做，不影响分母；前者先把整组去掉，再算长度归一化的分母，被去掉的组不会稀释其余组的权重。
- `overlong` 为 `mask` 时，被屏蔽的 rollout 不训练，但仍计入组内基线；为 `penalty` 时，它的 reward 改成 `overlong_penalty`，再参与基线和训练。这里的长度是步数，不是 DAPO 论文里的 token 长度，所以没有实现论文的线性软惩罚。
- 无效输出指 JSON 不合法（或动作 schema 不符）。这样的 rollout 在出错那一步结束，这一步也作为训练行，拿这条 rollout 的负 advantage。`invalid_output_reward` 只影响训练，评测的成功率和 reward 不变。
- 组件只对在线算法生效，SFT 设置这些字段会被拒绝。
- `credit_assignment="local"` 改用局部信用分配：成功轨迹的已确认重复步不训练，失败轨迹普通前缀置零，只惩罚非法输出、错误 `terminate` 和已确认卡住步；默认 `null` 保持终局 advantage 分配。
- 组合示例：GRPO 加 `loss_normalization=batch_steps` 和 `clip_epsilon_high=0.28`，就是去掉截断过滤、且不启用补采预算的 DAPO；Dr. GRPO 加 `step_advantage_omega=1`，接近 GiGPO，只差长度归一化的分母。

### 各算法解决什么问题

```mermaid
flowchart LR
    G["GRPO<br/>组内归一化<br/>每条 rollout 等权"]
    G -->|"长失败 rollout 每步惩罚被摊薄<br/>上界太紧压低探索"| D["DAPO<br/>步骤等权 · clip-higher<br/>截断过滤"]
    G -->|"除以 std 偏向太易或太难的题<br/>除以长度偏向长失败"| R["Dr. GRPO<br/>去掉 std 和长度归一"]
    G -->|"整条 rollout 共用一个 advantage<br/>分不清哪一步走对了"| I["GiGPO<br/>加上相同状态的<br/>步骤级 advantage"]
```

- **GRPO**（DeepSeekMath）：每条 rollout 先在内部对步骤求平均，再在组内求平均。问题在于，advantage 为负时，越长的 rollout 每一步分到的惩罚越小。AndroidWorld 里一次 50 步的失败，每一步只受 1/50 的惩罚。
- **DAPO**：所有步骤直接平均，长 rollout 不再被摊薄。上界放宽到 0.28，让低概率但正确的动作更容易被提高，避免熵塌缩。被步数上限截断的 rollout 可能只是「还没走完」，不当作失败惩罚。论文还有动态采样：丢掉 reward 全相同的组后继续采样，直到 batch 填满。本平台可用 `mixed_group_resamples` 做有限次整组补采，原轨迹保留，但不保证填满 batch。
- **Dr. GRPO**：指出 GRPO 的两个偏差。除以 std 会让 reward 方差小的组（太容易或太难的题）权重偏大。除以 |o_i| 会让错误回答倾向于变长。去掉这两项后，loss 对应带均值基线的 Monte Carlo 策略梯度。
- **GiGPO**：多步 agent 任务里，整条 rollout 只有一个 reward，同一条里每一步拿到同样的 advantage。如果几条 rollout 经过了同一个页面状态，就能比较它们在这个状态下选了不同动作后的回报，单独奖励或惩罚这一步。这一步计算只用已有的 rollout，不需要额外采样。AndroidWorld 的重复页面很多（同一个 App 的列表页、详情页），适合用这种方法比较动作。

### 怎么选

| 场景 | 推荐 | 原因 |
|---|---|---|
| AndroidWorld 这类长步数多步任务（默认） | Dr. GRPO | 不按 rollout 长度归一，短的的成功轨迹不会被压低权重；advantage 不除 std |
| 和早期实验对比、作为基线 | GRPO | 实现最简单 |
| 题目太简单或太难，很多组的 reward 全相同 | `mixed_group_resamples`、GiGPO，或换题目集 | 整组补采用新 seed 增加出现混合 reward 的机会，原轨迹不丢；GiGPO 在都通关的组里仍能区分步数多少。根本办法是让题目难度和模型能力匹配 |
| `max_steps` 设得偏小，很多 rollout 被截断 | DAPO | 截断过滤不把「没走完」当失败 |
| 失败 rollout 越来越长、模型学会拖步数 | DAPO 或 Dr. GRPO | 两者都不再按 rollout 长度摊薄惩罚 |
| 题目难度差异大，不想让 std 放大少数组 | Dr. GRPO | advantage 不除 std |
| 长 rollout、需要知道是哪一步走错 | GiGPO | AndroidWorld 的状态会重复出现，最能发挥步骤级 advantage |
| rollout 之间几乎不会经过相同状态 | 不要用 GiGPO | A_S 几乎全为 0，退化成不除 std 的 GRPO |

**实现与论文的差异**：

- 都没有 KL 项（β = 0）。DAPO 和 Dr. GRPO 原文就去掉了 KL；GRPO 和 GiGPO 原文有 KL，这里省掉了。
- 没有完整实现 DAPO 的动态采样（持续补采到满 batch）。`mixed_group_resamples` 只对零方差组追加有限次整组采样，因此每轮有效样本数可能多于 `tasks_per_round × group_size`，但仍不保证每组都有非零终局 advantage。
- DAPO 的 soft overlong punishment 按 token 长度线性扣分，这里没有实现；可以用 `overlong=penalty` 给到 `max_steps` 的 rollout 一个固定的负 reward。
- 每轮的样本训练 `epochs` 遍，每 `gradient_accumulation` 个样本做一次 optimizer step（默认 1，即每个样本一次）。论文是把一个 batch 切成 mini-batch 更新，两者的更新次数和每次的样本数不同。
- AndroidWorld 已跑过 v8 GRPO 多轮与同请求多 checkpoint 对照；早期二值 reward 的 11 轮实验没有显示相对 SFT 的可靠收益，所以不能根据训练分布内的成功率或重复率下降宣称泛化提升。算法推荐仍需结合同请求多 seed 评测，不把单轮 rollout 指标直接当成 AndroidWorld 泛化结论。
- 带 history 的 checkpoint 已可用于在线 RL：rollout 训练行按采样 checkpoint 的 `output_format`、`history_steps` 和 `history_outcomes` 重建 prompt，训练时再从实际 rollout 行继承输出格式，保证 train/serve 协议一致。实现与限制见 [docs/rl.md](docs/rl.md)。

参考：[DeepSeekMath（GRPO）](https://arxiv.org/abs/2402.03300)、[DAPO](https://arxiv.org/abs/2503.14476)、[Dr. GRPO](https://arxiv.org/abs/2503.20783)、[GiGPO](https://arxiv.org/abs/2505.10978)。

## Firecracker 优化

Firecracker 是默认 runtime。下面的优化按上线顺序排列，数字均来自 AMD + KVM 测试环境（`/home` 为机械盘）的实测。

### 优化前后

| 指标 | 优化前 | 优化后 |
|---|---|---|
| 单个 sandbox 就绪 | 冷启动 19–27 秒 | 模板克隆 0.72–0.92 秒 |
| 2 个并发启动 | 88–129 秒（整盘复制 rootfs） | 克隆 1 秒内 |
| 16 个并发启动 | 写满 `/home`，30/32 rollout 出错 | 克隆 1.81 秒全部就绪 |
| 每个 sandbox 磁盘 | 复制约 4.3 GB rootfs | COW 文件，空闲时不到 0.1 MB |
| 每个 sandbox 内存 | 2 GB | 就绪时 PSS 约 180 MB，做完任务 375–815 MB |
| 16 个 sandbox 占内存 | 约 32 GB | 约 1.9 GB（MemAvailable 减少量） |
| snapshot→restore 就绪 | 100–111 秒或失败 | 0.47–0.6 秒 |

```mermaid
xychart-beta
    title "sandbox 就绪耗时（秒）"
    x-axis ["冷启动（单个）", "旧冷启动（2 并发）", "模板克隆（4 并发）", "模板克隆（16 并发总计）"]
    y-axis "秒" 0 --> 130
    bar [27, 129, 0.92, 1.81]
```

表中的启动与克隆耗时不包括 AndroidWorld 每步的 App 内部状态查询和 `is_successful` 判分。

### 1. device-mapper 快照盘：不再复制 rootfs

guest 是 Debian + Docker 里跑 Redroid，根盘必须可写。原来每个 sandbox 完整复制一份约 4.3 GB 的 rootfs，16 个并发就把 `/home` 写满，同盘的 MinIO 掉线，截图上传失败。

现在所有 sandbox 共享一个只读底座镜像，每个 sandbox 只有一个稀疏 COW 文件：

```mermaid
flowchart TB
    Base["android-rootfs.ext4<br/>只读 loop 设备（共享）"]
    Base --> D1["/dev/mapper/alvarez-a<br/>dm-snapshot"] --> C1["a.cow（稀疏）"]
    Base --> D2["/dev/mapper/alvarez-b<br/>dm-snapshot"] --> C2["b.cow（稀疏）"]
    Base --> D3["/dev/mapper/alvarez-c<br/>dm-snapshot"] --> C3["c.cow（稀疏）"]
```

- 磁盘准备 0.06–0.15 秒，写 200 MiB 后底座镜像不变，sandbox 之间互不可见。
- COW 文件由 flock 标记属主，进程崩溃后，下一个 runtime 只清理无人持锁的残留。

### 2. 模板快照克隆：约 20 秒冷启动变成不到 1 秒

冷启动一次 Android，空闲 90 秒（等 `apexd` 等后台任务跑完）后做 Full 快照。内存文件加上同一时刻的磁盘就是模板（`memory.bin`、`snapshot.bin`、只读 `rootfs.ext4`，共约 8 GB）。之后每个 `create()` 直接 `/snapshot/load`。

快照里写死了 guest IP、TAP 名和磁盘路径，所以要让所有 sandbox 内部看起来完全一样：

```mermaid
flowchart LR
    subgraph Host["宿主机"]
        HV["veth alv-xxxx<br/>每个 sandbox 唯一的 /30"]
        ADB["host ADB<br/>随机端口 20000–59999"]
    end
    subgraph NS["网络 + 挂载命名空间 alv-xxxx"]
        V0["veth0"]
        TAP["alvtap0<br/>192.168.250.1"]
        Drive["rootfs/drive<br/>bind mount ← 自己的 dm 盘"]
        FCP["firecracker"]
    end
    Guest["guest eth0<br/>192.168.250.2"]
    ADB -->|DNAT → 5555| HV --- V0
    V0 -->|NAT| TAP --- Guest
    Drive --- FCP --- Guest
```

- **网络**：每个 sandbox 一个网络命名空间，里面的 TAP 名 `alvtap0` 和 guest 地址 `192.168.250.2` 都相同，通过 veth + NAT 映射到宿主机上唯一的 /30。
- **磁盘**：Firecracker 1.14 没有 `drive_overrides`。用 `ip netns exec` 启动时会得到私有挂载命名空间，在里面把自己的 dm 盘 bind mount 到固定占位路径 `rootfs/drive`，宿主机看不到。
- **内存**：`memory.bin` 按 `MAP_PRIVATE` 映射，没改过的页所有克隆共享页缓存，所以 16 个克隆只多占约 1.9 GB。
- **时钟**：克隆后 guest 时间停在模板时刻（落后 3–6 分钟），就绪后 `su 0 date @<now>` 校正，偏差 ≤ 0.5 秒。
- **ADB**：崩溃 sandbox 所在的地址和端口会在 host ADB 里卡成 offline 34–80 秒。每个 sandbox 换一个新的宿主机侧端口，0.58 秒就绪。
- **模板 id**：对 Firecracker 和内核的 SHA-256、rootfs 路径/大小/mtime、VM 配置取哈希。任何一项变了，旧模板自动不再使用；加载失败就冷启动一次，并在本进程内跳过这个模板。
- **页缓存预读**：模板不在页缓存时第一个克隆要 36 秒，第一个任务还会超时。worker 启动时后台顺序读一遍模板（约 47 秒），之后第一个克隆 0.64 秒就绪。

### 3. 网络隔离：guest 只能访问 fixture

命名空间的 FORWARD 链只放行到 fixture 端口（18090）的新连接，回包靠 conntrack 放行，其余从 guest 发出的流量一律 DROP。实测 guest 访问控制台端口 8600 和 PostgreSQL 主机都被拦截。

### 4. snapshot→restore 修复

- restore 前不再 `PUT /network-interfaces`：Firecracker 规定加载快照前不能配置设备，原来每次都返回 400。
- snapshot 前和 destroy 前先 `adb disconnect`，避免 host ADB 把冻结的 guest 卡在 offline 约 100 秒。
- 新快照成功后删除同 sandbox 的旧快照（每份 2.1 GB）。

restore 到就绪从 100–111 秒（或失败）降到 0.47–0.6 秒。

## 其他优化

| 优化 | 效果 |
|---|---|
| 调度批量派发：`Scheduler.run_until_idle()` 每个 tick 派发到队列空或容量满 | 评测、rollout 组的任务同一秒开始，不再每秒一个 |
| UI dump 复用：`observe` 直接用上一次 `execute` 结尾的 dump | 减少重复读取 UI 层级的开销 |
| 刚启动后第一个任务的重试：等 fixture 时 dump 失败继续轮询 | Firecracker 冷启动 16 并发 48 个首任务全部成功 |
| H800 SFT：真实 micro-batch、CPU 预处理缓存、关闭梯度检查点 | 减少重复计算；长截图训练仍建议开启梯度检查点以节省显存 |
| Qwen3-VL 改用 sglang（之前走 HF） | 支持连续批处理 |
| H800 rollout 改用 sglang（连续批处理） | 并发处理多个轨迹的推理请求 |
| H800 在线 RL 按 run 常驻 pod：训练 worker 常驻、sglang 每轮热更新权重 | 减少每轮重新启动服务和加载权重的时间 |
| H800 训练装 flash-linear-attention + causal-conv1d（线性注意力层的 kernel） | dr_grpo 训练快 35%（Triton 缓存热时 47 → 31 秒 / 32 行） |
| 在线 RL 关闭梯度检查点、预处理缓存 | 训练快 21%（显存 20 → 30 GB）；old_logprob 与训练共用预处理，预处理时间减半 |
| 策略 logprob 只对 completion 位置做 fp32 log_softmax | 每行少约 1.3 GB 显存（24.8 万词表 × 约 1300 个 prompt token） |
| GRPO logprob 按采样 temperature 计算 | 使训练与采样使用相同的温度缩放 |
| 截图直传 MinIO + 每日按引用 GC | 本地不堆积 PNG，只删 30 天以上且无引用的对象 |
| 训练 Pod 按模型大小申请卡数：`tensor_parallel_size()` 按权重算 | 1B / 8B 一卡，两个 35B 两卡；SFT、评测、rollout 用同一函数，不会给 35B 只申请一卡然后 OOM |
| Qwen3.6-35B-A3B 双卡 SFT 冒烟 | 权重加载 6.5 分钟、训练 0.98 样本/秒，loss 0.69 → 0.14；device 0 偶发 allocator 重试 |

## 已知限制

- worker 的 sandbox 句柄在进程内，worker 重启后不能接管丢失的 sandbox；不承诺 exactly-once。
- 克隆再做 Full 快照仍会写出全部 2 GB 内存（约 16 秒，慢在机械盘）。
- 崩溃 sandbox 留下的 ADB offline 条目会在共享 ADB 容器里累积，要重启 adb host runtime 服务才清掉。
- 模板约 8 GB，rootfs、内核、Firecracker 或 VM 配置变了要重做；旧模板手动删除，有 sandbox 在用时不能改或删。
- 推理与训练全部在 H800，没有 GPU 回落路径：H800 排队或被抢占时，评测和训练就等。35B 基座每个 Deployment 至少 2 张卡，一模型一 Pod。
- 35B 的 SFT 用 `device_map="auto"` 按层均分到两张卡，没有设 `max_memory`；视觉塔和激活集中在 device 0，序列特别长时可能触发 allocator OOM（重试成功，但会变慢）。
- H800 在线 RL 每个 run 常驻多张 H800（训练 worker + sglang rollout 服务），包括空闲阶段，run 结束才释放。H800 是 best-effort 资源，集群会把常驻 pod 挪到别的节点；挪到没有镜像的节点要重新拉镜像（约 5.5 分钟），worker 和 rollout 服务会从当前轮继续。人为卡死触发 livenessProbe 重启、单轮重启超过 5 次让 run 失败，只有单测覆盖，没在集群上实测。所有 H800 Pod 用 `sglang_v0.5.23:base` 镜像，其 sglang 补丁依赖内部实现，换镜像前要重新探测。
- AndroidWorld 的分数跨天不可复现，比较模型必须放进同一个评测请求；跨天的绝对分数只作参考。
- 在线 RL 已在 AndroidWorld 上跑过 GRPO / DAPO，同请求对照没有显示相对 SFT 的可靠收益；带 history 的 checkpoint 协议已打通。

## 相关文档

- [docs/rsi.md](docs/rsi.md) — RSI 迭代操作手册：并发录制、质量检查、成对验收、断点和排障。
- [docs/sft.md](docs/sft.md) — 监督微调设计：数据契约、loss 掩码、LoRA、多卡、续训、服务与评测。
- [docs/rl.md](docs/rl.md) — 在线强化学习设计：rollout、reward、advantage、常驻 Pod、失败模式。
- [docs/firecracker-template-clone.md](docs/firecracker-template-clone.md) — 模板快照克隆的制作与排障记录。
- [docs/adr/0001-local-environment.md](docs/adr/0001-local-environment.md) — 控制面与 H800 的环境约定。
- [WORKLOG.md](WORKLOG.md) — 按日期的实验记录、测量数字和失败结论。
- [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) — 交付状态、部署与维护契约。
