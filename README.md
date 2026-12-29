# AlvarezGUI

AlvarezGUI 用视觉语言模型操作 Android 应用和 Linux 桌面，记录每一步的截图、模型输出、动作和任务判分。可以在同一批题上对比多个模型，检查失败轨迹，用教师示范做监督微调（SFT），或在沙箱中在线采样做强化学习（RL）。RSI 把弱题诊断、补录、续训和成对验收串成一轮可追溯的实验。

**第一次使用**：[快速开始](#快速开始) 启动本地控制面和存储，不需要 GPU 或虚拟机。要让任务真正运行，还需要 [沙箱 Worker](docs/sandbox.md)；真实模型推理和训练另需 H800 Launcher 与 CFS。已有平台账号可以直接看 [使用教程](#使用教程) 和 [评测口径](#评测口径)。

## 整体架构

架构图按职责划分，不绑定具体主机。`× N` 表示各类 Worker 可独立扩容，不代表每类实例数相同，也不是单个 Worker 的沙箱并发数。

```mermaid
flowchart TB
    Console["实验控制台"] --> API
    subgraph CP["控制面"]
        API["FastAPI"] --> PG[("PostgreSQL<br/>任务、轨迹与实验状态")]
        Sched["Scheduler"] <--> PG
        Sched --> Queue[("Redis Streams<br/>按运行时分流任务")]
        API --> RSI["RSI 迭代<br/>诊断、录制与裁决"]
        Launcher["训练与部署 Launcher"] <--> API
    end

    subgraph Runtime["沙箱执行池"]
        FC["Firecracker Worker × N<br/>Android microVM"]
        DK["Emulator Worker × N<br/>官方 Android Emulator 实例池"]
        OW["OSWorld Worker × N<br/>Ubuntu 桌面容器"]
    end
    Queue -->|firecracker| FC
    Queue -->|emulator| DK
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

    RSI --> Teacher["教师录制 Worker × N<br/>Firecracker / 共享 Emulator 独占租约"]
    Teacher <-->|截图与动作| Gateway["教师模型网关"]
    Teacher -->|成功示范| Review["完整性校验与按题采样"]
    Review -->|发布续训集| CFS
```

- **控制面**：FastAPI 提供控制台和 API；PostgreSQL 保存任务、episode、步骤、租约、模型、训练与评测记录。Scheduler 只向有可用容量的后端派发，Redis Streams 传任务标识和远程生命周期命令。
- **执行池**：每个 Worker 只消费一种后端。初始化成功后创建租约；每步获取观测、调用模型、校验动作、执行并记录结果。队列截图上传 MinIO，DB 存 URI。沙箱生命周期和部署见 [docs/sandbox.md](docs/sandbox.md)。
- **训练与推理**：独立 Launcher 在 H800 集群创建按需 Deployment，使用 CFS 交换数据、源码快照、日志和权重。在线 RL 优先在每个 run 内复用训练和采样服务，逐轮切换策略。LoRA 合并在控制机 Docker 中执行，不申请 H800。
- **教师录制**：不消费评测队列。普通题在控制机直接启动 Firecracker，设备题向同机弹性池借用独占设备。教师通过独立图文网关推理；开始前确认截图、题面及历史获准送往该服务。

## 快速开始

下面以**新建、隔离的本地环境**为例。已有平台请跳过建库和初始化，只核对待执行的迁移及服务配置。所有命令都在仓库根目录执行。需要 Python 3.12、[uv](https://docs.astral.sh/uv/)、Docker Compose v2 和可访问 Compose 中固定镜像的环境。

### 1. 建立环境

```bash
test -e .env || cp .env.example .env
test -d .venv || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e . requests Pillow pytest
.venv/bin/python -c 'import alvarezgui.server; print("server imports OK")'
```

只在新工作区创建 `.venv`，不要重建正在运行的 Worker 环境。`pyproject.toml` 声明平台依赖，但当前 `uv.lock` 尚未包含 `python-multipart`，服务导入链还使用 `requests`，图片处理使用 Pillow；这里直接安装项目与补充包，不假设仅用冻结锁文件就能启动。AndroidWorld、OSWorld 和 GPU 镜像的依赖另行准备。

编辑未纳入版本控制的 `.env`，替换 `POSTGRES_PASSWORD`、`MINIO_ROOT_PASSWORD` 和 `CONSOLE_PASSWORD`，不要沿用示例密码。示例只对本机开放控制台，设定 `ALVAREZ_SERVER_MODE=control_plane`。代码未配置时默认 `all`，会连同本地 Worker 一起启动。不要把旧配置的 `fake` 或 `docker` 当作运行时；`fake_policy` 只是一种测试策略。

### 2. 启动存储并初始化空库

```bash
docker compose up -d --wait
docker compose ps
```

Compose 只启动 PostgreSQL（15432）、Redis（16379）、MinIO（S3 19000，管理页 19001）。在 `http://127.0.0.1:19001` 登录 MinIO，新建与 `MINIO_BUCKET` 一致的私有桶（默认 `alvarez`）。以下命令**仅用于全新空库**，每个文件一个事务，遇错停止：

```bash
for sql in migrations/*.sql; do
  printf 'Applying %s\n' "$sql"
  docker compose exec -T postgres sh -c \
    'psql -X -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB" --single-transaction -f -' \
    < "$sql" || break
done
```

确认所有文件执行成功再继续。现有数据库先备份并对照部署记录，**不要重放早期限制后端的 SQL**。[028](migrations/028_android_memory_protocol.sql) 扩展数据集和评测的输出协议，[029](migrations/029_rsi_strategies.sql) 增加 RSI 策略版本表，[030](migrations/030_rsi_student_deployment.sql) 增加临时学生部署归属（升级控制面、任务调度和 H800 Launcher 前必须先执行）；已有库只执行尚未应用的迁移。`026` 是截图 GC 执行删除的前置条件；`027` 增加训练配方表和评测对照模型保护字段，**即使不使用配方，也要先迁移再启用新版训练 API**。启用记忆协议前，同步更新控制面、Console、RSI 脚本、两种 Android Worker、H800 Launcher 和模型服务。

[031](migrations/031_emulator_runtime.sql) 把模拟器后端统一为 `emulator`。升级前停止接单，确认旧任务和生命周期队列无待处理消息、无租约或交互会话，停掉旧写入端并备份数据库。按单事务执行迁移，再同步升级控制面、Launcher 和各 Worker；不要让旧 Worker 消费新任务。核验节点心跳、`alvarez:tasks:emulator` 和生命周期队列后恢复接单。旧环境变量仍可读，新配置用 `ALVAREZ_EMULATOR_*`。训练和评测的设备分配规则不变。

### 3. 启动并验收控制面

```bash
.venv/bin/python -m alvarezgui.server
```

打开 `http://127.0.0.1:8600/`，用 `CONSOLE_PASSWORD` 登录。检查「资源总览」能显示队列、「数据管理」能列出内置题目集。纯控制面没有本地节点、模型和训练数据是正常现象。也可在另一个终端运行下文的 [只读请求](#api-示例)。

### 4. 接入执行和训练资源

| 目标 | 还需要什么 | 验收信号 |
|---|---|---|
| 跑一个固定策略的 Android 冒烟任务 | Firecracker 主机、内核、rootfs、ADB 和截图桥，Worker 配 `MODEL_BACKEND=fake_policy` | 节点 `READY`，任务能分配、产生步骤、销毁；不要求成功解题 |
| 评测完整 AndroidWorld | 两种 Android Worker、上游依赖、完整模型、`MODEL_BACKEND=http`、Launcher | 同一个 `eval_id` 下两种后端都有完成记录 |
| 评测 OSWorld | 固定 checkout、Docker/QEMU、Ubuntu qcow2、桌面动作协议 | 先通过单题环境冒烟，再查判分覆盖率 |
| 只做 SFT | 完整底座、可读的训练文件和图片、CFS、Launcher；LoRA 还需合并环境 | 计划预览通过，训练后能找到完整模型；不做评测时不需要沙箱 |
| 在线 RL / RSI | RL 用匹配训练池的 Worker；RSI 另需教师网关、控制机录制环境、完整回放血缘 | RL 有 rollout 组；RSI 有新增轨迹、QC 和成对评测 |

服务按进程读取配置。`Settings` 读取仓库工作目录的 `.env` 和进程环境；部署用的 `var/platform.env`、`var/emulator.env`、`var/osworld.env` 由各服务管理器加载，不会都由 `server` 自动读取。多节点须使用各节点可达的共享地址，不能复制本地回环地址。详见 [节点配置](docs/sandbox.md#节点配置)。

## 使用教程

控制台「使用教程」直接渲染这份 README。点击[相关文档](#相关文档)中的阅读入口，可在弹窗内阅读全文，点击「返回」回到原来的阅读位置。源码和目录链接请在代码仓库中打开。

### 资源总览与数据管理

1. 确认节点在线、后端匹配、并发有余量。节点容量、已租用的 sandbox、模型 Pod 和弹性池热备分别计数，不能相加。看不到远端来宾的本地健康检查时会显示 `REMOTE`。
2. 通过 `POST /internal/v1/model-versions` 登记已有权重（`version`、`base_model`、`checkpoint_uri`），登记不会下载模型。资源页区分完整模型、LoRA 和 checkpoint。训练、评测、RSI 选择**完整权重**，包括符合条件的完整 checkpoint；adapter 必须先合并。选择已合并版本做 LoRA SFT，平台根据 `merged_from` 追溯原 adapter 续训，不是再叠一层 LoRA。
3. 「上线」为版本保留公共 H800 服务，供交互或明确选择该服务的录制使用，用完需下线。**复用 GPU 池，不按模型名共享实验端点**：RL 绑定 `run_id`，评测绑定 `eval_id` 和模型版本，RSI 临时学生绑定 `round_id`。专属端点撤回后等待原服务恢复，公共服务上线不能替代它。升级时请同步控制面、Launcher 和所有沙箱消费者，避免旧消费者继续按版本回退。
4. 在数据页检查任务集的 `purpose`、数据集的 `schema_version` 与 `output_format`，抽看截图、历史、目标和质检报告。训练集是模型决策行，题目集是待执行的 `task_type + app_image` 列表，二者不能互换。数据包格式见 [SFT 上传与导出](docs/sft.md#上传注册和导出)。

自定义题集用 `POST /api/v1/task-sets/upload` 上传，表单字段为 `name`、`label`、`purpose`（`train` 或 `eval`）、`file`（JSON 数组或含 `tasks` 的对象）。文件保存在 `${ALVAREZ_DATA_DIR}/task-sets/`。AndroidWorld 上传按训练 `0–999`、评测 `1000000–1000999` 检查 seed 区间；**区间合规不等于能正式评测**，正式请求只接受已预检的固定题面。

### 模型评测

在「模型评测」选择 1–6 个完整版本和一个评测集。建议先用小集合验证环境，正式比较把新旧模型放进**同一请求**，设温度 0，固定步数策略、题集版本及 Worker 配置。提交后查看每个模型的就绪状态、总进度和 trial 明细，点击轨迹逐步比对动作前截图、原始输出、实际动作和最终画面。

- **AndroidWorld**：选 `android_world-eval` 和官方步数。平台自动按题分配后端，汇总可能为 `mixed`，这不是可配置的 Worker 类型。用于后续 RSI 诊断时选每题 4 次、起始 seed 0。
- **OSWorld**：选 `osworld-eval-verified`，明确固定步数和桌面协议。正式队列默认 `reference`，调试可用 `fast`；必须注明时序和题目范围。见 [OSWorld 手册](docs/osworld.md)。

### 训练实验

| 场景 | 新建实验时的关键选择 | 提交前检查 |
|---|---|---|
| SFT | `dataset_version`、完整底座、LoRA 或全参、与数据一致的输出格式；可选 merger 和课程计划 | 先预览各阶段曝光、权重、更新次数和学习率；只训练将 `eval_trials` 设为 0 |
| 在线 RL | `train_set`、匹配的 `runtime_backend`、`tasks_per_round`、`group_size`、轮数、采样温度和 `max_steps` | 估算每轮沙箱和 GPU 占用；训练后评测集独立选择 |
| 训练后评测 | 选择 `eval_set` 或 `eval_tasks`，设置 `eval_trials` 和 `eval_step_budget`；「自动评测对照模型」可选完整权重，与新模型同场评测 | LoRA 等合并后再评；`eval_seed` 留空沿用训练 seed，用于 RSI 诊断时选 `official`、每题 4 次、`eval_seed=0` |

**复用 SFT 配方**：在「新建训练实验」选择 SFT，或从已有实验点「复用配置」。填写配方名称后点「保存为新版本」，同名保存不覆盖旧版，也不会启动训练。下次选择版本并点「载入配方」，可复用学习率调度、预热、课程采样等参数。模型、数据集和评测设置仍以当前表单为准，换数据集后请重新预览。[配方说明与 API 示例](docs/sft.md#保存与复用-sft-配方)

`RUNNING` 表示任务已认领，不代表已完成首个 batch。先看日志区分等待 GPU、拉镜像、加载权重、预处理和训练。SFT 看 loss、学习率、梯度与更新次数，RL 还要看有判分的组、熵、重复率和跳过轮数。点击 rollout 或 trial 查看轨迹，按 `run_id`、`eval_id`、`episode_id` 关联日志。详见 [SFT 监控排障](docs/sft.md#训练进度与指标排障) 和 [RL 失败模式](docs/rl.md#5-失败模式与排查)。

**在线 RL 的 k3 监控**：在「训练实验 → 实验详情 → 指标监控」查看每轮 SGLang 采样与训练器复算的 logprob 偏差。支持的 Qwen MoE 模型可选「完整 MoE 路由回放（R³）」，默认关闭，要求专属 SGLang 服务、温度 1、微批量 1。k3 下降表示两端更一致，不能代替 AndroidWorld 成功率评测。见 [诊断与回放配置](docs/rl.md#采样与训练一致性诊断) 和 [Joint v1 配对复算结果](docs/rl.md#joint-v1-配对复算)。

### 真机实测与手机 Agent

「真机实测」中的 Device Lab 直接在当前服务进程的 Runtime 建会话，不走调度队列。纯控制面不能代替远端 Worker 创建本地设备。可手工点击、拖动、输入，或让已上线模型操作并回看步骤。每个进程最多 4 个会话，重启不恢复，使用后主动销毁；会话不自动进入训练集。

想保留示范时，全程手动操作，点击「完成任务」后选择「保存教师轨迹」。非自由模式还必须通过任务判分，混有模型步骤的会话不能直接保存。录制文件和动作前截图写入 `${ALVAREZ_DATA_DIR}/teacher-console/`，可回放，刷新画面本身不是一个动作。

真实手机可安装 [Android Agent APK](android-agent/README.md)，通过无障碍服务操作，不需要 root 或连接 ADB。真实手机 API 需独立 `ALVAREZ_PHONE_API_TOKEN`（至少 32 字符，默认关闭）。在启用网络的 Firecracker 中还可安装 APK 做内网联调；APK 和 Console 模型控制不能同时接管设备。不要在未脱敏的个人设备上录制。

Mac 本机实测预览版见 [Mac Agent 构建与权限说明](mac-agent/README.md)。默认只截取单窗口，可显式选择同应用多窗口或主屏全桌面。全桌面可能上传其他应用的可见内容。默认逐步确认，选择全双工后可在确认的步数内连续操作，支持中途更换目标、中文听写和本机输入记忆。平台模式使用独立的 `ALVAREZ_MAC_API_TOKEN` 获取在线模型列表（默认关闭）；直连模式手填获授权的推理地址、版本和推理令牌，不经控制面。这不是 OSWorld 官方评测环境。

### RSI 迭代

Console「06 · RSI 迭代」会自动选择当前基线和可用评测，预览题目数及计划示范数。直接点「新建一轮并诊断」，核对每题的技能与数量。仅在需要调整教师、回放、训练配方或查看验收门槛时展开「高级设置」。预览和保存不调用教师，诊断不启动录制或训练。

新建轮次默认使用 `thought-memory-action-v2`，教师与学生都能看到最近 16 步和本任务的工作记忆。要沿用 `thought-action-v1`，选择对应的 LoRA + 视觉 merger 配方。建轮时固定录制和训练协议，恢复旧轮不会自动升级。配方不改变底座对照和验收规则。

从完整模型的已结束评测中诊断 0/4 的操作题，核对缺失技能、录制条数和恢复要求。**点击开始录制后会自动构建数据集、提交训练、合并并评测**，不是只采集样本。教师在训练 seed 的新沙箱里操作，不直接拿评测轨迹当示范。默认 Firecracker 8 题、Emulator 2 题并发，同题串行。

在教师原始轨迹中查截图绑定、误操作和排除原因。训练完成后按题比较同场的新旧模型，人工触发裁决。净涨、靶题提升、旧题回归、超时和基础设施异常都影响采纳；实验轮不能晋级。完整条件及暂停恢复见 [RSI 手册](docs/rsi.md)。

## 评测口径

- **AndroidWorld 起点对照**：默认 A 保留预开应用。`POST /api/v1/evaluations` 可用 `home_open_app_versions: ["版本 C"]` 为所选版本开启桌面起始，限全 AndroidWorld 请求。同权重对照用指向同一 checkpoint 的两个不同版本名，并同时放入 `model_versions`。C 初始化后回桌面，允许模型输出 `{"type":"open_app","app_name":"Clock"}`（保留原协议的 thought、memory 等字段），每次尝试占一步，不传目标应用。C 不预选秒表；Browser 题仍是 WebView Shell 适配，模型主动打开后才显示题目页。此对照不等于官方全原生环境，不能用它替代 RSI 常规晋级对照。

- **题面和重跑**：正式 `android_world:<任务名>:1000000` 使用冻结题面，不允许改写 `instruction`。请求的 `seed` 是 trial 起点，不会改变 `app_image` 内的题面参数。两模型 × 116 题 × 4 次 = 928 个逻辑 trial，不是 928 道独立问题。跨天日期、设备状态、服务批处理都可能影响结果，即便温度为 0 也不要跨批算提升。
- **预算**：评测 API 缺省 `step_budget=fixed, max_steps=5`；控制台默认官方步数。`official` 仅对 AndroidWorld 使用 `int(10 × complexity)`（10–120 步），其他任务仍用请求中的 `max_steps`。不要混比旧固定 50 步和官方预算。
- **分母**：`finished` 包括取消和基础设施 `error`，`scored` 排除两者，但包括 `invalid_output`、`max_steps` 和 `unsuccessful`。成功率是成功 trial / `scored`。`pass@k` 是有有效 trial 的题中至少成功一次的题占比；若有缺测要同时报覆盖，不能当作完整 k 次配对。
- **终止**：AndroidWorld 通常在 `terminate` 时读任务分数，`total` 可有部分分，满分才成功。OSWorld 在最后一个合法动作耗尽预算时也判分。`graded`、`grading_coverage`、`mean_graded_reward` 与平台 `scored` 不是同一口径。
- **评测与重试**：正式评测每步只接受一次模型输出，格式非法保留原始输出并记 `invalid_output`，不提示重问、不执行猜测动作。AndroidWorld 与 OSWorld 同协议的 Base / SFT 对照统一历史窗口（最多 16 步）和输出预算，不加基座专属提示。基础设施错误按原槽位退避补跑，自动最多 6 次总尝试。修复后可手动重跑出错 trial，通用评测汇总按槽位取最后一次；RSI 双模型正式验收必须补齐全部 928 个可计分 trial，缺一不可。

## API 示例

浏览器使用登录会话；程序使用 `Authorization: Bearer <控制台密码>`。以下 Bash 示例在同一终端执行，远程访问使用受保护的 HTTPS 入口。勿在日志中打印密码。

```bash
BASE=http://127.0.0.1:8600
read -rs -p 'Console password: ' CONSOLE_PASSWORD; printf '\n'
api() {
  curl -fsS -H "Authorization: Bearer $CONSOLE_PASSWORD" "$@"
}
api "$BASE/api/v1/overview"
api "$BASE/api/v1/catalog"
api "$BASE/api/v1/task-sets/android_world-eval"
```

创建任务、训练或评测必须提供非空 `Idempotency-Key`。相同键和相同请求重试复用原记录，改参数后复用键会返回 409。仅在准备好 Worker 后运行下例，替换 `policy_version` 为已上线版本；隔离的固定策略冒烟可沿用示例名。

```bash
api -H 'Content-Type: application/json' -H 'Idempotency-Key: settings-smoke-001' \
  -d '{"task_type":"android_launch_smoke","instruction":"Open Android Settings.","app_image":"builtin:settings","policy_version":"smoke-policy","max_steps":3,"runtime_backend":"firecracker"}' \
  "$BASE/api/v1/tasks"
```

真实模型评测请求示例（替换版本名后提交将消耗 H800 和沙箱资源）。直接 API 接收 `tasks` 数组，不是题目集名称。取完整集合可用 `/api/v1/catalog` 中相应的 `task_sets[].tasks`；不要将带预览字段的题目详情原样回传。

```bash
api -H 'Content-Type: application/json' -H 'Idempotency-Key: paired-example-001' \
  -d '{"model_versions":["baseline","candidate"],"tasks":[{"task_type":"android_world","app_image":"android_world:ExpenseDeleteSingle:1000000"}],"trials_per_task":1,"temperature":0,"step_budget":"official","runtime_backend":"auto"}' \
  "$BASE/api/v1/evaluations"
```

| 需要查看 | 路径（均为 GET） |
|---|---|
| 任务和轨迹 | `/api/v1/tasks/{task_id}`、`/api/v1/episodes/{episode_id}` |
| 节点资源 | `/api/v1/overview`、`/api/v1/sandboxes?node_id={node_id}` |
| SFT 配方及各版本参数 | `/api/v1/training/recipes` |
| 训练 | `/api/v1/training/runs/{run_id}`、其下 `/metrics`、`/rollouts` |
| 评测 | `/api/v1/evaluations/{eval_id}` |
| 数据 | `/api/v1/datasets/{version}/rows`、`/api/v1/datasets/{version}/qc` |
| RSI | `/api/v1/rsi/champion`、`/api/v1/rsi/strategies`、`/api/v1/rsi/strategies/preview`、`/api/v1/rsi/rounds/{round_id}` |

接口实现见 [app.py](src/alvarezgui/app.py) 和 [device_lab.py](src/alvarezgui/device_lab.py)。完成后 `unset CONSOLE_PASSWORD`。

## 数据从哪来

```mermaid
flowchart LR
    T["教师看截图操作"] --> A["逐步保存 PNG 和 steps.jsonl"]
    A -->|成功| S["trajectory.jsonl"]
    A -->|失败| F["分析失败原因或重试"]
    S --> Q["校验成功、步数、格式和截图"]
    Q -->|原文、完整轨迹| B["构建新增训练行"]
    H["底座血缘中的合格历史示范"] -->|按题回放| D["train.jsonl + qc.json"]
    B -->|每题最多 120 行| D
    D --> G["SFT 续训与同场成对评测"]
```

教师源文件、训练行和模型输出是三份不同的契约。`gui-trajectory-v2` 按 episode、步骤、同状态纠错和采样四张表保存证据；`android-sft-v1` 是导出的训练行；`thought-action-v1` 和 `thought-memory-action-v2` 是不同的模型输出格式。`mistake` 和学生前缀保留在历史中，不作为监督目标。原文录制不由另一个模型改写；历史视觉复核是独立的数据治理流程。

`teacher-clean-skills-v2` 是一个已发布示例，包含 97 题、461 条轨迹、4,754 个训练目标，其中 56 个只监督动作。它在 v1 上增加 14 道设备题的 222 个目标，**不是** 116 题评测集，也不是每轮 RSI 都会自动使用的数据。

`teacher-clean-skills-memory-v1` 是同一批轨迹的[记忆版训练集](docs/sft.md#android-增量记忆协议)，不是新增的 4,754 条样本。训练时选择 `thought-memory-action-v2`，不要把两版拼接。要复现独立对照，见 [Memory 版与原版的同场对照](docs/sft.md#memory-版与原版的同场对照)。

## 策略优化算法

四种预设都在当前策略上采样并做 token 级 PPO-clip，没有 KL 项。下表是选择预设的起点，不代表已经证明优于 SFT。

| 预设 | 主要区别 | 使用时注意 |
|---|---|---|
| `grpo` | 组内标准化，每条轨迹等权 | 长轨迹的单步权重较小 |
| `dapo` | 步级等权、放宽上界、屏蔽步满轨迹、滤除零方差组 | 可限次整组补采，不保证补满有效 batch |
| `dr_grpo` | 只减组均值、固定长度分母 | 不用组内标准差放大低方差差异 |
| `gigpo` | 引入同组同 UI 文本状态的折扣回报差 | 无重复状态或缺少文本时无此步级信号 |

[RL 手册](docs/rl.md) 给出公式、覆盖参数、采样预算、局部惩罚及故障恢复。评估模型能力时，应使用独立评测，不能只看训练 reward。

## 一条真实轨迹

下面截取一条 Firecracker 沙箱中的成功轨迹。任务是「删掉 Simple Calendar Pro 里 2023-10-17 的全部事件」。模型误进 New Event 后自行返回，最终删除 3 个事件，完整轨迹共 19 步，`reward=1.0`。

| 第 0 步 | 第 2 步 | 第 3 步 | 第 5 步 |
|---|---|---|---|
| ![](docs/images/aw-v8-delete-events-step00.png) | ![](docs/images/aw-v8-delete-events-step02.png) | ![](docs/images/aw-v8-delete-events-step03.png) | ![](docs/images/aw-v8-delete-events-step05.png) |
| 月视图，打开 10-17 | 日视图有 3 个事件，尝试找删除入口 | 误进 New Event，返回 | 回到月视图，重新打开事件 |

| 第 9 步 | 第 10 步 | 第 11 步 | 最终画面 |
|---|---|---|---|
| ![](docs/images/aw-v8-delete-events-step09.png) | ![](docs/images/aw-v8-delete-events-step10.png) | ![](docs/images/aw-v8-delete-events-step11.png) | ![](docs/images/aw-v8-delete-events-final.png) |
| 长按第一个事件 | 出现垃圾桶，点击删除 | 确认删除 | 10-17 已空，输出 terminate |

步骤截图是模型看到的 1080×2400 Firecracker 画面，末帧仅供回看。对应的模型原始输出如下：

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


`thought` 是该模型输出协议中的简短说明，不作为设备指令执行。

## 开发与验证

- [src/alvarezgui/](src/alvarezgui/)：`server.py` 组装服务，`app.py` 和 `console/` 提供 API 与前端，`scheduler.py`、`consumer.py`、`task_store.py` 负责调度和持久化。
- [node_agent/](src/alvarezgui/node_agent/)：运行时、任务适配与模板；[scripts/](scripts/)：预检、压测、录制、审计和数据构建；[migrations/](migrations/)：按序 SQL。
- [tests/](tests/)：以下选集用本地替身和临时目录，不需要启动生产服务。完整集还依赖数据库和上游环境。[tests/testdb.py](tests/testdb.py) 会将回环地址改指共享服务并可能清空 `alvarez_test`，运行前请确认已配置隔离的测试服务。

```bash
.venv/bin/python -m pytest -q tests/test_server.py tests/test_firecracker.py \
  tests/test_emulator_pool.py tests/test_emulator_template.py tests/test_teacher_broker.py \
  tests/test_osworld_ready.py tests/test_osworld_settle.py tests/test_sft_plan.py

# 在线 RL 与路由回放；-s 让常驻 worker 的文件描述符重定向测试直接接管输出
.venv/bin/python -m pytest -qs tests/test_rollout_parity.py tests/test_route_replay.py \
  tests/test_adaptive_sampling.py tests/test_flaky_pool.py tests/test_h800_pool.py \
  tests/test_h800_launcher.py tests/test_train_worker.py tests/test_console.py::ConsolePureTest
```

## 相关文档

| 主题 | 阅读入口 |
|---|---|
| 沙箱选型、节点配置、租约、监控与排障 | [docs/sandbox.md](docs/sandbox.md) |
| 非控制节点代码、环境清单与滚动发布验收 | [docs/worker-runtime.md](docs/worker-runtime.md) |
| 桌面环境、判分、Reference / Fast | [docs/osworld.md](docs/osworld.md) |
| 训练集、计划、断点和合并 | [docs/sft.md](docs/sft.md) |
| 在线策略优化 | [docs/rl.md](docs/rl.md) |
| 诊断、补录、验收和恢复 | [docs/rsi.md](docs/rsi.md) |
