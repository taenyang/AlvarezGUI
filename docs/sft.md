# 监督微调（SFT）设计

本文说明平台怎么把一批轨迹变成可服务的 GUI 策略。训练实现见 [policy_training.py](../src/alvarezgui/policy_training.py)，架构适配见 [model_families.py](../src/alvarezgui/model_families.py)。

**SFT 是训练方法，RSI 是组织多轮改进的流程。** 有现成数据集时，可以直接新建 SFT 实验。要根据评测结果补数据、训练并决定是否替换底座，请从 [RSI 操作手册](rsi.md) 开始。两条路径使用同一个训练器。

**按目的阅读**：[检查轨迹和训练行](#2-数据契约) · [增量记忆协议](#android-增量记忆协议) · [记忆版对照](#memory-版与原版的同场对照) · [监督范围](#3-prompt-与-loss-掩码) · [课程计划](#sft-训练计划与课程采样) · [配方版本](#保存与复用-sft-配方) · [预览示例](#用已发布混合集预览) · [断点续训](#6-断点续训) · [自动评测](#8-训练后自动评测)。

## 1. 一次 SFT 的完整链路

```mermaid
flowchart LR
    M["手动选择已注册数据集"] --> D["train.jsonl + 图片"]
    I["RSI 校验原文后组装、发布并注册"] --> D
    D --> V["校验训练行、解析模型来源"]
    V --> P["launcher 准备 CFS 路径与训练规格"]
    P --> G["H800 Pod · SFT"]
    G -->|LoRA| A["注册 adapter 并合并"]
    G -->|全参数| R["注册完整权重"]
    A --> R
    R -->|配置了自动评测| E["评测完整权重；RSI 另带底座"]
```

控制台点「新建训练实验」→ 算法选 `sft` → 控制面校验并写入 training run → `alvarez-h800-launcher` 认领、按基座权重大小申请卡数、把源码快照和数据集暂存到 CFS → Pod 里 `train()` 跑完 → 注册模型；LoRA 版本自动合并成 `<version>-merged`（控制面主机上的 Docker 容器，不占 H800），注册后按 `eval_set` 对合并版本起评测 Pod。

### 提交前的三个检查

1. **模型身份**：训练入口和 `eval_baseline` 都要求未退役的完整版本。普通基座 + LoRA 新建 adapter；合并模型 + LoRA 由 `metrics.merged_from` 解析直接父 adapter，必须与 `base_model` 血缘一致并有 checkpoint URI。缺失时拒绝提交，不能根据 `-merged` 后缀猜路径。全参数则加载所选完整权重。详见 [RegistryStore](../src/alvarezgui/registry.py)。
2. **数据可见性**：核对 `GET /api/v1/catalog` 中的数据版本、`source`、协议、样本数和数据页图片。注册条目不代表文件就绪。Launcher 在 CFS 暂存 `train.jsonl` 时重写图片路径；缺图时可尝试从控制机已有副本同步，不会从旧 GPU 节点读取。控制机和训练 Pod 需在相同绝对路径挂载 CFS。
3. **开销与自动评测**：先预览计划；预览不申请 GPU，不校验集群可用性，也不能替代图片、模型与适配器的实际加载。新建训练还需 `Idempotency-Key`。记录 `run_id` 后跟踪原任务，不要用新键反复尝试。

## 2. 数据契约

一行一个**模型决策步**（一张截图 + 一个目标输出），不是一条 episode。以下 JSON 为字段示意，省略了完整 prompt，不能直接作为训练文件。

「数据管理」将两类元数据分列显示：`schema_version` 表示数据结构（Android SFT 为 `android-sft-v1`），`output_format` 是每行模型目标的输出协议（例如 `thought-action-v1`）。RSI 按构建时校验的协议登记；手动上传按训练行校验后登记，旧版行缺省为 `action-v1`。未声明协议的外部注册显示「未登记」，不能从 Schema 推断。训练时仍以训练配置与实际行协议的一致性校验为准。

```json
{
  "id": "AudioRecorderRecordAudio:1:0",
  "episode_id": "AudioRecorderRecordAudio:1",
  "group_id": "AudioRecorderRecordAudio",
  "step_id": 0,
  "image": "/home/alvarez-datasets/teacher-v2/images/AudioRecorderRecordAudio-1-000.png",
  "conversations": [
    {"role": "user", "content": "<instruction + 动作 schema + history>"},
    {"role": "assistant", "content": "{\"thought\":\"Audio Recorder welcome screen. Tap Get started to continue.\",\"type\":\"tap\",\"x\":499,\"y\":816}"}
  ],
  "reward": {"total": 0.0, "success": false, "reward_version": "android-world-v1"},
  "done": false,
  "app_image": "android_world:AudioRecorderRecordAudio:1",
  "thought": "Audio Recorder welcome screen. Tap Get started to continue.",
  "output_format": "thought-action-v1",
  "instruction": "Record an audio clip using Audio Recorder app and save it.\nTap/swipe ...",
  "history": [],
  "history_steps": 8,
  "source": "opus-teacher",
  "screen": "1080x2400"
}
```

`load_dataset`（逐行检查必填字段、实际图片与协议）和 `validate_rows`（训练前整批）执行以下检查，任何一条不过就整批拒绝，不会跳过坏行：

| 检查 | 拒绝原因 |
|---|---|
| `output_format` 与本次训练一致，且在 `policy_output.MAX_TOKENS` 里 | 同一批混了两种协议 |
| `thought-memory-action-v2` 的说明不超过 64 词，`memory_update` 必填；首次记忆为空，相邻目标的记忆与历史连续 | 防止下步信息泄漏、跨任务串用或历史与线上推理不一致 |
| 最后两轮必须是 `user` → `assistant` | 行结构错 |
| 声明 `instruction` 时，最后一条 user prompt 必须逐字等于 `policy_instruction(instruction, output_format, history, history_outcomes=..., memory=...)` | 训练时看到的 prompt 和线上服务拼出来的不一致，等于训了个假输入 |
| assistant 内容能被 `parse_policy_output` 严格解析 | 目标本身不合法 |
| `thought-action-v1` 的 thought ≤ 30 词 | prompt 里承诺了 30 词上限，超了就是教模型违反自己的格式 |
| `app_image` 的 seed 不属于评测 seed 集合 | 训练集混入评测题，之后所有评测分数失效 |
| 行上 `mistake: true` 的行不能当训练目标 | mistake 只该出现在 history 里，当目标等于教模型犯错 |
| 所有行的 `history_steps` 一致，且 `len(history)` 不超过它 | 服务端按 `policy_config.history_steps` 回放历史，行内不一致就会在线上看到不同的历史长度 |

`invalid_output: true` 的行是例外：它是被拒绝的 rollout 输出，只用于在线 RL 的负 advantage，SFT 不会接收（`validate_rows` 只允许策略算法训练这类行）。

### 上传、注册和导出

- **上传数据**：`POST /api/v1/datasets/upload` 使用 multipart 表单，字段为 `file`、`dataset_version` 和可选 `schema_version`。ZIP 的根目录应有 `rows.jsonl` 和 `images/<文件名>` 格式的 PNG；上传纯 JSONL 则要求行内图片路径已在控制机存在。落盘目录是 `/home/alvarez-datasets/<version>/`。目录或注册版本冲突返回 409，校验不通过返回 422，逐行问题一次最多列出 20 条。
- **仅登记**：`POST /internal/v1/datasets` 登记已有 `source` 与元数据，不等于上传、发布到 CFS 或验证每张图。跨主机前先核对路径映射。上传使用通用校验，SFT 预览和训练还要按算法校验 `sft_weight`、`invalid_output`、说明词数等。
- **导出**：`GET /api/v1/datasets/{version}/download` 提供 `rows.jsonl` 与按路径去重、重写了相对引用的图片 ZIP。该包用于交换训练行，不包含 V2 全部源表、录制证据与回放血缘，不能当成 RSI 发布目录备份。`GET /api/v1/datasets/{version}/qc` 另读质检报告。

### 轨迹存储与训练导出

从数据策略 v17 开始，AndroidWorld RSI 在每个新版本目录生成以下文件。`gui-trajectory-v2` 是轨迹存储协议；数据库仍将 `train.jsonl` 登记为 `android-sft-v1`，模型输出由 manifest 固定。v21 起新增 `thought-memory-action-v2`，旧数据和旧模型仍使用各自的原始协议。

| 文件 | 数据粒度与用途 |
|---|---|
| `manifest.json` | 轨迹版本、训练导出格式、交互环境、坐标系、Prompt/观测版本、历史窗口、父数据集、模型及五个 JSONL 的 SHA-256 |
| `episodes.jsonl` | 每条轨迹的 `episode_uid`、兼容 ID、任务、训练 seed、纯题面 `goal`、是否附加 AndroidWorld 固定模板、步数/预算、最终结果及来源 `provenance` |
| `steps.jsonl` | 按 `step_uid` 记录实际执行者、结构化 `decision.{thought,action}`、观测、执行结果和 `supervision.{kind,eligible}`。包含学生前缀、误操作等不参与监督的步骤。不同于录制目录内的同名原始日志。 |
| `corrections.jsonl` | 以 `step_uid` 关联接管步骤，记录未执行的学生提议、错误类型、教师依据和验证信息。正确动作只存于 `steps.jsonl`。不作为模型输入。 |
| `sampling.jsonl` | 按训练文件导出顺序记录每行 `sample_id`、关联 `step_uid`、用途 `new_demo / new_correction / replay / protected_replay`、相对权重与原因。来源和本轮用途分开。训练计划可在此基础上再打乱或重复采样。 |
| `qc.json` | 原有选样报告，另含 `trajectory` 摘要及清单哈希。 |
| `train.jsonl` | 由结构化决策按协议重建真实历史（v1 为 8 步，记忆版为 16 步）、记忆和 `conversations`。顶层 `thought` 由监督目标派生；导出时与原训练内容逐行核对。训练器和原下载接口只消费训练行及对应截图，不会导出被拒提议。 |

新录制使用独立的轨迹 UUID，旧录制按来源和原 ID 确定性补齐；当前选样策略仍保持每个任务与 seed 只选一条。新 PNG 按内容哈希去重，`observation.path` 相对于数据集根目录（非单个版本目录）。旧回放直接引用来源图片；V2 回放继承原步骤与证据，不继承上一轮权重。历史 V1 仅有上下文而无截图的步骤标为 `history_only`，无法还原的观测、奖励或动作填 `null`。旧版顶层思考与 assistant 冲突时，以实际训练过的 assistant 为准。

相邻两张已知 PNG 的哈希是否变化记为 `outcome.screen_changed`；两侧均有前台包名时另记录 `foreground_changed`。缺失或末步时为 `null`。画面变化不代表操作一定有效；这些字段只供分析，不加入现有模型输入。

只读核对或重建行（[`TrajectoryDataset`](../src/alvarezgui/trajectory.py)）：

```python
from pathlib import Path
from alvarezgui.trajectory import TrajectoryDataset

root = Path('/home/alvarez-datasets')
version = 'teacher-clean-skills-v2'  # 替换为本机已有的 V2 发布版本
dataset = TrajectoryDataset.load(root / version)
dataset.verify_images(root)
rows = dataset.export(root)
```

若仅训练导出丢失，`load(..., check_export=False)` 仍校验四张源表，可在内存中重建；正式提交不跳过导出校验。迁移时除版本目录外还要保留父数据集引用的图片。

### 历史 V1 无损归档

`teacher-v8-thought`、`teacher-v15-cont`、`teacher-v16-cont` 及两套 `teacher-rsi-*` 旧版本在原目录旁挂四张 V2 表、`manifest.json`、`migration.json`、`audit-v2.json`，缺失的历史帧从原始录制核对后补入 `history-images/`。`migration.json` 是归档完成标记；原 `train.jsonl`、原有 `qc.json` 及注册记录不变。v8 原来没有 QC，不能为了迁移给它伪造增量血缘。使用 `.venv/bin/python scripts/migrate_teacher_v2.py` 可做只读复核，`--publish` 仅创建缺失且无冲突的归档文件。

- 历史采样表的 `copy_kind` 保留 `~dupN` 步副本与 `#rN` 轨迹副本及顺序；轨迹表按真实步骤存一份。`task_seed` 取自 `app_image`，旧恢复轨迹编号中的 1501 等不当作真实 seed。只保留了非终止恢复窗口的旧数据明确标记 `recovery_window`，成功状态未知；这不是完整成功示范。
- `TrajectoryDataset.load(directory).export(root)` 默认使用真实监督目标派生 `thought`；如要逐字段还原旧文件，可传 `restore_legacy_metadata=True`。旧的冗余 thought 差异只供还原，不进入监督。历史归档无同状态纠错权重，不可直接绕过主回放池校验。
- 审计报告按轨迹列出 `retain`、`review`、`excluded` 和 `experiment_only`。这是程序筛查，不是视觉人工验收；`review` 不表示已自动移除。逐条结论见对应归档目录的 `audit-v2.json`。

### 从录制轨迹到训练行

教师在 [Firecracker 或同机弹性 Emulator](sandbox.md#手动交互与教师录制) 中每执行一步，就把动作前的截图和动作记录到 `steps.jsonl`。只有官方判分通过才生成 `trajectory.jsonl`。后者是教师原始示范，经程序校验后生成 `train.jsonl`，不再调用其他模型复核或改写。

`scripts/build_teacher_dataset.py` 按 episode 排序、构造历史窗口，再生成训练行。以「误点 → 返回 → 正确点击 → 完成」为例：

| 原步骤 | 作为 assistant 目标 | 在下一步历史中 |
|---|---|---|
| 误点，标记 `mistake` | 否 | 保留误点，让学生看到需要恢复的状态 |
| 返回纠正 | 是 | 保留纠正动作 |
| 正确点击 | 是 | 保留正确动作 |
| `terminate` | 是 | 轨迹结束 |

这条示范有 4 个动作、3 个训练目标。不能先删除错误行再拼历史，否则模型看不到纠正动作的原因。RSI 的 `thought-action-v1` 使用最近 8 步；原文版保留录制的 thought 和排版标点，不改 `text` 动作的字面内容。缺少终止动作的轨迹不入集。

### RSI 增量数据与回放

- **训练与评测分开**：AndroidWorld 的 Firecracker 和 Emulator 正式评测均使用题面 seed `1000000`。训练用 `0–999` 中可用的 seed，排除评测保留段 `1000000–1000999`、同题历史使用过的 seed 及策略排除值。可以针对同一个任务类型补录，但不能拿评测轨迹当示范。
- **新增部分**：保留符合官方步数、完整性和协议的教师原文；完全重复的轨迹去重，每题最多 120 个新增目标，不截断示范。见 [原始轨迹与校验](rsi.md#4-原始轨迹与校验)。
- **历史部分**：[rsi_replay.py](../src/alvarezgui/rsi_replay.py) 从所选底座的训练集沿 `qc.base.dataset_version` 向前追溯，增量集只提取当轮实际入集的新增示范，直到可信根数据集。旧增量血缘通常终止于 `teacher-v8-thought`；`teacher-clean-skills-v1`、`teacher-clean-skills-v2`、`teacher-clean-skills-memory-v1`、`teacher-clean-skills-memory-v3` 分别校验固定清单后独立终止，不与旧池拼接。Memory v3 另校验留出集摘要并排除留出种子，重建视图只从选定的原始步重新生成。去掉 `#r…` 重复轨迹和 `~dup…` 重复行，重查成功、历史、协议、来源与步数；不合格的整条排除，不截短凑预算。
- **配比**：新增训练行总计出现 1 次，历史池按题抽 `max(1, round(合格 episode 数 × 0.2))` 条完整轨迹（无合格轨迹的题不抽）。按轮次和题名固定抽样。20% 指各题合格轨迹的抽样率，不是最终训练行中的占比。v15 另外从近期回归题抽取未用过的整条历史轨迹，额外预算为新增行数的一半，计入 `replay_rows`，不凑满、不复制。详见[保护规则](rsi.md#5-构建与训练)。
- **局部权重**：SFT 可选 `sft_weight`（正数，最大 10，默认 1）。每行先对回答 token 的交叉熵取平均，再乘以该行权重除以平均权重（无计划为全数据集，有计划为本阶段的实际曝光），最后在批内取平均。`train/loss` 为加权后值，`train/loss_weight` 为归一化权重。策略梯度算法仍使用原 `loss_weight`。RSI v16 只给同状态接管步相对权重 2，其他目标默认 1，后续回放清除旧权重。接管前 `student_prefix_steps` 个学生动作不产生训练目标，和 `mistakes` 分开记录，实际执行的动作仍出现在最近 8 步历史。`qc.json.corrections` 记录接管证据摘要；不会用跨 seed 动作差异做加权。

例如新增 100 个目标、抽中的历史轨迹合计 450 行，最终是 `100 + 450 = 550` 行。构建时按以下字段核对数据，不用「录制成功条数」推算训练样本数：

| `qc.json` 字段 | 含义 |
|---|---|
| `episodes`、`new_rows`、`repeat_new` | 新入选的轨迹数、重复前的目标行数、总重复倍数 |
| `replay_rows`、`rows` | 历史回放行数、最终总行数；`rows = new_rows × repeat_new + replay_rows` |
| `added`、`dropped`、`new_rows_by_task`、`selection` | 逐条来源和排除原因、各题新增目标数及选样策略 |
| `base`、`replay_pool`、`stage_versions` | 底座与父数据集、历史来源和抽样明细、各阶段策略版本 |

RSI 将 `teacher-rsi-<轮次标识前8位>` 的四张源表、清单、`train.jsonl`、`qc.json` 和新增截图发布到 `/home/alvarez-datasets/` 及 `${ALVAREZ_CFS_ROOT}/alvarez-data/` 下的同名目录。历史图片可以继续引用旧数据集，迁移或清理数据时不能只保留新目录。提交前会从 CFS 核对轮次、底座和策略版本。

## 3. Prompt 与 loss 掩码

模型看到的是「任务指令 + 坐标系说明 + 动作 schema + 最近 N 步历史」，旧协议只回一个 JSON，V7 把动作改为基座原生工具调用。[输出协议](../src/alvarezgui/policy_output.py) 区分设备和是否带说明；下表是服务端生成预算，不是训练序列总长度上限。

| 协议 | 目标格式 | max_tokens |
|---|---|---|
| `action-v1` | `{"type":"tap","x":int,"y":int}` 等 | 128 |
| `thought-action-v1` | 同样，但必须带非空 `"thought"`，≤30 词 | 256 |
| `thought-memory-action-v2` | `thought` ≤64 词 + 必填 `memory_update` + 扁平 Android 动作 | 384 |
| `desktop-action-v1` | 桌面动作，例如 `{"type":"hotkey","keys":["ctrl","s"]}` | 128 |
| `desktop-thought-action-v1` | 桌面动作加非空 `thought`，训练目标 ≤30 词 | 256 |
| `desktop-thought-memory-action-v2` | 桌面动作 + ≤64 词 `thought` + 必填 `memory` 增量（仅 `structured-v4-patch`） | 384 |
| `android-transition-v6` | AndroidWorld 全量视觉历史 + Patch + 动作反馈 | 512 |
| `desktop-transition-v6` | OSWorld 全量视觉历史 + Patch + 动作反馈 | 512 |
| `android-tool-v7` | AndroidWorld 视觉历史 + Patch + 反馈 + 单次原生工具调用 | 512 |
| `desktop-tool-v7` | OSWorld 视觉历史 + Patch + 反馈 + 单次原生工具调用 | 512 |

### 双端 V7 原生工具调用全功能基线（本地候选）

新双端候选直接使用 V7。V6 是冻结标注输入和历史兼容协议，不修改已审核轨迹或权重的协议名。仅接入已核对的 Qwen3.6 `qwen3_5_moe` 模板（关闭 thinking）。数据和权重必须声明 `tool_revision=decision-v1`，拒绝旧 V7 预览。训练和服务仅删除 AndroidWorld 框架追加的精确旧 JSON 示例后缀，保留目标中的原文。训练行的 `assistant.content` 是按 `observation`、`memory`、`thought` 和条件字段排列的紧凑 JSON；`assistant.tool_calls` 只含一次 `function` 调用，参数为对象。工具来自设备动作定义，`open_app` 仅在 Android 显式启用。HF 与 SGLang 注入同一份工具定义，基座实际生成 `<tool_call>` 内的 `<function=...>` 和 `<parameter=...>`，文本保留空格与换行。每步一次推理，下一步沿用已执行动作与截图历史，不引入额外工具轮次。

SGLang 0.5.23 使用整轮 `ebnf`、`tool_choice=auto`、禁并行、保留 Token ID；不要额外开启服务端工具解析器或使用会强制纯 JSON 的 `required`。HF 需安装兼容的 `xgrammar`，使用相同语法。两端均用原始回复复核完整调用、记忆、首步结果和设备参数，格式错误不修补；语法不代替语义校验。工具调用计入 512 回复 tokens，工具声明是额外输入开销。保留全量原始输出用于审计。

先测完整系统，暂不拆消融。两端保留原动作空间、16 步历史、最近 8 步说明、`structured-v4-patch`（512 状态 tokens），进度与阻碍分别写 `progress`、`blocker`。`visual_views=transition-v6` 只取本 episode 最近两步动作前的截图，按时间顺序缩至长边 640，标出已执行位置及拖动方向，最后一张是未标记的当前原图。首步只有原图，不补空白帧。缺帧或历史不连续时拒绝，不跨 episode 借图。

`observation` 只含可见的宿主应用 `app`、上一步的 `previous_outcome` 和 `observed_target`。结果限 `success/no_effect/unexpected/partial/pending/unknown`。首步后两项必须为 `unknown`。派生数据根据前一步的 `derived-open-app` 来源设置 `synthetic_previous`，此时也必须为 `unknown`；该标记仅用于审核，不写进模型输入。真实 `open_app` 按画面判断，不根据工具名称强制未知。工作记忆仅 V7 增加 `subgoal` 和 `remaining`，二者表示计划，不是已完成的证据。

| 条件 | `thought` 后的字段（按顺序） | 调用 |
|---|---|---|
| 正常继续 | `intent={target:{role,name},expected_effect}` | 一个非终态工具 |
| 上一步 `no_effect` 或 `unexpected` 且继续 | `recovery={failure,strategy}`、`intent` | 一个非终态工具 |
| 已完成 | `verification={satisfied:[逐项证据],remaining:[]}` | `finish()` 或 `finish(answer)`，映射到 `terminate(reason="done")` |
| 桌面不可行 | `verification={blocked_by:不可行证据}` | `infeasible()` |

终态不预测未来效果。`finish` 必须清空计划槽，Android 问答按现有教师规则（目标首行出现独立单词 `answer` 或 `respond`）要求非空回答。`recovery`、`verification` 只写审计记录；现有历史存储继续用内部 `transition` 投影。不得将系统元数据、后续帧、奖励或判分结果当作证据。解码只能验证结构，证据真实性需独立审核，最终结果以官方判分为准。训练损失分配为观察 10%、记忆 20%、说明 15%、意图及纠错或核验 10%、动作 45%。仅支持 SFT 和推理，不开启在线 RL。

```sh
.venv/bin/python scripts/build_v6_dataset.py --platform android --dest var/v6-android-preview
.venv/bin/python scripts/build_v6_dataset.py --platform desktop --dest var/v6-desktop-preview
# 已有完整冻结标注时，跳过上两条，直接指定已有的 V6 目录；不调用教师。
.venv/bin/python scripts/build_v7_dataset.py --source var/v6-android-preview --dest var/v7-android-preview
.venv/bin/python scripts/build_v7_dataset.py --source var/v6-desktop-preview --dest var/v7-desktop-preview
# 以下仅在获得完整视觉标签和独立复审的决策标签后执行，不能用前两份弱预览代替。
.venv/bin/python scripts/build_v7_dataset.py --source var/v6-android-reviewed --annotations var/android-decisions.jsonl --dest var/v7-android-reviewed
.venv/bin/python scripts/build_v7_dataset.py --source var/v6-desktop-reviewed --annotations var/desktop-decisions.jsonl --dest var/v7-desktop-reviewed
.venv/bin/python scripts/v6_baseline.py --android var/v7-android-reviewed --desktop var/v7-desktop-reviewed --dest var/v7-preflight
```

`pending.jsonl` 只列出缺少核验或纠错证据的源行索引，不是训练目标。使用已审核的 V6 数据重新生成索引，不能直接沿用弱预览的 request。决策补标文件每行含 `request`、`model`、`field`（`recovery` 或 `verification`）、`value`、`review`（`model`、`prompt`、`keep=true`）与 `checksum`，计算方式见 `src/alvarezgui/tool_review.py`。拒绝不匹配、重复、负面裁决或被修改的记录。未补齐时仅输出带 `pending_decisions` 标记的部分预览；正式入口要求每条轨迹有且仅有一个通过审核的终态。

默认仅离线回放，`weak-preview` 不能送训，`offline.json` 不是成功率。经授权后才能使用 `--mode teacher` 向已配置的视觉网关发送历史训练帧和动作做补标、独立审核。新目录按源清单和提示冻结；同一条负面裁决不会被覆盖。正式发布还需重定位所有当前和历史图到可分发目录，核验图像摘要及标签，依次应用迁移 033、034，逐节点验证版本、工具模板、约束解码与真实推理。评测草案含占位权重名，不能直接提交。AndroidWorld 为 116 题 × 4、统一桌面起点和 OpenApp、官方预算；OSWorld 为 347 题 × 1、Reference、50 步。各平台分别同日同请求对比，旧权重不强制切 V7。视觉历史、提示和输出预算不同，结果按系统对照解释，不能归因为单一组件或纯权重收益。

### OSWorld 工作记忆（本地候选，不改变旧权重）

`.venv/bin/python scripts/preview_osworld_memory.py var/tmp/<新预览目录>` 复验 CFS 的 V4 原始发行集、训练动作与教师记忆转换，在本地生成 `targets.jsonl` 和 `report.json`。这是 SFT 预览，不是注册入口，不会更改现有数据集。每步只输入执行前记忆、当前截图、任务和最近 16 个动作（最近 8 个保留说明）；模型预测增量，解析后随成功执行的动作记录下一步记忆，状态预算 512 tokens。桌面不可行动作与终止动作均保留，禁止手机动作。新格式与 Android 及桌面 V1 分离，不支持直接切换旧权重配置。

上线前需另行核准数据版本、迁移 032 和逐节点验收控制面、训练/推理服务及 Consumer；未部署时不可直接提交。此处的生成预算不是教师网关推理档位，当前 V5 录制和审核请求均未显式指定 `reasoning_effort`。

### Android 增量记忆协议

`thought-memory-action-v2` 是 Android 输出格式，与轨迹表版本 `gui-trajectory-v2` 无关。首次上线先应用迁移 028，同步控制面、推理服务、Android Worker、Launcher 和手机客户端。当前截图 + 任务 + 最近 16 步真实动作及其简短说明 + 执行前的 `memory` 是本步输入。旧的成功轨迹通过完整 `steps.jsonl` 重建，不允许直接把 8 改为 16 或在一批数据里混用两套格式。

```json
{"thought":"The first item is saved. Return to the source.","memory_update":{"set":{"completed":"item A"},"delete":["draft"]},"type":"back"}
```

- 每个 episode 从 `{}` 开始。`memory_update` 可以是 `{}` 或包含 `set`、`delete` 的增量；`structured-v3` 还支持下文的平铺写入，键为 1–32 位小写蛇形标识，值是非空字符串。同一键不能同时修改和删除。历史只携带动作和说明；记忆由框架单独维护，不执行为设备动作。核心模型和 SGLang 共用提示与解析。模型主动输出的记忆不代表判分事实。
- 当前行的目标增量**只影响下一步**，执行失败、被拒提议及重试不写入。评测在 `steps.model_output` 随动作落库，按 episode 读取前一步快照。训练重建时包含错误步、学生前缀等仅历史步骤，先按步号验证再应用采样顺序。检查点固定 64 词、384 输出 tokens、512 记忆 tokens。录制、推理校验和训练均按模型 tokenizer 对回答 JSON 正文计数（不添加特殊符号），模板追加的 EOS、换行保留在监督序列中，不计入正文预算。推理生成上限仍为 384。H800 Launcher 的 `.venv` 需安装 `tokenizers`（本次验证 0.23.3，无需在控制机安装 Transformers 或加载模型权重）。Launcher 在分配训练卡前用实际训练目录（续训时为适配器目录）的 `tokenizer.json` 全量核验正文和更新前后记忆；不截断已执行动作。v1/桌面协议的提示和窗口不变。
- `memory_visibility` 只标记目标中长随机串在任务、历史和记忆里均不可见的训练行，供对照截图人工复核，不自动删行。旧版迁移只从当步已有说明抽取候选观察（`memory_source=extractive-v1`），不获取后续目标、隐藏答案或判分器；错误步、仅动作监督步及终止步不生成推断更新。新录制增量标记为 `recorded`。迁移标注未做独立视觉审核，不等同于模型原生的记忆示范，也不会把旧说明扩写到 64 词。

已发布的 `teacher-clean-skills-memory-v1` 可直接用于[训练计划预览](#用已发布混合集预览)，不必重新转换。要复核迁移，用 `.venv` 安装 `tokenizers`，指定同级**未使用的新目录**。脚本不改源文件，不登记或启动训练；转换后仍引用 `teacher-clean-skills-v2/images/`，不能删除原图。

```bash
PYTHONPATH=scripts:src .venv/bin/python scripts/build_memory_dataset.py \
  /home/alvarez-datasets/teacher-clean-skills-v2 \
  /home/alvarez-datasets/teacher-memory-local-check \
  --tokenizer /ainf-cfs/yangtianze/alvarez-checkpoints/merged/sft-clean-joint-v1-final-merged/tokenizer.json
```

默认的 thought 版会将历史说明和动作一起展示给模型。以下精简模式只改变提示投影，不裁剪真实执行日志。

#### Memory v2 实验配置（`structured-v2`）

从原始 `thought-action-v1` 轨迹构建，在上面的转换命令后加 `--structured`。`--calendar-recovery` 还可选入已锁定清单的 5 条日历训练轨迹（seed 702），保留 16 个错误步作历史，不监督这些错误。它不是全局放宽回放门槛。该选项需要根目录下的 `teacher-v8-thought` 归档及其引用的 `teacher-v8` 图片。所有转换产物均为本地候选，不自动注册或启动训练。

- 保持 `thought-memory-action-v2` 输出格式，训练行、清单、权重 `policy_config.json` 用 `memory_profile=structured-v2` 标识。保留 16 步历史用于一致性校验和审计；实际仅渲染最近 8 个动作、最后 2 步的说明和执行前记忆。未设置该字段的检查点仍使用旧模板，不要只手改权重配置。上线前同步控制面、训练和推理服务代码。
- `source_N` 保存跨页原文，`progress`、`schedule`、`findings`、`blocker` 覆盖当前状态，阻塞解除后可删除。`structured-bootstrap-v2` 是从当步教师说明抽取的弱监督，不是人工核验或原生录制的记忆。`qc.json` 的 `copy_before/after` 按输入原文在历史和记忆中的大小写不敏感匹配统计，不包括图片，不代表模型成功率。
- 仅此配置的完整监督 SFT 样本按字段分别平均：动作（含结束标记）55%，非空记忆 25%、说明 20%；空更新时记忆 5%、说明 40%。再按原课程样本权重合并。`action_only` 只监督动作，在线强化学习不套用字段权重。

#### Memory v3 实验配置（`structured-v3`）

在原始 `thought-action-v1` 数据上使用 `--gated`（与 `--structured` 互斥；可加 `--calendar-recovery`）。不从 v2 记忆标签继续迁移。输出协议仍是 `thought-memory-action-v2`。渲染最近 16 个动作、8 步说明；只允许 `source_1` 至 `source_8`、`schedule`、`progress`、`findings`、`blocker`，输入与增删操作均检查。旧配置仍用原有窗口和键约束。

- 先按任务从至少有 3 条含更新轨迹的任务中各留出 1 条完整轨迹（优先 seed 702），写 `holdout.jsonl`，其摘要和轨迹 ID 见 `qc.json` 的 `migration.holdout`。仅 `train.jsonl` 参与训练。此切分只隔离本轮监督，不保证底座从未见过动作示范，也不是正式环境评测。
- `sampling.jsonl` 的 `memory_rebuild` 视图只依附于原始训练步，保留真实截图、历史与动作；`reset` 清空输入，`partial` 移除可再次观察到的槽位。只按当步说明重新抽取能设置的事实，不复制遗失事实，不改下一步状态。仅动作、终止、文本输入和带纠错权重的目标不扩增。重建仍是弱监督，不能替代视觉核验。
- 完整监督平均分配说明 20%、动作含 EOS 55%、记忆格式与内容 10%（非空时单独分 5% 给首个槽位）、写入决策 15%。以同一前缀空/非空两种分词的第一个不同 token 作为写入决策；按实际加权曝光，对空状态和非空状态分别平衡写入/跳过。保留 `action_only` 掩码，不改变在线强化学习的 loss。
- 训练前核对 tokenizer 和实际分叉位置，先关闭自动评测（`eval_trials=0`），合并后用留出集分别统计是否写入、槽位、内容、清空后重建与误写率。服务读取新配置前需加载对应版本的代码。

#### Memory v3：平铺写入与旧数据兼容

`structured-v3` 在教师录制、SFT、RL、HF 和 SGLang 评测中使用相同语法。新提示和纯写入监督直接列出变化的槽位，例如：

```json
{"thought":"Saved.","memory_update":{"progress":"First item saved."},"type":"back"}
```

- `{}` 表示不更新，`{"delete":["blocker"]}` 显式删除。旧版 `{"set":{"progress":"Saved."}}` 仍有效。同时写入并删除时使用 `{"set":{"progress":"Saved."},"delete":["blocker"]}`，不允许平铺槽位和操作键混用。重复键、未知槽位、空值、增删冲突、超预算及非法动作仍拒绝。其他记忆模板不接受平铺语法。
- 新轨迹清单为 `android-structured-v3-flat`。旧 `android-structured-v3` 仍能按原提示和目标重建，保留校验和。新 SFT 在校验旧数据后仅在内存中转换提示与纯写入目标；不修改已发布文件。续训使用原运行的代码快照，不要在同一训练中途更换协议。
- `eval_memory_compat=flat-set-v1` 仅作为旧检查点和续训溯源元数据，不启用纠错提示或重试。原始输出保留在 `raw_output`，实际执行的增量统一为 `set`/`delete`，`memory_normalized` 标记平铺写入。比较新旧模型时应使用同一版本推理服务；与旧严格解析的历史指标不能直接对比。

#### Memory v4：完整状态与增量字段对照

两个实验 profile 都输出 `{"thought":"...","memory":{...},"type":"..."}`，不生成 `set`、`delete` 或 `memory_update`。**以检查点的 `memory_profile` 区分语义，不能从回答猜测**：

- `structured-v4-full`：返回更新后的全部记忆，遗漏的字段即删除，`{}` 清空全部记忆，禁止 `null`。
- `structured-v4-patch`：只写变化的字段，`null` 删除，`{}` 保持原记忆。例：`{"progress":"Saved.","blocker":null}`。

`scripts/build_memory_pair.py <v3目录> <输出根目录> --tokenizer <续训目录/tokenizer.json>` 从同一 v3 轨迹、重建视图和留出集生成两份导出，逐条检查动作和更新后状态。底层轨迹保留原增量，模型服务把预测转换成 Consumer 已有的增量协议；原文不变。两组采用相同的 16 步历史、8 步说明、12 槽位、384 正文与 512 记忆 token 上限。完整监督分别分配 20% 给说明、25% 给记忆、55% 给动作，保持两组相同，不启用 v3 的写入门控加权。仅动作样本仍屏蔽说明和记忆。正式对比须在同一评测请求中跑两组，不以训练 loss 直接判断优劣。

### 掩码怎么做的

```python
prompt, prompt_length = 渲染(prompt_only=True)      # 只有 user 部分
full,    _           = 渲染(完整对话)              # user + assistant
assert full.input_ids[:, :prompt_length] == prompt.input_ids
labels = full.input_ids.clone()
labels[:, :prompt_length] = -100                   # 只对 assistant 部分算 loss
labels[labels == pad_token_id] = -100
```

上面的前缀 `assert` 是硬性的（`_masked_batch` 里不满足直接抛错）。它保证了「prompt 是完整对话的前缀」这个前提，否则按长度切出来的 `-100` 边界会错位，训出来的东西没有任何意义。

这也是为什么 Qwen3.5 / Qwen3.6 的 family 条目里 `chat_template_kwargs` 强制 `enable_thinking: False`：开 thinking 时，模板对「带答案」和「不带答案」渲染的格式不同（比如多一层 `<think>` 包装），prompt 不再是前缀，训练会立刻失败。thought-action-v1 的思考写在 JSON 的 `thought` 字段里，和模板 thinking 是两回事。

**仅监督动作（可选）**：Android `thought-action-v1` 或 `thought-memory-action-v2` 的 SFT 行可设置 `"sft_supervision":"action_only"`，V2 在对应 `sampling.jsonl` 行保存该字段。未设置或 `full` 仍按原规则监督整个回答。`pending`、`history_only` 不能作为训练行；监督资格草案不会自动注入此字段。旧归档禁止新增监督标记。

只接受 `{"thought":"...","type":...}` 顺序的紧凑 JSON；v2 在 `type` 前插入 `memory_update`，仅动作监督时将它与说明一起屏蔽。按 JSON 解码得到说明的结束位置，校验独立分词与完整对话中回答部分的 token ID 完全匹配；跨越说明末尾的混合 token 也屏蔽，保留动作及模板终止 token。不能可靠定位、缺少 offsets 或分词不一致时直接失败，不回退到全监督。不会改变输入 token，也不会把说明从历史或当前回答里清除：动作仍在原说明条件下预测，只是不对说明本身计算直接损失。该字段不用于策略优化。

loss 的粒度：

- **每条样本内部**：对有效 assistant token 求平均（`_sft_sample_losses`），不是整批求和。
- **每个累积窗口**：对窗口内实际样本数求平均，尾批不漏样本也不放大。
- 因此 micro-batch 和梯度累积怎么配，每条样本的权重都不变。

## 4. 微调配方

### LoRA

```python
LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
           target_modules=<全部语言注意力层>, modules_to_save=<merger [+ 顶部 N 层]>)
```

| 部分 | 参数 | 训练 |
|---|---|---|
| 语言注意力层的全部 Linear | LoRA r=16 / α=32 | 是（FP32 adapter） |
| 视觉编码器 | — | 冻结 |
| 语言 MLP、embedding、norm、lm_head | — | 冻结 |
| converter / merger（`model.merger.mlp.0` 或 `model.visual.merger`） | 26M（1B）、31M（两个 35B）、40M（Qwen3-VL-8B） | 是（全量 `modules_to_save`） |
| 可选顶部 N 层语言层 | 每层 22M（1B）、193M（8B）、843M（35B） | 是（`--train-top-layers`，单独学习率 1e-6） |

注意力层的名字由 family 决定，这是架构差异里最容易写错的一处：Qwen3.5 / Qwen3.6 的文本塔 40 层里，10 层是 `self_attn`、30 层是 `linear_attn`，**两类的所有 Linear 都要挂上**，只挂一个会漏掉大部分层。MiniCPM-V 4.7 同理。`_language_attention_targets` 在真实 module tree 上枚举，`_lora_model` 会拒绝空目标。

只训练 merger 是有实验依据的：视觉到语言的投影是模型适配新截图分布最薄的一层，单独放开它就有可观收益，而全放开视觉塔在几百条数据上只会过拟合。

控制台和 API 只允许选择完整权重。LoRA SFT（包括 RSI）选择合并版时，后台按注册信息 `metrics.merged_from` 找到原 adapter，用它的 `adapter_config.json` 指向的原始基座加载可训练增量，避免把同一增量叠加两次。实验记录和评测基线仍使用所选完整版本。合并来源缺失、已下线或与文件不符时停止，不改成新建 LoRA。普通基座没有合并来源，才会新建 adapter。

全参数训练和在线 RL 的首轮仍从所选完整权重开始；同一 RL 实验的后续轮次沿用本实验的策略。续训时，`_lora_model` 会逐项比对配方（r、alpha、dropout、bias、各类 pattern、target 集合、modules_to_save 集合），不一致直接拒绝，不会悄悄用一个改了配方的 adapter 续训。另外 modules_to_save 的完整层在加载时会转成 FP32，否则 BF16 目标模块会把细微更新舍掉。

### 全参数

`finetuning_method="full"` 放开全部参数。它是给 1B/8B 在小数据上做对照用的：AndroidWorld 几千行（`teacher-v8-thought` 为 8498 行）的规模下，全参数比 LoRA 更容易过拟合，当前主线配方都是 LoRA。

### 常见超参

下表的默认列仅对应直接调用 `policy_training.train()`。通过平台提交时由 `TrainingConfig` 填充：`learning_rate=1e-6`、`seed=0`、SFT `shuffle=true`、`finetuning_method=full`、`output_format=action-v1`。控制台表单、RSI 配方和训练器函数的默认值不是同一个概念。

| 参数 | `train()` 默认 | AndroidWorld 主线用法 |
|---|---|---|
| `learning_rate` | 1e-5 | RSI 续训当前最佳模型对应的 LoRA 2e-5；从头训 5e-5（v8，LoRA + merger）；全参数用 1e-6 量级 |
| `epochs` | 1 | 续训 1；从头训 2 |
| `gradient_accumulation` | 1 | 32（有效 batch 32） |
| `batch_size` | 1 | 1–4（micro-batch） |
| `cache_preprocessed` | 关 | 开 |
| `gradient_checkpointing` | 开 | 开（8B）；35B 视显存 |
| `shuffle` | 关 | 开（按 seed + epoch 生成置换，续训可复现） |
| `max_grad_norm` | 不裁剪 | v8 从头训练显式设为 **1.0**；当前 RSI 配方没有显式设置，不能从历史实验推断已启用裁剪 |
| `save_every` | 不存 | 从头训 1（保留 epoch-1；Console 对应 `checkpoint_every`） |
| `resume_every_updates` | 不存 | 10（每 10 次 update 存一次续训状态） |

### SFT 训练计划与课程采样

在 Console「新建训练实验 → SFT 训练计划」设置，或向 `POST /api/v1/training/preview` 传与创建实验相同的请求，计划放入 `config.sft_plan`。预览只读取已注册数据，不排队，不下载模型。创建带计划的实验时再校验一次，训练器用同一算法生成顺序。未传计划保持旧版恒定学习率、按 epoch 打乱和权重逻辑，不影响在线算法。平台仅支持单个 Accelerate 进程的 SFT 计划（可使用现有模型分卡）。

- 学习率：`schedule` 可取 `constant`、`linear`、`cosine`、`staged`。`learning_rate` 为峰值，`warmup_ratio` 为预热更新占比（向上取整），前 N 次以 1/N 到 1 线性升高。线性/余弦末步为峰值乘 `min_lr_ratio`；仅一次更新时取峰值。分段倍率为各阶段 `lr_factor`，预热限制在第一阶段。顶层参数组按相同比率缩放。调度按已完成的优化器更新推进，不按单条样本推进。
- 采样：`original` 使用原顺序或原有种子打乱；`task_balanced` 在 `group_id` 间轮转，开启 `cover_all` 时先保证每行一次；`curriculum` 按阶段 `mix` 分配固定百分比；`adaptive` 按实际样本量和各阶段 `multipliers` 分配。后三种要求 `shuffle=true`。总曝光是行数 × epochs，每个 epoch 尾部独立刷新梯度，阶段按实际更新窗口取整，不拆分窗口。每阶段、各类用最大余数法分配；同类不放回轮转，耗尽才重新洗牌。`max_exposure` 限制每一行的总次数，不按截图或语义去重。固定课程中，无样本的类别不可分配正比例。固定课程 `cover_all=true` 时预算或比例不足会拒绝，特别是单 epoch 通常无法同时满足非原始配比与全覆盖。
- 类别：显式 `sft_bucket` 可取 `basic`、`standard`、`hard`、`recovery`、`correction`。未标记时按同一 `episode_id` 的最大实际步号加一分短（≤6）、中（7–16）、长（≥17）三档。这不是人工技能评级或质量 A/B/C。RSI v19 起逐步标注新增示范并补齐未分类回放；回放去掉接管标志及其加权。旧数据不根据 `sft_weight` 反推纠错身份。`correction_weight` 只覆盖显式纠错行的原权重；不填沿用数据值。所有权重按各阶段实际曝光均值归一化。预览展示加权曝光比例，不等价于实测梯度贡献。
- 恢复：计划摘要随训练配方写入断点，校验数据、顺序、调度和总预算；改变阶段、epochs 等需新建实验。不另存随机游标，使用同一 seed 重建，再按原 epoch/batch 跳过已完成窗口。监控显示实际学习率、课程阶段、优化器更新、归一化 Loss 权重和进度。

#### 自适应课程（适用于 RSI 增量数据）

- **整份配方**：在 RSI 页面展开「新建 RSI 配方 · 自适应推荐配置」，或在训练实验页选择 SFT →「填入 RSI 推荐配置」。预填 LoRA + 视觉 merger、`thought-memory-action-v2`、峰值 `2e-5`、1 epoch、micro-batch 1、梯度累积 32、梯度裁剪 1、seed 0、打乱、预处理缓存、梯度检查点、每 10 次更新保存续训状态，以及下方课程计划。`checkpoint_every`、单行曝光上限、纠错权重留空，分别表示仅保留最终模型、不额外限制次数、沿用数据权重。配方不包含模型、数据集或评测设置。
- **仅课程计划**：在训练实验页展开「SFT 训练计划」→「载入 RSI 自适应示例」，预览后可保存为新配方。示例只修改计划：余弦衰减至峰值的 10%、预热 5%、全覆盖、下表的三阶段倍率。另在表单确认打乱、epoch、峰值学习率、有效 batch 等。控制台检查 `/api/v1/catalog` 的 `sft_sampling_modes`；旧控制面未声明 `adaptive` 时会禁用入口。

| 更新占比 | 基础 | 常规 | 复杂 | 恢复 | 纠错 |
|---|---:|---:|---:|---:|---:|
| 40% | 1.5 | 1.3 | 0.7 | 1 | 1 |
| 40% | 1 | 1 | 1 | 1.2 | 1.5 |
| 20% | 0.6 | 0.8 | 1.4 | 1.5 | 2 |

API 示例（`config.sft_plan`，两阶段简版）：

```json
{"sampling":"adaptive","cover_all":true,"stages":[
  {"percent":50,"multipliers":{"basic":1.5,"hard":0.7}},
  {"percent":50,"multipliers":{"basic":0.6,"hard":1.4}}
]}
```

- 阶段 `percent` 合计 100。每阶段至少指定一个类别倍率，范围 0.01–100，省略的类别为 1×，不与固定 `mix` 混用。空类别不占配额。倍率影响顺序和抽样次数，不改变单行 Loss 权重；没有 `correction` 样本时仍需留空 `correction_weight`。
- 先按各阶段实际行数、各类容量 × 倍率计算相对需求。全覆盖时预留每行一次，剩余曝光按总需求分配，达到上限后份额转给其他类。再按当前与后续阶段的需求拆分各类预算，最大余数取整。单轮全覆盖只改变顺序，不增加某类总次数，也不挤掉新增示范。只有一种类别时正常打乱。总曝光上限不足或某阶段分不到一个更新时仍拒绝，需增加预算或减少阶段。
- 新增、回放和保护回放共同参与分层，不额外按来源设硬性配额。RSI 在真实补录完成后计算计划；预览其他数据集只是演示，不是本轮的实际分布。

若本机已有尚未注册的候选集，可离线预演，`--preview-plan` 不加载权重或创建训练目录。示例配比仅供实验，并非最优结论：

```bash
PYTHONPATH=src .venv/bin/python -m alvarezgui.policy_training \
  --algorithm sft --base-model qwen3.6-35b-a3b --output-dir var/clean-joint-unused \
  --dataset var/candidate-v16-local-20261219/train.jsonl --output-format thought-action-v1 \
  --epochs 3 --batch-size 1 --gradient-accumulation 32 --learning-rate 5e-5 --shuffle --seed 42 \
  --sft-plan docs/clean-joint-plan.json --preview-plan
```

### 技能分层联合训练示例

正式数据集 `teacher-clean-skills-v1` 由 `candidate-v16-local-20261219` 派生，423 条轨迹、83 题、4,532 个目标（56 个仅动作）。不修改输入、历史、动作、说明或 Loss 权重。`sampling.jsonl` 的 `curriculum` 记录可重叠技能、分类原因和恢复证据，训练行仅多一个互斥 `sft_bucket`，不把标签写入 prompt。`basic` 为基础导航、按键和设备操作；`standard` 为一般业务操作及非问答终止；`hard` 为跨应用、有序多对象、约束筛选、计算、精确操作及带答案终止等。规则和搜索提示不是模型实测难度。

75 个历史恢复标记中 3 个随轨迹隔离；其余要求在前 8 个实际步骤内找到误操作（原始 mistake 或二审确认并转为仅历史的错误），中间只允许连续恢复，排除仅时钟变化；BrowserDraw 可用目标色与色板几何匹配佐证。60 个进入 `recovery`（其中 59 个有视觉变化、1 个匹配目标色），12 个证据不足保留原监督、不作恢复强化。恢复不是同状态纠错，`correction` 为 0，纠错权重留空。

在 Console 选 SFT、`teacher-clean-skills-v1`、`thought-action-v1`，手动设置 epochs=3、batch_size=1、gradient_accumulation=32、打乱、seed=42、learning_rate=5e-5，再点「载入技能分层示例」和「预览训练计划」。[计划 JSON](clean-joint-skills.json) 的恢复占比 1% → 2% → 3%，单行最多 5 次，三个阶段均覆盖 83 题。预演不等于训练结果。仅本地重建示例（不注册）：

```bash
PYTHONPATH=scripts:src .venv/bin/python scripts/skill_curriculum.py \
  --plan docs/clean-joint-skills.json --out var/skill-candidate-001
```

### 用已发布混合集预览

[技能分层计划](clean-joint-skills.json) 是 `config.sft_plan` 的**值**，不是完整训练请求；[三桶示例](clean-joint-plan.json) 用于未显式标记恢复和纠错的旧候选。下例只预览记忆版，不启动训练。使用前需已注册 `teacher-clean-skills-memory-v1`，并在当前 Shell 提供 `BASE`、`CONSOLE_PASSWORD` 和 `BASE_MODEL`（实际完整版本名）。代码使用 [控制面客户端](../src/alvarezgui/training_agent.py) 发送参数，不公开密码、不提交训练。

```bash
export BASE CONSOLE_PASSWORD BASE_MODEL
.venv/bin/python - <<'PY'
import json, os
from pathlib import Path
from alvarezgui.training_agent import ControlPlane

body = {
    'algorithm': 'sft', 'base_model': os.environ['BASE_MODEL'],
    'environment_version': 'android-firecracker-v1', 'reward_version': 'android-task-v1',
    'dataset_version': 'teacher-clean-skills-memory-v1',
    'config': {
        'finetuning_method': 'lora', 'train_merger_mlp': True,
        'output_format': 'thought-memory-action-v2', 'seed': 42, 'shuffle': True,
        'max_grad_norm': 1.0, 'cache_preprocessed': True, 'gradient_checkpointing': True,
        'epochs': 3, 'batch_size': 1, 'gradient_accumulation': 32,
        'learning_rate': 5e-5, 'resume_every_updates': 20, 'eval_trials': 0,
        'sft_plan': json.loads(Path('docs/clean-joint-skills.json').read_text()),
    },
}
cp = ControlPlane(os.environ['BASE'], os.environ['CONSOLE_PASSWORD'])
summary = cp.call('POST', '/api/v1/training/preview', body)
print({k: summary[k] for k in ('samples', 'updates', 'warmup_updates', 'missed', 'sha256')})
PY
```

同一份技能计划、3 个 epoch、有效 batch 32、seed 42，按本机已发布训练行复算：

| 版本 | 轨迹 / 题 / 目标 | 曝光 | 每 epoch 更新 × 3 | 各阶段更新 | 预热 | 计划摘要前 16 位 |
|---|---|---:|---:|---|---:|---|
| `teacher-clean-skills-v1` | 423 / 83 / 4,532 | 13,596 | 142 × 3 = 426 | 171 / 170 / 85 | 22 | `9b525af39465835f` |
| `teacher-clean-skills-v2` | 461 / 97 / 4,754 | 14,262 | 149 × 3 = 447 | 179 / 179 / 89 | 23 | `4a7b35a900370901` |
| `teacher-clean-skills-memory-v1` | 461 / 97 / 4,754 | 14,262 | 149 × 3 = 447 | 179 / 179 / 89 | 23 | `4a7b35a900370901` |

原版 `teacher-clean-skills-v2` 与记忆版的 4,754 行按 `basic / standard / hard / recovery / correction` 为 `792 / 1919 / 1983 / 60 / 0`，其中 56 个 `action_only` 是监督范围，不是第六个采样桶。`updates = epochs × ceil(行数 / (batch_size × gradient_accumulation))`，不是对全部曝光一次取整。三版均 `missed=0`，单行最多曝光 5 次。计划摘要用于比对采样与调度，不能替代图片或模型内容校验，也不是训练完成证明。

预览返回 422 时，按以下顺序检查：

1. 行协议与 `output_format` 一致，`seed` 在 `[0, 2^32)`，总曝光不超过 200 万，课程/均衡采样已开 `shuffle`。
2. 阶段不超过 12 个，`percent` 合计 100，每阶段 `mix` 合计 100，且有至少一个更新窗口；`max_exposure` 不低于 epochs。
3. 对比 `capacities` 和各阶段配额。空桶不可分配正比例，没有显式 `correction` 不填 `correction_weight`。若 `cover_all=true`，零配额也不能遗漏非空桶；不要靠改标签规避约束。
4. 通过后查看 `stages[].counts`（曝光）、`contributions`（按权重的份额）、`curve`（学习率采样点）。创建训练时传同一请求体到 `/api/v1/training/runs`，另加唯一幂等键；此操作会消耗训练资源。

### Memory 版与原版的同场对照

这是两个从 `qwen3.6-35b-a3b` 分别初始化的 SFT 实验。记忆版没有续训原版的 adapter，也未加入旧 RSI 轮次的补录。复现时，在上面的预览示例中将 `BASE_MODEL` 设为 `qwen3.6-35b-a3b`。原版预览需同时切换数据集和输出协议。

| 实验 | 训练数据集 | 模型协议 | 训练 run |
|---|---|---|---|
| 原版 | `teacher-clean-skills-v2` | `thought-action-v1` | `run_sft_teacher-clean-skills-v2_20261219-181306` |
| 记忆版 | `teacher-clean-skills-memory-v1` | `thought-memory-action-v2` | `run_sft_teacher-clean-skills-memory-v1_20261220-073414` |

两版使用同样的原始轨迹、动作和三阶段采样计划。记忆版有 1,823 行获得更长历史，2,976 行输入包含非空记忆，1,175 行输出包含非空更新。`qc.json` 的 `migration.visibility_before` 和 `visibility_after` 显示，9 处长随机串中，无法在文本上下文中找到的数量从 8 降至 0。该检查不读取截图，不能证明记忆标注正确或模型成功率提升。

正式对照将 `eval_baseline` 设为 `sft-clean-joint-v1-final-merged`，记忆版合并目标为 `sft-clean-memory-v1-final-merged`。设 `eval_set=android_world-eval`、`eval_step_budget=official`、`eval_trials=4`、`eval_seed=0`。合并注册后，两个模型在同一请求中以温度 0 评测，各用自己检查点的协议。核对 116 题 × 4 次 × 2 版共 928 个有效结果，再按题比较成功次数和超时。预览摘要相同只说明采样计划一致；实验同时改变历史窗口、记忆和输出预算，不能把变化归因于单一因素。

### 保存与复用 SFT 配方

在「新建训练实验」选择 SFT，配置训练参数和计划，填写配方名称后点「保存为新版本」。也可以从已有实验的「复用配置」进入表单再保存。**同名保存新增版本，不覆盖旧版本，也不会提交训练。** 载入时只替换微调方式、输出格式、优化与保存参数、训练 seed 和 `sft_plan`，保留当前模型、产物名称、数据集、Runtime 和自动评测设置。

选择版本并点「载入配方」后，再按实际数据集预览。直接修改训练参数会按自定义配置提交；需要可追踪的版本就先另存。保存时验证参数和计划结构，数据分桶、覆盖率和更新预算在预览及带计划的训练提交时验证。

**API 示例**：以下是 `POST /api/v1/training/recipes` 的请求体。每次提交都会保存一个新版本，不需要指定数据集。示例用训练 seed 42、余弦衰减和 5% 预热，保留原始样本分布；并非 RSI 默认值。

```json
{
  "name": "增量续训",
  "config": {
    "finetuning_method": "lora", "train_merger_mlp": true, "output_format": "thought-action-v1",
    "learning_rate": 0.00002, "epochs": 1, "batch_size": 1, "gradient_accumulation": 32,
    "cache_preprocessed": true, "gradient_checkpointing": true, "resume_every_updates": 10,
    "seed": 42, "sft_plan": {"schedule": "cosine", "warmup_ratio": 0.05, "min_lr_ratio": 0.1}
  }
}
```

用 `GET /api/v1/training/recipes` 查询版本，按返回的 `name` 和 `version` 引用，不要假定刚保存的是 v1。两种入口的传法不同：

| 入口 | 如何使用返回的版本（以 v1 为例） |
|---|---|
| 手动 SFT 预览或提交 | 将返回的 `config` 复制为实验配置，再在其中加入 `"recipe":{"name":"增量续训","version":1}` 和本次评测等设置。只有版本号不会自动填充训练参数。 |
| [RSI 建轮](rsi.md#2-新建轮次与核对靶题) | 在请求体**顶层**加入 `"recipe":{"name":"增量续训","version":1}`，由服务读取并冻结参数。 |

版本不存在返回 404；手动提交的训练参数与版本不一致返回 409。实验保存实际参数，不在执行时查找最新版。

### RSI 提交的训练配方

新轮未选配方时，按[RSI 自动配方规则](rsi.md#自动训练配方)生成 LoRA + merger、`thought-memory-action-v2` 的自适应课程；训练前以实际导出行重算计划。`diagnosis.auto_recipe` 和 `qc.json.auto_recipe` 保存依据、具体配置、推荐原因和采样摘要。已有轮次不追溯更改；无自动配方标记的历史轮仍沿用冻结配方或旧默认。训练器函数默认值、手动表单示例和 RSI 实际提交值不是一回事；复现实验要看该 run 的 `config` 和 `metrics.json`。

**跨轮继续训练 LoRA 与同一 run 的故障恢复不同。** RSI 新建 run，继承可训练的 adapter 权重，使用新数据集和新的训练进度；不会接着上一轮的 optimizer 或 batch 游标训练。下面第 6 节描述的是同一 run 被抢占后的恢复。

## 5. 多卡与显存

`cards` 由 launcher 按基座权重大小算出（`tensor_parallel_size()`）（一张 H800 按 0.8 预留再留 20 GB KV 缓存，约 44 GB 权重/卡，只取 2 的幂）：

| 基座 | 权重 | 卡数 |
|---|---|---|
| MiniCPM-V-4.7-1B | ~3 GB | 1 |
| Qwen3-VL-8B | ~17.5 GB | 1 |
| Qwen3.6-35B-A3B | ~71.9 GB | 2 |
| MiniCPM-V-4.7-35B-A3B | ~70.4 GB | 2 |

`cards > 1` 时训练器用 `device_map="auto"` 在**单进程内**按层切分，Accelerate 看到 device map 就不再搬运。代价和限制：

- 不能用多进程（`accelerator.num_processes != 1` 直接报错），所以没有数据并行；两张卡的利用率不是 2 倍。
- **没有设 `max_memory`**。按层均分不会给 device 0 的视觉塔和激活留余量，长序列时会偶发 allocator OOM（释放缓存后重试成功，但会拖慢）。35B 冒烟和 8B 早期训练都出现过一次。
- 如果正式训练反复 OOM，下一步是给 `from_pretrained` 传 `max_memory={0: "...", 1: "..."}` 手动压 device 0，而不是减 batch（减 batch 会改变有效 batch）。

### 可选：复用已调度的 H800 Pod

在 **资源总览 → GPU 训练/推理 → 设置池大小** 中分别填写 1、2、4、8 卡 Pod 的数量，保存前核对总卡数。例如「2 卡 Pod 数」填 2、其余填 0，就是 2 个 Pod 共 4 张 H800。**空闲时也占用 GPU**。配置保存在节点 `limits`，下次心跳开始同步，无需重启；实际就绪时间取决于集群调度。缩容不打断在用槽位，全部清零关闭。只停止 launcher 不会释放池。切换集群前清理旧池，设置随节点带到新集群。

首次未设置时使用 launcher 的 `ALVAREZ_H800_POOL` 默认值（例如 `2,2`，每项代表一个 Pod 的卡数），未指定则关闭。Console 保存后优先于环境默认值，含显式的 0。各规格默认最多 8 个 Pod，若环境已指定更高数量则以该数量为上限。

- 手动「上线到 H800」、离线训练、在线 RL 常驻训练与采样、逐模型评测和 [RSI 临时学生推理](rsi.md#同状态教师纠错v16-引入v23-默认开启) 均优先使用卡数精确匹配的空槽。每个评测模型单独占一个槽位；只有一个空位时另一模型仍可申请独立 Deployment。无匹配、尚未就绪或池同步失败时走原调度。之后若有匹配空位，launcher 会复查专属 Pod：仅在单副本仍为 Pending、未绑定节点、未启动容器且任务脚本一致时，前台删除专属 Deployment 并确认旧 Pod 退出，再分配池槽。已绑定节点（包括拉镜像中）、已发布的服务和权重合并任务不迁入池中。
- 手动上线的公共模型 HTTP API 保留 Bearer 鉴权，启动时从 `8577` 到 `8999` 依次绑定首个空闲端口，全部占用时启动失败。以资源页的实际端点为准。旧实例需用新版 Launcher 重新部署才能切换端口，重新部署会生成新令牌。SGLang 内部端口、评测、RL 和临时学生不受影响。
- 手动部署的租约标识为 `eval_manual_<请求后缀>`，仅复用推理槽协议，不创建评测，也不与评测或 RL 共享服务。模型常驻期间独占槽位，下线或部署失败时释放租约。切换集群时，手动部署随迁，RSI 临时学生仍需等待本轮释放。
- 只复用 Running、Ready 且空闲心跳新鲜的 Pod，独占租约保存在 `${ALVAREZ_CFS_ROOT}/alvarez-pool/<cluster>/<slot>/lease.json`。每个集群运行一个 launcher。任务结束后容器退出，Kubernetes 在同一 Pod 中重启容器，清理旧进程；重启退避期间不接新任务。被抢占的 Pod 由 Deployment 补建。原槽位只有一个未终止的 Pending Pod 时，池内 SFT 和尚未发布端点的逐模型评测可迁往同卡数的健康空槽。SFT 还要求补建 Pod 未绑定节点、无容器状态。launcher 必须先取得旧槽位的 `worker.lock`，复核租约和结束标记后才转移；旧 worker 未退出或暂无合适空槽时仍保留原租约。SFT 沿用原 run 目录和最新完整断点，断点之后未保存的步骤会重算。**省去命中时的排队和镜像冷启动，不缓存 GPU 权重，也不保证不被抢占。**
- 用 `kubectl --kubeconfig <当前集群配置> get pods -l alvarez-pool=1 -o wide` 查看 Pod；节点心跳 `resources.pod_pool` 中的 `starting`、`idle`、`busy` 表示启动或恢复中、可分配、已接单。评测还需通过带令牌的模型健康检查才会发布地址。

## 6. 断点续训

H800 是 best-effort 资源，Pod 随时可能被抢占，所以 SFT 必须能续。

- `checkpoint_dir` 开启（launcher 对 SFT 固定设为 run 目录下的 `resume/`），每个 epoch 结束、以及每 `resume_every_updates` 次 optimizer update 保存一次 `step-<N>/`：只存可训练参数（LoRA、`modules_to_save`，全参数时是全部权重）、optimizer、RNG，外加配方摘要、累计 loss / update 和本 epoch 已训 batch 数。冻结的基座（或续训起点 adapter）恢复时照常重新加载，不复制。
- 只保留最新一份完成状态；用临时目录 + 原子 rename 发布，所以「写了半个」的状态不会被当成可续的。
- 同目录只允许一个写入进程；基础模型和 processor 必须保持不变。
- `epochs` 始终表示**总目标轮数**，包括已完成的。epoch 中途恢复时跳过已训的 batch，只重做上次保存之后的部分，不会多训一轮。
- `shuffle` 的置换只由 `seed` 和 epoch 号决定，所以续训重放的是同一个顺序。
- 配方（基座、学习率、累积、LoRA 开关、输出格式、seed、merger、顶部层、batch、预处理缓存、梯度检查点、shuffle、数据集与图片的 SHA-256）写进恢复目录，不一致会拒绝续训。
- `elapsed_seconds` 只统计**本次调用**的训练/导出时间，不含模型和状态加载，也不含之前调用。看整次训练耗时要自己把日志里的多次调用加起来，这一点和 `metrics.json` 的字面意思不同。

目前断言在多 Accelerate 进程下不支持：`checkpoint_dir` 和 `batch_size > 1` 都要求单进程。

### 训练进度与指标排障

**SFT 指标不依赖课程配方。** 新训练的横轴为实际曝光样本步，包括乱序、重复采样和恢复后的累计步数。旧 run 仅显示当时已记录的曲线，不回填。所有监控只观察训练，不影响采样、权重或优化器。

| 指标 | 口径 |
|---|---|
| Loss、平滑 Loss | `train/loss` 是实际加权值；`train/loss_smooth` 为最近 50 个样本的算术平均，开始时使用已有样本。 |
| 进度、优化器更新、样本权重 | 无训练计划也上报。进度按已曝光 / 总计划曝光，`loss_weight` 是归一化行权重，无加权时为 1，不混入记忆字段的 token 权重。课程阶段仅在有计划时显示。 |
| 梯度范数、裁剪触发率 | 每个梯度同步窗口末步记录裁剪前有限范数。仅配置阈值时记录 `train/grad_clip_rate`，即范数超过阈值的窗口占比；恢复时沿用相同阈值下已保存的计数。 |
| 难度与来源 Loss | `train/loss_bucket/*` 与训练计划共用五类分桶逻辑，缺标签按轨迹长度分类；`train/loss_source/new` 包含新增示范和教师接管，`replay` 包含普通和保护回放。H800 使用 CFS `sampling.jsonl` 的清单校验和、样本 ID 和 `step_uid` 对齐，记忆视图沿用原步来源。无可靠来源时省略此组。两类分组均除去行权重，保留 token 级权重，按实际曝光上报，不代表独立评测成功率。 |
| 吞吐和 ETA | H800 从首个已完成微批开始，按最近最多 100 个微批的样本数和墙钟时间估算；包含期间保存断点的开销，不含模型加载、前置缓存、合并和评测。恢复后重新计时。 |
| GPU | H800 Pod 后台约每 5 秒调用一次 `nvidia-smi`，记录可见卡平均利用率和合计已用显存（MiB，页面换算 GiB），在后续微批末步上报最新读数。卡数不符或无法读取时省略相应指标，不用零代替。 |

请求 `max_points` 时 Loss 等观测值分段取均值，进度、更新计数、课程阶段、累计裁剪率和 ETA 取段末值。

**`RUNNING` 只表示 launcher 已认领 run，不代表模型已开始更新参数。** 打开「训练实验」中的对应 run，先看页底「训练日志」，再看曲线。RSI 用户可从第四步的训练链接进入。以下针对 H800 离线 SFT。

| 看到的信号 | 实际进度与下一步 |
|---|---|
| `claimed`、`staged`、`created deployment`，还没有 `pod … started` | 正在准备数据或等 Pod 启动。在对应 H800 集群查看 Pod 及事件，区分等待调度、拉取镜像和启动失败。 |
| `training … rows from …`、`Loading weights: …%` | 已读入数据或正在加载权重。百分比是权重加载进度，不是训练样本进度。首次加载、恢复状态和首批预处理期间没有新 loss 属正常现象。 |
| 再次出现 `pod … started`，权重进度从低位重新开始 | 容器重新启动或 Pod 被替换。对照时间、Pod 名和事件确认原因；仅有 `Killing` 不能断定是抢占。基座需要重新加载，已有断点是否恢复看 `sft_resume`。 |
| 出现 `train/loss` 或 `sft_progress` | 已进入训练。每个 batch 计算完成后按样本写入 `train/loss` 和 `train/learning_rate`，无需等满梯度累积窗口。日志每 50 个样本步打印一次 `sft_progress`；`step` 是累计样本数，`updates` 是优化器更新次数。 |
| `sft_checkpoint` / `sft_resume` | 分别表示断点已保存 / 已恢复。首个断点前中断需要从头计算；之后从最新完整断点继续。曲线最后一步不一定是可恢复步数。 |

**区分“还没生成”和“没有上报”**：在挂载 CFS 的控制机上，将 `run_id` 换成训练 ID（不是 `rsi_…`），执行以下只读检查：

```bash
run_id='替换为训练ID'
work="${ALVAREZ_CFS_ROOT:-/ainf-cfs/yangtianze}/alvarez-runs/$run_id"
ls -lh "$work"
# 权重进度常以回车刷新，控制台可能要等换行后才收到这一段。
if test -f "$work/run.log"; then tr '\r' '\n' < "$work/run.log" | tail -n 12; fi
if test -f "$work/metrics.jsonl"; then tail -n 1 "$work/metrics.jsonl"; fi
if test -f "$work/relay-offsets.json"; then cat "$work/relay-offsets.json"; fi
journalctl -u alvarez-h800-launcher --since '2 hours ago' --no-pager | grep -F -e "$run_id" -e 'advance failed' -e 'metric' | tail -n 20
```

1. **没有 `metrics.jsonl`**：先看最近一次启动后的日志和 `FAILED` 标记。若根本没启动，在对应集群和命名空间执行 `kubectl get pods -l "alvarez-run=$run_id"`，再用 `kubectl describe pod <Pod名>` 查看事件。新 Pod 的 `RESTARTS=0` 不代表这个 run 从未换过 Pod。
2. **文件在增长，页面没更新**：launcher 默认每轮轮询后等待 15 秒，按完整换行转发。比较 `wc -c < "$work/metrics.jsonl"` 与 `relay-offsets.json` 的 `metrics` 字节偏移。短暂落后正常；若连续多轮不动，检查 launcher 服务、CFS 读取和上传报错。`log` 是另一份偏移，不能证明指标已上传。
3. **偏移已跟上**：用已登录会话查看 `GET /api/v1/training/runs/{run_id}/metrics?max_points=500` 的 `series["train/loss"]`。这是控制台读取的降采样序列，按末点的 step 判断进度，不按点数。若接口已有数据，核对页面 run ID 和浏览器请求；若为空，再查控制面写入及 `training_metrics`。不要用训练结束才生成的 `metrics.json` 判断实时上报。

实现：[训练回调](../src/alvarezgui/policy_training.py) → [Pod 写入与 launcher 转发](../src/alvarezgui/h800_launcher.py) → [指标存取](../src/alvarezgui/registry.py)。

## 7. 产物

```
<output_dir>/
├── adapter_model.safetensors      # LoRA（全参数训练时是完整权重）
├── adapter_config.json
├── policy_config.json             # 服务端据此拼 prompt 和解析输出
├── metrics.json
└── （processor / tokenizer 文件）
<output_dir>/../epoch-<N>/          # save_every 时每个中间 epoch
<checkpoint_dir>/step-<N>/           # 续训状态，只保留最新一份
```

`policy_config.json` 是训练和服务的契约，字段：

| 字段 | 作用 |
|---|---|
| `output_format` | 本页第 3 节的四种协议之一；决定动作空间、prompt 和 max_tokens |
| `coordinate_space` | 固定 `normalized-1000` |
| `max_tokens` | 128 / 256 |
| `finetuning_method` | `lora` / `full`；决定服务端是否要先合并 |
| `train_merger_mlp` | 记录配方，便于审计 |
| `visual_views` | `full` |
| `history_steps` | 训练和非评测服务回放的历史步数，缺省为 0；专用评测服务统一使用最多 16 步，再按记忆模板投影 |
| `history_outcomes` | 历史里是否带当前前台包名的注解；只在训练时见过才开 |

`history_outcomes` 是踩过坑的开关：12-01 给一个从没见过注解的 checkpoint 下发前台包名，模型学会把注解抄进回复（84 个 episode 里 22 个）。现在默认关闭，需要显式训练过才启用。

`metrics.json` 记录了 loss、样本数、更新次数、吞吐、峰值显存、预处理/训练耗时、base model、配方全部字段。launcher 注册模型时读它，控制台按它展示。

## 8. 训练后自动评测

全 AndroidWorld 评测可在训练请求的 `config` 设置 `eval_home_open_app: true`。合并后自动将新模型和 `eval_baseline`（若有）全部列入 `home_open_app_versions`，两者都从桌面起步，`open_app` 每次占一步。此项只决定评测，不改变训练行或预算；默认为 `false`，沿用预开应用的旧协议。要让模型学习启动动作，训练行也需按该协议构造。

只有 `eval_trials > 0` 且 `eval_tasks` 非空才发起自动评测。`eval_set` 会在创建时展开到 `eval_tasks`。API 默认 `eval_trials=4`、`eval_step_budget=fixed`；SFT 固定预算为 50 步，不读取 rollout 的 `config.max_steps`。`official` 对 AndroidWorld 才按题应用。自动评测使用 `temperature=0`，起始 `eval_seed` 留空时沿用训练 `seed`，后端为 `auto`；若用于 RSI 建轮，必须从 0 开始连续跑 4 次。训练选择 `firecracker` 不会把设备题强制派到 Firecracker。

自动评测默认只评训练后的完整模型。可在「自动评测对照模型」选择另一份完整权重（`eval_baseline`），与新模型在**同一个评测请求**中对比；评测次数为 0 时表单不提交对照模型。LoRA 产物须等合并版本注册后再评测，合并失败不会改评 adapter。RSI 默认以本轮底座为对照。

AndroidWorld 的分数跨天不可复现：初始状态按「今天」生成，50 步长轨迹会把微小差异级联放大。12-03 实测同一个 v2 checkpoint 跨天两次只有 13/84 动作序列完全一致，总分从 17/84 掉到 12/84。所以：

- 比较模型 → 同一个评测请求，成对跑。
- 跨天的绝对分数 → 只作参考，不写进结论。

### RSI 正式验收与历史实验的区别

RSI 使用 `eval_set=android_world-eval`、`eval_step_budget=official`、`eval_trials=4`、`temperature=0`。每道题只有一组题面参数；四次 trial 是重跑，不是四道独立题。双模型正式验收必须取得 116 题的全部 928 个可计分结果，不能只用已完成的子集晋级。补齐后逐题比较成功次数，再按涨跌题数裁决。`pass@1`、`pass@k` 便于观察，但不能替代[RSI 的验收条件](rsi.md#6-成对评测与裁决)。

下面是历史实验。题集、步数预算和运行环境曾经变化，不能把这些数字当成新一轮的对照组。

历史实验 `sft-v15-cont-final`：以 v8 LoRA `run_sft_teacher-v8-thought_20261206-221018-final` 为底座，在 `teacher-v15-cont`（2500 行 = 新题 256 行 ×3 + v8 每题 20% episode 回放 1732 行）上续训，lr 2e-5、1 epoch，训练 run 为 `run_sft_teacher-v15-cont_20261214-164043`。下表列出与 v8 的三次同请求成对评测，均使用题面 seed `1000000` 和固定步数预算，不是现行 RSI 正式验收。`eval_3aae88ba` 有一条 v15 trial 被取消，所以分母是 387 而不是 388。

| 评测 | v8 pass@1 | v8 pass@k | v15 pass@1 | v15 pass@k |
|---|---:|---:|---:|---:|
| `eval_73da1d08`（2 trial） | 103/194 | 59/97 | **110/194** | **64/97** |
| `eval_3aae88ba`（4 trial） | 206/388 | 62/97 | **222/387** | **70/97** |
| `eval_2bc94d26`（95 题，4 trial） | 201/380 | 62/95 | **213/380** | **69/95** |

3 道目标题（FilesDeleteFile / ClockTimerEntry / SystemCopyToClipboard）两次合计 v8 1/18、v15 11/18；其余 94 题没有掉分。当前 `android_world-eval` 共 116 题，按题自动分配 Firecracker 或 Emulator。`eval_2bc94d26` 是四节点代码一致后的历史 95 题基线；前两次评测里 Browser 三题和 ClockStopWatchRunning 的分数受节点间代码不一致影响，不当作模型差异。

未训练的 **Qwen3.6-35B-A3B base 基线为 7/84**（`eval_458328d6…`），只作基座参照，不直接计算提升幅度。

v8 是从头训练的底座：`teacher-v8-thought`，2 epoch、lr 5e-5，`eval_988088465f064509a5ba762914d6ec1b`（84 题 × seed 0–2）pass@1 106/252、pass@3 47/84。

v8 的成功不能脱离梯度裁剪单独归因于新数据。同一份 v8 数据、同一学习率和 epoch 数，未裁剪的 `run_sft_teacher-v8-thought_20261206-040357` 在约 14k sample step 起发生优化失稳，raw grad norm 最高 1677，最终单次评测仅 1/84。加入 `max_grad_norm=1.0` 后：

- raw grad norm 中位数 1.56、最大 4.55，没有 >20 的更新；指标图记录的是裁剪前的值。
- 14001–16996 步平均 loss 0.377，没有再现未裁剪 run 的后段上升。
- 2 epoch 共 16996 sample step / 532 次更新，最终平均 loss 0.467；训练 11597 秒，含预处理与导出 13297 秒，2 张 H800。
- `checkpoint_every=1` 同时保留了 epoch-1 和 final；epoch-1 是 8498 步 / 266 次更新。

`teacher-v8-thought` 共 8498 行 / 504 episode，由多轮教师正例与 recovery 构成，包含 51 条 r4 Kimi 教师成功 episode。Recipe 每题最多保留 3 条差异性正例，短任务家族行 ×2。

## 9. 加一个新基座

支持一个新架构 = 在 `model_families.py` 加一个 `ModelFamily` 条目，字段全部在真实 checkpoint 上实测，不能照抄：

| 字段 | 怎么得到 |
|---|---|
| `model_type` | checkpoint `config.json` |
| `image_concat` | processor 输出里每张图的 tensor 和拼接维度 |
| `text_keys` | 每条样本的 per-token tensor 名 |
| `language_layers` / `attention_modules` | 在 `named_modules()` 上枚举，确认 LoRA 目标不为空、不重复 |
| `merger_module` | 视觉到语言的投影模块路径 |
| `chat_template_kwargs` | 需要 `enable_thinking: False` 等 |
| `generate_kwargs` | 推理时的采样必需参数 |

`scripts/probe_model_family.py` 在真实 checkpoint 上验证四件事：

1. LoRA 目标数和可训练参数数；
2. micro-batch 2 的 loss 等于两条单样本 loss 的均值（collation 无损）；
3. 几条真实样本训练几步后 loss 下降，checkpoint 能被模型服务重载；
4. base 和训练后的模型都能对真实截图输出动作。

四条全过才算支持这个架构。Qwen3.6 就是这样加进来的（`qwen3_5_moe`），并且用已知的 MiniCPM 条目做对照复现，确认方法本身没写错。

## 10. 设计取舍

- **严格解析，不修复输出**。正式评测直接解析完整 JSON，拒绝前置解释、重复键和非法动作。首次非法输出即记 `invalid_output`，不重问、不执行、不提交记忆。基础设施故障仍独立重试。教师采集、Device Lab 不属于正式评测。
- **同协议配对**。H800 专用评测中，未带输出协议的 Base 与一种训练协议同场时使用对方的输出格式和记忆模板，包括只补跑 Base 的情况。多个训练协议无法唯一确定 Base 协议时拒绝启动。仅比较已训练模型时不改写各自协议；比较权重须另外确认模板、起点及动作集一致。正式推理不附加前台包名或纠错提示；按动作、思考动作、记忆协议分别固定为 128、256、384 输出 tokens。旧成绩须按原协议解读。
- **一行一个决策步，不是一条轨迹**。SFT 不需要 episode 结构，teacher forcing 天然对齐；代价是 loss 看不出多步一致性。
- **数据侧硬校验而不是文档约定**。评测 seed、thought 长度、mistake 目标这些如果只写在 README 里，一定会被绕过；写在 `load_dataset` 里绕过不了。
- **单进程多卡而不是数据并行**。省掉分布式通信和故障点，代价是吞吐上限；对 100 题规模的训练够用。
- **只用一次 pass 的 e2e 测试覆盖训练器**。训练本身不可复现地贵，所以逻辑（掩码、collate、权重、advantage）用 CPU 单测，真实 GPU 只做冒烟。
