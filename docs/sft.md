# 监督微调（SFT）设计

本文说明平台怎么把一批轨迹变成可服务的 GUI 策略：数据契约、prompt 与 loss 掩码、LoRA 配方、多卡、断点续训、产物格式，以及训练结束后的评测。实现全部在 `src/alvarezgui/policy_training.py`（训练）和 `src/alvarezgui/model_families.py`（架构差异），控制面只负责白名单字段和调度。

推箱子时代的实验记录保留在 [WORKLOG.md](../WORKLOG.md)，本文只描述当前 AndroidWorld 主线的通用设计。

## 1. 一次 SFT 的完整链路

```mermaid
flowchart LR
    D["数据集 train.jsonl<br/>+ 同目录/CFS 图片"] --> V["load_dataset<br/>逐行硬校验"]
    V --> P["launcher 暂存到 CFS<br/>spec.json + pod.sh"]
    P --> G["H800 Pod<br/>train(algorithm=sft)"]
    G --> C["output/final<br/>adapter + policy_config"]
    C --> R["注册模型版本"]
    R --> S["自动合并 LoRA<br/>&lt;version&gt;-merged"]
    S --> E["自动评测<br/>android_world-eval"]
```

控制台点「新建训练实验」→ 算法选 `sft` → 控制面校验并写入 training run → `alvarez-h800-launcher` 认领、按基座权重大小申请卡数、把源码快照和数据集暂存到 CFS → Pod 里 `train()` 跑完 → 注册模型；LoRA 版本自动合并成 `<version>-merged`（控制面主机上的 Docker 容器，不占 H800），注册后按 `eval_set` 对合并版本起评测 Pod。

## 2. 数据契约

一行一个**模型决策步**（一张截图 + 一个目标输出），不是一条 episode。

```json
{
  "id": "AudioRecorderRecordAudio:1:0",
  "episode_id": "AudioRecorderRecordAudio:1",
  "group_id": "AudioRecorderRecordAudio",
  "step_id": 0,
  "image": "/home/alvarez-datasets/teacher-v2/images/AudioRecorderRecordAudio-1-000.png",
  "conversations": [
    {"role": "user", "content": "<instruction + 动作 schema + history>"},
    {"role": "assistant", "content": "{\"thought\":\"...\",\"type\":\"tap\",\"x\":499,\"y\":816}"}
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

`load_dataset`（逐行）和 `validate_rows`（训练前整批）执行以下检查，任何一条不过就整批拒绝，不会跳过坏行：

| 检查 | 拒绝原因 |
|---|---|
| `output_format` 与本次训练一致，且在 `policy_output.MAX_TOKENS` 里 | 同一批混了两种协议 |
| 最后两轮必须是 `user` → `assistant` | 行结构错 |
| 最后一条 user prompt 必须逐字等于 `policy_instruction(instruction, output_format, history, history_outcomes)` | 训练时看到的 prompt 和线上服务拼出来的不一致，等于训了个假输入 |
| assistant 内容能被 `parse_policy_output` 严格解析 | 目标本身不合法 |
| `thought-action-v1` 的 thought ≤ 30 词 | prompt 里承诺了 30 词上限，超了就是教模型违反自己的格式 |
| `app_image` 的 seed 不属于评测 seed 集合 | 训练集混入评测题，之后所有评测分数失效 |
| 行上 `mistake: true` 的行不能当训练目标 | mistake 只该出现在 history 里，当目标等于教模型犯错 |
| 所有行的 `history_steps` 一致，且 `len(history)` 不超过它 | 服务端按 `policy_config.history_steps` 回放历史，行内不一致就会在线上看到不同的历史长度 |

`invalid_output: true` 的行是例外：它是被拒绝的 rollout 输出，只用于在线 RL 的负 advantage，SFT 不会接收（`validate_rows` 只允许策略算法训练这类行）。

数据来自教师录制，构建流程见 README 的[数据从哪来](../README.md#数据从哪来)。核心规则：`mistake` 步留在 history、不进目标；不以 `terminate` 结尾的 episode 整条丢弃。

## 3. Prompt 与 loss 掩码

模型看到的是「任务指令 + 坐标系说明 + 动作 schema + 最近 N 步历史」，要它只回一个 JSON。两种协议：

| 协议 | 目标格式 | max_tokens |
|---|---|---|
| `action-v1` | `{"type":"tap","x":int,"y":int}` 等 | 128 |
| `thought-action-v1` | 同样，但必须带非空 `"thought"`，≤30 词 | 256 |

thought 版的 thought 会**进入它自己的历史**：下一行的 history 里带上这一步的 thought，模型能看到自己之前为什么这么做。这样多步推理是连贯的，代价是历史更长、显存更高。

### 掩码怎么做的

```python
batch, prompt_length = 渲染(prompt_only=True)      # 只有 user 部分
full,    _           = 渲染(完整对话)              # user + assistant
assert full.input_ids[:, :prompt_length] == prompt.input_ids
labels = full.input_ids.clone()
labels[:, :prompt_length] = -100                   # 只对 assistant 部分算 loss
labels[labels == pad_token_id] = -100
```

第一行的 `assert` 是硬性的（`_masked_batch` 里不满足直接抛错）。它保证了「prompt 是完整对话的前缀」这个前提，否则按长度切出来的 `-100` 边界会错位，训出来的东西没有任何意义。

这也是为什么 Qwen3.5 / Qwen3.6 的 family 条目里 `chat_template_kwargs` 强制 `enable_thinking: False`：开 thinking 时，模板对「带答案」和「不带答案」渲染的格式不同（比如多一层 `<think>` 包装），prompt 不再是前缀，训练会立刻失败。thought-action-v1 的思考写在 JSON 的 `thought` 字段里，和模板 thinking 是两回事。

loss 的粒度：

- **每条样本内部**：对有效 assistant token 求平均（`_sft_sample_losses`），不是整批求和。
- **每个累积窗口**：对窗口内实际样本数求平均，尾批不漏样本也不放大。
- 因此 micro-batch 和梯度累积怎么配，每条样本的权重都不变。这是当初能放心开 batch 4 的前提（实测吞吐 4.2 倍，见 README「其他优化」）。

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

继续训练已有 adapter 时，`_lora_model` 会逐项比对配方（r、alpha、dropout、bias、各类 pattern、target 集合、modules_to_save 集合），不一致直接拒绝，不会悄悄用一个改了配方的 adapter 续训。另外 modules_to_save 的完整层在加载时会转成 FP32，否则 BF16 目标模块会把细微更新舍掉。

### 全参数

`finetuning_method="full"` 放开全部参数。它是给 1B/8B 在小数据上做对照用的：AndroidWorld 几千行（`teacher-v8-thought` 为 8498 行）的规模下，全参数比 LoRA 更容易过拟合，当前主线配方都是 LoRA。

### 常见超参

| 参数 | `train()` 默认 | AndroidWorld 主线用法 |
|---|---|---|
| `learning_rate` | 1e-5 | 从当前最佳 adapter 续训 2e-5（v15）；从头训 5e-5（v8，LoRA + merger）；全参数用 1e-6 量级 |
| `epochs` | 1 | 续训 1；从头训 2 |
| `gradient_accumulation` | 1 | 32（有效 batch 32） |
| `batch_size` | 1 | 1–4（micro-batch） |
| `cache_preprocessed` | 关 | 开 |
| `gradient_checkpointing` | 开 | 开（8B）；35B 视显存 |
| `shuffle` | 关 | 开（按 seed + epoch 生成置换，续训可复现） |
| `max_grad_norm` | 不裁剪 | **1.0**（v8 起的主线；每次更新前裁剪梯度 L2 范数，指标图保留裁剪前的值） |
| `save_every` | 不存 | 从头训 1（保留 epoch-1；Console 对应 `checkpoint_every`） |
| `resume_every_updates` | 不存 | 10（每 10 次 update 存一次续训状态） |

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

## 6. 断点续训

H800 是 best-effort 资源，Pod 随时可能被抢占，所以 SFT 必须能续。

- `checkpoint_dir` 开启（launcher 对 SFT 固定设为 run 目录下的 `resume/`），每个 epoch 结束、以及每 `resume_every_updates` 次 optimizer update 保存一次 `step-<N>/`：只存可训练参数（LoRA、`modules_to_save`，全参数时是全部权重）、optimizer、RNG，外加配方摘要、累计 loss / update 和本 epoch 已训 batch 数。冻结的基座（或续训起点 adapter）恢复时照常重新加载，不复制。
- 只保留最新一份完成状态；用临时目录 + 原子 rename 发布，所以「写了半个」的状态不会被当成可续的。
- 同目录只允许一个写入进程；基础模型和 processor 必须保持不变。
- `epochs` 始终表示**总目标轮数**，包括已完成的。epoch 中途恢复时跳过已训的 batch，只重做上次保存之后的部分，不会多训一轮。
- `shuffle` 的置换只由 `seed` 和 epoch 号决定，所以续训重放的是同一个顺序。
- 配方（基座、学习率、累积、LoRA 开关、输出格式、seed、multiview、merger、顶部层、batch、预处理缓存、梯度检查点、shuffle、数据集与图片的 SHA-256）写进恢复目录，不一致会拒绝续训。
- `elapsed_seconds` 只统计**本次调用**的训练/导出时间，不含模型和状态加载，也不含之前调用。看整次训练耗时要自己把日志里的多次调用加起来，这一点和 `metrics.json` 的字面意思不同。

目前断言在多 Accelerate 进程下不支持：`checkpoint_dir` 和 `batch_size > 1` 都要求单进程。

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
| `output_format` | `action-v1` / `thought-action-v1`，服务端按它选 prompt 和 max_tokens |
| `coordinate_space` | 固定 `normalized-1000` |
| `max_tokens` | 128 / 256 |
| `finetuning_method` | `lora` / `full`；决定服务端是否要先合并 |
| `train_merger_mlp` | 记录配方，便于审计 |
| `visual_views` | `full` / `full+board-crop` |
| `history_steps` | 服务端回放多少步历史；缺省表示这个 checkpoint 不看历史 |
| `history_outcomes` | 历史里是否带当前前台包名的注解；只在训练时见过才开 |

`history_outcomes` 是踩过坑的开关：12-01 给一个从没见过注解的 checkpoint 下发前台包名，模型学会把注解抄进回复（84 个 episode 里 22 个）。现在默认关闭，需要显式训练过才启用。

`metrics.json` 记录了 loss、样本数、更新次数、吞吐、峰值显存、预处理/训练耗时、base model、配方全部字段。launcher 注册模型时读它，控制台按它展示。

## 8. 训练后自动评测

控制面在 run 成功后按 `eval_set` 起评测，只评**训练后的模型**，不重复评 base（base 在同一题集上不变，重复评只会让 H800 占用翻倍）。需要 base 对照时手动发起，并和候选放进**同一个评测请求**。

AndroidWorld 的分数跨天不可复现：初始状态按「今天」生成，50 步长轨迹会把微小差异级联放大。12-03 实测同一个 v2 checkpoint 跨天两次只有 13/84 动作序列完全一致，总分从 17/84 掉到 12/84。所以：

- 比较模型 → 同一个评测请求，成对跑。
- 跨天的绝对分数 → 只作参考，不写进结论。

### AndroidWorld 上的已验证结果

当前最佳模型是 `sft-v15-cont-final`：以 v8 LoRA `run_sft_teacher-v8-thought_20261206-221018-final` 为底座，在 `teacher-v15-cont`（2500 行 = 新题 256 行 ×3 + v8 每题 20% episode 回放 1732 行）上续训，lr 2e-5、1 epoch，训练 run 为 `run_sft_teacher-v15-cont_20261214-164043`。与 v8 的两次同请求成对评测（97 题，每题参数 seed 1000000，基础设施 error 0）：

| 评测 | v8 pass@1 | v8 pass@k | v15 pass@1 | v15 pass@k |
|---|---:|---:|---:|---:|
| `eval_73da1d08`（2 trial） | 103/194 | 59/97 | **110/194** | **64/97** |
| `eval_3aae88ba`（4 trial） | 206/388 | 62/97 | **222/387** | **70/97** |
| `eval_2bc94d26`（95 题，4 trial） | 201/380 | 62/95 | **213/380** | **69/95** |

3 道目标题（FilesDeleteFile / ClockTimerEntry / SystemCopyToClipboard）两次合计 v8 1/18、v15 11/18；其余 94 题没有掉分。Firecracker 正式评测集现为 95 题（两道依赖相机的题在 Docker Emulator 上跑），`eval_2bc94d26` 是四节点代码一致后的 95 题基线，以后按它比较；前两次评测里 Browser 三题和 ClockStopWatchRunning 的分数受节点间代码不一致影响，不当作模型差异。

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

- **严格解析，不修复输出**。模型输出不合法就是 `invalid_output`，运行时不替它猜意图。代价是分数难看，收益是分数线可信、训练信号干净。
- **一行一个决策步，不是一条轨迹**。SFT 不需要 episode 结构，teacher forcing 天然对齐；代价是 loss 看不出多步一致性。
- **数据侧硬校验而不是文档约定**。评测 seed、thought 长度、mistake 目标这些如果只写在 README 里，一定会被绕过；写在 `load_dataset` 里绕过不了。
- **单进程多卡而不是数据并行**。省掉分布式通信和故障点，代价是吞吐上限；对 100 题规模的训练够用。
- **只用一次 pass 的 e2e 测试覆盖训练器**。训练本身不可复现地贵，所以逻辑（掩码、collate、权重、advantage）用 CPU 单测，真实 GPU 只做冒烟。
