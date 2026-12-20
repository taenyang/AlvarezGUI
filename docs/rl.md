# 在线强化学习（RL）设计

在线 RL 用本轮策略在 [沙箱](sandbox.md) 中采样，以环境的终局得分和可选的局部惩罚计算每一步的优势与权重，再用 token 级 PPO-clip 更新。它不需要教师示范。已有教师训练行请使用 [SFT](sft.md)；要针对反复失败的题补录，请使用 [RSI](rsi.md)。

## 创建一次在线实验

`POST /api/v1/training/runs` 的示例请求体如下。先把 `base_model` 替换成已注册的完整版本，按 [API 示例](../README.md#api-示例) 提供认证和唯一幂等键。提交会真实分配训练和推理资源。下面只跑一轮验证链路；全轮无有效梯度时会失败，不要用其结论判断模型能力。

```json
{
  "algorithm": "dr_grpo",
  "base_model": "baseline",
  "environment_version": "android-firecracker-v1",
  "reward_version": "android-world-v1",
  "runtime_backend": "firecracker",
  "config": {
    "train_set": "android_world-train", "tasks_per_round": 2,
    "rounds": 1, "group_size": 4, "max_steps": 50,
    "seed": 42, "temperature": 1.0, "output_format": "thought-action-v1",
    "finetuning_method": "lora", "learning_rate": 0.000001,
    "gradient_accumulation": 8, "max_grad_norm": 1.0, "eval_trials": 0
  }
}
```

- **在线入口**：非 `sft` 且不传 `dataset_version` 才走 `h800_launcher.is_online`。用 `config.train_set` 或显式 `config.tasks`；传数据集走离线数据路径，不会自动追加在线采样。在线算法禁止 SFT 的 `config.recipe`、`sft_plan`、merger 训练和显式 `shuffle=true`。
- **后端是 run 级的**：`android_world-train`（95 题）配 `firecracker`，`android_world-docker-emulator-train`（14 题）配 `docker_emulator`。两个训练池都以题面 seed 0 登记；不要把 116 题混合评测集当成训练池。自动评测另用 `eval_set` / `eval_tasks`，不沿用 rollout 后端。
- **训练后成对评测**：上例 `eval_trials=0` 关闭评测。要与训练前的底座同场比较，在 `config` 中指定评测集和正数 `eval_trials`，将 `eval_baseline` 设为底座的完整模型版本。`eval_seed` 留空沿用训练 `seed`；设为 `0` 可从 trial 0 开始，不影响 rollout 采样。在线 RL 选固定预算时沿用 `max_steps`，正式 AndroidWorld 对比选 `eval_step_budget="official"`。
- **预算**：`tasks_per_round` 为 1–16，池超过 16 题必填；`group_size` 为 2–16，`rounds` 为 1–100，`max_steps` 为 1–50。API 默认分别为全池、4、1、3，与控制台预填值可能不同。上例初始 8 个 episode，最多 400 个动作步，未计重试和补采。每轮最多再追加 `mixed_group_resamples` 倍的整组采样，默认 0。
- **对齐**：`output_format` 应与起始策略匹配。重建训练行时优先取采样 checkpoint 的 `policy_config.json`，按 `history_steps` 和 `history_outcomes` 重建该时刻真实可见的历史；没有下一步证据的最近动作不提前加前台包名。使用 `thought-memory-action-v2` 时，每个 episode 首步从 `{}` 开始，此后读取上一步的 `model_output.memory_after`。即使某一步因优势为零未参与损失计算，仍要保留它对后续历史和记忆的影响。RL 不用提示重问，以免训练输入与实际采样不一致。

## 1. 一轮训练长什么样

```mermaid
sequenceDiagram
    participant L as launcher（控制面主机）
    participant CP as 控制面
    participant R as 常驻 rollout 服务<br/>（sglang，N 卡）
    participant W as 沙箱 worker<br/>（单一后端）
    participant T as 常驻训练 worker<br/>（N 卡）
    L->>CP: 取本轮题目（seed 决定的切片）
    L->>R: 确认服务已切到本轮策略
    L->>CP: 排 rollout 组（同题面，组内采样 seed 递增）
    CP->>W: 派发 episode
    loop 每一步
        W->>R: 截图 + 指令 + history + memory（仅记忆版）
        R-->>W: 原始输出、动作、延迟与可用的熵
    end
    W->>CP: 落盘终局得分与 outcome
    L->>CP: 收本轮所有 rollout
    L->>L: 算 advantage / loss_weight，构建训练行，下载截图
    L->>T: 提交 train.jsonl（含 advantage、loss_weight）
    T->>T: 补算 old token logprob，更新并保存策略
    T-->>L: metrics + 新 checkpoint
    L->>L: 注册 r<N> 版本，合并权重，写 next.json
    R->>R: 热更新到新权重，发布 current.json
```

关键点：

- **典型配置是两个 Pod**，分别用于采样和训练，各自按权重大小申请卡数。已上线版本可复用其常驻服务；不满足 SGLang 服务条件的权重会走独立的逐轮服务。
- **每轮固定一个采样版本。** 第 0 轮使用底座；当轮有更新时注册新版本供下一轮使用，整轮跳过则继续用上一个策略。
- **采样和训练在 H800 上**，沙箱在 CPU 主机上，只传截图和动作。

## 2. 采样

### 题目怎么选

`training_agent.round_tasks`：把 `train_set` 的全部题用 `seed` 打乱，每轮取 `tasks_per_round` 道，**所有题都出现过一次之前不会重复**，几轮之后才重新开始新一轮置换。同一轮重新请求（launcher 重启）会拿到同一批题，因为顺序只由 `seed` 和轮次决定。

rollout 的 seed 是 `config.seed + 1000 * round`，每题 group 内每条 rollout 的 seed 再依次递增。temperature 默认 1.0：要组内有差异，采样必须随机。

### 一条 rollout 的生命周期

| 阶段 | 记录 |
|---|---|
| 沙箱创建 | backend、sandbox_id |
| 每步 | 截图 URI、prompt 历史、模型原始输出、解析后的动作、采样熵、延迟 |
| 判定 | 任务自带 `is_successful`（Firecracker 调本机上游 evaluator，设备题经官方 Emulator 任务服务取分；fixture 用前台包或页面文字） |
| 结果 | `success` / `unsuccessful` / `max_steps` / `invalid_output` / `error` |

`error` 是运行时错误（沙箱、ADB、截图上传），**与策略无关**，所以用同一个 seed 重跑，最多 6 次总尝试。自动重试按 30 秒、1、2、4、5 分钟指数退避（±20% jitter），每次补跑请求最多放行 5 个；最近 2 分钟有 20 个以上基础设施 error 时全局熔断，暂停新重试，避免相关故障期间集体耗尽次数。退避或熔断的 slot 会让本轮继续等待，不会被误当成次数耗尽；6 次都失败才从训练里排除，并且只排除这一条，不污染组内基线。没有额外增加轮次级硬截止时间。

`invalid_output` 是指模型输出了不合 schema 的 JSON，或动作字段非法。它是策略的错，所以：

- 若服务返回了原始文本、该组未被过滤且该步有非零 advantage，就以原始文本构造策略训练行，不能作为 SFT 正例；
- 整条 rollout 的 reward 设成 `invalid_output_reward`（默认 −0.2），比「没完成」（0）更差，比「成功」（1）差得多。

这个 −0.2 是硬编码在 `training_agent.INVALID_OUTPUT_REWARD` 的默认值，可以通过训练配置改。它只影响训练，评测里的成功率和 reward 不变。

组内是否混合、是否补采用 `max(0, reward)` 判断；`reward_total <= 0` 的最终 advantage 不允许为正。否则全无成功组里普通失败的 0 分会因非法输出的 −0.2 而得到正 advantage，强化提前错误终止。部分复合任务的分数大于 0 时不受此限制。

### reward 的形态

AndroidWorld 多数题只有 `0.0` / `1.0`，但任务判分器返回浮点数，复合任务可能有部分分。平台沿用 `total`，只有满分才算成功。**终局 reward 全相同时，组内中心化的 episode advantage 为 0**；若没有额外步级信号，训练行会被跳过。困难任务尤其容易出现整组 8 个 0，有效梯度稀疏。

`mixed_group_resamples`（默认 0，最多 3）给零终局 reward 方差组追加一整组新 seed；原轨迹不丢弃、仍进入基线，避免只保留好结果。运行时错误尚未排除的组不补采。`RolloutRequest.slot_offset` 让补采 slot 同时使用新采样 seed 和新幂等键，launcher 重启不会重复创建。这是有限预算的整组补采，不是 DAPO 原文的持续补到满 batch。

`stuck_penalty`（默认 0）是独立于终局 reward 的局部 shaping：连续 3 个模型步动作相同（忽略 thought）且 UI 文本或 screen hash 未变，从第三步起加负 advantage。成功轨迹不罚，终局 reward 与成功率不变；对尚未被过滤且其他优势为零的全失败组，只训练有证据的卡住步，不虚构任务进度 reward。rollout 另记录 `adjacent_repeat_rate` 和 `stuck_episode_rate`，用于观察行为变化，不能代替独立成对评测。

## 3. advantage 与 loss

算法参数由 [TrainingConfig](../src/alvarezgui/registry.py) 校验，[training_agent.py](../src/alvarezgui/training_agent.py) 组合预设、过滤轨迹并计算权重，[policy_training.py](../src/alvarezgui/policy_training.py) 执行反向传播。以下公式描述默认终局分配，局部信用分配的差异见后文。

### 公式对比

记组内第 i 条 rollout 的最终 reward 为 R_i（进入训练基线的值，可能已作惩罚处理），步数为 |o_i|，G 为本批过滤后仍有可训练步的轨迹数；均值与标准差单独按题组计算。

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

下面列出算法预设与可覆盖字段。可空字段省略或传 `null` 取预设；`overlong_penalty`、`invalid_output_reward` 等数值字段不接受 `null`。控制台训练表单在「高级：算法组件」里，默认折叠、全部留空。

| 字段 | 取值 | GRPO | DAPO | Dr. GRPO | GiGPO |
|---|---|---|---|---|---|
| `advantage_std`：优势除以组内 std | `true` / `false` | 是 | 是 | 否 | 否 |
| `drop_zero_variance_groups`：舍弃 reward 全相同的组 | `true` / `false` | 否 | 是 | 否 | 否 |
| `clip_epsilon_high`：clip 上界 1 + 这个值 | (0,1] | 同 `clip_epsilon` | 0.28 | 同 `clip_epsilon` | 同 `clip_epsilon` |
| `overlong`：到 `max_steps` 的 rollout | `fail` / `mask` / `penalty` | 当作失败 | 屏蔽 | 当作失败 | 当作失败 |
| `overlong_penalty`：`penalty` 时的 reward | −1–0，默认 −0.1 | – | – | – | – |
| `loss_normalization`：每步权重的分母 | `per_rollout` / `batch_steps` / `constant` | 每条轨迹步数 \|o_i\| | 整批总步数 Σ\|o_i\| | 常数 | 整批总步数 |
| `loss_normalization_constant`：`constant` 的分母 | 1–1000，默认 `max_steps` | – | – | `max_steps` | – |
| `step_advantage_omega`：步级优势权重 ω | 0–10，0 关闭 | 0 | 0 | 0 | 1 |
| `step_advantage_gamma`：步级折扣 γ | (0,1]，默认 0.95 | – | – | – | 0.95 |
| `invalid_output_reward`：无效输出轨迹的 reward | −1–0，默认 −0.2 | −0.2 | −0.2 | −0.2 | −0.2 |

执行顺序很重要：先过滤基础设施结果，必要时以 `overlong_penalty` 替换步满得分；非局部模式下若要求丢弃零方差组，用 `max(0, reward)` 判断组内差异，再计算基线；最后 `mask` 去掉步满轨迹的训练步。因此 DAPO 预设下已被整组过滤的全失败组不会因单独开启 `stuck_penalty` 而复活。对未过滤组，标准差用总体标准差，零时除数取 1。若只想更换长度归一化，可显式覆盖 `loss_normalization`，不必改变其余组件。

### advantage

`training_agent.step_advantages(rollouts, algorithm, max_steps, config)` 返回 `(episode_id, step_id) -> (advantage, loss_weight)`。相对权重先按上表计算。`rows()` 只为非零优势且有原始文本的步骤下载截图并创建训练行。过滤前的 episode 统计、最终行数与有效优化器更新次数是三个不同的量。

GiGPO 的步级 advantage 需要同一组内「动作前页面状态相同」的步骤做比较。anchor 是动作前页面的无障碍控件文本，不是截图哈希——状态栏时钟每步都在变，同一页面的截图哈希必然不同。AndroidWorld 里同一 App 的列表页、详情页会反复出现，可以据此比较不同轨迹在同一页面上的动作。

`credit_assignment="local"` 使用局部信用分配：正得分轨迹中已确认的重复步不训练；非正得分轨迹的普通前缀置零，只训练非法输出、错误 `terminate` 和已确认卡住步。`overlong="mask"` 时，max_steps 轨迹只保留卡住步。局部负步骤不会因全失败组的零方差过滤而被丢弃。默认 `null` 保持原来的终局 advantage 分配。

只出现一次或没有非空 `ui_text` 的状态没有可比对象，A_S 为 0。注意这与 `stuck_steps` 的 screen hash 回退不同。

### loss

```python
# 对 completion 的每个 token 分别做 PPO-clip，再在 response 内取平均。
ratio_t = exp(current_token_logprob_t - old_token_logprob_t)
per_sample = -loss_weight * mean_t(
    min(ratio_t * A, clamp(ratio_t, 1 - eps, 1 + eps_high) * A)
)
loss = per_sample.mean()
```

不能用 `exp(sum(current_logprob - old_logprob))` 代替：那条序列级 ratio 会把几十 token 的偏差连乘，且梯度随 response 长度放大。`run_grpo_android-world-train_20261207-205033` 因此在 lr 1e-6、梯度裁剪 1.0 下仍两次更新后 NaN。监控里的 `train/ratio` 是 response 内 token ratio 的算术平均，`train/clipped` 是 response 内被 clip 的 token 比例。

top-k/top-p 只用于 rollout 探索；PPO ratio 的 old/current 都走未截断的 raw log-softmax，因此同一策略初始 ratio 仍为 1。不要把 top-k/top-p 的硬掩码和重归一化放进训练 logprob：被截掉的 token 会落在约 −103 的 logprob floor，参数稍变后新旧差可超过 89，`exp` 在 fp32 溢出并产生 NaN 梯度。早期把「采样截断复刻进训练」当作训推对齐是错误归因；未截断的旧 run 首个窗口 ratio 本来就已经是 1，后续漂移来自上面的序列级 ratio。

几个实现细节值得单独说：

- **old token logprob 来自采样策略**，不是本轮训练后的模型。每轮开始时如果行里没有 `old_token_logprobs`，就在加载的基座（也就是本轮采样用的那个 checkpoint）上做一次无梯度前向补上，保留每个 completion token 的值，并存其和为 `old_logprob` 供兼容检查。**逐行算，不批处理**：批处理时 batch 内的 padding 和归约顺序可能改变 logprob，使策略尚未更新时的 ratio 偏离 1。
- **logprob 按采样 temperature 缩放**：`logits / T` 再做 log_softmax，这样 ratio 比较的是采样分布。T=0（贪心）时除以 1。
- **只对 completion 位置做 fp32 log_softmax**。整条 prompt（约 1300 token × 24.8 万词表）的 fp32 log_softmax 每行约 1.3 GB，autograd 还要留着，batch 4 直接爆 80 GB。
- **没有 entropy 项**。熵只作为监控指标记录（`train/entropy`、`rollout/entropy`），不参与目标函数。熵塌缩会先表现为组内 reward 全相同，所以这个指标是预警而不是正则。
- **权重缩放**。一轮里所有样本的 `loss_weight` 先缩放到均值 1，再乘到 loss 上。这样各步的相对权重不变，而不同算法的更新幅度在同一个学习率下可比。
- **梯度累积的尾批**。loss 是样本均值，Accelerate 会除以累积次数；因此每个窗口按**实际样本数**重新缩放，短批和最后一个窗口都不会被放大或缩小。

`_validate_grpo_rows` 在训练前检查：每组必须有 `group_size` 条 rollout（除非行上已经带了 episode 级 advantage）；不补算时，policy 行必须有 `old_token_logprobs`。

## 4. 常驻 Pod 状态机

H800 是 best-effort 资源，在线 RL 的每轮开销主要来自「起 Pod、加载权重、销毁」，所以优先复用跨轮存活的训练和推理服务，run 结束后回收该 run 的专属资源。第 0 轮起采样服务时就同时拉起训练 worker，让它加载基座与采样重叠；它在 round-0 的 `spec.json` 出现前一直空闲轮询，此后每轮只增量加载 LoRA。

| Pod | 生命周期 | 每轮做什么 |
|---|---|---|
| 训练 worker | 整个 run | 加载本轮 adapter（LoRA，很小），训练，保存，必要时为下一轮合并 |
| rollout 服务（sglang） | 整个 run | 用 `/update_weights_from_disk` 热更新到本轮权重 |

典型 LoRA 运行的状态保存在 CFS 的 `alvarez-runs/<run_id>/online.json` 里，launcher 每个 tick（15 秒）推进一步：

```mermaid
stateDiagram-v2
    [*] --> WaitService: 本轮没开始
    WaitService --> Requested: 服务切到本轮策略
    Requested --> Waiting: 已排 rollout
    Waiting --> Building: 所有 rollout 结束
    Building --> Waiting: 零方差组补采
    Building --> Next: 整轮没有可训练行，策略不变
    Building --> Training: 已写 train.jsonl
    Training --> Next: 训练完成，注册 r<N>
    Next --> WaitService: 下一轮
    Next --> [*]: 轮数用完
```

几个不显眼但重要的设计：

- **权重热更新通过文件交接。** launcher 写 `next.json`，adapter 进程轮询它，调 sglang 的 `/update_weights_from_disk`，成功后原子写 `current.json`；期间 `swap()` 把 `swapping` 置真，推理接口返回 503，consumer 重试。**只有 `current.json` 等于本轮想要的版本、且健康检查通过，launcher 才把 endpoint 发布给控制面**——绝不能让 rollout 用上一轮的权重采样，否则 old_logprob 和实际策略对不上。
- **swap 失败就停 Pod，不回退。** 服务上一轮的权重比没有服务更危险：训练会静默地用错策略算 ratio。
- **合并副本有账本。** 需要用新权重继续采样时把 LoRA 合并成完整权重（sglang 不能直接服务 adapter），路径记在 `merged-copies.json`；只有当前在用的那份保留，其余删除，避免 CFS 无限增长。
- **常驻 Pod 不设重启次数上限。** livenessProbe 原地重启卡死的容器；进程写出 `FAILED` 时，launcher 先撤回 endpoint，再删除 Pod 让 Deployment 重建，并清除失败标记后重试当前轮。日志持续追加到 CFS；如果故障是确定性的配置或代码错误，需要人工取消 run，不能靠重启次数兜底。
- **所有轮都没有策略更新会失败而不是静默成功。** 如果 `policy_version` 仍是基座，run 标成失败，理由是「没有一轮产生策略更新」，不会给一个和基座完全一样的「训练成功」模型。零方差组经补采形成混合 reward，或通过 stuck shaping 产生非零步级 advantage，都可以形成有效更新。

## 5. 失败模式与排查

| 现象 | 原因 | 处理 |
|---|---|---|
| 大部分轮 `skipped_rounds` | 组内得分全同且没有有效步级信号 | 根据全对或全错调整题目难度、加大 `group_size`、设置 `mixed_group_resamples`，或降低对 RL 的期望 |
| `rollout/invalid_output_rate` 高 | 模型没学会动作 schema | 先做 SFT；`invalid_output_reward` 调得更负；检查服务端签发动作的解析是否和训练一致 |
| `rollout/entropy` 单调下降 | 熵塌缩前兆 | 提高 temperature、DAPO 的 clip-higher、减少轮数 |
| 每轮固定开销大 | 每轮重建 Pod | 确认走的是常驻 worker（`online.json` 里 `resident: true`） |
| ratio 长期偏离 1 | 权重没切到本轮、或 logprob 批处理 | 查 `current.json` 和 `serve/FAILED`；logprob 必须逐行算 |
| run 卡住不动 | Pod 被抢占或拉镜像 | 看 launcher 日志里的 `recreated missing deployment`、`restartCount` |

## 6. 现在还缺什么

解释实验结果时需要考虑这些限制：

1. **没有通用的中间进度奖励。** 终局可保留任务自身的部分分，但多数困难题的全零组仍需额外采样或局部信号。
2. **没有完整的 DAPO 动态采样。** `mixed_group_resamples` 只做有限次整组补采，不保证补到满 batch，也不保证最终形成混合 reward。
3. **没有 KL 项。** 四种算法都没有 β。对长步数任务，策略漂移只能靠 clip 和早停控制。
4. **常驻 Pod 的抢占恢复缺少真实故障演练。** 集群上被挪节点、重新拉镜像（约 5.5 分钟）的路径由 livenessProbe、Pod 重建和 `ensure_worker` 兜底；进程失败后无限重试有单测覆盖，但还没有主动杀 Pod 的集群演练。

在 v8 SFT 基座上，GRPO（11 轮）、DAPO 和 `credit_assignment="local"` 的 DAPO 都已跑通：ratio 稳定在 1 附近、能产生非零更新，但同请求成对评测都没有可靠的成功率提升（`eval_e2bcdfbc…`：local-credit 104/200，SFT 101/200，p=0.711）。

## 7. 设计取舍

- **在线采样而不是离线复用。** 代价是每轮要实际运行抽中题数 × group_size 个 episode，另计补采和重试；收益是 old_logprob 和策略严格一致，ratio 可信。
- **保留任务原始终局分数，局部 shaping 与任务评分分离。** 不用人为的 progress 或子目标分数替代 AndroidWorld evaluator；只对已确认的无进展重复步添加负 advantage，成功轨迹不罚。reward、成功率与行为指标分别记录，避免把 shaping 后的数值当成任务完成度。
- **两 Pod 常驻而不是每轮重建。** 历史对照中，每轮固定开销从约 11.8 分钟降到 1–2 分钟，代价是空闲时也占卡。
- **文件交接而不是 RPC。** launcher 在控制面主机、sglang 在 Pod 里，跨集群没有可靠的反向通道；`next.json` / `current.json` 走 CFS，天然可重放、可审计。
- **服务失败就停，不降级。** 用错权重采样出的数据比没有数据更糟。

## 8. 历史实验与复核

以下是旧题集、固定步数下的历史对照，不能代替当前 `android_world-eval` 的同日成对评测。新请求使用同一题面参数重跑，见 [评测口径](../README.md#评测口径)。

12-09 题目集扩到 100 题时的同请求对照 `eval_ff2711fbe7cc4e50b205b30fc692225b` 覆盖 100 题 × 请求重跑编号 1000000/1000001、temperature 0、50 步，共 400 trial，基础设施 error 为 0：

| 模型 | pass@1 | pass@2 | 剩余基础设施 error |
|---|---:|---:|---:|
| **`run_sft_teacher-v8-thought_20261206-221018-final-merged-s5g`** | **99/200（49.5%）** | **62/100（62.0%）** | 0 |
| `rl-hard-v8-dapo-v2-r2` | 105/200（52.5%） | 58/100（58.0%） | 0 |

200 个逐题逐 seed 配对中，SFT 独有成功 14、DAPO 独有成功 20，McNemar p=0.392，**没有可靠成功率收益**。新增 16 题上两者分别为 5/32、6/32，均只有 4/16 题在两次 trial 中至少成功一次；Browser 3、System TurnOff 2、Recipe 约束题两模型均未成功，说明接入通过不代表策略已经掌握这些题型。历史 84 题结果和未训练的 **Qwen3.6-35B-A3B base 7/84 基线**只作参照，不与本批直接计算提升幅度。

参考论文：[DeepSeekMath（GRPO）](https://arxiv.org/abs/2402.03300)、[DAPO](https://arxiv.org/abs/2503.14476)、[Dr. GRPO](https://arxiv.org/abs/2503.20783)、[GiGPO](https://arxiv.org/abs/2505.10978)。
