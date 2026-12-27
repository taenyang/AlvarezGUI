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

- **平铺记忆**：`structured-v3` 接受 `"memory_update":{"progress":"Saved."}`，也接受原先的嵌套 `set`。只有执行前的增量被规范化；梯度、logprob、路由回放均基于原始回答，不追加重问。`rollout/flat_set_rate` 是计分轨迹中合法平铺写入步数占记忆协议模型生成步数的比例（含非法步），与按整条轨迹计的 `rollout/invalid_output_rate` 不同。升级时保持 Launcher、训练和采样代码一致，避免采样提示与回放摘要不匹配。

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

- **典型配置是两个 Pod**。常驻 SGLang 采样和常驻训练分别独占一个同卡数的 H800 Pool 槽，跨轮保留。只有一个空槽时优先采样；缺少匹配空槽的角色另建 Deployment。排队期间可转入新空槽，但不迁移已绑定节点的 Pod。结束或取消时释放两份租约。旧版池 worker 不支持 RL 租约，需等空闲更新后才能接单。
- **复用 Pod 不等于共享模型服务**。所有在线 RL 只使用当前 `run_id` 发布的采样端点；抢占后等待该端点恢复，不按版本回退到公共模型、评测或其他轮次的学生。普通采样的权重不支持常驻 SGLang 时可使用本 run 的逐轮服务；R³ 和 `rollout_trace_sidecar` 必须使用本 run 的 SGLang。
- **每轮固定一个采样版本。** 第 0 轮使用底座；当轮有更新时注册新版本供下一轮使用，整轮跳过则继续用上一个策略。
- **定期留档 + 最新一份。** 每次策略更新后，`online.json` 原子切换到新权重，下一轮采样服务确认切换后才清理旧版。`checkpoint_every=5` 时，第 18 轮更新后保留 `round-4`、`round-9`、`round-14` 和最新的 `round-17`；留空则只保留最新版。最新版本恰好是存档时不重复保存。被引用的版本由控制面保护，结束发布时再尝试清理。中断后从最近完成的轮次继续，不像 SFT 那样恢复轮内优化器进度。
- **采样和训练在 H800 上**，沙箱在 CPU 主机上，只传截图和动作。

## 2. 采样

### 题目怎么选

`training_agent.round_tasks`：把 `train_set` 的全部题用 `seed` 打乱，每轮取 `tasks_per_round` 道，**所有题都出现过一次之前不会重复**，几轮之后才重新开始新一轮置换。同一轮重新请求（launcher 重启）会拿到同一批题，因为顺序只由 `seed` 和轮次决定。

rollout 的 seed 是 `config.seed + 1000 * round`，每题 group 内每条 rollout 的 seed 再依次递增。temperature 默认 1.0：要组内有差异，采样必须随机。

### 从已完成的评测生成 flaky 训练池

```bash
PYTHONPATH=src .venv/bin/python scripts/build_flaky_pool.py "$EVAL_ID" "$BASE_VERSION" \
  --exclude-dataset /home/alvarez-datasets/teacher-clean-skills-v2 \
  --exclude-dataset /home/alvarez-datasets/teacher-clean-skills-memory-v3
```

脚本使用只读数据库连接，输出 JSON，不创建任务。来源须为已结束的全量正式评测，指定模型每题四次判分完整。按 RSI 口径取成功 1–3 次的操作题，跳过 no-op。每个 `--exclude-dataset` 从 `episodes.jsonl` 和可选的 `holdout.jsonl` 排除同题已用 seed。每题从合规训练 seed 中最多预览 64 个，按完整指令去重，默认最多保留 5 个（`--variants`）。固定指令的不同初始状态会被合并，实际初始化后题面还可能变化。

按 `runtime_backend` 选择 `pools.firecracker` 或 `pools.docker_emulator`，把其中的 `tasks` 和 `tasks_per_round` 合入在线请求的 `config`，去掉 `train_set`。输出仅是任务池片段，仍需设置与底座一致的 `output_format`、轮次、步数和优化参数。训练时继续使用原有组大小和调度规则。若只想覆盖一遍且不重复，可将 `tasks_per_round` 设为池大小的一个不超过 16 的约数，`rounds` 设为对应的商（最多 100）。

### 自适应组大小

在 Console「训练实验 → 新建训练实验 → 在线采集」中选择在线题目集，打开「自适应采样」，或在训练请求的 `config` 里设置 `"adaptive_group_size": true`。默认关闭，SFT 和离线数据集不可用。`group_size` 是初采上限。以 8 为例，未尝试或成功率在 (0, 80%] 的题采 8 条，尝试过但从未成功的题最多采 4 条，成功率超过 80% 的题采 2 条。不会改变每轮选题顺序，也不会把节省的预算重新分配。表单估算首轮初采量、后续初采范围和含补采上限，不含环境重试。

每轮只读本 run 上一轮的累计成功数和已判分次数。AndroidWorld 同题不同环境 seed 共享统计，其他任务按完整 `app_image` 统计。重试后只计最终结果，`error`、`canceled` 不计，`invalid_output` 和 `max_steps` 计失败。零方差组按本轮实际组大小补采。补采结束后原子保存 `round-N/sampling.json` 和校验文件 `sampling.sha256`，即使没有梯度也保留。

**恢复**：文件缺失、格式或校验异常（包括旧版无校验文件）时，Launcher 从最近可验证的历史开始，按轮读取控制面已完成的 rollout，重建缺口；若没有可用历史则从第 0 轮重建。控制面按 `(round, group_id, seed)` 只返回最后一次尝试，补采使用新 seed。仅重建当前轮之前的统计，不创建或重试任务；若题目、组、槽位或状态无法核对，停止本次推进并在下次调度时重试，不按空历史降级。此机制不恢复模型权重或沙箱。

**监控**：在线实验详情的「采样效率」按轮显示固定预算与实际耗费，固定组和自适应组使用同一口径。`sampling/slots` 含初采和补采，重试不增加槽位；`sampling/attempts` 另计环境重试。平均组大小为实际槽位数除以组数，节省率为 `1 − 实际槽位数 / (组数 × group_size)`，可能为负，不等于 GPU 时间节省率。有效组指有至少两种判分的组（负分按 0 计），分母含全环境失败组。入训步数是筛选后实际生成的训练行数；入训步占比以各槽位最终尝试的模型步数为分母，无模型步时不报比例；「入训步 / 尝试」以包含重试的尝试总数为分母。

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

### 采样与训练一致性诊断

H800 启动器把当轮采样服务的 `rollout_backend` 写入训练 `spec.json`。对于 SGLang 0.5.23 默认采样路径下的 Qwen3.6 MoE（`qwen3_5_moe`），在线策略训练在当前 CUDA 设备上做图像缩放和归一化。先在 CPU 缩放再搬到 GPU 并不等价，差异在 BF16 下仍可能保留。old 和 current 共用同一预处理路径，不依赖温度或 trace；启用 `cache_preprocessed` 时，处理后的张量仍缓存在 CPU。如果处理器忽略 CUDA 请求，训练器报错而非静默使用 CPU。SFT、离线训练、HF 采样、旧 spec 缺少后端信息或其他模型架构保持原有行为。

温度为 1 的在线 SGLang rollout 记录用户提示词和 RGB 像素的联合摘要、输出 token ID 和逐 token logprob。评测不采集。训练器补算 old logprob 时将 `rollout_parity` 写到日志，结果进入本轮 `metrics.json`。H800 launcher 在读到该事件后将有效的 `parity_k3` 按轮次写入 `rollout/k3`，可在 Console「训练实验 → 实验详情 → 指标监控」查看。横轴从 round 0 开始，按轮更新，不按梯度步更新；没有匹配 token 或指标非有限时不补零。诊断不设训练门槛，PPO 继续使用训练器补算的概率。

- 在线 Qwen3.6 MoE 使用 SGLang 采样时，同一回答可能有多种 BPE 分词。若输入摘要一致、采样与模板均有 EOS、两种分词严格解码为同一原文且模板尾部仅余空白，训练器会用实际采样 ID 恢复回答正文，同步调整注意力和多模态掩码，保留 prompt、EOS 和模板后缀。基线与 R³ 的 old/current 共用此规则；`parity_restored_rows` 统计恢复行数。不同回答、截断或含异常特殊符号的序列不会据此替换。
- 范围限于进入训练的行。`parity_missing_rows` 包括旧服务、不支持追踪的后端、缺失或无效记录以及未补算的行。非法输出可能没有追踪记录。
- `parity_input_mismatches` 表示提示词或截图不同，未覆盖聊天模板和视觉处理器的内部张量。`parity_token_mismatches` 表示输出 ID 与训练标签不匹配，允许模板追加特殊符号和空白。
- 只有 `parity_matched_rows` 中的 `parity_tokens` 参与统计。令 d 为训练器减采样端的 token logprob，`parity_p99_abs`、`parity_max_abs` 分别为绝对偏差的 P99 和最大值。`parity_k3` 为 `mean(expm1(d) - d)`，指数可能溢出时省略。受 top-k/top-p 采样影响，该值仅用于诊断，不能当作全词表 KL 的无偏估计。

### 可选：完整 MoE 路由回放（R³）

通过训练请求 `config.route_replay=true` 启用，默认关闭。当前只支持在线策略训练、`temperature=1`、`batch_size=1`、单进程 CUDA（可跨卡）、`qwen3_5_moe` 40 层 × 256 专家 × top-8。可使用梯度累积。采样必须由该 run 专属的 SGLang 0.5.23 服务完成，不复用已上线的共享服务，不回退到 HF。启用前需同步更新控制面、consumer 和 H800 launcher，使用新 run 的代码快照。

- 若部分 consumer 仍不支持 trace，可在两组在线训练中同时显式设 `config.rollout_trace_sidecar=true`（默认关闭）。专属服务在动作解析前将 trace 原子保存至 `<run>/traces`，用策略版本、episode-step 请求 ID 和原始回答的联合摘要索引；launcher 写训练行时找回，缺失即停止。此设置不自动打开专家采集，也不影响评测。要求旧 consumer 仍使用 `episode_id-step_id` 请求 ID。这样可在无法重启 consumer 的情况下更新提交 API 和 launcher 并运行对照。
- SGLang 启动参数 `--enable-return-routed-experts`，仅在线 trace 请求返回专家。检查 int32 长度、范围以及每组选中 ID 的唯一性后，原子写入 `<run>/routes/<route_key>`，按位置、层、top-k 顺序存裸 uint8，每个位置 320 字节。每条 trace 只增加 64 位十六进制索引，路由文件与整个 run 一起保留，不随服务重启或切换轮次删除。
- 设 prompt 长 P、实际采样 N 个 token，回放 `[0,P+N-1)`；首个预测使用位置 P−1。最后的采样 token 和模板追加后缀不回放。校验图像与提示词摘要、完整 prompt ID、输出 ID 和文件内容；训练行缺失或不匹配时失败，不静默混用自由路由。非法动作若有原文和 trace，仍走原有惩罚链路。
- old 无梯度复算、current 前向及梯度检查点反向重算均固定专家 ID，使用各自的当前 router logits 按 HF 的 FP32 softmax 取值并重新归一化。未引入独立参考模型或更换 PPO 分母。`metrics.json` 增加 `route_replay` 与 `route_replay_rows`。比较 `parity_k3` 时区分采样端与 HF 的偏差和 `train/clipped`（current 相对 HF old 的越界率），二者不是同一个量。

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
- **常驻 Pod 的普通故障不设重启次数上限。** livenessProbe 重启卡死的容器；普通 `FAILED` 由 launcher 重建 Pod 后重试当前轮。例外是确定性的路由校验失败：训练器写入 `REPLAY_ERROR` 后 launcher 终止该 run，避免在相同数据上无限重试。其他确定性的配置或代码错误仍需人工取消。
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

### Joint v1 配对复算

**结论（2026-12-22）：完整 R³ 降低了同一批已采样 token 的复算偏差；尚未验证 GRPO + R³ 能否提高任务成功率。** 使用 Joint v1 merged、SGLang 0.5.23 TP2 采样、HF BF16 复算。每条样本的两次复算使用相同的权重、图像、prompt 和实际生成 ID，唯一差别是 HF 自主选择专家还是回放 SGLang 的专家 ID。按生成 token 汇总 k3，降幅为 `1 − 回放 k3 / 自由路由 k3`。

| 数据来源 | 样本行 | 生成 token | 自由路由 k3 | 完整 R³ k3 | 降幅 |
|---|---:|---:|---:|---:|---:|
| 受控探针，T=1、top-k 20、top-p 0.95 | 24 | 933 | 0.006158 | 0.001232 | 80.0% |
| 受控探针，T=1、无截断 | 24 | 989 | 0.005315 | 0.001662 | 68.7% |
| 受控探针，T=0.5、top-k 20、top-p 0.95 | 24 | 922 | 0.008090 | 0.002669 | 67.0% |
| 在线 GRPO 首轮轨迹，T=1，已完成部分 | 512 | 20,050 | 0.005614 | 0.001231 | 78.08% |

前三行复用同一组 24 个 prompt；T=0.5 由探针直接读取响应，不代表线上已支持该温度的回放。末行来自 7 个任务组的轨迹步骤，不是 512 道独立任务。原计划复算 1,377 行，抢占前完成 512 行，随后因资源不足停止。该子集上，`exp(HF logprob − SGLang logprob)` 超出 `[0.8, 1.2]` 的 token 从 987 个降到 268 个。这不是 `train/clipped`，也不是一次训练更新后的结果。

首轮还发现同一原文可能对应不同分词。修复后，离线核验两组共 2,300 行，仅 3 行需恢复原始采样 ID；1,377 份路由均通过长度和内容校验。修复版训练与自动评测已取消，不会自动恢复。后续若只验证训练是否提分，可从 Joint v1 新建一组 GRPO + R³，与同一 SFT 底座在同一请求中评测。要把提升单独归因于 R³，还需同配置、关闭回放的 GRPO 对照。

### 历史任务成功率对照

以下是旧题集、固定步数下的历史对照，不能代替当前 `android_world-eval` 的同日成对评测。新请求使用同一题面参数重跑，见 [评测口径](../README.md#评测口径)。

12-09 题目集扩到 100 题时的同请求对照 `eval_ff2711fbe7cc4e50b205b30fc692225b` 覆盖 100 题 × 请求重跑编号 1000000/1000001、temperature 0、50 步，共 400 trial，基础设施 error 为 0：

| 模型 | pass@1 | pass@2 | 剩余基础设施 error |
|---|---:|---:|---:|
| **`run_sft_teacher-v8-thought_20261206-221018-final-merged-s5g`** | **99/200（49.5%）** | **62/100（62.0%）** | 0 |
| `rl-hard-v8-dapo-v2-r2` | 105/200（52.5%） | 58/100（58.0%） | 0 |

200 个逐题逐 seed 配对中，SFT 独有成功 14、DAPO 独有成功 20，McNemar p=0.392，**没有可靠成功率收益**。新增 16 题上两者分别为 5/32、6/32，均只有 4/16 题在两次 trial 中至少成功一次；Browser 3、System TurnOff 2、Recipe 约束题两模型均未成功，说明接入通过不代表策略已经掌握这些题型。历史 84 题结果和未训练的 **Qwen3.6-35B-A3B base 7/84 基线**只作参照，不与本批直接计算提升幅度。

参考论文：[DeepSeekMath（GRPO）](https://arxiv.org/abs/2402.03300)、[DAPO](https://arxiv.org/abs/2503.14476)、[Dr. GRPO](https://arxiv.org/abs/2503.20783)、[GiGPO](https://arxiv.org/abs/2505.10978)。
