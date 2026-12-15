# 在线强化学习（RL）设计

本文说明平台的在线 RL 怎么跑：一轮 rollout 怎么采样、reward 从哪来、advantage 和 loss 权重怎么算、常驻 Pod 的状态机、失败与恢复，以及**现在还缺什么**。算法本身的公式对比在 README 的[策略优化算法](../README.md#策略优化算法)，本文只写工程实现和取舍。

一句话概括：**模型在当前策略上直接操作真机，任务自带的 `is_successful` 给 0/1 分，按 GRPO 家族算法把分数变成每一步的梯度。**

## 1. 一轮训练长什么样

```mermaid
sequenceDiagram
    participant L as launcher（控制面主机）
    participant CP as 控制面
    participant R as 常驻 rollout 服务<br/>（sglang，N 卡）
    participant W as 沙箱 worker<br/>（Firecracker）
    participant T as 常驻训练 worker<br/>（N 卡）
    L->>CP: 取本轮题目（seed 决定的切片）
    L->>R: 确认服务已切到本轮策略
    L->>CP: 排 rollout 组（每题 group_size 条，同 seed）
    CP->>W: 派发 episode
    loop 每一步
        W->>R: 截图 + 指令 + history
        R-->>W: 一个 JSON 动作 + 采样 logprob + 熵
    end
    W->>CP: 落盘 reward（is_successful 0/1）
    L->>CP: 收本轮所有 rollout
    L->>L: 算 advantage / loss_weight，构建训练行，下载截图
    L->>T: 提交 train.jsonl（含 advantage、loss_weight、old_logprob）
    T->>T: PPO-clip 更新，保存 adapter
    T-->>L: metrics + 新 checkpoint
    L->>L: 注册 r<N> 版本，合并权重，写 next.json
    R->>R: 热更新到新权重，发布 current.json
```

关键点：

- **rollout 和训练是两个 Pod。** rollout 服务用 sglang 连续批处理，训练 worker 常驻但只在拿到数据时干活。两者都按基座权重大小申请卡数。
- **每轮一个策略版本。** 第 N 轮用第 N 轮的策略采样，训练出来的 adapter 注册成 `run_...-r<N>`，下一轮 rollout 就用它。
- **采样和训练在同一台集群的 H800 上**，沙箱在 CPU 主机上，只传截图和动作。

## 2. 采样

### 题目怎么选

`training_agent.round_tasks`：把 `train_set` 的全部题用 `seed` 打乱，每轮取 `tasks_per_round` 道，**所有题都出现过一次之前不会重复**，几轮之后才重新开始新一轮置换。同一轮重新请求（launcher 重启）会拿到同一批题，因为顺序只由 `seed` 和轮次决定。

rollout 的 seed 是 `config.seed + 1000 * round`，每题 group 内每条 rollout 的 seed 再依次递增。temperature 默认 1.0：要组内有差异，采样必须随机。

### 一条 rollout 的生命周期

| 阶段 | 记录 |
|---|---|
| 沙箱创建 | backend、sandbox_id |
| 每步 | 截图 URI、prompt 历史、模型原始输出、解析后的动作、采样熵、延迟 |
| 判定 | 任务自带 `is_successful`（AndroidWorld 直接调上游 evaluator；fixture 用前台包或页面文字） |
| 结果 | `success` / `unsuccessful` / `max_steps` / `invalid_output` / `error` |

`error` 是运行时错误（沙箱、ADB、截图上传），**与策略无关**，所以用同一个 seed 重跑，最多 6 次总尝试。自动重试按 30 秒、1、2、4、5 分钟指数退避（±20% jitter），每 15 秒最多放行 5 个；最近 2 分钟有 20 个以上基础设施 error 时全局熔断，暂停新重试，避免相关故障期间集体耗尽次数。退避或熔断的 slot 会让本轮继续等待，不会被误当成次数耗尽；6 次都失败才从训练里排除，并且只排除这一条，不污染组内基线。没有额外增加轮次级硬截止时间。


`invalid_output` 是指模型输出了不合 schema 的 JSON，或动作字段非法。它是策略的错，所以：

- 这一步作为训练行保留，拿这条 rollout 的负 advantage；
- 整条 rollout 的 reward 设成 `invalid_output_reward`（默认 −0.2），比「没完成」（0）更差，比「成功」（1）差得多。

这个 −0.2 是硬编码在 `training_agent.INVALID_OUTPUT_REWARD` 的默认值，可以通过训练配置改。它只影响训练，评测里的成功率和 reward 不变。

组内是否混合、是否补采用 `max(0, reward)` 判断；`reward_total <= 0` 的最终 advantage 不允许为正。否则全无成功组里普通失败的 0 分会因非法输出的 −0.2 而得到正 advantage，强化提前错误终止。部分复合任务的分数大于 0 时不受此限制。

### reward 的形态

AndroidWorld 的终局 reward 是二值的（`0.0` / `1.0`），没有部分分。这带来一个直接后果：**没有步级 shaping 时，组内 reward 全相同则 advantage 全为 0，这一组就被跳过**。困难任务尤其容易出现整组 8 个 0，有效梯度稀疏。

`mixed_group_resamples`（默认 0，最多 3）给零终局 reward 方差组追加一整组新 seed；原轨迹不丢弃、仍进入基线，避免只保留好结果。运行时错误尚未排除的组不补采。`RolloutRequest.slot_offset` 让补采 slot 同时使用新采样 seed 和新幂等键，launcher 重启不会重复创建。这是有限预算的整组补采，不是 DAPO 原文的持续补到满 batch。

`stuck_penalty`（默认 0）是独立于终局 reward 的局部 shaping：连续 3 个模型步动作相同（忽略 thought）且 UI 文本或 screen hash 未变，从第三步起加负 advantage。成功轨迹不罚，终局 reward 与成功率不变；全失败组因此只训练有证据的卡住步，不虚构任务进度 reward。rollout 另记录 `adjacent_repeat_rate` 和 `stuck_episode_rate`，用于观察行为变化，不能代替独立成对评测。

## 3. advantage 与 loss

### advantage

`training_agent.step_advantages(rollouts, algorithm, max_steps, config)` 返回 `(episode_id, step_id) -> (advantage, loss_weight)`。四条规则按算法的预设组合：

| 预设字段 | 取 `true` 时 |
|---|---|
| `advantage_std` | 组内 reward 除以标准差；否则只减均值 |
| `drop_zero_variance_groups` | 先整组丢掉 reward 全相同的组，再算长度归一化的分母 |
| `loss_normalization` | `per_rollout` = 1/\|o_i\|，`batch_steps` = 1/Σ\|o_i\|，`constant` = 1/max_steps |
| `step_advantage_omega` | GiGPO 的步级项权重；0 关闭 |

GiGPO 的步级 advantage 需要同一组内「动作前页面状态相同」的步骤做比较。anchor 是动作前页面的无障碍控件文本，不是截图哈希——状态栏时钟每步都在变，同一页面的截图哈希必然不同。AndroidWorld 里同一 App 的列表页、详情页会反复出现，这是 GiGPO 比推箱子更有发挥空间的地方。

`credit_assignment="local"` 使用局部信用分配：成功轨迹中已确认的重复步不训练；失败轨迹的普通前缀置零，只训练非法输出、错误 `terminate` 和已确认卡住步。`overlong="mask"` 时，max_steps 轨迹只保留卡住步。局部负步骤不会因全失败组的零方差过滤而被丢弃。默认 `null` 保持原来的终局 advantage 分配。

只出现一次的状态没有可比对象，A_S 为 0。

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

- **old token logprob 来自采样策略**，不是本轮训练后的模型。每轮开始时如果行里没有 `old_token_logprobs`，就在加载的基座（也就是本轮采样用的那个 checkpoint）上做一次无梯度前向补上，保留每个 completion token 的值，并存其和为 `old_logprob` 供兼容检查。**逐行算，不批处理**：批处理时 batch 内的 padding 和归约顺序会让 logprob 差到 0.16 nats（11-25 实测），足以把 ratio 推离 1 很远。
- **logprob 按采样 temperature 缩放**：`logits / T` 再做 log_softmax，这样 ratio 比较的是采样分布。T=0（贪心）时除以 1。不缩放时 T=0.7 下训推 logprob 最大差 1.57，缩放到 0.20。
- **只对 completion 位置做 fp32 log_softmax**。整条 prompt（约 1300 token × 24.8 万词表）的 fp32 log_softmax 每行约 1.3 GB，autograd 还要留着，batch 4 直接爆 80 GB。
- **没有 entropy 项**。熵只作为监控指标记录（`train/entropy`、`rollout/entropy`），不参与目标函数。熵塌缩会先表现为组内 reward 全相同，所以这个指标是预警而不是正则。
- **权重缩放**。一轮里所有样本的 `loss_weight` 先缩放到均值 1，再乘到 loss 上。这样各步的相对权重不变，而不同算法的更新幅度在同一个学习率下可比。
- **梯度累积的尾批**。loss 是样本均值，Accelerate 会除以累积次数；因此每个窗口按**实际样本数**重新缩放，短批和最后一个窗口都不会被放大或缩小。

`_validate_grpo_rows` 在训练前检查：每组必须有 `group_size` 条 rollout（除非行上已经带了 episode 级 advantage）；不补算时，policy 行必须有 `old_token_logprobs`。

## 4. 常驻 Pod 状态机

H800 是 best-effort 资源，在线 RL 的每轮开销主要来自「起 Pod、加载权重、销毁」，所以一个 run 常驻两个 Pod，只在 run 结束时释放。第 0 轮起采样服务时就同时拉起训练 worker，让它加载基座与采样重叠；它在 round-0 的 `spec.json` 出现前一直空闲轮询，此后每轮只增量加载 LoRA。

| Pod | 生命周期 | 每轮做什么 |
|---|---|---|
| 训练 worker | 整个 run | 加载本轮 adapter（LoRA，很小），训练，保存/合并 |
| rollout 服务（sglang） | 整个 run | 用 `/update_weights_from_disk` 热更新到本轮权重 |

状态机存在 CFS 的 `online.json` 里，launcher 每个 tick（15 秒）推进一步：

```mermaid
stateDiagram-v2
    [*] --> WaitService: 本轮没开始
    WaitService --> Requested: 服务切到本轮策略
    Requested --> Waiting: 已排 rollout
    Waiting --> Building: 所有 rollout 结束
    Building --> Waiting: 零方差组补采
    Building --> Waiting: 有组跳过（零方差），轮次 +1
    Building --> Training: 已写 train.jsonl
    Training --> Next: 训练完成，注册 r<N>
    Next --> WaitService: 下一轮
    Next --> [*]: 轮数用完
```

几个不显眼但重要的设计：

- **权重热更新通过文件交接。** launcher 写 `next.json`，adapter 进程轮询它，调 sglang 的 `/update_weights_from_disk`，成功后原子写 `current.json`；期间 `swap()` 把 `swapping` 置真，推理接口返回 503，consumer 重试。**只有 `current.json` 等于本轮想要的版本、且健康检查通过，launcher 才把 endpoint 发布给控制面**——绝不能让 rollout 用上一轮的权重采样，否则 old_logprob 和实际策略对不上。
- **swap 失败就停 Pod，不回退。** 服务上一轮的权重比没有服务更危险：训练会静默地用错策略算 ratio。
- **合并副本有账本。** 每轮把 LoRA 合并成完整权重（sglang 不能直接服务 adapter），路径记在 `merged-copies.json`；只有当前在用的那份保留，其余删除，避免 CFS 无限增长。
- **常驻 Pod 不设重启次数上限。** livenessProbe 原地重启卡死的容器；进程写出 `FAILED` 时，launcher 先撤回 endpoint，再删除 Pod 让 Deployment 重建，并清除失败标记后重试当前轮。日志持续追加到 CFS；如果故障是确定性的配置或代码错误，需要人工取消 run，不能靠重启次数兜底。
- **所有轮都没有策略更新会失败而不是静默成功。** 如果 `policy_version` 仍是基座，run 标成失败，理由是「没有一轮产生策略更新」，不会给一个和基座完全一样的「训练成功」模型。零方差组经补采形成混合 reward，或通过 stuck shaping 产生非零步级 advantage，都可以形成有效更新。

## 5. 失败模式与排查

| 现象 | 原因 | 处理 |
|---|---|---|
| 大部分轮 `skipped_rounds` | 二值 reward，组内全同且没有步级 shaping | 换更难的题、加大 `group_size`、设置 `mixed_group_resamples`，或降低对 RL 的期望 |
| `rollout/invalid_output_rate` 高 | 模型没学会动作 schema | 先做 SFT；`invalid_output_reward` 调得更负；检查服务端签发动作的解析是否和训练一致 |
| `rollout/entropy` 单调下降 | 熵塌缩前兆 | 提高 temperature、DAPO 的 clip-higher、减少轮数 |
| 每轮固定开销大 | 每轮重建 Pod | 确认走的是常驻 worker（`online.json` 里 `resident: true`） |
| ratio 长期偏离 1 | 权重没切到本轮、或 logprob 批处理 | 查 `current.json` 和 `serve/FAILED`；logprob 必须逐行算 |
| run 卡住不动 | Pod 被抢占或拉镜像 | 看 launcher 日志里的 `recreated missing deployment`、`restartCount` |

## 6. 现在还缺什么

这几条是**已知的、会挡住 AndroidWorld 在线 RL 的**缺口，不是可选项：

1. **没有部分分。** `is_successful` 只有 0/1，困难题的全失败组仍需要额外采样或局部 shaping 才能提供梯度。上游 AndroidWorld 有 progress 概念，但平台目前只读 success。
2. **没有完整的 DAPO 动态采样。** `mixed_group_resamples` 只做有限次整组补采，不保证补到满 batch，也不保证最终形成混合 reward。
3. **没有 KL 项。** 四种算法都没有 β。对长步数任务，策略漂移只能靠 clip 和早停控制。
4. **常驻 Pod 的抢占恢复缺少真实故障演练。** 集群上被挪节点、重新拉镜像（约 5.5 分钟）的路径由 livenessProbe、Pod 重建和 `ensure_worker` 兜底；进程失败后无限重试有单测覆盖，但还没有主动杀 Pod 的集群演练。

在 v8 SFT 基座上，GRPO（11 轮）、DAPO 和 `credit_assignment="local"` 的 DAPO 都已跑通：ratio 稳定在 1 附近、能产生非零更新，但同请求成对评测都没有可靠的成功率提升（`eval_e2bcdfbc…`：local-credit 104/200，SFT 101/200，p=0.711）。

## 7. 设计取舍

- **在线采样而不是离线复用。** 代价是每轮要真跑 8×group_size 个 episode；收益是 old_logprob 和策略严格一致，ratio 可信。
- **终局 reward 保持二值，局部 shaping 与任务评分分离。** 不用人为的 progress 或子目标分数替代 AndroidWorld evaluator；只对已确认的无进展重复步添加负 advantage，成功轨迹不罚。reward、成功率与行为指标分别记录，避免把 shaping 后的数值当成任务完成度。
- **两 Pod 常驻而不是每轮重建。** 每轮固定开销从约 11.8 分钟降到 1–2 分钟，代价是空闲时也占卡。
- **文件交接而不是 RPC。** launcher 在控制面主机、sglang 在 Pod 里，跨集群没有可靠的反向通道；`next.json` / `current.json` 走 CFS，天然可重放、可审计。
- **服务失败就停，不降级。** 用错权重采样出的数据比没有数据更糟。
