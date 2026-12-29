# OSWorld 桌面评测

本文对应 OSWorld `824274da89357f35f0be3d2dcb5c1f568c0ebf80`、Ubuntu x86_64 qcow2 和 `happysixd/osworld-docker`。只使用可信的固定版本 checkout：题目包含来宾命令，worker 还会导入 checkout 的 Python 代码。

**首次接入顺序**：[Worker 示例](sandbox.md#osworld) → [配置](#配置) → [静态检查和单题冒烟](#校验与冒烟) → [队列评测](#提交一次桌面评测) → [时序与判分](#评测时序与判分)。部署模板、常驻 Desktop Agent 和并发基准都是可选项，验收前不要同时改镜像、时序和模型。

## 实机验收分组

控制台选择 OSWorld 时默认使用 `osworld-eval-verified`。两个内置评测集按 2026-12-17 严格验收报告及后续素材复核划分，互不重叠，合计覆盖官方 368 题。分组固定在仓库清单中，控制面和 worker 不需要访问本机报告。

| 评测集 | 题数 | 范围 |
|---|---:|---|
| `osworld-eval-verified` | 347 | 实机验收通过的题，覆盖 10 个领域；并非模型答对的题 |
| `osworld-eval-pending` | 21 | 12 道环境未通过（10 道初始化、2 道判分）、1 道素材异常及 8 道未验收的 Drive 题 |

待验收集始终可查看、下载。未配置专用 Drive 账号时不能提交整组评测。`--failed-from` 只重验报告里的环境失败；`multi_apps/3f05f3b9` 的一个 MP3 是上游的 2451 字节 HTML 确认页，即使冒烟完成也不能视为通过。素材修复并验证后再解除 `build_osworld_task_set.py` 的 `FIXTURE_HOLDS`。不要将 347 题子集的成绩当作官方全量成绩。

## 独立桌面教师数据

`ow-desktop-pilot-v1` 仅用于脚本化链路验证，不进入正式教师数据。`scripts/osworld_teacher_tasks.py` 定义 10 个领域的 50 类独立训练题，不调用官方评测实例。`scripts/collect_osworld_teacher.py` 用 `var/osworld.env` 的本机模板和 `var/platform.env` 的教师网关，按领域交错抽取，目标每类 2 个不同训练变体。它会使用实际模型服务和临时 VM；仅在已授权、节点空闲、素材可供教师查看时运行。

```sh
# 从仓库根目录运行；同一工作目录、相同计划可断点恢复。
.venv/bin/python scripts/collect_osworld_teacher.py var/ow-teacher-1226 --jobs 6
# 独立复验并导出到一个不存在的新目录，不提交训练。
.venv/bin/python scripts/collect_osworld_teacher.py var/ow-teacher-1226 --export var/ow-teacher-1226/checks/rebuild
```

- `plan.json` 固定任务、留出题、审核提示和源码摘要。工作区 `STOP` 文件让在途尝试排空；`progress.json` 只计已结束尝试，原始证据在 `recording/attempt-*/` 和 `visual-review/`。同一参数至多尝试两次，失败换参数；未达配额时检查 `qc.complete`，不能把候选目录当完整发布。
- 只用桌面 GUI 输入执行教学动作，应用和独立素材由环境初始化。按任务自定义检查实际文件、窗口、像素或播放状态，调用上游 `exact_match`，并非官方题目判分。执行前复核输入帧；对已知时钟、光标和播放进度差异有条件容忍。每条满分示范还要用独立上下文逐帧审核；只收全程 `keep/recovery`，其余整条隔离，不用事后改写教师操作。
- 训练行使用 `desktop-thought-action-v1`，保留最近 16 步历史。教师侧稀疏记忆保存在 `steps.jsonl` 参与复核，不作为桌面模型的记忆监督。`holdout.jsonl` 为独立保留的题目定义，并非已录好的验证轨迹。桌面任务没有套用 Android 的 complexity 步数表。

### V2 首批：独立多步任务

默认仍是 V1。`--batch v2` 选用 `scripts/osworld_teacher_v2.py` 的 `osworld-teacher-v2-workflows-01`，使用**新工作区**。首批不是全领域数据集：Chrome（长表单、检查登记、拖放排序）、Multi Apps（Chrome / Calc 查单写入文本）、Calc（逐行公式和汇总）、Files（分类和交接）、Writer（格式、替换、签署）、VS Code（清单、名册），共 13 类。每类 seed 0–6 中收 5 个不同的通过变体，共 65 条目标轨迹；seed 8 的 13 条仅作留出题面，不计入采集目标。每条最多 32 步（含终止），不人为延长轨迹。

```sh
# 只生成或核验计划，不启动 VM 或调用教师
.venv/bin/python scripts/collect_osworld_teacher.py var/ow-teacher-v2-1228 --batch v2 --plan-only
# 授权后限量试录。max-attempts 是本次新增尝试上限，包含失败；去掉该选项继续至配额或种子耗尽
.venv/bin/python scripts/collect_osworld_teacher.py var/ow-teacher-v2-1228 --batch v2 --jobs 3 --max-attempts 3
```

检查 `progress.json` 的 `attempts/accepted/complete_skills` 及拒绝原因。V2 计划还绑定批处理器和 V2 题库的文件摘要；变更代码后不要改写原计划来续录。多批不能在同一机器同时占用 9520 起的采集端口。V2 达到全部配额才自动导出 `candidate/`；中途用 `--export` 向新目录独立复验的快照不是正式发布。导出后还需核对 `qc.complete`、逐步证据、动作和长度分布，再单独发布。以上命令都不提交训练或评测。

### V2 编辑器补录

原批放 `STOP` 并排空后，保留 `STOP` 和原证据，使用 `.venv/bin/python scripts/refill_osworld_teacher.py var/ow-teacher-v2-1228 --jobs 4`。仅针对 VS Code 和 Calc 的四种编辑任务，提示教师逐行输入、独立回车，不放宽动作解析、终态或复审。`single-line-01/` 下独立记录提示摘要、脚本摘要、尝试及审核证据，新提示下每个训练 seed 最多两次，不复录已通过且在预算内的 seed。补录与原批共用互斥锁，停止补录使用 `single-line-01/STOP`。原目录的 `progress.json` 不统计补录；以下组装命令自动合并各来源，按题型和 seed 去重，合计以复验后 `qc.json` 为准。

首次补录耗尽预算后，用 `.venv/bin/python scripts/extend_osworld_teacher.py var/ow-teacher-v2-1228 --jobs 6` 仅补 `invoice`、`clean-roster`、`update-manifest`。独立的 `editor-variants-02/plan.json` 绑定脚本、提示、原批与首次补录摘要，使用 seed 9–16，不改原 `plan.json` 或 seed 8 留出集。每轮先复验全部来源，按缺额并发；每个新 seed 至多两次，服务中断的视觉审核优先复用原轨迹重试，不翻审负面裁决。查看 `editor-variants-02/progress.json` 的 `combined_accepted` 和 `missing_variants`；用该子目录的 `STOP` 停止。`qc.json` 的 `extension` 保存这份补录计划，组装及分发时按轨迹所属批次分别核验 seed 和题面。

### V2 正式组装与复验

原采集器的 `candidate/` 和 `--export` 都只提供原始候选，不能直接作为 V2 正式数据注册。冻结录制时的 32 步上限不变。用下面的独立步骤检查真实证据、重新选样并写入新目录，不改原始录制。默认仅读本机，不调用网关。

```sh
# 在途可用，预览即使满额也不能注册或送训
.venv/bin/python scripts/quality_osworld_teacher.py var/ow-teacher-v2-1228 var/ow-teacher-v2-1228/checks/my-preview --preview
# 采集退出后独占工作区；未满额、存在未结束尝试或待审核记录则拒绝正式组装
.venv/bin/python scripts/quality_osworld_teacher.py var/ow-teacher-v2-1228 var/ow-teacher-v2-1228/verified/osworld-teacher-v2-workflows-01
```

- `src/alvarezgui/osworld_quality.py` 固定首批计划摘要及各题型入集上限（10–28 步，含终止）。不截断长轨迹。同题优先短路径、同长度优先不同动作序列、同 seed 只取一次；每题最多 5 个变体，复用 RSI 的每题 120 行上限。原采集器凑齐配额即停，不保证有冗余候选；超预算或不足须补录，不能直接改配额。新批次或计划修订须单独验收版本和摘要。
- `qc.json` 分开统计输入协议、教师结果、视觉拒绝、录制环境、教师服务和程序错误。仅明确的 `review unavailable` 可用 `--retry-reviews` 请求已配置的审核教师重新审核原轨迹（需授权并独占工作区），复用相同提示、轨迹和截图的结果，不重新执行 GUI，不重审负面裁决。不改变旧采集器自身的失败重试行为。
- `sampling.jsonl` 和训练行使用 `basic/standard/hard/recovery`；动作缺口仅供诊断，不为凑分布添加多余步骤。注册与 H800 分发前复验清单、计划、留出集、终态、审核、训练历史、采样和图片。V2 正式版只认 `osworld-teacher-v2-workflows-01`，其他 `osworld-teacher-v2-` 版本默认拒绝。V1 版本不变。导出器把目标目录写入训练行的绝对图片路径；迁移到正式本机路径须重定位并更新清单，再将同份文件同步到 CFS（图片引用保留本机路径）。组装本身不发布、注册或训练。

### V3 合并版

`osworld-teacher-clean-v3-merged` 是 `osworld-teacher-clean-v1-49` 与 `osworld-teacher-v2-workflows-01` 两份**已发布数据**的有序并集。用 `.venv/bin/python scripts/merge_osworld_teacher.py var/ow-teacher-v3-1228/rebuild` 向不存在的目录复建，输出行引用正式本机图片路径，不会注册或提交训练。复验时调用 `osworld_quality.verify_release(osworld_quality.MERGED, directory, image_root=Path('/home/alvarez-datasets') / osworld_quality.MERGED)`。合并版固定了正式清单摘要；源版本或样本发生变化须另立版本。

V1 的 `vlc-speed` 原本未收满，不在并集内；V3 `complete` 仅表示两份发布数据均完整合入，`qc.parents` 和 `plan.json` 保留各自原始状态及计划。每行保留原始训练目标、历史和权重，按 V2 规则补齐 V1 的难度元数据，来源见 `episodes.jsonl` 和 `sampling.jsonl` 的 `source_version`。按 `group_id`（领域＋技能）统计共 62 类、163 条轨迹、1,098 行。留出集按版本保留，不能把某版的 seed 直接当作另一版的分割标准。

### V4 独立采集（首批已发布）

第一组 `scripts/collect_osworld_v4.py` 使用 `var/ow-teacher-v4-1228`，办公、跨应用及表单修复 14 类；第二组 `scripts/osworld_v4_long.py` 使用 `var/ow-teacher-v4-long-1228`，多记录交接和多阶段表单 6 类。每类从 seed 0–9 收 5 个不同变体，seed 10 只留题面。每条最多 50 步（含终止），不以最短步数筛样或强行加长。两个工作区**不能同时录制**，复用 9520 起的本机端口。每个 CLI 独立进程执行，不要复用同一解释器连续切换批次。

```sh
# 只核验计划；不改写已有计划
.venv/bin/python scripts/collect_osworld_v4.py var/ow-teacher-v4-1228 --plan-only
# 独占空闲主机时续录，参数约束本次新增尝试而非成功数
.venv/bin/python scripts/osworld_v4_long.py var/ow-teacher-v4-long-1228 --jobs 6 --max-attempts 6
# 排空后复验，输出必须为本工作区 checks 下不存在的目录
.venv/bin/python scripts/collect_osworld_v4.py var/ow-teacher-v4-1228 --preview var/ow-teacher-v4-1228/checks/office-preview
```

`plan.json` 和 `binding.json` 固定题面、教师与审核提示、脚本及 V3 来源。改动冻结来源需另开工作区，不能更新旧摘要。`STOP` 排空在途尝试。`progress.json` 按已结束尝试刷新，`missing` 是实际缺额；`exhausted` 是耗尽新种子和重试的题型，不代表完成。`recovery_scenarios` 统计预设错误场景，`labels.recovery` 仅统计独立审核标记的有效恢复动作；`full_history_rows` 只计已有 16 步历史的训练行。只对审核服务不可用重试原证据，不翻审负面裁决。候选快照不能作为正式 V4 直接注册、同步或送训；两组满额也仅为扩充计划的前 100 条。

**发布结果**：`osworld-teacher-v4-office-100` 合并 100 条新增轨迹（20 类各 5 条、1,386 行）和 163 条 V3 回放（1,098 行）。共 2,484 行，新增 178 行满历史、342 行恢复。正式发布后 RSI 面板按注册版本 `qc.json` 展示；离线验收见 `var/rsi-osworld/osworld-teacher-v4-office-100/published.json`。这是首批 100 条，并非全量 850 条。

### V4 首批独立补录

两批原计划的 50+25 条合格轨迹按清单冻结，不改写原始进度。`var/ow-teacher-v4-refill-1228` 只补 4 类 Impress 各 5 条、`shift-roster` 4 条和 `dispatch-register` 1 条。新 seed 11–30 每种最多两次，31 仅留题面，保持 50 步和原视觉审查。只在 Impress 执行前检测到特定 1×75 光标差异时最多重新观测 6 次，执行图必须通过原始 `stable()`，不回放动作、不在判分时忽略差异。跨应用提示要求按数据行计数、检查焦点、避免重复返回已读表格。

```sh
.venv/bin/python scripts/refill_osworld_v4.py var/ow-teacher-v4-refill-1228 --plan-only
.venv/bin/python scripts/osworld_rsi.py record --jobs 6 --attempts 12
.venv/bin/python scripts/osworld_rsi.py preview
```

补录独占原扩录锁和三个工作区，放置补录工作区 `STOP` 排空。补录子快照沿用原始每类 5 条的导出格式，因此它单独的 `qc.complete` 不代表补录完成；以补录进度的 25 条及三份来源合并后 `qc.complete` 为准。正式组装重验两份冻结父集、独立计划、实际缺额与逐步证据；不得用补录替换原有成功种子。控制台服务需要加载新版 `osworld_rsi` 才显示第三行；运行中不要为看进度打断交互会话。

**选框重采修订**：第三组在 15 条通过后冻结，保留其 `STOP`。`scripts/outline_osworld_v4.py` 在 `var/ow-teacher-v4-outline-1228` 独立补 `trim-briefing` 5 条、`repair-deck` 和 `insert-copy` 各 2 条、`shift-roster` 1 条。只用这四类尚未尝试的 seed 14–29，另留 seed 30；原留出集不变。除光标外，只有已实测标题选框差分摘要完全匹配时才重采，不能把选框变化直接当作执行帧相同。`scripts/osworld_rsi.py record` 自动选择末批，`preview`、`publish` 和 H800 复验均保留各次来源。实收按 50+25+15+10 合计，不对冻结批次重复计缺额。

## 官方清单

- 免 Drive 验收清单来自 `evaluation_examples/test_nogdrive.json`（360），不单独作为评测集展示，也不对 `examples` 目录做 glob。目录里另有一道不属于 `test_all.json` 的 Writer 题。
- `osworld-eval-full` = `test_all.json`（368），只有导入题集时配置并找到专用 Drive 设置才添加。当前 `train` 为空，不提供内置 `osworld-train`。两套清单都含 26 道不可完成题；只有桌面动作 `{"type":"infeasible"}` 对应上游 `FAIL`，在这 26 题上得 1，其他题得 0。普通 `terminate` 对应 `DONE`，不解析 reason 来猜测意图。
- 这两个数字表示题目定义已接入，不保证当前网络、来宾镜像或模型能完成所有题。不要把 360 题子集成绩当作全量成绩。

## 配置

控制面与 worker 的 `ALVAREZ_OSWORLD_TASKS_DIR` 均指向同一版本 `<checkout>/evaluation_examples/examples`。worker 设置 `ALVAREZ_OSWORLD_IMAGE`、`ALVAREZ_OSWORLD_VM_IMAGE`、`ALVAREZ_OSWORLD_KVM`。从 `ALVAREZ_OSWORLD_PORT_BASE` 开始，按控制台计划使用的最大并发数预留连续 `3 × 最大并发` 个本机端口。槽位 `i` 从 `base + 3*i` 起连续使用 guest HTTP、Chrome CDP、VLC 三个端口，仅绑定 `127.0.0.1`。`SANDBOX_CAPACITY` 是默认值，控制台调节经心跳同时更新消费者与端口池；缩容时在途任务继续使用原端口，直到活跃数低于新上限才接新任务。`ALVAREZ_OSWORLD_DOWNLOAD_PROXY` 仅代理素材下载，不代理模型服务、CDP 或来宾浏览器。外网站点可能超时、拒绝访问或返回验证页。

如需对比直连和代理，单独指定 `ALVAREZ_OSWORLD_GUEST_PROXY=http://主机:端口`，默认关闭，不能含凭据。仅给任务以参数列表启动的 Chrome、VS Code，以及 apt、pip 和 VS Code 扩展安装命令传参，不设置宿主进程的 `HTTP_PROXY` / `HTTPS_PROXY`。两个桌面应用的本地地址和私网 IP 直连，H800、guest HTTP 和 CDP 仍由宿主直接访问。代理不保证网站可用；尤其是 VS Code 等待 Marketplace 请求超时后也能画出设置页，首帧通过不能证明能搜索或安装扩展。

`ALVAREZ_OSWORLD_FIXTURE_DIR` 可将 Worker 的 `_fetch` 切换到本机只读素材包，默认不设置。格式与 `check_osworld_trajectories.py` 的 `assets/` 一致：`manifest.json` 将原始 URL（含查询串）的 SHA256 映射到文件内容的 SHA256，文件名为前者，均用小写十六进制。仅从可信来源生成、校验和发布目录，和沙箱可写缓存分开存放。Worker 启动时加载清单，取件时复制并校验内容及题目声明的摘要，成功后原子替换。缺失或损坏按环境错误处理，不回退到直连或素材代理；更新清单需重新加载 Worker。该设置不覆盖来宾联网、上游自带下载器或 Drive。

**多机离线分流**：正式 Worker 指定 `ALVAREZ_OSWORLD_FIXTURE_DIR` 时还须在该目录提供 `tasks.json`，内容为 `{ "osworld:<domain>/<完整题号>": ["<URL 的 SHA256>", ...] }`。仅列已核对无需在线访问且素材齐全的 verified 任务，无素材的题也需列空数组。启动时检查清单成员与 `manifest.json` 索引，部署时另验每个文件内容。离线节点只消费 `alvarez:tasks:osworld:node:<NODE_ID>`，通过 `resources.osworld_images` 上报覆盖；控制面按流的 pending + lag 限制派发，优先匹配离线节点，其他任务留给普通 OSWorld 流。需 Redis 7 的消费组 lag 信息。停机或更换清单前先排空对应流、任务和租约，不能只检查普通流。

**严格分流（控制面可选）**：将 `ALVAREZ_OSWORLD_STRICT_OFFLINE_INDEX` 指向版本固定的 `assets/tasks.json`。调度器启动时读取并校验该文件，按题目 `app_image` 固定分组，不按模型名分组。离线节点只能接自己上报清单与固定清单的交集；普通流从 SQL 领取阶段排除固定清单中的 OSWorld 题。任一组缺席、满载或缩容到零，都不向另一组补位；重排与重试重新按相同规则入队。未列入清单的其他 OSWorld 任务仍走普通流。此规则约束环境类型，不绑定某一台离线机器。不设置该变量时保留原先的离线优先、普通流补位逻辑。变更清单前先排空任务、租约和队列，同步控制面和 Worker 的版本后再恢复派发。

`ALVAREZ_OSWORLD_DESKTOP_PROXY=true` 是普通流可选项，须搭配 `http://` 形式的 `GUEST_PROXY`，默认关闭。在任务初始化前设置一次性来宾的 GNOME HTTP/HTTPS 代理，供新打开的 GNOME Terminal 等桌面应用继承。不改宿主、基础盘或现有模板。仅配置 `GUEST_PROXY` 不会让交互终端自动继承；也不能假设每个客户端都支持 GNOME 的私网排除规则。验收须用新终端实际取文件、验证扩展 ID 和浏览器正文，不以代理端口通或网页标题为通过。

`ALVAREZ_OSWORLD_OFFLINE_VSCODE=true` 仅允许使用 `FIXTURE_DIR` 且未设 `GUEST_PROXY` 的离线节点，默认关闭。只对初始化阶段以参数列表启动的 `code` 进程让 `marketplace.visualstudio.com` 解析立即失败，避免离线时恢复 Settings 正文卡在网络超时。不改来宾 DNS、用户设置、Reference 的 60 秒等待或首帧探针。需要搜索、下载扩展的题仍须留在联网节点，不能因设置页可见而放行。配置开关不会自动扩充 `tasks.json`。

普通流节点可设置 `ALVAREZ_OSWORLD_FIXTURE_CACHE_DIR`（与 `FIXTURE_DIR` 互斥）。缓存清单内的 URL 只读本地，缺失或损坏不联网回退；未列入清单的普通素材仍走原下载路径。`ALVAREZ_OSWORLD_GRADING_PROXY` 仅供判分阶段安装依赖（例如 `9f3bb592` 的 `pysrt`），不代理模型浏览器。安装失败属于环境错误。

2026-12-27 ow7 版：215 保留普通流，启用来宾应用和 GNOME 桌面代理；209、212、213 启用离线 VS Code，共用 274 题白名单，其余 73 题留在 215。相比上版新增 14 道本地 VS Code 题及 `2373b66a`、`a462a795`、`7882ed6e`，未扩大正式题集。347 题中从 `config` / `postconfig` 的 `download` 及 `result` / `expected` 的 `cloud_file` 提取的 601 个不同 URL 均已固定。清单共 617 项，另含 14 个既有非正式集条目和 2 个运行时依赖（浏览历史空库、sysstat）。命中缓存不代表整道题可离线执行。新增题须三台分别通过实机验收；不把仅有判分结果但编辑器首帧未验证的题放行。

四机正式队列均为 Reference，实际容量以节点心跳为准。缓存仅供宿主初始化及判分取件，不把要求模型下载的目标文件预放到桌面。例如 `multi_apps/68a25bd4` 的表格可预置，论文须模型自行下载；即使宿主已缓存用于比对的论文也不能把它放进来宾。`vlc/bba3381f` 仍需访问真实测试流。白名单不是虚拟机网络隔离开关，网页可达性也不是由素材代理保证的。联网验收应在独立来宾分别验证直连、显式代理下的真实文件响应和默认 Chrome 的页面内容；不要只检查宿主机 HTTP 状态。

关键配置如下，值是 [Settings](../src/alvarezgui/config.py) 的默认值，不是特定生产节点的并发承诺：

| 变量（均以 `ALVAREZ_OSWORLD_` 开头） | 默认值 | 注意事项 |
|---|---|---|
| `IMAGE`、`VM_IMAGE` | 空 / 无 | 必须提供与固定版本匹配的 Docker 镜像和本地只读 Ubuntu qcow2；实际部署固定镜像 ID 或摘要 |
| `TASKS_DIR` | `var/osworld/evaluation_examples/examples` | 控制面和 Worker 都应导出到进程环境；若不能沿父目录找到 `desktop_env`，显式导出 `ALVAREZ_OSWORLD_ROOT` |
| `PORT_BASE`、`SCREEN` | 15000、`1920x1080` | 每槽 3 个固定端口，端口池不超过 65535。首次绘制探针按固定 1080p 环境标定 |
| `CPUS`、`MEMORY`、`SHM_SIZE`、`DISK_SIZE` | 4、`4g`、`2g`、`32G` | 日志核对实际资源，预留宿主页缓存、素材下载和并发峰值空间 |
| `KVM`、`TEMPLATE_DIR` | `true`、未设置 | 模板只支持 KVM。无模板先走冷启动；模板启动不跳过题目初始化 |
| `EVAL_TIMING` | `reference` | 只影响队列评测，不能在单个请求体里切换 |
| `DISABLE_THP`、`KEEP_BASE_CACHE`、`DESKTOP_AGENT`、`ADAPTIVE_SETTLE` | 均 `false` | 逐项验证；Agent 和自适应等待不用于 Reference 评测 |

`osworld_tasks.py` 直接读取进程环境且缓存题目定义。调整 checkout、任务清单或 Drive 配置后，在空闲窗口重新加载控制面与 Worker。两个进程使用同一上游提交，不要依赖工作目录中偶然存在的模块。

已有上游 metrics 环境还需要 controllers/getters 依赖。本机 Python 3.12 的增量安装示例（不需要另装 Playwright 浏览器，连接来宾 Chrome）：

```sh
uv pip install --python .venv/bin/python 'numpy==1.26.4' 'playwright==1.56.0' 'greenlet==3.2.4' websocket-client pydrive requests-toolbelt cssselect
```

旧 glibc 主机如果启动 Playwright 自带 Node 报错，在 worker 环境文件显式设置 `PLAYWRIGHT_NODEJS_PATH` 为兼容的本机 Node 可执行文件绝对路径。仅在部署时重启控制面和 OSWorld worker；新模型服务也需加载新的桌面动作协议。

## 提交一次桌面评测

在「模型评测」选完整版本和 `osworld-eval-verified`；只想验证模型链路时，先从已验收集抽一题。以下为 `POST /api/v1/evaluations` 的请求体，认证与幂等头见 [README](../README.md#api-示例)。替换 `desktop-base` 后提交会实际申请模型与桌面资源。

```json
{
  "model_versions": ["desktop-base"],
  "tasks": [{"task_type": "osworld", "app_image": "osworld:os/c288e301-e626-4b98-a1ab-159dcb162af5"}],
  "runtime_backend": "auto", "output_format": "desktop-action-v1",
  "step_budget": "fixed", "max_steps": 15,
  "temperature": 0, "seed": 0, "trials_per_task": 1
}
```

- API 使用完整 `domain/id`，不能把冒烟脚本接受的短前缀当成题目 ID。不要和 Android 混在一个请求里；不传 `instruction` 时从固定 checkout 读取。`official` 不会替桌面分配官方步数，仍使用 `max_steps`（API 缺省 5，平台允许 1–80）。
- 未微调基座可按桌面动作空间选协议；已有 checkpoint 需匹配训练协议，不能用 Android 的 `thought-action-v1` 覆盖桌面格式。`tap`、`double_click`、`right_click` 坐标和 `swipe` 起止点用 `0..999`；`scroll.dy` 正值向下，`hotkey.keys` 为 1–4 个独立键名。完整定义见 [action.py](../src/alvarezgui/action.py)。
- 在 `GET /api/v1/evaluations/{eval_id}` 看各 trial 的 `outcome`、`graded`、`reward_total`、`termination_reason`、`osworld_timing`、实际后端和步骤数。无最终判分时 `reward_total` 的默认 0 不是实际测得的 0，必须结合 `graded`。对比请求需固定题集、上游提交、基础盘与模板、动作协议、步数、代理和时序。

## 评测时序与判分

`ALVAREZ_OSWORLD_EVAL_TIMING` 是 Worker 开关，仅对携带 `eval_id` 的 OSWorld 队列任务生效，同一评测池的 Worker 应保持一致。`reference`（默认）对齐固定版本 `run.py` → `lib_run_single.run_single_example` 的关键等待；`fast` 用于高吞吐调试。无 `eval_id` 的训练 rollout、Device Lab、基准和冒烟脚本默认走快速路径。

| 阶段 | `reference` | `fast` |
|---|---|---|
| 观测与输入 | 上游 `PythonController.get_screenshot()` 和 `execute_python_command()`，不启动 Agent、不发布 5001 | 模板按配置使用 Desktop Agent，其他情况使用来宾 HTTP |
| 初始化结束到首次观测 | 等待 60 秒；单应用 VS Code 题首次观测时再检查实际截图的绘制与稳定性 | 指定应用检查窗口和绘制 |
| 队列模型推理期间 | Guest 持续运行，保持租约检查 | 暂停 Guest 后恢复 |
| 键盘连发 | 在 setup 前尝试关闭并核实 GNOME 和 X11 设置，失败记警告 | 保留镜像设置 |
| 普通输入后的额外等待 | 保留上游 PyAutoGUI 每次调用的 100 ms 默认暂停；`run.py --sleep_after_execution 0` 不再叠加延迟，不启用自适应 | Agent 关闭 PyAutoGUI 暂停，宿主默认等 300 ms，可选自适应 |
| 最终判分前 | 等待 20 秒，再执行 postconfig | Writer/Calc/Impress 快照等 1 秒再进 postconfig；普通任务的 result 包含 `vm_file` 时在 postconfig 后再等 2 秒（每题一次） |

两种模式都保留模型显式 `wait` 的毫秒时长。`reference` 使用每个沙箱独立的上游控制器；输入仅来自校验过的结构化动作，拖动的移入和拖放合成一次调用。上游可在确认请求尚未发送时重试；动作结果不明时本地中止并报告运行错误，不改走 Agent 重放。截图不可用时不换后端补帧。队列按调度记录中的任务类型和评测 ID 在创建时选择路径；脚本直接使用 Runtime 时也应在 `create(..., reference_timing=True)` 时选择，避免启动不需要的 Agent。

`reference` 不是完整官方运行器：仍有自定义动作空间、单步预算、严格输出解析、模板、网络及部分 setup/getter 适配。不能将其结果直接标为官方成绩。评测变更前后应分别报告版本和时序，旧记录没有模式标记，不回填。

- 普通 Metric 均由固定 checkout 的 `desktop_env.evaluators.metrics` 提供，依赖缺失不使用本地替代函数。`infeasible` 单独按 FAIL 语义处理。初始化或 postconfig 要生成的 `cache_file` 缺失为环境错误，不当作拿到零分的提交。
- 两种时序下，最后一个有效动作耗尽步数时都执行一次最终判分。最后的动作、模型输出和得分保存在同一步，不额外插入 `terminate`。显式 `terminate` / `infeasible` 不二次判分。无效输出、取消和基础设施失败不触发补判。最终奖励携带 `termination_reason` 和 `osworld_timing`。
- 控制台 `graded` 指有最终分数（含不可完成判定）的 trial；`grading_coverage` 的分母为请求中的全部 trial，重跑取最后一次。`mean_graded_reward` 是已判分浮点均分；`mean_all_reward` 仅全部结束后给出，未判分、取消、错误按零计，为保守口径。原平台 `success_rate` / `mean_reward` 仍剔除取消与基础设施错误。平均分与满分成功率不同。

**怎样读一次低分**：2026-12-19 的 16 题 Reference 诊断请求 `eval_ec86e2677ba24978a4bca46247a35578` 使用 15 步、温度 0 和 `desktop-action-v1`。7 题步满且最终判分为 0，9 题格式重试耗尽未判分，因此 `success_rate=0/16`、`graded_at_limit=7`、`grading_coverage=7/16`，两种均分均为 0。这不等于判分器给 16 条有效提交都打了零分。该请求不是 348 题基线，未判分的格式错误也不属于可自动重跑的基础设施异常。

验证方法：

```sh
# 静态清单仅包含任务 ID、步骤类型、路由、参数名等，不执行任务，也不导出原始命令或凭据。
.venv/bin/python scripts/audit_osworld_adapters.py /home/github/OSWorld/evaluation_examples/examples \
  --report var/ow-adapters.json
# 上游 checkout 需安装其 gymnasium 等依赖。离线测试用受控输入对比聚合、Getter 和 Setup 请求，不启动 Drive 或 VM。
ALVAREZ_OSWORLD_TASKS_DIR=/home/github/OSWorld/evaluation_examples/examples \
  .venv/bin/python -m pytest -q tests/test_osworld_parity.py
# 仅限空闲 KVM 主机；默认 29700–29708，3 个隔离克隆，不访问平台或模型。
.venv/bin/python scripts/check_osworld_scoring.py --compare --report var/ow-scoring.json
```

实机对照包含两个合成 gedit 保存任务（最后一步 Ctrl+S 应得 1）和一个未编辑的官方 VS Code 题（主动结束应得 0）。`--compare` 另对每份已保存文件使用独立缓存，分别调用上游 `DesktopEnv.evaluate()` 与本地 `score`，以三个参考文本验证 `diff_text_file` 的 1、0 和 2/3 分；对照前后检查文件字节不变。该对照没有二次执行原任务的 postconfig，也不是全题集真实轨迹差分。

### 固定 GUI 轨迹三路对照

需要上游 Python 依赖、Pillow、固定 1080p 模板和空闲的 Linux KVM 主机。运行前确认没有其他基准占用端口。默认同时跑 2 组，每组 3 台独立机器（端口 29700–29717），`--parallel 4` 最多 12 台。输出目录必须是新目录。

```sh
.venv/bin/python scripts/check_osworld_trajectories.py --output var/ow-traces-a
# 使用原素材和摘要复跑或选择固定题目；不提交平台任务、不调用模型。
.venv/bin/python scripts/check_osworld_trajectories.py --assets var/ow-traces-a/assets \
  --tasks 3ef2b351 d52d6308 0ed39f63 2cd43775 --output var/ow-traces-b
```

- `upstream` 用本地只绑定回环地址的冷启动容器，关闭录制更新，不运行官方 Provider 的端口分配；接入固定 checkout 的 `DesktopEnv._start_emulator/reset/step/evaluate`，使用上游 SetupController、PythonController、Getter、Metric。另两组均用模板恢复：Reference 走上游 PythonController，Fast 走 Desktop Agent。脚本检查 Reference 没有 Agent 端口、截图字节来自上游、每步只分派一条预期命令；`reference_captures` 和 `reference_inputs` 不含初始化及判分期间的请求。三组共用同一基础镜像、任务 JSON、预先缓存的输入及参考素材、规范化坐标换算和固定动作序列；不是独立验证坐标换算公式，也不是完整排行榜运行。
- `--delay-ms` 模拟每次决策耗时，默认 650 ms，fast 冻结期间计时。每个非终止输入后保存首次观测缩略图；`results.jsonl` 包含动作像素参数、观测原始 PNG 摘要、指针抽查、分数、产物和部分文档 XML 指纹。`changed_pct` 为 480×270 灰度图中差值至少 16 的像素百分比；显示时钟、光标及动画可能造成差异。文档整体字节差异可能源于时间戳，正文 XML 也不是所有应用语义的充分条件。
- `summary.json` 对比两组与上游的可比数、未完成项和得分差异。异常不按 0 分处理；轨迹不一致、评分异常、得分不同或清理失败会以非零状态退出。固定脚本含正负对照，不能用命中题数代替模型成绩。

### Getter 与 Setup 的适配边界

- 文件读取：一般 `vm_file` 单文件和多文件统一走来宾表单接口，保留 `gives` 原始顺序、未选兄弟文件和缺失项。404 才表示文件不存在，空文件是有效内容；reference 下缺失时最多读三次、间隔 5 秒，fast 对 404 只读一次。若 `/file` 只读请求收到截断响应（`ChunkedEncodingError`），fast 等 0.5 秒再读一次，reference 复用原有三次总预算。截断后仍缺失或持续截断按环境错误处理，绝不重放动作、postconfig 或评分。与上游普通 getter 不同，传输失败、异常 HTTP 状态和宿主缓存异常不吞为缺失提交；`validate_image` 仍用上游重试。`cloud_file` 保留代理，声明校验和时先检查格式，再校验临时文件，成功后原子替换缓存。
- 命令读取：`vm_command_line` 与 `vm_command_error` 分别读取 stdout 和 stderr，允许非零退出码及空字符串；服务端报错或缺失需要的字段为环境错误，不能用空字符串代替，也不重放命令。初始化命令非零退出的检查比上游严格，窗口 HTTP 失败和网页拦截同样不会当正常页面处理。
- `multi_apps/2373b66a`：清单已固定 `sysstat` 包时无需代理；未固定时仅在配置素材代理且未设来宾代理时尝试宿主取件。两条路径均先确认模板 APT 候选摘要与锁定的 Jammy 包一致，再经 `_fetch` 读取，宿主与来宾均核验后仅在临时来宾内安装。候选不匹配走原 APT 路径；校验失败直接报错。该适配不执行采样、不生成报告，也不保证与刷新仓库后的软件版本一致。

## 首次观测与动作格式

Reference 保留 60 秒等待，然后仅对以 `code` 启动并以 `activate_window` 收尾的 `vs_code` 题，在第一次 `observe` 做只读检查。用 `wmctrl -lx` 排除未就绪的窗口，直接检查上游控制器返回的 PNG。裸 `code` 在固定模板上恢复 Settings，即使标题尚未切换也检查正文；明确打开文件或项目时只在 Settings 标题下要求正文密度，避免误拒短文件。480×270 灰度图工具栏边缘计数至少 300，Settings 正文至少 250，另要求下半区表单（`220,125` 至 `395,230`）至少 600，避免只画出搜索栏、侧栏或上半页就放行。连续三次帧间差异均低于阈值后返回最后一张原始 PNG，不重截、不改图、不向模型发送丢弃帧。60 秒采样窗口内未就绪或截图失败按环境错误处理，不调用模型；单次上游截图仍有自己的网络超时和重试预算。检查耗时计入首次观测，不计模型操作步数。后续观测、动作和判分不加等待。此项属于本地首帧保障，和仅固定等待的历史 Reference 有差异。

快速模式下，初始化在 `launch` / `open` 返回后不一定能看到应用。对于以 GIMP 启动、VS Code 启动后激活、LibreOffice Calc/Writer/Impress 打开文档或 `libreoffice --impress` 启动空演示文稿收尾的单应用题，`initialize_task` 在首次模型观测前调用来宾端 `osworld_ready.py`。不在每步执行，不改变终止判分，也不替用户确认导入对话框。无启动步骤、多应用题及打开文档后还有其他操作的 Office 题不应用这项检查。

探针依赖固定 Ubuntu 模板的 X11、`wmctrl` 和 Pillow。按窗口类和标题排除启动画面，再检查 480×270 灰度缩略图的工具栏绘制情况，VS Code Settings 额外检查正文。约每 150 ms 采样一次，连续三次帧间差异足够小才返回；15 秒仍未就绪或探针异常均按初始化失败处理，不把空桌面交给模型。窗口标题和阈值依赖模板、语言与布局；更换镜像时应重新对照首帧与延迟观测。稳定像素不代表所有控件都可用。`setup_s` 包含此等待，`boot_s` 和交互段吞吐不包含。

SGLang 和 HF 正式评测不提供基座专属等待建议、坐标示例或格式纠错重问。按同一输出协议使用最近 16 步以内的动作历史，不附加前台包名；`desktop-action-v1` / `desktop-thought-action-v1` 分别为 128 / 256 输出 tokens。必须完整输出单个合法 JSON 对象，否则保留原文并以 `invalid_output` 结束，不执行或补判。历史评测中 `invalid_retries` 表示旧协议重问后成功生成动作的额外次数，不应与新协议成绩直接对比。

## 可选：QEMU 桌面模板（仅 KVM）

默认仍逐题冷启动。模板只用于新建沙箱，不是任意任务的中途存档。构建和恢复均使用上述镜像内的 QEMU 9.1，直接启动可迁移的设备配置；每题独立容器、用户态网络、qcow2 写层和 UEFI 副本。QMP 只用本机临时 Unix socket。恢复内存后等待 QEMU running、检查截图和来宾时钟，再执行原有的题目初始化。

```sh
# 在实际 worker 主机上执行。目标目录必须不存在，父目录须已存在，默认占用 29450–29452。
.venv/bin/python scripts/build_osworld_template.py /home/github/osworld-vm/template-v1
# 先在独立端口验收，不改 worker；报告中检查 boot_mode=template 和 boot_seconds。
ALVAREZ_OSWORLD_TEMPLATE_DIR=/home/github/osworld-vm/template-v1 \
  .venv/bin/python scripts/check_osworld.py --task os/c288e301 --report var/ow-template-check.jsonl
```

构建器冷启动空白桌面，写出内存、系统盘增量和固件，再恢复两次并验证第一次的文件没有带入第二次，成功后才发布。模板包含完整内存，只能使用本机可信、未登录账号的干净镜像；限制目录访问权，不提交仓库。挂载模板和基础盘时均只读；使用中的模板不要移动、覆盖或删除。

启用时将 `ALVAREZ_OSWORLD_TEMPLATE_DIR` 设为模板目录绝对路径，空闲时仅重启 OSWorld worker；移除该变量并重启即可切回冷启动。更换主机、内核、Docker 镜像、基础盘、CPU 数或内存后，在新目录重建。运行时校验 manifest 和文件大小。QMP 或恢复后桌面就绪超时，先销毁该容器并在同一槽位重试一次。再次失败、模板不兼容或其他恢复错误会记录 warning，本题回退冷启动，60 秒后新建沙箱时重新尝试模板，不需重启。`boot_seconds` 仅统计创建到可用，不含任务初始化、判分与销毁；首次读取模板或并发时可能更慢。

配置模板后，正式 worker 启动时会在后台校验模板并依次预读 `memory.bin`、`disk.qcow2`、`uefi.rom`，不扫描基础 Ubuntu 镜像，不阻塞心跳或首批任务。预读只填充 Linux 页缓存，不锁定内存，也不等于多个虚拟机共享 Guest RAM。失败只记 warning，不影响正常恢复尝试；若第一批任务早于预读结束，仍可能等待读盘。

`ALVAREZ_OSWORLD_DISABLE_THP=true` 仅对快照克隆进程树关闭透明大页，减轻多台同时恢复时内存整理产生的延迟；需要上述 Linux x86_64 镜像内的 Perl，不修改宿主机设置，也不需重建模板。未配置时默认关闭这项优化。

正式 worker 启动时独占以数据目录与 `NODE_ID` 标识的本地文件锁，消费任务前按 Docker 标签和名称前缀匹配并回收本 worker 上次异常退出的容器。不要让多台节点共用同一数据目录和节点 ID。未打标的旧容器、其他节点以及独立冒烟或压测容器不在回收范围；更换目录或节点 ID 前先清空在途任务。

仅 Fast 队列路径在模型推理前暂停已有桌面；解冻后若已取得过观测，先用 `/screen_size` 探测 X 显示服务，尺寸与上一帧相同时不再生成随即丢弃的 PNG。没有上一帧、尺寸变化、接口不支持或超时时仍走截图就绪检查。首次启动、健康检查、每次模型观测仍使用真实截图，不复用旧帧。

### 可选：保留不可变基础盘页缓存

`ALVAREZ_OSWORLD_KEEP_BASE_CACHE=true`（默认关闭）仅对模板克隆生效。固定 QEMU 9.1 在接收迁移时会丢弃后端文件的宿主页缓存。同一基础盘反复恢复时，即使内存充足，应用二进制和字体也会重复从磁盘读取。此开关只在 `/boot.qcow2 → /template/disk.qcow2 → /System.qcow2` 链的最后一级使用 `backing.backing.file.drop-cache=off`；模板写层、每题私有盘、UEFI、模板构建和冷启动保持原逻辑。不会预加载整个基础盘、锁页、关闭写入同步或共享来宾内存。

仅用于**本机不可变、只读的同一个基础盘**。不可有其他写入方，不可在运行中替换镜像；共享可写存储、跨主机热迁移、不同 QEMU 版本或不同 backing 链不适用。更换镜像按模板流程重建。空闲时重启 OSWorld worker 生效，关闭开关并重启即可回滚，无需重做模板。第一页尚未读入或内存紧张时仍会发生物理读；同机其他默认克隆也可能使缓存失效，因此需整批对照，不能按槽位随机混测此开关。

## 可选：常驻 Desktop Agent（仅 Fast 模板克隆）

`ALVAREZ_OSWORLD_DESKTOP_AGENT=true` 开启，默认关闭。仅需在空闲时重启 OSWorld worker 生效，关闭开关并重启即可回滚。无需修改官方 checkout、基础盘或重建模板。恢复后先走原有截图和校时，再经官方上传和启动接口在每个克隆内启动一个普通用户进程；首次导入计入建机时间。Docker 额外分配一个随机 `127.0.0.1` 端口，经 QEMU 转发到来宾 5001；不占用原有三个固定端口。每个克隆独立鉴权，随容器销毁。来宾仍须是可信的固定 Ubuntu x86_64 镜像。

- 观测使用 Pillow XCB 直接抓取 X11，按固定版官方实现合成 XFixes 鼠标，内存中以 PNG level 1 / Z_RLE 无损编码并直接返回。每次重新抓取，不缓存旧帧。编码不同，比较截图请对比解码后的 RGB 像素，不要比较 PNG 文件哈希。
- Agent 只接受结构化桌面动作，不执行请求提供的代码。沿用宿主的动作校验、坐标换算和显式 `wait`。Fast 默认宿主等待 300 ms；Reference 不调用此服务。任务初始化和判分走 Runtime 的独立适配路径，不通过 Desktop Agent。
- 冷启动、Agent 启动失败、观测失败时使用官方链路；观测失败即为该克隆停用 Agent，重新获取官方截图。**已发出的动作不重试、不跟随重定向、不改走官方重发**；超时、异常或缺少成功确认时以运行错误中止，避免重复输入或点击。

### 灰度与自适应等待（独立开关）

灰度示例：在空闲的 OSWorld worker 配置下列三项并重启，仅端口池第 0 号槽位的模板克隆使用 Agent，其余槽位仍走官方路径。槽位按端口索引固定，不保证恰好 1/8 的任务命中；扩缩容不会迁移在途克隆。`ALVAREZ_OSWORLD_DESKTOP_AGENT_SLOTS` 为正整数；不设时 Agent 开关作用于所有槽位。回滚要关闭 Agent 主开关，而不是只删除槽位限制。

```sh
ALVAREZ_OSWORLD_DESKTOP_AGENT=true
ALVAREZ_OSWORLD_DESKTOP_AGENT_SLOTS=1
ALVAREZ_OSWORLD_ADAPTIVE_SETTLE=false
```

自适应等待默认关闭，仅在 Agent 槽位生效。单独切为 `true` 后，文本、滚动、单击、右键和部分编辑按键（如 Ctrl+A、Esc）在 Guest 内采样：先记录不含指针的 X11 画面，动作后按 6×6 像素块缩小比较，不编码或上传采样图。只有相对动作前画面有变化、连续三帧一致且达到动作最低等待（100–160 ms）才提前结束。未变化至少等 300 ms，持续变化约 500 ms 停止采样（不含阻塞的抓屏时间）。采样失败、分辨率变化或其他动作（如保存、回车、双击）保留宿主 300 ms 等待；显式 `wait` 不变。采样和动作只发一次请求，下一次观测仍重新抓屏。画面稳定不等于异步加载已经完成；光标闪烁、动画、无关重绘都可能影响判断，不应直接用于全量正式对比。

## 模板并发基准

在本地 Linux x86_64 Docker 主机上，用实际 worker 配置创建临时沙箱，不连接调度器或模型。先确认无其他大规模负载，预留每槽 3 个连续端口和足够内存。默认逐档测试 1/2/4/8/16 个克隆（`29700–29747`），显式 `--levels` 支持 1–32（32 槽为 `29700–29795`）。报告要求新文件，两组应先后运行。

`--boot-batch-size N` 只限制每批同时创建的克隆数，默认整档同时创建。比如 `--levels 32 --boot-batch-size 16` 先后创建两批各 16 台，全部就绪后仍由 32 台并行初始化、交互、判分。任一批发生冷启动回退就停止后续建机并清理已创建的克隆。报告中 `boot_batch_size` 是该档实际批量，`boot_waves_s` 记录各批耗时，`boot.wall_s` 包含所有批次。它不是 Console 的并发上限，也不会改变正式 Worker 的启动方式。

先检查宿主 `/proc/sys/net/ipv4/ip_local_port_range`。若基准端口与临时端口范围重叠，优先用 `--port-base` 选择范围外、与正式 Worker 和其他服务不重叠的空闲段。预检只确认当时可绑定，不会一直占住端口；启用 Desktop Agent 后，Docker 还会为每槽另分配一个回环端口。预检通过但建机报 `Error starting userland proxy: listen` 时，先核对端口冲突、冷启动回退和本批资源清理，再用新报告复测，不要为压测停掉占用端口的服务。

```sh
.venv/bin/python scripts/bench_osworld.py --steps 5 --report var/ow-bench-default.jsonl
.venv/bin/python scripts/bench_osworld.py --steps 5 --no-thp --report var/ow-bench-no-thp.jsonl
# 固定 16 道免 Drive 题，含官方素材下载；先做一次预读，再启动各轮，不提交模型任务。
.venv/bin/python scripts/bench_osworld.py --levels 16 --mixed --prefetch --no-thp --steps 5 --rounds 2 \
  --report var/ow-bench-mixed.jsonl
```

报告的 `fixture_source`（`manifest` 或 `network`）和 `guest_proxy_enabled` 表示配置，不表示实际发生过取件或代理连通。固定 `--mixed` 前 4 题不调用 `_fetch`，其中 VS Code 题需要 Marketplace 才能真正完成；冒烟只验证启动、操作、判分和清理。前 8 题还用到 Calc、Thunderbird 和 Writer 的 5 份文件。下例在可访问官方素材的机器上准备此子集，不启动桌面。要跑 24/32 槽，将 `MIXED[:8]` 改为 `MIXED`，同时将输出改到新目录（固定版 16 题共 12 个素材 URL）。将完整目录连同清单校验后复制到目标机，再设置 `ALVAREZ_OSWORLD_FIXTURE_DIR`。

```sh
.venv/bin/python - <<'PY'
import os
from pathlib import Path
from scripts.bench_osworld import MIXED, Settings, ow, runtime_from_settings
from scripts.check_osworld_trajectories import prepare_assets

config = runtime_from_settings(Settings(_env_file=('.env', 'var/osworld.env'))).config
os.environ['ALVAREZ_OSWORLD_TASKS_DIR'] = str(config.tasks_dir)
tasks = []
for prefix in MIXED[:8]:
    entry, = [k for k in ow.no_drive_tasks() if k.startswith(prefix)]
    tasks.append(ow.load_task(str(config.tasks_dir), *entry.split('/')))
print(len(prepare_assets(config, tasks, Path('var/ow-mixed8-assets'))))
PY
```

对照常驻 Agent 时，基准脚本不继承 worker 的 Agent 开关。仅加 `--desktop-agent` 的实验组启用新链路；任何实例启动或截图回退都拒绝整批数据。`desktop_agent` 标识分组，`phases[].agent_s` 记录 Agent 启动耗时，计入 `boot_s`，与 `guest_s` 分开。建议换新报告名反序再跑一次；合并吞吐用总步数除以各轮 `step.wall_s` 之和。

```sh
.venv/bin/python scripts/bench_osworld.py --levels 8 --mixed --prefetch --no-thp --steps 6 --rounds 2 \
  --report var/ow-desktop-control.jsonl
.venv/bin/python scripts/bench_osworld.py --levels 8 --mixed --prefetch --no-thp --steps 6 --rounds 2 \
  --desktop-agent --report var/ow-desktop-agent.jsonl
```

复现单槽灰度时，额外指定 `--desktop-agent-slots 1`。按实际分配的端口槽位检查 Agent 启动和观测路径（并发建机顺序不保证等于题目顺序），命中错误或发生回退则拒绝该批。`agent_by_task` 与 `tasks` 对齐；不指定槽位上限时仍为全槽 Agent。示例使用相同进程连续升降并发，第一批包含宿主首次导入开销，后续批可能复用已热的基础盘。每档取 `MIXED` 前 N 题，因此不同档位的应用比例也有差异。

```sh
.venv/bin/python scripts/bench_osworld.py --levels 8 12 16 16 12 8 --mixed --steps 6 --prefetch \
  --no-thp --desktop-agent --desktop-agent-slots 1 --keep-base-cache --report var/ow-capacity.jsonl
```

超过 16 并发须显式指定；下例不继承正式单槽限制。`--sample-agents` 必须搭配 `--desktop-agent`，采集临时来宾的 Agent PID、RSS（KiB）、文件描述符数和来宾系统的 `guest_available_kib`（MemAvailable，不等于 Agent 占用），不记录命令行。`agent_before`/`agent_after` 为交互前后采样，`agent_samples` 为中途采样，均按任务顺序对应。长序列在第 10 步和每 30 步后采样（末步除外），中途采样开销计入整批吞吐，但不计入单步延迟。首次抓图可能分配额外缓冲区，判断趋势应观察预热后多个采样点，而非只看首尾差值。来宾 RSS 已包含在虚拟机内存中，不要重复加到宿主 PSS。

```sh
.venv/bin/python scripts/bench_osworld.py --levels 24 32 32 24 --mixed --steps 6 --prefetch \
  --no-thp --desktop-agent --keep-base-cache --sample-agents --report var/ow-large.jsonl
.venv/bin/python scripts/bench_osworld.py --levels 16 --mixed --steps 180 --rounds 3 --prefetch \
  --no-thp --desktop-agent --keep-base-cache --sample-agents --report var/ow-sustain.jsonl
```

每批完整通过才写入一行。收到 SIGTERM/SIGINT 时，脚本在阶段或交互步之间停止，等待已提交的操作完成并清理本批；需给清理留出时间。强制杀进程、宿主退出等仍可能留下容器。恢复前核对压测进程、临时目录中的批次名和端口，只回收确认无主的测试克隆，空文件不能作为成功或失败率样本。

### Docker 与 QMP 暂停对照

基准默认使用 Docker `pause/unpause`，加 `--qmp-pause` 才改用 QEMU `stop/cont`。只用于模板克隆的 Fast 实验；没有更改正式 Worker 配置或 Reference 推理期间持续运行的语义。每个克隆各自保留权限私有的临时 Unix socket 目录，直到销毁；不对网络暴露 QMP。每次切换只发送一次状态变更命令，检查 `query-status` 的 `status` 与 `running`，恢复后沿用 X 显示探测。超时、断连或状态不符即按错误处理：不在状态未知时补发动作或回退 Docker 暂停。冷启动回退、缺失控制目录均拒绝整批基准数据。

```sh
# 先确认主机空闲和报告文件名未使用。按正、反序串行运行，不同时压测两组。
for run in docker-a qmp-a qmp-b docker-b; do
  set --
  case "$run" in qmp-*) set -- --qmp-pause ;; esac
  .venv/bin/python scripts/bench_osworld.py --mixed --levels 4 --steps 6 --no-thp \
    --desktop-agent --keep-base-cache --prefetch --sample-agents "$@" \
    --report "var/ow-pause-$run.jsonl" || break
done
```

按 `pause_backend` 分组，比较逐步 `step_phases_s` 的暂停、恢复及整步 `step_s`，合并吞吐按总步数除以总交互时间计算。另用 `--editor` 和 `--scroll` 检查保存、重绘和落点，不能仅看 Shift 的吞吐。QMP 停止的是来宾执行，并非冻结整个容器；QEMU 的宿主线程、网络和外部服务仍可能运行。不要用 Docker `State.Paused` 判断 QMP 是否暂停，也不能据此宣称外部计时行为一致。

### 克隆写层与 QMP 长尾

`--tmpfs-overlay` 是基准测试开关，默认关闭，不影响正式 Worker。每台模板克隆使用独立、上限 1024 MiB 的容器 tmpfs，只有私有 `boot.qcow2` 和 `uefi.rom` 放在其中；基础盘和模板仍只读挂载，QEMU 正常处理刷写，销毁后不保留修改。不要用它承载需要持久化或大量写入的任务。

```sh
# 固定 QMP 与原始混合题组，分别使用默认容器写层和 tmpfs。先短测，再增大 --steps。
for run in disk-a ram-a ram-b disk-b; do
  set --
  case "$run" in ram-*) set -- --tmpfs-overlay ;; esac
  .venv/bin/python scripts/bench_osworld.py --mixed --levels 4 --steps 40 --qmp-pause \
    --no-thp --keep-base-cache --desktop-agent --sample-agents --prefetch "$@" \
    --report "var/ow-overlay-$run.jsonl" || break
done
```

按 `overlay_tmpfs_mib` 分组（0 表示默认写层）。预检按每槽完整上限另计内存，不是启动时立即分配。采样时核验实际 tmpfs 挂载、容量和剩余空间，空闲不足 10% 则拒绝该批；不是实时限写保护，来宾可在两次采样间写满。`ready` / `active` 中的 `overlay_free_mib` 包括 UEFI 和磁盘写层占用后的剩余空间，`cow_mib` 只计 qcow2 实占。tmpfs 用量不能只看 QEMU PSS；同时检查宿主可用内存和内存压力。对照时分开看每槽最初几步、后续稳态、P95、P99 及最大值，避免大量空闲按键掩盖初始化后的慢暂停。两种配置都应另做带保存和重绘的交互验证。

### 桌面交互与重绘

`--mixed` 仅按 Shift，无法测量有重绘动作的等待收益。可改用下列 `--editor` 负载（宿主需要 Pillow、来宾为固定 1080p gedit）。两组都使用 Agent；基准脚本不继承 worker 的槽位限制和自适应开关。该负载固定六步：文本、全选、替换、右键、Esc、保存；事后检查前五步之后的首次观测中正文/菜单区域有预期幅度的像素变化、菜单消失，并校验保存文件的精确字节。像素变化不代替 OCR 或任务判分。报告 `editor_repaint_pixels` 记录区域变化像素数，`step_phases_s` 中 `settle` 标示 `stable`、`unchanged`、`limit`、`fixed` 或 `official`。

```sh
.venv/bin/python scripts/bench_osworld.py --editor --levels 8 --desktop-agent --no-thp --prefetch \
  --report var/ow-editor-fixed.jsonl
.venv/bin/python scripts/bench_osworld.py --editor --levels 8 --desktop-agent --no-thp --prefetch \
  --adaptive-settle --report var/ow-editor-adaptive.jsonl
```

用 `--scroll` 替换 `--editor` 验证左键定位及滚轮：向 gedit 加载 160 行不同长度的文本，依次点击、输入、下滚、原位置点击、输入、上滚回顶、保存。`scroll_checks` 记录两次编辑所在行（从 0 开始）、下滚/上滚前后的正文变化像素数、下滚首帧与点击后正文差异、回顶后与初始正文的差异。检查区域避开编辑位置；还要求落盘内容仅有两处预期修改，且第二行号更大。它验证的是固定桌面布局下的相对移动和回顶，不保证滚轮偏移量与其他应用一致。

`--mixed` 按 `MIXED` 固定顺序循环取 N 个实例。24 并发为前 16 题加前 8 题的独立副本，32 并发为同一套 16 题各两份，不是 32 道不同题。每个克隆仍有独立目录、磁盘写层和端口。按题执行初始化、交互与终止判分；仅已知不可完成题发 `infeasible`，其他发 `terminate`。`tasks`、`smoke_scores` 按实例顺序对应。检查的是冒烟动作的判分是否符合预期，不是答题正确率。`--prefetch` 等待预读线程退出后再计时，`prefetch_attempt_s` 单独记录这次尝试，不属于 `boot_s`；正式 worker 不等待。

每档先并发创建，全部就绪后取一次资源样本。再启动官方 Impress `2cd43775` 题并确认窗口出现，循环截图、暂停、恢复、按 Shift，取第二次样本，核对沙箱内独立文件和桌面健康，最后销毁。不是模型得分，也不含模型等待时间。发生冷启动回退、健康检查失败或容器、卷残留时退出，不把失败档位混进成功样本。固定镜像声明了 `/storage` 匿名卷，即便有 `--rm`，主动强制回收仍须 `docker rm -f -v`。基准只对比本批容器实际挂载的 Docker 卷名与销毁后卷列表；`volumes_removed` 不包括 bind mount 或临时写层，不执行全局 prune。`--no-thp` 仅对本次测试容器进程树禁用透明大页，依赖固定镜像的 Perl 和 Linux x86_64 `prctl`，不改宿主机或 worker 设置。

- `boot_s` 为每个 `create()` 的时长，`boot.wall_s` 是整批就绪时间。`phases` 分别统计到 Docker 启动命令返回、到 QMP running、到截图与校时完成的区间，第二段并非纯内存复制。`steps_per_s` 仅统计交互段吞吐。`step_phases_s` 逐实例逐步分解 `observe/pause/resume/execute`；`setup_s` 是逐实例任务初始化时间（基准 Impress 题另等窗口），`setup_phases_s` 中 `download_and_upload` 已含 `upload`，`open_file` 是来宾 `/setup/open_file` 请求耗时，不包含所有应用启动方式；没有执行的阶段记 0。
- `ready` / `active` 是两次采样的每个 QEMU 进程 PSS、透明大页、`boot.qcow2` 实占空间及累计 CPU 秒和 I/O。`logical_read_mib` 是进程 `rchar`，`read_mib` / `write_mib` 是内核归给该进程的存储读写，不代表宿主机总量。`host_*` 是同一时段整机指标，包含其他进程；`host_compact_stall` 是同步内存整理次数增量。不要在共享机器清页缓存，比较时同时查看存储读取量。

- `thp_source=proc_status` 表示直接读取 QEMU 的 `/proc/<pid>/status`。部分 4.14 内核不提供 `THP_enabled`，`--no-thp` 的启动器会先在自身进程设置并读回 `PR_GET_THP_DISABLE=1`，成功才在该容器私有 `/run` 写入标记并 `exec`。此时 `thp_source=launcher_prctl` 是继承前的读回证据，不等同于运行中读取 QEMU 标志；`huge_mib` 另记采样时的实际匿名大页。无证据标 `unavailable`、`thp_enabled=null`，要求 `--no-thp` 时拒绝该批，不能仅凭 `huge_mib=0` 判断开关。

### LibreOffice 读取热点与启动对照

固定镜像及模板、停用其他克隆负载，先执行一次热点采集，再分别用新报告运行下列三组，并反序重复。基准不继承正式 worker 的基础盘缓存开关。`--office` 按 Impress、Calc、Writer 循环分配官方免 Drive 任务，三个实例各一题；`--mixed --levels 8` 可复验实际混合负载。不要在共享机器上手动清除缓存。

```sh
.venv/bin/python scripts/osworld_hotset.py --output var/ow-office-hotset.json
.venv/bin/python scripts/bench_osworld.py --office --levels 3 --steps 1 --no-thp --prefetch \
  --report var/office-default.jsonl
.venv/bin/python scripts/bench_osworld.py --office --levels 3 --steps 1 --no-thp --prefetch \
  --keep-base-cache --report var/office-retain.jsonl
.venv/bin/python scripts/bench_osworld.py --office --levels 3 --steps 1 --no-thp --prefetch \
  --hotset var/ow-office-hotset.json --report var/office-preload.jsonl
```

- 采集器使用独立端口（默认 29820–29822），顺序启动三个临时克隆，仅在这些容器内打开 QEMU trace。提取从任务初始化到目标窗口首次截图期间 `/System.qcow2` 的 `file` 节点读取偏移，排除虚拟盘偏移及写层，按 4 KiB 合并、去重。包含同期后台读取；并非应用二进制清单。仅输出区间和模板输入指纹，不输出磁盘数据。
- `--hotset` 仅供基准，校验基础盘与模板输入后在整批恢复完成时按顺序读一次指定区间（最多 512 MiB）。`hotset_s` 单独计时，`to_ready_s` 包含建机、采样、定向预读及任务初始化，不含此前 `--prefetch` 的模板预读。保留已有缓存的收益依赖此前已有访问，需明确区分复用与首次冷读。
- `--office` 的 `setup_phases_s[].window` 包含官方初始化和目标窗口检查；`setup_s` 再含第一张正确尺寸的观测。窗口出现和能够截图不保证所有控件可用。`--mixed` 仍沿用各应用原始初始化口径。`setup_read_mib` 为各 QEMU 进程建机后至整批初始化完成的存储读取量差，不含宿主预读。首轮宿主导入上游依赖、素材下载、后台 I/O 也会影响耗时；冒烟判分不代表模型成绩。

## 校验与冒烟

```sh
# 静态检查：清单、步骤签名、指标、getter、参考文件、Drive 分组；加 --write 才覆盖仓库清单。
.venv/bin/python scripts/build_osworld_task_set.py /home/github/OSWorld/evaluation_examples/examples --official
# 用每道免 Drive 题恰好一行的完整验收报告重建分组；不根据 score 判断通过。
.venv/bin/python scripts/build_osworld_task_set.py /home/github/OSWorld/evaluation_examples/examples \
  --official --report var/ow-360-strict.jsonl --write
# 真实来宾：从仓库根目录运行，使用 .env 和 var/osworld.env；不提交平台任务。
.venv/bin/python scripts/check_osworld.py --task chrome/480bcfea --report var/ow.jsonl
.venv/bin/python scripts/check_osworld.py --all --jobs 4 --report var/ow.jsonl
# 只重试原报告最后一次记录未通过的题；保留原报告用于对比。
ALVAREZ_OSWORLD_GUEST_PROXY=http://proxy.example:8891 .venv/bin/python scripts/check_osworld.py \
  --failed-from var/ow.jsonl --jobs 4 --report var/ow-retry.jsonl
# 仅复验需要打开网页的题，另用一份报告。
.venv/bin/python scripts/check_osworld.py --tabs-only --jobs 2 --port-base 28900 --report var/ow-tabs.jsonl
```

`check_osworld.py` 使用 Fast 路径，每题启动独立容器，初始化、截图、按 Shift、发送终止动作、执行 evaluator 并销毁；默认端口从 27200 开始，每道待测题占 3 个端口。允许访问外网和下载官方素材，禁止 Drive 题。每次运行按行追加结果，使用相同报告重跑会跳过已通过的题；环境或代码变更后用新报告。`ok` 仅表明链路执行完毕，不代表网页内容正确、判分具备区分度或模型做对了题。脚本按已知题型发送不可完成动作，不可用于计算模型成绩。

### 清理与上线验收

`OsworldRuntime` 对正常销毁和已确认归属的旧容器使用带卷删除的回收路径，避免容器删除后遗留匿名卷。只有正式 Worker 持有独占锁并清理上次的同身份容器，独立脚本不会接管其他任务。验收时同时查容器、匿名卷、端口和残余租约；不要用全局 Docker 清理命令替代归属检查。

从快到慢分别验证：静态清单与 getter 签名、独立 Fast 题目、`check_osworld_scoring.py` 的正负对照、固定 GUI 三路轨迹、少量真实 Reference trial。报告中分开记录 `boot_mode`（冷启动或模板）、观测通道（上游或 Agent）与评分时序（Reference / Fast）。模板命中不表示启用了 Agent；Fast 环境冒烟通过不代表 Reference 队列验收通过。

## 如何判断环境失败

- **网页初始化**：Chrome 不能只看导航是否发出。检查目标页面 HTTP 状态、可见的 `body` 和常见的访问拒绝/验证页；错误页不算通过。`chrome_open_tabs` 覆盖 45 道免 Drive 题。上游还有仅在判分时访问外网的题（例如 Google Scholar 获取实时参考值），不在 `--tabs-only` 内。参考页限流或缺字段不能按模型答错处理。不要把首页、缓存数据或空白标签替换成官方指定页面来计分。
- **系统准备**：模板的 `/home` 归 root，`os/5812b315` 仅预建所需目录，用户配置仍由模型完成。`os/a462a795` 明确要求账号不存在时报告不可完成，因此以 `getent` 的未找到状态确认初始环境，不创建用户。系统查询异常或已存在目标账号都中止初始化。
- **VS Code**：来宾 `/setup/execute` 会在 120 秒终止命令。安装 Python 扩展改由 `/setup/launch` 在来宾执行，安装上限 400 秒，最多等待 420 秒；要求退出码为 0 且 `code --list-extensions` 包含准确 ID 才继续。
- **统计**：对任务 ID 去重时，以最近一次相同或更严格的检查为准。分开记录直连和代理，先前通过但复测失败的网页任务标为不稳定。重试合并结果不是同一网络条件下的全量通过率。

## Google Drive（默认关闭）

**上游初始化可能永久删除同名文件、清空任务目录并上传素材。不要使用个人或共享账号。** 仅在获得明确授权、有可丢弃的独立测试账号时启用。控制面和 worker 均需显式设置 `ALVAREZ_OSWORLD_DRIVE_SETTINGS_DIR` 指向受保护、仓库外的专用目录，包含 `google/settings.json` 和 `googledrive/settings.yml`；按固定 checkout 的模板准备，PyDrive 的客户端配置及授权文件使用绝对路径，预先完成独立授权。不要在日志、仓库或命令行中传递账号密钥。同一测试账号不能并发运行。清单可见仅表示配置文件存在，不验证登录或 API 权限。没有授权时不要启动全量集。
