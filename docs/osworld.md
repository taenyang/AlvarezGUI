# OSWorld 桌面评测

## 官方 OSWorld V2.1（待正式节点验收）

唯一新增入口 `osworld-v2.1-eval`（108 题），与下文教师数据的 V2 批次无关。`osworld:v2_1/054` 等仅供评测。官方 `test_v2_offline_no_internet.json` 的 82 题和其余 26 题分别固定到 `offline` / `online` 私有队列，均不进入 V1 公共队列；缺节点时不借位，重试不换组。网络组是调度限制，不会替节点建立网络隔离。按机器实际出口、素材和内部服务逐题核验，只向调度器声明已验收的题。开始评测前，控制面按 READY 节点验收清单检查请求覆盖，缺题返回 409。

运行中租约过期时，V2.1 不能在新桌面上续接旧的动作、阶段和问答。过期尝试按基础设施错误保留，未判分；由既有评测重试机制按相同版本、题目、种子与预算创建新 episode，从第 0 步开始。其他后端和 V1 任务仍按原方式重排。此规则不改变未取得租约时的分配超时处理。

1. 从 `xlang-ai/OSWorld-V2` 导出 `osworld-v2.1`（`3d778a3c9a34a079316f70df023b166700445792`），不要使用 main。以下在平台仓库根执行，导出目录应为空；不要修改现有 V1 checkout 或向仓库提交题目和资源。

   ```bash
   root="$PWD/var/osworld-v21/release"
   mkdir -p "$root"
   git -C ../OSWorld-V2 archive osworld-v2.1 | tar -x -C "$root"
   .venv/bin/python scripts/check_osworld_v2.py "$root" --code-only
   ```

2. 在独立 Worker 环境安装平台和该发布版依赖，使用官方 `scripts/tools/download_osworld_v2_{tasks,assets}.py --benchmark-release osworld-v2.1` 分别获取授权数据。按 `benchmark_releases/osworld-v2.1.json` 核对 gated 素材提交、Ubuntu x86 归档及 Docker digest。任务放在 `$root/evaluation_examples/task_class/`，匹配 `OSWorld-web@osworld-v2.1`，配置 GitLab、用户模拟器和判分服务。节点需使用独立 ID、端口段、数据目录，使用 `/home` 下的 HOME、缓存及临时目录。以下环境变量只给 V2.1 的 Worker 进程，不沿用 V1 模板、代理或素材配置：

   ```bash
   export ALVAREZ_SERVER_MODE=worker ALVAREZ_RUNTIME_BACKEND=osworld
   export ALVAREZ_OSWORLD_V21_ROOT="$root" ALVAREZ_OSWORLD_EVAL_TIMING=reference
   export OSWORLD_FILE_BASE_URL="$root/cache/osworld_v2_assets"
   export ALVAREZ_OSWORLD_IMAGE=happysixd/osworld-docker@sha256:0e6497a9295647cf05bf2b2af522fdd79bdeba2737595259cab310a3bcf6baa9
   export ALVAREZ_OSWORLD_VM_IMAGE=/home/github/osworld-vm/v2.1/osworld-v2-ubuntu-x86.qcow2
   # 在联网准备机获取固定版本的公开文件元数据，不下载受限内容。
   # 将 ${OSWORLD_FILE_BASE_URL}.index.json 连同素材目录分发到每个节点。
   .venv/bin/python scripts/check_osworld_v2.py "$root" --fetch-asset-index
   # 另设 WEBSITE_HOST_SUFFIX 为本次部署的站点后缀。Worker 启动时校验解压磁盘的 SHA256；
   # 若同目录有原始 .zip，静态预检还会校验官方归档摘要及其内磁盘。
   .venv/bin/python scripts/check_osworld_v2.py "$root" --vm-dir /home/github/osworld-vm/v2.1
   # 在独立测试端口、可重置的模拟网站环境执行；启动 VM，不请求模型和平台队列。
   .venv/bin/python scripts/check_osworld_v2.py "$root" --smoke 054
   ```

   用 `docker save/load` 分发时，隔离守护进程可能不保留仓库摘要别名。仅在准备机已按上面的发布摘要确认镜像、分发后已核验归档的情况下，可将 `ALVAREZ_OSWORLD_IMAGE` 设为对应的完整配置 ID `sha256:fe8d9a5e5ad6c593d059887ea2c790481b3f32dd42fa961f2441cdbbe2c70cf4`。两种入口都会检查本机 `docker image inspect` 的 ID 和 `linux/amd64`；不接受短 ID 或标签，不自动切换镜像。

3. 静态检查不证明素材齐全或网络可用。冒烟只检查 reset、截图、WAIT、判分和销毁，不能代替逐题首帧、正负例、阶段交互和网站并发重置验收。验收后由运维维护 `ALVAREZ_OSWORLD_V21_ACCEPTANCE` 指向的 JSON（以下仅为格式示例，不是实际验收结论）：

   ```json
   {"node_id":"example-worker","lane":"offline","tasks":["054"],"commit":"3d778a3c9a34a079316f70df023b166700445792","assets_commit":"384b3834faba5700a7b589e6cc181490c9808949"}
   ```

4. 逐节点核验控制面、Worker、模型服务代码及协议再启用。平台管理 Docker/KVM 和仅回环可访问的端口，官方 `DesktopEnv` 连接现有 VM，使用官方 setup、step、evaluate；以平台截图轨迹替代视频，不使用 V1 快照。默认每阶段 200 步，最多 500；同一 VM 切阶段时清空历史、记忆和问答。仅在 V2.1 的 `desktop-tool-v7` 上增加 `ask_user`，提问消耗一步，回复加入当前阶段后续提示。其他动作协议不会自动提问。正式均分要求 108 题全部 trial 均有判分；子集或未判齐时仅报告诊断数据。流式交互、动态任务和与官方 Runner 的实机一致性须另验。

### V2.1 评测辅助边界

- `desktop-tool-v7` 是带框架的 GUI Agent，不是纯截图裸模型。提供官方当前阶段指令、未标注的当前帧、最多 16 步本阶段历史、模型自己更新的工作记忆，以及最多两张标出历史动作位置的旧截图。提示词要求自查、失败恢复和结束核验；工具语法约束模型输出。标记不提供下一步目标，历史结果是模型自己的判断。
- `ask_user` 仅在 V2.1 桌面 V7 中可用，由模型主动调用并消耗一步。官方模拟用户可能提供任务信息，问答在本阶段持续回填，不是框架主动提问。跨模型比较需披露该能力、历史和提示是否一致。格式非法不追加纠错提示；推理服务不可用和环境错误的重试与策略失败分开记录。
- 调试探针用 Playwright 检查页面，但检查结果不送模型。官方判分器可能在结束后操作桌面，如 004、029 尝试保存，054 在特定条件下尝试导出。按官方规则保留原分；不能据此推断模型独立做完了所有收尾动作。阶段切换时不把分项得分和检查结果写入提示。

### V2.1 批量实机诊断（默认离线，不提交模型评测）

`check_osworld_v2_batch.py` 仅用于独立 Linux/KVM 验收机。需要 `unshare`、`ip`、可用的 `/dev/kvm`、V2.1 专用虚拟环境和从固定 Docker 镜像取得的 x86_64 QEMU `usr/`（含动态加载器、库、模块及固件）。使用独立网络和 PID 命名空间，每题新建一次性系统盘。默认不启用模拟网站、代理或模型服务；`--sites-dir` 只启用隔离网站。它不能替代正式 Docker Worker 验收。仅传入已审计的、无外部依赖且素材齐全的官方免互联网题号；这里只检查本题目录的素材，不能证明共享依赖可用。正式 Worker 仍要求完整快照。

```bash
# 从平台仓库根执行，base、虚拟环境和磁盘均在 /home。
base="$PWD/var/osworld-v21"
export TMPDIR="$base/tmp" TMP="$base/tmp" TEMP="$base/tmp" XDG_CACHE_HOME="$base/cache"
PYTHONPATH="$PWD/src" "$base/.venv/bin/python" scripts/check_osworld_v2_batch.py "$base/release" \
  --disk /home/github/osworld-vm/v2.1/osworld-v2-ubuntu-x86.qcow2 --usr "$base/qemu/usr" \
  --output "$base/check-local" --tasks 001 004 049 --jobs 3 --timeout 750
```

每次仅汇总本次请求的题号，见 `summary.json`；每题目录下的 `latest.json` 指向最近一次尝试，保留独立日志和首帧。相同代码及 QEMU 指纹下，重跑跳过 `complete` 与 `review`，重试失败题。若改变运行依赖或要复查已完成题，请换输出目录。`complete` 仅表示单步 WAIT 返回终态 0，`review` 表示非零初始分或尚有后续阶段；任何复核项或失败均使进程退出码为 1。不得据此自动签发节点验收清单或调整模型分数。

#### 联网与软件依赖诊断

联网题单独执行，在上例增加 `--online-proxy "$OW21_HTTP_PROXY"`，使用明确指定的无凭据 `http://host:port` 上游和独立的 `--output "$base/batch-online-批次名"`。禁止在命令行填入认证信息。宿主只对 `osworld_v21_online.PUBLIC` 列出的公网主机提供 HTTPS CONNECT，来宾无直连出口；固定 `online` 题号，不允许 `--offline-compat` 或离线网站镜像。设有模拟站点的题还须加 `--sites-dir "$base/isolated-web"`。这不是给模型开放的通用网络。更换探针代码前要等旧批次全部子进程启动且完成，避免挂起的任务加载另一版本。

- 仅联网 016、036、039 可另开批次使用 `--mirror-site-images`，同时传 `--online-proxy` 与 `--sites-dir`。仅在本地模拟站点的 GET 展示响应中匹配已校验的官方图片，不镜像公网目标页，不能用离线的 `--mirror-images` 代替。`online-https-v8-site-images` 的基础字段见下文；v9 增加 CareerLink `/api/linkedin/bootstrap` 的 `currentUser.banner`、`posts[].image` 和 Studio `/api/streamview/bootstrap` 的视频缩略图、评论及回复头像。v10 允许 Studio 缩略图按 `img.youtube.com` 原始 HTTPS 完整 URL 摘要匹配同域唯一文件。不改视频、帖子正文、附件、写入或状态接口。
- 台账将 `missing_remote_images` 与 `missing_images`（含本地、远程）分列；`hidden_broken_logo` 只标识 Studio 原版加载失败后自行隐藏的 `/youtube_studio_logo.png`，仍计缺图，不替换图标。`public_tab_status` 只记录预期域名和就绪、加载中、浏览器错误、访问错误、验证页、正文过短或未找到目标等类别；与 `public_tabs` 布尔检查不一致时不取分。历史未记录项留空。
- 联网诊断来宾每次新启动都要验证 TLS 和 204。009、011、017、033、036、041、074、075 还通过 CDP 读取已打开的公网标签页，检查目标主机、加载状态、可见文本与常见错误页，不操作页面，不保存正文。074 的第一个网址有 301 到 `osworld-v1.xlang.ai`。这些检查不能证明可完成任务。诊断遇到页面未就绪、缺证据、打开超时或缺图保留复核状态。
- 正式 `online` Worker 对上述 8 题在官方初始化后、首次策略调用前复用只读页面检查。缺少目标页、验证页、访问错误、浏览器错误、仍在加载、正文过短或检查本身失败都按环境分配失败处理，不记零分。074 的两个目标都要通过；075 还要求视口内可见至少 320×200 的画布，这只是保守的就绪条件，不能证明设计内容正确。错误摘要不含实际页面正文、完整 URL 或浏览器异常详情。未注册的诊断探针保留原 WAIT 口径。
- 006 保持原 Calc 文档，改异步启动并等到指定窗口。086 仅替换三站 npm 安装，校验 `guest-086.tar.gz`，检查原站三个端口和输入文件。037 使用基盘可用的 LaTeX Workshop 9.17.0（Open VSX SHA256）和 `tex-jammy.tar`，检查项目、扩展、latexmk、pdflatex 和 bibtex，不代编译或代查文献。
- 023 用 `ThisisXXZ/ROBOX@d9f6164cd23996d838b20394572a696bb967f78e` 的 `ROBOX.tar.gz`，保留原始 Miniconda 安装和来宾占位文件，不创建任务要求的环境。033 用 `ThisisXXZ/LIBERO@36cca4b242a957079753977935fccddd3cc185e0` 的 `LIBERO33.tar.gz` 和 `guest-033.tar`。064 是不同来源的离线题，单独用 `--offline-compat --tasks 064`，仅在本地探针加载 `Lifelong-Robot-Learning/LIBERO@8f1084e3132a39270c3a13ebe37270a43ece2a01` 的 `LIBERO64.tar.gz`、`mesa-jammy.tar` 和只读 `guest-064.tar`。归档提供固定源码树而非完整 Git 历史。保留官方配置、安装后版本检查、可信运行时和判分流程。
- 所有附加包放在 `$base/release/cache`，不混入官方素材清单。源码归档从对应提交的 GitHub codeload 获取，来宾 Python 包按 PyPI 文件 SHA256 复核，Ubuntu 包以基盘 APT `Filename/Size/SHA256` 为准。本机 `$base/app6/{033,064,tex,mesa}.lock` 存清单；Python 包按文件名字典序、deb 按仓库路径字典序，以文件名为成员名，按下文 FreeCAD 的 USTAR 方法打包。主机和来宾均校验包摘要。适配只用于本机 WAIT，不启用生产 Worker。

#### 逐题台账

从平台仓库根执行 `.venv/bin/python scripts/report_osworld_v2.py var/osworld-v21`。脚本验证发布指纹和任务文件，在不导入任务类的前提下分析网站、模拟用户、模型判分、磁盘和判分收尾操作；同时按官方索引逐文件核对本地素材。`grader_signals` 仅表示源码中的保存、导出和后处理线索，不代表实际触发或自动完成。网站列表可能漏掉动态拼接的依赖。`assets=0` 不代表不依赖共享文件。

- `inventory/tasks.csv` 每题一行，主视图按结果文件修改时间取最近一次默认内存的诊断，保留 `profile`；旧记录未显式写内存时按当时默认的 4 GiB 处理。未检查图片与检查后缺图 0 张分开显示。迁移证据目录时保留时间戳。
- `inventory/report.json` 保留每次尝试和各配置最近一次的结果，`--memory-gib 8` 仅作单独对照。`legacy` 是早期非严格批次，`standalone` 是单题探针，`strict`、`isolated-web-v1` 与 `offline-setup-*` 分开记录。不得把兼容模式的零分当作严格模式验收通过。
- `wait_zero` 仅表示 WAIT 负例分数为零，`review` 表示需要复核，`error` 和 `invalid_evidence` 不计分，`not_probed` 表示没有已落盘的实机结果。表格不是节点上线清单，不用于推理、训练或汇总模型成绩。

#### 本地复核分级（不改变分数或验收状态）

`inventory/tasks.csv` 增加 `review_priority`、`review_category`、`review_origin`、`initial_credit`；`inventory/report.json` 的 `reviews` 以题号为键，`summary.review_priorities` 按主因去重。仅对 `review` 分级，缺判分服务的无分题另列。优先级是排查顺序，不是是否可计分。`review_origin` 表示证据来源，不推断一定是上游或平台责任。

- P1：公网目标未验证、教程播放器未就绪、本地镜像交付问题或其他无法排除的异常。011、075 的 `public_canvas`、`public_frame` 只检查视口内至少 320×200 的可见元素；`public_access_notice` 是访问错误文字标记。只读、不跨域访问框架内容，不凭画布存在放行。015 的 `tutorial_card=visible` 表示匹配该视频的唯一标题及缩略图卡片在前台首页中可见，缩略图已加载且中心点命中；不能证明点击或播放成功。
- 029 若缺活动卡片图片，归 `event_image_check`（P1）：页面图片加载本身是清单检查项，不能按普通装饰图处理。既不能用替代图修复原站刻意设置的失效链接，也不能据 WAIT 确定其他外部图片原本能否加载或实际会否失分。
- P2：外部来源缺图、混合失效域名、来源未定或非零基准分；需结合任务判断影响。`identity_images` 只在缺图均为头像或工作区图标、来源为 Picsum/RandomUser 时使用；`labeled_search_images` 指搜索卡片的图片未加载，但链接中有同名渲染标题。只观察初始页，不证明任务全流程可用。P3：只缺已隐藏的本地标志，或仅缺空地址图。所有原始 `reason` 均保留，P3 也不自动通过。
- `initial_credit` 只读当前输出目录下、同一发布版本和同一次实测的 `initial-audit.json`。本次尝试改变后不得使用旧归因，先复算再重建台账。015 同时有播放器和非零分异常时归为 P1，分项单独保留。

#### 缺图与非零初始分复核

- 新批次在同一份 DOM 快照里统计缺图及其来源。`missing_sources` 汇总 `missingSources`，按页面元素数计，不是不同文件数。`empty` 表示未提供有效 src，`local_or_inline` 是本地或内联，`mirror` 是本地镜像路径，`indexed` 是官方共享图地址或精确匹配同域完整 URL 摘要的唯一条目。`picsum`、`unsplash`、`youtube` 表示相应地址未找到唯一精确匹配，`randomuser`、`invalid_domain`、`other` 分别标识其他来源。仅分类，不请求外网，不在台账中记录原始 URL。旧批次未采集时留空；有分类时逐页核对总数。来源不影响缺图判定。
- 新批次 `missing_roles` 在同一次 DOM 取样中按组件统计。头像、工作区图标、带文字的搜索卡片、活动卡片和横幅分别计数；未识别则记 `unknown`。不保存标题、用户身份、URL 或页面正文。角色和来源为两份独立汇总，均需逐页与缺图总数一致，不据此推断每张图片的来源与角色配对。
- 029 额外校验首帧后的清单摘要是否匹配已验证的官方输入（`checklist_input_verified`），并记录 WAIT 后、判分后、官方实际评分缓存的摘要；三段比较与 015 同口径。文件相同只能证明字节未变，不能证明没有按下保存键。`grader_signals` 静态检查沿同模块直接函数和 `self` 方法调用追踪 `run_postconfig`、保存及尝试导出等信号，不执行任务代码，不能证明分支已触发或文件已改写。
- 015、076、092 在首帧之后、WAIT 之前和官方评分返回后分别读取指定文件 SHA256，`baseline_file` 记录是否变化。015 还记录首帧时的播放器路由类别 `player_route`，不跳转。新证据用 `--tasks 015 --sites-dir "$base/isolated-web" --mirror-streams` 和 `--tasks 076 092` 分批采集，按上文使用不同的全新输出目录。
- 在独立发布版环境运行 `PYTHONPATH="$PWD/src" unshare --net -- "$base/.venv/bin/python" scripts/check_osworld_v21_initial.py "$base"`。脚本校验发布版、任务、素材及最近一次默认内存实测记录。015 和 076 的来宾文件必须与官方输入完全相同；前者调用原版文档指标，后者按原版分项和权重复算。092 检查来宾原有模板摘要未变，并要求本次官方日志仅有演示稿存在项得分。仅输出归因，不能替代实机成绩或用于扣除初始分。历史未记录摘要或模型调用数的批次不满足此检查。

- 默认严格复算要求文件始终未变。若 015 出现判分期改写，只有在新批次已采集三时点摘要和评分缓存证据后，才能显式加 `--include-grade-change` 单列。要求 WAIT 前和判分前都等于官方输入，评分器的结果副本等于判分后文件，参考副本等于已校验官方参考文档；评分器副本结构成立且无拟合图，原始输入单独复算。输出 `unchanged=false`、`change_stage=grading` 和 `component_basis=original_input`，不能据此声称改写前后文档内容相同。先将自检输出写到新文件，成功后再更新 `inventory/initial-audit.json`，不能用失败输出覆盖已有证据。

#### 非零 WAIT 的局部正例（不计入台账）

`PYTHONPATH="$PWD/src" unshare --net -- "$base/.venv/bin/python" scripts/check_osworld_v21_positive.py "$base"` 用原始材料构造小范围编辑，调用固定版本的官方分项函数。015 根据两份相同砝码的已知受力补齐其余六个力值；076 按第六页备注将预算表全部左对齐，检查其他各页和备注的分数不变；092 用指令中的文字和深色背景制作空白对照与单页演示稿。报告中的 076 是**未加权**分项，092 只测演示稿正文和背景，不含文件存在分、Blender 或视频。参考文档仅交给评分器，不用作提交物。

独立来宾模式只允许 015、076、092。先按正常流程初始化、留存首帧，确认目标路径的初始状态，再上传上述局部正例、检查来宾文件摘要，调用原版判分并回收。不会运行策略或执行 WAIT；不测 GUI 编辑技能。只写 `positive.json`，不写 `result.json`，不能当作 Worker 验收清单或真实成绩。

015 专项要求初始路由为首页、卡片唯一且可见、视频首尾 Range 正确。仅在本次一次性浏览器会话中点击卡片和播放器，验证同源指定视频播放至少 1 秒且帧数大于 1。播放后关闭原稿、上传并重新打开局部编辑稿；官方保存可能重写文件，因此还要核验判分缓存与判分后文件相同、受力列逐格一致。此检查不会更改初始路由或清除 WAIT 台账的复核标记。

```bash
out="$base/positive-$(date +%Y%m%d-%H%M%S)"
mkdir -m 700 "$out" || exit 1
for t in 015 076 092; do
  PYTHONPATH="$PWD/src" "$base/.venv/bin/python" scripts/check_osworld_v21_docker.py "$base" \
    --disk /home/github/osworld-vm/v2.1/osworld-v2-ubuntu-x86.qcow2 \
    --task "$t" --positive --output "$out/$t" || exit 1
done
```

#### 判分期间文件变化（仅本地 WAIT 诊断）

按上方 KVM 命令分两批追加 `--trace-grading --tasks 003 004 053 054` 与 `--trace-grading --offline-compat --tasks 061`，分别使用全新的 `--output` 目录。061 仍需已校验的 Darktable 安装包。此选项不与联网、站点或模型判分共用，不植入操作，不改官方判分逻辑。`grade_calls` 仅在 `finish_at_step_limit` 内记录官方评分、后处理、命令执行及特定导出函数的 Python 入口次数，不代表命令执行成功。未开启取样的历史批次相应字段留空。

- 对固定目标分别在 WAIT 前、WAIT 后且判分前、判分返回后读取 SHA256，再比对官方本次实际取回的缓存副本。`grade_input_verified` 对 003、004 检查首份文件是否匹配已校验的原始 PPTX。`grade_effect` 比较判分前后两个时点，`absent` 仅表示两次均无目标，不排除曾产生临时文件。`grade_cache=matches` 表示判分后文件与评分缓存字节相同。
- `grade_copy_check` 对缓存只做只读检查。`text_equal` 指按幻灯片 XML 成员名和段落次序拼接文字片段后相等，不能证明版式、图形、备注或其他元数据未变。`frame_decoded` 只证明视频第一帧可读，`image_decoded` 只证明 JPEG 能解码。结果不含文件内容。
- 本地复核把判分期新建并取回的目标标 P1，把经输入核验、判分期改写并取回的原稿标 P2。保留官方分数；不能把文件存在归因给模型，也不能据此推断正例完成度。比较不同批次时，按尝试证据路径核对 `grade_trace`，不把未监测当作无副作用。

- `slide_changes` 按 `presentation.xml` 及其关系文件中的播放顺序比较，不按压缩包顺序或部件名配对。只保留各类页数。`exact` 为同一页逐段拼接的文字相同，`empty_paragraphs` 仅增删空段，`normalized` 为 NFC 和空白归一后相同。其余分类用于区分重排、段落边界、符号等；`other_text` 不等于已经证实语义变化。004 可另记录 `locked_text_changes` 和 `mutable_text_changes`：在官方判分返回后用该版本的原生提取函数分别对原稿和缓存副本比较，不重跑评分。未检查时留空。

#### 私有 Docker/KVM 单题冒烟（不签发验收）

`PYTHONPATH="$PWD/src" "$base/.venv/bin/python" scripts/check_osworld_v21_docker.py "$base" --disk /home/github/osworld-vm/v2.1/osworld-v2-ubuntu-x86.qcow2 --output "$base/docker-smoke-new"`。默认 001，可用 `--task` 选择 `scripts/check_osworld_v21_docker.py` 的 `DESKTOP_TASKS`、`WEB_TASKS`、`APP_TASKS` 或 `HOSTED_PROFILES` 中的离线题；每次必须使用全新输出目录。003、004、053、054 启用判分期取样，076 使用原始任务要求的 60 GiB 虚拟根盘。实际挂载的根文件系统与虚拟盘分别计量：未请求扩容的 50 GiB 基盘不要求文件系统占满虚拟盘。需要本机 `$base/docker-v21/runtime.tar`，旁边的 `runtime.json` 记录发布镜像引用、linux/amd64 配置 ID、归档摘要与层数。此包使用只读本地镜像层及其 tar-split 元数据，逐层核验解压摘要后按固定顺序封装，非任意 `docker save` 包；探针同时固定归档 SHA256 和导入后的配置 ID。

新建独立网络、PID 和挂载命名空间，守护进程仅在该网络内启用 Docker 网桥，无默认路由。容器只读挂载 Ubuntu 基盘、使用 `/dev/kvm`，仅向私有回环发布三个端口（082 额外发布 3000）；使用平台 `OsworldV21Runtime` 和官方 `DesktopEnv`，核验首帧、模型入口计数、终态、匿名卷和临时目录回收。证据独立于 `batch-*` 台账，不能作为完整 Worker、网站、联网或判分服务验收。

- 视频组：`--task 015`、`050`、`056`、`058`、`060` 自动启用下文的按题视频及图片镜像。报告按题去重，`verified_ranges` 按每个视频首尾两段计，不按页面请求次数计。050 的文章站点只检查服务和下载响应头，不把未打开的文章标签当成缺失。015 的 `document` 独立比较评分器实际取回副本与原稿、判分后文件；即使分数相同也不能假设三个文件一致。
- 离线安装组：`APP_TASKS` 共 16 题，私有 Docker 探针按题自动选用 `offline-setup-v15`，仅 064 使用独立的 `offline-libero-v3`。不改变生产 Worker。061、064、093 分别只额外挂载已校验的 Darktable SquashFS、LIBERO 依赖包、KDE Snap，容器挂载与来宾设备均只读。030、061、064 显式申请 50 GiB，047 申请 60 GiB，107 申请 80 GiB；093 原任务没有容量请求，仅离线安装阶段将根文件系统扩至现有 50 GiB 盘容量，`requested_gib` 仍为空。以上均核对扩容后的实际挂载容量。
- 外层探针看门狗默认 900 秒，093、107 和托管组五题为 1800 秒，覆盖校验、启动、原有 setup 重试及销毁；不改变来宾命令时限、WAIT 步数或评分规则。外层超时只记录 `TimeoutExpired` 和时限，不保留分数，也不推断容器与卷已通过正常回收检查。
- 002、022、024、029、089 检查来宾本地页面，不启用站点镜像。002 记录课程数，022 记录六站及本地、站点 PDF 数量，089 核对两个参考 PNG。029 核对已验证的初始清单摘要，分别比较 WAIT 前后、判分前后和评分缓存副本；保留失效外链及缺图复核，不用判分后文件补齐缓存。030 检查项目依赖及两个编辑器；其余图形应用按题核验版本或窗口，064 单独检查安装流程。报告同时列出 KVM 和 Docker 的配置名，不同版本只能对照观测；单步 WAIT 不验证正例。

#### 私有 Docker 托管组（五题各用独立目录）

- 026（GitLab、TeamChat）、057（Overleaf）、072（Overleaf、TeamChat、WandB）在每题私有命名空间内只启动一个守护进程，托管容器和来宾容器由它共同管理。MongoDB、Redis 只监听该命名空间的回环。来宾启动前和销毁后分别核对 `services_before`、`services_after` 中运行的服务名，再关闭站点，最后核对容器和卷是否清空。不同题不共用守护进程或数据库。057 要求 80 GiB 根盘。只有 026、072 启用官方图片镜像，缺图照常标记复核。
- 081 使用独立的 Overleaf Collab 编译器；`compiler_pdf_verified` 仅说明独立样例成功生成 PDF，不是任务项目的编译结果。
- 082 在 100 GiB 来宾中使用只读 `guest-082.tar`，核验四个来宾镜像及官方 Compose 启动后的健康状态。外层私有网桥指定 `10.82.0.1/24`，与内层 Docker 常用网段和官方 Compose 网络分开；仅本题在私有回环额外发布 `127.0.0.1:3000`，并验证 MailHub 与来宾 `localhost:3000` 模拟控制台两个页面。`aws_outer_gateway`、`aws_loopback_port`、`readonly_media`、`guest_aws_verified` 均为必需证据。不连接真实 AWS。

#### 私有 Docker 联网题（与离线台账分开）

26 个 `ONLINE_TASKS` 只能显式指定 `--online-setup` 或 `--online`，输出在 `$base/online-*/<三位题号>/`。不允许与离线模式、共享槽位或独立判分混用。以下两种模式均使用新的隔离来宾，保留官方 60 秒等待、首帧摘要和销毁检查。代理监听本次私有 Docker 网桥的实际网关地址，不使用裸 KVM 的 `10.0.2.2`。016、036、039 可指定 `--mirror-site-images`，只用于本地模拟站点。041 单独启动 GitLab，要求来宾前后服务名一致。023 请求 32 GiB，但不缩小 50 GiB 基盘，分别验证实际虚拟盘和挂载容量。

- `--online-setup` 不建上游连接，来宾向本地拒绝服务发起 `probe.invalid` CONNECT 并核验 403。初始化后只检查已有页面和依赖，不执行 WAIT、模型调用或判分。`setup.json` 中 `setup_observed` 只说明已取得首帧并完成检查，公网标签页的缺失和超时照实保留，不表示联网成功。没有 `result.json` 或分数。
- `--online` 仅用于已获准联网的独立诊断；须给父进程显式配置 `OW21_HTTP_PROXY`，不从全局代理自动回退。无认证代理可用 `http://host:port` 或 `https://host:port`。需要 Basic 认证时只接受 HTTPS 上游，由凭据管理器同时注入 `OW21_PROXY_USERNAME` 和 `OW21_PROXY_PASSWORD`；不要在 URL、命令行或日志中填写凭据。上游 TLS 校验证书链及主机名；未指定信任库且 Python 默认 CA 列表为空时尝试系统 CA 包。认证头仅由父进程在已验证的代理 TLS 连接内添加，子进程和来宾不继承认证配置。此功能仅适用于 Docker 入口，裸 KVM 的 `--online-proxy` 仍仅接受无认证 HTTP URL。父进程通过独立 Unix 套接字提供上文白名单 CONNECT，来宾核验真实 TLS/204 后才执行单步 WAIT。`result.json` 仅与同组 KVM 记录对照，不向离线台账补位。公网目标未就绪、缺图、页面打开超时仍为复核项。两种模式不得共用题目目录。

075 的 Docker `--online` 诊断单独标记 `online-https-v12-figma-static`。只在该题对应的独立网关允许 `static.figma.com:443`，用于 Figma 动态脚本、字体和设计数据；不放开通配域名，不改变其他题、断网初始化或裸 KVM。新配置下，即使正文就绪，没有可见画布也保留复核。历史 `online-https-v11` 报告按原口径读取。正式 Worker 的出口需独立配置与验收，不能沿用诊断通过结论。

```bash
# 例：016 只做断网初始化。每题单独指定；批次目录事先建好。
out="$base/online-setup-new"
mkdir -m 700 "$out"
PYTHONPATH="$PWD/src" "$base/.venv/bin/python" scripts/check_osworld_v21_docker.py "$base" \
  --disk /home/github/osworld-vm/v2.1/osworld-v2-ubuntu-x86.qcow2 --output "$out/016" \
  --task 016 --online-setup --mirror-site-images
# 批次全部结束后，按模式读取；未运行的题为 not_probed，证据不足为 unverified。
PYTHONPATH="$PWD/src" .venv/bin/python scripts/report_osworld_v21_online.py "$out" --online-setup
```

**26 题联网 WAIT 批次**：在项目根目录的交互终端使用以下命令；`--gap` 隐藏输入账号和密码。仅当当前终端已通过安全渠道注入指定 GAP HTTPS 入口的 `https_proxy` 时，可改用 `--gap-env`。两者均不传时只使用上述 `OW21_*` 专用配置。不要把密码写入命令或仓库。`no_proxy` 不改变来宾白名单或开启直连。

```bash
base="$PWD/var/osworld-v21"
HOME="$base" TMPDIR="$base/tmp" TMP="$base/tmp" TEMP="$base/tmp" XDG_CACHE_HOME="$base/cache" \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src" "$base/.venv/bin/python" \
  scripts/run_osworld_v21_online.py "$base" --gap --jobs 5
```

加 `--preflight-only` 只验证代理 CONNECT、目标 TLS 与 HTTP 204，不启动来宾。完整模式先预检，再单独运行 009；仅在其判分证据有效、公网页就绪且未出现页面打开超时后，才继续其余 25 题，016/036/039 自动启用模拟站图片镜像。报告写入全新 `$base/online-live-<时间>/report.json`，`review` 仅表示有分且待复核。此入口不运行离线组或模型判分组。

复测使用全新的同级目录；汇总时按执行先后追加 `--retry "$base/online-setup-B"` 等目录。同题取最后一次尝试，早期记录列入 `previous`，不因最新记录失败而回退。`--online-setup` 报告的 `measured` 恒为 0，禁止将它当作联网 WAIT 成绩。

#### 私有队列证据复算（仅诊断）

在仓库根执行 `PYTHONPATH="$PWD/src" .venv/bin/python scripts/report_osworld_v21_queue.py <批次一-preflight.json> <批次二-preflight.json> ...`。显式选取在私有服务和真实来宾中执行固定 `ask_user`、`wait` 两步的多槽格式报告；不可传入单题旧格式、失败记录或模型评测结果。重试只选一份成功证据，失败原件另存。同题重复、跨联网分组、来宾/容器复用、未完成判分、队列或资源未正常回收会拒绝合并。仅核对记录，不重新连接对象存储或证明记录的来源。

默认只接受离线 82 题的报告。加 `--online` 时仅接收同一出口、每份一个联网任务的队列报告，核对来宾 HTTPS、私有网桥、公开标签页、适配安装与模拟站点；`agent:8891` 与 `GAP:8893` 必须分开复算。网络受阻、未判分、仅初始化或 WAIT 报告不能用来补位。`not_probed` 表示所选报告中没有覆盖的本组题目（离线 82、联网 26），不是从未尝试的题目。`review_signals` 仅来自本次报告可见的非零诊断分、页面未就绪、缺图和播放器状态；不清除既有 WAIT 台账的判分副作用、文件传输等复核标记。严格、离线安装和网站组逐题保留 `profile`。结果不可作为正式验收清单、覆盖心跳或模型成绩。

离线角色组（16 题 Judge、5 题模拟用户）每份报告只允许一个任务。`role_deliveries` 是实际交付次数，不是得分。模拟用户要求恰好交付一次且核对下一步问答回填；035、077、079、087、090 的固定两步探针必须有判分交付，且每份回复均通过格式检查。其他 Judge 题可能在调用前结束判分，交付 0 次只证明角色就绪与正常释放，不能作为模型判分实测。角色启动失败、请求异常或未回收均不能纳入成功批次。

#### Docker 离线逐题台账（与 KVM 分开）

从仓库根运行 `PYTHONPATH="$PWD/src" .venv/bin/python scripts/inventory_osworld_v21_docker.py "$base"`。输入为 `inventory/report.json` 和 `$base/docker-*/result.json` 或 `$base/docker-*/*/result.json`，只扫描这两层，不进入容器写层。生成独立的 `docker-inventory/tasks.csv` 和 `docker-inventory/report.json`，不写原 KVM 台账。请在批次全部销毁后汇总，迁移证据时保留结果文件时间戳。

- 固定 82 道离线题，每题按主依赖归入普通桌面、模拟网站、专用托管站点、离线安装或独立判分服务。`needs_judge` 和 `not_probed` 都没有 Docker 分数。`review` 表示有判分但仍需复核，不能等同于任务或 Worker 通过。
- 单题与共享守护进程分别复用各自的证据检查，保留 `scope`；按 `result.json` 修改时间取最近一次诊断，不挑最好分。故障演练中的预期中断单列 `interrupted`，不算 WAIT。失败尝试不补零；历史缺少磁盘证据、未完成的共享组及校验异常在 `rejected` 中列明。`status.json`、启动前失败日志及尚无最终结果的目录不作为判分证据。
- `same_wait` 只比较同一题两端的 WAIT 数值；`same_profile` 仅标识配置名是否相同，`same_status` 单列复核状态。早期 `legacy`、`standalone` 和旧版兼容配置不能替代同协议复测。没有比较像素是否相同，也不由负例推断正例可评分。

- 网站组 `checked_pages` 是核验的页面类别数，`site_images` 记录各页的缺图和镜像计数。`same_missing_images`、`same_missing_sources`、`same_missing_roles` 仅在两端均记录相应字段时比较，空白不等于一致。页面打开超时即使最终可见也保留复核；共享日志不能定位到单个槽位时整组标记。091 要求 60 GiB 根盘，098 必须同时有 VisaApplication 和本地教程页。`PLAIN_SITES` 的 9 题不启用镜像，仍使用官方图片索引做只读来源分类。
- 005 默认沿用官方启动顺序。仅诊断时可指定 `--task 005 --claim-ready` 和新的输出目录：在官方唯一的 `google-chrome --new-tab` 命令前，等待本次来宾回环映射的 Chrome 就绪，不增加打开页面的动作、不更改命令参数。单列 `isolated-web-v3-images-chrome-ready` 及 `chrome_ready_ms`；兼容配置取得有效分数不能认定原配置已通过。旧失败记录保留在 `attempts`。

#### 015 判分取件时序（仅私有 Docker）

`--task 015` 在官方判分期间通过 Python 3.12 `sys.monitoring` 记录控制器执行和两次取件的入口、返回相对时间以及取件返回字节的 SHA256。探针不额外请求文件，不插入等待，不保存命令参数或文档正文。`document_evidence` 对新记录要求顺序为执行、结果取件、参考取件，返回摘要分别匹配实际评分缓存和已核验参考文档；旧记录没有时序字段时不推断。`command_return_to_fetch_ms` 是保存命令所在控制器函数返回至结果取件开始的时间，不是应用写盘完成时间；`fetch_duration_ms` 是结果取件函数耗时。评分缓存与判分后文件是否相同单独记录，不用后者替代实际取件证据。

#### Docker 并发与隔离网站诊断

- 同一宿主、同一次开机，在 `$base/docker-组名/题号` 分别并发执行上面的单题命令，同一组不混入之前的尝试。完成后运行 `.venv/bin/python scripts/report_osworld_v21_docker.py "$base/docker-组名" --tasks 076 053 054`。报告核对首帧摘要、官方终态、模型调用、只读基盘、运行条件及清理标记，比较同题本地 KVM 最近一次记录。`review` 表示诊断已判分但仍需复核，单题命令退出 1；失败、缺帧或未清理不得计为并发完成。
- 并发区间从每个容器验证通过算到开始销毁，取所有区间的交集，不代表所有任务同时执行 WAIT。每个进程各用一个私有 Docker 守护进程；比对网络、PID、挂载命名空间、容器 ID、写入层路径摘要和来宾启动 ID 摘要，允许不同命名空间使用相同的三个回环端口。这不是单个共享守护进程多槽位验收。
- 018、031、038 自动使用 `$base/isolated-web` 的本地构建和已核验官方图片。先在仅有回环的私有命名空间启动模拟站点并检查同会话身份保持和新会话隔离，再启动私有 Docker。仅将本次私有网桥网关的 80 端口转发至本次回环 HTTP 路由，路由按模拟站点 Host 白名单分发；来宾通过临时 hosts 和回环 DNS 访问。仅诊断进程使用 `ow21.test`，不设置正式站点后缀。按上例替换 `--tasks 018 031 038` 汇总。页面计数不能证明任务全流程可用。

#### 单守护进程三槽位轮换（仅离线诊断）

在上面的 Docker 单题命令中改用 `--shared-slots`（与 `--task` 互斥），输出选全新目录如 `$base/docker-shared-new`。复算：`.venv/bin/python scripts/report_osworld_v21_docker.py "$base/docker-shared-new" --shared-slots`。此模式与每题独立守护进程的 `--tasks` 报告不混用。

同一个私有 Docker 守护进程、同一个容量为 3 的 `OsworldV21Runtime`，并发启动 001、053、054。001 完成 WAIT、判分并销毁后，076 复用释放的三端口，使用独立的扩容根盘。随后依次结束 076、053、054。每阶段核对存活容器、匿名卷、端口及绑定，要求数量依次为 3→2→3→2→1→0。对每个存活来宾重新请求截图而非复用观测帧，核验启动 ID、容器、写层及卷身份不变，并只读检查该题专属输入存在且其他三题所选输入不存在。截图不要求像素相同，输入抽查不代表所有文件或网络隔离验收。

模型调用计数覆盖整个进程，任务判分串行进行。顶层 `complete` 只表示轮换和清理流程完成，逐题 `review` 与官方 WAIT 分数另列；不写入 `inventory/`，不作为 Worker 上线依据。

#### 单槽位异常退出（仅私有离线 Docker）

启动与复算命令均将 `--shared-slots` 换成 `--recovery`，使用独立新目录。只在本次探针的私有命名空间和 Docker 套接字内，对已验证 ID、只读盘、端口和自动回收设置的 001 容器模拟异常退出。故障发生在首帧就绪后、执行 WAIT 前；要求实时截图报错，不能用缓存帧证明存活。随后由探针显式调用运行时销毁，检查端口及环境映射已释放，再由 076 接替。001 只能记 `interrupted`、无分，不能与普通轮换结果混用。其他槽位照常执行输入抽查、实时截图、WAIT 和判分。该流程不验证生产调度器自动发现故障、自动重试或重新派单。

#### 同一套模拟网站的三槽位轮换

将启动与报告命令的 `--shared-slots` 都换为 `--shared-web`，使用全新目录（如 `$base/docker-shared-web-new`）。同一个守护进程、同一个运行时仅启动一套 MailHub、TeamChat、CloudCRM。先并发初始化 018、031、038，018 判分并销毁后由 028 复用端口，再依次完成 028、031、038。与桌面组一样核对容器、卷、端口、写层、实时截图和来宾启动身份；网站组不使用桌面组的文件抽查。

- 每轮通过现有浏览器标签页检查对应站点的展示接口。比对官方输入中的邮件、频道或客户记录标识集合，要求初始记录全部存在、无重复、无额外记录。018 另允许该题 `time_data` 预置的定时邮件子集，不接受操作触发的邮件或其他题目记录。不修改任务或站点数据、不读取会话凭据、报告不保存标识或正文。
- 实机阶段比对集合，报告只核对已记录的站点、每轮记录数及次数，不能仅靠计数重新证明集合相等。只证明所选集合在取样时未发现串扰，不代表任意写操作、全部状态字段或正式网站部署已验收。

#### Docker 多阶段负例

单题入口 `--task 069` 使用隔离 MailHub 和 Calendar。只执行一次 WAIT，按原始阶段规则在步数上限判分；`phase_probe` 要求 4 个阶段中仅第 1 个实际判分，且得分低于 0.35 后终止。不得通过改分或跳过门槛启动后续阶段。页面缺图仍归 `review`。独立正例 `phase-control-0101-190658/control.json` 在断网来宾的模拟站点使用正常日历和发信接口构造业务结果，通过平台 `ask_user`（本题无模拟器，使用官方默认回复）和 `terminate` 驱动四阶段，逐阶段核对指令、步数边界以及动作、问答重置。该夹具不验证模型 GUI 操作、外部模拟用户、前端自动刷新或消费者端工作记忆，不能计入 WAIT 或正式成绩。

#### 模拟用户与判分服务检查

声明判分角色的正式 Worker 在每次单题或分阶段评分时，分别核对当前执行上下文中官方同步 `generate_text`、`generate_chat` 的调用与有效返回次数。服务异常被上游捕获、空回复或 SDK 的 `[refusal]:` 回复会导致执行失败，不把数值返回当作成绩；未调用模型的正常零分仍保留。计数不保存提示或回复，不验证非空回复是否截断或符合各题格式，不能替代专用网关的交付与格式检查。

正式 `worker_runtime` 在注册前按验收清单读取已校验的任务源文件，检查该子集所需的角色配置。固定版本中 20 题直接导入判分客户端（离线 16、联网 4），6 题声明 LLM 用户（离线 5、联网 1）；023 为脚本模拟，不要求模型。只看 WAIT 有五题调用模型会漏掉完成动作后才触发判分的任务。每种必需角色分别检查下述四个字段，拒绝全局凭据回退、内嵌认证信息的地址和 `synthetic-` 测试密钥。静态检查不证明服务可用或模型判分质量；仍需在对应节点验证真实端点与任务交互。单题冒烟不注册，不执行这项正式启动检查。

从仓库根执行 `PYTHONPATH="$PWD/src" "$base/.venv/bin/python" scripts/check_osworld_v21_services.py "$base/release"`。默认只开临时回环 HTTP 服务，用合成问答和纯色 PNG 检查官方模拟器、重置历史、官方图文判分客户端的请求路由及响应解析。`mode=loopback` 不是模型成绩或真实服务可用证明。该检查不加载任务、截图或判分参考文件，不向实机探针提供任何回答。

仅在准备好的独立服务环境显式加 `--live` 才发送合成请求。须由凭据管理器分别注入 `OSWORLD_USER_SIM_{PROVIDER,MODEL,BASE_URL,API_KEY}` 和 `OSWORLD_EVAL_MODEL_{PROVIDER,NAME,BASE_URL,API_KEY}`，使用 `openai` 或 `openai_compatible` 聊天补全接口、HTTPS 或回环 URL。不要复用其他实验的模型或全局密钥。此检查只测请求链路，不验证具体任务判分质量。

**仅判分服务的预检**：`PYTHONPATH="$PWD/src" "$base/.venv/bin/python" scripts/check_osworld_v21_judge.py "$base/release"`。默认只连本地合成服务；经授权后加 `--live` 只需四项 `OSWORLD_EVAL_MODEL_*` 配置，不需要模拟用户。通过实际判分网关、官方 SDK 和计数器分别检查空匹配列表、红蓝双图编号回复及双图 YES/NO 回复，每类恰好一次有效交付。回环服务只接受固定自造文本及按红、蓝顺序编码的两张测试 PNG。仅使用自造输入，不导入题目，不写实机台账，不能用于补分。预检通过不证明真实任务的判分质量。

**私有 Docker 判分输入检查（不计分）**：035、077、079、087、090 必须显式选择 `--judge-input` 或 `--live-judge`，其余题均禁用这两个选项。035、077、079 自动启用隔离网站和已校验的图片镜像，077 要求 60 GiB 根盘。087、090 不启动站点。输入检查不启动判分网关；官方评分器第一次进入 `generate_text` 后，检查非空文本及预期图像数量，解码图像后即中断，不构造模型请求、不返回答案、不验证后续调用。保留 `input.json`、首帧及诊断日志，不生成 `result.json`，不参与有效判分统计。

```bash
# 在专用本地环境运行，所有目录须为 /home 下的新目录；此处以 035 为例。
out="$base/judge-input-new"
mkdir -m 700 "$out"
PYTHONPATH="$PWD/src" "$base/.venv/bin/python" scripts/check_osworld_v21_docker.py "$base" \
  --disk /home/github/osworld-vm/v2.1/osworld-v2-ubuntu-x86.qcow2 --task 035 --judge-input --output "$out/035"
# 仅当五题在同一批次并行运行、共同区间非空时可做下列联合核验：
PYTHONPATH="$PWD/src" .venv/bin/python scripts/report_osworld_v21_docker.py "$out" --judge-inputs
```

**私有 Docker 实际判分**：仅在下述专用服务获授权、配置齐备且合成预检通过后，使用同一单题命令将 `--judge-input` 换成 `--live-judge`，输出改为全新的 `$base/docker-judge-live-<批次>/<题号>`。父进程持有配置，通过本题私有 Unix 套接字提供网关。子进程仅接收判分模型名和配置标识，不接收服务 URL 或密钥。父进程在子进程退出、临时目录清理和调用计数核对后写 `result.json`。全批次结束后用 `inventory_osworld_v21_docker.py` 汇总，只有独立的 `private-docker-live-judge-wait-only` 记录且证据齐备才可计分；KVM 未取得分数或 `judge_id` 不同则不生成 `same_wait`。

仅对本机专用回环服务，可以给 `check_osworld_v21_docker.py --live-judge` 的父进程显式设 `OW21_SLOW_LOCAL_JUDGE=1`，将上游读取上限从 120 秒延至 600 秒，Unix 客户端从 140 秒延至 620 秒。非回环服务拒绝启用。整题仍限制 1800 秒，官方请求、输出 token 限制、回复格式、交付计数与失败判定不变。实际模型、精度及资源需随批次另记，探针的 `judge_id` 不能替代模型权重核验。

**五道缺分题的独立判分复测**：仅在已授权接收官方判分材料的 V2.1 专用服务就绪后使用 `--live-judge`。由凭据管理器向父进程注入 `OSWORLD_EVAL_MODEL_{PROVIDER,NAME,BASE_URL,API_KEY}`，不需要用户模拟器配置。035 会发送表格判分材料；077、079、087、090 会发送官方对照图和待判图，需要支持双图输入及 `max_completion_tokens` 的聊天补全接口。未配置时启动前即拒绝，不能用合成服务补分。沿用 KVM 命令及独立目录，分两次执行：

```bash
# 附加参数，两个批次各自保留原始证据，不自动跳过已完成题。
--live-judge --tasks 035 077 079 --sites-dir "$base/isolated-web" --mirror-images --output "$base/batch-judge-web-A"
--live-judge --tasks 087 090 --output "$base/batch-judge-app-A"
```

仅在官方判分阶段通过本次尝试的 Unix 套接字请求父进程指定的服务，不向 VM 开公网，不传递真实服务密钥给子进程。父进程不跟随重定向，不继承系统代理。台账用 `offline-judge-v1-*` 和不含密钥的 `judge_id` 区分配置；官方 `generate_text` 次数、已交付数 `judge_delivered` 和格式通过数 `judge_valid` 须相等且非零，且不允许 `generate_chat`。缺失、拒答、截断和格式错误不补零。此模式不是正式模型评测。

**默认模式**：离线 WAIT 子进程不继承以上配置。在 Python 3.12 下仅统计官方 `model_client.generate_chat` 和 `generate_text` 入口次数，不采集参数，不替换返回值。只要触发调用，即使评分器捕获异常返回 0，报告也标为 `model_service_required`，不保留分数。计数是函数调用数，不是发出的 HTTP 请求数；历史空值表示未监测，零次也不证明正例判分器或 `ask_user` 可用。若日志出现页面加载超时，台账另标 `page_open_timeout` 复核。007 核验实际引用的 `task_007_hitl/`；092 仅初始化目录并启动 Blender，无独立素材目录。

#### 隔离网站诊断

`--sites-dir` 仅支持 `scripts/osworld_v21_sites.py` 映射的离线题，不与 `--offline-compat` 混用。每个探针用独立网络、PID 和挂载命名空间，只有回环接口，站点进程及用户状态不跨题复用。仅在私有命名空间绑定站点路由和解析，来宾连接临时站点；不挂宿主 Docker Socket。先检查会话身份和前后端，再执行官方 setup 和只读浏览器检查；不把页面内容传给模型。`isolated-web-v2` 仅在一次性来宾中将站点写入 hosts、把 DNS 指向来宾回环并限制重试。没有外网路由时，这可避免 DNS 重试耗尽 QEMU 用户态网络的文件描述符。历史 `isolated-web-v1` 结果保留，不覆盖原始失败记录。

准备目录：使用匹配发布版本的 OSWorld-web 子模块构建，`mailhub_web` 放 `mail/`，其他模块以站点名建目录。各 Vite 前端按锁文件安装，以 `VITE_API_BASE=/api` 构建 `frontend/dist`；FastAPI 使用各自的 `backend/app`，仅共用锁文件相同的 `mail/backend/.venv/bin/python`。Calendar、TravelHubPro、Trippza、DinoGame、SlidePuzzle、GLBViewer、ReviewSphere、AWSConsole、WandB、VisaApplication 需要各自的 `<站点名>/.next/standalone`（含 `public` 和 `.next/static`），Node 在 PATH 中。052、070、073、100 使用官方内置初始状态，只有这四题在隔离网站模式下可不含独立素材目录。098 的默认断网诊断不启用代理，同时检查 VisaApplication 和来宾本地教程标签页。005 的 `insurance_claim_web` 放 `insurance-claim/`，直接提供官方静态 `frontend/`，无需 npm；单独按其 `backend/uv.lock` 安装 `backend/.venv`。008 的 ExpenseFlow 与 MailHub 共用同锁运行环境。站点状态接口需支持 `/api/state`。从平台仓库根运行：

```bash
PYTHONPATH="$PWD/src" "$base/.venv/bin/python" scripts/check_osworld_v2_batch.py "$base/release" \
  --disk /home/github/osworld-vm/v2.1/osworld-v2-ubuntu-x86.qcow2 --usr "$base/qemu/usr" \
  --sites-dir "$base/isolated-web" --output "$base/check-web" --tasks 013 020 038 043 --jobs 2
```

Eventix 使用独立的 `eventix/backend/.venv/bin/python` 和与官方版本一致的 `eventix/data/`；每题复制一份数据，服务通过 `DATA_DIR` 指向临时副本。VaultBank 使用与 MailHub 一致的依赖锁。保留相同的默认内存和试题参数，先运行 `--tasks 021 038 046` 检查 DNS 隔离效果。

可选的 `--mirror-images` 必须与 `--sites-dir` 同用，结果标记为 `isolated-web-v3-images`，请使用独立输出目录。只在 MailHub、TeamChat、CloudCRM、Eventix 的展示接口 GET 响应中，将 `avatar`、`icon`、`imageUrl` 字段精确匹配到已验证的官方 `shared/external_images` 原图。保留 Picsum 原始地址的字段按完整 URL 的 SHA256 前 20 位匹配同域唯一已验证文件；无匹配或多义时保持原样，不抓取外部图片。既不改 `/api/state` 和写请求，也不改附件、正文或非匹配外链。首帧检查的 `mirrored_images` 为成功显示的本地镜像图片数量，非文件去重数；缺图仍需复核。镜像是独立的环境诊断配置，不得替代原版验收。

StreamView 使用独立的 `streamview/backend/.venv` 和本模块 `uv.lock`。在上述网站命令中改用 `--tasks 058 060 --mirror-streams --output "$base/check-stream-avatars"`。该选项只允许 015、050、056、058、060，隐含图片镜像。015 只映射 `shared/labplot.mp4`，不以同名题内文件代替；058、060 都引用 `task_058/` 下三份视频。仅在 GET 展示接口及前端自动更新历史后的展示响应中精确匹配已核验的 `videoUrl`、`watchUrl`、`thumbnail`、`channelAvatar` 和已有图片字段；探针不主动写历史，不代理外部视频。

`local_videos` 按题去重。旧记录 `seekable_videos` 只确认前 16 字节的 HTTP 206 与长度；新探针额外要求首、尾各 16 字节的 HTTP 206、Content-Range（含文件总长）及响应字节均与本地素材一致，`verifiedRanges` 是每题通过的不同区间数。015、050、056 还在既有页面检查对应播放器元数据，050 要求两个不同目标；058、060 不要求初始页有播放器。不导航、不启动播放，不能据此证明全片可解码。

#### 026 / 041 GitLab 与 057 / 072 标准 Overleaf（仅本地诊断）

沿用上面的 KVM 命令，使用 `--sites-dir "$base/isolated-web" --jobs 1 --timeout 1500` 和全新的 `--output`。026（GitLab、TeamChat）、057（Overleaf）、072（Overleaf、TeamChat、WandB）离线执行；041 单独传 `--tasks 041 --online-proxy "$OW21_HTTP_PROXY"`，还须核验 GitHub 页面。026、072 可另开 `--mirror-images` 批次，保留未镜像结果。不要给这四题传入共享 GitLab 或 Overleaf 的地址和凭据。

- 需要本机 `dockerd`、Docker CLI、overlay2、专用 Python 环境和私有 PID、挂载、网络命名空间。每次尝试将 `/run`、`/tmp`、`/var/tmp` 绑定到 `/home` 下的临时目录，启动专属守护进程与全新数据库。`--network=host` 只指该题的私有回环网络，SDK 仅连接其中的 `unix:///run/ow.sock`。镜像只从本地载入，容器不向宿主机发布端口。临时 GitLab API 令牌由新实例生成，不写入台账。
- 本机 `$base/app8/` 保留四份 amd64 manifest、校验后的层和打包脚本。`$base/isolated-web/overleaf/` 是这组服务的本地输入目录。`gitlab-ce.tar` 使用 GitLab CE 19.7.0；`sharelatex.tar`、`mongo.tar`、`redis.tar` 分别对应官方 Compose 指定的 6.1.2、8.0.20、7.4.8-alpine。归档需使用 `ow21/<文件名去掉 .tar>:locked` 标签。标准 Overleaf 还需 `overleaf_web/web-compose.yml`、`tex.lock` 及官方 Dockerfile 指定的 14 个 TeX Live 2025 追加包；校验值见 `scripts/osworld_v21_hosted.py`。这不是 081 的协作版服务。
- `hosted_service` 记录经登录页探活并在来宾中确认了所需标签页的站点。初始页缺图仍需复核。WAIT 不验证 GitLab Pages 发布、完整编辑或编译提交链路，不构成正式 Worker 验收。

#### 082 来宾 Docker 与 MailHub（仅本地离线诊断）

单独执行 `--tasks 082 --sites-dir "$base/isolated-web" --jobs 1 --timeout 1400`，使用全新输出目录，不加代理、`--offline-compat` 或镜像图片选项。MailHub 在隔离命名空间运行；模拟 AWS 控制台和三个 AMI 只在 100 GiB 一次性来宾内加载。官方控制器通过该命名空间的回环端口 3000 访问来宾；不连接真实 AWS。

- 准备机 `$base/app9/` 保存官方任务指定标签的 linux/amd64 清单、镜像层和 `pack082.py`。`release/cache/guest-082.tar` 还包括基盘 APT 索引 `app6/docker.lock` 核验的 `docker.io`、`containerd`、`runc` 和 Compose v2.26.1 插件。该包独立于官方素材，宿主及来宾都核对 SHA256，仅只读挂载。Docker 29 在首次启动前选用经典镜像存储，导入后核对四个配置 ID。
- 探针只替换安装和拉取，使用官方 Compose、初始化、动作和判分。`guest_aws_verified` 表示初始化后健康检查通过；台账还要求 AWS 控制台和 MailHub 两个标签页均已加载。缺图即使 WAIT 0 也保留复核，不计作正式验收。

#### 081 协作编译与 047 Wine（仅本地离线诊断）

- 081 单独使用 `--tasks 081 --sites-dir "$base/isolated-web" --jobs 1`。`overleaf-collab` 用固定 OSWorld-web 的 `overleaf_collab_web` 构建 Next standalone，复制 `public` 和 `.next/static`。`tex-root` 是独立运行树，包含官方 `compiler/server.mjs`、Node 24.4.1、TeX Live 2025 及其动态库。脚本检查 npm 锁和运行树指纹；每次在独立命名空间复制新树、仅绑定 `/dev/null`，以 UID/GID 12001 降权运行编译器。仅针对隔离的 HTTP 测试域使用 `COOKIE_SECURE=false`，验证同一会话稳定、新会话隔离。先用与任务无关的短文档实测 `/compile` 返回 PDF，再执行官方站点初始化；`compiler_pdf_verified` 不代表原工程可编译。081 不是 057/072 的 Overleaf 服务。
- 047 单独使用 `--tasks 047 --offline-compat --jobs 1`。`cache/wine11-amd64.tar` 为按文件名字典序封装的 USTAR，来源见 `$base/app7/{wine,wineubuntu}.lock`：WineHQ Jammy `wine-stable`、`wine-stable-amd64` 11.0.0.0~jammy-1 和基盘 Ubuntu 的 `cabextract`、`fonts-wine`。验证 WineHQ InRelease 签名、索引和包摘要，仅解包 64 位运行时，不安装完整多架构环境。原任务负责初始化 Wine 前缀、启动、关闭和判分；探针检查 Wine 版本、前缀、输入和窗口。不是模型通过游戏的证据。
- 两题分别使用新的 `--output` 目录。上述依赖不在官方 1,084 个素材之内；本地构建及锁保留在 `$base/app7/` 和 `$base/isolated-web/overleaf-collab/`，不随代码发布。

#### 057 宿主 LPIPS 自检

`PYTHONPATH="$PWD/src:$base/app3/vision" unshare --net -- "$base/.venv/bin/python" scripts/check_osworld_v21_lpips.py "$base/release" --torch-home "$base/app3/torch"`。独立依赖目录使用 `torch==2.6.0+cpu`、`torchvision==0.21.0+cpu`、`lpips==0.1.4`、`sympy==1.13.1` 和 `mpmath==1.3.0`。先准备官方 `alexnet-owt-7be5be79.pth` 至 `hub/checkpoints/`，脚本在加载前检查它和 LPIPS 包内 `weights/v0.1/alex.pth` 的 SHA256。使用同图、异图检查官方 057 配对风格函数，距离缺失、退回边缘指标或无法区分时失败。只验证本进程的 CPU 判分依赖，不计入 057 实机覆盖，不影响 055 官方关闭 LPIPS 的配置。

#### 002 / 022 / 024 / 029 / 061 / 089 / 093 / 094 / 103–107 离线兼容诊断

原版严格诊断不变。仅批量探针显式传 `--offline-compat` 时使用 `offline-setup-v15`；默认 Worker、单题 `--smoke` 和其他题不启用。保留原版失败证据，兼容结果按实际 `setup_profile` 单独存放，不能补位原版成绩。`v1` 仅覆盖 022/029，`v2` 增加 002/107，`v3` 增加 002 课程列表检查，`v4` 增加 089，`v5` 增加 FreeCAD 和 3D Slicer；`v6` 增加 024/093/094，`v7` 和 `v8` 分别补齐 093 的 KDE、LXQt 运行时。061 的 `v9` 是单文件包实验，`v10` 换用本地 OSTree 仓库，`v11` 按完整分支名校验提交，避免与预装运行时混淆。旧批次仍使用各自历史标签。

```bash
# 联网准备机：002/022/089 用的来宾 wheel 和 002 的网页依赖，核验后将两个缓存目录同步给隔离验收机。
.venv/bin/python scripts/check_osworld_v2.py "$base/release" --fetch-guest-wheels
.venv/bin/python scripts/check_osworld_v2.py "$base/release" --fetch-planner-web
PYTHONPATH="$PWD/src" "$base/.venv/bin/python" scripts/check_osworld_v2_batch.py "$base/release" \
  --disk /home/github/osworld-vm/v2.1/osworld-v2-ubuntu-x86.qcow2 --usr "$base/qemu/usr" \
  --output "$base/check-compat-v15" --tasks 002 022 029 089 107 --offline-compat --jobs 2 --timeout 1200
```

仅匹配固定发布版的初始化命令指纹。先核验 `cache/guest-wheels`、`cache/planner-web` 中本题所需的文件。探针在 WAIT 前只读检查浏览器或窗口，记录数量而非页面文本。缺图或页面尚未加载完成标记 `review`，前置检查失败不进入判分。兼容层不修改官方任务类、原始素材快照、模型动作或 evaluator。

- 002：在一次性来宾离线安装表格依赖，复用预装 Flask。核验来宾解压后的 HTML 摘要，仅将四个外部脚本/样式引用改为同版本本地静态资源，保持字体相对路径。独立启动 Flask 后检查两份 PDF、jQuery、Bootstrap 和动态课程卡片；不能仅凭页面有控件就算成功。
- 022：在来宾离线安装 PDF 依赖并检查六个站点和两类 PDF。
- 024：`cache/guest-react-024.tar.gz` 仅含 `node_modules/`。取该题已校验 ZIP 内的 package.json 与 package-lock.json，执行 `npm ci --ignore-scripts --no-audit --no-fund`，将已验证的官方 Linux x64 Node 22.16.0 放在 `node_modules/.bin/node`（基盘 Node 12 不满足版本要求），保留原版 `npm start`。检查 localhost:3000 及实际渲染的控件与本地脚本。此归档、下列 Snap 和 deb 均需另备，不能通过 `--fetch-guest-wheels` 获取；缓存根目录为 `$base/release/cache`，文件名和摘要见 `osworld_v2_compat.APP_FILES`。
- 029：用来宾启动接口运行原目录的 HTTP 服务，确认首页和清单文件可用。`v15` 仅在该一次性来宾中将 DNS 指向回环并限制重试，避免外链解析阻塞导航；不替换网页引用的外部图片。原站有刻意失效的图片域名，不能用其他图片补齐，仍计缺图并保留复核。
- 061：使用 `--tasks 061 --offline-compat --jobs 1` 和独立输出目录。`cache/darktable-ostree.squashfs` 包含已核对的 Ubuntu `ostree` 工具和 `repo/`（bare-user-only）。准备机按 `DARKTABLE_REFS` 固定的三个 Flathub 签名提交导入，执行 `ostree fsck --verify-bindings`；本机清单及校验日志见 `var/osworld-v21/app3/flat/{refs.json,fsck-final.log}`。仅隔离探针挂载该只读盘，校验整包摘要后通过基盘已有的 Flathub 公钥执行 `pull-local --gpg-verify --untrusted` 和 `flatpak install --no-pull`。检查三个完整分支、官方 `darktable-cli`、GIMP 窗口、原图和初始输出不存在；不更改官方自动导出逻辑。
- 089：以发布锁中的 `websocket-client==1.8.0` 来宾 wheel 替代联网 pip 安装，核验模块版本及两个本地 PNG 标签页。保留官方原有的文件校验、定时任务和评分流程。
- 093：`openboard-27/`、`kf6-69/`、`lxqt-21/` 存放 Snap Store 的 amd64 发布包和签名断言。仅本地兼容探针将 KDE 运行时作为只读块设备挂入，启用上游根文件系统扩展检查（沿用 50 GiB 一次性盘）。来宾再校验摘要，按顺序 `snap ack` 和本地安装，不跳过签名验证。官方流程会启动再关闭 OpenBoard，最后检查 Impress 窗口。
- 094：`cache/solvespace-jammy.tar` 按下文 FreeCAD 同一规则打包基盘 `solvespace mpv` 的 9 个依赖包（本机清单 `var/osworld-v21/app2/solvespace/lock.json`）。离线安装后检查 SolveSpace、CLI、mpv 和实际应用窗口。
- 107：仅复用 `task_108` 的官方 KiCad 10.0.6 离线安装包，不复用项目文件。主机和来宾都校验包摘要，安装后检查版本、107 的项目文件及应用窗口。此方式替代原来的在线 PPA 安装，不视为原版环境。

#### 103–106 大型应用与宿主 CAD 自检

- 103/104 使用 `release/cache/freecad-jammy.tar`。从同版本全新基盘的 `apt-get --print-uris --no-install-recommends -y install freecad` 取 73 个依赖包，按 `apt-cache show` 中相同 Filename 的大小、SHA256 验证。按包在 Ubuntu 仓库的完整相对路径字典序，以文件名为成员名用 `tarfile.USTAR_FORMAT` 和默认 `TarInfo`（只填文件名与大小）打包。本机准备清单与脚本在 `var/osworld-v21/cad/{freecad.json,fetch.py}`。来宾核对包摘要后执行 `dpkg -i`，检查版本与窗口，不去在线源补包。
- 105/106 使用官方指定的 `release/cache/Slicer-5.6.2-linux-amd64.tar.gz`，Kitware 文件 ID `660f92f530e435b0e355f1b0`。按官方 SHA512 校验后预装到来宾用户目录，再原样执行上游启动命令，检查窗口；不向来宾发送隐藏评分素材。
- 上述两份包不属于官方题目素材，需另备。`.venv/bin/python` 运行批量诊断时沿用本节前文 V2.1 专用环境及参数，换为 `--output "$base/check-apps-v5" --tasks 103 104 105 106 --offline-compat --jobs 2 --timeout 1200`。WAIT 无提交文件，不能证明几何判分能执行。
- 在独立 Linux 验收机另跑 `PYTHONPATH="$PWD/src" unshare --net -- "$base/.venv/bin/python" scripts/check_osworld_v21_cad.py "$base/release" --freecad-python "$base/cad/host/freecad-python"`。该解释器入口是本机独立环境，需能在官方精简环境下导入 FreeCAD、Part、Import、NumPy、SciPy；其他机器换成本机已验证的绝对路径。自检进程限两核，保持官方提取器资源上限，仅模拟 VM 文件传输，用独立长方体 STEP 检查非空分项和表面距离。不要将参考件当提交件；自检不计入实机台账，也不证明满分正确性或生产 Worker 已配置。

### V2.1 实机验收注意事项

- **初始化异常**：专用 V2.1 进程开启上游 `OSWORLD_STRICT_SETUP_TRANSPORT=1`。`SetupController.execute` 的 HTTP 失败（含来宾命令超时）触发官方重置重试，不再直接进入判分。它不覆盖所有应用启动或命令返回值错误，仍须核对窗口和任务前置状态。旧报告若出现初始化传输错误，不得使用对应的 WAIT 分。
- **系统盘扩容**：固定 Ubuntu 基盘虚拟容量为 50 GiB。该 Docker 镜像里的 `DISK_SIZE` 设置的是 `/storage` 附加盘，不是根分区。任务请求超过 50 GiB 时，Worker 把只读基盘挂到 `/base.qcow2`，按任务大小创建一次性 `/boot.qcow2`，再进入镜像自带的启动脚本。未指定容量或请求不超过基盘大小时沿用默认启动，不缩盘。每次启动和 setup 重试后，对显式指定容量的任务在官方扩容完成后调用 `verify_linux_guest_volume`，要求 `/` 实测容量至少达到请求的 95%；失败按环境错误处理，不记模型零分。
- **069 联调**：Worker 和来宾都必须能解析并访问同一部署的 `mailhub` 和 `calendar`。除检查首页、独立用户状态和附件上传外，检查来宾 Chrome 中两个页面均已渲染。若 Playwright 自带 Node 不兼容宿主 glibc，可给专用 Worker 设置 `PLAYWRIGHT_NODEJS_PATH` 指向经验证的 Node 可执行文件。第一阶段 WAIT 负例应按官方门槛停止；单独调用后续 setup 只能诊断环境，不能认作阶段通过或计入成绩。

## OSWorld V1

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

如需对比直连和代理，单独指定 `ALVAREZ_OSWORLD_GUEST_PROXY=http://主机:端口`，默认关闭。`GUEST_PROXY` 和 `GRADING_PROXY` 均支持 `https://用户名:密码@主机:端口` 或 `http://用户名:密码@主机:端口` 的 Basic 认证，特殊字符需按 URL 编码，用户名不能含冒号。优先使用 HTTPS（校验证书），HTTP 到代理的认证信息不加密。通过 Worker 的受保护环境注入，不写入启动命令或仓库。

带凭据时，在一次性来宾内按需启动仅监听 `127.0.0.1` 的 HTTP 转发器，由它向上游认证；凭据通过来宾私有内存目录短暂传递，读取后即删除。应用命令行和 GNOME 设置只含回环地址。转发器在虚拟机销毁时退出，来宾内其他进程也能访问该端口，仅在可信内网来宾使用。无凭据时仍直接使用原代理。仅给任务以参数列表启动的 Chrome、VS Code，以及 apt、pip 和 VS Code 扩展安装命令传参，不设置宿主进程的 `HTTP_PROXY` / `HTTPS_PROXY`。两个桌面应用的本地地址和私网 IP 直连，H800、guest HTTP 和 CDP 仍由宿主直接访问。代理不保证网站可用；尤其是 VS Code 等待 Marketplace 请求超时后也能画出设置页，首帧通过不能证明能搜索或安装扩展。

`ALVAREZ_OSWORLD_FIXTURE_DIR` 可将 Worker 的 `_fetch` 切换到本机只读素材包，默认不设置。格式与 `check_osworld_trajectories.py` 的 `assets/` 一致：`manifest.json` 将原始 URL（含查询串）的 SHA256 映射到文件内容的 SHA256，文件名为前者，均用小写十六进制。仅从可信来源生成、校验和发布目录，和沙箱可写缓存分开存放。Worker 启动时加载清单，取件时复制并校验内容及题目声明的摘要，成功后原子替换。缺失或损坏按环境错误处理，不回退到直连或素材代理；更新清单需重新加载 Worker。该设置不覆盖来宾联网、上游自带下载器或 Drive。

**多机离线分流**：正式 Worker 指定 `ALVAREZ_OSWORLD_FIXTURE_DIR` 时还须在该目录提供 `tasks.json`，内容为 `{ "osworld:<domain>/<完整题号>": ["<URL 的 SHA256>", ...] }`。仅列已核对无需在线访问且素材齐全的 verified 任务，无素材的题也需列空数组。启动时检查清单成员与 `manifest.json` 索引，部署时另验每个文件内容。离线节点只消费 `alvarez:tasks:osworld:node:<NODE_ID>`，通过 `resources.osworld_images` 上报覆盖；控制面按流的 pending + lag 限制派发，优先匹配离线节点，其他任务留给普通 OSWorld 流。需 Redis 7 的消费组 lag 信息。停机或更换清单前先排空对应流、任务和租约，不能只检查普通流。

**严格分流（控制面可选）**：将 `ALVAREZ_OSWORLD_STRICT_OFFLINE_INDEX` 指向版本固定的 `assets/tasks.json`。调度器启动时读取并校验该文件，按题目 `app_image` 固定分组，不按模型名分组。离线节点只能接自己上报清单与固定清单的交集；普通流从 SQL 领取阶段排除固定清单中的 OSWorld 题。任一组缺席、满载或缩容到零，都不向另一组补位；重排与重试重新按相同规则入队。未列入清单的其他 OSWorld 任务仍走普通流。此规则约束环境类型，不绑定某一台离线机器。不设置该变量时保留原先的离线优先、普通流补位逻辑。变更清单前先排空任务、租约和队列，同步控制面和 Worker 的版本后再恢复派发。

`ALVAREZ_OSWORLD_DESKTOP_PROXY=true` 是普通流可选项，须搭配 `http://` 形式或带认证的 `https://` 形式的 `GUEST_PROXY`，默认关闭。在任务初始化前设置一次性来宾的 GNOME HTTP/HTTPS 代理，供新打开的 GNOME Terminal 等桌面应用继承。不改宿主、基础盘或现有模板。仅配置 `GUEST_PROXY` 不会让交互终端自动继承；也不能假设每个客户端都支持 GNOME 的私网排除规则。验收须用新终端实际取文件、验证扩展 ID 和浏览器正文，不以代理端口通或网页标题为通过。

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
