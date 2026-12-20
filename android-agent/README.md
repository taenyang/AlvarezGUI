# Alvarez 真实手机 Agent（内网测试版）

模型仍运行在 H800；这个 APK 只负责截图、单步请求和无障碍动作执行，不需要 root 或 ADB 连接。

## 1. 启动后端

控制面 `.env`（本机 `alvarez-platform` 为 `var/platform.env`）增加至少 32 个随机字符的独立 token，并重启控制面：

```bash
ALVAREZ_PHONE_API_TOKEN=replace-with-a-long-random-token
```

在控制台把要使用的模型版本“上线到 H800”。手机接口为：

```text
POST /api/v1/phone/infer
Authorization: Bearer <ALVAREZ_PHONE_API_TOKEN>
```

它只接受内联 PNG/JPEG，按模型版本查询已有 H800 endpoint；H800 内部 token 不下发到手机。未配置手机 token 时接口返回 503。

使用 `thought-memory-action-v2` 模型时，需重新构建并安装支持记忆的 APK。每个任务从空记忆开始。服务端把更新后的 `memory_after` 与 `action` 分开返回，客户端在执行动作后将其作为下一步请求的 `memory`，不将记忆当作设备指令。旧模型仍按原协议工作。

## 2. 编译

需要 JDK 17+ 和 Android SDK 33：

```bash
cd android-agent
./gradlew testDebugUnitTest assembleDebug
```

APK 位于 `app/build/outputs/apk/debug/app-debug.apk`。连接手机后安装：

```bash
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

debug 包允许内网 HTTP；`assembleRelease` 生成的 release 包只允许 HTTPS。release 默认未签名，正式分发需另行配置签名。

## 3. 使用

1. 打开 **Alvarez Agent → 开启无障碍服务**，允许 Alvarez Agent。
2. 回到应用，填控制面地址、手机 token、已上线的模型版本、任务指令和最大步数。
3. 点击开始，并在 3 秒内切到目标 App。
4. 返回 Alvarez Agent 可随时停止。停止后，尚未返回的请求不会再执行动作。

截图会发送到所填控制面。token 不写入 SharedPreferences；地址、模型和指令会保留，便于下次启动。

## Console Device Lab 一键测试

控制面的“真机实测”页也可以直接验证 APK，无需物理手机：

1. 启动一个自由模式 sandbox，并在资源页上线模型。
2. 选择模型、填写 Prompt，点击 **安装并启动手机 Agent**。
3. 服务端安装 debug APK、启用无障碍，并把 `ALVAREZ_PHONE_API_TOKEN` 直接注入应用内存；token 不经过浏览器，也不进入 Device Lab 执行记录。
4. Console 仅观察画面。APK 运行期间，Console 模型、手动动作和轨迹重放均被禁止；点击 **停止手机 Agent** 后才能手动接管。

如需安装其他 APK，使用同一页面的 **安装 APK（仅安装）** 文件上传入口，最大 50 MiB；它不会启动应用，也不需要 Alvarez Agent 的手机 token。

Firecracker 使用现有 guest NAT，将控制面端口转发到各 sandbox 的宿主地址，APK 访问 `192.168.250.1:<console_port>`。目前该入口只支持 Firecracker Device Lab，不支持 Docker Emulator。APK 模式的 Console 轮询会自动刷新画面。

Firecracker 沙箱内 APK 的动作通过带手机 token 的 `/phone-agent/action` 接口委托现有 ADB runtime 执行，且不计入手动执行记录；物理手机仍使用本地无障碍手势。

## 当前边界

- Android 11 及以上；`FLAG_SECURE` 页面、部分系统界面可能无法截图。
- 模型可能选错应用或动作；请优先使用明确应用全名（如“打开 OsmAnd 地图”），并在受控环境验证。APK 检测到自身配置页成为前台时会停止，防止地址或 token 被误改。
- 文本动作优先使用聚焦字段，其次寻找可见可编辑字段，并替换其内容；没有输入目标时跳过该步，不终止整个任务。
- 模型连续非法输出、网络错误或手势失败会停止，不做自动重试。
- 最多保留 16 步历史，达到用户设置的步数后自动停止。
- **尚未实现支付、发短信、删除数据等敏感操作审批，也没有应用白名单；仅限受控测试，不可直接公开发布。**
