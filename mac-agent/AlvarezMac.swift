import SwiftUI
import AppKit
import ApplicationServices

@main
@MainActor
struct AlvarezMac: App {
    @Environment(\.openWindow) private var openWindow
    @StateObject private var agent = MacAgent()
    var body: some Scene {
        Window("Alvarez · Mac 实测", id: "agent") {
            AgentView(agent: agent, voice: agent.voice).frame(minWidth: 650, minHeight: 680)
                .onReceive(NotificationCenter.default.publisher(for: NSWindow.willCloseNotification)) { note in
                    if let window = note.object as? NSWindow, window.title == "Alvarez · Mac 实测" {
                        agent.stop()
                        agent.token = ""
                        agent.profileClosed = true
                    }
                }
                .onAppear {
                    if agent.profileClosed { agent.restoreProfile(); agent.profileClosed = false }
                }
                .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
                    agent.pauseForConsole()
                    agent.restoreControls()
                }
                .onReceive(NSWorkspace.shared.notificationCenter.publisher(for: NSWorkspace.willSleepNotification)) { _ in
                    agent.stop()
                }
        }.defaultSize(width: 760, height: 885)
        MenuBarExtra {
            Text(agent.progress)
            if agent.live != nil {
                Button("暂停并输入指令") { agent.pause(); agent.showControls() }
                Button("立即停止") { agent.stop(); agent.showControls() }
            }
            Button("显示控制台") { openWindow(id: "agent"); agent.showControls() }
            Button("退出") { agent.stop(); NSApp.terminate(nil) }
        } label: {
            if let run = agent.live, let seconds = agent.waitSeconds {
                Text("\(run.steps + 1) · \(agent.paused ? "暂停" : "推理") \(seconds)s").monospacedDigit()
            } else {
                Image(systemName: agent.live == nil ? "macwindow" : agent.paused ? "pause.circle" : "stop.circle.fill")
                    .accessibilityLabel("Alvarez Mac")
            }
        }
    }
}

@MainActor
final class MacAgent: ObservableObject {
    @Published private(set) var screenAllowed = CGPreflightScreenCaptureAccess()
    @Published private(set) var requestedAccess = false
    var profileClosed = false
    @Published var allowPlainHTTP = false
    private let prefs = MacPreferences()
    private var restoring = false
    let voice = VoiceInput()
    @Published var mode: ConnectionMode = .direct {
        didSet {
            guard mode != oldValue && !restoring else { return }
            stop()
            prefs.select(mode)
            restoreProfile()
        }
    }
    @Published var address = "" {
        didSet {
            guard address != oldValue && !restoring else { return }
            if preview != nil || live != nil { stop() }
            allowPlainHTTP = false
            token = prefs.savedToken(mode, address)
            model = ""
            versions = []
            prefs.saveAddress(address, mode: mode)
        }
    }
    @Published var model = "" {
        didSet { if !restoring { prefs.defaults.set(model, forKey: prefs.key(mode, "model")) } }
    }
    @Published var versions: [String] = []
    @Published var token = "" {
        didSet {
            guard token != oldValue && !restoring else { return }
            versions = []
            if preview != nil || live != nil { stop() }
        }
    }
    @Published var goal = "" {
        didSet { if !restoring { prefs.defaults.set(goal, forKey: prefs.key(mode, "goal")) } }
    }
    @Published var limit = 12 {
        didSet { if !restoring { prefs.defaults.set(limit, forKey: prefs.key(mode, "steps")) } }
    }
    @Published private(set) var live: LiveGoal?
    @Published private(set) var lastLog: [StepSummary] = []
    var executionLog: [StepSummary] { live?.trace.log ?? lastLog }
    @Published private(set) var paused = false
    @Published var draft = ""
    @Published var replaceGoal = false
    @Published var sendSpeech = false
    @Published var scope: CaptureScope = .application {
        didSet {
            guard oldValue != scope else { return }
            stop()
            status = "已切换至「\(scope.rawValue)」，请重新选择并核对预览。"
        }
    }
    @Published var confirmStart = false
    @Published var connectionExpanded = true
    private var escapeMonitor: Any?
    private weak var hiddenControls: NSWindow?
    private var issuing = false
    private var pauseAfterAction = false
    private var clearAfterAction = false
    @Published var status = "请选择不含敏感信息的目标应用。"
    @Published private(set) var waitSeconds: Int?
    private var inference: InferenceWait?
    var progress: String {
        guard let waitSeconds else { return status }
        return "\(status) 已等待 \(waitSeconds) 秒。"
    }
    @Published var preview: NSImage?
    @Published var busy = false
    private var target: TargetWindow?
    private var operation: Task<Void, Never>?
    private var generation = UUID()

    init() {
        restoring = true
        mode = prefs.lastMode
        restoreProfile()
    }

    var targetName: String { target?.name ?? "未选定目标" }
    var hasMultipleDisplays: Bool { target?.hasMultipleDisplays == true }
    var displayNotice: String {
        guard hasMultipleDisplays else { return "" }
        let content = scope == .desktop ? "其他屏幕的整屏内容" : "该应用在其他屏幕上的窗口"
        return "仅限预览屏：切到另一屏时暂停。允许跨屏跟随：本轮可随前台窗口切换屏幕，向模型发送\(content)，历史缩略图可能来自上一屏。\n\n"
    }
    var scopeHint: String {
        if let live, hasMultipleDisplays {
            return targetName + (live.followDisplays ? " · 已允许跨屏跟随" : " · 仅限预览屏")
        }
        switch scope {
        case .application: return "预览前台窗口所在屏幕，只截取和操作同一应用的窗口和对话框。"
        case .desktop: return "前台窗口所在屏幕的整屏内容可能被上传，包括其他窗口、桌面和通知。可通过 Dock、⌘Tab 或 ⌘⇧Tab 切换应用。"
        }
    }
    var destination: String {
        (try? Gateway.baseURL(mode: mode, address: address).absoluteString) ?? "地址无效"
    }
    var configured: Bool {
        !model.isEmpty && !token.isEmpty && !goal.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            && (try? gateway()) != nil
    }
    private func gateway() throws -> Gateway {
        try Gateway(mode: mode, address: address, token: token, allowPlainHTTP: allowPlainHTTP)
    }
    func restoreProfile() {
        restoring = true
        defer { restoring = false }
        allowPlainHTTP = false
        versions = []
        address = prefs.defaults.string(forKey: prefs.key(mode, "address")) ?? ""
        model = prefs.defaults.string(forKey: prefs.key(mode, "model")) ?? ""
        goal = prefs.defaults.string(forKey: prefs.key(mode, "goal")) ?? ""
        let count = prefs.defaults.integer(forKey: prefs.key(mode, "steps"))
        limit = (1...50).contains(count) ? count : 12
        status = "请检查连接参数并预览目标应用。"
        token = prefs.savedToken(mode, address)
    }
    func editToken(_ value: String) {
        token = value
        prefs.saveToken(value, mode: mode, address: address)
    }
    func forgetProfile() {
        stop()
        prefs.forget(mode)
        restoreProfile()
        status = "已清除此模式的本机输入记忆。"
    }

    private func begin(_ work: @escaping @MainActor () async throws -> Void) {
        guard !busy else { return }
        busy = true
        generation = UUID()
        let current = generation
        operation = Task { @MainActor in
            guard self.generation == current, !Task.isCancelled else { return }
            do { try await work() }
            catch { if self.generation == current { self.status = error.localizedDescription } }
            if self.generation == current {
                self.busy = false
                self.operation = nil
            }
        }
    }

    func stop() {
        interrupt()
        lastLog = []
        confirmStart = false
        preview = nil; target = nil
        endLive()
        status = "已停止并清空本次截图、动作与历史。"
    }

    func connect() {
        begin {
            let gateway = try self.gateway()
            self.status = self.mode == .openAI ? "正在获取在线模型…" : "正在检查模型服务…"
            let previous = self.model
            self.versions = []
            let result = try await gateway.versions()
            try Task.checkCancellation()
            self.versions = result
            if self.mode == .openAI {
                self.model = previous
                self.status = result.isEmpty ? "列表为空，请手动填写模型 ID。" : "已获取 \(result.count) 个模型，请选择支持多图输入和工具调用的模型。"
            } else {
                if result.count == 1 && self.model.isEmpty { self.model = result[0] }
                self.status = result.isEmpty ? "服务可达，尚未加载模型。请手填版本。" : "已加载：" + result.joined(separator: "、")
            }
        }
    }

    func refreshAccess() {
        screenAllowed = CGPreflightScreenCaptureAccess()
    }

    func requestAccess() {
        refreshAccess()
        if screenAllowed {
            status = "当前应用已有屏幕录制权限，可以截图。"
            return
        }
        if !requestedAccess {
            requestedAccess = true
            screenAllowed = CGRequestScreenCaptureAccess()
            if screenAllowed {
                status = "已获得屏幕录制权限，可以截图。"
                return
            }
        } else if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture") {
            NSWorkspace.shared.open(url)
        }
        status = "请为下方路径中的应用打开屏幕录制权限，按 ⌘Q 完全退出，再打开同一个应用。"
    }

    func capture() {
        guard !busy, live == nil else { return }
        refreshAccess()
        guard screenAllowed else {
            status = "当前副本未获得屏幕录制权限。请检查授权路径，若已开启，请按 ⌘Q 退出并重新打开。"
            return
        }
        preview = nil; target = nil
        status = "3 秒内切换到目标窗口，可在主屏或副屏…"
        begin {
            try await Task.sleep(nanoseconds: 3_000_000_000)
            defer { NSApp.activate(ignoringOtherApps: true) }
            let (target, preview, _) = try await TargetWindow.capture(scope: self.scope)
            try Task.checkCancellation()
            self.target = target
            self.preview = preview
            self.status = "已预览「\(target.name)」，尚未上传。请核对画面和服务地址。"
        }
    }

    // Keep a single device writer. A replacement cancels any pending network call;
    // its result cannot pass the cancellation check at the action boundary.
    private func interrupt() {
        generation = UUID()
        operation?.cancel()
        operation = nil
        inference = nil
        waitSeconds = nil
        busy = false
    }

    private func hideControls() {
        guard hiddenControls == nil else { return }
        hiddenControls = NSApp.windows.first { $0.title == "Alvarez · Mac 实测" }
        hiddenControls?.orderOut(nil)
    }

    func restoreControls() {
        hiddenControls?.makeKeyAndOrderFront(nil)
        hiddenControls = nil
    }

    func showControls() {
        restoreControls()
        NSApp.activate(ignoringOtherApps: true)
        NSApp.windows.first { $0.title == "Alvarez · Mac 实测" }?.makeKeyAndOrderFront(nil)
    }

    private func endLive() {
        if let escapeMonitor { NSEvent.removeMonitor(escapeMonitor) }
        escapeMonitor = nil
        restoreControls()
        voice.cancel()
        live = nil
        paused = false
        issuing = false
        pauseAfterAction = false
        clearAfterAction = false
        sendSpeech = false
        draft = ""
        replaceGoal = false
    }

    func startLive(followDisplays: Bool = false) {
        guard !busy, live == nil, let target, target.scope == scope, preview != nil, configured else { return }
        guard AXIsProcessTrusted() else {
            status = "请在「隐私与安全性 → 辅助功能」中授权。"
            if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility") {
                NSWorkspace.shared.open(url)
            }
            return
        }
        guard !target.isRestricted else { status = "此应用受保护，请重新选择。"; return }
        do {
            _ = try gateway()
            live = try LiveGoal(goal, limit: limit, followDisplays: followDisplays && target.hasMultipleDisplays)
            lastLog = []
        } catch { status = error.localizedDescription; return }
        voice.cancel()
        connectionExpanded = false
        escapeMonitor = NSEvent.addGlobalMonitorForEvents(matching: .keyDown) { [weak self] event in
            guard !event.isARepeat, event.modifierFlags.contains([.control, .option]) else { return }
            let key = event.keyCode
            guard key == 53 || key == 49 else { return }
            Task { @MainActor in
                guard let self, self.live != nil else { return }
                if key == 53 { self.stop(); self.showControls() }
                else { self.dictate() }
            }
        }
        guard escapeMonitor != nil else {
            endLive()
            status = "无法注册紧急停止快捷键，请检查辅助功能权限。"
            return
        }
        resume()
    }

    func pauseForConsole() {
        guard let live, !paused else { return }
        guard let inference else { pause(); return }
        inference.hold()
        paused = true
        status = "切回控制台，已暂停操作。第 \(live.steps + 1) 步仍在等待模型，可直接点「继续执行」。"
    }

    func pause() {
        guard live != nil, !paused else { return }
        if issuing {
            pauseAfterAction = true
            status = "正在完成已下发动作，随后暂停。"
            return
        }
        interrupt()
        paused = true
        status = "已暂停。可发送新指令，或直接继续。"
    }

    func sendUpdate() {
        guard var current = live else { return }
        do {
            guard current.steps + (issuing ? 1 : 0) < current.limit else {
                throw AgentError("已达步数上限，请重新开始。")
            }
            try current.update(draft, replace: replaceGoal)
            if issuing && replaceGoal { clearAfterAction = true }
            live = current
            goal = current.text
            draft = ""
            replaceGoal = false
            if issuing {
                // An in-progress drag or keystroke must finish before another can start.
                status = "指令已接收，当前动作结束后生效。"
                return
            }
            interrupt()
            resume()
        } catch { status = error.localizedDescription }
    }

    func dictate() {
        if voice.listening { voice.finish(); return }
        let duringRun = live != nil
        let autoSend = duringRun && sendSpeech && draft.isEmpty && !paused
        let replace = replaceGoal
        voice.start { [weak self] text in
            guard let self else { return }
            if duringRun {
                guard self.live != nil else { return }
                if ["停止", "停止操作", "立即停止"].contains(text.trimmingCharacters(in: .punctuationCharacters)) {
                    self.stop(); self.showControls(); return
                }
                let canSend = autoSend && self.sendSpeech && self.draft.isEmpty && self.replaceGoal == replace && !self.paused
                self.draft += text
                if canSend {
                    self.sendUpdate()
                } else {
                    self.pause()
                    self.showControls()
                }
            } else if self.live == nil {
                self.goal += text
            }
        }
    }

    private func requestAction(for frame: TargetWindow, png: Data, browser: BrowserFocus,
                               request: () async throws -> Decision) async throws -> Decision {
        let wait = InferenceWait(browser: browser)
        inference = wait
        waitSeconds = 0
        let timer = Task { @MainActor in
            while !Task.isCancelled {
                try await Task.sleep(for: .seconds(1))
                guard self.inference === wait, !wait.received else { return }
                self.waitSeconds = Int(wait.started.duration(to: .now).components.seconds)
            }
        }
        defer {
            timer.cancel()
            if inference === wait { inference = nil; waitSeconds = nil }
        }
        let action = try await request()
        try Task.checkCancellation()
        waitSeconds = nil
        if paused { status = "模型已回复，尚未执行。点「继续执行」核对目标画面后继续。" }
        try await wait.receive()
        try Task.checkCancellation()
        inference = nil
        if wait.needsReview {
            status = "正在核对原窗口和画面…"
            try await frame.verifyResume(original: png)
            try Task.checkCancellation()
            try frame.prepareBrowserFocus(browser)
        }
        return action
    }

    func resume() {
        guard let live, let target, !issuing else { return }
        if let inference, paused {
            do { try target.requestActivation() }
            catch { interrupt(); status = error.localizedDescription; return }
            hideControls()
            paused = false
            status = inference.received ? "正在核对原窗口和画面…" : "第 \(live.steps + 1) 步 · 正在等待原请求回复…"
            inference.resume()
            return
        }
        guard !busy else { return }
        paused = false
        pauseAfterAction = false
        status = "正在定位「\(target.name)」…"
        begin {
            do {
                let gateway = try self.gateway()
                try await target.activate()
                try Task.checkCancellation()
                self.hideControls()
                var last = ""
                var repeats = 0
                var staleFrames = 0
                var recovery = InputRecovery()
                let browser = BrowserFocus()
                defer { browser.end() }
                var settlePage = false
                while let pending = self.live, let previous = self.target, pending.steps < pending.limit {
                    try Task.checkCancellation()
                    guard CGPreflightScreenCaptureAccess(), AXIsProcessTrusted() else {
                        throw AgentError("屏幕录制或辅助功能权限已关闭。")
                    }
                    let frame: TargetWindow
                    let action: DesktopAction
                    let screen: ScreenFrame
                    let decision: Decision
                    let historyImage: Data
                    let dispatch: DispatchEvidence
                    do {
                        let (current, preview, png) = try await TargetWindow.capture(
                            scope: target.scope, following: previous, followDisplays: pending.followDisplays, settlePage: settlePage)
                        try Task.checkCancellation()
                        frame = current
                        try current.prepareBrowserFocus(browser)
                        self.target = current
                        self.preview = preview
                        screen = try ScreenFrame(app: current.app.localizedName ?? current.app.bundleIdentifier ?? "unknown",
                                                 display: current.displayID, png: png)
                        self.live?.trace.observe(screen)
                        guard let run = self.live else { return }
                        let phase = recovery.replyProblem != nil ? "重新生成动作" : recovery.reason != nil ? "重新判断画面与操作" : "正在推理"
                        self.status = "第 \(run.steps + 1) / \(run.limit) 步 · \(phase)…"
                        decision = try await self.requestAction(for: current, png: png, browser: browser) {
                            try await gateway.next(model: self.model, run: run, screen: screen, scope: current.scope, recovery: recovery)
                        }
                        try Task.checkCancellation()
                        try current.checkAutomaticTarget()
                        action = try current.prepareAction(decision.action, for: run)
                        if let result = action.resultMessage {
                            self.live?.trace.assessPrevious(decision)
                            self.finishRun(result)
                            return
                        }
                        try run.checkSubmission(action)
                        guard action.switchesApp || action.preview != last || repeats < 3 else {
                            throw AgentError("连续三次相同动作，已暂停以避免循环。")
                        }
                        self.status = "第 \(run.steps + 1) 步 · \(action.switchesApp ? action.executionSummary : action.type)"
                        historyImage = try screen.historyImage(mark: gateway.mode == .openAI ? action : nil)
                        dispatch = try await current.perform(action, browser: browser) { self.issuing = true }
                    } catch let problem as ReplyProblem where !self.issuing && !self.paused {
                        try Task.checkCancellation()
                        try recovery.requestFormat(problem)
                        self.status = "\(problem.message)，正在重新请求（\(recovery.formatAttempts)/\(InputRecovery.limit)）…"
                        settlePage = false
                        try await Task.sleep(nanoseconds: 350_000_000)
                        continue
                    } catch let issue as ReplanReason where !self.issuing && !self.paused {
                        try Task.checkCancellation()
                        try recovery.request(issue)
                        self.status = "\(issue.status)，正在重新截图判断（\(recovery.attempts)/\(InputRecovery.limit)）…"
                        settlePage = issue == .repeatedEnter
                        try await Task.sleep(nanoseconds: 350_000_000)
                        continue
                    } catch is FocusChanged where !self.issuing && !self.paused {
                        // Only retry before dispatch. Never replay a partially executed action.
                        try Task.checkCancellation()
                        browser.end()
                        staleFrames += 1
                        guard staleFrames <= 3 else { throw AgentError("前台持续变化，请等待界面稳定后继续。") }
                        self.status = "画面变化，已丢弃旧动作，正在重新截图…"
                        continue
                    }
                    try Task.checkCancellation()
                    self.issuing = false
                    staleFrames = 0
                    self.live?.record(action, decision: decision, screen: screen, image: historyImage, dispatch: dispatch,
                                      from: frame.app.processIdentifier, includeInHistory: !self.clearAfterAction)
                    if self.clearAfterAction {
                        self.clearAfterAction = false
                        browser.end()
                        recovery = InputRecovery()
                        repeats = 0
                        last = ""
                    } else {
                        recovery.completed(action, in: frame.app.bundleIdentifier)
                        repeats = action.preview == last ? repeats + 1 : 1
                        last = action.preview
                    }
                    if self.pauseAfterAction {
                        self.paused = true
                        self.status = "已暂停，请确认当前画面后继续。"
                        return
                    }
                    settlePage = action.shouldSettlePage(in: frame.app.bundleIdentifier)
                    if settlePage { self.status = "正在等待页面稳定…" }
                    try await Task.sleep(nanoseconds: action.isReturnKey ? 1_000_000_000 : 350_000_000)
                }
                self.finishRun("已达到本轮最大步数。")
            } catch {
                guard !Task.isCancelled else { return }
                if self.issuing && !self.clearAfterAction {
                    self.live?.trace.issue = (error as? InterruptedText)?.feedback
                        ?? "A dispatch was interrupted and may have partially completed. Inspect the screen before any further action. Never blindly replay."
                }
                self.issuing = false
                self.clearAfterAction = false
                self.paused = true
                self.voice.cancel()
                let step = (self.live?.steps ?? 0) + 1
                self.status = "第 \(step) 步已暂停：" + error.localizedDescription
                self.showControls()
            }
        }
    }

    private func finishRun(_ message: String) {
        let count = live?.steps ?? 0
        lastLog = live?.trace.log ?? []
        endLive()
        preview = nil; target = nil
        status = "\(message) 已执行 \(count) 步。"
        showControls()
    }

}

@MainActor
struct AgentView: View {
    @ObservedObject var agent: MacAgent
    @ObservedObject var voice: VoiceInput
    @State private var showingLog = false

    private var executionLog: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 8) {
                Text(agent.live == nil ? "上次任务记录" : "本轮操作记录").font(.headline)
                if let memory = agent.live?.trace.memory {
                    ForEach(["progress", "subgoal", "remaining", "blocker"], id: \.self) { key in
                        if let value = memory[key] {
                            let titles = ["progress": "进度", "subgoal": "当前目标", "remaining": "待办", "blocker": "障碍"]
                            Text("模型\(titles[key] ?? key)：\(value)").font(.callout)
                        }
                    }
                }
                Text("操作摘要不含输入原文。画面变化不代表任务成功。")
                    .foregroundStyle(.secondary).font(.caption)
                ForEach(agent.executionLog.reversed()) { entry in
                    Divider()
                    Text(entry.description).font(.callout)
                }
            }.frame(maxWidth: .infinity, alignment: .leading).textSelection(.enabled).padding()
        }.frame(width: 455, height: 320)
    }

    private var settings: some View {
        DisclosureGroup("连接设置 · " + agent.mode.rawValue, isExpanded: $agent.connectionExpanded) {
            Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 8) {
                GridRow {
                    Text("连接方式")
                    Picker("连接方式", selection: $agent.mode) {
                        ForEach(ConnectionMode.allCases, id: \.self) { mode in Text(mode.rawValue).tag(mode) }
                    }.pickerStyle(.segmented).labelsHidden()
                }
                GridRow {
                    Text(agent.mode == .openAI ? "Base URL" : "模型地址")
                    TextField(agent.mode == .direct ? "模型根地址或完整推理 URL" : "https://api.deepseek.com 或 https://api.openai.com/v1", text: $agent.address)
                }
                if let base = try? Gateway.baseURL(mode: agent.mode, address: agent.address), Gateway.needsConsent(base) {
                    GridRow {
                        Text("明文传输").foregroundStyle(.orange)
                        Toggle("我信任此内网，允许向 \(base.absoluteString) 明文发送令牌、截图、指令和历史。", isOn: $agent.allowPlainHTTP)
                            .toggleStyle(.checkbox).fixedSize(horizontal: false, vertical: true)
                    }
                }
                GridRow {
                    Text(agent.mode == .openAI ? "API Key" : "推理令牌")
                    HStack {
                        SecureField("输入令牌后自动记忆", text: Binding(get: { agent.token }, set: { agent.editToken($0) }))
                        Button(agent.mode == .direct ? "检查连接" : agent.versions.isEmpty ? "获取在线模型" : "刷新列表") {
                            agent.connect()
                        }.disabled(agent.token.isEmpty || agent.address.isEmpty)
                    }
                }
                GridRow {
                    Text("桌面模型")
                    if agent.mode == .openAI {
                        HStack {
                            TextField("填写支持多图与原生工具调用的模型 ID", text: $agent.model)
                            Menu("选择模型") {
                                ForEach(agent.versions, id: \.self) { version in
                                    Button(version) { agent.model = version }
                                }
                            }.disabled(agent.versions.isEmpty).fixedSize()
                        }
                    } else {
                        TextField("填写支持 desktop-tool-v7 的完整模型版本", text: $agent.model)
                    }
                }
                GridRow {
                    Text("输入记忆")
                    HStack {
                        Button("忘记当前配置") { agent.forgetProfile() }
                        Text("自动记忆输入，令牌以明文保存在本机偏好设置中").font(.caption).foregroundStyle(.secondary)
                    }
                }
            }.textFieldStyle(.roundedBorder).padding(.top, 6)
        }.disabled(agent.busy || agent.live != nil)
    }

    private var instructions: some View {
        VStack(alignment: .leading, spacing: 7) {
            if let live = agent.live {
                Text("当前目标 · \(live.steps)/\(live.limit) 步：\(live.text)").lineLimit(3).textSelection(.enabled)
                HStack {
                    Picker("发送方式", selection: $agent.replaceGoal) {
                        Text("追加要求").tag(false)
                        Text("更换目标").tag(true)
                    }.labelsHidden().frame(width: 115)
                    TextField("输入新指令，⌘ + 回车发送", text: $agent.draft, axis: .vertical).lineLimit(1...3)
                    Button("发送并继续") { voice.cancel(); agent.sendUpdate() }
                        .keyboardShortcut(.return, modifiers: .command).disabled(agent.draft.isEmpty)
                }
            } else {
                TextField("任务指令，例如：在当前文档中输入 Hello", text: $agent.goal, axis: .vertical)
                    .lineLimit(2...4).disabled(agent.busy)
            }
            HStack {
                Button { agent.dictate() } label: {
                    Label(voice.listening ? "结束听写" : "语音输入", systemImage: voice.listening ? "mic.fill" : "mic")
                }.disabled(agent.live == nil && agent.busy)
                    .keyboardShortcut(.space, modifiers: [.control, .option])
                if voice.listening { Button("取消听写") { voice.cancel() } }
                Toggle("运行时语音直接发送", isOn: $agent.sendSpeech).toggleStyle(.checkbox)
                Text(voice.partial.isEmpty ? voice.notice : voice.partial).font(.caption).lineLimit(2)
            }
        }.textFieldStyle(.roundedBorder)
    }

    private var controls: some View {
        HStack {
            if agent.live != nil {
                Button(agent.paused ? "继续执行" : "暂停") {
                    if agent.paused { agent.resume() } else { agent.pause() }
                }.buttonStyle(.borderedProminent)
                Text("⌃⌥空格 听写 · ⌃⌥Esc 停止").font(.callout)
                Spacer()
                Button("立即停止", role: .destructive) { agent.stop() }
                    .keyboardShortcut(.escape, modifiers: [.control, .option])
            } else {
                Button(agent.scope == .desktop ? "预览桌面（3 秒）" : "预览应用（3 秒）") { agent.capture() }.disabled(voice.listening)
                Spacer()
                Button("开始执行") { agent.confirmStart = true }
                    .buttonStyle(.borderedProminent)
                    .disabled(agent.preview == nil || !agent.configured || voice.listening)
            }
        }.disabled(agent.busy && agent.live == nil)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label("Alvarez Mac", systemImage: "macwindow").font(.title2.bold())
                Text("0.3.1").foregroundStyle(.secondary)
                Spacer()
                if !agent.executionLog.isEmpty {
                    Button("操作记录（\(agent.executionLog.count)）") { showingLog.toggle() }
                        .popover(isPresented: $showingLog) { executionLog }
                }
                Button("停止并清空", role: .destructive) { agent.stop() }.keyboardShortcut(.cancelAction)
            }
            HStack {
                Label(agent.screenAllowed ? "屏幕录制已授权" : "当前副本未获屏幕录制权限",
                      systemImage: agent.screenAllowed ? "checkmark.circle" : "exclamationmark.triangle")
                if !agent.screenAllowed {
                    Button(agent.requestedAccess ? "打开录屏设置" : "申请屏幕录制权限") { agent.requestAccess() }
                }
                Button("刷新权限") { agent.refreshAccess() }
                Spacer()
                Stepper("最多 \(agent.limit) 步", value: $agent.limit, in: 1...50)
            }.font(.callout).disabled(agent.busy || agent.live != nil)
            if !agent.screenAllowed {
                Text("当前应用：" + Bundle.main.bundleURL.path).font(.caption).textSelection(.enabled)
            }
            Picker("操作范围", selection: $agent.scope) {
                ForEach(CaptureScope.allCases, id: \.self) { scope in Text(scope.rawValue).tag(scope) }
            }.pickerStyle(.segmented).disabled(agent.busy || agent.live != nil)
            Text(agent.scopeHint).font(.callout).foregroundStyle(agent.scope == .desktop ? Color.orange : Color.secondary)
                .fixedSize(horizontal: false, vertical: true)
            settings
            instructions
            ZStack {
                RoundedRectangle(cornerRadius: 10).fill(.black.opacity(0.08))
                if let preview = agent.preview {
                    Image(nsImage: preview).resizable().scaledToFit().padding(6)
                } else {
                    Label("点击预览后，3 秒内切换到目标应用", systemImage: "rectangle.dashed").foregroundStyle(.secondary)
                }
            }.frame(maxWidth: .infinity, minHeight: 90, maxHeight: .infinity)
            HStack {
                if agent.busy && (!agent.paused || agent.waitSeconds != nil) { ProgressView().controlSize(.small) }
                Text(agent.progress).font(.callout).lineLimit(4).textSelection(.enabled)
            }
            if let summary = agent.live?.lastExecution {
                Text(summary).font(.caption).foregroundStyle(.secondary).textSelection(.enabled)
            }
            controls
        }.padding(18)
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            agent.refreshAccess()
        }
        .alert("开始操作「\(agent.targetName)」？", isPresented: $agent.confirmStart) {
            Button("取消", role: .cancel) {}
            Button(agent.hasMultipleDisplays ? "仅限预览屏" : "确认开始") { agent.startLive() }
            if agent.hasMultipleDisplays {
                Button("允许跨屏跟随") { agent.startLive(followDisplays: true) }
            }
        } message: {
            Text("\(agent.displayNotice)向 \(agent.destination) 发送指令、所选范围的当前截图和此前最多 2 张缩略图、前台应用名、控件类型、最近 16 步工具记录（可能包含输入原文）和本轮任务记忆。最多执行 \(agent.limit) 步。纠错会重发新截图与未执行原因。切回控制台暂停操作，保留已发请求。⌃⌥Esc 停止。")
        }
    }
}
