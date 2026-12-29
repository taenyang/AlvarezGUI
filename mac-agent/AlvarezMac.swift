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
                    if agent.live != nil && !agent.paused { agent.pause() }
                    agent.restoreControls()
                }
                .onReceive(NSWorkspace.shared.notificationCenter.publisher(for: NSWorkspace.willSleepNotification)) { _ in
                    agent.stop()
                }
        }.defaultSize(width: 760, height: 885)
        MenuBarExtra("Alvarez Mac", systemImage: agent.live == nil ? "macwindow" : agent.paused ? "pause.circle" : "stop.circle.fill") {
            Text(agent.status)
            if agent.live != nil {
                Button("暂停并输入指令") { agent.pause(); agent.showControls() }
                Button("立即停止") { agent.stop(); agent.showControls() }
            }
            Button("显示控制台") { openWindow(id: "agent"); agent.showControls() }
            Button("退出") { agent.stop(); NSApp.terminate(nil) }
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
            if preview != nil || !history.isEmpty { stop() }
            allowPlainHTTP = false
            token = ""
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
            if preview != nil || !history.isEmpty { stop() }
        }
    }
    @Published var goal = "" {
        didSet { if !restoring { prefs.defaults.set(goal, forKey: prefs.key(mode, "goal")) } }
    }
    @Published var limit = 12 {
        didSet { if !restoring { prefs.defaults.set(limit, forKey: prefs.key(mode, "steps")) } }
    }
    @Published private(set) var live: LiveGoal?
    @Published private(set) var paused = false
    @Published var draft = ""
    @Published var replaceGoal = false
    @Published var sendSpeech = false
    @Published var scope: CaptureScope = .window {
        didSet {
            guard oldValue != scope else { return }
            stop()
            status = "已切换至「\(scope.rawValue)」，请重新选择并核对预览。"
        }
    }
    @Published var continuous = false
    @Published var confirmContinuous = false
    @Published var connectionExpanded = true
    @Published var lastAction = ""
    private var escapeMonitor: Any?
    private weak var hiddenControls: NSWindow?
    private var issuing = false
    private var pauseAfterAction = false
    private var clearAfterAction = false
    @Published var status = "准备好一个不含敏感信息的测试窗口。"
    @Published var preview: NSImage?
    @Published var proposal: DesktopAction?
    @Published var history: [DesktopAction] = []
    @Published var busy = false
    private var target: TargetWindow?
    private var image: Data?
    private var operation: Task<Void, Never>?
    private var generation = UUID()
    private var previousGoal = ""
    private var previousServer = ""
    private var previousModel = ""

    init() {
        restoring = true
        mode = prefs.lastMode
        restoreProfile()
    }

    var targetName: String { target?.name ?? "未选定目标" }
    var scopeHint: String {
        switch scope {
        case .window: return "只截取和操作选定窗口。"
        case .application: return "只截取和操作同一应用在主屏上的窗口和对话框。"
        case .desktop: return "主屏全部可见内容可能被上传，包括其他窗口、桌面和通知。允许跨应用点击和输入。"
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
        token = ""
        address = prefs.defaults.string(forKey: prefs.key(mode, "address")) ?? ""
        model = prefs.defaults.string(forKey: prefs.key(mode, "model")) ?? ""
        goal = prefs.defaults.string(forKey: prefs.key(mode, "goal")) ?? ""
        let count = prefs.defaults.integer(forKey: prefs.key(mode, "steps"))
        limit = (1...50).contains(count) ? count : 12
        status = "请检查连接参数和目标窗口。"
        if let saved = prefs.defaults.string(forKey: prefs.key(mode, "keychainAccount")),
           let account = try? prefs.account(mode, address), saved == account {
            do { token = try MacKeychain.read(saved) }
            catch { status = error.localizedDescription }
        }
    }
    func rememberToken() {
        do {
            _ = try gateway()
            let account = try prefs.account(mode, address)
            let key = prefs.key(mode, "keychainAccount")
            let old = prefs.defaults.string(forKey: key)
            try MacKeychain.save(token.trimmingCharacters(in: .whitespacesAndNewlines), account: account)
            if let old, old != account { try MacKeychain.remove(old) }
            prefs.defaults.set(account, forKey: key)
            status = "令牌已存入本机钥匙串，重新打开时按连接模式与地址读取。"
        } catch { status = error.localizedDescription }
    }
    func forgetProfile() {
        stop()
        do {
            if let saved = prefs.defaults.string(forKey: prefs.key(mode, "keychainAccount")) {
                try MacKeychain.remove(saved)
            }
            prefs.forget(mode)
            restoreProfile()
            status = "已清除此模式的输入记忆和已保存令牌。"
        } catch { status = error.localizedDescription }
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
        proposal = nil; preview = nil; image = nil; target = nil
        history = []; previousGoal = ""
        endLive()
        lastAction = ""
        status = "已停止并清空本次截图、动作与历史。"
    }

    func connect() {
        begin {
            let gateway = try self.gateway()
            self.status = self.mode == .platform ? "正在获取在线模型…" : "正在检查模型服务…"
            let previous = self.model
            self.versions = []
            let result = try await gateway.versions()
            try Task.checkCancellation()
            self.versions = result
            if self.mode == .platform {
                self.model = result.contains(previous) ? previous : (result.first ?? "")
                self.status = result.isEmpty ? "暂无可用模型，请先在平台上线桌面模型。" : "已获取 \(result.count) 个在线模型。"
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
        refreshAccess()
        guard screenAllowed else {
            status = "当前副本未获得屏幕录制权限。请检查授权路径，若已开启，请按 ⌘Q 退出并重新打开。"
            return
        }
        proposal = nil; preview = nil; image = nil
        status = scope == .desktop ? "3 秒内切换到主屏上的起始应用…" : "3 秒内切换到要操作的窗口…"
        lastAction = ""
        begin {
            try await Task.sleep(nanoseconds: 3_000_000_000)
            defer { NSApp.activate(ignoringOtherApps: true) }
            let (window, preview, image) = try await TargetWindow.capture(scope: self.scope)
            try Task.checkCancellation()
            if let old = self.target, !self.scope.accepts(original: old.focus, current: window.focus) {
                self.history = []
            }
            self.target = window; self.preview = preview; self.image = image
            self.status = "已截取「\(window.name)」，尚未上传。请核对图片和服务地址。"
        }
    }

    func propose() {
        guard let image else { return }
        proposal = nil
        begin {
            let gateway = try self.gateway()
            let task = self.goal.trimmingCharacters(in: .whitespacesAndNewlines)
            if self.previousGoal != task || self.previousServer != self.address || self.previousModel != self.model {
                self.history = []
            }
            self.previousGoal = task; self.previousServer = self.address; self.previousModel = self.model
            self.status = "已请求单步建议，等待模型回复…"
            let action = try await gateway.next(model: self.model, goal: task, png: image, history: self.history, scope: self.scope)
            try Task.checkCancellation()
            self.proposal = action
            self.status = action.terminal ? "模型已结束任务；未执行操作。" : "请核对下方动作，确认后只执行这一步。"
        }
    }

    func apply() {
        guard let target, let action = proposal, !action.terminal else { return }
        guard AXIsProcessTrusted() else {
            status = "请先授权辅助功能，再重新截图确认。"
            if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility") {
                NSWorkspace.shared.open(url)
            }
            proposal = nil; preview = nil; image = nil
            return
        }
        proposal = nil; preview = nil; image = nil
        let window = NSApp.keyWindow
        status = "正在执行已确认的动作…"
        begin {
            window?.orderOut(nil)
            defer {
                NSApp.activate(ignoringOtherApps: true)
                window?.makeKeyAndOrderFront(nil)
            }
            try await target.activate(requireSameFrame: true)
            try await target.perform(action)
            self.history = Array((self.history + [action]).suffix(16))
            self.status = "已提交一步操作。请检查结果，再截取下一帧。"
            try await Task.sleep(nanoseconds: 450_000_000)
        }
    }
    // Keep a single device writer. A replacement cancels any pending network call;
    // its result cannot pass the cancellation check at the action boundary.
    private func interrupt() {
        generation = UUID()
        operation?.cancel()
        operation = nil
        busy = false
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

    func startLive() {
        guard !busy, live == nil, let target, preview != nil, continuous, configured else { return }
        guard AXIsProcessTrusted() else {
            status = "请在「隐私与安全性 → 辅助功能」中授权。"
            return
        }
        guard !target.isRestricted else { status = "此应用不支持连续操作，请换用普通测试窗口。"; return }
        do {
            _ = try gateway()
            live = try LiveGoal(goal, limit: limit)
        } catch { status = error.localizedDescription; return }
        voice.cancel()
        lastAction = ""
        history = []
        proposal = nil
        image = nil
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

    func resume() {
        guard live != nil, let target, !busy, !issuing else { return }
        paused = false
        pauseAfterAction = false
        status = "正在定位「\(target.name)」…"
        begin {
            do {
                let gateway = try self.gateway()
                try await target.activate(requireSameFrame: false)
                try Task.checkCancellation()
                if target.scope != .window && self.hiddenControls == nil {
                    self.hiddenControls = NSApp.windows.first { $0.title == "Alvarez · Mac 实测" }
                    self.hiddenControls?.orderOut(nil)
                }
                var last = ""
                var repeats = 0
                var staleFrames = 0
                while let run = self.live, run.steps < run.limit {
                    try Task.checkCancellation()
                    guard CGPreflightScreenCaptureAccess(), AXIsProcessTrusted() else {
                        throw AgentError("屏幕录制或辅助功能权限已关闭。")
                    }
                    let frame: TargetWindow
                    let action: DesktopAction
                    do {
                        let (current, preview, png) = try await TargetWindow.capture(scope: target.scope, following: target)
                        try Task.checkCancellation()
                        frame = current
                        self.target = current
                        self.preview = preview
                        self.status = "第 \(run.steps + 1) / \(run.limit) 步 · 正在推理…"
                        action = try await gateway.next(model: self.model, goal: run.text, png: png,
                                                        history: run.history, scope: current.scope)
                        try Task.checkCancellation()
                        try current.checkAutomaticTarget()
                    } catch is FocusChanged {
                        // Only retry before dispatch. Never replay a partially executed action.
                        staleFrames += 1
                        guard staleFrames <= 3 else { throw AgentError("前台持续变化，请等待界面稳定后继续。") }
                        self.status = "画面变化，已丢弃旧动作，正在重新截图…"
                        continue
                    }
                    staleFrames = 0
                    self.lastAction = action.preview
                    if action.terminal {
                        self.finishRun(action.type == "terminate" ? "模型已结束任务。" : "模型判断当前目标无法完成。")
                        return
                    }
                    repeats = action.preview == last ? repeats + 1 : 1
                    last = action.preview
                    guard repeats <= 3 else { throw AgentError("连续三次相同动作，已暂停以避免循环。") }
                    self.issuing = true
                    self.status = "第 \(run.steps + 1) 步 · \(action.type)"
                    try await frame.perform(action)
                    try Task.checkCancellation()
                    self.issuing = false
                    self.live?.record(action, includeInHistory: !self.clearAfterAction)
                    self.clearAfterAction = false
                    if self.pauseAfterAction {
                        self.paused = true
                        self.status = "已暂停，请确认当前画面后继续。"
                        return
                    }
                    try await Task.sleep(nanoseconds: 350_000_000)
                }
                self.finishRun("已达到本轮最大步数。")
            } catch {
                guard !Task.isCancelled else { return }
                self.issuing = false
                self.clearAfterAction = false
                self.paused = true
                self.voice.cancel()
                self.status = "已暂停：" + error.localizedDescription
                self.showControls()
            }
        }
    }

    private func finishRun(_ message: String) {
        let count = live?.steps ?? 0
        endLive()
        preview = nil; image = nil; target = nil
        status = "\(message) 已执行 \(count) 步。"
        showControls()
    }

}

@MainActor
struct AgentView: View {
    @ObservedObject var agent: MacAgent
    @ObservedObject var voice: VoiceInput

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
                    Text(agent.mode == .platform ? "平台地址" : "模型地址")
                    TextField(agent.mode == .direct ? "模型根地址或完整推理 URL" : "https://host:port", text: $agent.address)
                }
                if let base = try? Gateway.baseURL(mode: agent.mode, address: agent.address), Gateway.needsConsent(base) {
                    GridRow {
                        Text("明文传输").foregroundStyle(.orange)
                        Toggle("我信任此内网，允许向 \(base.absoluteString) 明文发送令牌、截图、指令和历史。", isOn: $agent.allowPlainHTTP)
                            .toggleStyle(.checkbox).fixedSize(horizontal: false, vertical: true)
                    }
                }
                GridRow {
                    Text(agent.mode == .platform ? "Mac 令牌" : "推理令牌")
                    HStack {
                        SecureField("可选存入钥匙串", text: $agent.token)
                        Button(agent.mode == .direct ? "检查连接" : agent.versions.isEmpty ? "获取在线模型" : "刷新列表") {
                            agent.connect()
                        }.disabled(agent.token.isEmpty || agent.address.isEmpty)
                    }
                }
                GridRow {
                    Text("桌面模型")
                    if agent.mode == .platform {
                        Picker("桌面模型", selection: $agent.model) {
                            if agent.versions.isEmpty {
                                Text(agent.model.isEmpty ? "请先获取在线模型" : agent.model + "（上次选择）").tag(agent.model)
                            }
                            ForEach(agent.versions, id: \.self) { version in Text(version).tag(version) }
                        }.labelsHidden().disabled(agent.versions.isEmpty)
                    } else {
                        TextField("填写服务端的完整模型版本", text: $agent.model)
                    }
                }
                GridRow {
                    Text("输入记忆")
                    HStack {
                        Button("保存令牌到钥匙串") { agent.rememberToken() }.disabled(agent.token.isEmpty)
                        Button("忘记当前配置") { agent.forgetProfile() }
                        Text("地址、模型、指令和步数自动记忆").font(.caption).foregroundStyle(.secondary)
                    }
                }
            }.textFieldStyle(.roundedBorder).padding(.top, 6)
        }.disabled(agent.busy || agent.live != nil || agent.proposal != nil)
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
                    .lineLimit(2...4).disabled(agent.busy || agent.proposal != nil)
            }
            HStack {
                Button { agent.dictate() } label: {
                    Label(voice.listening ? "结束听写" : "语音输入", systemImage: voice.listening ? "mic.fill" : "mic")
                }.disabled(agent.live == nil && (agent.busy || agent.proposal != nil))
                    .keyboardShortcut(.space, modifiers: [.control, .option])
                if voice.listening { Button("取消听写") { voice.cancel() } }
                if agent.continuous {
                    Toggle("运行时语音直接发送", isOn: $agent.sendSpeech).toggleStyle(.checkbox)
                }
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
                Button(agent.scope == .desktop ? "预览主屏（3 秒）" : "选择窗口（3 秒）") { agent.capture() }.disabled(voice.listening)
                if agent.continuous {
                    Spacer()
                    Button("开始全双工") { agent.confirmContinuous = true }
                        .buttonStyle(.borderedProminent)
                        .disabled(agent.preview == nil || !agent.configured || voice.listening)
                } else {
                    Button("上传并请求建议") { agent.propose() }
                        .disabled(agent.preview == nil || agent.proposal != nil || !agent.configured || voice.listening)
                    Spacer()
                    Button("确认执行一步") { agent.apply() }.buttonStyle(.borderedProminent)
                        .disabled(agent.proposal?.terminal != false)
                }
            }
        }.disabled(agent.busy && agent.live == nil)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label("Alvarez Mac", systemImage: "macwindow").font(.title2.bold())
                Text("0.3.1").foregroundStyle(.secondary)
                Spacer()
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
                Picker("模式", selection: $agent.continuous) {
                    Text("单步").tag(false); Text("全双工").tag(true)
                }.pickerStyle(.segmented).labelsHidden().frame(width: 154)
                if agent.continuous { Stepper("最多 \(agent.limit) 步", value: $agent.limit, in: 1...50) }
            }.font(.callout).disabled(agent.busy || agent.live != nil || agent.proposal != nil)
            if !agent.screenAllowed {
                Text("当前应用：" + Bundle.main.bundleURL.path).font(.caption).textSelection(.enabled)
            }
            Picker("操作范围", selection: $agent.scope) {
                ForEach(CaptureScope.allCases, id: \.self) { scope in Text(scope.rawValue).tag(scope) }
            }.pickerStyle(.segmented).disabled(agent.busy || agent.live != nil || agent.proposal != nil)
            Text(agent.scopeHint).font(.callout).foregroundStyle(agent.scope == .desktop ? Color.orange : Color.secondary)
                .fixedSize(horizontal: false, vertical: true)
            settings
            instructions
            Text(agent.continuous ? "确认后将连续上传截图并执行动作。切回本应用暂停，⌃⌥空格语音输入，⌃⌥Esc 紧急停止。" : "仅上传预览图、指令和最近 16 步。每步需手动确认。")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            ZStack {
                RoundedRectangle(cornerRadius: 10).fill(.black.opacity(0.08))
                if let preview = agent.preview {
                    Image(nsImage: preview).resizable().scaledToFit().padding(6)
                } else {
                    Label("点击预览后，3 秒内切换到目标应用", systemImage: "rectangle.dashed").foregroundStyle(.secondary)
                }
            }.frame(maxWidth: .infinity, minHeight: 90, maxHeight: .infinity)
            HStack {
                if agent.busy { ProgressView().controlSize(.small) }
                Text(agent.status).font(.callout).lineLimit(3).textSelection(.enabled)
            }
            if let action = agent.proposal {
                ScrollView { Text(action.preview).font(.system(.body, design: .monospaced)).textSelection(.enabled) }.frame(height: 62)
            } else if !agent.lastAction.isEmpty {
                Text(agent.lastAction).font(.system(.caption, design: .monospaced)).lineLimit(2).textSelection(.enabled)
            }
            controls
        }.padding(18)
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            agent.refreshAccess()
        }
        .alert("允许在「\(agent.targetName)」连续操作？", isPresented: $agent.confirmContinuous) {
            Button("取消", role: .cancel) {}
            Button("开始执行") { agent.startLive() }
        } message: {
            Text("范围：\(agent.scope.rawValue)。\(agent.scopeHint) 将向 \(agent.destination) 连续发送截图、指令与最近 16 步动作，最多 \(agent.limit) 步，不再逐步确认。⌃⌥Esc 停止。")
        }
    }
}
