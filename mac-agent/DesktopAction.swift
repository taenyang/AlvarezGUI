import Foundation
import CoreGraphics
import ApplicationServices
import Carbon.HIToolbox

struct AgentError: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

struct TextInputFocus {
    private var original: AXUIElement?

    mutating func verify(_ field: AXUIElement?) throws -> AXError {
        guard let field else { return .invalidUIElement }
        if let original {
            guard CFEqual(original, field) else { throw AgentError("焦点已移到其他控件。") }
        } else {
            original = field
        }
        return .success
    }
}

struct InterruptedText: LocalizedError {
    let sent: Int
    let total: Int
    let reason: String

    var errorDescription: String? {
        "已发送 \(sent)/\(total) 个字符的按键。\(reason)请核对输入框，避免重复输入。"
    }

    var feedback: String {
        "Text input interrupted. Key events for \(sent) of \(total) characters were sent, not confirmed. Check the visible field before continuing. Do not replay the full text or submit an incomplete entry."
    }
}

struct DesktopAction: Codable {
    let type: String
    let x, y, x1, y1, x2, y2, duration_ms, dy: Int?
    let text, reason, answer: String?
    private(set) var keys: [String]?

    var terminal: Bool { type == "terminate" || type == "infeasible" }
    var resultMessage: String? {
        guard terminal else { return nil }
        let title = type == "terminate" ? "模型报告任务完成" : "模型判断无法继续"
        let detail = (type == "terminate" ? answer : reason)?.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let detail, !detail.isEmpty else { return title + "。" }
        return "\(title)：\(detail.prefix(240))"
    }

    var executionSummary: String {
        switch type {
        case "tap", "double_click", "right_click":
            let label = type == "tap" ? "单击" : type == "double_click" ? "双击" : "右击"
            return "\(label)（\(x ?? 0), \(y ?? 0)）"
        case "scroll": return "滚动 \(dy ?? 0) 格"
        case "swipe": return "拖动"
        case "text": return "输入文字（\(text?.count ?? 0) 字符）"
        case "hotkey":
            if let chord = appSwitch { return "切换应用（\(chord.reverse ? "⌘⇧" : "⌘")Tab × \(chord.tabs)）" }
            return "快捷键 " + (keys ?? []).joined(separator: "+")
        case "enter": return "回车"
        case "wait": return "等待 \(duration_ms ?? 0) 毫秒"
        default: return type
        }
    }

    var isKeyboardAction: Bool { ["text", "hotkey", "enter"].contains(type) }
    var isReturnKey: Bool {
        type == "enter" || (type == "hotkey" && ["enter", "return"].contains(keys?.last?.lowercased() ?? ""))
    }

    static let chromiumIDs: Set<String> = [
        "com.google.chrome", "com.google.chrome.canary", "com.google.chrome.beta", "com.google.chrome.dev",
        "org.chromium.chromium", "com.microsoft.edgemac", "com.brave.browser",
        "company.thebrowser.browser", "com.vivaldi.vivaldi", "com.operasoftware.opera"
    ]
    private static let browserIDs = chromiumIDs.union([
        "com.apple.safari", "com.apple.safaritechnologypreview", "org.mozilla.firefox"
    ])

    func isBrowserNavigation(in bundleID: String?) -> Bool {
        guard type == "hotkey", let keys, keys.count == 2, let bundleID,
              Self.browserIDs.contains(bundleID.lowercased()) else { return false }
        return ["cmd", "command"].contains(keys[0].lowercased()) && ["l", "f"].contains(keys[1].lowercased())
    }

    func shouldSettlePage(in bundleID: String?) -> Bool {
        isReturnKey || (["tap", "double_click"].contains(type) && Self.browserIDs.contains(bundleID?.lowercased() ?? ""))
    }

    @MainActor
    func waitForKeyboardFocus(in bundleID: String?, scope: CaptureScope = .application, readyBy: ContinuousClock.Instant? = nil,
                              continuingText: Bool = false, readFocus: () throws -> AXError) async throws {
        let navigation = isBrowserNavigation(in: bundleID) || (scope == .desktop && switchesApp)
        let delays = [80, 120, 160, 240, 320]
        var attempt = 0
        while true {
            try Task.checkCancellation()
            let result = try readFocus()
            if result == .success || (result == .noValue && navigation) { return }
            if result == .apiDisabled { throw AgentError("辅助功能权限已关闭。") }
            guard [.noValue, .invalidUIElement, .cannotComplete, .attributeUnsupported].contains(result) else {
                throw AgentError("无法核对输入焦点（AX \(result.rawValue)），请检查目标控件。")
            }
            let activating = readyBy.map { ContinuousClock.now < $0 } ?? false
            if continuingText {
                guard attempt < delays.count else { throw AgentError("未能再次确认原输入框（AX \(result.rawValue)）。") }
            } else if result == .cannotComplete || (!activating && (attempt >= delays.count || result == .attributeUnsupported)) {
                throw ReplanReason.missingFocus(type, code: result.rawValue)
            }
            try await Task.sleep(for: .milliseconds(delays[min(attempt, delays.count - 1)]))
            attempt += 1
        }
    }

    @MainActor
    func sendText(recheck: () throws -> AXError, post: ([UniChar]) throws -> Void) async throws {
        guard type == "text", let text else { throw AgentError("无效文字操作。") }
        var sent = 0
        do {
            for character in text {
                if sent > 0 && sent % 8 == 0 {
                    try await Task.sleep(for: .milliseconds(15))
                    try await waitForKeyboardFocus(in: nil, continuingText: true, readFocus: recheck)
                }
                try Task.checkCancellation()
                let units = Array(String(character).utf16)
                guard units.count <= 20 else { throw AgentError("暂不支持此复合字符。") }
                try post(units)
                sent += 1
            }
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            guard sent > 0 else { throw error }
            let reason = (error as? AgentError)?.message ?? "目标应用或窗口发生变化。"
            throw InterruptedText(sent: sent, total: text.count, reason: reason)
        }
    }

    func point(_ a: Int?, _ b: Int?, in frame: CGRect) throws -> CGPoint {
        guard let a, let b, (0...999).contains(a), (0...999).contains(b),
              frame.width > 0, frame.height > 0 else { throw AgentError("动作坐标无效") }
        return CGPoint(x: frame.minX + min(frame.width - 1, CGFloat(a) * frame.width / 1000),
                       y: frame.minY + min(frame.height - 1, CGFloat(b) * frame.height / 1000))
    }

    // No shell, AppleScript, clipboard access or arbitrary key combinations.
    static let keyCodes: [String: CGKeyCode] = [
        "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9,
        "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19,
        "3": 20, "4": 21, "6": 22, "5": 23, "9": 25, "7": 26, "8": 28, "0": 29, "o": 31,
        "u": 32, "i": 34, "p": 35, "l": 37, "j": 38, "k": 40, "n": 45, "m": 46,
        "enter": 36, "return": 36, "tab": 48, "space": 49, "backspace": 51, "esc": 53,
        "escape": 53, "home": 115, "end": 119, "pageup": 116, "pagedown": 121,
        "left": 123, "right": 124, "down": 125, "up": 126
    ]

    private var keyParts: [String] {
        if type == "enter" { return ["enter"] }
        return (keys ?? []).map { key in
            let part = key.lowercased()
            return part == "command" ? "cmd" : part
        }
    }

    static let maxSwitchTabs = 8

    var appSwitch: (tabs: Int, reverse: Bool)? {
        guard type == "hotkey", let keys, keys.count <= Self.maxSwitchTabs + 2 else { return nil }
        let parts = keyParts
        let modifiers = parts.prefix { $0 != "tab" }
        let tabs = parts.dropFirst(modifiers.count)
        guard (1...Self.maxSwitchTabs).contains(tabs.count), tabs.allSatisfy({ $0 == "tab" }) else { return nil }
        switch Array(modifiers) {
        case ["cmd"]: return (tabs.count, false)
        case ["cmd", "shift"], ["shift", "cmd"]: return (tabs.count, true)
        default: return nil
        }
    }

    var switchesApp: Bool { appSwitch != nil }

    func skippingRecentApps(_ count: Int) -> DesktopAction {
        guard let chord = appSwitch, !chord.reverse, chord.tabs <= count, count < Self.maxSwitchTabs else { return self }
        var adjusted = self
        adjusted.keys = ["cmd"] + Array(repeating: "tab", count: count + 1)
        return adjusted
    }

    func keyPress(scope: CaptureScope = .application) throws -> (CGKeyCode, CGEventFlags) {
        if let chord = appSwitch {
            guard scope == .desktop else { throw AgentError("当前仅限所选应用。切换应用请先选择「全桌面」并重新预览。") }
            return (CGKeyCode(kVK_Tab), chord.reverse ? [.maskCommand, .maskShift] : .maskCommand)
        }
        let parts = keyParts
        guard (1...4).contains(parts.count), let last = parts.last, let code = Self.keyCodes[last] else {
            throw AgentError("暂不支持此按键")
        }
        var flags: CGEventFlags = []
        for modifier in parts.dropLast() {
            switch modifier {
            case "cmd": flags.insert(.maskCommand)
            case "ctrl", "control": flags.insert(.maskControl)
            case "shift": flags.insert(.maskShift)
            case "alt", "option": flags.insert(.maskAlternate)
            default: throw AgentError("未知修饰键")
            }
        }
        if flags.contains([.maskControl, .maskAlternate]) && ["space", "esc", "escape"].contains(last) {
            throw AgentError("模型不能触发听写或停止快捷键。")
        }
        if flags.contains(.maskCommand) {
            switch last {
            case "tab":
                throw AgentError("切换应用只能按住 ⌘ 或 ⌘⇧，再按 1–\(Self.maxSwitchTabs) 次 Tab。")
            case "space":
                if scope == .desktop && parts == ["cmd", "space"] { throw ReplanReason.spotlight }
                throw AgentError("不允许用 ⌘空格打开系统搜索。")
            case "q", "h", "w", "backspace":
                throw AgentError("已拦截 \(parts.joined(separator: "+"))：不允许退出、隐藏、关闭或移入废纸篓。")
            default: break
            }
        }
        return (code, flags)
    }

    func switchEvents(scope: CaptureScope) throws -> [CGEvent] {
        guard let chord = appSwitch else { throw AgentError("无效的应用切换动作。") }
        let (tab, flags) = try keyPress(scope: scope)
        let command = CGKeyCode(kVK_Command), shift = CGKeyCode(kVK_Shift)
        var sequence: [(CGKeyCode, Bool, CGEventFlags)] = [(command, true, .maskCommand)]
        if flags.contains(.maskShift) { sequence.append((shift, true, flags)) }
        for _ in 0..<chord.tabs {
            sequence.append((tab, true, flags))
            sequence.append((tab, false, flags))
        }
        if flags.contains(.maskShift) { sequence.append((shift, false, .maskCommand)) }
        sequence.append((command, false, []))
        return try sequence.map { code, down, modifiers in
            guard let event = CGEvent(keyboardEventSource: nil, virtualKey: code, keyDown: down) else {
                throw AgentError("无法创建应用切换按键。")
            }
            if code != tab { event.type = .flagsChanged }
            event.flags = modifiers
            return event
        }
    }

    @MainActor
    func sendSwitch(scope: CaptureScope, recheck: () throws -> Void, post: (CGEvent) -> Void) async throws {
        let events = try switchEvents(scope: scope)
        let modifiers = events.prefix { $0.type == .flagsChanged }.count
        try Task.checkCancellation()
        events.prefix(modifiers).forEach(post)
        defer { events.suffix(modifiers).forEach(post) }
        var sentTab = false
        for event in events.dropFirst(modifiers).dropLast(modifiers) {
            if event.type == .keyDown && sentTab {
                try await Task.sleep(for: .milliseconds(80))
                try recheck()
            }
            post(event)
            if event.type == .keyUp { sentTab = true }
        }
    }

    func validate(scope: CaptureScope = .application) throws {
        let box = CGRect(x: 0, y: 0, width: 1000, height: 1000)
        switch type {
        case "tap", "double_click", "right_click", "scroll":
            _ = try point(x, y, in: box)
            if type == "scroll" && !(-20...20).contains(dy ?? 21) { throw AgentError("滚动超过 20 格") }
        case "swipe":
            _ = try point(x1, y1, in: box); _ = try point(x2, y2, in: box)
            guard (1...3000).contains(duration_ms ?? 0) else { throw AgentError("拖动不能超过 3 秒") }
        case "text":
            guard let text, !text.isEmpty, text.utf16.count <= 512,
                  text.rangeOfCharacter(from: .controlCharacters) == nil else {
                throw AgentError("仅允许不含控制字符的单行文字，最多 512 个 UTF-16 单元")
            }
        case "enter", "hotkey": _ = try keyPress(scope: scope)
        case "wait":
            guard (1...5000).contains(duration_ms ?? 0) else { throw AgentError("等待不能超过 5 秒") }
        case "terminate", "infeasible": break
        default: throw AgentError("拒绝未知动作")
        }
    }

    var preview: String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        guard let data = try? encoder.encode(self) else { return "动作无法显示" }
        return String(decoding: data, as: UTF8.self)
    }
}

struct ReplyProblem: LocalizedError, Equatable {
    let message: String
    let instruction: String

    private init(_ message: String, _ correction: String) {
        self.message = message
        instruction = "\(correction) Nothing was executed. Inspect this screenshot and make exactly one native tool call."
    }

    var errorDescription: String? { "\(message)，未执行。" }

    static let malformed = Self("未收到完整的原生工具调用，请确认模型支持工具", "Return one native function call with valid arguments, not a text response.")
    static let ambiguous = Self("回复混入正文、多个调用或重复字段", "Do not include assistant text, multiple calls or duplicate fields.")
    static let envelope = Self("接口返回的工具调用类型或 ID 无效", "Use a function tool call with a unique nonempty ASCII id.")
    static let encoding = Self("接口未按约定编码 function.arguments 或参数过长", "Use the Chat Completions function.arguments string, at most 32768 bytes.")
    static let duplicateID = Self("接口重复使用了已执行的工具调用 ID", "Use a fresh tool call id. Do not replay any earlier action.")
    static let toolName = Self("模型调用了未声明的工具", "Use only a declared tool name: \(DesktopTools.tools.map(\.name).joined(separator: ", ")).")
    static let initialObservation = Self("首步不应报告上一步的结果", "There is no previous action. Omit observation and recovery; if observation is required, both values must be exactly unknown.")
    static let observation = Self("observation 缺少有效的上一步结果或目标", "Provide observation as an object with exactly previous_outcome (declared enum) and observed_target (short text), not the new intent.")
    static let intent = Self("缺少有效的 intent.target 或 intent.expected_effect", "Use a nested intent object with target (an object with role and name) and expected_effect (one short line). Do not stringify nested objects.")
    static let role = Self("intent.target.role 不在允许的控件类型中", "Use a declared English intent.target.role, e.g. document for a code editor, input for a field, or unknown if uncertain.")
    static let keys = Self("hotkey.keys 应为按键名称数组", "Use keys as an array of individual allowed key names, modifiers first, never a chord string.")
    static let text = Self("text 只接受不含控制字符的单行文字，最多 512 个 UTF-16 单元", "Send just one line in text, without newlines or tabs, at most 512 UTF-16 units. Use enter separately; inspect auto-indentation before the next line.")
    static let projection = Self("直连返回的 action、transition 或 memory_update 结构无效", "Follow the desktop-tool-v7 action and transition schema and use valid memory patches.")
    static let memory = Self("任务记忆字段或大小不符合协议", "Use only valid memory slots with nonempty text or null, within 512 tokens.")
    static let recovery = Self("失败原因和恢复策略不符合上一步结果", "Include recovery only and always for a continuing action after no_effect or unexpected.")
    static let verification = Self("缺少完成证据、仍有待办或缺少受阻原因", "Verify each condition with concrete evidence, clear resolved plans, or continue. Infeasible needs a visible blocker.")

    static func arguments(_ tool: String, fields: [String]) -> Self {
        let names = fields.isEmpty ? "none" : fields.joined(separator: ", ")
        return Self("\(tool) 的操作参数不符（应为：\(fields.isEmpty ? "无" : names)）",
                    "Expected action-specific fields for \(tool): \(names). Keep required metadata. Do not add type, wrappers or extra fields.")
    }

    static func integer(_ field: String) -> Self {
        Self("\(field) 必须是整数", "Use a JSON integer for \(field), not a string, float or boolean.")
    }
}

enum ReplanReason: Error, Equatable {
    case missingFocus(String, code: Int32 = AXError.noValue.rawValue)
    case repeatedEnter
    case spotlight
    case switchLoop

    var instruction: String {
        switch self {
        case .missingFocus(let type, _):
            return "Focus not confirmed; \(type) not sent. Recheck the image. Focus the field or wait. Never blindly retype."
        case .repeatedEnter:
            return "Duplicate Enter blocked. Inspect results, wait if loading, or finish if done. Do not resubmit."
        case .spotlight:
            return "Spotlight was NOT opened. Do not type a search. Click the intended app in the visible Dock or its window."
        case .switchLoop:
            return "App switching stopped to avoid a loop. No new shortcut was sent. Do not use cmd+tab or cmd+shift+tab again. Click the intended visible window or Dock icon, finish if done, or report infeasible."
        }
    }

    var status: String {
        switch self {
        case .missingFocus(let type, let code): return "未确认输入焦点（AX \(code)），未发送 \(type)"
        case .repeatedEnter: return "已拦截重复回车"
        case .spotlight: return "已拦截 ⌘空格，未打开聚焦搜索"
        case .switchLoop: return "已停止重复切换应用，未再发送快捷键"
        }
    }
}

struct InputRecovery {
    static let limit = 3
    private(set) var attempts = 0
    private(set) var reason: ReplanReason?
    private(set) var formatAttempts = 0
    private(set) var replyProblem: ReplyProblem?

    var feedback: String? {
        let notes = [reason?.instruction, replyProblem?.instruction].compactMap { $0 }
        return notes.isEmpty ? nil : notes.joined(separator: " ")
    }

    mutating func requestFormat(_ problem: ReplyProblem) throws {
        guard formatAttempts < Self.limit else {
            let preceding = reason.map { "此前：\($0.status)。" } ?? ""
            throw AgentError("\(problem.message)，已重试 \(Self.limit) 次，本步未执行。\(preceding)")
        }
        formatAttempts += 1
        replyProblem = problem
    }

    mutating func request(_ issue: ReplanReason) throws {
        replyProblem = nil
        guard attempts < Self.limit else {
            let hint: String
            switch issue {
            case .missingFocus: hint = "请点入目标输入框，确认光标出现后再继续。"
            case .repeatedEnter: hint = "请检查当前页面后继续。"
            case .spotlight, .switchLoop: hint = "请从 Dock 选择目标应用后继续。"
            }
            throw AgentError("\(issue.status)。已重新判断 \(Self.limit) 次。\(hint)")
        }
        attempts += 1
        reason = issue
    }

    mutating func completed(_ action: DesktopAction, in bundleID: String?) {
        formatAttempts = 0
        replyProblem = nil
        guard action.type != "wait" else { return }
        reason = nil
        if action.isKeyboardAction && !action.isBrowserNavigation(in: bundleID) { attempts = 0 }
    }
}

enum CaptureScope: String, CaseIterable {
    case application = "应用"
    case desktop = "全桌面"

    func prompt(for mode: ConnectionMode) -> String {
        let shortcuts = " Use cmd for Mac shortcuts. Never use cmd with q/h/w/space/backspace or ctrl+alt with space/esc/escape."
        switch self {
        case .application: return "Operate only visible windows of this macOS app. Do not switch apps or use cmd+tab or cmd+shift+tab. Coordinates span the display shown in the current image." + shortcuts
        case .desktop:
            let tabs = mode == .direct ? "1...3 times for cmd+tab or 1...2 times for cmd+shift+tab (at most 4 keys total)" : "1...\(DesktopAction.maxSwitchTabs) times"
            return "Operate the macOS desktop across apps. Prefer the named app's visible window or Dock icon. For cmd+tab or cmd+shift+tab only, repeat tab \(tabs) in ONE keys array to keep Command held, e.g. [\"cmd\",\"tab\",\"tab\"] for two positions. Consecutive forward switches skip recently visited apps, even across waits. Check the next image before typing. Never cycle between apps. Each image shows one display. Use coordinates relative to this image, even after a display change." + shortcuts
        }
    }

    func accepts(original: FocusStamp, current: FocusStamp, afterSwitch: Bool = false) -> Bool {
        switch self {
        case .application: return !afterSwitch && original.pid == current.pid
        case .desktop: return !afterSwitch || original.pid != current.pid
        }
    }
}

// Scope controls what may change BETWEEN steps. A proposed action is always bound
// to the foreground window and geometry of its own screenshot, even in desktop mode.
struct FocusStamp: Equatable {
    let pid: Int32
    let windowID: UInt32?
    let bounds: CGRect?
}

struct DisplayLayout: Equatable {
    let primary: CGDirectDisplayID
    let frames: [CGDirectDisplayID: CGRect]

    static func current() throws -> DisplayLayout {
        var count: UInt32 = 0
        guard CGGetActiveDisplayList(0, nil, &count) == .success, count > 0 else {
            throw AgentError("无法获取当前显示器列表。")
        }
        var ids = [CGDirectDisplayID](repeating: 0, count: Int(count))
        guard CGGetActiveDisplayList(UInt32(ids.count), &ids, &count) == .success, Int(count) == ids.count else {
            throw AgentError("显示器正在变化，请等待稳定后重新预览。")
        }
        let primary = CGMainDisplayID()
        var frames: [CGDirectDisplayID: CGRect] = [:]
        for id in ids {
            let bounds = CGDisplayBounds(id)
            guard !bounds.isEmpty else { throw AgentError("显示器尺寸无效，请重新预览。") }
            frames[id] = bounds
        }
        guard frames[primary] != nil else { throw AgentError("显示器连接已变化，请重新预览。") }
        return DisplayLayout(primary: primary, frames: frames)
    }

    func select(window: CGRect?, previous: CGDirectDisplayID? = nil, followDisplays: Bool = false,
                pointer: CGPoint? = nil) throws -> CGDirectDisplayID {
        let preferred = previous ?? primary
        guard frames[preferred] != nil else { throw AgentError("预览屏幕已断开，请重新预览。") }
        guard let window else {
            if previous == nil, let pointer, let underPointer = frames.first(where: { $0.value.contains(pointer) }) {
                return underPointer.key
            }
            return preferred
        }
        var selected = preferred
        var largest: CGFloat = 0
        for id in frames.keys.sorted() {
            guard let frame = frames[id] else { continue }
            let overlap = frame.intersection(window)
            guard !overlap.isEmpty else { continue }
            let area = overlap.width * overlap.height
            if area > largest || (area == largest && id == preferred) {
                selected = id
                largest = area
            }
        }
        guard largest > 0 else { throw AgentError("前台窗口不在任何可见屏幕上，请移回可见区域后继续。") }
        if let previous, selected != previous, !followDisplays {
            throw AgentError("窗口已移到另一块屏幕，未截取该屏。请移回预览屏，或停止后重新预览并允许跨屏跟随。")
        }
        return selected
    }
}

@MainActor
final class BrowserFocus {
    private var pid: pid_t?
    private var release: (() -> Void)?
    private(set) var readyBy: ContinuousClock.Instant?
    private var click: (window: FocusStamp, point: CGPoint)?

    func prepare(for window: FocusStamp, in bundleID: String?, setEnhancedUI: @escaping (Bool) -> AXError) throws {
        if click?.window != window { click = nil }
        let target = DesktopAction.chromiumIDs.contains(bundleID?.lowercased() ?? "") ? window.pid : nil
        guard target != pid else { return }
        end()
        guard let target else { return }
        let result = setEnhancedUI(true)
        if result == .apiDisabled { throw AgentError("辅助功能权限已关闭。") }
        pid = target
        if result == .success || result == .notImplemented {
            release = { _ = setEnhancedUI(false) }
            readyBy = .now.advanced(by: .seconds(3))
        }
    }

    func end() {
        release?()
        release = nil
        pid = nil
        readyBy = nil
        click = nil
    }

    func completed(_ action: DesktopAction, window: FocusStamp, screen: CGRect) {
        guard pid == window.pid else { return }
        if action.type == "wait" || action.type == "text" { return }
        click = nil
        guard action.type == "tap" || action.type == "double_click", window.windowID != nil,
              let point = try? action.point(action.x, action.y, in: screen),
              window.bounds?.contains(point) == true else { return }
        click = (window, point)
    }

    func inputPoint(for action: DesktopAction, window: FocusStamp) -> CGPoint? {
        guard action.type == "text" || action.isReturnKey, click?.window == window else { return nil }
        return click?.point
    }

    static func checkSubrole(_ subrole: String?) throws {
        if subrole == kAXSecureTextFieldSubrole { throw AgentError("不操作密码输入框。") }
    }

    static func isInput(_ role: String) -> Bool {
        [kAXTextFieldRole, kAXTextAreaRole, kAXComboBoxRole].contains(role)
    }

    static func verifyClick<Node>(_ hit: Node, role: (Node) throws -> String?, parent: (Node) -> Node?,
                                  isFocused: (Node) -> Bool, inActiveWindow: (Node) -> Bool,
                                  onVerified: (Node) -> Void = { _ in }) throws -> AXError {
        var node = hit
        for _ in 0..<4 {
            guard let current = try role(node) else { return .noValue }
            if isInput(current) {
                guard inActiveWindow(node) && isFocused(node) else { return .noValue }
                onVerified(node)
                return .success
            }
            guard [kAXStaticTextRole, kAXGroupRole].contains(current), let container = parent(node) else { break }
            node = container
        }
        return .noValue
    }
}

struct PageStability {
    private var previous: [UInt8] = []
    private var quietIntervals = 0

    static func sample(_ image: CGImage) -> [UInt8] {
        let width = 64, height = 40
        var sample = [UInt8](repeating: 0, count: width * height)
        let rendered = sample.withUnsafeMutableBytes { bytes -> Bool in
            guard let context = CGContext(data: bytes.baseAddress, width: width, height: height,
                                          bitsPerComponent: 8, bytesPerRow: width,
                                          space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue)
            else { return false }
            context.interpolationQuality = .medium
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        return rendered ? sample : []
    }

    static func changed(_ previous: [UInt8], _ sample: [UInt8]) -> Bool? {
        guard !previous.isEmpty, previous.count == sample.count else { return nil }
        let changes = sample.indices.filter { abs(Int(sample[$0]) - Int(previous[$0])) > 12 }.count
        return changes * 100 > sample.count
    }

    mutating func observe(_ image: CGImage) -> Bool {
        let sample = Self.sample(image)
        defer { previous = sample }
        guard let changed = Self.changed(previous, sample) else { return false }
        quietIntervals = changed ? 0 : quietIntervals + 1
        return quietIntervals >= 2
    }
}

@MainActor
final class InferenceWait {
    private var gate: AsyncStream<Void>?
    private var release: AsyncStream<Void>.Continuation?
    private(set) var needsReview = false
    private(set) var received = false
    let started = ContinuousClock.now
    let browser: BrowserFocus

    init(browser: BrowserFocus) { self.browser = browser }

    func hold() {
        guard gate == nil else { return }
        (gate, release) = AsyncStream<Void>.makeStream()
        needsReview = true
        browser.end()
    }

    func resume() {
        release?.finish()
        gate = nil
        release = nil
    }

    func receive() async throws {
        received = true
        try Task.checkCancellation()
        while let gate {
            var iterator = gate.makeAsyncIterator()
            _ = await iterator.next()
            try Task.checkCancellation()
        }
    }
}

struct LiveGoal {
    private(set) var text: String
    private(set) var steps = 0
    var trace = ActionTrace()
    var history: [DesktopAction] { trace.recent.map(\.action) }
    private var switchOrigins: Set<Int32> = []
    private var lastInputWasReturn = false
    let limit: Int
    let followDisplays: Bool

    var lastExecution: String? {
        guard let action = history.last else { return nil }
        return "上次已执行 · 第 \(steps) 步：\(action.executionSummary)"
    }

    init(_ text: String, limit: Int, followDisplays: Bool = false) throws {
        guard (1...50).contains(limit) else { throw AgentError("最大步数应为 1–50。") }
        self.text = ""
        self.limit = limit
        self.followDisplays = followDisplays
        try update(text, replace: true)
    }

    mutating func update(_ value: String, replace: Bool) throws {
        let input = value.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !input.isEmpty else { throw AgentError("请输入指令。") }
        let next = replace ? input : text + "\n" + input
        guard next.count <= 3800 else { throw AgentError("指令总长度超过 3800 字，请缩短或更换目标。") }
        text = next
        switchOrigins.removeAll()
        if replace {
            trace = ActionTrace()
            lastInputWasReturn = false
        }
    }

    func checkSubmission(_ action: DesktopAction) throws {
        if action.isReturnKey && lastInputWasReturn {
            throw ReplanReason.repeatedEnter
        }
    }

    func planSwitch(_ action: DesktopAction, from current: Int32, candidates: Set<Int32>) throws -> DesktopAction {
        guard action.switchesApp else { throw AgentError("无效的应用切换动作。") }
        guard !switchOrigins.contains(current), switchOrigins.count < DesktopAction.maxSwitchTabs,
              candidates.contains(where: { $0 != current && !switchOrigins.contains($0) }) else {
            throw ReplanReason.switchLoop
        }
        return action.skippingRecentApps(switchOrigins.count)
    }

    mutating func record(_ action: DesktopAction, decision: Decision, screen: ScreenFrame, image: Data,
                         dispatch: DispatchEvidence, from source: Int32?, includeInHistory: Bool = true) {
        guard !action.terminal else { return }
        steps += 1
        guard includeInHistory else { return }
        if action.type != "wait" { lastInputWasReturn = action.isReturnKey }
        if action.switchesApp, let source { switchOrigins.insert(source) }
        else if action.type != "wait" { switchOrigins.removeAll() }
        trace.append(action, step: steps, decision: decision, screen: screen, image: image, dispatch: dispatch)
    }
}

enum ConnectionMode: String, CaseIterable {
    case openAI = "OpenAI 模式"
    case direct = "直连模式"

    var inferencePath: String {
        self == .openAI ? "chat/completions" : "internal/v1/model/infer"
    }
    var modelsPath: String { self == .openAI ? "models" : "health" }
}

final class NoRedirect: NSObject, URLSessionTaskDelegate {
    func urlSession(_ session: URLSession, task: URLSessionTask,
                    willPerformHTTPRedirection response: HTTPURLResponse, newRequest request: URLRequest,
                    completionHandler: @escaping (URLRequest?) -> Void) { completionHandler(nil) }
}

struct Gateway {
    let mode: ConnectionMode
    let base: URL
    private let token: String

    // Allow only canonical dotted-decimal RFC 1918 literals, not hostnames or abbreviated IPs.
    private static func isPrivateIPv4(_ host: String) -> Bool {
        let octets = host.split(separator: ".", omittingEmptySubsequences: false).compactMap { UInt8($0) }
        guard octets.count == 4, octets.map({ String($0) }).joined(separator: ".") == host else { return false }
        return octets[0] == 10 || (octets[0] == 172 && (16...31).contains(octets[1]))
            || (octets[0] == 192 && octets[1] == 168)
    }

    static func baseURL(mode: ConnectionMode, address: String) throws -> URL {
        let input = address.trimmingCharacters(in: .whitespacesAndNewlines)
        guard var parts = URLComponents(string: input), let host = parts.host?.lowercased(), !host.isEmpty,
              parts.user == nil, parts.password == nil, parts.query == nil, parts.fragment == nil,
              (1...65535).contains(parts.port ?? 443) else { throw AgentError("地址或端口无效，请勿附带账号、参数或令牌。") }
        let path = parts.percentEncodedPath
        let endpoint = "/" + mode.inferencePath
        if mode == .openAI {
            var prefix = path.hasSuffix("/") ? String(path.dropLast()) : path
            if prefix.hasSuffix(endpoint) { prefix.removeLast(endpoint.count) }
            guard !prefix.contains("%"), !prefix.contains("//"), !prefix.hasSuffix("/models"),
                  !prefix.split(separator: "/").contains(where: { $0 == "." || $0 == ".." }) else {
                throw AgentError("请填写 API Base URL，例如 https://api.openai.com/v1。")
            }
            parts.percentEncodedPath = prefix.isEmpty && host == "api.openai.com" ? "/v1" : prefix
        } else {
            guard ["", "/", endpoint, endpoint + "/"].contains(path) else {
                throw AgentError("请输入模型根地址或完整的 /internal/v1/model/infer 地址。")
            }
            parts.percentEncodedPath = ""
        }
        let local = ["localhost", "127.0.0.1"].contains(host)
        let privateDirect = mode == .direct && isPrivateIPv4(host)
        guard parts.scheme == "https" || (parts.scheme == "http" && (local || privateDirect)) else {
            throw AgentError(mode == .direct ? "HTTP 直连仅支持内网 IPv4 或本机地址，其他地址请使用 HTTPS。" : "OpenAI 模式需要 HTTPS 或本机转发。")
        }
        guard let url = parts.url, url.host?.lowercased() == host else { throw AgentError("地址无效。") }
        return url
    }

    static func needsConsent(_ base: URL) -> Bool {
        base.scheme == "http" && isPrivateIPv4(base.host ?? "")
    }

    init(mode: ConnectionMode, address: String, token: String, allowPlainHTTP: Bool = false) throws {
        let base = try Self.baseURL(mode: mode, address: address)
        guard !Self.needsConsent(base) || allowPlainHTTP else {
            throw AgentError("请先确认内网 HTTP 明文传输风险。")
        }
        let secret = token.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !secret.isEmpty, secret.utf8.allSatisfy({ (33...126).contains($0) }) else {
            throw AgentError("请填写对应连接模式的令牌，不要加 Bearer 前缀。")
        }
        self.mode = mode
        self.base = base
        self.token = secret
    }

    // Reuse the connection between successive steps. No cookies, URL cache or redirects.
    private static let session: URLSession = {
        let config = URLSessionConfiguration.ephemeral
        config.httpShouldSetCookies = false
        config.urlCache = nil
        config.urlCredentialStorage = nil
        return URLSession(configuration: config, delegate: NoRedirect(), delegateQueue: nil)
    }()

    private func send(_ path: String, body: Data? = nil) async throws -> Data {
        var request = URLRequest(url: base.appendingPathComponent(path), timeoutInterval: body == nil ? 12 : 125)
        request.httpMethod = body == nil ? "GET" : "POST"
        request.setValue("Bearer " + token, forHTTPHeaderField: "Authorization")
        if let body {
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
            request.httpBody = body
        }
        try Task.checkCancellation()
        let (data, response) = try await Self.session.data(for: request)
        try Task.checkCancellation()
        guard let http = response as? HTTPURLResponse else { throw AgentError("服务未返回 HTTP 响应。") }
        switch http.statusCode {
        case 200: return data
        case 401, 403: throw AgentError(mode == .openAI ? "请检查 API Key 和模型访问权限。" : "请检查模型服务推理令牌。")
        case 404 where mode == .openAI && body == nil: throw AgentError("未找到 /models，请核对 API 前缀或手动填写模型 ID。")
        case 429: throw AgentError("请求过于频繁或服务额度不足。")
        case 404: throw AgentError("接口或模型不存在，请检查连接模式、根地址和模型版本。")
        case 400, 422: throw AgentError(mode == .openAI ? "请检查模型 ID 及是否支持多图输入和原生工具调用。" : "请检查 desktop-tool-v7 模型、截图和工具格式。")
        case 503: throw AgentError("模型服务暂不可用。")
        default: throw AgentError("请求失败：HTTP \(http.statusCode)，未执行动作。")
        }
    }

    func versions() async throws -> [String] {
        let data = try await send(mode.modelsPath)
        return try decodeVersions(data)
    }

    func decodeVersions(_ data: Data) throws -> [String] {
        struct Catalog: Decodable {
            struct Model: Decodable { let id: String }
            let data: [Model]
        }
        struct Health: Decodable { let loaded_versions: [String]; let swapping: Bool? }
        if mode == .openAI {
            guard let list = try? JSONDecoder().decode(Catalog.self, from: data) else {
                throw AgentError("模型列表格式不兼容，请手动填写模型 ID。")
            }
            return Set(list.data.map(\.id).filter { !$0.isEmpty }).sorted()
        }
        let health = try JSONDecoder().decode(Health.self, from: data)
        if health.swapping == true { throw AgentError("服务正在切换模型，请稍后再试。") }
        return health.loaded_versions
    }

    func next(model: String, run: LiveGoal, screen: ScreenFrame, scope: CaptureScope, recovery: InputRecovery) async throws -> Decision {
        let id = UUID().uuidString
        let body = try payload(id: id, model: model, run: run, screen: screen, scope: scope, recovery: recovery)
        let data = try await send(mode.inferencePath, body: body)
        return try decodeDecision(data, id: id, model: model, scope: scope, run: run, app: screen.app)
    }
}
