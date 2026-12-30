import AppKit
import ApplicationServices
import Carbon.HIToolbox
import ScreenCaptureKit

struct FocusChanged: LocalizedError {
    var errorDescription: String? { "截图后焦点或窗口位置发生变化，已丢弃旧动作。请重新截图。" }
}

/// Immutable per-frame binding. Following a new window creates a new binding; it never
/// changes which window an outstanding inference may act on.
@MainActor
struct TargetWindow {
    let scope: CaptureScope
    let app: NSRunningApplication
    let focus: FocusStamp
    private let frame: CGRect
    let displayID: CGDirectDisplayID
    private let layout: DisplayLayout
    private let filter: SCContentFilter
    var hasMultipleDisplays: Bool { layout.frames.count > 1 }
    var name: String {
        let target = scope == .desktop ? "全桌面" : app.localizedName ?? "目标应用"
        let screen = displayID == layout.primary ? "主屏" : "副屏"
        return "\(target) · \(screen) \(Int(frame.width))×\(Int(frame.height))"
    }

    private static let blocked: Set<String> = [
        "com.apple.terminal", "com.googlecode.iterm2", "com.apple.systempreferences",
        "com.apple.keychainaccess", "com.apple.passwords", "com.apple.securityagent",
        "com.apple.scripteditor2", "com.apple.automator", "com.apple.shortcuts",
        "com.apple.loginwindow", "com.1password.1password", "com.apple.notificationcenterui",
        "com.alvarezgui.macpreview"
    ]
    private static func restricted(_ app: NSRunningApplication) -> Bool {
        guard let bundle = app.bundleIdentifier?.lowercased() else { return true }
        return app.processIdentifier == getpid() || blocked.contains(bundle)
    }
    var isRestricted: Bool { Self.restricted(app) }

    func prepareAction(_ action: DesktopAction, for run: LiveGoal) throws -> DesktopAction {
        guard action.switchesApp else { return action }
        try action.validate(scope: scope)
        let candidates = NSWorkspace.shared.runningApplications.filter {
            !$0.isTerminated && $0.activationPolicy == .regular && !Self.restricted($0)
        }
        return try run.planSwitch(action, from: focus.pid, candidates: Set(candidates.map(\.processIdentifier)))
    }

    private static func visibleWindows() -> [[String: Any]] {
        CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] ?? []
    }
    private static func rect(_ row: [String: Any]) -> CGRect? {
        guard let bounds = row[kCGWindowBounds as String] as? [String: NSNumber],
              let x = bounds["X"], let y = bounds["Y"], let w = bounds["Width"], let h = bounds["Height"] else { return nil }
        return CGRect(x: x.doubleValue, y: y.doubleValue, width: w.doubleValue, height: h.doubleValue)
    }
    private static func front() -> (NSRunningApplication, FocusStamp)? {
        guard let frontApp = NSWorkspace.shared.frontmostApplication, !frontApp.isTerminated,
              frontApp.processIdentifier != getpid() else { return nil }
        let pid = frontApp.processIdentifier
        // A floating utility or transparent window from another process is not the key window.
        let row = visibleWindows().first { item in
            guard (item[kCGWindowOwnerPID as String] as? NSNumber)?.int32Value == pid,
                  (item[kCGWindowLayer as String] as? Int) == 0,
                  (item[kCGWindowAlpha as String] as? NSNumber)?.doubleValue != 0,
                  let bounds = rect(item) else { return false }
            return bounds.width > 1 && bounds.height > 1
        }
        let id = (row?[kCGWindowNumber as String] as? NSNumber)?.uint32Value
        return (frontApp, FocusStamp(pid: pid, windowID: id, bounds: row.flatMap { rect($0) }))
    }

    private static func stableFront(scope: CaptureScope, original: FocusStamp?,
                                    returning: Bool = false, afterSwitch: Bool = false) async throws -> (NSRunningApplication, FocusStamp) {
        var previous: FocusStamp?
        for _ in 0..<25 {
            try Task.checkCancellation()
            if let (app, current) = front(),
               current.windowID != nil || scope == .desktop,
               original.map({ scope.accepts(original: $0, current: current, afterSwitch: afterSwitch) }) ?? true,
               !returning || current.pid == original?.pid {
                if previous == current { return (app, current) }
                previous = current
            } else { previous = nil }
            try await Task.sleep(nanoseconds: 80_000_000)
        }
        if afterSwitch { throw AgentError("已发送切换快捷键，但未确认新应用到达前台。请从 Dock 选择目标应用后继续。") }
        switch scope {
        case .application: throw AgentError("目标应用不在前台。跨应用操作请选择「全桌面」。")
        case .desktop: throw AgentError("前台窗口未稳定，请等待切换动画结束后再试。")
        }
    }

    @discardableResult
    func requestActivation() throws -> Bool {
        let returning = NSApp.isActive
        if returning {
            guard !app.isTerminated else { throw AgentError("目标应用已关闭，请重新选择。") }
            // Activation is asynchronous and can report false even during a successful handoff.
            if NSWorkspace.shared.frontmostApplication?.processIdentifier != focus.pid {
                _ = app.activate(options: [])
            }
        }
        return returning
    }

    func activate() async throws {
        let returning = try requestActivation()
        _ = try await Self.stableFront(scope: scope, original: focus, returning: returning)
    }

    func verifyResume(original: Data) async throws {
        _ = try await Self.stableFront(scope: scope, original: focus, returning: true)
        guard CGPreflightScreenCaptureAccess(), AXIsProcessTrusted() else {
            throw AgentError("屏幕录制或辅助功能权限已关闭。")
        }
        let (_, latest) = try await snapshot(settlePage: false)
        guard latest == original else { throw FocusChanged() }
    }

    static func capture(scope: CaptureScope, following previous: TargetWindow? = nil,
                        followDisplays: Bool = false, settlePage: Bool = false) async throws -> (TargetWindow, NSImage, Data) {
        let (app, stamp) = try await stableFront(scope: scope, original: previous?.focus)
        if scope != .desktop, let previous, previous.app.isTerminated { throw AgentError("目标应用已退出。") }
        guard !restricted(app) else { throw AgentError("当前是受保护应用，不捕获该画面。") }
        let layout = try DisplayLayout.current()
        if let previous, previous.scope != scope || previous.layout != layout {
            throw AgentError("显示器布局或操作范围已变化，请停止并重新预览。")
        }
        let pointer = stamp.bounds == nil && previous == nil ? CGEvent(source: nil)?.location : nil
        let displayID = try layout.select(window: stamp.bounds, previous: previous?.displayID,
                                          followDisplays: followDisplays, pointer: pointer)
        let list = try await SCShareableContent.excludingDesktopWindows(scope != .desktop, onScreenWindowsOnly: true)
        guard let screen = layout.frames[displayID], let display = list.displays.first(where: { $0.displayID == displayID }) else {
            throw AgentError("无法捕获目标显示器，请检查连接后重新预览。")
        }
        let filter: SCContentFilter
        switch scope {
        case .application:
            guard let selected = list.applications.first(where: { $0.processID == stamp.pid }) else {
                throw AgentError("目标应用不在可捕获列表中。")
            }
            filter = SCContentFilter(display: display, including: [selected], exceptingWindows: [])
        case .desktop:
            let excluded = list.applications.filter {
                $0.processID == getpid() || blocked.contains($0.bundleIdentifier.lowercased())
            }
            filter = SCContentFilter(display: display, excludingApplications: excluded, exceptingWindows: [])
            if #available(macOS 14.2, *) { filter.includeMenuBar = true }
        }
        let target = TargetWindow(scope: scope, app: app, focus: stamp, frame: screen, displayID: displayID,
                                  layout: layout, filter: filter)
        let (preview, data) = try await target.snapshot(settlePage: settlePage)
        return (target, preview, data)
    }

    private func snapshot(settlePage: Bool) async throws -> (NSImage, Data) {
        let config = SCStreamConfiguration()
        let scale = min(1.0, 1600 / max(frame.width, frame.height))
        config.width = Int(frame.width * scale)
        config.height = Int(frame.height * scale)
        config.showsCursor = false
        func nextFrame() async throws -> CGImage {
            try Task.checkCancellation()
            try checkAutomaticTarget()
            let image = try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: config)
            try Task.checkCancellation()
            try checkAutomaticTarget()
            return image
        }
        var image = try await nextFrame()
        if settlePage {
            var stability = PageStability()
            for _ in 0..<6 {
                if stability.observe(image) { break }
                try await Task.sleep(nanoseconds: 250_000_000)
                image = try await nextFrame()
            }
        }
        guard let data = NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:]),
              data.count < 8 * 1024 * 1024 else { throw AgentError("截图过大，请降低目标屏幕分辨率。") }
        return (NSImage(cgImage: image, size: frame.size), data)
    }

    private func checkFocus(at point: CGPoint? = nil) throws {
        guard try DisplayLayout.current() == layout else {
            throw AgentError("显示器布局已变化，已丢弃旧动作。请停止并重新预览。")
        }
        guard !app.isTerminated, Self.front()?.1 == focus else { throw FocusChanged() }
        guard let point else { return }
        guard frame.contains(point) else { throw AgentError("动作超出所选范围。") }
        for row in Self.visibleWindows() {
            guard let rect = Self.rect(row), rect.contains(point),
                  (row[kCGWindowAlpha as String] as? NSNumber)?.doubleValue != 0 else { continue }
            let owner = (row[kCGWindowOwnerPID as String] as? NSNumber)?.int32Value
            switch scope {
            case .application:
                guard owner == focus.pid else { throw AgentError("点击位置不属于选定应用。") }
            case .desktop:
                // macOS draws the menu bar in a WindowServer-owned layer.
                if (row[kCGWindowLayer as String] as? Int) == Int(CGWindowLevelForKey(.mainMenuWindow)),
                   (row[kCGWindowOwnerName as String] as? String) == "Window Server", rect.height <= 64 { return }
                guard let owner, let process = NSRunningApplication(processIdentifier: owner),
                      !Self.restricted(process) else { throw AgentError("点击位置属于受保护或未知的应用。") }
            }
            return
        }
        if scope != .desktop { throw AgentError("未能确认点击位置属于选定范围。") }
    }

    func prepareBrowserFocus(_ browser: BrowserFocus) throws {
        try checkFocus()
        guard !isRestricted, AXIsProcessTrusted() else { throw AgentError("无法确认目标应用或辅助功能权限。") }
        try browser.prepare(for: focus, in: app.bundleIdentifier) { [app] enabled in
            guard !app.isTerminated else { return .invalidUIElement }
            let element = AXUIElementCreateApplication(app.processIdentifier)
            AXUIElementSetMessagingTimeout(element, 0.4)
            return AXUIElementSetAttributeValue(element, "AXEnhancedUserInterface" as CFString,
                                                enabled ? kCFBooleanTrue : kCFBooleanFalse)
        }
    }

    private func inspect(_ element: AXUIElement, requireInput: Bool) throws -> AXError {
        var owner: pid_t = 0
        guard AXUIElementGetPid(element, &owner) == .success, owner == focus.pid else { throw FocusChanged() }
        var subrole: CFTypeRef?
        let result = AXUIElementCopyAttributeValue(element, kAXSubroleAttribute as CFString, &subrole)
        try BrowserFocus.checkSubrole(subrole as? String)
        guard [.success, .attributeUnsupported, .noValue].contains(result) else { return result }
        if requireInput {
            guard let role = Self.attribute(element, kAXRoleAttribute) as? String,
                  BrowserFocus.isInput(role) else { return .noValue }
        }
        return .success
    }

    private static func attribute(_ element: AXUIElement, _ name: String) -> CFTypeRef? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, name as CFString, &value) == .success else { return nil }
        return value
    }

    private func checkClickedInput(at point: CGPoint, onVerified: (AXUIElement) -> Void) throws -> AXError {
        try checkFocus(at: point)
        var hit: AXUIElement?
        let result = AXUIElementCopyElementAtPosition(AXUIElementCreateSystemWide(), Float(point.x), Float(point.y), &hit)
        guard result == .success, let hit else { return result == .success ? .noValue : result }
        return try BrowserFocus.verifyClick(hit, role: { node in
            guard try inspect(node, requireInput: false) == .success else { return nil }
            return Self.attribute(node, kAXRoleAttribute) as? String
        }, parent: { node in
            guard let parent = Self.attribute(node, kAXParentAttribute),
                  CFGetTypeID(parent) == AXUIElementGetTypeID() else { return nil }
            return (parent as! AXUIElement)
        }, isFocused: { node in
            (Self.attribute(node, kAXFocusedAttribute) as? Bool) == true
        }, inActiveWindow: { node in
            let application = AXUIElementCreateApplication(focus.pid)
            guard let active = Self.attribute(application, kAXFocusedWindowAttribute),
                  let window = Self.attribute(node, kAXWindowAttribute),
                  CFGetTypeID(active) == AXUIElementGetTypeID(), CFGetTypeID(window) == AXUIElementGetTypeID() else { return false }
            return CFEqual(window, active)
        }, onVerified: onVerified)
    }

    @discardableResult
    func checkAutomaticTarget(requireInput: Bool = false, onVerified: (AXUIElement) -> Void = { _ in }) throws -> AXError {
        try checkFocus()
        guard !isRestricted else { throw AgentError("此应用受保护，无法操作。") }
        let element = AXUIElementCreateApplication(focus.pid)
        var focused: CFTypeRef?
        var result = AXUIElementCopyAttributeValue(element, kAXFocusedUIElementAttribute as CFString, &focused)
        if result == .noValue || result == .attributeUnsupported || result == .invalidUIElement {
            focused = nil
            result = AXUIElementCopyAttributeValue(AXUIElementCreateSystemWide(), kAXFocusedUIElementAttribute as CFString, &focused)
        }
        guard result == .success else { return result }
        guard let focused, CFGetTypeID(focused) == AXUIElementGetTypeID() else {
            return .invalidUIElement
        }
        let field = focused as! AXUIElement
        let status = try inspect(field, requireInput: requireInput)
        if status == .success { onVerified(field) }
        return status
    }

    private func keyboardFocus(for action: DesktopAction, browser: BrowserFocus, binding: inout TextInputFocus) throws -> AXError {
        guard AXIsProcessTrusted() else { throw AgentError("辅助功能权限已关闭。") }
        let requireInput = action.type == "text" && DesktopAction.chromiumIDs.contains(app.bundleIdentifier?.lowercased() ?? "")
        var field: AXUIElement?
        var result = try checkAutomaticTarget(requireInput: requireInput) { field = $0 }
        if [.noValue, .attributeUnsupported, .invalidUIElement].contains(result),
           let point = browser.inputPoint(for: action, window: focus) {
            result = try checkClickedInput(at: point) { field = $0 }
        }
        guard !IsSecureEventInputEnabled() else { throw AgentError("系统正在保护键盘输入，未继续操作。") }
        try checkFocus()
        if action.type == "text" && result == .success { return try binding.verify(field) }
        return result
    }

    private func hitRole(at point: CGPoint) -> String? {
        let system = AXUIElementCreateSystemWide()
        AXUIElementSetMessagingTimeout(system, 0.15)
        defer { AXUIElementSetMessagingTimeout(system, 0) }
        var element: AXUIElement?, owner: pid_t = 0
        guard AXUIElementCopyElementAtPosition(system, Float(point.x), Float(point.y), &element) == .success,
              let element, AXUIElementGetPid(element, &owner) == .success, owner == focus.pid else { return nil }
        AXUIElementSetMessagingTimeout(element, 0.15)
        let roles = ["AXButton", "AXTextField", "AXTextArea", "AXComboBox", "AXMenuItem", "AXMenuButton", "AXLink",
                     "AXRadioButton", "AXCheckBox", "AXPopUpButton", "AXTabGroup", "AXScrollBar", "AXImage", "AXStaticText", "AXWindow"]
        guard let role = Self.attribute(element, kAXRoleAttribute) as? String, roles.contains(role) else { return nil }
        return role
    }

    func perform(_ action: DesktopAction, browser: BrowserFocus, willDispatch: () -> Void) async throws -> DispatchEvidence {
        try action.validate(scope: scope)
        guard AXIsProcessTrusted() else { throw AgentError("需要在隐私与安全性中授予辅助功能权限。") }
        guard !action.terminal else { throw AgentError("结束信号不能下发到桌面。") }
        var evidence = DispatchEvidence()
        var binding = TextInputFocus()
        func readFocus() throws -> AXError {
            try keyboardFocus(for: action, browser: browser, binding: &binding)
        }
        try Task.checkCancellation()
        let hideFromSwitcher = action.switchesApp && NSApp.activationPolicy() == .regular && NSApp.setActivationPolicy(.accessory)
        defer { if hideFromSwitcher { NSApp.setActivationPolicy(.regular) } }
        if hideFromSwitcher { try await Task.sleep(for: .milliseconds(100)) }
        if action.isKeyboardAction {
            guard focus.bounds.map({ frame.contains($0) }) ?? (scope == .desktop && action.switchesApp && focus.windowID == nil) else {
                throw AgentError("输入前请把目标窗口完整放在当前预览的屏幕内，不要横跨两块屏幕。")
            }
            try await action.waitForKeyboardFocus(in: app.bundleIdentifier, scope: scope, readyBy: browser.readyBy, readFocus: readFocus)
        } else {
            try checkAutomaticTarget()
            if ["tap", "right_click", "double_click"].contains(action.type) {
                let point = try action.point(action.x, action.y, in: frame)
                try checkFocus(at: point)
                evidence.hitRole = hitRole(at: point)
                try checkAutomaticTarget()
            }
        }
        try Task.checkCancellation()
        willDispatch()
        switch action.type {
        case "tap", "double_click", "right_click":
            let pt = try action.point(action.x, action.y, in: frame)
            try checkFocus(at: pt)
            let right = action.type == "right_click"
            for count in 1...(action.type == "double_click" ? 2 : 1) {
                let down = try mouse(right ? .rightMouseDown : .leftMouseDown, pt, right: right)
                let up = try mouse(right ? .rightMouseUp : .leftMouseUp, pt, right: right)
                down.setIntegerValueField(.mouseEventClickState, value: Int64(count))
                up.setIntegerValueField(.mouseEventClickState, value: Int64(count))
                down.post(tap: .cghidEventTap); up.post(tap: .cghidEventTap)
            }
        case "swipe":
            let a = try action.point(action.x1, action.y1, in: frame)
            let b = try action.point(action.x2, action.y2, in: frame)
            try checkFocus(at: a); try checkFocus(at: b)
            let release = try mouse(.leftMouseUp, a)
            try mouse(.leftMouseDown, a).post(tap: .cghidEventTap)
            defer { release.post(tap: .cghidEventTap) }
            let ms = action.duration_ms ?? 300
            let steps = max(1, ms / 25)
            for i in 1...steps {
                try await Task.sleep(nanoseconds: UInt64(ms * 1_000_000 / steps))
                let t = CGFloat(i) / CGFloat(steps)
                let pt = CGPoint(x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t)
                try checkFocus(at: pt)
                release.location = pt
                try mouse(.leftMouseDragged, pt).post(tap: .cghidEventTap)
            }
        case "scroll":
            let pt = try action.point(action.x, action.y, in: frame)
            try checkFocus(at: pt)
            guard let event = CGEvent(scrollWheelEvent2Source: nil, units: .line, wheelCount: 1,
                                      wheel1: -Int32(action.dy ?? 0), wheel2: 0, wheel3: 0) else {
                throw AgentError("无法创建滚动事件")
            }
            event.location = pt; event.post(tap: .cghidEventTap)
        case "text":
            try await action.sendText(recheck: {
                let system = AXUIElementCreateSystemWide()
                AXUIElementSetMessagingTimeout(system, 0.2)
                defer { AXUIElementSetMessagingTimeout(system, 0) }
                return try readFocus()
            }) { units in
                try key(0, flags: [], text: units)
            }
        case "hotkey", "enter":
            if action.switchesApp {
                try await action.sendSwitch(scope: scope, recheck: {
                    guard AXIsProcessTrusted(), !IsSecureEventInputEnabled() else {
                        throw AgentError("键盘权限或安全输入状态已变化，已中断切换。请核对前台应用。")
                    }
                    try checkFocus()
                }, post: { $0.post(tap: .cghidEventTap) })
                let (next, _) = try await Self.stableFront(scope: scope, original: focus, afterSwitch: true)
                guard !Self.restricted(next) else { throw AgentError("已切换到受保护应用，已停止截图和操作。") }
                evidence.switchedTo = String((next.localizedName ?? next.bundleIdentifier ?? "unknown").prefix(80))
                browser.end()
            } else {
                let (code, flags) = try action.keyPress(scope: scope)
                try key(code, flags: flags)
            }
        case "wait": try await Task.sleep(nanoseconds: UInt64(action.duration_ms ?? 0) * 1_000_000)
        default: throw AgentError("不支持的动作。")
        }
        browser.completed(action, window: focus, screen: frame)
        return evidence
    }

    private func mouse(_ type: CGEventType, _ point: CGPoint, right: Bool = false) throws -> CGEvent {
        guard let event = CGEvent(mouseEventSource: nil, mouseType: type, mouseCursorPosition: point,
                                  mouseButton: right ? .right : .left) else { throw AgentError("无法创建鼠标事件") }
        return event
    }
    private func key(_ code: CGKeyCode, flags: CGEventFlags, text: [UniChar] = []) throws {
        guard let down = CGEvent(keyboardEventSource: nil, virtualKey: code, keyDown: true),
              let up = CGEvent(keyboardEventSource: nil, virtualKey: code, keyDown: false) else {
            throw AgentError("无法创建键盘事件")
        }
        down.flags = flags; up.flags = flags
        if !text.isEmpty {
            text.withUnsafeBufferPointer { buf in
                down.keyboardSetUnicodeString(stringLength: buf.count, unicodeString: buf.baseAddress!)
                up.keyboardSetUnicodeString(stringLength: buf.count, unicodeString: buf.baseAddress!)
            }
        }
        down.post(tap: .cghidEventTap); up.post(tap: .cghidEventTap)
    }
}
