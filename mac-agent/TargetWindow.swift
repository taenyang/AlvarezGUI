import AppKit
import ApplicationServices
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
    let frame: CGRect
    private let displayID: CGDirectDisplayID
    private let displayBounds: CGRect
    private let filter: SCContentFilter
    var name: String { scope == .desktop ? "主屏全桌面" : app.localizedName ?? "目标应用" }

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
                                    expected: FocusStamp? = nil, returning: Bool = false) async throws -> (NSRunningApplication, FocusStamp) {
        var previous: FocusStamp?
        for _ in 0..<25 {
            try Task.checkCancellation()
            if let (app, current) = front(),
               current.windowID != nil || scope == .desktop,
               original.map({ scope.accepts(original: $0, current: current) }) ?? true,
               !returning || current.pid == original?.pid,
               expected == nil || expected == current {
                if previous == current { return (app, current) }
                previous = current
            } else { previous = nil }
            try await Task.sleep(nanoseconds: 80_000_000)
        }
        if expected != nil { throw FocusChanged() }
        switch scope {
        case .window: throw AgentError("未能定位原窗口。请选中目标窗口，或改用「应用」范围处理弹窗。")
        case .application: throw AgentError("目标应用不在前台。跨应用操作请选择「全桌面」。")
        case .desktop: throw AgentError("主屏焦点未稳定，请退出切换动画后再试。")
        }
    }

    func activate(requireSameFrame: Bool) async throws {
        let returning = NSApp.isActive
        if returning || requireSameFrame {
            guard !app.isTerminated else { throw AgentError("目标应用已关闭，请重新选择。") }
            // Activation is asynchronous and can report false even during a successful handoff.
            if NSWorkspace.shared.frontmostApplication?.processIdentifier != focus.pid {
                _ = app.activate(options: [])
            }
        }
        _ = try await Self.stableFront(scope: scope, original: focus,
                                       expected: requireSameFrame ? focus : nil, returning: returning)
    }

    static func capture(scope: CaptureScope, following previous: TargetWindow? = nil) async throws -> (TargetWindow, NSImage, Data) {
        let displayID = CGMainDisplayID()
        let screen = CGDisplayBounds(displayID)
        if let previous {
            guard previous.scope == scope, previous.displayID == displayID, previous.displayBounds == screen else {
                throw AgentError("主屏或操作范围已变化，请停止并重新选择。")
            }
        }
        let (app, stamp) = try await stableFront(scope: scope, original: previous?.focus)
        if scope != .desktop, let previous, previous.app.isTerminated { throw AgentError("目标应用已退出。") }
        if scope != .window && restricted(app) { throw AgentError("当前是受保护应用，不捕获该画面。") }
        if let bounds = stamp.bounds, !screen.intersects(bounds) { throw AgentError("请将前台窗口移到主屏。") }
        let filter: SCContentFilter
        let frame: CGRect
        if scope == .window, let previous, previous.focus == stamp {
            filter = previous.filter
            frame = previous.frame
        } else {
            let list = try await SCShareableContent.excludingDesktopWindows(scope != .desktop, onScreenWindowsOnly: true)
            guard let display = list.displays.first(where: { $0.displayID == displayID }) else {
                throw AgentError("无法获取主显示器。")
            }
            switch scope {
            case .window:
                guard let window = list.windows.first(where: { $0.windowID == stamp.windowID && $0.owningApplication?.processID == stamp.pid }),
                      let bounds = stamp.bounds, bounds.width >= 100, bounds.height >= 80, screen.contains(bounds) else {
                    throw AgentError("请使用完全位于主屏内的普通窗口。")
                }
                frame = bounds
                filter = SCContentFilter(desktopIndependentWindow: window)
            case .application:
                guard let selected = list.applications.first(where: { $0.processID == stamp.pid }) else {
                    throw AgentError("目标应用不在可捕获列表中。")
                }
                frame = screen
                filter = SCContentFilter(display: display, including: [selected], exceptingWindows: [])
            case .desktop:
                let excluded = list.applications.filter {
                    $0.processID == getpid() || blocked.contains($0.bundleIdentifier.lowercased())
                }
                frame = screen
                filter = SCContentFilter(display: display, excludingApplications: excluded, exceptingWindows: [])
                if #available(macOS 14.2, *) { filter.includeMenuBar = true }
            }
        }
        let target = TargetWindow(scope: scope, app: app, focus: stamp, frame: frame,
                                  displayID: displayID, displayBounds: screen, filter: filter)
        if previous != nil || scope != .window { try target.checkAutomaticTarget() }
        let (preview, data) = try await target.snapshot()
        if previous != nil || scope != .window { try target.checkAutomaticTarget() }
        return (target, preview, data)
    }

    private func snapshot() async throws -> (NSImage, Data) {
        try Task.checkCancellation()
        try checkFocus()
        let config = SCStreamConfiguration()
        let scale = min(1.0, 1600 / max(frame.width, frame.height))
        config.width = Int(frame.width * scale)
        config.height = Int(frame.height * scale)
        config.showsCursor = false
        if scope == .window { config.ignoreShadowsSingleWindow = true }
        let image = try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: config)
        try Task.checkCancellation()
        try checkFocus()
        guard let data = NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:]),
              data.count < 8 * 1024 * 1024 else { throw AgentError("截图过大，请降低主屏分辨率。") }
        return (NSImage(cgImage: image, size: frame.size), data)
    }

    private func checkFocus(at point: CGPoint? = nil) throws {
        guard CGMainDisplayID() == displayID, CGDisplayBounds(displayID) == displayBounds,
              !app.isTerminated, Self.front()?.1 == focus else { throw FocusChanged() }
        guard let point else { return }
        guard frame.contains(point), displayBounds.contains(point) else { throw AgentError("动作超出所选范围。") }
        for row in Self.visibleWindows() {
            guard let rect = Self.rect(row), rect.contains(point),
                  (row[kCGWindowAlpha as String] as? NSNumber)?.doubleValue != 0 else { continue }
            let owner = (row[kCGWindowOwnerPID as String] as? NSNumber)?.int32Value
            let window = (row[kCGWindowNumber as String] as? NSNumber)?.uint32Value
            switch scope {
            case .window:
                guard window == focus.windowID else { throw AgentError("点击位置被遮挡，未执行。") }
            case .application:
                guard owner == focus.pid else { throw AgentError("点击位置不属于选定应用。") }
            case .desktop:
                // macOS draws the menu bar in a WindowServer-owned layer.
                if (row[kCGWindowLayer as String] as? Int) == Int(CGWindowLevelForKey(.mainMenuWindow)),
                   (row[kCGWindowOwnerName as String]) == "Window Server", rect.height <= 64 { return }
                guard let owner, let process = NSRunningApplication(processIdentifier: owner),
                      !Self.restricted(process) else { throw AgentError("点击位置属于受保护或未知的应用。") }
            }
            return
        }
        if scope != .desktop { throw AgentError("未能确认点击位置属于选定范围。") }
    }

    func checkAutomaticTarget() throws {
        try checkFocus()
        guard !isRestricted else { throw AgentError("此应用不支持连续操作。") }
        try checkInput(requireFocus: false)
    }

    private func checkInput(requireFocus: Bool) throws {
        let element = AXUIElementCreateApplication(focus.pid)
        var focused: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, kAXFocusedUIElementAttribute as CFString, &focused) == .success,
              let focused, CFGetTypeID(focused) == AXUIElementGetTypeID() else {
            if requireFocus { throw AgentError("无法核对输入焦点，请先手动选中目标控件。") }
            return
        }
        var role: CFTypeRef?
        AXUIElementCopyAttributeValue(focused as! AXUIElement, kAXSubroleAttribute as CFString, &role)
        if role as? String == "AXSecureTextField" { throw AgentError("不操作密码输入框。") }
    }

    func perform(_ action: DesktopAction) async throws {
        try action.validate()
        guard AXIsProcessTrusted() else { throw AgentError("需要在隐私与安全性中授予辅助功能权限。") }
        guard !action.terminal else { return }
        try Task.checkCancellation()
        try checkFocus()
        if scope != .window { try checkAutomaticTarget() }
        if ["text", "hotkey", "enter"].contains(action.type) {
            guard let bounds = focus.bounds, displayBounds.contains(bounds) else {
                throw AgentError("输入前请将目标窗口完整移至主屏。")
            }
            try checkInput(requireFocus: true)
        }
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
            for (index, char) in (action.text ?? "").enumerated() {
                if index % 8 == 0 {
                    try await Task.sleep(nanoseconds: 15_000_000)
                    try checkFocus()
                    try checkInput(requireFocus: true)
                }
                let units = Array(String(char).utf16)
                guard units.count <= 20 else { throw AgentError("暂不支持此复合字符。") }
                try key(0, flags: [], text: units)
            }
        case "hotkey", "enter":
            let (code, flags) = try action.keyPress()
            try key(code, flags: flags)
        case "wait": try await Task.sleep(nanoseconds: UInt64(action.duration_ms ?? 0) * 1_000_000)
        default: throw AgentError("不支持的动作。")
        }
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
