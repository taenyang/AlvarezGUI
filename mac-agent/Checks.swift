import Foundation
import CoreGraphics
import ApplicationServices
import ImageIO

private extension LiveGoal {
    mutating func record(_ action: DesktopAction, from source: Int32? = nil, includeInHistory: Bool = true) {
        let decision = Decision(action: action, call: nil, transition: [:], memory: [:], recovery: nil)
        record(action, decision: decision, screen: Checks.sampleScreen, image: Checks.sampleScreen.png,
               dispatch: DispatchEvidence(), from: source, includeInHistory: includeInHistory)
    }
}

@main
struct Checks {
    static let sampleScreen = try! frame("Notes", shade: 0)

    static func frame(_ app: String, shade: CGFloat, display: UInt32 = 1) throws -> ScreenFrame {
        let canvas = CGContext(data: nil, width: 800, height: 500, bitsPerComponent: 8, bytesPerRow: 0,
                               space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue)!
        canvas.setFillColor(gray: shade, alpha: 1)
        canvas.fill(CGRect(x: 0, y: 0, width: 800, height: 500))
        let bytes = NSMutableData()
        let destination = CGImageDestinationCreateWithData(bytes, "public.png" as CFString, 1, nil)!
        CGImageDestinationAddImage(destination, canvas.makeImage()!, nil)
        precondition(CGImageDestinationFinalize(destination))
        return try ScreenFrame(app: app, display: display, png: bytes as Data)
    }

    static func chat(_ name: String, arguments: Any, callID: String = "call_1", count: Int = 1, finish: String = "tool_calls",
                     extra: ToolObject = [:]) throws -> Data {
        let function: ToolObject = ["name": name, "arguments": arguments]
        let call: ToolObject = ["type": "function", "id": callID, "function": function]
        var message: ToolObject = ["role": "assistant", "tool_calls": Array(repeating: call, count: count), "content": NSNull()]
        message.merge(extra) { _, new in new }
        return try JSONSerialization.data(withJSONObject: ["choices": [["message": message, "finish_reason": finish] as ToolObject]])
    }

    static func fixture(_ mode: ConnectionMode, name: String, fields: ToolObject = [:], callID: String = "call_1",
                        outcome: String = "unknown", memory: ToolObject = [:]) throws -> Data {
        let observation = ["previous_outcome": outcome, "observed_target": outcome == "unknown" ? "unknown" : "Search"]
        let terminal = name == "finish" || name == "infeasible"
        let intent: ToolObject = ["target": ["name": terminal ? "unknown" : "Search", "role": terminal ? "unknown" : "input"],
                                  "expected_effect": terminal ? "unknown" : "Search focused"]
        var args = fields
        if mode == .openAI {
            args["observation"] = observation
            args["memory"] = memory
            if !terminal { args["intent"] = intent }
            return try chat(name, arguments: ToolWire.string(args), callID: callID)
        }
        var transition: ToolObject = observation
        transition["app"] = "Notes"
        transition.merge(intent) { _, new in new }
        args["transition"] = transition
        args["thought"] = "not-for-storage"
        args["memory_update"] = memory
        args["type"] = name == "finish" ? "terminate" : name
        if name == "finish" { args["reason"] = "done" }
        return try JSONSerialization.data(withJSONObject: ["request_id": "r", "model_version": "m", "action": args,
            "output_format": "desktop-tool-v7", "raw_output": "must never be replayed"])
    }

    static func decode(_ json: String) throws -> DesktopAction {
        let action = try JSONDecoder().decode(DesktopAction.self, from: Data(json.utf8))
        try action.validate()
        return action
    }

    @MainActor
    static func checkInputRecovery() async throws {
        let browser = "com.apple.Safari"
        let address = try decode(#"{"type":"hotkey","keys":["command","L"]}"#)
        let find = try decode(#"{"type":"hotkey","keys":["cmd","f"]}"#)
        let paste = try decode(#"{"type":"hotkey","keys":["cmd","v"]}"#)
        let other = try decode(#"{"type":"hotkey","keys":["cmd","shift","l"]}"#)
        let enter = try decode(#"{"type":"enter"}"#)
        let alias = try decode(#"{"type":"hotkey","keys":["Return"]}"#)
        let text = try decode(#"{"type":"text","text":"查找"}"#)
        let tap = try decode(#"{"type":"tap","x":150,"y":200}"#)
        let wait = try decode(#"{"type":"wait","duration_ms":500}"#)
        precondition(!address.isBrowserNavigation(in: "com.apple.TextEdit"))
        precondition(!find.isBrowserNavigation(in: nil))
        precondition(!paste.isBrowserNavigation(in: browser) && !other.isBrowserNavigation(in: browser))
        precondition(!text.isBrowserNavigation(in: browser) && !enter.isBrowserNavigation(in: browser))
        precondition(tap.shouldSettlePage(in: browser) && !tap.shouldSettlePage(in: nil))
        precondition(alias.shouldSettlePage(in: nil) && enter.shouldSettlePage(in: browser))
        try await address.waitForKeyboardFocus(in: browser) { .noValue }
        try await find.waitForKeyboardFocus(in: "com.google.Chrome") { .noValue }
        for protected in [false, true] {
            do {
                try await address.waitForKeyboardFocus(in: browser) {
                    if protected { throw AgentError("不操作密码输入框。") }
                    return .apiDisabled
                }
                preconditionFailure("Protected input must stop even a browser shortcut")
            } catch is AgentError {}
        }
        var probes = 0
        try await text.waitForKeyboardFocus(in: browser) {
            probes += 1
            return probes == 1 ? .noValue : .success
        }
        precondition(probes == 2)
        for failure in [AXError.cannotComplete, .attributeUnsupported] {
            do {
                try await text.waitForKeyboardFocus(in: browser) { failure }
                preconditionFailure("Unverified focus sent input")
            } catch let issue as ReplanReason {
                precondition(issue == .missingFocus("text", code: failure.rawValue))
            }
        }
        let cancelled = Task { @MainActor in
            try await text.waitForKeyboardFocus(in: browser) { preconditionFailure("Cancelled input was probed") }
        }
        cancelled.cancel()
        do { try await cancelled.value; preconditionFailure("Cancellation ignored") } catch is CancellationError {}

        var run = try LiveGoal("搜索", limit: 12)
        var recovery = InputRecovery()
        probes = 0
        do {
            try await text.waitForKeyboardFocus(in: browser) { probes += 1; return .noValue }
            preconditionFailure("No text without focus")
        } catch let issue as ReplanReason {
            precondition(issue == .missingFocus("text") && probes == 6)
            try recovery.request(issue)
        }
        precondition(run.steps == 0 && run.history.isEmpty && recovery.attempts == 1)
        recovery.completed(wait, in: browser)
        precondition(recovery.reason == .missingFocus("text"))
        recovery.completed(tap, in: browser)
        precondition(recovery.reason == nil && recovery.attempts == 1)
        try recovery.request(.missingFocus("text"))
        recovery.completed(address, in: browser)
        try recovery.request(.missingFocus("text"))
        precondition(recovery.attempts == 3)
        do { try recovery.request(.missingFocus("text")); preconditionFailure("Unbounded retries") } catch is AgentError {}
        recovery.completed(text, in: browser)
        precondition(recovery.attempts == 0 && recovery.reason == nil)
        try run.checkSubmission(enter)
        run.record(enter)
        run.record(wait)
        for candidate in [enter, alias] {
            do { try run.checkSubmission(candidate); preconditionFailure("Duplicate submission") }
            catch ReplanReason.repeatedEnter {}
        }
        precondition(run.steps == 2 && run.history.count == 2)
        run.record(text)
        try run.checkSubmission(alias)
        run.record(alias)
        do { try run.checkSubmission(enter); preconditionFailure("Return alias bypassed guard") }
        catch ReplanReason.repeatedEnter {}
        try run.update("新任务", replace: true)
        try run.checkSubmission(enter)
        var longRun = try LiveGoal("提交后等结果", limit: 30)
        longRun.record(enter)
        for _ in 0..<17 { longRun.record(wait) }
        try longRun.update("检查是否已完成", replace: false)
        precondition(longRun.history.count == 16 && longRun.history.allSatisfy { $0.type == "wait" })
        do { try longRun.checkSubmission(alias); preconditionFailure("History eviction allowed resubmission") }
        catch ReplanReason.repeatedEnter {}
        longRun.record(tap)
        try longRun.checkSubmission(enter)
    }

    @MainActor
    static func checkTextDispatch() async throws {
        let short = try decode(#"{"type":"text","text":"youtube"}"#)
        let address = try decode(#"{"type":"text","text":"youtube.com"}"#)
        let mixed = try decode(#"{"type":"text","text":"youtube.com/恋人心🎵搜索"}"#)
        var output = ""
        func post(_ units: [UniChar]) { output += String(decoding: units, as: UTF16.self) }
        try await short.sendText(recheck: { preconditionFailure("No second chunk") }, post: post)
        precondition(output == "youtube")

        var binding = TextInputFocus()
        let field = AXUIElementCreateApplication(getpid())
        let other = AXUIElementCreateSystemWide()
        let initial = try binding.verify(field)
        precondition(initial == .success)
        var probes = 0
        output = ""
        try await mixed.sendText(recheck: {
            probes += 1
            if probes <= 5 { precondition(output == "youtube.") }
            switch probes {
            case 1: return .noValue
            case 2: return .cannotComplete
            case 3: return .attributeUnsupported
            case 4: return try binding.verify(nil)
            default: return try binding.verify(AXUIElementCreateApplication(getpid()))
            }
        }, post: post)
        precondition(probes == 6 && output == mixed.text)

        for failure in ["unavailable", "otherField", "password", "permission", "window"] {
            probes = 0
            output = ""
            do {
                try await address.sendText(recheck: {
                    probes += 1
                    switch failure {
                    case "unavailable": return .noValue
                    case "otherField": return try binding.verify(other)
                    case "password": try BrowserFocus.checkSubrole(kAXSecureTextFieldSubrole); return .success
                    case "permission": return .apiDisabled
                    default: throw AXTestWindowChange()
                    }
                }, post: post)
                preconditionFailure("Unverified suffix was sent")
            } catch let issue as InterruptedText {
                precondition(output == "youtube." && issue.sent == 8 && issue.total == 11)
                precondition(probes == (failure == "unavailable" ? 6 : 1))
                precondition(issue.localizedDescription.contains("8/11") && issue.feedback.contains("8 of 11"))
                precondition(!issue.feedback.contains(output) && !issue.localizedDescription.contains(output))
                if failure == "unavailable" { precondition(issue.reason.contains("AX -25212")) }
                if failure == "otherField" { precondition(issue.reason.contains("其他控件")) }
                if failure == "password" { precondition(issue.reason.contains("密码")) }
            }
        }
        output = ""
        let cancelled = Task { @MainActor in
            try await address.sendText(recheck: {
                withUnsafeCurrentTask { $0?.cancel() }
                return .noValue
            }, post: post)
        }
        do { try await cancelled.value; preconditionFailure("Ignored cancellation") } catch is CancellationError {}
        precondition(output == "youtube.")
    }

    private struct AXTestWindowChange: Error {}

    @MainActor
    static func checkBrowserFocus() async throws {
        let chrome = "com.google.Chrome"
        let screen = CGRect(x: 0, y: 0, width: 1000, height: 1000)
        let window = FocusStamp(pid: 42, windowID: 7, bounds: screen)
        let changed = FocusStamp(pid: 42, windowID: 8, bounds: screen)
        let browser = BrowserFocus()
        var requests: [Bool] = []
        try browser.prepare(for: window, in: "com.apple.Safari") { _ in preconditionFailure("Not Chromium") }
        try browser.prepare(for: window, in: chrome) { enabled in
            requests.append(enabled)
            return .notImplemented
        }
        try browser.prepare(for: window, in: chrome) { _ in preconditionFailure("Repeated activation") }
        precondition(requests == [true] && browser.readyBy != nil)

        let tap = try decode(#"{"type":"tap","x":480,"y":175}"#)
        let search = try decode(#"{"type":"text","text":"恋人心"}"#)
        let enter = try decode(#"{"type":"enter"}"#)
        let address = try decode(#"{"type":"hotkey","keys":["cmd","l"]}"#)
        precondition(browser.inputPoint(for: search, window: window) == nil)
        browser.completed(tap, window: window, screen: screen)
        precondition(browser.inputPoint(for: search, window: window) == CGPoint(x: 480, y: 175))
        precondition(browser.inputPoint(for: search, window: changed) == nil)
        precondition(browser.inputPoint(for: address, window: window) == nil)
        func hit(_ roles: [String], subrole: String? = nil, focused: Bool = true, active: Bool = true) throws -> AXError {
            try BrowserFocus.verifyClick(0, role: { index in
                if index == roles.count - 1 { try BrowserFocus.checkSubrole(subrole) }
                return roles[index]
            }, parent: { $0 + 1 < roles.count ? $0 + 1 : nil }, isFocused: { _ in focused }, inActiveWindow: { _ in active })
        }
        var probes = 0
        try await search.waitForKeyboardFocus(in: chrome, readyBy: browser.readyBy) {
            probes += 1
            if probes <= 6 { return .noValue }
            return try hit([kAXStaticTextRole, kAXGroupRole, kAXComboBoxRole])
        }
        precondition(probes == 7)
        for role in [kAXTextFieldRole, kAXTextAreaRole, kAXComboBoxRole] {
            let field = try hit([role])
            let blurred = try hit([role], focused: false)
            let different = try hit([role], active: false)
            precondition(field == .success && blurred == .noValue && different == .noValue)
        }
        let button = try hit([kAXButtonRole, kAXTextFieldRole])
        precondition(button == .noValue)
        let searchBox = try hit([kAXGroupRole, kAXTextFieldRole], subrole: kAXSearchFieldSubrole)
        precondition(searchBox == .success)
        for focused in [true, false] {
            var verified: Int?
            let result = try BrowserFocus.verifyClick(0, role: { $0 == 0 ? kAXStaticTextRole : kAXTextFieldRole },
                parent: { $0 + 1 }, isFocused: { _ in focused }, inActiveWindow: { _ in true }, onVerified: { verified = $0 })
            precondition(result == (focused ? .success : .noValue) && verified == (focused ? 1 : nil))
        }
        do {
            _ = try hit([kAXGroupRole, kAXTextFieldRole], subrole: kAXSecureTextFieldSubrole)
            preconditionFailure("Password input")
        } catch is AgentError {}
        browser.completed(search, window: window, screen: screen)
        precondition(browser.inputPoint(for: enter, window: window) != nil)
        browser.completed(enter, window: window, screen: screen)
        precondition(browser.inputPoint(for: search, window: window) == nil)
        browser.completed(tap, window: window, screen: screen)
        try browser.prepare(for: changed, in: chrome) { _ in preconditionFailure("Same process") }
        precondition(browser.inputPoint(for: search, window: window) == nil)
        browser.end()
        browser.end()
        precondition(requests == [true, false] && browser.readyBy == nil)
        do {
            try browser.prepare(for: window, in: chrome) { _ in .apiDisabled }
            preconditionFailure("Missing permission")
        } catch is AgentError {}
        try browser.prepare(for: window, in: chrome) { enabled in requests.append(enabled); return .success }
        try browser.prepare(for: changed, in: "com.apple.TextEdit") { _ in preconditionFailure("Not a browser") }
        precondition(requests == [true, false, true, false])
    }

    @MainActor
    static func checkAppSwitching() async throws {
        for mode in ConnectionMode.allCases {
            let gateway = try Gateway(mode: mode, address: "http://127.0.0.1:8600", token: String(repeating: "x", count: 32))
            func hotkey(_ keys: [String], scope: CaptureScope) throws -> DesktopAction {
                let data = try fixture(mode, name: "hotkey", fields: ["keys": keys])
                return try gateway.decodeDecision(data, id: "r", model: "m", scope: scope, run: LiveGoal("Switch", limit: 2), app: "Notes").action
            }
            for keys in [["cmd", "tab"], ["Command", "Shift", "Tab"], ["shift", "cmd", "tab"]] {
                let action = try hotkey(keys, scope: .desktop)
                precondition(action.switchesApp && !action.isReturnKey)
                precondition((try? hotkey(keys, scope: .application)) == nil)
                precondition((try? action.validate()) == nil && (try? action.switchEvents(scope: .application)) == nil)
                let events = try action.switchEvents(scope: .desktop)
                let reverse = keys.count == 3
                let codes: [Int64] = reverse ? [55, 56, 48, 48, 56, 55] : [55, 48, 48, 55]
                precondition(events.map { $0.getIntegerValueField(.keyboardEventKeycode) } == codes)
                precondition(events.first?.type == .flagsChanged && events.first?.flags == .maskCommand)
                precondition(events.last?.type == .flagsChanged && events.last?.flags == [])
                let tab = events.filter { $0.type != .flagsChanged }
                let expected: CGEventFlags = reverse ? [.maskCommand, .maskShift] : .maskCommand
                precondition(tab.map(\.type) == [.keyDown, .keyUp] && tab.allSatisfy { $0.flags == expected })
                try await action.waitForKeyboardFocus(in: "com.apple.finder", scope: .desktop) { .noValue }
                do {
                    try await action.waitForKeyboardFocus(in: nil, scope: .desktop) { .apiDisabled }
                    preconditionFailure("Disabled AX allowed an app switch")
                } catch is AgentError {}
            }
            for prefix in [["Command"], ["SHIFT", "cmd"]] {
                for count in [2, DesktopAction.maxSwitchTabs] {
                    let keys = prefix + Array(repeating: "Tab", count: count)
                    if mode == .direct && keys.count > 4 {
                        precondition((try? hotkey(keys, scope: .desktop)) == nil)
                        continue
                    }
                    let multi = try hotkey(keys, scope: .desktop)
                    precondition(multi.appSwitch?.tabs == count && multi.appSwitch?.reverse == (prefix.count == 2))
                    precondition((try? hotkey(keys, scope: .application)) == nil && (try? multi.switchEvents(scope: .application)) == nil)
                    let events = try multi.switchEvents(scope: .desktop)
                    let pairs = events.filter { $0.type != .flagsChanged }
                    let expected: CGEventFlags = prefix.count == 2 ? [.maskCommand, .maskShift] : .maskCommand
                    precondition(events.count == 2 * (count + prefix.count))
                    precondition(events.first?.flags == .maskCommand && events.last?.flags == [])
                    precondition(pairs.count == count * 2 && pairs.allSatisfy { $0.flags == expected && $0.getIntegerValueField(.keyboardEventKeycode) == 48 })
                    for (index, event) in pairs.enumerated() { precondition(event.type == (index.isMultiple(of: 2) ? .keyDown : .keyUp)) }
                }
            }
            let tooMany = ["cmd"] + Array(repeating: "tab", count: DesktopAction.maxSwitchTabs + 1)
            for keys in [tooMany, ["cmd", "tab", "q"], ["cmd", "tab", "shift", "tab"], ["shift", "tab", "tab"],
                         ["cmd", "shift", "shift", "tab"], ["cmd", "alt", "tab", "tab"], ["tab", "tab"],
                         ["cmd", "ctrl", "tab"], ["cmd", "option", "tab"], ["cmd", "command", "tab"],
                         ["cmd", "q"], ["cmd", "h"], ["command", "shift", "w"], ["cmd", "backspace"],
                         ["cmd", "shift", "space"], ["ctrl", "alt", "esc"], ["control", "option", "space"]] {
                for scope in CaptureScope.allCases { precondition((try? hotkey(keys, scope: scope)) == nil) }
            }
            let plainTab = try hotkey(["tab"], scope: .application)
            precondition(!plainTab.switchesApp)
            do {
                _ = try hotkey(["cmd", "space"], scope: .desktop)
                preconditionFailure("Spotlight must not open")
            } catch ReplanReason.spotlight {}
        }
    }

    @MainActor
    static func checkSwitchTraversal() async throws {
        func shortcut(_ keys: [String]) throws -> DesktopAction {
            let data = try JSONSerialization.data(withJSONObject: ["type": "hotkey", "keys": keys])
            let action = try JSONDecoder().decode(DesktopAction.self, from: data)
            try action.validate(scope: .desktop)
            return action
        }
        let single = try shortcut(["cmd", "tab"])
        let alias = try shortcut(["Command", "TAB"])
        let reverse = try shortcut(["cmd", "shift", "tab", "tab"])
        let wait = try decode(#"{"type":"wait","duration_ms":300}"#)
        let click = try decode(#"{"type":"tap","x":300,"y":500}"#)
        var run = try LiveGoal("找到应用", limit: 20)
        var order: [Int32] = [10, 20, 30, 40]
        for depth in 1...3 {
            let from = order[0]
            let action = try run.planSwitch(depth == 2 ? alias : single, from: from, candidates: Set(order))
            guard let chord = action.appSwitch else { preconditionFailure("Missing app switch") }
            precondition(chord.tabs == depth && !chord.reverse)
            order.insert(order.remove(at: chord.tabs), at: 0)
            precondition(order[0] == Int32((depth + 1) * 10))
            run.record(action, from: from)
            precondition(run.history.last?.appSwitch?.tabs == depth)
            if depth == 1 {
                run.record(wait)
                do { _ = try run.planSwitch(single, from: 20, candidates: [10, 20]); preconditionFailure("Two-app bounce") }
                catch ReplanReason.switchLoop {}
                let explicit = try run.planSwitch(reverse, from: 20, candidates: Set(order))
                precondition(explicit.keys == reverse.keys)
            }
        }
        precondition(run.steps == 4)
        for current in [Int32(10), 40] {
            do { _ = try run.planSwitch(reverse, from: current, candidates: Set(order)); preconditionFailure("Revisited application") }
            catch ReplanReason.switchLoop {}
        }
        run.record(click)
        let reset = try run.planSwitch(single, from: 40, candidates: Set(order))
        precondition(reset.appSwitch?.tabs == 1)
        run.record(reset, from: 40)
        try run.update("返回上一个应用", replace: false)
        let updated = try run.planSwitch(single, from: 30, candidates: [30, 40])
        precondition(updated.appSwitch?.tabs == 1)
        for source in 1...DesktopAction.maxSwitchTabs { run.record(single, from: Int32(source)) }
        do { _ = try run.planSwitch(single, from: 90, candidates: [90, 91]); preconditionFailure("Switch limit ignored") }
        catch ReplanReason.switchLoop {}
        var events: [CGEvent] = []
        var rechecks = 0
        try await reverse.sendSwitch(scope: .desktop, recheck: { rechecks += 1 }, post: { events.append($0) })
        precondition(rechecks == 1 && events.map { $0.getIntegerValueField(.keyboardEventKeycode) } == [55, 56, 48, 48, 48, 48, 56, 55])
        events.removeAll()
        do {
            try await reverse.sendSwitch(scope: .desktop, recheck: { throw AgentError("模拟焦点变化") }, post: { events.append($0) })
            preconditionFailure("Focus loss allowed a second Tab")
        } catch is AgentError {}
        precondition(events.count == 6 && events.last?.flags == [] && events[4].flags == .maskCommand)
        try await Task { @MainActor in
            var sent: [CGEvent] = []
            do {
                try await reverse.sendSwitch(scope: .desktop, recheck: {}, post: { event in
                    sent.append(event)
                    if event.type == .keyUp { withUnsafeCurrentTask { $0?.cancel() } }
                })
                preconditionFailure("Cancelled switch continued")
            } catch is CancellationError {}
            precondition(sent.count == 6 && sent.last?.flags == [] && sent[4].flags == .maskCommand)
        }.value
    }

    @MainActor
    static func checkInferenceWait() async throws {
        let browser = BrowserFocus()
        let uninterrupted = InferenceWait(browser: browser)
        try await uninterrupted.receive()
        precondition(uninterrupted.received && !uninterrupted.needsReview)

        var changes: [Bool] = []
        let focus = FocusStamp(pid: 10, windowID: 12, bounds: nil)
        try browser.prepare(for: focus, in: "com.google.Chrome") { enabled in changes.append(enabled); return .success }
        let early = InferenceWait(browser: browser)
        early.hold()
        early.hold()
        precondition(!early.received && early.needsReview && changes == [true, false])
        early.resume()
        try await early.receive()
        precondition(early.received && early.needsReview)

        let late = InferenceWait(browser: browser)
        late.hold()
        var continued = false
        let user = Task { @MainActor in
            precondition(late.received && late.needsReview)
            late.resume()
            late.hold()
            await Task.yield()
            continued = true
            late.resume()
        }
        try await late.receive()
        precondition(continued && late.needsReview)
        await user.value

        let stopped = InferenceWait(browser: browser)
        stopped.hold()
        let pending = Task { @MainActor in try await stopped.receive() }
        let cancel = Task { @MainActor in pending.cancel() }
        do {
            try await pending.value
            preconditionFailure("Cancelled inference must not dispatch")
        } catch is CancellationError {}
        await cancel.value
        stopped.resume()
    }

    static func checkPageStability() {
        func frame(_ shade: CGFloat) -> CGImage {
            let context = CGContext(data: nil, width: 128, height: 80, bitsPerComponent: 8, bytesPerRow: 128,
                                    space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue)!
            context.setFillColor(gray: shade, alpha: 1)
            context.fill(CGRect(x: 0, y: 0, width: 128, height: 80))
            return context.makeImage()!
        }
        var page = PageStability()
        let dark = frame(0), light = frame(1)
        precondition(!page.observe(dark) && !page.observe(dark))
        precondition(!page.observe(light) && !page.observe(light) && page.observe(light))
        precondition(!page.observe(dark))
    }

    static func checkReplyRecovery() throws {
        let gateway = try Gateway(mode: .openAI, address: "http://127.0.0.1:8600", token: "test")
        var run = try LiveGoal("搜索", limit: 10)
        func parse(_ data: Data) throws -> Decision {
            try gateway.decodeDecision(data, id: "r", model: "m", scope: .application, run: run, app: "Notes")
        }
        let click = try fixture(.openAI, name: "tap", fields: ["x": 480, "y": 175])
        let decision = try parse(click)
        precondition(decision.action.x == 480 && decision.action.y == 175 && decision.call?.name == "tap")
        let args = decision.call!.arguments
        let words = "123:{\"x\":[]}\\"
        let typed = try parse(fixture(.openAI, name: "text", fields: ["text": words], callID: "typed"))
        precondition(typed.action.text == words)
        let suffix = String(args.dropFirst())
        var malformed = ["", "[]", args + args, "```json\n\(args)\n```", "[\(args)]", "<tool_call>\(args)</tool_call>",
                         "{\"x\":480,\(suffix)", "{\"\\u0078\":480,\(suffix)"]
        malformed.append(args.replacingOccurrences(of: "\"role\":", with: "\"role\":\"button\",\"role\":"))
        malformed += ["true", "\"480\"", "1.2", "480.0", "4.8e2", "1000"].map { args.replacingOccurrences(of: "480", with: $0) }
        malformed.append(String(args.dropLast()) + ", }")
        for invalid in malformed {
            precondition((try? parse(chat("tap", arguments: invalid))) == nil)
        }
        for invalid in try [chat("tap", arguments: args, count: 0), chat("tap", arguments: args, count: 2),
                            chat("tap", arguments: args, callID: ""), chat("tap", arguments: args, finish: "stop"),
                            chat("tap", arguments: args, finish: "length"), chat("tap", arguments: args, extra: ["refusal": "No"]),
                            chat("tap", arguments: args, extra: ["content": "Do not execute"]), chat("tap", arguments: args, extra: ["function_call": [:]]),
                            chat("tap", arguments: ToolWire.object(Data(args.utf8))), chat("shell", arguments: args),
                            fixture(.openAI, name: "tap", fields: ["x": 2, "y": 3, "type": "enter"]),
                            fixture(.openAI, name: "enter", fields: ["text": "unwanted"]), fixture(.openAI, name: "hotkey", fields: ["keys": ["cmd", "q"]]),
                            fixture(.openAI, name: "enter", outcome: "success"), fixture(.openAI, name: "finish"), fixture(.openAI, name: "infeasible"),
                            fixture(.openAI, name: "enter", memory: ["bad": "command"]), fixture(.openAI, name: "enter", memory: ["progress": "  "]),
                            fixture(.openAI, name: "enter", memory: ["progress": String(repeating: "中", count: 3000)])] {
            precondition((try? parse(invalid)) == nil)
        }
        let raw = Data(#"{"choices":[{"message":{"content":"{\"type\":\"enter\"}"},"finish_reason":"stop"}]}"#.utf8)
        var recovery = InputRecovery()
        run.record(decision.action, decision: decision, screen: sampleScreen, image: try sampleScreen.historyImage(mark: decision.action),
                   dispatch: DispatchEvidence(hitRole: "AXTextField"), from: 1)
        precondition((try? parse(click)) == nil)
        try recovery.request(.missingFocus("text"))
        for index in 1...3 {
            do { _ = try parse(raw); preconditionFailure("Text action executed") }
            catch let problem as ReplyProblem { try recovery.requestFormat(problem) }
            precondition(recovery.formatAttempts == index && recovery.attempts == 1)
            precondition(run.lastExecution == "上次已执行 · 第 1 步：单击（480, 175）" && run.steps == 1)
        }
        let retry = try gateway.payload(id: "r", model: "m", run: run, screen: sampleScreen, recovery: recovery)
        let messages = try ToolWire.object(retry)["messages"] as! [ToolObject]
        let content = messages.last!["content"] as! [ToolObject]
        let context = try ToolWire.object(Data((content[0]["text"] as! String).utf8))
        let feedback = context["feedback"] as! String
        precondition(feedback.contains("Focus not confirmed") && feedback.contains("one native tool call"))
        precondition(messages.count == 5 && content.count == 3 && messages[3]["tool_call_id"] as? String == "call_1")
        do { try recovery.requestFormat(.malformed); preconditionFailure("Format retry limit ignored") }
        catch let error as AgentError { precondition(error.message.contains("3 次") && error.message.contains("AX -25212")) }
        recovery.completed(typed.action, in: "com.apple.Safari")
        run.record(typed.action, decision: typed, screen: sampleScreen, image: sampleScreen.png, dispatch: DispatchEvidence(), from: 1)
        precondition(recovery.feedback == nil && recovery.attempts == 0 && recovery.formatAttempts == 0)
        precondition(run.lastExecution?.contains(words) == false && !run.trace.log.last!.description.contains(words))
        let blocked = try parse(fixture(.openAI, name: "infeasible", fields: ["verification": ["blocked_by": "需要输入密码"]], callID: "blocked"))
        run.record(blocked.action)
        precondition(run.steps == 2 && run.history.count == 2 && blocked.action.resultMessage == "模型判断无法继续：需要输入密码")
    }

    static func checkFirstToolCall() throws {
        let gateway = try Gateway(mode: .openAI, address: "http://127.0.0.1:8600", token: "test")
        let screen = try frame("PyCharm", shade: 0)
        var run = try LiveGoal("在 PyCharm 中写一个冒泡排序并运行", limit: 40)
        let intent: ToolObject = ["target": ["name": "编辑器", "role": "document"], "expected_effect": "光标进入空白编辑器"]
        let original: ToolObject = ["intent": intent, "x": 300, "y": 240]
        func decodeCall(_ name: String, _ fields: ToolObject, id: String = "first") throws -> Decision {
            let data = try chat(name, arguments: ToolWire.string(fields), callID: id)
            return try Decision.openAI(data, scope: .application, run: run, app: screen.app)
        }
        func reject(_ name: String, _ fields: ToolObject, _ expected: ReplyProblem, id: String = "first") throws {
            do { _ = try decodeCall(name, fields, id: id); preconditionFailure("Invalid call executed") }
            catch let issue as ReplyProblem {
                precondition(issue == expected && !issue.message.contains("PRIVATE") && !issue.instruction.contains("PRIVATE"))
            }
        }
        try reject("PRIVATE", original, .toolName)
        try reject("tap", ["x": 10, "y": 20], .intent)
        try reject("tap", ["intent": intent, "x": "PRIVATE", "y": 10], .integer("x"))
        try reject("tap", ["intent": intent, "x": 10, "PRIVATE": 10], .arguments("tap", fields: ["x", "y"]))
        try reject("hotkey", ["intent": intent, "keys": "cmd+n"], .keys)
        try reject("text", ["intent": intent, "text": "PRIVATE\nprint(1)"], .text)
        try reject("enter", ["intent": intent, "recovery": [:]], .recovery)
        var wrong = intent
        wrong["target"] = ["role": "PRIVATE", "name": "editor"]
        try reject("enter", ["intent": wrong], .role)
        var conflict = original
        conflict["observation"] = ["previous_outcome": "unknown", "observed_target": "PRIVATE"]
        try reject("tap", conflict, .initialObservation)
        var recovery = InputRecovery()
        try recovery.requestFormat(.initialObservation)
        let retry = try gateway.payload(id: "r", model: "test", run: run, screen: screen, recovery: recovery)
        let messages = try ToolWire.object(retry)["messages"] as! [ToolObject]
        let rules = messages[0]["content"] as! String
        precondition(rules.contains("Omit observation and recovery") && rules.contains(ReplyProblem.initialObservation.instruction))
        precondition(run.steps == 0 && run.trace.usedIDs.isEmpty && run.trace.memory.isEmpty)
        let click = try decodeCall("tap", original)
        precondition(click.transition["observed_target"] as? String == "unknown" && click.transition["previous_outcome"] as? String == "unknown")
        precondition(click.transition["app"] as? String == "PyCharm" && click.action.x == 300)
        run.record(click.action, decision: click, screen: screen, image: screen.png, dispatch: DispatchEvidence(), from: 1)
        try reject("tap", original, .duplicateID)
        try reject("tap", original, .observation, id: "second")
        let next = try ToolWire.object(gateway.payload(id: "r", model: "test", run: run, screen: screen))
        let history = next["messages"] as! [ToolObject]
        precondition(!(history[0]["content"] as! String).contains("Omit observation"))
        precondition(history[3]["tool_call_id"] as? String == "first")
        for definition in next["tools"] as! [ToolObject] {
            let function = definition["function"] as! ToolObject
            let schema = function["parameters"] as! ToolObject
            precondition((schema["required"] as! [String]).contains("observation"))
        }
        let line = "def bubble_sort(values):"
        let observation = ["previous_outcome": "success", "observed_target": "光标位于空白编辑器"]
        let code = try decodeCall("text", ["observation": observation, "intent": intent, "text": line], id: "second")
        precondition(code.action.text == line)
        try run.update("继续", replace: false)
        try reject("tap", original, .observation, id: "third")
        try run.update("新目标", replace: true)
        let fresh = try decodeCall("tap", original)
        precondition(run.steps == 1 && fresh.transition["observed_target"] as? String == "unknown")
    }

    static func checkToolRequests(_ gateway: Gateway) throws {
        let mode = gateway.mode
        var run = try LiveGoal("搜索《恋人心》", limit: 40, followDisplays: true)
        let screen = try frame("Safari", shade: 1)
        let other = try frame("Finder", shade: 1, display: 2)
        func parse(_ data: Data) throws -> Decision {
            try gateway.decodeDecision(data, id: "r", model: "m", scope: .desktop, run: run, app: screen.app)
        }
        func payload(_ scope: CaptureScope, recovery: InputRecovery = InputRecovery()) throws -> ToolObject {
            try ToolWire.object(gateway.payload(id: "r", model: "m", run: run, screen: screen, scope: scope, recovery: recovery))
        }
        let raw = mode == .openAI ? #"{"data":[{"id":"m"}]}"# : #"{"loaded_versions":["m"]}"#
        let versions = try gateway.decodeVersions(Data(raw.utf8))
        precondition(versions == ["m"])
        let proof: ToolObject = ["satisfied": ["搜索结果页面可见"], "remaining": [String]()]
        let samples: [String: ToolObject] = ["tap": ["x": 480, "y": 175], "double_click": ["x": 5, "y": 100], "right_click": ["x": 23, "y": 7],
            "swipe": ["x1": 20, "y1": 50, "x2": 77, "y2": 33, "duration_ms": 500], "scroll": ["x": 45, "y": 14, "dy": -2],
            "text": ["text": "恋人心"], "hotkey": ["keys": ["cmd", "tab"]], "enter": [:], "wait": ["duration_ms": 10],
            "finish": ["verification": proof], "infeasible": ["verification": ["blocked_by": "密码保护"]]]
        for (name, fields) in samples {
            let decision = try parse(fixture(mode, name: name, fields: fields))
            precondition(decision.action.type == (name == "finish" ? "terminate" : name))
        }
        let blank = try payload(.application)
        if mode == .openAI {
            let tools = blank["tools"] as! [ToolObject]
            let functions = tools.map { $0["function"] as! ToolObject }
            precondition(blank["tool_choice"] as? String == "required" && blank["parallel_tool_calls"] as? Bool == false)
            precondition(tools.count == 11 && Set(functions.map { $0["name"] as! String }) == Set(samples.keys))
            for function in functions {
                let schema = function["parameters"] as! ToolObject
                let props = schema["properties"] as! ToolObject
                precondition(props["type"] == nil && schema["additionalProperties"] as? Bool == false)
                let required = schema["required"] as! [String]
                precondition(props["observation"] == nil && props["recovery"] == nil && !required.contains("observation"))
                let terminal = ["finish", "infeasible"].contains(function["name"] as! String)
                precondition(required.contains(terminal ? "verification" : "intent"))
            }
            let first = blank["messages"] as! [ToolObject]
            let system = first[0]["content"] as! String
            precondition(system.contains(CaptureScope.application.prompt(for: mode)) && !system.contains(CaptureScope.desktop.prompt(for: mode)))
            let desktop = try payload(.desktop)["messages"] as! [ToolObject]
            let rules = desktop[0]["content"] as! String
            precondition(rules.contains(CaptureScope.desktop.prompt(for: mode)) && !rules.contains("恋人心") && rules.contains("cmd+shift+tab"))
            precondition(first.count == 3 && first[1]["content"] as? String == run.text && (first[2]["content"] as! [ToolObject]).count == 2)
        } else {
            precondition(blank["action_space"] as? String == "desktop" && (blank["history_image_uris"] as! [String]).isEmpty)
            let desktop = try payload(.desktop)["instruction"] as! String
            precondition(desktop.contains("at most 4 keys total") && !desktop.contains("1...8 times"))
            for keys in [["cmd", "tab", "tab", "tab"], ["cmd", "shift", "tab", "tab"]] {
                let accepted = try parse(fixture(mode, name: "hotkey", fields: ["keys": keys]))
                precondition(accepted.action.keys == keys)
                precondition((try? parse(fixture(mode, name: "hotkey", fields: ["keys": keys + ["tab"]]))) == nil)
            }
            let legacy = Data(#"{"request_id":"r","model_version":"m","output_format":"desktop-action-v1","action":{"type":"enter"}}"#.utf8)
            precondition((try? parse(legacy)) == nil)
            let direct = try fixture(.direct, name: "enter")
            precondition((try? gateway.decodeDecision(direct, id: "bad", model: "m", scope: .desktop, run: run, app: screen.app)) == nil)
            precondition((try? gateway.decodeDecision(direct, id: "r", model: "bad", scope: .desktop, run: run, app: screen.app)) == nil)
            precondition((try? parse(fixture(mode, name: "enter", memory: ["set": ["progress": "test"], "delete": ["progress"]]))) == nil)
        }
        for reason in [ReplanReason.missingFocus("text"), .repeatedEnter, .spotlight, .switchLoop] {
            var recovery = InputRecovery()
            try recovery.request(reason)
            let request = try payload(.application, recovery: recovery)
            if mode == .openAI {
                let content = (request["messages"] as! [ToolObject]).last!["content"] as! [ToolObject]
                let context = try ToolWire.object(Data((content[0]["text"] as! String).utf8))
                precondition(context["feedback"] as? String == reason.instruction)
            } else { precondition((request["instruction"] as! String).contains(reason.instruction)) }
        }
        let slots = ["progress": "YouTube 已打开", "subgoal": "搜索框", "remaining": "搜索"]
        let first = try parse(fixture(mode, name: "tap", fields: samples["tap"]!, memory: mode == .direct ? ["set": slots] : slots))
        precondition(run.trace.memory.isEmpty && run.trace.images.isEmpty && run.steps == 0)
        let unmarked = try sampleScreen.historyImage(mark: nil)
        let marked = try sampleScreen.historyImage(mark: first.action)
        let thumbnail = CGImageSourceCreateImageAtIndex(CGImageSourceCreateWithData(marked as CFData, nil)!, 0, nil)!
        precondition(marked != unmarked && thumbnail.width == 640 && thumbnail.height == 400)
        run.record(first.action, decision: first, screen: sampleScreen, image: mode == .openAI ? marked : unmarked,
                   dispatch: DispatchEvidence(hitRole: "AXTextField"), from: 42)
        run.trace.observe(screen)
        precondition(run.trace.memory == slots && run.trace.log.last!.screenChanged == true && run.trace.log.last!.outcome == nil)
        let receipt = run.trace.recent[0].receipt
        precondition(receipt["app_before"] as? String == "Notes" && receipt["app_after"] as? String == "Safari" && receipt["hit_role"] as? String == "AXTextField")
        let finish = try fixture(mode, name: "finish", fields: ["verification": proof], callID: "finish")
        precondition((try? parse(finish)) == nil)
        let clear: ToolObject = mode == .direct ? ["delete": ["subgoal", "remaining"]] : ["subgoal": NSNull(), "remaining": NSNull()]
        for invalid in [["satisfied": ["done"], "remaining": []], ["satisfied": ["ok"], "remaining": ["search"]], ["satisfied": ["ok", "ok"], "remaining": []]] {
            precondition((try? parse(fixture(mode, name: "finish", fields: ["verification": invalid], callID: "finish", memory: clear))) == nil)
        }
        let done = try parse(fixture(mode, name: "finish", fields: ["verification": proof], callID: "finish", outcome: "success", memory: clear))
        precondition(done.action.terminal && done.memory == ["progress": slots["progress"]!] && run.trace.memory == slots)
        precondition((try? parse(fixture(mode, name: "enter", callID: "bad", outcome: "unexpected"))) == nil)
        let fix = ["failure": "wrong_target", "strategy": "relocate"]
        precondition((try? parse(fixture(mode, name: "enter", fields: ["recovery": fix], callID: "bad", outcome: "success"))) == nil)
        let next = try parse(fixture(mode, name: "hotkey", fields: ["recovery": fix, "keys": ["cmd", "tab"]], callID: "call_2", outcome: "no_effect"))
        let effective = next.action.skippingRecentApps(4)
        run.record(effective, decision: next, screen: screen, image: try screen.historyImage(mark: nil), dispatch: DispatchEvidence(switchedTo: "Finder"), from: 42)
        run.trace.observe(other)
        precondition(run.trace.log[0].outcome == "no_effect" && run.trace.log[1].displayChanged && run.trace.log[1].screenChanged == nil)
        let second = try payload(.desktop)
        let previous = run.trace.recent.last!
        precondition((previous.receipt["effective_keys"] as? [String])?.count == 6 && previous.action.appSwitch?.tabs == 5)
        precondition(previous.receipt["recovery_for_previous"] as? [String: String] == fix)
        if mode == .openAI {
            let messages = second["messages"] as! [ToolObject]
            let receipt = try ToolWire.object(Data((messages[5]["content"] as! String).utf8))
            precondition((receipt["effective_keys"] as? [String])?.count == 6 && receipt["switch_confirmed_to"] as? String == "Finder")
        } else {
            let history = second["history"] as! [ToolObject]
            precondition(history.last!["keys"] as? [String] == next.action.keys && history.last!["thought"] == nil)
            let instruction = second["instruction"] as! String
            let actual = try ToolWire.string(previous.receipt)
            precondition(instruction.contains(actual) && !instruction.contains("not-for-storage"))
        }
        for index in 3...19 {
            let wait = try parse(fixture(mode, name: "wait", fields: ["duration_ms": index], callID: "call_\(index)"))
            run.record(wait.action, decision: wait, screen: screen, image: index == 18 ? unmarked : screen.png, dispatch: DispatchEvidence(), from: 1)
            run.trace.observe(screen)
        }
        try run.update("只读", replace: false)
        precondition(run.trace.log.count == 19 && run.trace.log.last!.screenChanged == false && run.trace.recent.count == 16)
        precondition(run.trace.memory == slots && run.trace.images == [unmarked, screen.png] && run.history.first?.duration_ms == 4)
        let body = try payload(.desktop)
        let historyURLs = run.trace.images.map { "data:image/png;base64," + $0.base64EncodedString() }
        if mode == .openAI {
            let messages = body["messages"] as! [ToolObject]
            precondition(messages.count == 35 && messages[1]["content"] as? String == run.text)
            for index in 0..<16 {
                let message = messages[index * 2 + 2], result = messages[index * 2 + 3]
                let call = (message["tool_calls"] as! [ToolObject]).first!
                precondition(message["role"] as? String == "assistant" && result["role"] as? String == "tool")
                precondition(call["id"] as? String == "call_\(index + 4)" && result["tool_call_id"] as? String == call["id"] as? String)
            }
            let parts = messages.last!["content"] as! [ToolObject]
            let context = try ToolWire.object(Data((parts[0]["text"] as! String).utf8))
            precondition(context["memory"] as? [String: String] == slots)
            let images = parts.dropFirst().map { ($0["image_url"] as! [String: String])["url"]! }
            precondition(images == historyURLs + ["data:image/png;base64," + screen.png.base64EncodedString()])
            precondition((try? parse(fixture(mode, name: "enter", callID: "call_1"))) == nil)
        } else {
            precondition((body["history"] as! [ToolObject]).count == 16 && body["history_image_uris"] as? [String] == historyURLs)
            precondition(body["memory"] as? [String: String] == slots)
        }
        try run.update("另一个任务", replace: true)
        run.record(first.action, decision: first, screen: screen, image: marked, dispatch: DispatchEvidence(), from: 1, includeInHistory: false)
        precondition(run.steps == 20 && run.trace.log.isEmpty && run.trace.images.isEmpty && run.trace.memory.isEmpty && run.trace.usedIDs.isEmpty)
        let fresh = try ToolWire.string(payload(.desktop))
        precondition(!fresh.contains("YouTube") && !fresh.contains("恋人心") && !fresh.contains("call_1"))
    }

    static func checkDisplayLayout() throws {
        let main = CGRect(x: 0, y: 0, width: 1440, height: 900)
        let right = CGRect(x: 1440, y: 0, width: 1920, height: 1080)
        let left = CGRect(x: -1280, y: -200, width: 1280, height: 800)
        let layout = DisplayLayout(primary: 1, frames: [1: main, 2: right, 3: left])
        let window = CGRect(x: 2019, y: 126, width: 740, height: 830)
        let spanning = CGRect(x: 1340, y: 25, width: 200, height: 500)
        let outside = CGRect(x: 3360, y: 0, width: 500, height: 500)
        let locked = try LiveGoal("当前屏幕", limit: 3)
        var following = try LiveGoal("跨屏切换", limit: 3, followDisplays: true)
        try following.update("切回上一个应用", replace: true)
        precondition(!locked.followDisplays && following.followDisplays)
        precondition((try? layout.select(window: window)) == 2)
        precondition((try? layout.select(window: window, previous: 2)) == 2)
        precondition((try? layout.select(window: window, previous: 1, followDisplays: locked.followDisplays)) == nil)
        precondition((try? layout.select(window: window, previous: 1, followDisplays: following.followDisplays)) == 2)
        precondition((try? layout.select(window: main, previous: 2, followDisplays: true)) == 1)
        precondition((try? layout.select(window: spanning)) == 1)
        precondition((try? layout.select(window: spanning, previous: 2)) == 2)
        precondition((try? layout.select(window: spanning.offsetBy(dx: 1, dy: 0))) == 2)
        precondition((try? layout.select(window: outside, previous: 2, followDisplays: true)) == nil)
        precondition((try? layout.select(window: left, previous: 4, followDisplays: true)) == nil)
        precondition((try? layout.select(window: nil, pointer: CGPoint(x: -500, y: -40))) == 3)
        precondition((try? layout.select(window: nil, previous: 2, pointer: .zero)) == 2)
        precondition((try? layout.select(window: nil)) == 1)
        precondition(layout != DisplayLayout(primary: 1, frames: [1: main, 2: right]))
        precondition(layout != DisplayLayout(primary: 1, frames: [1: main, 2: right.offsetBy(dx: 0, dy: 30), 3: left]))
        let tap = try decode(#"{"type":"tap","x":500,"y":500}"#)
        let center = try tap.point(tap.x, tap.y, in: right)
        precondition(center == CGPoint(x: 2400, y: 540) && window.contains(center))
        for screen in [main, left, right] {
            let start = try tap.point(0, 0, in: screen)
            let end = try tap.point(999, 999, in: screen)
            precondition(start == screen.origin && screen.contains(end))
        }
    }

    @MainActor
    static func main() async throws {
        try checkDisplayLayout()
        try await checkInputRecovery()
        try await checkTextDispatch()
        try await checkBrowserFocus()
        try await checkAppSwitching()
        try await checkSwitchTraversal()
        try await checkInferenceWait()
        try checkReplyRecovery()
        try checkFirstToolCall()
        checkPageStability()
        let sample = try decode(#"{"type":"double_click","x":500,"y":250}"#)
        let point = try sample.point(sample.x, sample.y, in: CGRect(x: 100, y: 80, width: 1200, height: 800))
        precondition(point == CGPoint(x: 700, y: 280))
        let key = try decode(#"{"type":"hotkey","keys":["cmd","s"]}"#).keyPress()
        precondition(key.0 == 1 && key.1 == .maskCommand)
        for json in [#"{"type":"tap","x":1000,"y":2}"#, #"{"type":"home"}"#,
                     #"{"type":"hotkey","keys":["ctrl","alt","space"]}"#,
                     #"{"type":"hotkey","keys":["cmd","q"]}"#, #"{"type":"text","text":"hello\nworld"}"#,
                     #"{"type":"swipe","x1":1,"y1":1,"x2":0,"y2":2,"duration_ms":5000}"#] {
            precondition((try? decode(json)) == nil)
        }
        let token = String(repeating: "x", count: 32)
        for url in ["http://example.com", "https://example.com/?token=x", "https://user@example.com", "https://example.com/v1"] {
            precondition((try? Gateway(mode: .direct, address: url, token: token)) == nil)
        }
        let modelURL = "http://10.1.2.3:8003/internal/v1/model/infer"
        precondition((try? Gateway(mode: .direct, address: modelURL, token: token)) == nil)
        let client = try Gateway(mode: .direct, address: modelURL, token: token, allowPlainHTTP: true)
        precondition(client.base.appendingPathComponent(client.mode.inferencePath).absoluteString == modelURL)
        precondition(client.base.appendingPathComponent(client.mode.modelsPath).absoluteString == "http://10.1.2.3:8003/health")
        for ip in ["10.0.0.1", "172.16.0.1", "172.31.255.254", "192.168.0.1"] {
            let url = "http://" + ip + ":8003"
            _ = try Gateway(mode: .direct, address: url, token: token, allowPlainHTTP: true)
            precondition((try? Gateway(mode: .openAI, address: url, token: token, allowPlainHTTP: true)) == nil)
        }
        for url in ["http://172.15.0.1", "http://172.32.0.1", "http://10.0.0.1.example.com", "http://8.8.8.8",
                    "http://10.0.0.1:70000", modelURL + "?token=test", "http://10.0.0.1/other"] {
            precondition((try? Gateway(mode: .direct, address: url, token: token, allowPlainHTTP: true)) == nil)
        }
        for (address, base) in [("https://api.deepseek.com", "https://api.deepseek.com"),
                                ("https://api.openai.com", "https://api.openai.com/v1"),
                                ("https://example.com/v1/chat/completions", "https://example.com/v1")] {
            let gateway = try Gateway(mode: .openAI, address: address, token: "test")
            precondition(gateway.base.appendingPathComponent(gateway.mode.modelsPath).absoluteString == base + "/models")
            precondition(gateway.base.appendingPathComponent(gateway.mode.inferencePath).absoluteString == base + "/chat/completions")
        }
        for mode in ConnectionMode.allCases {
            let gateway = try Gateway(mode: mode, address: "http://127.0.0.1:8600", token: token)
            let endpoint = gateway.base.appendingPathComponent(mode.inferencePath)
            precondition(endpoint.path == (mode == .openAI ? "/chat/completions" : "/internal/v1/model/infer"))
            try checkToolRequests(gateway)
        }
        let original = FocusStamp(pid: 23, windowID: 100, bounds: CGRect(x: 20, y: 50, width: 800, height: 600))
        let moved = FocusStamp(pid: 23, windowID: 100, bounds: CGRect(x: 80, y: 90, width: 800, height: 600))
        let dialog = FocusStamp(pid: 23, windowID: 101, bounds: moved.bounds)
        let other = FocusStamp(pid: 24, windowID: 102, bounds: original.bounds)
        precondition(CaptureScope.allCases == [.application, .desktop])
        precondition(original != moved && CaptureScope.application.accepts(original: original, current: moved))
        precondition(CaptureScope.application.accepts(original: original, current: dialog))
        precondition(!CaptureScope.application.accepts(original: original, current: other))
        precondition(CaptureScope.desktop.accepts(original: original, current: other))
        precondition(!CaptureScope.desktop.accepts(original: original, current: dialog, afterSwitch: true))
        precondition(CaptureScope.desktop.accepts(original: original, current: other, afterSwitch: true))
        precondition(!CaptureScope.application.accepts(original: original, current: other, afterSwitch: true))
        let displayPoint = try sample.point(sample.x, sample.y, in: CGRect(x: 0, y: 0, width: 1920, height: 1080))
        precondition(displayPoint == CGPoint(x: 960, y: 270))
        for scope in CaptureScope.allCases {
            let data = try client.payload(id: "scope", model: "m", run: LiveGoal("Task", limit: 2), screen: sampleScreen, scope: scope)
            let request = try JSONSerialization.jsonObject(with: data) as! [String: Any]
            precondition((request["instruction"] as? String)?.hasPrefix(scope.prompt(for: .direct)) == true)
            precondition(request["action_space"] as? String == "desktop")
        }
        var live = try LiveGoal("打开文档", limit: 20)
        for _ in 0..<17 { live.record(sample) }
        try live.update("只读", replace: false)
        precondition(live.steps == 17 && live.history.count == 16 && live.text == "打开文档\n只读")
        try live.update("查看目录", replace: true)
        precondition(live.steps == 17 && live.history.isEmpty && live.text == "查看目录")
        live.record(sample, includeInHistory: false)
        precondition(live.steps == 18 && live.history.isEmpty)
        precondition((try? LiveGoal("  ", limit: 5)) == nil)
        precondition((try? LiveGoal("x", limit: 51)) == nil)
        precondition((try? live.update(String(repeating: "a", count: 3801), replace: true)) == nil)
        precondition(live.text == "查看目录")
        let suite = "AlvarezMac.check." + UUID().uuidString
        let store = UserDefaults(suiteName: suite)!
        defer { store.removePersistentDomain(forName: suite) }
        let preferences = MacPreferences(store)
        preferences.select(.openAI)
        precondition(preferences.lastMode == .openAI)
        preferences.saveAddress(modelURL, mode: .direct)
        preferences.saveAddress("https://example.com/?token=secret", mode: .openAI)
        precondition(store.string(forKey: preferences.key(.direct, "address")) == modelURL)
        precondition(store.string(forKey: preferences.key(.openAI, "address")) == nil)
        let directKey = try preferences.account(.direct, "https://example.com")
        let openAIKey = try preferences.account(.openAI, "https://example.com")
        let alternateKey = try preferences.account(.direct, "https://example.com:8000")
        precondition(directKey != openAIKey && directKey != alternateKey)
        let server = "https://example.com"
        preferences.saveToken(token, mode: .direct, address: server)
        precondition(MacPreferences(store).savedToken(.direct, server) == token)
        precondition(preferences.savedToken(.openAI, server).isEmpty)
        precondition(preferences.savedToken(.direct, server + ":8000").isEmpty)
        preferences.saveToken("", mode: .direct, address: server)
        precondition(preferences.savedToken(.direct, server).isEmpty)
        preferences.saveToken(token, mode: .direct, address: server)
        preferences.forget(.direct)
        precondition(preferences.savedToken(.direct, server).isEmpty)
        precondition(store.string(forKey: preferences.key(.direct, "address")) == nil)
        print("DesktopAction checks passed")
    }
}
