import Foundation
import CoreGraphics

@main
struct Checks {
    static func main() throws {
        func decode(_ json: String) throws -> DesktopAction {
            let action = try JSONDecoder().decode(DesktopAction.self, from: Data(json.utf8))
            try action.validate()
            return action
        }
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
            precondition((try? Gateway(mode: .platform, address: url, token: token, allowPlainHTTP: true)) == nil)
        }
        for url in ["http://172.15.0.1", "http://172.32.0.1", "http://10.0.0.1.example.com", "http://8.8.8.8",
                    "http://10.0.0.1:70000", modelURL + "?token=test", "http://10.0.0.1/other"] {
            precondition((try? Gateway(mode: .direct, address: url, token: token, allowPlainHTTP: true)) == nil)
        }
        for mode in ConnectionMode.allCases {
            let gateway = try Gateway(mode: mode, address: "http://127.0.0.1:8600", token: token)
            let endpoint = gateway.base.appendingPathComponent(mode.inferencePath)
            precondition(endpoint.path == (mode == .platform ? "/api/v1/mac/infer" : "/internal/v1/model/infer"))
            let body = try gateway.payload(id: "r", model: "m", goal: "Task", png: Data([0]), history: Array(repeating: sample, count: 20))
            let json = try JSONSerialization.jsonObject(with: body) as! [String: Any]
            precondition((json["history"] as? [Any])?.count == 16)
            if mode == .platform { precondition(json["action_space"] == nil) }
            else { precondition(json["action_space"] as? String == "desktop") }
            let list = mode == .platform ? #"{"models":["m"]}"# : #"{"loaded_versions":["m"]}"#
            let versions = try gateway.decodeVersions(Data(list.utf8))
            precondition(versions == ["m"])
            let reply = Data(#"{"request_id":"r","action":{"type":"tap","x":2,"y":3}}"#.utf8)
            let action = try? gateway.decodeAction(reply, id: "r", model: "m")
            precondition((action != nil) == (mode == .platform))
            let direct = Data(#"{"request_id":"r","model_version":"m","output_format":"desktop-action-v1","action":{"type":"enter"}}"#.utf8)
            let confirmed = try gateway.decodeAction(direct, id: "r", model: "m")
            precondition(confirmed.type == "enter")
            precondition((try? gateway.decodeAction(direct, id: "other", model: "m")) == nil)
            if mode == .direct { precondition((try? gateway.decodeAction(direct, id: "r", model: "wrong")) == nil) }
        }
        let original = FocusStamp(pid: 23, windowID: 100, bounds: CGRect(x: 20, y: 50, width: 800, height: 600))
        let moved = FocusStamp(pid: 23, windowID: 100, bounds: CGRect(x: 80, y: 90, width: 800, height: 600))
        let dialog = FocusStamp(pid: 23, windowID: 101, bounds: moved.bounds)
        let other = FocusStamp(pid: 24, windowID: 102, bounds: original.bounds)
        precondition(original != moved && CaptureScope.window.accepts(original: original, current: moved))
        precondition(!CaptureScope.window.accepts(original: original, current: dialog))
        precondition(CaptureScope.application.accepts(original: original, current: dialog))
        precondition(!CaptureScope.application.accepts(original: original, current: other))
        precondition(CaptureScope.desktop.accepts(original: original, current: other))
        let displayPoint = try sample.point(sample.x, sample.y, in: CGRect(x: 0, y: 0, width: 1920, height: 1080))
        precondition(displayPoint == CGPoint(x: 960, y: 270))
        for scope in CaptureScope.allCases {
            let data = try client.payload(id: "scope", model: "m", goal: "Task", png: Data([1]), history: [], scope: scope)
            let request = try JSONSerialization.jsonObject(with: data) as! [String: Any]
            precondition((request["instruction"] as? String)?.hasPrefix(scope.prompt) == true)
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
        preferences.select(.platform)
        precondition(preferences.lastMode == .platform)
        preferences.saveAddress(modelURL, mode: .direct)
        preferences.saveAddress("https://example.com/?token=secret", mode: .platform)
        precondition(store.string(forKey: preferences.key(.direct, "address")) == modelURL)
        precondition(store.string(forKey: preferences.key(.platform, "address")) == nil)
        let directKey = try preferences.account(.direct, "https://example.com")
        let platformKey = try preferences.account(.platform, "https://example.com")
        let alternateKey = try preferences.account(.direct, "https://example.com:8000")
        precondition(directKey != platformKey && directKey != alternateKey)
        preferences.forget(.direct)
        precondition(store.string(forKey: preferences.key(.direct, "address")) == nil)
        print("DesktopAction checks passed")
    }
}
