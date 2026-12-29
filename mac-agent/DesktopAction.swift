import Foundation
import CoreGraphics

struct AgentError: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

struct DesktopAction: Codable {
    let type: String
    let x, y, x1, y1, x2, y2, duration_ms, dy: Int?
    let text, reason, answer: String?
    let keys: [String]?

    var terminal: Bool { type == "terminate" || type == "infeasible" }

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

    func keyPress() throws -> (CGKeyCode, CGEventFlags) {
        let parts = type == "enter" ? ["enter"] : (keys ?? []).map { $0.lowercased() }
        guard (1...4).contains(parts.count), let last = parts.last, let code = Self.keyCodes[last] else {
            throw AgentError("暂不支持此按键")
        }
        var flags: CGEventFlags = []
        for modifier in parts.dropLast() {
            switch modifier {
            case "cmd", "command": flags.insert(.maskCommand)
            case "ctrl", "control": flags.insert(.maskControl)
            case "shift": flags.insert(.maskShift)
            case "alt", "option": flags.insert(.maskAlternate)
            default: throw AgentError("未知修饰键")
            }
        }
        if flags.contains([.maskControl, .maskAlternate]) && ["space", "esc", "escape"].contains(last) {
            throw AgentError("模型不能触发听写或停止快捷键。")
        }
        if flags.contains(.maskCommand) && ["q", "h", "w", "tab", "space", "backspace"].contains(last) {
            throw AgentError("预览版禁止关闭、切换应用或移入废纸篓的快捷键")
        }
        return (code, flags)
    }

    func validate() throws {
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
        case "enter", "hotkey": _ = try keyPress()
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

// Capture scope is independent of single-step versus continuous execution.
// Never persist a user's choice to expose more than one window.
enum CaptureScope: String, CaseIterable {
    case window = "单窗口"
    case application = "应用"
    case desktop = "全桌面"

    var prompt: String {
        switch self {
        case .window: return "Operate only this macOS window. Coordinates are relative to the window."
        case .application: return "Operate only visible windows of this macOS app. Coordinates span the primary display."
        case .desktop: return "Operate the main macOS desktop across apps. Use the visible Dock or menu bar. Coordinates span the entire main screen."
        }
    }

    func accepts(original: FocusStamp, current: FocusStamp) -> Bool {
        switch self {
        case .window: return original.pid == current.pid && original.windowID != nil && original.windowID == current.windowID
        case .application: return original.pid == current.pid
        case .desktop: return true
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

struct LiveGoal {
    private(set) var text: String
    private(set) var steps = 0
    private(set) var history: [DesktopAction] = []
    let limit: Int

    init(_ text: String, limit: Int) throws {
        guard (1...50).contains(limit) else { throw AgentError("最大步数应为 1–50。") }
        self.text = ""
        self.limit = limit
        try update(text, replace: true)
    }

    mutating func update(_ value: String, replace: Bool) throws {
        let input = value.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !input.isEmpty else { throw AgentError("请输入指令。") }
        let next = replace ? input : text + "\n" + input
        guard next.count <= 3800 else { throw AgentError("指令总长度超过 3800 字，请缩短或更换目标。") }
        text = next
        if replace { history = [] }
    }

    mutating func record(_ action: DesktopAction, includeInHistory: Bool = true) {
        steps += 1
        if includeInHistory { history = Array((history + [action]).suffix(16)) }
    }
}

enum ConnectionMode: String, CaseIterable {
    case platform = "平台模式"
    case direct = "直连模式"

    var inferencePath: String {
        self == .platform ? "api/v1/mac/infer" : "internal/v1/model/infer"
    }
    var modelsPath: String { self == .platform ? "api/v1/mac/models" : "health" }
}

struct StepRequest: Encodable {
    let request_id, model_version, instruction, image_uri: String
    let history: [DesktopAction]
    // The Mac gateway sets the action space; the native model endpoint defaults to Android.
    let action_space: String?
    let timeout_ms = 120_000
}
struct StepReply: Decodable {
    let request_id: String
    let model_version, output_format: String?
    let action: DesktopAction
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
        guard path.isEmpty || path == "/" || (mode == .direct && (path == endpoint || path == endpoint + "/")) else {
            throw AgentError(mode == .direct ? "请输入模型根地址或完整的 /internal/v1/model/infer 地址。" : "请填写平台根地址。")
        }
        let local = ["localhost", "127.0.0.1"].contains(host)
        let privateDirect = mode == .direct && isPrivateIPv4(host)
        guard parts.scheme == "https" || (parts.scheme == "http" && (local || privateDirect)) else {
            throw AgentError(mode == .direct ? "HTTP 直连仅支持内网 IPv4 或本机地址，其他地址请使用 HTTPS。" : "平台模式需要 HTTPS 或本机转发。")
        }
        parts.percentEncodedPath = ""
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
        guard secret.count >= (mode == .platform ? 32 : 1), secret.utf8.allSatisfy({ (33...126).contains($0) }) else {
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
        case 401, 403: throw AgentError(mode == .platform ? "请检查 Mac 专用令牌。" : "请检查模型服务推理令牌。")
        case 404: throw AgentError("接口或模型不存在，请检查连接模式、根地址和模型版本。")
        case 400, 422: throw AgentError("请检查桌面模型、截图和动作格式。")
        case 503: throw AgentError(mode == .platform ? "Mac 接口未启用或模型未上线。" : "模型暂不可用。")
        default: throw AgentError("请求失败：HTTP \(http.statusCode)，未执行动作。")
        }
    }

    func versions() async throws -> [String] {
        let data = try await send(mode.modelsPath)
        return try decodeVersions(data)
    }

    func decodeVersions(_ data: Data) throws -> [String] {
        struct Catalog: Decodable { let models: [String] }
        struct Health: Decodable { let loaded_versions: [String]; let swapping: Bool? }
        if mode == .platform { return try JSONDecoder().decode(Catalog.self, from: data).models }
        let health = try JSONDecoder().decode(Health.self, from: data)
        if health.swapping == true { throw AgentError("服务正在切换模型，请稍后再试。") }
        return health.loaded_versions
    }

    func payload(id: String, model: String, goal: String, png: Data, history: [DesktopAction],
                 scope: CaptureScope = .window) throws -> Data {
        guard !model.isEmpty, model.count <= 200, !goal.isEmpty, goal.count <= 3800 else {
            throw AgentError("请检查模型版本和任务指令。")
        }
        let prompt = scope.prompt + " Use Command (cmd) for Mac shortcuts. Do not use a shell. Task: " + goal
        let step = StepRequest(request_id: id, model_version: model, instruction: prompt,
                               image_uri: "data:image/png;base64," + png.base64EncodedString(),
                               history: Array(history.suffix(16)), action_space: mode == .direct ? "desktop" : nil)
        return try JSONEncoder().encode(step)
    }

    func decodeAction(_ data: Data, id: String, model: String) throws -> DesktopAction {
        let reply = try JSONDecoder().decode(StepReply.self, from: data)
        guard reply.request_id == id else { throw AgentError("请求编号不匹配。") }
        if mode == .direct {
            guard reply.model_version == model,
                  ["desktop-action-v1", "desktop-thought-action-v1"].contains(reply.output_format ?? "") else {
                throw AgentError("模型版本或桌面动作协议不匹配，未执行动作。")
            }
        }
        try reply.action.validate()
        return reply.action
    }

    func next(model: String, goal: String, png: Data, history: [DesktopAction],
              scope: CaptureScope) async throws -> DesktopAction {
        let id = UUID().uuidString
        let body = try payload(id: id, model: model, goal: goal, png: png, history: history, scope: scope)
        let data = try await send(mode.inferencePath, body: body)
        return try decodeAction(data, id: id, model: model)
    }
}
