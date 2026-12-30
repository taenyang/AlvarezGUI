import Foundation
struct MacPreferences {
    let defaults: UserDefaults
    init(_ defaults: UserDefaults = .standard) { self.defaults = defaults }

    func key(_ mode: ConnectionMode, _ field: String) -> String {
        "mac.v3.\(mode == .direct ? "direct" : "openAI").\(field)"
    }

    var lastMode: ConnectionMode {
        defaults.string(forKey: "mac.v3.mode") == "openAI" ? .openAI : .direct
    }
    func select(_ mode: ConnectionMode) {
        defaults.set(mode == .openAI ? "openAI" : "direct", forKey: "mac.v3.mode")
    }
    func saveAddress(_ address: String, mode: ConnectionMode) {
        let name = key(mode, "address")
        if (try? Gateway.baseURL(mode: mode, address: address)) != nil {
            defaults.set(address, forKey: name)
        } else {
            defaults.removeObject(forKey: name)
        }
    }
    func account(_ mode: ConnectionMode, _ address: String) throws -> String {
        let url = try Gateway.baseURL(mode: mode, address: address)
        return key(mode, url.absoluteString)
    }
    func savedToken(_ mode: ConnectionMode, _ address: String) -> String {
        guard let account = try? account(mode, address),
              let entry = defaults.dictionary(forKey: key(mode, "token")),
              entry["account"] as? String == account else { return "" }
        return entry["value"] as? String ?? ""
    }
    func saveToken(_ token: String, mode: ConnectionMode, address: String) {
        guard let account = try? account(mode, address) else { return }
        let name = key(mode, "token")
        if token.isEmpty {
            if !savedToken(mode, address).isEmpty { defaults.removeObject(forKey: name) }
        } else {
            defaults.set(["account": account, "value": token], forKey: name)
        }
    }
    func forget(_ mode: ConnectionMode) {
        for name in ["address", "model", "goal", "steps", "token", "keychainAccount"] {
            defaults.removeObject(forKey: key(mode, name))
        }
    }
}
