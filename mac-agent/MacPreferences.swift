import Foundation
import Security

// One last-used profile per mode. Only validated addresses can become a Keychain account.
struct MacPreferences {
    let defaults: UserDefaults
    init(_ defaults: UserDefaults = .standard) { self.defaults = defaults }

    func key(_ mode: ConnectionMode, _ field: String) -> String {
        "mac.v3.\(mode == .direct ? "direct" : "platform").\(field)"
    }

    var lastMode: ConnectionMode {
        defaults.string(forKey: "mac.v3.mode") == "platform" ? .platform : .direct
    }
    func select(_ mode: ConnectionMode) {
        defaults.set(mode == .platform ? "platform" : "direct", forKey: "mac.v3.mode")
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
    func forget(_ mode: ConnectionMode) {
        for name in ["address", "model", "goal", "steps", "keychainAccount"] {
            defaults.removeObject(forKey: key(mode, name))
        }
    }
}

enum MacKeychain {
    private static func item(_ account: String) -> [String: Any] {
        [kSecClass as String: kSecClassGenericPassword,
         kSecAttrService as String: "com.alvarezgui.macpreview.inference",
         kSecAttrAccount as String: account]
    }

    private static func check(_ status: OSStatus) throws {
        guard status == errSecSuccess else {
            throw AgentError("钥匙串操作失败（\(status)），请检查访问权限。令牌不会写入普通偏好设置。")
        }
    }

    static func read(_ account: String) throws -> String {
        var query = item(account)
        query[kSecReturnData as String] = true
        query[kSecMatchLimit as String] = kSecMatchLimitOne
        var result: CFTypeRef?
        let status = SecItemCopyMatching(query as CFDictionary, &result)
        if status == errSecItemNotFound { return "" }
        try check(status)
        guard let data = result as? Data, let value = String(data: data, encoding: .utf8) else {
            throw AgentError("无法读取钥匙串中的令牌。")
        }
        return value
    }

    static func save(_ token: String, account: String) throws {
        var query = item(account)
        let value: [String: Any] = [kSecValueData as String: Data(token.utf8)]
        query.merge(value) { _, new in new }
        let status = SecItemAdd(query as CFDictionary, nil)
        if status == errSecDuplicateItem {
            try check(SecItemUpdate(item(account) as CFDictionary, value as CFDictionary))
        } else {
            try check(status)
        }
    }

    static func remove(_ account: String) throws {
        let status = SecItemDelete(item(account) as CFDictionary)
        if status != errSecItemNotFound { try check(status) }
    }
}
