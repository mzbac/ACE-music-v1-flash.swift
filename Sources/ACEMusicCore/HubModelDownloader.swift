import CryptoKit
import Foundation

public enum HubSource: String, Sendable, CaseIterable, Codable {
    case huggingface
    case modelscope

    public var defaultRepository: String {
        switch self {
        case .huggingface: "ACE-Music/ACE-Music-V1-Flash"
        case .modelscope: "ACEMusic/ACE-Music-V1-Flash"
        }
    }

    public var defaultEndpoint: String {
        switch self {
        case .huggingface: "https://huggingface.co"
        case .modelscope: "https://modelscope.cn"
        }
    }
}

public struct RemoteHubFile: Sendable {
    public let path: String
    public let size: UInt64
    public let sha256: String?
}

/// Selective snapshot downloader for `ACE-Music/ACE-Music-V1-Flash` (`config.json`, `lm/`, `dit/`, `decoder/`, and optionally `drafter/`).
public final class HubModelDownloader: Sendable {
    public let source: HubSource
    public let endpoint: String
    public let repository: String
    public let token: String?

    public init(
        source: HubSource = .huggingface,
        repository: String? = nil,
        token: String? = nil
    ) {
        self.source = source
        let env = ProcessInfo.processInfo.environment
        switch source {
        case .huggingface:
            let ep = env["HF_ENDPOINT"]?.trimmingCharacters(in: .whitespacesAndNewlines)
            self.endpoint = (ep?.isEmpty == false ? ep! : source.defaultEndpoint).trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        case .modelscope:
            if let domain = env["MODELSCOPE_DOMAIN"]?.trimmingCharacters(in: .whitespacesAndNewlines), !domain.isEmpty {
                self.endpoint = "https://\(domain)".trimmingCharacters(in: CharacterSet(charactersIn: "/"))
            } else {
                self.endpoint = source.defaultEndpoint
            }
        }
        let repoOverride = env["ACEMUSIC_MODEL_REPOSITORY"]?.trimmingCharacters(in: .whitespacesAndNewlines)
        self.repository = repository ?? (repoOverride?.isEmpty == false ? repoOverride! : source.defaultRepository)
        self.token = token ?? Self.resolveToken(for: source, env: env)
    }

    private static func resolveToken(for source: HubSource, env: [String: String]) -> String? {
        let varName = source == .huggingface ? "HF_TOKEN" : "MODELSCOPE_API_TOKEN"
        if let t = env[varName]?.trimmingCharacters(in: .whitespacesAndNewlines), !t.isEmpty {
            return t
        }
        guard source == .huggingface else { return nil }
        let fm = FileManager.default
        let tokenURL: URL
        if let p = env["HF_TOKEN_PATH"], !p.isEmpty {
            tokenURL = URL(fileURLWithPath: p)
        } else if let hfHome = env["HF_HOME"], !hfHome.isEmpty {
            tokenURL = URL(fileURLWithPath: hfHome).appendingPathComponent("token")
        } else {
            tokenURL = fm.homeDirectoryForCurrentUser.appendingPathComponent(".cache/huggingface/token")
        }
        guard let raw = try? String(contentsOf: tokenURL, encoding: .utf8) else { return nil }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    public func downloadModels(
        to destinationRoot: URL,
        includeDrafter: Bool = true,
        onProgress: (@Sendable (String) -> Void)? = nil
    ) async throws -> ModelDirectoryLayout {
        let fm = FileManager.default
        try fm.createDirectory(at: destinationRoot, withIntermediateDirectories: true)

        onProgress?("Fetching repository file tree from \(source.rawValue) (\(repository))...")
        let allFiles = try await listFiles()

        var allowedPrefixes = ["lm/", "dit/", "decoder/"]
        if includeDrafter {
            allowedPrefixes.append("drafter/")
        }

        // Fetch root config.json first if present, validate component declarations.
        if let rootConfigFile = allFiles.first(where: { $0.path == "config.json" }) {
            let rootConfigDest = destinationRoot.appendingPathComponent("config.json")
            try await ensureFile(rootConfigFile, destination: rootConfigDest, onProgress: onProgress)
            if let data = try? Data(contentsOf: rootConfigDest),
               let rootCfg = try? JSONDecoder().decode(RootModelConfig.self, from: data)
            {
                let declared = Set(rootCfg.components.keys)
                allowedPrefixes = allowedPrefixes.filter { prefix in
                    let name = String(prefix.dropLast())
                    return declared.isEmpty || declared.contains(name)
                }
            }
        }

        let selected = allFiles
            .filter { file in
                allowedPrefixes.contains(where: { file.path.hasPrefix($0) })
            }
            .sorted { $0.path < $1.path }

        guard !selected.isEmpty else {
            throw ACEMusicError.networkError("No matching model files found in \(repository)")
        }

        let totalBytes = selected.reduce(UInt64(0)) { $0 + $1.size }
        onProgress?(String(format: "Downloading %d files (%.2f GiB total)...", selected.count, Double(totalBytes) / 1_073_741_824.0))

        for (idx, file) in selected.enumerated() {
            let dest = try safeDestination(root: destinationRoot, relativePath: file.path)
            try fm.createDirectory(at: dest.deletingLastPathComponent(), withIntermediateDirectories: true)
            onProgress?("[\(idx + 1)/\(selected.count)] \(file.path) (\(formatBytes(file.size)))")
            try await ensureFile(file, destination: dest, onProgress: onProgress)
        }

        return try ModelDirectoryLayout(root: destinationRoot, requireDrafter: includeDrafter)
    }

    public func listFiles() async throws -> [RemoteHubFile] {
        let urlString: String
        switch source {
        case .huggingface:
            urlString = "\(endpoint)/api/models/\(repository)/tree/main?recursive=true"
        case .modelscope:
            urlString = "\(endpoint)/api/v1/models/\(repository)/repo/files?Revision=master&Recursive=true"
        }
        guard let url = URL(string: urlString) else {
            throw ACEMusicError.networkError("Invalid URL: \(urlString)")
        }
        var request = URLRequest(url: url)
        request.timeoutInterval = 30
        if let token {
            request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }
        let (data, response) = try await URLSession.shared.data(for: request)
        guard let http = response as? HTTPURLResponse else {
            throw ACEMusicError.networkError("Non-HTTP response from \(urlString)")
        }
        guard (200 ..< 300).contains(http.statusCode) else {
            throw ACEMusicError.networkError("\(endpoint) returned HTTP \(http.statusCode) for \(repository)")
        }
        let json = try JSONSerialization.jsonObject(with: data)
        switch source {
        case .huggingface:
            guard let items = json as? [[String: Any]] else {
                throw ACEMusicError.networkError("Unexpected Hugging Face tree payload")
            }
            return items.compactMap { entry in
                guard (entry["type"] as? String) == "file",
                      let path = entry["path"] as? String
                else { return nil }
                let lfs = entry["lfs"] as? [String: Any]
                let size = (lfs?["size"] as? NSNumber)?.uint64Value ?? (entry["size"] as? NSNumber)?.uint64Value ?? 0
                let sha256 = lfs?["oid"] as? String
                return RemoteHubFile(path: path, size: size, sha256: sha256)
            }
        case .modelscope:
            guard let root = json as? [String: Any],
                  let dataObj = root["Data"] as? [String: Any],
                  let files = dataObj["Files"] as? [[String: Any]]
            else {
                throw ACEMusicError.networkError("Unexpected ModelScope file list payload")
            }
            return files.compactMap { entry in
                guard (entry["Type"] as? String) == "blob",
                      let path = entry["Path"] as? String,
                      let size = (entry["Size"] as? NSNumber)?.uint64Value
                else { return nil }
                let sha = entry["Sha256"] as? String
                return RemoteHubFile(path: path, size: size, sha256: (sha?.count == 64 ? sha : nil))
            }
        }
    }

    private func fileURL(for path: String) throws -> URL {
        let urlString: String
        switch source {
        case .huggingface:
            let encoded = path.split(separator: "/").map {
                String($0).addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? String($0)
            }.joined(separator: "/")
            urlString = "\(endpoint)/\(repository)/resolve/main/\(encoded)"
        case .modelscope:
            let encoded = path.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) ?? path
            urlString = "\(endpoint)/api/v1/models/\(repository)/repo?Revision=master&FilePath=\(encoded)"
        }
        guard let url = URL(string: urlString) else {
            throw ACEMusicError.networkError("Invalid file URL: \(urlString)")
        }
        return url
    }

    private func ensureFile(
        _ file: RemoteHubFile,
        destination: URL,
        onProgress: (@Sendable (String) -> Void)?
    ) async throws {
        let fm = FileManager.default
        if fileMatches(file, at: destination) {
            return
        }

        let partName: String
        if let sha = file.sha256 {
            partName = "\(destination.lastPathComponent).\(sha.prefix(16)).part"
        } else {
            partName = "\(destination.lastPathComponent).part"
        }
        let partURL = destination.deletingLastPathComponent().appendingPathComponent(partName)

        var existingBytes: UInt64 = 0
        if let attrs = try? fm.attributesOfItem(atPath: partURL.path),
           let sz = attrs[.size] as? NSNumber
        {
            existingBytes = sz.uint64Value
            if existingBytes > file.size {
                try? fm.removeItem(at: partURL)
                existingBytes = 0
            }
        }

        if existingBytes < file.size || file.size == 0 {
            let remoteURL = try fileURL(for: file.path)
            var request = URLRequest(url: remoteURL)
            request.timeoutInterval = 120
            if let token {
                request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
            }
            if existingBytes > 0 {
                request.setValue("bytes=\(existingBytes)-", forHTTPHeaderField: "Range")
            }

            let config = URLSessionConfiguration.default
            config.timeoutIntervalForRequest = 60
            config.timeoutIntervalForResource = 7200
            let session = URLSession(configuration: config)
            let (asyncBytes, response) = try await session.bytes(for: request)
            guard let http = response as? HTTPURLResponse else {
                throw ACEMusicError.networkError("Invalid HTTP response for \(file.path)")
            }
            guard http.statusCode == 200 || http.statusCode == 206 else {
                throw ACEMusicError.networkError("HTTP \(http.statusCode) downloading \(file.path)")
            }

            if http.statusCode == 200 {
                existingBytes = 0
                if fm.fileExists(atPath: partURL.path) {
                    try fm.removeItem(at: partURL)
                }
            }
            if !fm.fileExists(atPath: partURL.path) {
                fm.createFile(atPath: partURL.path, contents: nil)
            }
            let handle = try FileHandle(forWritingTo: partURL)
            defer { try? handle.close() }
            if existingBytes > 0 {
                try handle.seekToEnd()
            }

            var buffer = Data()
            buffer.reserveCapacity(1 << 20)
            var downloaded = existingBytes
            var lastReport = Date()

            for try await byte in asyncBytes {
                buffer.append(byte)
                if buffer.count >= (1 << 20) {
                    try handle.write(contentsOf: buffer)
                    downloaded += UInt64(buffer.count)
                    buffer.removeAll(keepingCapacity: true)
                    if file.size >= 50_000_000, Date().timeIntervalSince(lastReport) >= 5.0 {
                        let pct = file.size > 0 ? Int((Double(downloaded) / Double(file.size)) * 100.0) : 100
                        onProgress?("  \(file.path): \(pct)% (\(formatBytes(downloaded)) / \(formatBytes(file.size)))")
                        lastReport = Date()
                    }
                }
            }
            if !buffer.isEmpty {
                try handle.write(contentsOf: buffer)
                downloaded += UInt64(buffer.count)
            }
            try handle.synchronize()
        }

        if let expected = file.sha256 {
            let actual = try sha256Hex(of: partURL)
            guard actual == expected.lowercased() else {
                try? fm.removeItem(at: partURL)
                throw ACEMusicError.verificationFailed("SHA-256 mismatch for \(file.path): expected \(expected), got \(actual)")
            }
        }

        if fm.fileExists(atPath: destination.path) {
            try fm.removeItem(at: destination)
        }
        try fm.moveItem(at: partURL, to: destination)
    }

    private func fileMatches(_ file: RemoteHubFile, at url: URL) -> Bool {
        let fm = FileManager.default
        guard let attrs = try? fm.attributesOfItem(atPath: url.path),
              let sz = attrs[.size] as? NSNumber,
              sz.uint64Value == file.size
        else {
            return false
        }
        guard let expected = file.sha256 else { return true }
        guard let actual = try? sha256Hex(of: url) else { return false }
        return actual == expected.lowercased()
    }

    private func sha256Hex(of url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hasher = SHA256()
        while autoreleasepool(invoking: {
            let chunk = (try? handle.read(upToCount: 4 * 1024 * 1024)) ?? Data()
            if chunk.isEmpty { return false }
            hasher.update(data: chunk)
            return true
        }) {}
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private func safeDestination(root: URL, relativePath: String) throws -> URL {
        let parts = relativePath.split(separator: "/").map(String.init)
        guard !parts.isEmpty,
              !parts.contains(where: { $0.isEmpty || $0 == "." || $0 == ".." || $0.contains("\\") || $0.contains(":") })
        else {
            throw ACEMusicError.invalidConfiguration("Unsafe hub file path: \(relativePath)")
        }
        return parts.reduce(root) { $0.appendingPathComponent($1) }
    }

    private func formatBytes(_ bytes: UInt64) -> String {
        if bytes >= 1_073_741_824 {
            return String(format: "%.2f GiB", Double(bytes) / 1_073_741_824.0)
        } else if bytes >= 1_048_576 {
            return String(format: "%.1f MiB", Double(bytes) / 1_048_576.0)
        } else {
            return "\(bytes) B"
        }
    }
}
