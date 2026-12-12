import Foundation

/// Resolves model component directories (`lm`, `drafter`, `dit`, `decoder`).
public struct ModelDirectoryLayout: Sendable {
    public let root: URL
    public let lm: URL
    public let drafter: URL?
    public let dit: URL
    public let decoder: URL

    public init(root: URL, requireDrafter: Bool = false) throws {
        let fm = FileManager.default
        let resolvedRoot = root.standardizedFileURL
        self.root = resolvedRoot
        self.lm = resolvedRoot.appendingPathComponent("lm", isDirectory: true)
        self.dit = resolvedRoot.appendingPathComponent("dit", isDirectory: true)
        self.decoder = resolvedRoot.appendingPathComponent("decoder", isDirectory: true)

        let drafterDir = resolvedRoot.appendingPathComponent("drafter", isDirectory: true)
        if fm.fileExists(atPath: drafterDir.appendingPathComponent("model.safetensors").path) {
            self.drafter = drafterDir
        } else {
            self.drafter = nil
            if requireDrafter {
                throw ACEMusicError.missingModelDirectory("Missing drafter/model.safetensors under \(resolvedRoot.path)")
            }
        }

        for (name, dir) in [("lm", lm), ("dit", dit), ("decoder", decoder)] {
            if !fm.fileExists(atPath: dir.appendingPathComponent("config.json").path) {
                throw ACEMusicError.missingModelDirectory("Missing \(name)/config.json under \(resolvedRoot.path)")
            }
        }
    }

    public static func defaultModelsDirectory() -> URL {
        let fm = FileManager.default
        if let env = ProcessInfo.processInfo.environment["ACEMUSIC_MODELS_DIR"], !env.isEmpty {
            return URL(fileURLWithPath: env, isDirectory: true)
        }
        let localModels = URL(fileURLWithPath: fm.currentDirectoryPath, isDirectory: true)
            .appendingPathComponent("models", isDirectory: true)
        if fm.fileExists(atPath: localModels.appendingPathComponent("lm/config.json").path) {
            return localModels
        }
        let xdgData = ProcessInfo.processInfo.environment["XDG_DATA_HOME"]
            .flatMap { $0.isEmpty ? nil : URL(fileURLWithPath: $0, isDirectory: true) }
            ?? fm.homeDirectoryForCurrentUser.appendingPathComponent(".local/share", isDirectory: true)
        return xdgData
            .appendingPathComponent("acemusic", isDirectory: true)
            .appendingPathComponent("models", isDirectory: true)
    }

    public static func resolve(explicitPath: String?, requireDrafter: Bool = false) throws -> ModelDirectoryLayout {
        let dir = explicitPath.map { URL(fileURLWithPath: $0, isDirectory: true) } ?? defaultModelsDirectory()
        return try ModelDirectoryLayout(root: dir, requireDrafter: requireDrafter)
    }
}
