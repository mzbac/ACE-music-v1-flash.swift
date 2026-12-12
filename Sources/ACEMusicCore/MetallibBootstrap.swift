import CryptoKit
import Foundation
import MachO
import MLX

/// Ensures MLX can locate `mlx.metallib` before any `MLXArray` or Metal operation runs.
///
/// Lookup order:
/// 1. `ACEMUSIC_METALLIB_PATH` environment override (when file exists).
/// 2. Embedded Mach-O `__DATA,__mlx_metallib` section, self-extracted atomically into
///    `~/.cache/acemusic-swift/<sha256-prefix>/mlx.metallib`.
/// 3. Development cache `~/.cache/acemusic-swift/dev/mlx.metallib` (for `swift test` / `swift run`).
public enum MetallibBootstrap {
    private static let lock = NSLock()
    private nonisolated(unsafe) static var didBootstrap = false

    public static func bootstrap() {
        lock.lock()
        defer { lock.unlock() }
        if didBootstrap { return }
        defer { didBootstrap = true }

        let fm = FileManager.default
        if let envPath = ProcessInfo.processInfo.environment["ACEMUSIC_METALLIB_PATH"],
           !envPath.isEmpty,
           fm.fileExists(atPath: envPath)
        {
            GPU.metallib = URL(fileURLWithPath: envPath)
            return
        }

        if let embedded = extractEmbeddedMetallib(fileManager: fm) {
            GPU.metallib = embedded
            return
        }

        let devURL = cacheRoot(fileManager: fm)
            .appendingPathComponent("dev", isDirectory: true)
            .appendingPathComponent("mlx.metallib", isDirectory: false)
        if fm.fileExists(atPath: devURL.path) {
            GPU.metallib = devURL
        }
    }

    private static func cacheRoot(fileManager: FileManager) -> URL {
        if let xdg = ProcessInfo.processInfo.environment["XDG_CACHE_HOME"], !xdg.isEmpty {
            return URL(fileURLWithPath: xdg, isDirectory: true)
                .appendingPathComponent("acemusic-swift", isDirectory: true)
        }
        return fileManager.homeDirectoryForCurrentUser
            .appendingPathComponent(".cache", isDirectory: true)
            .appendingPathComponent("acemusic-swift", isDirectory: true)
    }

    private static func findEmbeddedSectionData() -> (UnsafeMutablePointer<UInt8>, UInt)? {
        let count = _dyld_image_count()
        for idx in 0 ..< count {
            guard let rawHeader = _dyld_get_image_header(idx),
                  rawHeader.pointee.filetype == UInt32(MH_EXECUTE)
            else { continue }
            var size: UInt = 0
            let header64 = rawHeader.withMemoryRebound(to: mach_header_64.self, capacity: 1) { $0 }
            if let ptr = getsectiondata(header64, "__DATA", "__mlx_metallib", &size), size > 0 {
                return (ptr, size)
            }
        }
        for idx in 0 ..< count {
            guard let rawHeader = _dyld_get_image_header(idx) else { continue }
            var size: UInt = 0
            let header64 = rawHeader.withMemoryRebound(to: mach_header_64.self, capacity: 1) { $0 }
            if let ptr = getsectiondata(header64, "__DATA", "__mlx_metallib", &size), size > 0 {
                return (ptr, size)
            }
        }
        return nil
    }

    private static func extractEmbeddedMetallib(fileManager: FileManager) -> URL? {
        guard let (ptr, size) = findEmbeddedSectionData() else {
            return nil
        }

        let data = Data(bytesNoCopy: ptr, count: Int(size), deallocator: .none)
        let digest = SHA256.hash(data: data)
        let hexPrefix = digest.prefix(8).map { String(format: "%02x", $0) }.joined()

        let dir = cacheRoot(fileManager: fileManager)
            .appendingPathComponent(hexPrefix, isDirectory: true)
        let dest = dir.appendingPathComponent("mlx.metallib", isDirectory: false)

        if let attrs = try? fileManager.attributesOfItem(atPath: dest.path),
           let existingSize = attrs[.size] as? NSNumber,
           existingSize.intValue == Int(size)
        {
            return dest
        }

        do {
            try fileManager.createDirectory(at: dir, withIntermediateDirectories: true)
            let tmp = dir.appendingPathComponent("mlx.metallib.tmp.\(UUID().uuidString)")
            try data.write(to: tmp, options: .atomic)
            if fileManager.fileExists(atPath: dest.path) {
                try? fileManager.removeItem(at: dest)
            }
            try fileManager.moveItem(at: tmp, to: dest)
            return dest
        } catch {
            return nil
        }
    }
}
