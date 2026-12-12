import Foundation
import MLX

/// Configures MLX buffer cache limits and provides memory reporting helpers.
public enum MemoryHygiene {
    public static let defaultCacheLimitBytes: Int = 2 * 1024 * 1024 * 1024

    public static func configure(cacheLimitBytes: Int = defaultCacheLimitBytes) {
        Memory.cacheLimit = cacheLimitBytes
    }

    public static func clearCache() {
        Memory.clearCache()
    }

    public struct Stats: Sendable, Codable {
        public let activeMiB: Int
        public let cacheMiB: Int
        public let peakMiB: Int

        public static func current() -> Stats {
            let mib = 1024 * 1024
            return Stats(
                activeMiB: Memory.activeMemory / mib,
                cacheMiB: Memory.cacheMemory / mib,
                peakMiB: Memory.peakMemory / mib
            )
        }
    }
}
