import Foundation

/// Absolute music-token, latent, and PCM coordinates of a streamed song (port of `acemusic/timeline.py`).
public enum TimelineConstants {
    public static let frameRate: Int = 25
    public static let sampleRate: Int = 48_000
    public static let samplesPerFrame: Int = sampleRate / frameRate // 1920
    public static let codecTail: Int = 480
    public static let contextFrames: Int = 256
    public static let hopFrames: Int = 512
    public static let windowFrames: Int = contextFrames + hopFrames // 768
}

public struct StreamingWindow: Sendable, Equatable {
    public let start: Int
    public let end: Int
    public let overlap: Int
    public let redo: Int
    public let final: Bool

    public var locked: Int {
        overlap - redo
    }

    /// Absolute sample boundary safe to publish before the next window arrives.
    public var stablePCMEnd: Int {
        let stableFrames = final ? end : max(0, end - TimelineConstants.contextFrames)
        return stableFrames * TimelineConstants.samplesPerFrame
    }
}

/// Manages 30.72-second sliding DiT windows, overlap continuation, and linear crossfades.
public final class SongTimeline {
    public let redo: Int
    public let fixedWindow: Bool

    /// Flattened `[frames * 128]` float32 latent buffer.
    public private(set) var latent: [Float] = []
    public var latentFrameCount: Int { latent.count / 128 }

    public private(set) var committedSamples: Int = 0
    /// Flattened `[samples * 2]` float32 interleaved stereo pending overlap buffer.
    private var pendingPCM: [Float] = []
    public private(set) var retake: Bool = false

    public init(redo: Int = 16, fixedWindow: Bool = false) throws {
        guard redo == 12 || redo == 16 || redo == 32 else {
            throw ACEMusicError.invalidConfiguration("redo must be 12, 16, or 32 frames (got \(redo))")
        }
        self.redo = redo
        self.fixedWindow = fixedWindow
    }

    public func nextWindow(availableFrames: Int, closed: Bool) -> StreamingWindow? {
        let previous = latentFrameCount
        if availableFrames <= previous {
            return nil
        }
        let overlap = min(previous, TimelineConstants.contextFrames)
        let target: Int
        if fixedWindow {
            target = previous - overlap + TimelineConstants.windowFrames
        } else {
            target = (previous > 0 || retake) ? (previous + TimelineConstants.hopFrames) : TimelineConstants.contextFrames
        }
        if !closed && availableFrames < target {
            return nil
        }
        let end = min(availableFrames, target)
        let windowRedo = retake ? 0 : min(overlap, redo)
        return StreamingWindow(
            start: previous - overlap,
            end: end,
            overlap: overlap,
            redo: windowRedo,
            final: closed && end == availableFrames
        )
    }

    /// Returns the `[overlap, 128]` reference latent slice for the window.
    public func referenceLatent(for window: StreamingWindow) -> [Float] {
        let startIdx = window.start * 128
        let endIdx = (window.start + window.overlap) * 128
        return Array(latent[startIdx ..< endIdx])
    }

    /// Blends editable PCM at absolute sample positions and returns newly committed `(startSample, interleavedStereoPCM)`.
    public func accept(
        window: StreamingWindow,
        windowLatent: [Float],
        pcm: [Float],
        pcmStart: Int = 0,
        codecTail: Int = 0
    ) throws -> (startSample: Int, samples: [Float]) {
        guard latentFrameCount == window.start + window.overlap else {
            throw ACEMusicError.invalidState("stale DiT window")
        }
        let length = window.end - window.start
        let expected = length * TimelineConstants.samplesPerFrame - codecTail
        guard codecTail == 0 || codecTail == TimelineConstants.codecTail,
              pcmStart >= 0 && pcmStart <= expected,
              windowLatent.count == length * 128,
              pcm.count == (expected - pcmStart) * 2
        else {
            throw ACEMusicError.invalidState("invalid latent or decoded sample range")
        }
        guard windowLatent.allSatisfy(\.isFinite), pcm.allSatisfy(\.isFinite) else {
            throw ACEMusicError.invalidState("non-finite latent or PCM")
        }

        let offset = committedSamples - window.start * TimelineConstants.samplesPerFrame - pcmStart
        let pcmSampleCount = pcm.count / 2
        guard offset >= 0 && offset <= pcmSampleCount else {
            throw ACEMusicError.invalidState("decoded window does not cover next PCM sample")
        }

        var continuation = Array(pcm[(offset * 2)...])
        let continuationFrames = continuation.count / 2
        let pendingFrames = pendingPCM.count / 2
        let fade = min(pendingFrames, continuationFrames)
        if fade > 0 {
            if fade == 1 {
                continuation[0] = pendingPCM[0]
                continuation[1] = pendingPCM[1]
            } else {
                let denom = Float(fade - 1)
                for i in 0 ..< fade {
                    let w = Float(i) / denom
                    let oneMinusW = 1.0 - w
                    continuation[i * 2] = oneMinusW * pendingPCM[i * 2] + w * continuation[i * 2]
                    continuation[i * 2 + 1] = oneMinusW * pendingPCM[i * 2 + 1] + w * continuation[i * 2 + 1]
                }
            }
        }

        let count = min(continuationFrames, max(0, window.stablePCMEnd - committedSamples))
        let begin = committedSamples
        committedSamples += count
        pendingPCM = Array(continuation[(count * 2)...])

        let keepPrefixCount = window.start * 128
        if keepPrefixCount < latent.count {
            latent.removeSubrange(keepPrefixCount ..< latent.count)
        }
        latent.append(contentsOf: windowLatent)
        retake = false

        return (begin, Array(continuation[0 ..< (count * 2)]))
    }

    /// Releases the saved tail when EOS lands cleanly.
    public func finish() -> (startSample: Int, samples: [Float]) {
        let begin = committedSamples
        let count = pendingPCM.count / 2
        committedSamples += count
        let tail = pendingPCM
        pendingPCM.removeAll(keepingCapacity: false)
        return (begin, tail)
    }
}
