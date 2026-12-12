import AVFoundation
import Foundation

/// Live 48 kHz stereo `AVAudioEngine` streamer for real-time `--play` playback as windows finish decoding.
public final class LiveAudioStreamer: @unchecked Sendable {
    private let engine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private let format: AVAudioFormat
    private let lock = NSLock()
    private var scheduledBuffers = 0
    private var completedBuffers = 0

    public init() throws {
        guard let fmt = AVAudioFormat(standardFormatWithSampleRate: Double(AudioMastering.sampleRate), channels: 2) else {
            throw NSError(domain: "ACEMusicAudio", code: 1, userInfo: [NSLocalizedDescriptionKey: "Failed to build 48 kHz stereo AVAudioFormat"])
        }
        self.format = fmt
        engine.attach(player)
        engine.connect(player, to: engine.mainMixerNode, format: format)
        try engine.start()
        player.play()
    }

    public func enqueue(interleavedStereo: [Float]) {
        let frameCount = interleavedStereo.count / 2
        guard frameCount > 0,
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(frameCount)),
              let channels = buffer.floatChannelData
        else { return }
        buffer.frameLength = AVAudioFrameCount(frameCount)
        let left = channels[0]
        let right = channels[1]
        for i in 0 ..< frameCount {
            left[i] = min(1.0, max(-1.0, interleavedStereo[i * 2]))
            right[i] = min(1.0, max(-1.0, interleavedStereo[i * 2 + 1]))
        }

        lock.lock()
        scheduledBuffers += 1
        lock.unlock()

        player.scheduleBuffer(buffer) { [weak self] in
            guard let self else { return }
            self.lock.lock()
            self.completedBuffers += 1
            self.lock.unlock()
        }
    }

    public func drain() async {
        while true {
            let done: Bool = lock.withLock { completedBuffers >= scheduledBuffers }
            if done { break }
            try? await Task.sleep(for: .milliseconds(50))
        }
        player.stop()
        engine.stop()
    }
}
