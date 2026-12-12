import Accelerate
import Foundation

import ACEMusicCore

/// BS.1770 LUFS loudness gating and 4x oversampled exponential soft-clip mastering at 48 kHz stereo.
/// Port of `acemusic/audio_output.py`.
public enum AudioMastering {
    public static let sampleRate = 48_000
    public static let blockFrames = sampleRate * 4
    public static let hopFrames = sampleRate / 10
    public static let targetLUFS: Double = -16.0
    public static let contextFrames = 70

    // BS.1770 K-weighting SOS filters at 48 kHz: [b0, b1, b2, a0, a1, a2]
    private static let kWeightSections: [[Double]] = [
        [1.53512485958697, -2.69169618940638, 1.19839281085285, 1.0, -1.69065929318241, 0.73248077421585],
        [1.0, -2.0, 1.0, 1.0, -1.99004745483398, 0.99007225036621],
    ]

    // 271-tap 4x Hann-windowed sinc FIR (width 32, rolloff 0.95)
    private static let fir: [Float] = {
        (-135 ... 135).map { k in
            let phase = Double(k) * (0.95 / 4.0)
            let sinc = abs(phase) < 1e-12 ? 1.0 : sin(.pi * phase) / (.pi * phase)
            let clamped = min(max(phase, -32.0), 32.0)
            let w = cos(clamped * .pi / 64.0)
            return Float(sinc * w * w * (0.95 / 4.0))
        }
    }()

    // Reversed polyphase upsample taps scaled by 4.0 for r = (m + 135) % 4 in 0..<4.
    private static let upsamplePhaseTaps: [[Float]] = {
        (0 ..< 4).map { r in
            let maxD = (270 - r) / 4
            return (0 ... maxD).reversed().map { d in fir[4 * d + r] * 4.0 }
        }
    }()

    /// Computes one stereo BS.1770 gated gain scaling the input track toward -16 LUFS.
    public static func trackGain(interleavedStereo: [Float]) throws -> Float {
        let totalFrames = interleavedStereo.count / 2
        guard totalFrames > 0 else { return 1.0 }
        for s in interleavedStereo where !s.isFinite {
            throw ACEMusicError.invalidState("Non-finite decoder PCM")
        }

        // State per section (2) per channel (2) per delay element (2)
        var z = Array(repeating: Array(repeating: (0.0, 0.0), count: 2), count: 2)
        var energies: [Double] = []

        let s0 = kWeightSections[0]
        let s1 = kWeightSections[1]

        var blockStart = 0
        var leftoverPower: [Double] = []
        while blockStart < totalFrames {
            let blockEnd = min(totalFrames, blockStart + blockFrames)
            var power = leftoverPower
            leftoverPower.removeAll(keepingCapacity: true)
            power.reserveCapacity(blockEnd - blockStart)

            for f in blockStart ..< blockEnd {
                var p = 0.0
                for ch in 0 ..< 2 {
                    let x0 = Double(interleavedStereo[f * 2 + ch])
                    // Section 0 (DF-II Transposed)
                    let y0 = s0[0] * x0 + z[0][ch].0
                    z[0][ch].0 = s0[1] * x0 - s0[4] * y0 + z[0][ch].1
                    z[0][ch].1 = s0[2] * x0 - s0[5] * y0
                    // Section 1
                    let y1 = s1[0] * y0 + z[1][ch].0
                    z[1][ch].0 = s1[1] * y0 - s1[4] * y1 + z[1][ch].1
                    z[1][ch].1 = s1[2] * y0 - s1[5] * y1
                    p += y1 * y1
                }
                power.append(p)
            }

            if totalFrames < 4 * hopFrames {
                while power.count < 4 * hopFrames {
                    power.append(0.0)
                }
            }

            let hops = power.count / hopFrames
            for h in 0 ..< hops {
                let lo = h * hopFrames
                let hi = lo + hopFrames
                var sum = 0.0
                for idx in lo ..< hi {
                    sum += power[idx]
                }
                energies.append(sum / Double(hopFrames))
            }
            if hops * hopFrames < power.count {
                leftoverPower = Array(power[(hops * hopFrames)...])
            }
            blockStart = blockEnd
        }

        guard energies.count >= 4 else { return 1.0 }
        var blocks: [Double] = []
        blocks.reserveCapacity(energies.count - 3)
        for i in 0 ... (energies.count - 4) {
            blocks.append(0.25 * (energies[i] + energies[i + 1] + energies[i + 2] + energies[i + 3]))
        }

        let absGate = pow(10.0, (-70.0 + 0.691) / 10.0)
        let audible = blocks.filter { $0 > absGate }
        guard !audible.isEmpty else { return 1.0 }

        let audibleMean = audible.reduce(0.0, +) / Double(audible.count)
        let gated = audible.filter { $0 >= audibleMean * 0.1 }
        let gatedMean = gated.reduce(0.0, +) / Double(max(1, gated.count))
        let loudness = -0.691 + 10.0 * log10(gatedMean)
        return Float(pow(10.0, (targetLUFS - loudness) / 20.0))
    }

    /// 4x polyphase upsampling, exponential knee soft-clip, 4x polyphase downsampling, and [-1, 1] clamp.
    public static func softClip(interleavedStereo: [Float]) -> [Float] {
        let frames = interleavedStereo.count / 2
        guard frames > 0 else { return [] }

        let upFrames = frames * 4
        let padLead = 34
        let padTail = 68
        var xPad = [Float](repeating: 0, count: frames + padLead + padTail)
        var upPad = [Float](repeating: 0, count: upFrames + 270)
        var outChan = [Float](repeating: 0, count: frames)
        var out = [Float](repeating: 0, count: frames * 2)

        let threshold: Float = pow(10.0, -0.01 / 20.0)
        let knee: Float = pow(10.0, -2.0 / 20.0)
        let room = threshold - knee
        var clipMin: Float = -1.0
        var clipMax: Float = 1.0

        for ch in 0 ..< 2 {
            for n in 0 ..< frames {
                xPad[padLead + n] = interleavedStereo[n * 2 + ch]
            }
            for i in 0 ..< padLead {
                xPad[i] = 0
            }
            for i in (padLead + frames) ..< xPad.count {
                xPad[i] = 0
            }

            xPad.withUnsafeBufferPointer { xPtr in
                let xBase = xPtr.baseAddress!
                upPad.withUnsafeMutableBufferPointer { uPtr in
                    let uBase = uPtr.baseAddress! + 135
                    for r in 0 ..< 4 {
                        let taps = upsamplePhaseTaps[r]
                        let count = vDSP_Length(taps.count)
                        let nOffset = padLead - (taps.count - 1)
                        taps.withUnsafeBufferPointer { tPtr in
                            let tBase = tPtr.baseAddress!
                            var m = (r + 1) & 3
                            while m < upFrames {
                                let q = (m + 135) >> 2
                                vDSP_dotpr(xBase + (q + nOffset), 1, tBase, 1, uBase + m, count)
                                m += 4
                            }
                        }
                    }
                }
            }

            for idx in 135 ..< (135 + upFrames) {
                let v = upPad[idx]
                let mag = abs(v)
                if mag > knee {
                    let shaped = threshold - room * exp(-(mag - knee) / room)
                    upPad[idx] = v >= 0 ? shaped : -shaped
                }
            }

            for i in 0 ..< 135 { upPad[i] = 0 }
            for i in (135 + upFrames) ..< upPad.count { upPad[i] = 0 }
            fir.withUnsafeBufferPointer { fPtr in
                upPad.withUnsafeBufferPointer { uPtr in
                    outChan.withUnsafeMutableBufferPointer { oPtr in
                        vDSP_desamp(uPtr.baseAddress!, 4, fPtr.baseAddress!, oPtr.baseAddress!, vDSP_Length(frames), 271)
                        vDSP_vclip(oPtr.baseAddress!, 1, &clipMin, &clipMax, oPtr.baseAddress!, 1, vDSP_Length(frames))
                    }
                }
            }

            for n in 0 ..< frames {
                out[n * 2 + ch] = outChan[n]
            }
        }
        return out
    }

    public static func processedRange(
        interleavedStereo: [Float],
        startFrame: Int,
        endFrame: Int,
        gain: Float
    ) -> [Float] {
        let totalFrames = interleavedStereo.count / 2
        let left = max(0, startFrame - contextFrames)
        let right = min(totalFrames, endFrame + contextFrames)
        var scaled = Array(repeating: Float(0), count: (right - left) * 2)
        for idx in 0 ..< scaled.count {
            scaled[idx] = interleavedStereo[left * 2 + idx] * gain
        }
        let clipped = softClip(interleavedStereo: scaled)
        let sliceStart = (startFrame - left) * 2
        let sliceEnd = (endFrame - left) * 2
        return Array(clipped[sliceStart ..< sliceEnd])
    }

    /// Masters a complete interleaved stereo buffer in continuous 4-second blocks.
    public static func master(interleavedStereo: [Float]) throws -> (samples: [Float], appliedGain: Float) {
        let totalFrames = interleavedStereo.count / 2
        let gain = try trackGain(interleavedStereo: interleavedStereo)
        var out: [Float] = []
        out.reserveCapacity(interleavedStereo.count)
        var start = 0
        while start < totalFrames {
            let end = min(totalFrames, start + blockFrames)
            out.append(contentsOf: processedRange(interleavedStereo: interleavedStereo, startFrame: start, endFrame: end, gain: gain))
            start = end
        }
        return (out, gain)
    }
}
