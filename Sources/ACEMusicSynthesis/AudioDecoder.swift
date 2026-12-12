import Foundation
import MLX

import ACEMusicCore

private struct PhaseGroupSpec {
    let timeTaps: [Int: [Int]]
    let timePhases: [Int]
    let timeLow: Int
    let timeHigh: Int
    let frequencyTaps: [Int: [Int]]
    let frequencyPhases: [Int]
    let frequencyLow: Int
    let frequencyHigh: Int
}

private struct CompiledPhaseConv {
    let weight: MLXArray // [out*tp*fp, kt', kf', in]
    let low: (Int, Int)
    let high: (Int, Int)
    let timePhases: [Int]
    let frequencyPhases: [Int]
}

/// Spectral audio decoder on MLX: 25 Hz `[frames, 128]` latents -> 48 kHz stereo `[samples, 2]` float32 PCM.
/// Port of `acemusic/backend/mlx/audio_decoder.py`.
public final class AceMusicFlashAudioDecoder {
    public static let strides: [(Int, Int)] = [
        (2, 2), (2, 2), (1, 2), (1, 2), (1, 4), (1, 2), (1, 2),
    ]

    public let config: AudioDecoderConfig
    public let dtype: DType
    public var width: Int { config.width }
    public var samplesPerLatent: Int { config.samplesPerLatent }
    public var chunkFrames: Int { config.chunkFrames }
    public var chunkOverlap: Int { config.chunkOverlap }
    public let chunkBatch: Int

    private var weights: [String: MLXArray]
    private var upsample: [String: [CompiledPhaseConv]] = [:]

    private static let snakeKernel: MLXFast.MLXFastKernel = {
        MLXFast.metalKernel(
            name: "snake_per_frequency",
            inputNames: ["x", "alpha", "inverse_beta"],
            outputNames: ["y"],
            source: """
                uint index = thread_position_in_grid.x;
                if (index >= SIZE) return;
                uint bin = (index / CHANNELS) % BINS;
                float value = x[index];
                float wave = sin(value * alpha[bin]);
                y[index] = fma(inverse_beta[bin] * wave, wave, value);
            """
        )
    }()

    private static let interleaveKernel: MLXFast.MLXFastKernel = {
        MLXFast.metalKernel(
            name: "interleave_frequency_phases",
            inputNames: ["low", "high", "shortcut"],
            outputNames: ["y"],
            source: """
                uint index = thread_position_in_grid.x;
                if (index >= SIZE) return;
                uint channel = index % CHANNELS;
                uint position = index / CHANNELS;
                uint phase = position % STRIDE;
                uint cell = position / STRIDE;
                uint group = STRIDE / 2;
                uint source = (cell * group + phase % group) * CHANNELS + channel;
                float value = phase < group ? low[source] : high[source];
                y[index] = value + shortcut[cell * CHANNELS + channel];
            """
        )
    }()

    public init(directory: URL, chunkBatch: Int = 1, dtype: DType = .float16) throws {
        setenv("MLX_CONV_WINOGRAD", "0", 0)

        let configURL = directory.appendingPathComponent("config.json")
        let configData = try Data(contentsOf: configURL)
        self.config = try JSONDecoder().decode(AudioDecoderConfig.self, from: configData)
        self.dtype = dtype
        self.chunkBatch = max(1, chunkBatch)

        let weightsURL = directory.appendingPathComponent("weights.safetensors")
        let rawWeights = try MLX.loadArrays(url: weightsURL)
        var converted: [String: MLXArray] = [:]
        converted.reserveCapacity(rawWeights.count)
        for (name, value) in rawWeights {
            converted[name] = value.asType(dtype)
        }
        self.weights = converted

        var toBuild: [(String, (Int, Int))] = [("pre_split_block", (1, 1))]
        for (idx, stride) in Self.strides.enumerated() {
            toBuild.append(("decoder_stream.\(idx)", stride))
        }
        for (name, stride) in toBuild {
            self.upsample[name] = try buildPhaseConvolutions(name: "\(name).transposed_conv.weight", stride: stride)
        }

        let remainingArrays = Array(self.weights.values) + self.upsample.values.flatMap { $0.map(\.weight) }
        eval(remainingArrays)
    }

    private static func phases(kernel: Int, stride: Int) -> [(taps: [Int: [Int]], phases: [Int], low: Int, high: Int)] {
        let padding = (kernel - stride) / 2
        let count = kernel / stride
        var orderedKeys: [(Int, Int)] = []
        var groups: [String: [Int: [Int]]] = [:]
        var phaseOrder: [String: [Int]] = [:]

        for phase in 0 ..< stride {
            let total = phase + padding
            let shift = total / stride
            let first = total % stride
            let taps = (0 ..< count).map { idx in
                stride * (count - 1 - idx) + first
            }
            let low = count - 1 - shift
            let high = shift
            let key = "\(low):\(high)"
            if groups[key] == nil {
                orderedKeys.append((low, high))
                groups[key] = [:]
                phaseOrder[key] = []
            }
            groups[key]![phase] = taps
            phaseOrder[key]!.append(phase)
        }

        return orderedKeys.map { (low, high) in
            let key = "\(low):\(high)"
            return (groups[key]!, phaseOrder[key]!, low, high)
        }
    }

    private func buildPhaseConvolutions(name: String, stride: (Int, Int)) throws -> [CompiledPhaseConv] {
        guard let weight = weights.removeValue(forKey: name) else {
            throw ACEMusicError.invalidConfiguration("Missing decoder weight \(name)")
        }
        let timeGroups = Self.phases(kernel: weight.dim(1), stride: stride.0)
        let freqGroups = Self.phases(kernel: weight.dim(2), stride: stride.1)

        var result: [CompiledPhaseConv] = []
        for tg in timeGroups {
            for fg in freqGroups {
                var kernels: [MLXArray] = []
                kernels.reserveCapacity(tg.phases.count * fg.phases.count)
                for t in tg.phases {
                    let tIdx = MLXArray(tg.taps[t]!.map { Int32($0) })
                    let sliceT = weight[0..., tIdx]
                    for f in fg.phases {
                        let fIdx = MLXArray(fg.taps[f]!.map { Int32($0) })
                        kernels.append(sliceT[0..., 0..., fIdx])
                    }
                }
                result.append(
                    CompiledPhaseConv(
                        weight: concatenated(kernels, axis: 0),
                        low: (tg.low, fg.low),
                        high: (tg.high, fg.high),
                        timePhases: tg.phases,
                        frequencyPhases: fg.phases
                    )
                )
            }
        }
        return result
    }

    private static func conv2dAsymmetric(
        _ x: MLXArray,
        _ weight: MLXArray,
        low: (Int, Int),
        high: (Int, Int)
    ) -> MLXArray {
        if low.0 == high.0 && low.1 == high.1 {
            return MLX.conv2d(x, weight, padding: IntOrPair([low.0, low.1]))
        }
        let padT = max(low.0, high.0)
        let padF = max(low.1, high.1)
        let y = MLX.conv2d(x, weight, padding: IntOrPair([padT, padF]))
        let trimTop = padT - low.0
        let trimBottom = padT - high.0
        let trimLeft = padF - low.1
        let trimRight = padF - high.1
        let endT = y.dim(1) - trimBottom
        let endF = y.dim(2) - trimRight
        return y[0..., trimTop ..< endT, trimLeft ..< endF, 0...]
    }

    private func snake(_ x: MLXArray, name: String) -> MLXArray {
        let alpha = weights["\(name).alpha"]!
        let inverseBeta = weights["\(name).inverse_beta"]!
        if x.ndim == 3 {
            let s = sin(x * alpha)
            return x + inverseBeta * (s * s)
        }
        let size = x.size
        guard size > 0 else { return x }
        return Self.snakeKernel(
            [x, alpha, inverseBeta],
            template: [
                ("SIZE", size),
                ("CHANNELS", x.dim(3)),
                ("BINS", x.dim(2)),
            ],
            grid: (size, 1, 1),
            threadGroup: (min(256, size), 1, 1),
            outputShapes: [x.shape],
            outputDTypes: [x.dtype],
            stream: .gpu
        )[0]
    }

    private func linear(_ x: MLXArray, name: String) -> MLXArray {
        matmul(x, weights["\(name).weight"]!.T) + weights["\(name).bias"]!
    }

    private func block(_ input: MLXArray, name: String, stride: (Int, Int), staged: Bool = true) -> MLXArray {
        let batch = input.dim(0)
        let time = input.dim(1)
        let frequency = input.dim(2)

        let shortcut = linear(input, name: "\(name).projection") + weights["\(name).transposed_conv.bias"]!
        var x = snake(input, name: "\(name).act")
        if staged { eval(shortcut, x) }

        x = MLX.conv2d(x, weights["\(name).conv1.weight"]!, padding: IntOrPair(1)) + weights["\(name).conv1.bias"]!
        if staged { eval(x) }

        x = snake(x, name: "\(name).act")
        if staged { eval(x) }

        let channels = x.dim(3)
        let convolutions = upsample[name]!

        if stride.0 == 1 && stride.1 > 1 {
            precondition(convolutions.count == 2)
            let lowConv = convolutions[0]
            let highConv = convolutions[1]
            let low = Self.conv2dAsymmetric(x, lowConv.weight, low: lowConv.low, high: lowConv.high)
            let high = Self.conv2dAsymmetric(x, highConv.weight, low: highConv.low, high: highConv.high)
            if staged { eval(low, high) }

            let outFreq = frequency * stride.1
            let size = batch * time * outFreq * channels
            let y = Self.interleaveKernel(
                [low, high, shortcut],
                template: [
                    ("SIZE", size),
                    ("CHANNELS", channels),
                    ("STRIDE", stride.1),
                ],
                grid: (size, 1, 1),
                threadGroup: (min(256, max(1, size)), 1, 1),
                outputShapes: [[batch, time, outFreq, channels]],
                outputDTypes: [low.dtype],
                stream: .gpu
            )[0]
            if staged { eval(y) }
            return y
        }

        var phases: [Int: MLXArray] = [:]
        for conv in convolutions {
            let raw = Self.conv2dAsymmetric(x, conv.weight, low: conv.low, high: conv.high)
            let reshaped = raw.reshaped(batch, time, frequency, conv.timePhases.count, conv.frequencyPhases.count, channels)
            for (ti, tPhase) in conv.timePhases.enumerated() {
                for (fi, fPhase) in conv.frequencyPhases.enumerated() {
                    let key = tPhase * stride.1 + fPhase
                    phases[key] = reshaped[0..., 0..., 0..., ti, fi, 0...]
                }
            }
        }

        var rows: [MLXArray] = []
        rows.reserveCapacity(stride.0)
        for t in 0 ..< stride.0 {
            let cols = (0 ..< stride.1).map { f in phases[t * stride.1 + f]! }
            rows.append(stacked(cols, axis: 3))
        }
        let expanded = stacked(rows, axis: 2) + shortcut[0..., 0..., .newAxis, 0..., .newAxis, 0...]
        let result = expanded.reshaped(batch, time * stride.0, frequency * stride.1, channels)
        if staged { eval(result) }
        return result
    }

    private func spectrum(_ latent: MLXArray) -> MLXArray {
        let batch = latent.dim(0)
        let frames = latent.dim(1)
        let bName = "bottleneck_block"

        var x = linear(snake(latent, name: "\(bName).act"), name: "\(bName).conv1")
        x = linear(snake(x, name: "\(bName).act2"), name: "\(bName).conv2") + linear(latent, name: "\(bName).shortcut")
        x = x.reshaped(batch, frames, 8 * width, 8).transposed(0, 1, 3, 2)

        x = block(x, name: "pre_split_block", stride: (1, 1), staged: true)
        let halves = MLX.split(x, parts: 2, axis: -1)
        x = concatenated(halves, axis: 0)

        for (index, stride) in Self.strides.enumerated() {
            x = block(x, name: "decoder_stream.\(index)", stride: stride, staged: true)
        }
        return MLX.conv2d(x, weights["output_conv.weight"]!, padding: IntOrPair(3)) + weights["output_conv.bias"]!
    }

    private func decodeChunks(_ chunks: MLXArray) -> MLXArray {
        let count = chunks.dim(0)
        let frames = chunks.dim(1)
        let spec = spectrum(chunks.asType(dtype)).asType(.float32)
        let realPart = spec[0..., 0..., 0..., 0]
        let imagPart = spec[0..., 0..., 0..., 1]
        let complexBins = realPart + imagPart.asImaginary()
        let paddedBins = MLX.padded(
            complexBins,
            widths: [IntOrPair(0), IntOrPair(0), IntOrPair((0, 1))]
        )
        let signal = MLX.irfft(paddedBins, n: DecoderISTFT.fftSize, axis: -1, stream: .gpu)
        let audio = DecoderISTFT.overlapAdd(frames: signal, samples: frames * samplesPerLatent)
        return audio.reshaped(2, count, -1).swappedAxes(0, 1) // [count, 2, samples]
    }

    /// Streams contiguous stereo `[samples, 2]` float32 PCM pieces starting from `startSample`.
    public func iterPCM(latent: MLXArray, startSample: Int = 0, onPiece: (MLXArray) -> Void) throws {
        let lat = latent.asType(.float32)
        let total = lat.dim(0)
        let spl = samplesPerLatent
        guard startSample >= 0 && startSample <= total * spl else {
            throw ACEMusicError.invalidState("startSample \(startSample) outside latent window [0, \(total * spl)]")
        }
        if startSample == total * spl {
            return
        }

        let hop = chunkFrames - chunkOverlap
        var starts: [Int] = []
        if total >= chunkFrames {
            var s = 0
            while s <= total - chunkFrames {
                starts.append(s)
                s += hop
            }
        }
        if starts.isEmpty || starts.last! + chunkFrames != total {
            starts.append(max(0, total - chunkFrames))
        }

        let margin = (chunkOverlap / 2) * spl
        var position = startSample

        var first = 0
        while first < starts.count {
            let groupEndIdx = min(first + chunkBatch, starts.count)
            let group = Array(starts[first ..< groupEndIdx])
            let lastGroup = (groupEndIdx == starts.count)

            var groupSampleEnd = min(total, group.last! + chunkFrames) * spl
            if !lastGroup {
                groupSampleEnd -= margin
            }
            if groupSampleEnd <= position {
                first = groupEndIdx
                continue
            }

            let stackedChunks = stacked(group.map { start in
                let end = min(total, start + chunkFrames)
                return lat[start ..< end]
            }, axis: 0)
            let audio = decodeChunks(stackedChunks)

            for (offset, start) in group.enumerated() {
                let index = first + offset
                let end = audio.dim(2) - (index < starts.count - 1 ? margin : 0)
                let absoluteEnd = start * spl + end
                if absoluteEnd <= position {
                    continue
                }
                let localStart = position - start * spl
                let piece = audio[offset, 0..., localStart ..< end].T
                eval(piece)
                onPiece(piece)
                position = absoluteEnd
            }

            first = groupEndIdx
        }
    }

    /// Decodes the entire latent `[frames, 128]` from `startSample` into `[samples, 2]` float32 PCM.
    public func decode(latent: MLXArray, startSample: Int = 0) throws -> MLXArray {
        var pieces: [MLXArray] = []
        try iterPCM(latent: latent, startSample: startSample) { piece in
            pieces.append(piece)
        }
        if pieces.isEmpty {
            return MLXArray.zeros([0, 2], dtype: .float32)
        }
        let result = concatenated(pieces, axis: 0)
        eval(result)
        return result
    }
}
