import Foundation
import MLX
import MLXNN

import ACEMusicCore
import ACEMusicLM

/// Six-layer refiner constants stored in `dit/weights.safetensors` under `layers.{18..23}`.
public struct RefinerConstants {
    public let key: MLXArray   // BF16 [heads, 16, dim]
    public let value: MLXArray // BF16 [heads, 16, dim]
    public let scale: MLXArray // F32 []
    public let headDim: Int

    public init(key: MLXArray, value: MLXArray, scale: MLXArray, headDim: Int) {
        self.key = key
        self.value = value
        self.scale = scale
        self.headDim = headDim
    }
}

/// One Qwen3.5 tower inside the DiT (caption encoder, lyric encoder, or bidirectional audio backbone).
public final class DiTTower {
    public let layers: [Qwen35DecoderBlock]
    public let finalNorm: Qwen35RMSNorm
    public let bidirectional: Bool
    public let refinerConstants: [Int: RefinerConstants]

    public init(
        config: Qwen35TextConfig,
        weights: inout [String: MLXArray],
        normWeight: MLXArray,
        bidirectional: Bool,
        quantization: QuantizationOption = .none
    ) throws {
        self.bidirectional = bidirectional
        self.refinerConstants = try Self.extractRefinerConstants(
            weights: &weights,
            config: config,
            bidirectional: bidirectional
        )

        self.layers = (0 ..< config.numHiddenLayers).map { idx in
            Qwen35DecoderBlock(config, layerIdx: idx, ditExactMode: true)
        }
        self.finalNorm = Qwen35RMSNorm(
            dimensions: config.hiddenSize,
            eps: config.rmsNormEps,
            float32OffsetMode: true
        )
        try self.finalNorm.update(
            parameters: ModuleParameters.unflattened(["weight": normWeight.asType(.bfloat16)]),
            verify: [.all]
        )

        for (i, layer) in layers.enumerated() {
            let prefix = "layers.\(i)."
            var layerFlat: [String: MLXArray] = [:]
            let matchingKeys = weights.keys.filter { $0.hasPrefix(prefix) }
            for key in matchingKeys {
                let raw = weights.removeValue(forKey: key)!
                let subKey = String(key.dropFirst(prefix.count))
                var val = raw.asType(.bfloat16)
                if subKey.hasSuffix("conv1d.weight") && val.ndim == 3 && val.dim(1) == 1 && val.dim(2) > 1 {
                    val = val.swappedAxes(1, 2)
                }
                layerFlat[subKey] = val
            }

            try layer.update(
                parameters: ModuleParameters.unflattened(layerFlat),
                verify: [.noUnusedKeys, .allModelKeysSet]
            )
            if quantization != .none {
                quantize(model: layer, groupSize: 64, bits: quantization.bits)
            }
            eval(layer)
        }
        eval(finalNorm)
    }

    private static func extractRefinerConstants(
        weights: inout [String: MLXArray],
        config: Qwen35TextConfig,
        bidirectional: Bool
    ) throws -> [Int: RefinerConstants] {
        let fields = ["refiner_key", "refiner_value", "refiner_scale"]
        let found = Set(weights.keys.filter { key in
            guard let suffix = key.split(separator: ".").last else { return false }
            return fields.contains(String(suffix))
        })
        if found.isEmpty {
            return [:]
        }
        guard bidirectional && config.numHiddenLayers == 24 && config.hiddenSize == 2048 else {
            throw ACEMusicError.invalidConfiguration("Refiner constants require 24-layer 2048-dim bidirectional DiT tower")
        }

        var expected = Set<String>()
        for i in 18 ..< 24 {
            for f in fields {
                expected.insert("layers.\(i).\(f)")
            }
        }
        guard found == expected else {
            throw ACEMusicError.invalidConfiguration("Incomplete refiner constants in DiT checkpoint")
        }

        var result: [Int: RefinerConstants] = [:]
        for i in 18 ..< 24 {
            let rawK = weights.removeValue(forKey: "layers.\(i).refiner_key")!
            let rawV = weights.removeValue(forKey: "layers.\(i).refiner_value")!
            let scale = weights.removeValue(forKey: "layers.\(i).refiner_scale")!

            let heads = (i == 19 || i == 23) ? config.numAttentionHeads : config.linearNumKeyHeads
            let dim = config.hiddenSize / heads
            let key = rawK.reshaped(16, heads, dim).transposed(1, 0, 2)
            let value = rawV.reshaped(16, heads, dim).transposed(1, 0, 2)
            eval(key, value, scale)
            result[i] = RefinerConstants(key: key, value: value, scale: scale, headDim: dim)
        }
        return result
    }

    public static func applyRefiner(
        output: MLXArray,
        query: MLXArray,
        constants: RefinerConstants,
        audioStart: Int,
        attentionMask: MLXArray?
    ) -> MLXArray {
        let batch = query.dim(0)
        let heads = query.dim(2)
        let dim = query.dim(3)
        let q = query[0..., audioStart..., 0..., 0...].transposed(0, 2, 1, 3)
        let delta = MLXFast.scaledDotProductAttention(
            queries: q,
            keys: constants.key[.newAxis],
            values: constants.value[.newAxis],
            scale: pow(Float(dim), -0.5),
            mask: .none
        )
        let mixed = delta.transposed(0, 2, 1, 3).reshaped(batch, -1, heads * dim)
        let audio = output[0..., audioStart..., 0...]
        var refined = audio + (mixed.asType(.float32) * constants.scale).asType(audio.dtype)
        if let attentionMask {
            let valid = isFinite(attentionMask[.ellipsis, audioStart...]).reshaped(1, -1, 1)
            refined = MLX.where(valid, refined, audio)
        }
        return concatenated([output[0..., 0 ..< audioStart, 0...], refined], axis: 1)
    }

    public func forward(
        _ input: MLXArray,
        causal: Bool = false,
        attentionMask: MLXArray? = nil,
        reverse: MLXArray? = nil,
        audioStart: Int? = nil
    ) -> MLXArray {
        let maskMode: MLXFast.ScaledDotProductAttentionMaskMode
        if causal {
            maskMode = input.dim(1) > 1 ? .causal : .none
        } else if let attentionMask {
            maskMode = .array(attentionMask)
        } else {
            maskMode = .none
        }

        var x = input
        for (index, layer) in layers.enumerated() {
            let normalized = layer.inputLayerNorm(x)
            let constants = refinerConstants[index]

            var update: MLXArray
            var query: MLXArray?

            if !layer.isLinear {
                let res = layer.selfAttn!(normalized, mask: maskMode, cache: nil)
                update = res.output
                query = res.rotatedQuery
            } else if bidirectional && index % 2 == 1, let reverse {
                let revIn = normalized[0..., reverse, 0...]
                let res = layer.linearAttn!(revIn, mask: nil, cache: nil)
                update = res.output[0..., reverse, 0...]
                query = (constants != nil) ? res.refinerQuery[0..., reverse, 0..., 0...] : nil
            } else {
                let res = layer.linearAttn!(normalized, mask: nil, cache: nil)
                update = res.output
                query = res.refinerQuery
            }

            if let constants {
                let startPos = audioStart ?? 0
                update = Self.applyRefiner(
                    output: update,
                    query: query!,
                    constants: constants,
                    audioStart: startPos,
                    attentionMask: attentionMask
                )
            }

            let h = x + update
            x = h + layer.mlp(layer.postAttentionLayerNorm(h))
        }

        return finalNorm(x)
    }
}

/// Native MLX Swift inference for the streaming 2B DiT (music tokens -> 25 Hz latents).
/// Port of `acemusic/backend/mlx/dit.py`.
public final class AceMusicFlashDiT {
    public struct GenerationMetrics: Sendable {
        public let frames: Int
        public let modelFrames: Int
        public let conditionCacheHit: Bool
        public let conditionSeconds: Double
        public let seconds: Double
        public let steps: Int
        public let nfe: Int
        public let sampler: String
        public let shift: Float
        public let guidance: String
        public let cfgScale: Float
    }

    public let config: DiTConfig
    public let textQuantization: QuantizationOption
    public let tokenizer: ACETokenizer
    public let patchSize: Int

    public let promptTower: DiTTower
    public let lyricTower: DiTTower
    public let backboneTower: DiTTower

    private let promptEmbed: any UnaryLayer
    private let lyricEmbed: any UnaryLayer
    private var weights: [String: MLXArray]
    private let inputWeight: MLXArray
    private var compiledForward: (([MLXArray]) -> [MLXArray])?

    private var promptCacheOrder: [String] = []
    private var promptCache: [String: MLXArray] = [:]
    private var lyricCacheOrder: [String] = []
    private var lyricCache: [String: MLXArray] = [:]

    public static func load(
        directory: URL,
        textQuantization: QuantizationOption = .int4
    ) async throws -> AceMusicFlashDiT {
        let tokenizerDir = directory.appendingPathComponent("tokenizer")
        let tokenizer = try await ACETokenizer.load(from: tokenizerDir)
        return try AceMusicFlashDiT(directory: directory, tokenizer: tokenizer, textQuantization: textQuantization)
    }

    public init(
        directory: URL,
        tokenizer: ACETokenizer,
        textQuantization: QuantizationOption = .int4
    ) throws {
        self.textQuantization = textQuantization
        self.tokenizer = tokenizer

        let configURL = directory.appendingPathComponent("config.json")
        let configData = try Data(contentsOf: configURL)
        self.config = try JSONDecoder().decode(DiTConfig.self, from: configData)

        let weightsURL = directory.appendingPathComponent("weights.safetensors")
        var rawWeights = try MLX.loadArrays(url: weightsURL)

        func popPrefix(_ prefix: String) -> [String: MLXArray] {
            var sliced: [String: MLXArray] = [:]
            for key in rawWeights.keys where key.hasPrefix(prefix) {
                let sub = String(key.dropFirst(prefix.count))
                // Map `layers.i...`
                sliced[sub] = rawWeights.removeValue(forKey: key)!
            }
            return sliced
        }

        var promptWeights = popPrefix("prompt_encoder.transformer.")
        let promptNorm = rawWeights.removeValue(forKey: "prompt_encoder.norm.weight")!
        self.promptTower = try DiTTower(
            config: config.textTower,
            weights: &promptWeights,
            normWeight: promptNorm,
            bidirectional: false,
            quantization: textQuantization
        )

        var lyricWeights = popPrefix("lyrics_encoder.transformer.")
        let lyricNorm = rawWeights.removeValue(forKey: "lyrics_encoder.norm.weight")!
        self.lyricTower = try DiTTower(
            config: config.textTower,
            weights: &lyricWeights,
            normWeight: lyricNorm,
            bidirectional: false,
            quantization: textQuantization
        )

        var backboneWeights = popPrefix("model.transformer.")
        let backboneNorm = rawWeights.removeValue(forKey: "model.final_norm.weight")!
        self.backboneTower = try DiTTower(
            config: config.tower,
            weights: &backboneWeights,
            normWeight: backboneNorm,
            bidirectional: true,
            quantization: .none
        )

        guard let pW = rawWeights.removeValue(forKey: "prompt_encoder.embed_tokens.weight"),
              let lW = rawWeights.removeValue(forKey: "lyrics_encoder.embed_tokens.weight")
        else {
            throw ACEMusicError.invalidConfiguration("Missing text encoder embed_tokens weights")
        }
        if textQuantization != .none {
            let pQ = QuantizedEmbedding(weight: pW, groupSize: 64, bits: textQuantization.bits)
            let lQ = QuantizedEmbedding(weight: lW, groupSize: 64, bits: textQuantization.bits)
            eval(pQ, lQ)
            self.promptEmbed = pQ
            self.lyricEmbed = lQ
        } else {
            let pRaw = Embedding(weight: pW)
            let lRaw = Embedding(weight: lW)
            eval(pRaw, lRaw)
            self.promptEmbed = pRaw
            self.lyricEmbed = lRaw
        }

        let pin = rawWeights["model.proj_in.weight"]!
        let pSize = pin.dim(pin.ndim - 1)
        self.patchSize = pSize
        self.inputWeight = concatenated((0 ..< pSize).map { pin[.ellipsis, $0] }, axis: 1)

        self.weights = rawWeights
        var evalTargets = Array(rawWeights.values)
        evalTargets.append(inputWeight)
        eval(evalTargets)
        self.compiledForward = MLX.compile(inputs: [], shapeless: false) { [unowned self] args in
            [self.forwardVelocityUncompiled(
                latent: args[0],
                staticFeatures: args[1],
                music: args[2],
                text: args[3],
                time: args[4],
                attention: args[5],
                reverse: args[6]
            )]
        }
    }

    private static func apgCore(
        cond: MLXArray,
        uncond: MLXArray,
        previous: MLXArray,
        valid: MLXArray,
        momentum: MLXArray,
        eta: MLXArray,
        threshold: MLXArray?,
        scale: MLXArray
    ) -> [MLXArray] {
        let delta = ((cond - uncond) + momentum.asType(cond.dtype) * previous) * valid
        var value = delta.asType(.float32)
        let direction = cond.asType(.float32) * valid

        if let threshold {
            let norm = sqrt(sum(value * value, axis: 0)).asType(delta.dtype)
            let eps = MLXArray(Float(1e-12), dtype: delta.dtype)
            let factor = minimum(
                MLXArray(Float(1.0), dtype: delta.dtype),
                threshold.asType(delta.dtype) / maximum(norm, eps)
            )
            value = (delta * factor).asType(.float32)
        }

        let dirNorm = maximum(sqrt(sum(direction * direction, axis: 0)), MLXArray(Float(1e-12)))
        let unit = direction / dirNorm
        let parallel = sum(value * unit, axis: 0) * unit
        let orthogonal = (value - parallel).asType(cond.dtype)
        let guided = cond + (scale.asType(cond.dtype) - MLXArray(Float(1.0), dtype: cond.dtype))
            * (orthogonal + eta.asType(cond.dtype) * parallel.asType(cond.dtype))
        return [guided.asType(.float32) * valid, delta]
    }

    private static let compiledAPGThresholded: @Sendable ([MLXArray]) -> [MLXArray] = MLX.compile(shapeless: false) { args in
        apgCore(
            cond: args[0],
            uncond: args[1],
            previous: args[2],
            valid: args[3],
            momentum: args[4],
            eta: args[5],
            threshold: args[6],
            scale: args[7]
        )
    }

    private static let compiledAPGUnthresholded: @Sendable ([MLXArray]) -> [MLXArray] = MLX.compile(shapeless: false) { args in
        apgCore(
            cond: args[0],
            uncond: args[1],
            previous: args[2],
            valid: args[3],
            momentum: args[4],
            eta: args[5],
            threshold: nil,
            scale: args[6]
        )
    }

    /// Adaptive Projected Guidance matching `dit.py:_apg`.
    public static func apg(
        cond: MLXArray,
        uncond: MLXArray,
        previous: MLXArray,
        valid: MLXArray,
        momentum: Float,
        eta: Float,
        threshold: Float,
        scale: Float
    ) -> (guided: MLXArray, delta: MLXArray) {
        let out: [MLXArray]
        if threshold > 0 {
            out = compiledAPGThresholded([
                cond,
                uncond,
                previous,
                valid,
                MLXArray(momentum),
                MLXArray(eta),
                MLXArray(threshold),
                MLXArray(scale),
            ])
        } else {
            out = compiledAPGUnthresholded([
                cond,
                uncond,
                previous,
                valid,
                MLXArray(momentum),
                MLXArray(eta),
                MLXArray(scale),
            ])
        }
        return (out[0], out[1])
    }

    private func linear(_ x: MLXArray, _ name: String) -> MLXArray {
        MLX.addMM(weights["model.\(name).bias"]!, x, weights["model.\(name).weight"]!.T)
    }

    public func encodeConditions(_ condition: DiTCondition) -> (prompt: MLXArray, lyric: MLXArray, allCacheHits: Bool) {
        let (captionPrompt, lyricPrompt) = condition.formatted()

        let promptHit = promptCache[captionPrompt] != nil
        let promptEmb: MLXArray
        if let cached = promptCache[captionPrompt] {
            promptCacheOrder.removeAll { $0 == captionPrompt }
            promptCacheOrder.append(captionPrompt)
            promptEmb = cached
        } else {
            let ids = Array(tokenizer.encode(text: captionPrompt, addSpecialTokens: true).prefix(512)).map { Int32($0) }
            let embedded = promptEmbed(MLXArray(ids)[.newAxis, 0...])
            let encoded = promptTower.forward(embedded, causal: true)[0]
            promptCache[captionPrompt] = encoded
            promptCacheOrder.append(captionPrompt)
            if promptCacheOrder.count > 8 {
                let oldest = promptCacheOrder.removeFirst()
                promptCache.removeValue(forKey: oldest)
            }
            promptEmb = encoded
        }

        let lyricHit = lyricCache[lyricPrompt] != nil
        let lyricEmb: MLXArray
        if let cached = lyricCache[lyricPrompt] {
            lyricCacheOrder.removeAll { $0 == lyricPrompt }
            lyricCacheOrder.append(lyricPrompt)
            lyricEmb = cached
        } else {
            let ids = Array(tokenizer.encode(text: lyricPrompt, addSpecialTokens: true).prefix(2048)).map { Int32($0) }
            let embedded = lyricEmbed(MLXArray(ids)[.newAxis, 0...])
            let encoded = lyricTower.forward(embedded, causal: true)[0]
            lyricCache[lyricPrompt] = encoded
            lyricCacheOrder.append(lyricPrompt)
            if lyricCacheOrder.count > 8 {
                let oldest = lyricCacheOrder.removeFirst()
                lyricCache.removeValue(forKey: oldest)
            }
            lyricEmb = encoded
        }

        return (promptEmb, lyricEmb, promptHit && lyricHit)
    }

    private func forwardVelocity(
        latent: MLXArray,
        staticFeatures: MLXArray,
        music: MLXArray,
        text: MLXArray,
        time: MLXArray,
        attention: MLXArray,
        reverse: MLXArray
    ) -> MLXArray {
        if let compiledForward {
            return compiledForward([latent, staticFeatures, music, text, time, attention, reverse])[0]
        }
        return forwardVelocityUncompiled(
            latent: latent,
            staticFeatures: staticFeatures,
            music: music,
            text: text,
            time: time,
            attention: attention,
            reverse: reverse
        )
    }

    private func forwardVelocityUncompiled(
        latent: MLXArray,
        staticFeatures: MLXArray,
        music: MLXArray,
        text: MLXArray,
        time: MLXArray,
        attention: MLXArray,
        reverse: MLXArray
    ) -> MLXArray {
        let target = linear(latent.asType(.bfloat16), "target_proj")
        let patches = concatenated([target, staticFeatures], axis: 1).reshaped(latent.dim(0) / patchSize, -1)
        let audio = MLX.addMM(weights["model.proj_in.bias"]!, patches, inputWeight.T) + music

        let freqs = exp(-Float(log(10_000.0)) * MLXArray(0 ..< 128).asType(.float32) / Float(128))
        let theta = time * freqs
        let timeEmbedding = concatenated([cos(theta), sin(theta)])[.newAxis, 0...].asType(.bfloat16)
        let tEmb = linear(silu(linear(timeEmbedding, "t_embed.mlp.0")), "t_embed.mlp.2")

        let sequence = concatenated([text, tEmb, audio], axis: 0)[.newAxis, 0..., 0...]
        let fullHidden = backboneTower.forward(
            sequence,
            causal: false,
            attentionMask: attention,
            reverse: reverse,
            audioStart: text.dim(0) + 1
        )
        let audioLen = audio.dim(0)
        let totalLen = fullHidden.dim(1)
        let hidden = fullHidden[0, (totalLen - audioLen) ..< totalLen, 0...]

        let pOutWeight = weights["model.proj_out.weight"]!
        let pOutBias = weights["model.proj_out.bias"]!
        let expanded = stacked(
            (0 ..< patchSize).map { i in
                MLX.addMM(pOutBias, hidden, pOutWeight[.ellipsis, i])
            },
            axis: 1
        )
        return linear(expanded.reshaped(latent.dim(0), -1), "flow_head")
    }

    public func generate(
        musicTokenIds: [Int],
        condition: DiTCondition,
        reference: MLXArray,
        seed: Int,
        redo: Int,
        steps: Int,
        cfgScale: Float = 1.0,
        sampler: String = "ab3",
        noise explicitNoise: MLXArray? = nil,
        fullContext: Bool = false
    ) throws -> (latent: MLXArray, metrics: GenerationMetrics) {
        let frames = musicTokenIds.count
        let modelFrames: Int
        let patches: Int
        if fullContext {
            modelFrames = frames + (frames % 2)
            patches = modelFrames / patchSize
        } else {
            modelFrames = TimelineConstants.windowFrames
            patches = (frames + patchSize - 1) / patchSize
        }

        let refLen = reference.dim(0)
        guard frames > 0 && frames <= modelFrames && redo >= 0 && redo <= refLen && refLen < frames else {
            throw ACEMusicError.invalidState("Invalid DiT window: frames=\(frames), modelFrames=\(modelFrames), ref=\(refLen), redo=\(redo)")
        }
        for code in musicTokenIds where code < 0 || code >= 32_768 {
            throw ACEMusicError.invalidState("Invalid music token id \(code)")
        }

        let started = ContinuousClock.now
        let (promptEmb, lyricEmb, cacheHit) = encodeConditions(condition)
        eval(promptEmb, lyricEmb)
        let condDone = ContinuousClock.now

        let pos = MLXArray(0 ..< modelFrames).asType(.int32)
        let zeroArr = MLXArray(Int32(0))
        let marks = MLX.where(
            (pos % Int32(5)) .== zeroArr,
            floorDivide(pos, Int32(5)) + Int32(1),
            zeroArr
        ).asType(.int32)

        let silence = weights["silence_latents"]![0]
        let tileReps = Int(ceil(Double(modelFrames) / Double(silence.dim(0))))
        let source = tiled(silence, repetitions: [tileReps, 1])[0 ..< modelFrames, 0...]

        let maskIdx: MLXArray = fullContext
            ? (pos .< MLXArray(Int32(frames))).asType(.int32)
            : MLXArray.ones(like: pos)

        let staticFeatures = concatenated([
            linear(source.asType(.bfloat16), "src_proj"),
            weights["model.embeddings.mask_embed.weight"]![maskIdx],
            weights["model.embeddings.time_embed.weight"]![marks],
        ], axis: 1)

        var paddedCodes = musicTokenIds.map { Int32($0) }
        if modelFrames > frames {
            paddedCodes.append(contentsOf: Array(repeating: Int32(musicTokenIds.last!), count: modelFrames - frames))
        }
        let musicEmbedded = weights["model.embeddings.ace_music_token_embed.weight"]![MLXArray(paddedCodes)]
            .reshaped(modelFrames / patchSize, -1)
        let music = matmul(musicEmbedded, weights["model.embeddings.ace_music_token_proj.weight"]!.T)

        let vocal = weights["model.vocal_ref_encoder.null_token"]!.reshaped(1, -1)
        let text = concatenated([
            linear(promptEmb, "prompt_proj"),
            linear(lyricEmb, "lyric_proj"),
            vocal,
        ], axis: 0)
        let nullText = concatenated([
            linear(broadcast(weights["prompt_null_emb"]!, to: promptEmb.shape), "prompt_proj"),
            linear(broadcast(weights["lyrics_null_emb"]!, to: lyricEmb.shape), "lyric_proj"),
            vocal,
        ], axis: 0)

        let seqTotal = text.dim(0) + 1 + modelFrames / patchSize
        let sequence = MLXArray(0 ..< seqTotal).asType(.int32)
        let validEnd = Int32(text.dim(0) + 1 + patches)
        let zeroF32 = MLXArray(Float(0.0))
        let negInfF32 = MLXArray(-Float.infinity)
        let attention = MLX.where(sequence .< validEnd, zeroF32, negInfF32)
            .asType(.bfloat16)
            .reshaped(1, 1, 1, seqTotal)
        let reverse = MLX.where(sequence .< validEnd, MLXArray(validEnd - 1) - sequence, sequence)
        let valid = (pos .< MLXArray(Int32(frames))).asType(.bool)[0..., .newAxis]

        var noise: MLXArray
        if fullContext {
            let baseNoise: MLXArray
            if let explicitNoise {
                baseNoise = explicitNoise
            } else {
                baseNoise = MLXRandom.normal([frames, 128], key: MLXRandom.key(UInt64(bitPattern: Int64(seed))))
            }
            if modelFrames > frames {
                noise = concatenated([baseNoise[0 ..< frames], source[frames...].asType(baseNoise.dtype)], axis: 0)
            } else {
                noise = baseNoise[0 ..< frames]
            }
        } else if let explicitNoise {
            if explicitNoise.dim(0) == frames && frames < modelFrames {
                noise = MLX.padded(explicitNoise, widths: [IntOrPair((0, modelFrames - frames)), IntOrPair((0, 0))])
            } else {
                noise = explicitNoise
            }
        } else {
            noise = MLXRandom.normal([modelFrames, 128], key: MLXRandom.key(UInt64(bitPattern: Int64(seed))))
        }

        let locked = refLen - redo
        var momentum = MLXArray.zeros([modelFrames, 128], dtype: .bfloat16)
        let opts = config.sampler

        eval(staticFeatures, music, text, nullText, attention, reverse, noise, momentum)

        func velocity(_ stateIn: MLXArray, _ time: Float, _ step: Int, _ midpoint: Bool) -> MLXArray {
            var x = stateIn
            if locked > 0 {
                let prefix = MLXArray(1.0 - time, dtype: reference.dtype) * reference[0 ..< locked]
                    + MLXArray(time, dtype: noise.dtype) * noise[0 ..< locked]
                x = concatenated([prefix, x[locked...]], axis: 0)
            }
            let tArr = MLXArray(time, dtype: .float32)
            let pred = forwardVelocity(
                latent: x,
                staticFeatures: staticFeatures,
                music: music,
                text: text,
                time: tArr,
                attention: attention,
                reverse: reverse
            )
            let progress = Float(step) / Float(steps)
            if cfgScale == 1.0 || progress < opts.cfgIntervalStart || progress >= opts.cfgIntervalEnd {
                return pred.asType(.float32) * valid
            }
            let uncond = forwardVelocity(
                latent: x,
                staticFeatures: staticFeatures,
                music: music,
                text: nullText,
                time: tArr,
                attention: attention,
                reverse: reverse
            )
            if opts.guidanceMode == "cfg" {
                return (uncond + MLXArray(cfgScale, dtype: uncond.dtype) * (pred - uncond)).asType(.float32) * valid
            }
            let (guided, updatedMom) = Self.apg(
                cond: pred,
                uncond: uncond,
                previous: momentum,
                valid: valid,
                momentum: opts.apgMomentum,
                eta: opts.apgEta,
                threshold: opts.apgNormThreshold,
                scale: cfgScale
            )
            if !midpoint {
                momentum = updatedMom
            }
            return guided
        }

        func update(_ state: MLXArray, _ vel: MLXArray, _ delta: Float) -> MLXArray {
            let next = state - MLXArray(delta, dtype: state.dtype) * vel
            eval(next, momentum)
            return next
        }

        let shift = opts.shift
        let grid: [Float] = (0 ... steps).map { idx in
            let lin = 1.0 - Float(idx) / Float(steps)
            return shift * lin / (1.0 + (shift - 1.0) * lin)
        }

        var result: MLXArray
        if sampler == "ab3" {
            result = AB3Solver.ab3(initial: noise, grid: grid, velocity: velocity, update: update)
        } else {
            var cur = noise
            for index in 0 ..< (grid.count - 1) {
                let start = grid[index]
                let end = grid[index + 1]
                cur = update(cur, velocity(cur, start, index, false), start - end)
            }
            result = cur
        }

        if redo > 0 {
            let blend = MLXArray.linspace(Float(0.0), Float(1.0), count: redo)[0..., .newAxis]
            var parts: [MLXArray] = []
            if locked > 0 {
                parts.append(reference[0 ..< locked])
            }
            parts.append(reference[locked ..< refLen] * (Float(1.0) - blend) + result[locked ..< refLen] * blend)
            parts.append(result[refLen ..< frames])
            result = concatenated(parts, axis: 0)
        } else if refLen > 0 {
            result = concatenated([reference, result[locked ..< frames]], axis: 0)
        } else {
            result = result[0 ..< frames]
        }

        eval(result)
        let ended = ContinuousClock.now

        let metrics = GenerationMetrics(
            frames: frames,
            modelFrames: modelFrames,
            conditionCacheHit: cacheHit,
            conditionSeconds: Self.seconds(from: started, to: condDone),
            seconds: Self.seconds(from: started, to: ended),
            steps: steps,
            nfe: steps + (sampler == "ab3" ? 1 : 0),
            sampler: sampler,
            shift: shift,
            guidance: opts.guidanceMode,
            cfgScale: cfgScale
        )
        return (result, metrics)
    }

    private static func seconds(from start: ContinuousClock.Instant, to end: ContinuousClock.Instant) -> Double {
        let dur = start.duration(to: end)
        return Double(dur.components.seconds) + Double(dur.components.attoseconds) * 1e-18
    }
}
