import Foundation
import MLX
import MLXLMCommon
import MLXNN

import ACEMusicCore

/// Holds loop injection parameters and initial state table from `lm/loop/`.
public final class LoopInjectionState {
    public let projection: MLXArray
    public let scale: MLXArray
    public let decay: MLXArray
    public let initialState: MLXArray
    public let orthoEps: Float?

    public static let contextLength: Int = 24_576

    public init(width: Int, loopDirectory: URL) throws {
        let configURL = loopDirectory.appendingPathComponent("config.json")
        let config: LoopBoundaryConfig
        if FileManager.default.fileExists(atPath: configURL.path) {
            let data = try Data(contentsOf: configURL)
            config = try JSONDecoder().decode(LoopBoundaryConfig.self, from: data)
        } else {
            config = LoopBoundaryConfig()
        }
        self.orthoEps = config.resolvedOrthoEpsilon

        let weightsURL = loopDirectory.appendingPathComponent("weights.safetensors")
        let weights = try MLX.loadArrays(url: weightsURL)
        guard let proj = weights["projection.weight"],
              let dtBias = weights["dt_bias"],
              let logA = weights["log_a"]
        else {
            throw ACEMusicError.invalidConfiguration("Missing loop weights in \(weightsURL.path)")
        }

        self.projection = proj.asType(.bfloat16)
        let step = softplus(dtBias.asType(.float32))
        self.scale = step.asType(.bfloat16)
        self.decay = exp(-step * exp(logA.asType(.float32))).asType(.bfloat16)

        let tableURL = loopDirectory.appendingPathComponent("initial_state.safetensors")
        if FileManager.default.fileExists(atPath: tableURL.path) {
            let table = try MLX.loadArrays(url: tableURL)
            guard let initState = table["initial_state"] else {
                throw ACEMusicError.invalidConfiguration("Missing initial_state in \(tableURL.path)")
            }
            self.initialState = initState
        } else {
            let raw = MLXRandom.normal([Self.contextLength, width], dtype: .bfloat16, key: MLXRandom.key(42))
            self.initialState = raw / MLXArray(Float(sqrt(Double(width))), dtype: .bfloat16)
        }

        eval(self.projection, self.scale, self.decay, self.initialState)
    }

    public func applyBoundary(
        hidden: MLXArray,
        start: Int,
        isFirstVisit: Bool,
        write: inout MLXArray?
    ) -> MLXArray {
        let state: MLXArray
        if isFirstVisit {
            let w = matmul(hidden, projection.T) * scale
            write = w
            let length = hidden.dim(1)
            state = initialState[start ..< (start + length)]
        } else {
            state = hidden
        }
        guard let currentWrite = write else {
            return hidden
        }
        var retained = state * decay
        if let eps = orthoEps {
            let value = retained.asType(.float32)
            let anchor = currentWrite.asType(.float32)
            let num = sum(value * anchor, axis: -1, keepDims: true)
            let den = sum(anchor * anchor, axis: -1, keepDims: true) + eps
            retained = (value - (num / den) * anchor).asType(retained.dtype)
        }
        return retained + currentWrite
    }
}

/// Physical 24-layer Qwen3.5 backbone whose modules are shared across loop visits.
public final class Qwen35PhysicalBackbone: Module {
    @ModuleInfo(key: "embed_tokens") public var embedTokens: Embedding
    @ModuleInfo(key: "layers") public var layers: [Qwen35DecoderBlock]
    @ModuleInfo(key: "norm") public var norm: Qwen35RMSNorm

    public init(_ args: Qwen35TextConfig) {
        let vocab = args.vocabSize ?? 280_845
        self._embedTokens.wrappedValue = Embedding(embeddingCount: vocab, dimensions: args.hiddenSize)
        self._layers.wrappedValue = (0 ..< args.numHiddenLayers).map { idx in
            Qwen35DecoderBlock(args, layerIdx: idx, ditExactMode: false)
        }
        self._norm.wrappedValue = Qwen35RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps, float32OffsetMode: false)
        super.init()
    }
}

/// Vocabulary-restricted tied output head matching `flash_loop.Head`.
public final class RestrictedEmbeddingHead {
    public enum Restriction: Sendable {
        case none
        case allow([Int])
        case block(ClosedRange<Int>)
    }

    private let embedTokens: Embedding
    private var allowedIdsArray: MLXArray?
    private var allowedRows: (weight: MLXArray, scales: MLXArray?, biases: MLXArray?)?
    private var blockMask: MLXArray?
    public private(set) var allowedIdsList: [Int]?
    public private(set) var lastScoredRestricted: MLXArray?

    public init(embedTokens: Embedding) {
        self.embedTokens = embedTokens
    }

    public var vocabularySize: Int {
        embedTokens.weight.dim(0)
    }

    public func restrict(_ restriction: Restriction) {
        allowedIdsArray = nil
        allowedRows = nil
        blockMask = nil
        allowedIdsList = nil
        lastScoredRestricted = nil

        switch restriction {
        case .none:
            break
        case .allow(let ids):
            let sorted = ids.sorted()
            let idx = MLXArray(sorted.map { Int32($0) })
            let w = embedTokens.weight[idx]
            if let qEmbed = embedTokens as? QuantizedEmbedding {
                let s = qEmbed.scales[idx]
                let b = qEmbed.biases?[idx]
                if let b {
                    eval(w, s, b)
                } else {
                    eval(w, s)
                }
                allowedRows = (w, s, b)
            } else {
                eval(w)
                allowedRows = (w, nil, nil)
            }
            allowedIdsArray = idx
            allowedIdsList = sorted
        case .block(let range):
            var host = [Float](repeating: 0, count: vocabularySize)
            let lo = max(0, range.lowerBound)
            let hi = min(vocabularySize - 1, range.upperBound)
            if lo <= hi {
                for i in lo ... hi {
                    host[i] = -Float.infinity
                }
            }
            let mask = MLXArray(host)
            eval(mask)
            blockMask = mask
        }
    }

    /// Computes either restricted-vocab scores `[..., len(allow)]` or full-vocab logits `[..., vocab]`.
    public func project(_ hidden: MLXArray, materializeFullWhenRestricted: Bool = false) -> MLXArray {
        if let rows = allowedRows, let ids = allowedIdsArray {
            let scored: MLXArray
            if let scales = rows.scales, let qEmbed = embedTokens as? QuantizedEmbedding {
                scored = quantizedMM(
                    hidden,
                    rows.weight,
                    scales: scales,
                    biases: rows.biases,
                    transpose: true,
                    groupSize: qEmbed.groupSize,
                    bits: qEmbed.bits,
                    mode: qEmbed.mode
                )
            } else {
                scored = matmul(hidden, rows.weight.T)
            }
            lastScoredRestricted = scored
            if !materializeFullWhenRestricted {
                return scored
            }
            var outShape = hidden.shape
            outShape[outShape.count - 1] = vocabularySize
            let full = MLXArray.full(outShape, values: MLXArray(-Float.infinity, dtype: scored.dtype), dtype: scored.dtype)
            full[.ellipsis, ids] = scored
            return full
        }

        lastScoredRestricted = nil
        let logits = embedTokens.asLinear(hidden)
        if let mask = blockMask {
            return logits + mask.asType(logits.dtype)
        }
        return logits
    }
}

/// 8–8–8 Looped Qwen3.5-2B language model (`acemusic/lm/flash_loop.py`).
public final class FlashLoopedLM {
    public let config: LMCheckpointConfig
    public let textConfig: Qwen35TextConfig
    public let loopDepth: Int
    public let backbone: Qwen35PhysicalBackbone
    public let loopState: LoopInjectionState
    public let head: RestrictedEmbeddingHead
    public let quantization: QuantizationOption

    /// Logical visit schedule mapping each logical layer index to a physical index `0..<24`.
    public let logicalToPhysical: [Int]
    public let preludeFirstFullAttnVisit: Int
    public let coreStart: Int = 8
    public let coreStop: Int = 16

    public var logicalLayerCount: Int { logicalToPhysical.count }
    public var hiddenSize: Int { textConfig.hiddenSize }

    public init(
        checkpointDirectory: URL,
        loopDepth: Int = 2,
        quantization: QuantizationOption = .none
    ) throws {
        guard (1 ... 3).contains(loopDepth) else {
            throw ACEMusicError.invalidConfiguration("loopDepth must be 1, 2, or 3 (got \(loopDepth))")
        }
        self.loopDepth = loopDepth
        self.quantization = quantization

        let cfgURL = checkpointDirectory.appendingPathComponent("config.json")
        let cfgData = try Data(contentsOf: cfgURL)
        let lmCfg = try JSONDecoder().decode(LMCheckpointConfig.self, from: cfgData)
        self.config = lmCfg
        self.textConfig = lmCfg.textConfig

        self.backbone = Qwen35PhysicalBackbone(lmCfg.textConfig)

        let rawWeights = try Self.loadAllSafetensors(in: checkpointDirectory)
        let sanitized = Self.sanitizeWeights(rawWeights, tieWordEmbeddings: lmCfg.textConfig.tieWordEmbeddings ?? true)
        try self.backbone.update(parameters: ModuleParameters.unflattened(sanitized), verify: .all)

        if quantization != .none {
            MLXNN.quantize(model: self.backbone, groupSize: 64, bits: quantization.bits, mode: .affine)
        }
        eval(self.backbone)

        let loopDir = checkpointDirectory.appendingPathComponent("loop", isDirectory: true)
        self.loopState = try LoopInjectionState(width: lmCfg.textConfig.hiddenSize, loopDirectory: loopDir)
        self.head = RestrictedEmbeddingHead(embedTokens: self.backbone.embedTokens)

        var schedule: [Int] = Array(0 ..< 8)
        for _ in 0 ..< loopDepth {
            schedule.append(contentsOf: 8 ..< 16)
        }
        schedule.append(contentsOf: 16 ..< 24)
        self.logicalToPhysical = schedule

        let physLayers = self.backbone.layers
        guard let tap = (0 ..< 8).first(where: { !physLayers[$0].isLinear }) else {
            throw ACEMusicError.invalidConfiguration("No full-attention layer found in prelude 0..<8")
        }
        self.preludeFirstFullAttnVisit = tap

        MemoryHygiene.clearCache()
    }

    public func makeCaches() -> [KVCache] {
        logicalToPhysical.map { physIdx in
            backbone.layers[physIdx].isLinear ? MambaCache() : KVCacheSimple()
        }
    }

    /// Runs a forward pass over `tokens` `[B, S]`, optionally returning concatenated post-layer taps and linear captures.
    public func forward(
        _ tokens: MLXArray,
        caches: [KVCache]? = nil,
        tapLayerIds: [Int]? = nil,
        deferLinearCommit: Bool = false,
        materializeFullWhenRestricted: Bool = false
    ) -> (logits: MLXArray, fusedTaps: MLXArray?, linearCaptures: [(visitIndex: Int, capture: GDNSpeculativeCapture)]) {
        if let caches {
            precondition(caches.count == logicalLayerCount, "Expected \(logicalLayerCount) independent caches, got \(caches.count)")
        }

        var hidden = backbone.embedTokens(tokens)

        let faMask = createAttentionMask(
            h: hidden,
            cache: caches?[preludeFirstFullAttnVisit],
            windowSize: nil
        )

        let firstLinearVisit = logicalToPhysical.firstIndex(where: { backbone.layers[$0].isLinear })
        let ssmMask: MLXArray? = firstLinearVisit.flatMap { idx in
            createSSMMask(h: hidden, cache: caches?[idx] as? MambaCache)
        }

        var loopStart = 0
        var loopWrite: MLXArray?
        let tapLookup: [Int: Int] = {
            guard let tapLayerIds else { return [:] }
            var map: [Int: Int] = [:]
            for (slot, layerId) in tapLayerIds.enumerated() {
                map[layerId] = slot
            }
            return map
        }()
        var capturedTaps = tapLayerIds.map { [MLXArray?](repeating: nil, count: $0.count) }
        var linearCaptures: [(visitIndex: Int, capture: GDNSpeculativeCapture)] = []

        let coreStopLogical = coreStart + 8 * loopDepth
        for (visitIdx, physIdx) in logicalToPhysical.enumerated() {
            if visitIdx == preludeFirstFullAttnVisit {
                loopStart = caches?[visitIdx].offset ?? 0
            }
            if visitIdx >= coreStart && visitIdx < coreStopLogical && (visitIdx - coreStart) % 8 == 0 {
                let isFirst = (visitIdx == coreStart)
                hidden = loopState.applyBoundary(hidden: hidden, start: loopStart, isFirstVisit: isFirst, write: &loopWrite)
            }

            let layer = backbone.layers[physIdx]
            let cache = caches?[visitIdx]
            let res = layer(
                hidden,
                attentionMask: layer.isLinear ? .none : faMask,
                ssmMask: layer.isLinear ? ssmMask : nil,
                cache: cache,
                deferLinearCommit: deferLinearCommit
            )
            hidden = res.hidden
            if let cap = res.capture {
                linearCaptures.append((visitIdx, cap))
            }
            if let slot = tapLookup[visitIdx] {
                capturedTaps?[slot] = hidden
            }
        }

        let finalHidden = backbone.norm(hidden)
        let logits = head.project(finalHidden, materializeFullWhenRestricted: materializeFullWhenRestricted)

        let fusedTaps: MLXArray?
        if let taps = capturedTaps {
            let resolved = taps.compactMap { $0 }
            fusedTaps = resolved.count == taps.count ? concatenated(resolved, axis: -1) : nil
        } else {
            fusedTaps = nil
        }

        return (logits, fusedTaps, linearCaptures)
    }

    /// Commits `keep` accepted tokens across all `8 + 8*loopDepth + 8` caches after a speculative verify pass.
    public func commitSpeculativeCaches(
        caches: [KVCache],
        verifiedWidth: Int,
        acceptedKeep: Int,
        linearCaptures: [(visitIndex: Int, capture: GDNSpeculativeCapture)]
    ) {
        let trimCount = verifiedWidth - acceptedKeep
        for (visitIdx, physIdx) in logicalToPhysical.enumerated() {
            if !backbone.layers[physIdx].isLinear, trimCount > 0 {
                caches[visitIdx].trim(trimCount)
            }
        }
        for (visitIdx, cap) in linearCaptures {
            if let mambaCache = caches[visitIdx] as? MambaCache {
                Qwen35GatedDeltaNet.commitSpeculative(capture: cap, keep: acceptedKeep, into: mambaCache)
            }
        }
    }

    public static func loadAllSafetensors(in directory: URL) throws -> [String: MLXArray] {
        let fm = FileManager.default
        let items = try fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
        let files = items.filter { $0.pathExtension == "safetensors" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
        guard !files.isEmpty else {
            throw ACEMusicError.missingModelDirectory("No .safetensors files in \(directory.path)")
        }
        var combined: [String: MLXArray] = [:]
        for file in files {
            let loaded = try MLX.loadArrays(url: file)
            for (k, v) in loaded {
                combined[k] = v
            }
        }
        return combined
    }

    public static func sanitizeWeights(_ raw: [String: MLXArray], tieWordEmbeddings: Bool) -> [String: MLXArray] {
        let hasUnsanitizedConv1d = raw.contains { key, val in
            key.contains("conv1d.weight") && val.dim(-1) != 1
        }
        let normSuffixes = [
            ".input_layernorm.weight",
            ".post_attention_layernorm.weight",
            "norm.weight",
            ".q_norm.weight",
            ".k_norm.weight",
        ]

        var out: [String: MLXArray] = [:]
        for (rawKey, rawVal) in raw {
            if rawKey.contains("vision_tower") || rawKey.contains("visual") || rawKey.hasPrefix("mtp.") {
                continue
            }
            var key = rawKey
            if key.hasPrefix("model.language_model.") {
                key = String(key.dropFirst("model.language_model.".count))
            } else if key.hasPrefix("language_model.model.") {
                key = String(key.dropFirst("language_model.model.".count))
            } else if key.hasPrefix("language_model.") {
                key = String(key.dropFirst("language_model.".count))
            } else if key.hasPrefix("model.") {
                key = String(key.dropFirst("model.".count))
            }

            if tieWordEmbeddings && key == "lm_head.weight" {
                continue
            }

            if key.contains("conv1d.weight") && rawVal.dim(-1) != 1 {
                out[key] = rawVal.movedAxis(source: 2, destination: 1)
            } else if hasUnsanitizedConv1d
                        && normSuffixes.contains(where: { key == $0 || key.hasSuffix($0) })
                        && !key.contains("linear_attn.norm.")
                        && rawVal.ndim == 1
            {
                out[key] = rawVal + MLXArray(1, dtype: rawVal.dtype)
            } else {
                out[key] = rawVal
            }
        }
        return out
    }
}
