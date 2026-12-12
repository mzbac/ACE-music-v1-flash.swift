import Foundation
import MLX
import MLXNN

import ACEMusicCore

/// Preallocated context K/V cache for one DSpark attention layer (`mlx_dspark/model.py::CtxCache`).
public final class DSparkContextCache {
    private static let step = 4096
    private static let blockRoom = 64

    private var kBuf: MLXArray?
    private var vBuf: MLXArray?
    public private(set) var length: Int = 0

    public init() {}

    private func reserve(_ need: Int, k: MLXArray, v: MLXArray) {
        if let kBuf, need <= kBuf.dim(2) {
            return
        }
        let blocks = (need + Self.blockRoom + Self.step - 1) / Self.step
        let size = max(Self.step, blocks * Self.step)
        let B = k.dim(0)
        let H = k.dim(1)
        let Dk = k.dim(3)
        let Dv = v.dim(3)
        let nk = MLXArray.zeros([B, H, size, Dk], dtype: k.dtype)
        let nv = MLXArray.zeros([B, H, size, Dv], dtype: v.dtype)
        if length > 0, let kBuf, let vBuf {
            nk[0..., 0..., 0 ..< length, 0...] = kBuf[0..., 0..., 0 ..< length, 0...]
            nv[0..., 0..., 0 ..< length, 0...] = vBuf[0..., 0..., 0 ..< length, 0...]
        }
        self.kBuf = nk
        self.vBuf = nv
    }

    public func append(k: MLXArray, v: MLXArray) {
        let s = k.dim(2)
        reserve(length + s, k: k, v: v)
        kBuf![0..., 0..., length ..< (length + s), 0...] = k
        vBuf![0..., 0..., length ..< (length + s), 0...] = v
        length += s
    }

    public func withBlock(kBlk: MLXArray, vBlk: MLXArray) -> (MLXArray, MLXArray) {
        let q = kBlk.dim(2)
        reserve(length + q, k: kBlk, v: vBlk)
        kBuf![0..., 0..., length ..< (length + q), 0...] = kBlk
        vBuf![0..., 0..., length ..< (length + q), 0...] = vBlk
        let end = length + q
        return (kBuf![0..., 0..., 0 ..< end, 0...], vBuf![0..., 0..., 0 ..< end, 0...])
    }

    public func trim(to newLength: Int) {
        length = max(0, min(length, newLength))
    }
}

public final class DSparkAttention: Module {
    public let numHeads: Int
    public let numKVHeads: Int
    public let headDim: Int
    public let scale: Float
    public let rope: RoPE

    @ModuleInfo(key: "q_proj") public var qProj: Linear
    @ModuleInfo(key: "k_proj") public var kProj: Linear
    @ModuleInfo(key: "v_proj") public var vProj: Linear
    @ModuleInfo(key: "o_proj") public var oProj: Linear
    @ModuleInfo(key: "q_norm") public var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") public var kNorm: RMSNorm

    public init(_ config: DSparkConfig) {
        self.numHeads = config.numAttentionHeads
        self.numKVHeads = config.numKeyValueHeads
        self.headDim = config.resolvedHeadDim
        self.scale = pow(Float(headDim), -0.5)
        let bias = config.attentionBias ?? false
        let h = config.hiddenSize

        self._qProj.wrappedValue = Linear(h, numHeads * headDim, bias: bias)
        self._kProj.wrappedValue = Linear(h, numKVHeads * headDim, bias: bias)
        self._vProj.wrappedValue = Linear(h, numKVHeads * headDim, bias: bias)
        self._oProj.wrappedValue = Linear(numHeads * headDim, h, bias: bias)
        self._qNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: config.rmsNormEps)
        self._kNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: config.rmsNormEps)
        self.rope = RoPE(dimensions: headDim, traditional: false, base: config.resolvedRopeTheta)
        super.init()
    }

    private func projectKV(_ x: MLXArray) -> (MLXArray, MLXArray) {
        let B = x.dim(0)
        let S = x.dim(1)
        let kp = kProj(x).reshaped(B, S, numKVHeads, headDim).transposed(0, 2, 1, 3)
        let k = kNorm(kp)
        let v = vProj(x).reshaped(B, S, numKVHeads, headDim).transposed(0, 2, 1, 3)
        return (k, v)
    }

    public func updateContext(fusedNew: MLXArray, offset: Int, cache: DSparkContextCache) {
        let (k, v) = projectKV(fusedNew)
        cache.append(k: rope(k, offset: offset), v: v)
    }

    public func attend(_ hidden: MLXArray, blockOffset: Int, cache: DSparkContextCache) -> MLXArray {
        let B = hidden.dim(0)
        let qLen = hidden.dim(1)
        let q = rope(qNorm(qProj(hidden).reshaped(B, qLen, numHeads, headDim)).transposed(0, 2, 1, 3), offset: blockOffset)
        let (kBlkRaw, vBlk) = projectKV(hidden)
        let kBlk = rope(kBlkRaw, offset: blockOffset)
        let (k, v) = cache.withBlock(kBlk: kBlk, vBlk: vBlk)
        let out = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .none)
        return oProj(out.transposed(0, 2, 1, 3).reshaped(B, qLen, -1))
    }
}

public final class DSparkDecoderLayer: Module {
    @ModuleInfo(key: "self_attn") public var selfAttn: DSparkAttention
    @ModuleInfo(key: "mlp") public var mlp: Qwen35MLP
    @ModuleInfo(key: "input_layernorm") public var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") public var postAttentionLayerNorm: RMSNorm

    public init(_ config: DSparkConfig) {
        self._selfAttn.wrappedValue = DSparkAttention(config)
        self._mlp.wrappedValue = Qwen35MLP(dimensions: config.hiddenSize, hiddenDimensions: config.intermediateSize)
        self._inputLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        super.init()
    }

    public func callAsFunction(_ hidden: MLXArray, blockOffset: Int, cache: DSparkContextCache) -> MLXArray {
        let h1 = hidden + selfAttn.attend(inputLayerNorm(hidden), blockOffset: blockOffset, cache: cache)
        return h1 + mlp(postAttentionLayerNorm(h1))
    }
}

public final class VanillaMarkovHead: Module {
    @ModuleInfo(key: "markov_w1") public var markovW1: Embedding
    @ModuleInfo(key: "markov_w2") public var markovW2: Linear

    public init(vocabSize: Int, rank: Int) {
        self._markovW1.wrappedValue = Embedding(embeddingCount: vocabSize, dimensions: rank)
        self._markovW2.wrappedValue = Linear(rank, vocabSize, bias: false)
        super.init()
    }
}

public final class DSparkConfidenceHead: Module {
    @ModuleInfo(key: "proj") public var proj: Linear

    public init(inputDim: Int) {
        self._proj.wrappedValue = Linear(inputDim, 1, bias: true)
        super.init()
    }
}

public final class DSparkModelModule: Module {
    @ModuleInfo(key: "embed_tokens") public var embedTokens: Embedding
    @ModuleInfo(key: "fc") public var fc: Linear
    @ModuleInfo(key: "hidden_norm") public var hiddenNorm: RMSNorm
    @ModuleInfo(key: "layers") public var layers: [DSparkDecoderLayer]
    @ModuleInfo(key: "norm") public var norm: RMSNorm
    @ModuleInfo(key: "lm_head") public var lmHead: Linear
    @ModuleInfo(key: "markov_head") public var markovHead: VanillaMarkovHead?
    @ModuleInfo(key: "confidence_head") public var confidenceHead: DSparkConfidenceHead?

    public init(_ config: DSparkConfig, tapCount: Int) {
        self._embedTokens.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        self._fc.wrappedValue = Linear(tapCount * config.hiddenSize, config.hiddenSize, bias: false)
        self._hiddenNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._layers.wrappedValue = (0 ..< config.numHiddenLayers).map { _ in DSparkDecoderLayer(config) }
        self._norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabSize, bias: false)
        if config.markovRank > 0 {
            self._markovHead.wrappedValue = VanillaMarkovHead(vocabSize: config.vocabSize, rank: config.markovRank)
        }
        if config.enableConfidenceHead == true {
            let inDim = config.hiddenSize + ((config.confidenceHeadWithMarkov == true) ? config.markovRank : 0)
            self._confidenceHead.wrappedValue = DSparkConfidenceHead(inputDim: inDim)
        }
        super.init()
    }
}

/// Runtime wrapper around `DSparkModelModule` supporting music-stage vocabulary slicing (`sampled_round.py`).
public final class DSparkDrafter {
    public let config: DSparkConfig
    public let targetLayerIds: [Int]
    public let model: DSparkModelModule

    private var restrictedLMHead: Linear?
    private var restrictedMarkovW2: Linear?
    private var allowedTargetIds: [Int]?
    private var allowedTargetIdsArray: MLXArray?

    public var blockSize: Int { config.blockSize }
    public var maxDraft: Int { config.blockSize }
    public var maskTokenId: Int { config.maskTokenId }

    public init(directory: URL, loopDepth: Int, quantization: QuantizationOption = .none) throws {
        let cfgURL = directory.appendingPathComponent("config.json")
        let cfg = try JSONDecoder().decode(DSparkConfig.self, from: Data(contentsOf: cfgURL))
        self.config = cfg
        self.targetLayerIds = try cfg.resolvedTargetLayerIds(forDepth: loopDepth)

        self.model = DSparkModelModule(cfg, tapCount: self.targetLayerIds.count)
        let weights = try FlashLoopedLM.loadAllSafetensors(in: directory)
        try self.model.update(parameters: ModuleParameters.unflattened(weights), verify: .all)

        if quantization != .none {
            MLXNN.quantize(model: self.model, groupSize: 64, bits: quantization.bits, mode: .affine)
        }
        eval(self.model)
        MemoryHygiene.clearCache()
    }

    public func makeContextCaches() -> [DSparkContextCache] {
        (0 ..< model.layers.count).map { _ in DSparkContextCache() }
    }

    public func updateContext(targetHiddenCat: MLXArray, offset: Int, caches: [DSparkContextCache]) {
        let fused = model.hiddenNorm(model.fc(targetHiddenCat))
        for (layer, cache) in zip(model.layers, caches) {
            layer.selfAttn.updateContext(fusedNew: fused, offset: offset, cache: cache)
        }
    }

    public func setMusicRestriction(_ ids: [Int]? = nil, allowedTargetIds: [Int]? = nil, targetToIndex: [Int: Int]? = nil) {
        let resolved = allowedTargetIds ?? ids
        guard let resolved else {
            self.restrictedLMHead = nil
            self.restrictedMarkovW2 = nil
            self.allowedTargetIds = nil
            self.allowedTargetIdsArray = nil
            return
        }
        let sortedIds = resolved.sorted()
        let idx = MLXArray(sortedIds.map { Int32($0) })
        self.restrictedLMHead = Self.sliceRows(of: model.lmHead, indices: idx)
        if let mw2 = model.markovHead?.markovW2 {
            self.restrictedMarkovW2 = Self.sliceRows(of: mw2, indices: idx)
        }
        self.allowedTargetIds = sortedIds
        self.allowedTargetIdsArray = idx
    }

    private static func sliceRows(of linear: Linear, indices: MLXArray) -> Linear {
        let outRows = indices.dim(0)
        if let qLin = linear as? QuantizedLinear {
            let inDim = qLin.weight.dim(1) * 32 / qLin.bits
            let w = qLin.weight[indices]
            let s = qLin.scales[indices]
            let b = qLin.biases?[indices]
            if let b { eval(w, s, b) } else { eval(w, s) }
            let sliced = QuantizedLinear(inDim, outRows, bias: false, groupSize: qLin.groupSize, bits: qLin.bits, mode: qLin.mode)
            _ = try? sliced.update(
                parameters: ModuleParameters.unflattened(
                    b == nil ? ["weight": w, "scales": s] : ["weight": w, "scales": s, "biases": b!]
                ),
                verify: .noUnusedKeys
            )
            eval(sliced)
            return sliced
        }
        let w = linear.weight[indices]
        eval(w)
        let sliced = Linear(linear.weight.dim(1), outRows, bias: false)
        _ = try? sliced.update(parameters: ModuleParameters.unflattened(["weight": w]), verify: .noUnusedKeys)
        eval(sliced)
        return sliced
    }

    /// Drafts `count` tokens sequentially with Markov bias, windowed penalty, and top-k/top-p truncation.
    public func draftBlock(
        anchorToken: Int,
        blockOffset: Int,
        caches: [DSparkContextCache],
        count: Int,
        historyIndices: [Int32],
        sampling: StageSamplingConfig,
        isMusicStage: Bool
    ) -> (targetTokens: MLXArray, scoreIndices: MLXArray, probs: MLXArray) {
        var blockIds = [Int32](repeating: Int32(maskTokenId), count: blockSize)
        blockIds[0] = Int32(anchorToken)
        var hidden = model.embedTokens(MLXArray(blockIds)[.newAxis, 0...])

        for (layer, cache) in zip(model.layers, caches) {
            hidden = layer(hidden, blockOffset: blockOffset, cache: cache)
        }
        hidden = model.norm(hidden)[0..., 0 ..< count, 0...] // [1, count, H]

        let head = (isMusicStage ? restrictedLMHead : nil) ?? model.lmHead
        let baseLogits = head(hidden)[0] // [count, V]
        let markovW1 = model.markovHead?.markovW1
        let markovW2 = (isMusicStage ? restrictedMarkovW2 : nil) ?? model.markovHead?.markovW2

        var previous = MLXArray([Int32(anchorToken)])
        var draftedScoreIndices: [MLXArray] = []
        var draftedTargetTokens: [MLXArray] = []
        var draftedProbs: [MLXArray] = []

        for pos in 0 ..< count {
            var logits = baseLogits[pos]
            if let markovW1, let markovW2 {
                let bias = markovW2(markovW1(previous))[0]
                logits = logits + bias
            }
            if sampling.penalty != 1.0 && sampling.window > 0 {
                let soFar = draftedScoreIndices.isEmpty ? nil : concatenated(draftedScoreIndices, axis: 0)
                logits = StageSampling.penalizeRows(
                    logits: logits[.newAxis, 0...],
                    history: historyIndices,
                    draft: soFar,
                    penalty: sampling.penalty,
                    window: sampling.window,
                    first: pos
                )[0]
            }
            let q = StageSampling.truncateProbs(
                softmax(logits.asType(.float32) * (1.0 / sampling.temperature), axis: -1),
                topP: sampling.topP,
                topK: sampling.topK
            )
            let choice = StageSampling.sampleProbs(q[.newAxis, 0...]).reshaped([1]) // [1] in score space
            let targetTok: MLXArray
            if isMusicStage, let mapArr = allowedTargetIdsArray {
                targetTok = mapArr[choice]
            } else {
                targetTok = choice
            }
            draftedScoreIndices.append(choice)
            draftedTargetTokens.append(targetTok)
            draftedProbs.append(q)
            previous = targetTok
        }

        return (
            concatenated(draftedTargetTokens, axis: 0),
            concatenated(draftedScoreIndices, axis: 0),
            stacked(draftedProbs, axis: 0)
        )
    }
}
