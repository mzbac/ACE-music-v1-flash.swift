import Foundation
import MLX
import MLXLMCommon
import MLXNN

import ACEMusicCore

/// Qwen3.5 RMSNorm supporting either pre-shifted weights (`lm/`) or exact float32 `(1 + weight)` (`dit/`).
public final class Qwen35RMSNorm: Module, UnaryLayer {
    @ParameterInfo(key: "weight") public var weight: MLXArray
    public let eps: Float
    public let float32OffsetMode: Bool

    public init(dimensions: Int, eps: Float = 1e-6, float32OffsetMode: Bool = false) {
        self.eps = eps
        self.float32OffsetMode = float32OffsetMode
        self._weight.wrappedValue = float32OffsetMode ? MLXArray.zeros([dimensions]) : MLXArray.ones([dimensions])
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        if float32OffsetMode {
            let shifted = MLXArray(Float(1.0)) + weight.asType(.float32)
            return MLXFast.rmsNorm(x.asType(.float32), weight: shifted, eps: eps).asType(x.dtype)
        }
        return MLXFast.rmsNorm(x, weight: weight, eps: eps)
    }
}

/// Gated RMSNorm used at the output of Qwen3.5 GatedDeltaNet.
public final class Qwen35RMSNormGated: Module {
    @ParameterInfo(key: "weight") public var weight: MLXArray
    public let eps: Float
    public let ditExactMode: Bool

    public init(dimensions: Int, eps: Float = 1e-6, ditExactMode: Bool = false) {
        self.eps = eps
        self.ditExactMode = ditExactMode
        self._weight.wrappedValue = MLXArray.ones([dimensions])
        super.init()
    }

    public func callAsFunction(_ hiddenStates: MLXArray, gate: MLXArray, inputDType: DType? = nil) -> MLXArray {
        let outDType = inputDType ?? hiddenStates.dtype
        if ditExactMode {
            let outF32 = hiddenStates.asType(outDType).asType(.float32)
            let normalized = MLXFast.rmsNorm(outF32, weight: MLXArray.mlxNone, eps: eps).asType(outDType) * weight
            let gated = silu(gate.asType(.float32))
            return (normalized * gated).asType(outDType)
        }
        let normed = MLXFast.rmsNorm(hiddenStates, weight: weight, eps: eps)
        return (silu(gate.asType(.float32)) * normed.asType(.float32)).asType(outDType)
    }
}

private let compiledComputeG: @Sendable (MLXArray, MLXArray, MLXArray) -> MLXArray = compile(shapeless: true) {
    aLog, a, dtBias in
    exp(-exp(aLog.asType(.float32)) * softplus(a + dtBias))
}

private enum ExactGatedDeltaKernels {
    private static func makeKernel(hasMask: Bool) -> MLXFast.MLXFastKernel {
        let maskSource = hasMask ? "mask[b_idx * T + t]" : "true"
        let inputs = hasMask
            ? ["q", "k", "v", "g", "beta", "state_in", "T", "mask"]
            : ["q", "k", "v", "g", "beta", "state_in", "T"]
        let suffix = hasMask ? "_mask" : ""
        return MLXFast.metalKernel(
            name: "acemusic_gated_delta_step\(suffix)",
            inputNames: inputs,
            outputNames: ["y", "state_out"],
            source: """
                auto n = thread_position_in_grid.z;
                auto b_idx = n / Hv;
                auto hv_idx = n % Hv;
                auto hk_idx = hv_idx / (Hv / Hk);
                constexpr int n_per_t = Dk / 32;

                auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
                auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;
                auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
                y += b_idx * T * Hv * Dv + hv_idx * Dv;

                auto dk_idx = thread_position_in_threadgroup.x;
                auto dv_idx = thread_position_in_grid.y;

                auto i_state = state_in + (n * Dv + dv_idx) * Dk;
                auto o_state = state_out + (n * Dv + dv_idx) * Dk;

                float state[n_per_t];
                for (int i = 0; i < n_per_t; ++i) {
                  auto s_idx = n_per_t * dk_idx + i;
                  state[i] = static_cast<float>(i_state[s_idx]);
                }

                auto g_ = g + b_idx * T * Hv;
                auto beta_ = beta + b_idx * T * Hv;

                for (int t = 0; t < T; ++t) {
                  if (\(maskSource)) {
                    float kv_mem = 0.0f;
                    for (int i = 0; i < n_per_t; ++i) {
                      auto s_idx = n_per_t * dk_idx + i;
                      state[i] = state[i] * g_[hv_idx];
                      kv_mem += state[i] * k_[s_idx];
                    }
                    kv_mem = simd_sum(kv_mem);

                    auto delta = (v_[dv_idx] - kv_mem) * beta_[hv_idx];

                    float out = 0.0f;
                    for (int i = 0; i < n_per_t; ++i) {
                      auto s_idx = n_per_t * dk_idx + i;
                      state[i] = state[i] + k_[s_idx] * delta;
                      out += state[i] * q_[s_idx];
                    }
                    out = simd_sum(out);
                    if (thread_index_in_simdgroup == 0) {
                      y[dv_idx] = static_cast<InT>(out);
                    }
                  } else {
                    y[dv_idx] = static_cast<InT>(0);
                  }
                  q_ += Hk * Dk;
                  k_ += Hk * Dk;
                  v_ += Hv * Dv;
                  y += Hv * Dv;
                  g_ += Hv;
                  beta_ += Hv;
                }
                for (int i = 0; i < n_per_t; ++i) {
                  auto s_idx = n_per_t * dk_idx + i;
                  o_state[s_idx] = static_cast<StT>(state[i]);
                }
            """
        )
    }

    static let unmasked = makeKernel(hasMask: false)
    static let masked = makeKernel(hasMask: true)
}

private func exactGatedDeltaUpdate(
    q: MLXArray,
    k: MLXArray,
    v: MLXArray,
    a: MLXArray,
    b: MLXArray,
    aLog: MLXArray,
    dtBias: MLXArray,
    state: MLXArray? = nil,
    mask: MLXArray? = nil,
    ditExactMode: Bool
) -> (MLXArray, MLXArray) {
    let B = k.dim(0)
    let T = k.dim(1)
    let Hk = k.dim(2)
    let Dk = k.dim(3)
    let Hv = v.dim(2)
    let Dv = v.dim(3)

    let beta: MLXArray
    let g: MLXArray
    if ditExactMode {
        beta = sigmoid(b).asType(.float32)
        g = exp(-exp(aLog.asType(.float32)) * softplus(a.asType(.float32) + dtBias))
    } else {
        beta = sigmoid(b)
        g = compiledComputeG(aLog, a, dtBias)
    }

    var recState = state ?? MLXArray.zeros([B, Hv, Dv, Dk], dtype: .float32)
    if recState.dtype != .float32 {
        recState = recState.asType(.float32)
    }

    guard Dk >= 32 && Dk % 32 == 0 else {
        return gatedDeltaUpdate(
            q: q, k: k, v: v, a: a, b: b, aLog: aLog, dtBias: dtBias,
            state: recState, mask: mask, useKernel: false
        )
    }

    let kernel = mask != nil ? ExactGatedDeltaKernels.masked : ExactGatedDeltaKernels.unmasked
    var inputs: [MLXArray] = [q, k, v, g, beta, recState, MLXArray(Int32(T))]
    if let mask {
        inputs.append(mask)
    }
    let outputs = kernel(
        inputs,
        template: [
            ("InT", q.dtype),
            ("StT", recState.dtype),
            ("Dk", Dk),
            ("Dv", Dv),
            ("Hk", Hk),
            ("Hv", Hv),
        ],
        grid: (32, Dv, B * Hv),
        threadGroup: (32, 4, 1),
        outputShapes: [[B, T, Hv, Dv], recState.shape],
        outputDTypes: [q.dtype, recState.dtype]
    )
    return (outputs[0], outputs[1])
}

private let compiledSwiGLU: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(shapeless: true) { gate, x in
    silu(gate) * x
}

public final class Qwen35MLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") public var gateProj: Linear
    @ModuleInfo(key: "down_proj") public var downProj: Linear
    @ModuleInfo(key: "up_proj") public var upProj: Linear

    public init(dimensions: Int, hiddenDimensions: Int) {
        self._gateProj.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        self._downProj.wrappedValue = Linear(hiddenDimensions, dimensions, bias: false)
        self._upProj.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(compiledSwiGLU(gateProj(x), upProj(x)))
    }
}

/// Captured GatedDeltaNet tensors for exact speculative prefix rollback.
public struct GDNSpeculativeCapture {
    public let qNormed: MLXArray
    public let kNormed: MLXArray
    public let v: MLXArray
    public let a: MLXArray
    public let b: MLXArray
    public let aLog: MLXArray
    public let dtBias: MLXArray
    public let recStateBefore: MLXArray?
    public let convWindow: MLXArray // [B, convKernelSize - 1 + S, convDim]
    public let convKernelSize: Int
}

/// Qwen3.5 Gated DeltaNet linear attention layer, shared by Looped LM and DiT towers.
public final class Qwen35GatedDeltaNet: Module {
    public let hiddenSize: Int
    public let numVHeads: Int
    public let numKHeads: Int
    public let headKDim: Int
    public let headVDim: Int
    public let keyDim: Int
    public let valueDim: Int
    public let convKernelSize: Int
    public let convDim: Int
    public let ditExactMode: Bool

    @ModuleInfo(key: "conv1d") public var conv1d: Conv1d
    @ModuleInfo(key: "in_proj_qkv") public var inProjQKV: Linear
    @ModuleInfo(key: "in_proj_z") public var inProjZ: Linear
    @ModuleInfo(key: "in_proj_b") public var inProjB: Linear
    @ModuleInfo(key: "in_proj_a") public var inProjA: Linear

    @ParameterInfo(key: "dt_bias") public var dtBias: MLXArray
    @ParameterInfo(key: "A_log") public var aLog: MLXArray

    @ModuleInfo(key: "norm") public var norm: Qwen35RMSNormGated
    @ModuleInfo(key: "out_proj") public var outProj: Linear

    public init(_ args: Qwen35TextConfig, ditExactMode: Bool = false) {
        self.hiddenSize = args.hiddenSize
        self.numVHeads = args.linearNumValueHeads
        self.numKHeads = args.linearNumKeyHeads
        self.headKDim = args.linearKeyHeadDim
        self.headVDim = args.linearValueHeadDim
        self.keyDim = headKDim * numKHeads
        self.valueDim = headVDim * numVHeads
        self.convKernelSize = args.linearConvKernelDim
        self.convDim = keyDim * 2 + valueDim
        self.ditExactMode = ditExactMode

        precondition(numVHeads % numKHeads == 0, "num_v_heads must be divisible by num_k_heads")

        self._conv1d.wrappedValue = Conv1d(
            inputChannels: convDim,
            outputChannels: convDim,
            kernelSize: convKernelSize,
            stride: 1,
            padding: 0,
            dilation: 1,
            groups: convDim,
            bias: false
        )
        self._inProjQKV.wrappedValue = Linear(hiddenSize, convDim, bias: false)
        self._inProjZ.wrappedValue = Linear(hiddenSize, valueDim, bias: false)
        self._inProjB.wrappedValue = Linear(hiddenSize, numVHeads, bias: false)
        self._inProjA.wrappedValue = Linear(hiddenSize, numVHeads, bias: false)
        self._dtBias.wrappedValue = MLXArray.ones([numVHeads])
        self._aLog.wrappedValue = MLXArray.zeros([numVHeads])
        self._norm.wrappedValue = Qwen35RMSNormGated(dimensions: headVDim, eps: args.rmsNormEps, ditExactMode: ditExactMode)
        self._outProj.wrappedValue = Linear(valueDim, hiddenSize, bias: false)

        super.init()
    }

    public func callAsFunction(
        _ inputs: MLXArray,
        mask: MLXArray? = nil,
        cache: MambaCache? = nil,
        deferCommit: Bool = false
    ) -> (output: MLXArray, refinerQuery: MLXArray, capture: GDNSpeculativeCapture?) {
        let B = inputs.dim(0)
        let S = inputs.dim(1)

        var qkv = inProjQKV(inputs)
        let z = inProjZ(inputs).reshaped(B, S, numVHeads, headVDim)
        let b = inProjB(inputs)
        let a = inProjA(inputs)

        if let mask {
            qkv = MLX.where(mask[.ellipsis, .newAxis], qkv, 0)
        }

        let convState = cache?[0] ?? MLXArray.zeros([B, convKernelSize - 1, convDim], dtype: qkv.dtype)
        let convInput = concatenated([convState, qkv], axis: 1)
        let nKeep = convKernelSize - 1
        let newConvState: MLXArray
        if let lengths = cache?.currentLengths {
            let ends = clip(lengths, min: 0, max: S)
            let positions = (ends[0..., .newAxis] + MLXArray(0 ..< nKeep))[.ellipsis, .newAxis]
            newConvState = takeAlong(convInput, positions, axis: 1)
        } else {
            newConvState = contiguous(convInput[0..., (-nKeep)..., 0...])
        }

        let convOut = silu(conv1d(convInput))
        let convSplit = MLX.split(convOut, indices: [keyDim, 2 * keyDim], axis: -1)
        let qRaw = convSplit[0].reshaped(B, S, numKHeads, headKDim)
        let kRaw = convSplit[1].reshaped(B, S, numKHeads, headKDim)
        let v = convSplit[2].reshaped(B, S, numVHeads, headVDim)

        let refinerQuery = qRaw

        let dtype = qRaw.dtype
        let invScale = pow(Float(headKDim), -0.5)
        let qkEps = 1e-6 / Float(headKDim)
        let qNormed = MLXArray(pow(invScale, 2)).asType(dtype) * MLXFast.rmsNorm(qRaw, weight: MLXArray.mlxNone, eps: qkEps)
        let kNormed = MLXArray(invScale).asType(dtype) * MLXFast.rmsNorm(kRaw, weight: MLXArray.mlxNone, eps: qkEps)

        let qIn: MLXArray
        let kIn: MLXArray
        let vIn: MLXArray
        if ditExactMode {
            qIn = qNormed.asType(.float32)
            kIn = kNormed.asType(.float32)
            vIn = v.asType(.float32)
        } else {
            qIn = qNormed
            kIn = kNormed
            vIn = v
        }

        let recStateBefore = cache?[1]
        let (out, newRecState) = exactGatedDeltaUpdate(
            q: qIn,
            k: kIn,
            v: vIn,
            a: a,
            b: b,
            aLog: aLog,
            dtBias: dtBias,
            state: recStateBefore,
            mask: mask,
            ditExactMode: ditExactMode
        )

        let capture: GDNSpeculativeCapture?
        if deferCommit {
            capture = GDNSpeculativeCapture(
                qNormed: qNormed,
                kNormed: kNormed,
                v: v,
                a: a,
                b: b,
                aLog: aLog,
                dtBias: dtBias,
                recStateBefore: recStateBefore,
                convWindow: convInput,
                convKernelSize: convKernelSize
            )
        } else {
            capture = nil
            if let cache {
                cache[0] = newConvState
                cache[1] = newRecState
                cache.advance(S)
            }
        }

        let gated = norm(out, gate: z, inputDType: inputs.dtype)
        return (outProj(gated.reshaped(B, S, -1)), refinerQuery, capture)
    }

    /// Commits exactly `keep` accepted tokens out of a speculative verification step into `cache`.
    public static func commitSpeculative(capture: GDNSpeculativeCapture, keep: Int, into cache: MambaCache) {
        let (_, newRecState) = exactGatedDeltaUpdate(
            q: capture.qNormed[0..., 0 ..< keep, 0..., 0...],
            k: capture.kNormed[0..., 0 ..< keep, 0..., 0...],
            v: capture.v[0..., 0 ..< keep, 0..., 0...],
            a: capture.a[0..., 0 ..< keep, 0...],
            b: capture.b[0..., 0 ..< keep, 0...],
            aLog: capture.aLog,
            dtBias: capture.dtBias,
            state: capture.recStateBefore,
            mask: nil,
            ditExactMode: false
        )
        let nKeep = capture.convKernelSize - 1
        let newConvState = contiguous(capture.convWindow[0..., keep ..< (keep + nKeep), 0...])
        cache[0] = newConvState
        cache[1] = newRecState
        cache.advance(keep)
    }
}

/// Qwen3.5 full-attention layer with gated `q_proj`, `q_norm`, `k_norm`, and partial RoPE.
public final class Qwen35Attention: Module {
    public let attentionHeads: Int
    public let kvHeads: Int
    public let headDim: Int
    public let scale: Float

    @ModuleInfo(key: "q_proj") public var qProj: Linear
    @ModuleInfo(key: "k_proj") public var kProj: Linear
    @ModuleInfo(key: "v_proj") public var vProj: Linear
    @ModuleInfo(key: "o_proj") public var oProj: Linear

    @ModuleInfo(key: "q_norm") public var qNorm: Qwen35RMSNorm
    @ModuleInfo(key: "k_norm") public var kNorm: Qwen35RMSNorm

    public let rope: RoPE

    public init(_ args: Qwen35TextConfig, float32OffsetNorm: Bool = false) {
        let headDim = args.resolvedHeadDim
        self.attentionHeads = args.numAttentionHeads
        self.kvHeads = args.numKeyValueHeads
        self.headDim = headDim
        self.scale = pow(Float(headDim), -0.5)

        let bias = args.attentionBias ?? false
        self._qProj.wrappedValue = Linear(args.hiddenSize, attentionHeads * headDim * 2, bias: bias)
        self._kProj.wrappedValue = Linear(args.hiddenSize, kvHeads * headDim, bias: bias)
        self._vProj.wrappedValue = Linear(args.hiddenSize, kvHeads * headDim, bias: bias)
        self._oProj.wrappedValue = Linear(attentionHeads * headDim, args.hiddenSize, bias: bias)

        self._qNorm.wrappedValue = Qwen35RMSNorm(dimensions: headDim, eps: args.rmsNormEps, float32OffsetMode: float32OffsetNorm)
        self._kNorm.wrappedValue = Qwen35RMSNorm(dimensions: headDim, eps: args.rmsNormEps, float32OffsetMode: float32OffsetNorm)

        let ropeDims = max(1, Int(Float(headDim) * args.resolvedPartialRotaryFactor))
        self.rope = RoPE(dimensions: ropeDims, traditional: false, base: args.resolvedRopeTheta)

        super.init()
    }

    public func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache? = nil
    ) -> (output: MLXArray, rotatedQuery: MLXArray) {
        let B = x.dim(0)
        let L = x.dim(1)

        let qProjOut = qProj(x)
        let qSplit = qProjOut.reshaped(B, L, attentionHeads, -1).split(parts: 2, axis: -1)
        let gate = qSplit[1].reshaped(B, L, -1)

        let offset = cache?.offset ?? 0
        let queries = rope(qNorm(qSplit[0]).transposed(0, 2, 1, 3), offset: offset)
        let keys = rope(kNorm(kProj(x).reshaped(B, L, kvHeads, -1)).transposed(0, 2, 1, 3), offset: offset)
        let values = vProj(x).reshaped(B, L, kvHeads, -1).transposed(0, 2, 1, 3)

        let attnOut = attentionWithCacheUpdate(
            queries: queries,
            keys: keys,
            values: values,
            cache: cache,
            scale: scale,
            mask: mask
        )

        let merged = attnOut.transposed(0, 2, 1, 3).reshaped(B, L, -1)
        let out = oProj(merged * sigmoid(gate))
        return (out, queries.transposed(0, 2, 1, 3))
    }
}

/// One physical Qwen3.5 hybrid decoder block (either `linear_attention` or `full_attention`).
public final class Qwen35DecoderBlock: Module {
    public let isLinear: Bool

    @ModuleInfo(key: "self_attn") public var selfAttn: Qwen35Attention?
    @ModuleInfo(key: "linear_attn") public var linearAttn: Qwen35GatedDeltaNet?

    @ModuleInfo(key: "input_layernorm") public var inputLayerNorm: Qwen35RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") public var postAttentionLayerNorm: Qwen35RMSNorm
    @ModuleInfo(key: "mlp") public var mlp: Qwen35MLP

    public init(_ args: Qwen35TextConfig, layerIdx: Int, ditExactMode: Bool = false) {
        let layerType = args.resolvedLayerTypes[layerIdx]
        self.isLinear = (layerType == "linear_attention")

        if isLinear {
            self._linearAttn.wrappedValue = Qwen35GatedDeltaNet(args, ditExactMode: ditExactMode)
        } else {
            self._selfAttn.wrappedValue = Qwen35Attention(args, float32OffsetNorm: ditExactMode)
        }

        self._inputLayerNorm.wrappedValue = Qwen35RMSNorm(
            dimensions: args.hiddenSize,
            eps: args.rmsNormEps,
            float32OffsetMode: ditExactMode
        )
        self._postAttentionLayerNorm.wrappedValue = Qwen35RMSNorm(
            dimensions: args.hiddenSize,
            eps: args.rmsNormEps,
            float32OffsetMode: ditExactMode
        )
        self._mlp.wrappedValue = Qwen35MLP(dimensions: args.hiddenSize, hiddenDimensions: args.intermediateSize)

        super.init()
    }

    public func callAsFunction(
        _ x: MLXArray,
        attentionMask: MLXFast.ScaledDotProductAttentionMaskMode = .none,
        ssmMask: MLXArray? = nil,
        cache: KVCache? = nil,
        deferLinearCommit: Bool = false
    ) -> (hidden: MLXArray, capture: GDNSpeculativeCapture?) {
        let normed = inputLayerNorm(x)
        let r: MLXArray
        let capture: GDNSpeculativeCapture?
        if isLinear {
            let res = linearAttn!(normed, mask: ssmMask, cache: cache as? MambaCache, deferCommit: deferLinearCommit)
            r = res.output
            capture = res.capture
        } else {
            let res = selfAttn!(normed, mask: attentionMask, cache: cache)
            r = res.output
            capture = nil
        }
        let h = x + r
        let out = h + mlp(postAttentionLayerNorm(h))
        return (out, capture)
    }
}
