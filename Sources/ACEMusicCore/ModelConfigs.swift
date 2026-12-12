import Foundation

/// Top-level `config.json` from `ACE-Music/ACE-Music-V1-Flash`.
public struct RootModelConfig: Codable, Sendable {
    public struct ComponentInfo: Codable, Sendable {
        public let role: String
        public let precision: String?
        public let source: String?
        public let loopDepths: [Int]?
        public let defaultLoopDepth: Int?
        public let backends: [String]?

        enum CodingKeys: String, CodingKey {
            case role
            case precision
            case source
            case loopDepths = "loop_depths"
            case defaultLoopDepth = "default_loop_depth"
            case backends
        }
    }

    public let model: String
    public let code: String?
    public let components: [String: ComponentInfo]
}

/// Qwen3.5 hybrid text backbone parameters shared by LM and DiT towers.
public struct Qwen35TextConfig: Codable, Sendable {
    public let hiddenSize: Int
    public let intermediateSize: Int
    public let numHiddenLayers: Int
    public let numAttentionHeads: Int
    public let numKeyValueHeads: Int
    public let headDim: Int?
    public let linearNumValueHeads: Int
    public let linearNumKeyHeads: Int
    public let linearKeyHeadDim: Int
    public let linearValueHeadDim: Int
    public let linearConvKernelDim: Int
    public let rmsNormEps: Float
    public let vocabSize: Int?
    public let maxPositionEmbeddings: Int?
    public let tieWordEmbeddings: Bool?
    public let attentionBias: Bool?
    public let fullAttentionInterval: Int?
    public let layerTypes: [String]?
    public let ropeTheta: Float?
    public let partialRotaryFactor: Float?
    public let ropeParameters: RopeParameters?

    public struct RopeParameters: Codable, Sendable {
        public let type: String?
        public let ropeType: String?
        public let ropeTheta: Float?
        public let partialRotaryFactor: Float?

        enum CodingKeys: String, CodingKey {
            case type
            case ropeType = "rope_type"
            case ropeTheta = "rope_theta"
            case partialRotaryFactor = "partial_rotary_factor"
        }
    }

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case linearNumValueHeads = "linear_num_value_heads"
        case linearNumKeyHeads = "linear_num_key_heads"
        case linearKeyHeadDim = "linear_key_head_dim"
        case linearValueHeadDim = "linear_value_head_dim"
        case linearConvKernelDim = "linear_conv_kernel_dim"
        case rmsNormEps = "rms_norm_eps"
        case vocabSize = "vocab_size"
        case maxPositionEmbeddings = "max_position_embeddings"
        case tieWordEmbeddings = "tie_word_embeddings"
        case attentionBias = "attention_bias"
        case fullAttentionInterval = "full_attention_interval"
        case layerTypes = "layer_types"
        case ropeTheta = "rope_theta"
        case partialRotaryFactor = "partial_rotary_factor"
        case ropeParameters = "rope_parameters"
    }

    public init(
        hiddenSize: Int,
        intermediateSize: Int,
        numHiddenLayers: Int,
        numAttentionHeads: Int,
        numKeyValueHeads: Int,
        headDim: Int? = nil,
        linearNumValueHeads: Int,
        linearNumKeyHeads: Int,
        linearKeyHeadDim: Int,
        linearValueHeadDim: Int,
        linearConvKernelDim: Int,
        rmsNormEps: Float = 1e-6,
        vocabSize: Int? = nil,
        maxPositionEmbeddings: Int? = 262_144,
        tieWordEmbeddings: Bool? = true,
        attentionBias: Bool? = false,
        fullAttentionInterval: Int? = 4,
        layerTypes: [String]? = nil,
        ropeTheta: Float? = 10_000_000,
        partialRotaryFactor: Float? = 0.25,
        ropeParameters: RopeParameters? = nil
    ) {
        self.hiddenSize = hiddenSize
        self.intermediateSize = intermediateSize
        self.numHiddenLayers = numHiddenLayers
        self.numAttentionHeads = numAttentionHeads
        self.numKeyValueHeads = numKeyValueHeads
        self.headDim = headDim
        self.linearNumValueHeads = linearNumValueHeads
        self.linearNumKeyHeads = linearNumKeyHeads
        self.linearKeyHeadDim = linearKeyHeadDim
        self.linearValueHeadDim = linearValueHeadDim
        self.linearConvKernelDim = linearConvKernelDim
        self.rmsNormEps = rmsNormEps
        self.vocabSize = vocabSize
        self.maxPositionEmbeddings = maxPositionEmbeddings
        self.tieWordEmbeddings = tieWordEmbeddings
        self.attentionBias = attentionBias
        self.fullAttentionInterval = fullAttentionInterval
        self.layerTypes = layerTypes
        self.ropeTheta = ropeTheta
        self.partialRotaryFactor = partialRotaryFactor
        self.ropeParameters = ropeParameters
    }

    public var resolvedHeadDim: Int {
        headDim ?? (hiddenSize / numAttentionHeads)
    }

    public var resolvedRopeTheta: Float {
        ropeParameters?.ropeTheta ?? ropeTheta ?? 10_000_000.0
    }

    public var resolvedPartialRotaryFactor: Float {
        ropeParameters?.partialRotaryFactor ?? partialRotaryFactor ?? 0.25
    }

    public var resolvedLayerTypes: [String] {
        if let layerTypes, layerTypes.count == numHiddenLayers {
            return layerTypes
        }
        let interval = fullAttentionInterval ?? 4
        return (0 ..< numHiddenLayers).map { i in
            (i + 1) % interval == 0 ? "full_attention" : "linear_attention"
        }
    }
}

/// Top-level `lm/config.json`.
public struct LMCheckpointConfig: Codable, Sendable {
    public let modelType: String?
    public let hiddenSize: Int?
    public let vocabSize: Int?
    public let tieWordEmbeddings: Bool?
    public let textConfig: Qwen35TextConfig

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case hiddenSize = "hidden_size"
        case vocabSize = "vocab_size"
        case tieWordEmbeddings = "tie_word_embeddings"
        case textConfig = "text_config"
    }

    public init(
        modelType: String? = "qwen3_5",
        hiddenSize: Int? = nil,
        vocabSize: Int? = nil,
        tieWordEmbeddings: Bool? = true,
        textConfig: Qwen35TextConfig
    ) {
        self.modelType = modelType
        self.hiddenSize = hiddenSize
        self.vocabSize = vocabSize
        self.tieWordEmbeddings = tieWordEmbeddings
        self.textConfig = textConfig
    }
}

/// `lm/loop/config.json`.
public struct LoopBoundaryConfig: Codable, Sendable {
    public let layout: [Int]
    public let depth: Int
    public let injection: String?
    public let orthoEps: Float?

    enum CodingKeys: String, CodingKey {
        case layout
        case depth
        case injection
        case orthoEps = "ortho_eps"
    }

    public init(layout: [Int] = [8, 8, 8], depth: Int = 2, injection: String? = "orthoinj", orthoEps: Float? = 1e-6) {
        self.layout = layout
        self.depth = depth
        self.injection = injection
        self.orthoEps = orthoEps
    }

    public var resolvedOrthoEpsilon: Float? {
        guard injection == "orthoinj", let eps = orthoEps, eps.isFinite, eps > 0 else {
            return nil
        }
        return eps
    }
}

/// `drafter/config.json` (DSpark 5-layer head).
public struct DSparkConfig: Codable, Sendable {
    public struct RopeParameters: Codable, Sendable {
        public let ropeTheta: Float?
        public let ropeType: String?

        enum CodingKeys: String, CodingKey {
            case ropeTheta = "rope_theta"
            case ropeType = "rope_type"
        }
    }

    public let modelType: String?
    public let hiddenSize: Int
    public let intermediateSize: Int
    public let numHiddenLayers: Int
    public let numAttentionHeads: Int
    public let numKeyValueHeads: Int
    public let headDim: Int?
    public let rmsNormEps: Float
    public let attentionBias: Bool?
    public let vocabSize: Int
    public let blockSize: Int
    public let maskTokenId: Int
    public let markovRank: Int
    public let markovHeadType: String?
    public let enableConfidenceHead: Bool?
    public let confidenceHeadWithMarkov: Bool?
    public let numTargetLayers: Int?
    public let targetLayerIds: [Int]
    public let targetLayerIdsByDepth: [String: [Int]]?
    public let ropeTheta: Float?
    public let ropeParameters: RopeParameters?

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case rmsNormEps = "rms_norm_eps"
        case attentionBias = "attention_bias"
        case vocabSize = "vocab_size"
        case blockSize = "block_size"
        case maskTokenId = "mask_token_id"
        case markovRank = "markov_rank"
        case markovHeadType = "markov_head_type"
        case enableConfidenceHead = "enable_confidence_head"
        case confidenceHeadWithMarkov = "confidence_head_with_markov"
        case numTargetLayers = "num_target_layers"
        case targetLayerIds = "target_layer_ids"
        case targetLayerIdsByDepth = "target_layer_ids_by_depth"
        case ropeTheta = "rope_theta"
        case ropeParameters = "rope_parameters"
    }

    public var resolvedHeadDim: Int {
        headDim ?? (hiddenSize / numAttentionHeads)
    }

    public var resolvedRopeTheta: Float {
        ropeParameters?.ropeTheta ?? ropeTheta ?? 10_000_000.0
    }

    public func resolvedTargetLayerIds(forDepth depth: Int) throws -> [Int] {
        if let byDepth = targetLayerIdsByDepth, let taps = byDepth[String(depth)] {
            let logicalLayers = 16 + 8 * depth
            guard !taps.isEmpty,
                  taps.count == targetLayerIds.count,
                  taps.allSatisfy({ $0 >= 0 && $0 < logicalLayers })
            else {
                throw ACEMusicError.invalidConfiguration("Invalid DSpark taps for depth \(depth): \(taps)")
            }
            return taps
        }
        return targetLayerIds
    }
}

/// `dit/config.json`.
public struct DiTConfig: Codable, Sendable {
    public struct SamplerDefaults: Codable, Sendable {
        public let numSteps: Int
        public let cfgScale: Float
        public let guidanceMode: String
        public let shift: Float
        public let apgMomentum: Float
        public let apgEta: Float
        public let apgNormThreshold: Float
        public let cfgIntervalStart: Float
        public let cfgIntervalEnd: Float

        enum CodingKeys: String, CodingKey {
            case numSteps = "num_steps"
            case cfgScale = "cfg_scale"
            case guidanceMode = "guidance_mode"
            case shift
            case apgMomentum = "apg_momentum"
            case apgEta = "apg_eta"
            case apgNormThreshold = "apg_norm_threshold"
            case cfgIntervalStart = "cfg_interval_start"
            case cfgIntervalEnd = "cfg_interval_end"
        }
    }

    public let patchSize: Int
    public let tower: Qwen35TextConfig
    public let textTower: Qwen35TextConfig
    public let sampler: SamplerDefaults

    enum CodingKeys: String, CodingKey {
        case patchSize = "patch_size"
        case tower
        case textTower = "text_tower"
        case sampler
    }
}

/// `decoder/config.json`.
public struct AudioDecoderConfig: Codable, Sendable {
    public let width: Int
    public let latentChannels: Int
    public let fftSize: Int
    public let hopSize: Int
    public let samplesPerLatent: Int
    public let chunkFrames: Int
    public let chunkOverlap: Int

    enum CodingKeys: String, CodingKey {
        case width
        case latentChannels = "latent_channels"
        case fftSize = "fft_size"
        case hopSize = "hop_size"
        case samplesPerLatent = "samples_per_latent"
        case chunkFrames = "chunk_frames"
        case chunkOverlap = "chunk_overlap"
    }
}

public enum QuantizationOption: String, Sendable, CaseIterable, Codable {
    case none
    case int8 = "8bit"
    case int4 = "4bit"

    public var bits: Int {
        switch self {
        case .none: 16
        case .int8: 8
        case .int4: 4
        }
    }
}

public enum ACEMusicError: LocalizedError, Sendable {
    case invalidConfiguration(String)
    case missingModelDirectory(String)
    case invalidState(String)
    case networkError(String)
    case verificationFailed(String)

    public var errorDescription: String? {
        switch self {
        case .invalidConfiguration(let msg): msg
        case .missingModelDirectory(let msg): msg
        case .invalidState(let msg): msg
        case .networkError(let msg): msg
        case .verificationFailed(let msg): msg
        }
    }
}
