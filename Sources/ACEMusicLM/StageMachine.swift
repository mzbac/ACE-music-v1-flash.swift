import Foundation
import MLX
import MLXLMCommon

import ACEMusicCore

/// Sampling utilities matching `acemusic/backend/mlx/sampled_round.py` bit-for-bit.
public enum StageSampling {
    /// Applies windowed repetition penalty in float32 across `rows` `[rows, vocab]`.
    public static func penalizeRows(
        logits: MLXArray,
        history: [Int32],
        draft: MLXArray? = nil,
        penalty: Float,
        window: Int,
        first: Int = 0
    ) -> MLXArray {
        guard penalty != 1.0, window > 0 else { return logits }
        let rows = logits.dim(0)
        let draftedCount = first + rows - 1
        var tokens: MLXArray
        if history.isEmpty {
            tokens = MLXArray([Int32]())
        } else {
            tokens = MLXArray(history)
        }
        if let draft, draftedCount > 0 {
            let slice = draft[0 ..< draftedCount].asType(.int32)
            tokens = tokens.size == 0 ? slice : concatenated([tokens, slice], axis: 0)
        }
        let count = tokens.dim(0)
        guard count > 0 else { return logits }

        let position = MLXArray(0 ..< count)[.newAxis, 0...] // [1, count]
        let end = (MLXArray(Int32(history.count + first)) + MLXArray(0 ..< rows))[0..., .newAxis] // [rows, 1]
        let visible = ((position .< end) .&& (position .>= (end - window))).asType(.float32)
        let same = (tokens[0..., .newAxis] .== tokens[.newAxis, 0...]).asType(.float32)
        let occurrences = matmul(visible, same) // [rows, count]
        let multiplier = pow(MLXArray(penalty, dtype: .float32), occurrences)
        let index = broadcast(tokens[.newAxis, 0...], to: [rows, count])

        let logitsF32 = logits.asType(.float32)
        let values = takeAlong(logitsF32, index, axis: -1)
        let scaled = MLX.where(values .< 0, values * multiplier, values / multiplier)
        return putAlong(logitsF32, index, values: scaled, axis: -1)
    }

    /// Top-k, renormalize, then top-p with lowest-token-ID tie breaking (`sampled_round.truncate`).
    public static func truncateProbs(_ probs: MLXArray, topP: Float = 1.0, topK: Int = 0) -> MLXArray {
        let size = probs.dim(-1)
        let limited = topK > 0 && topK < size
        if topP >= 1.0 && !limited {
            return probs
        }

        let top: MLXArray
        if limited {
            top = topKValues(probs, k: topK) ?? sorted(probs, axis: -1)[.ellipsis, (size - topK)...]
        } else {
            top = probs
        }

        let ordered = -sorted(-top, axis: -1)
        let inside: MLXArray
        if topP < 1.0 {
            let before = cumsum(ordered, axis: -1) - ordered
            inside = before .< (MLXArray(topP, dtype: ordered.dtype) * sum(ordered, axis: -1, keepDims: true))
        } else {
            inside = MLXArray.ones(ordered.shape, dtype: .bool)
        }

        let taken = sum(inside.asType(.float32), axis: -1, keepDims: true)
        let inf = MLXArray(Float.infinity, dtype: ordered.dtype)
        let cutoff = min(MLX.where(inside, ordered, inf), axis: -1, keepDims: true)
        let budget = taken - sum((ordered .> cutoff).asType(.float32), axis: -1, keepDims: true)
        let mass = sum(MLX.where(inside, ordered, MLXArray(Float(0), dtype: ordered.dtype)), axis: -1, keepDims: true)
        let tied = probs .== cutoff
        let rank = cumsum(tied.asType(.float32), axis: -1)
        let keep = (probs .> cutoff) .|| (tied .&& (rank .<= budget))
        let zero = MLXArray(Float(0), dtype: probs.dtype)
        return MLX.where(keep, probs, zero) / maximum(mass, MLXArray(Float(1e-12), dtype: probs.dtype))
    }

    private static func topKValues(_ p: MLXArray, k: Int) -> MLXArray? {
        let v = p.dim(-1)
        guard v > 8192 else { return nil }
        var g = 256
        while g > 1 && (((v + g - 1) / g) < 2 * k || 4 * g * k > v) {
            g /= 2
        }
        guard g >= 2 else { return nil }
        let c = (v + g - 1) / g
        var padded = p
        if c * g != v {
            var widths = Array(repeating: IntOrPair(0), count: p.ndim)
            widths[p.ndim - 1] = IntOrPair((0, c * g - v))
            padded = MLX.padded(p, widths: widths)
        }
        let groupedShape = Array(p.shape.dropLast()) + [g, c]
        let cand = argPartition(-padded.reshaped(groupedShape), kth: k - 1, axis: -1)[.ellipsis, ..<k]
        let vals = takeAlong(padded.reshaped(groupedShape), cand, axis: -1)
        let flatShape = Array(p.shape.dropLast()) + [g * k]
        let flatVals = vals.reshaped(flatShape)
        let topIdx = argPartition(-flatVals, kth: k - 1, axis: -1)[.ellipsis, ..<k]
        return takeAlong(flatVals, topIdx, axis: -1)
    }

    public static func sampleProbs(_ probs: MLXArray) -> MLXArray {
        MLXRandom.categorical(log(probs + Float(1e-20)))
    }
}

public enum GenerationStage: String, Sendable, Codable {
    case plan
    case abc
    case music
}

public struct StageRunResult: Sendable {
    public let planText: String
    public let metadata: PromptContract.CoTMetadata
    public let condition: DiTCondition
    public let abcScore: String?
    public let musicTokens: [Int]
}

public enum StageEvent: Sendable {
    case stageStart(GenerationStage)
    case delta(stage: GenerationStage, tokenIds: [Int], text: String?, musicTokens: [Int])
    case metadata(PromptContract.CoTMetadata, DiTCondition)
    case stageEnd(stage: GenerationStage, tokens: Int, seconds: Double, reason: String)
    case retryPlan(attempt: Int)
}

/// Drives the Plan -> optional ABC -> 25 Hz Music Token stage machine (`acemusic/lm/stages.py`).
public final class StageMachine {
    public let lm: FlashLoopedLM
    public let tokenizer: ACETokenizer
    public let drafter: DSparkDrafter?
    public let firstMusicId: Int
    public let lastMusicId: Int
    public let textLimitId: Int
    public let thinkEndId: Int
    public let stopIds: Set<Int>
    public let musicVocabIds: [Int]
    public let musicTokenToIndex: [Int: Int]

    public init(lm: FlashLoopedLM, tokenizer: ACETokenizer, drafter: DSparkDrafter? = nil) throws {
        self.lm = lm
        self.tokenizer = tokenizer
        self.drafter = drafter
        let range = try PromptContract.validateMusicTokenizer(tokenizer)
        self.firstMusicId = range.first
        self.lastMusicId = range.last
        guard let eot = tokenizer.convertTokenToId("<|endoftext|>") else {
            throw ACEMusicError.invalidConfiguration("Tokenizer missing <|endoftext|>")
        }
        self.textLimitId = eot
        guard let thinkId = tokenizer.convertTokenToId("</think>") else {
            throw ACEMusicError.invalidConfiguration("Tokenizer missing </think>")
        }
        self.thinkEndId = thinkId
        self.stopIds = PromptContract.stopTokenIds(tokenizer)
        let (sortedMusicVocab, map) = Self.buildMusicVocabulary(
            firstMusicId: range.first,
            lastMusicId: range.last,
            stopIds: self.stopIds
        )
        self.musicVocabIds = sortedMusicVocab
        self.musicTokenToIndex = map
    }

    /// Builds the sorted restricted music-stage vocabulary (`musicTokens + stopIds`) and reverse map.
    public static func buildMusicVocabulary(
        firstMusicId: Int,
        lastMusicId: Int,
        stopIds: Set<Int>
    ) -> (vocabIds: [Int], tokenToIndex: [Int: Int]) {
        let sortedMusicVocab = (Array(firstMusicId ... lastMusicId) + Array(stopIds)).sorted()
        var map: [Int: Int] = [:]
        map.reserveCapacity(sortedMusicVocab.count)
        for (idx, tokId) in sortedMusicVocab.enumerated() {
            map[tokId] = idx
        }
        return (sortedMusicVocab, map)
    }

    public func run(
        caption: String,
        lyrics: String = "",
        useABC: Bool = true,
        givenScore: String? = nil,
        requestedDuration: Double? = nil,
        bpm: Double? = nil,
        keyscale: String? = nil,
        timesignature: String? = nil,
        seed: Int = 42,
        samplingPlan: StageSamplingConfig = .planDefault,
        samplingABC: StageSamplingConfig = .abcDefault,
        samplingMusic: StageSamplingConfig = .musicDefault,
        draftTextTokens: Int? = nil,
        draftMusicTokens: Int? = nil,
        onEvent: (@Sendable (StageEvent) -> Void)? = nil,
        onMusicTokens: (@Sendable ([Int]) -> Void)? = nil
    ) throws -> StageRunResult {
        let userBase = try PromptContract.prepareUserPrompt(caption: caption, lyrics: lyrics)
        let effectiveABC = useABC || (givenScore != nil && !givenScore!.isEmpty)
        let chatPrompt = PromptContract.buildChatPrompt(
            userPrompt: userBase + "\n\n# Reference\nnone\nuse_abc: \(effectiveABC ? "true" : "false")"
        )
        let maxDuration = PromptContract.maxDurationSeconds
        let musicLimit = try PromptContract.codeGenerationBudget(durationSeconds: requestedDuration ?? maxDuration)

        var given: [String: String] = [:]
        if let bpm { given["bpm"] = PromptContract.formatNumber(bpm) }
        if let keyscale { given["keyscale"] = keyscale }
        if let timesignature { given["timesignature"] = timesignature }
        if let requestedDuration { given["duration"] = PromptContract.formatNumber(min(requestedDuration, maxDuration)) }

        var stage: GenerationStage = .plan
        var prefixIds = tokenizer.encode(text: chatPrompt, addSpecialTokens: false)
        var stageIds: [Int] = []
        var attempt = 0
        var planText = ""
        var meta = PromptContract.CoTMetadata()
        var condition: DiTCondition?
        var abcScore: String?
        var musicTokens: [Int] = []

        while true {
            if stage == .plan, stageIds.isEmpty, let givenBpm = given["bpm"] {
                stageIds = tokenizer.encode(text: "<think>\nbpm: \(givenBpm)\n", addSpecialTokens: false)
            }

            onEvent?(.stageStart(stage))
            let started = Date()

            let stageSeed: Int
            let limit: Int
            let sampling: StageSamplingConfig
            let stopMarker: String?
            let draftCap: Int
            switch stage {
            case .plan:
                stageSeed = seed + attempt * PromptContract.cotRetrySeedStride
                limit = 1024
                sampling = samplingPlan
                stopMarker = "</think>"
                draftCap = draftTextTokens ?? 7
            case .abc:
                stageSeed = seed
                limit = 8192
                sampling = samplingABC
                stopMarker = "</abc>"
                draftCap = draftTextTokens ?? 7
            case .music:
                stageSeed = seed + 1
                limit = musicLimit
                sampling = samplingMusic
                stopMarker = nil
                draftCap = draftMusicTokens ?? 4
            }

            selectHead(for: stage)
            let promptAndIds = prefixIds + stageIds
            let remaining = min(limit - stageIds.count, LoopInjectionState.contextLength - promptAndIds.count)
            var generatedIds: [Int] = []
            var stopReason = "length"

            if remaining > 0 {
                let sampleOut = try sampleStage(
                    stage: stage,
                    promptIds: promptAndIds,
                    priorStageIds: stageIds,
                    maxNewTokens: remaining,
                    seed: stageSeed,
                    sampling: sampling,
                    stopMarker: stopMarker,
                    draftCount: draftCap
                ) { newIds in
                    generatedIds.append(contentsOf: newIds)
                    stageIds.append(contentsOf: newIds)
                    if stage == .music {
                        let codes = PromptContract.rawMusicTokens(from: newIds, first: firstMusicId, last: lastMusicId)
                        musicTokens.append(contentsOf: codes)
                        if !codes.isEmpty {
                            onMusicTokens?(codes)
                        }
                        onEvent?(.delta(stage: .music, tokenIds: newIds, text: nil, musicTokens: codes))
                    } else {
                        let decoded = tokenizer.decode(tokenIds: stageIds, skipSpecialTokens: false)
                        onEvent?(.delta(stage: stage, tokenIds: newIds, text: decoded, musicTokens: []))
                    }
                }
                stopReason = sampleOut.reason
            }

            let elapsed = Date().timeIntervalSince(started)
            onEvent?(.stageEnd(stage: stage, tokens: generatedIds.count, seconds: elapsed, reason: stopReason))

            switch stage {
            case .plan:
                if stopReason == "stop", stageIds.last != thinkEndId,
                   !tokenizer.decode(tokenIds: stageIds, skipSpecialTokens: false).contains("</think>")
                {
                    stageIds.append(thinkEndId)
                }
                do {
                    let rawDecoded = tokenizer.decode(tokenIds: stageIds, skipSpecialTokens: false)
                    let (extracted, complete) = PromptContract.extractCoT(rawDecoded)
                    guard complete else {
                        throw ACEMusicError.invalidState("LM did not close </think>")
                    }
                    if let forced = Self.givenPlanPrefix(extracted, given: given) {
                        stageIds = tokenizer.encode(text: forced, addSpecialTokens: false)
                        continue
                    }
                    var parsedMeta = try PromptContract.parseCoTMetadata(extracted)
                    var resolvedDuration: Double
                    if given["duration"] != nil {
                        guard let d = parsedMeta.duration, d.isFinite else {
                            throw ACEMusicError.invalidState("Missing duration in CoT")
                        }
                        resolvedDuration = d
                    } else {
                        (_, resolvedDuration) = try PromptContract.automaticCodeGenerationBudget(parsedMeta)
                    }
                    resolvedDuration = min(resolvedDuration, maxDuration)
                    var finalPlan = extracted
                    if let origDur = parsedMeta.duration, resolvedDuration != origDur {
                        finalPlan = try PromptContract.replaceCoTDuration(in: extracted, durationSeconds: resolvedDuration)
                        parsedMeta = try PromptContract.parseCoTMetadata(finalPlan)
                    }
                    planText = finalPlan
                    meta = parsedMeta
                    let cond = DiTCondition(
                        caption: parsedMeta.caption ?? caption,
                        lyrics: lyrics,
                        durationSeconds: resolvedDuration,
                        bpm: parsedMeta.bpm,
                        timesignature: parsedMeta.timesignature,
                        keyscale: parsedMeta.keyscale,
                        vocalLanguage: parsedMeta.language,
                        captionSource: parsedMeta.caption != nil ? "cot" : "user_input"
                    )
                    condition = cond
                    onEvent?(.metadata(parsedMeta, cond))

                    if let givenScore, !givenScore.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        let completeScore = Self.completedABCPrefix(givenScore + "\n")
                        let effectiveScore = completeScore.isEmpty ? givenScore : completeScore
                        abcScore = effectiveScore + "\n"
                        let wrappedScore = effectiveScore + "\n</abc>"
                        stage = .music
                        prefixIds = tokenizer.encode(text: chatPrompt + finalPlan + "\n<abc>\n" + wrappedScore + "\n\n", addSpecialTokens: false)
                        stageIds = []
                        continue
                    }

                    stage = effectiveABC ? .abc : .music
                    let suffix = effectiveABC ? "\n<abc>\n" : "\n\n"
                    prefixIds = tokenizer.encode(text: chatPrompt + finalPlan + suffix, addSpecialTokens: false)
                    stageIds = []
                } catch {
                    attempt += 1
                    if attempt >= 5 { throw error }
                    stageIds = []
                    onEvent?(.retryPlan(attempt: attempt))
                    continue
                }

            case .abc:
                var score = tokenizer.decode(tokenIds: stageIds, skipSpecialTokens: false)
                if let range = score.range(of: "</abc>") {
                    score = String(score[..<range.upperBound])
                    stageIds = tokenizer.encode(text: score, addSpecialTokens: false)
                }
                if !score.hasSuffix("</abc>") {
                    let complete = Self.completedABCPrefix(score)
                    if complete.isEmpty {
                        let withoutABC = PromptContract.buildChatPrompt(
                            userPrompt: userBase + "\n\n# Reference\nnone\nuse_abc: false"
                        )
                        stage = .music
                        prefixIds = tokenizer.encode(text: withoutABC + planText + "\n\n", addSpecialTokens: false)
                        stageIds = []
                        continue
                    }
                    score = complete + "\n</abc>"
                }
                abcScore = score.replacingOccurrences(of: "</abc>", with: "")
                stage = .music
                prefixIds = tokenizer.encode(text: chatPrompt + planText + "\n<abc>\n" + score + "\n\n", addSpecialTokens: false)
                stageIds = []

            case .music:
                guard !musicTokens.isEmpty else {
                    throw ACEMusicError.invalidState("Language model emitted no music tokens")
                }
                guard let condition else {
                    throw ACEMusicError.invalidState("Missing DiT condition")
                }
                return StageRunResult(
                    planText: planText,
                    metadata: meta,
                    condition: condition,
                    abcScore: abcScore,
                    musicTokens: musicTokens
                )
            }
        }
    }

    private func selectHead(for stage: GenerationStage) {
        switch stage {
        case .plan:
            drafter?.setMusicRestriction(nil)
            lm.head.restrict(.block(firstMusicId ... lastMusicId))
        case .abc:
            drafter?.setMusicRestriction(nil)
            lm.head.restrict(.block(textLimitId ... lastMusicId))
        case .music:
            lm.head.restrict(.allow(musicVocabIds))
            precondition(lm.head.allowedIdsList == musicVocabIds, "Restricted head vocabulary order mismatch")
            drafter?.setMusicRestriction(allowedTargetIds: musicVocabIds, targetToIndex: musicTokenToIndex)
        }
    }

    private func sampleStage(
        stage: GenerationStage,
        promptIds: [Int],
        priorStageIds: [Int],
        maxNewTokens: Int,
        seed: Int,
        sampling: StageSamplingConfig,
        stopMarker: String?,
        draftCount: Int,
        onCommit: ([Int]) -> Void
    ) throws -> (reason: String, Void) {
        MLXRandom.seed(UInt64(bitPattern: Int64(seed)))

        let caches = lm.makeCaches()
        let isMusicStage = (stage == .music)
        let activeDrafter = (draftCount > 0) ? drafter : nil
        let tapIds = activeDrafter?.targetLayerIds

        // Prefill prompt
        let promptTensor = MLXArray(promptIds.map { Int32($0) })[.newAxis, 0...]
        let prefillOut = lm.forward(
            promptTensor,
            caches: caches,
            tapLayerIds: tapIds,
            deferLinearCommit: false,
            materializeFullWhenRestricted: false
        )

        var ctxCaches: [DSparkContextCache]?
        if let activeDrafter, let fusedTaps = prefillOut.fusedTaps {
            ctxCaches = activeDrafter.makeContextCaches()
            activeDrafter.updateContext(targetHiddenCat: fusedTaps, offset: 0, caches: ctxCaches!)
        }

        let lastRow = prefillOut.logits[0..., -1, 0...] // [1, V_or_Vstage]
        var historyIds: [Int] = Array(priorStageIds.suffix(sampling.window))

        func mapToScoreSpace(_ ids: [Int]) -> [Int32] {
            if isMusicStage {
                return ids.compactMap { musicTokenToIndex[$0].map { Int32($0) } }
            }
            return ids.map { Int32($0) }
        }

        func mapScoreIndexToTargetId(_ idx: Int) -> Int {
            isMusicStage ? musicVocabIds[idx] : idx
        }

        let firstLogits = StageSampling.penalizeRows(
            logits: lastRow,
            history: mapToScoreSpace(historyIds),
            penalty: sampling.penalty,
            window: sampling.window
        )
        let firstProbs = StageSampling.truncateProbs(
            softmax(firstLogits.asType(.float32) * (1.0 / sampling.temperature), axis: -1),
            topP: sampling.topP,
            topK: sampling.topK
        )
        let firstIdxTensor = StageSampling.sampleProbs(firstProbs)
        eval(firstIdxTensor)
        var pendingToken = mapScoreIndexToTargetId(firstIdxTensor.item(Int.self))

        var generatedCount = 1
        var committedTokens: [Int] = [pendingToken]
        if sampling.window > 0 {
            historyIds = (historyIds + [pendingToken]).suffix(sampling.window).map { $0 }
        }
        onCommit([pendingToken])

        func checkStop(_ allStageTokens: [Int]) -> Bool {
            if let last = allStageTokens.last, stopIds.contains(last) {
                return true
            }
            if let stopMarker {
                let text = tokenizer.decode(tokenIds: priorStageIds + allStageTokens, skipSpecialTokens: false)
                if text.contains(stopMarker) {
                    return true
                }
            }
            return false
        }

        if checkStop(committedTokens) {
            return ("stop", ())
        }

        var ctxOffset = promptIds.count

        while generatedCount < maxNewTokens {
            if let activeDrafter, let ctxCaches {
                let cap = min(draftCount, activeDrafter.maxDraft, maxNewTokens - generatedCount)
                let (draftTargetIds, draftScoreIndices, qProbs) = activeDrafter.draftBlock(
                    anchorToken: pendingToken,
                    blockOffset: ctxOffset,
                    caches: ctxCaches,
                    count: cap,
                    historyIndices: mapToScoreSpace(historyIds),
                    sampling: sampling,
                    isMusicStage: isMusicStage
                )
                eval(draftTargetIds, draftScoreIndices, qProbs)

                // Verify [anchor] + drafted tokens in one target forward pass
                let anchorArr = MLXArray([Int32(pendingToken)])[.newAxis, 0...]
                let verifyIds = concatenated([anchorArr, draftTargetIds[.newAxis, 0...]], axis: 1) // [1, 1 + cap]
                let verifyWidth = verifyIds.dim(1)

                let verifyOut = lm.forward(
                    verifyIds,
                    caches: caches,
                    tapLayerIds: tapIds,
                    deferLinearCommit: true,
                    materializeFullWhenRestricted: false
                )

                let verifyScores = verifyOut.logits[0] // [1 + cap, V]
                let pLogits = StageSampling.penalizeRows(
                    logits: verifyScores,
                    history: mapToScoreSpace(historyIds),
                    draft: draftScoreIndices,
                    penalty: sampling.penalty,
                    window: sampling.window
                )
                let pProbs = StageSampling.truncateProbs(
                    softmax(pLogits.asType(.float32) * (1.0 / sampling.temperature), axis: -1),
                    topP: sampling.topP,
                    topK: sampling.topK
                )

                // Speculative rejection sampling: accept each position with min(1, p / q)
                let at = draftScoreIndices[0..., .newAxis]
                let pDrafted = takeAlong(pProbs[0 ..< cap, 0...], at, axis: -1)[0..., 0]
                let qDrafted = takeAlong(qProbs, at, axis: -1)[0..., 0]
                let ratio = minimum(MLXArray(Float(1.0)), pDrafted / maximum(qDrafted, MLXArray(Float(1e-9))))
                let passed = (MLXRandom.uniform(0.0 ..< 1.0, pDrafted.shape) .< ratio).asType(.int32)
                let acceptedTensor = sum(cumprod(passed, axis: 0))
                eval(acceptedTensor)
                let acceptedCount = acceptedTensor.item(Int.self)

                let pNext = pProbs[acceptedCount]
                let drawDist: MLXArray
                if acceptedCount < cap {
                    let residual = maximum(pNext - qProbs[acceptedCount], MLXArray(Float(0.0)))
                    let rSum = sum(residual)
                    drawDist = MLX.where(rSum .> Float(1e-9), residual / maximum(rSum, MLXArray(Float(1e-9))), pNext)
                } else {
                    drawDist = pNext
                }
                let nextIdxTensor = StageSampling.sampleProbs(drawDist[.newAxis, 0...])
                eval(nextIdxTensor, draftTargetIds)
                let nextToken = mapScoreIndexToTargetId(nextIdxTensor.item(Int.self))

                let draftedHost = draftTargetIds.asArray(Int32.self).map { Int($0) }
                let keep = acceptedCount + 1
                lm.commitSpeculativeCaches(
                    caches: caches,
                    verifiedWidth: verifyWidth,
                    acceptedKeep: keep,
                    linearCaptures: verifyOut.linearCaptures
                )

                if let fusedTaps = verifyOut.fusedTaps {
                    activeDrafter.updateContext(
                        targetHiddenCat: fusedTaps[0..., 0 ..< keep, 0...],
                        offset: ctxOffset,
                        caches: ctxCaches
                    )
                }
                ctxOffset += keep

                var acceptedSlice = Array(draftedHost.prefix(acceptedCount)) + [nextToken]
                if let stopPos = acceptedSlice.firstIndex(where: { stopIds.contains($0) }) {
                    acceptedSlice = Array(acceptedSlice[...stopPos])
                }
                let budgetLeft = maxNewTokens - generatedCount
                if acceptedSlice.count > budgetLeft {
                    acceptedSlice = Array(acceptedSlice.prefix(budgetLeft))
                }
                generatedCount += acceptedSlice.count
                pendingToken = acceptedSlice.last!
                if sampling.window > 0 {
                    historyIds = (historyIds + acceptedSlice).suffix(sampling.window).map { $0 }
                }
                committedTokens.append(contentsOf: acceptedSlice)
                onCommit(acceptedSlice)

                if checkStop(committedTokens) {
                    return ("stop", ())
                }
            } else {
                // Target-only single token decode
                let stepTensor = MLXArray([Int32(pendingToken)])[.newAxis, 0...]
                let stepOut = lm.forward(stepTensor, caches: caches, materializeFullWhenRestricted: false)
                let row = stepOut.logits[0..., 0, 0...]
                let penalized = StageSampling.penalizeRows(
                    logits: row,
                    history: mapToScoreSpace(historyIds),
                    penalty: sampling.penalty,
                    window: sampling.window
                )
                let probs = StageSampling.truncateProbs(
                    softmax(penalized.asType(.float32) * (1.0 / sampling.temperature), axis: -1),
                    topP: sampling.topP,
                    topK: sampling.topK
                )
                let idxTensor = StageSampling.sampleProbs(probs)
                eval(idxTensor)
                let nextToken = mapScoreIndexToTargetId(idxTensor.item(Int.self))
                ctxOffset += 1
                generatedCount += 1
                pendingToken = nextToken
                if sampling.window > 0 {
                    historyIds = (historyIds + [nextToken]).suffix(sampling.window).map { $0 }
                }
                committedTokens.append(nextToken)
                onCommit([nextToken])

                if checkStop(committedTokens) {
                    return ("stop", ())
                }
            }
        }

        return ("length", ())
    }

    // MARK: - Plan & ABC Recovery Helpers

    public static func completedABCPrefix(_ text: String) -> String {
        guard let headerRegex = try? NSRegularExpression(pattern: #"(?m)^K:[^\n]*\n"#),
              let headerMatch = headerRegex.firstMatch(in: text, range: NSRange(text.startIndex ..< text.endIndex, in: text)),
              let headerRange = Range(headerMatch.range, in: text)
        else {
            return ""
        }
        let body = String(text[headerRange.upperBound...])
        let excludedRegex = try! NSRegularExpression(pattern: #"(?m)^\s*(?:%|[A-Za-z]:).*?$|"[^"\n]*"|%[^\n]*"#)
        var notation = body
        let matches = excludedRegex.matches(in: notation, range: NSRange(notation.startIndex ..< notation.endIndex, in: notation))
        for m in matches.reversed() {
            if let r = Range(m.range, in: notation) {
                let spaces = String(repeating: " ", count: notation[r].count)
                notation.replaceSubrange(r, with: spaces)
            }
        }
        let barRegex = try! NSRegularExpression(pattern: #"\|(?:\||\]|:)?|:\|"#)
        let barMatches = barRegex.matches(in: notation, range: NSRange(notation.startIndex ..< notation.endIndex, in: notation))
        guard let lastBar = barMatches.last, let barRange = Range(lastBar.range, in: notation) else {
            return ""
        }
        let prefixNotation = String(notation[..<barRange.upperBound])
        guard prefixNotation.range(of: #"[A-Ga-gzZ]"#, options: .regularExpression) != nil else {
            return ""
        }
        let offset = notation.distance(from: notation.startIndex, to: barRange.upperBound)
        let cutIdx = body.index(body.startIndex, offsetBy: offset)
        return String(text[..<headerRange.upperBound]) + String(body[..<cutIdx])
    }

    public static func givenPlanPrefix(_ text: String, given: [String: String]) -> String? {
        guard !given.isEmpty else { return nil }
        let planFields = ["bpm", "caption", "duration", "keyscale", "language", "timesignature"]
        let regex = try! NSRegularExpression(pattern: #"(?m)^([a-z_]+):(.*)$"#)
        let nsText = text as NSString
        let matches = regex.matches(in: text, range: NSRange(location: 0, length: nsText.length))
        let fields: [(start: Int, key: String, val: String)] = matches.map { m in
            (
                m.range.location,
                nsText.substring(with: m.range(at: 1)),
                nsText.substring(with: m.range(at: 2)).trimmingCharacters(in: .whitespaces)
            )
        }
        for key in planFields {
            guard let givenVal = given[key] else { continue }
            if let written = fields.first(where: { $0.key == key }), written.val == givenVal {
                continue
            }
            let cut: Int
            if let written = fields.first(where: { $0.key == key }) {
                cut = written.start
            } else {
                let keyOrder = planFields.firstIndex(of: key)!
                let later = fields.compactMap { f -> Int? in
                    guard let idx = planFields.firstIndex(of: f.key), idx > keyOrder else { return nil }
                    return f.start
                }
                cut = later.min() ?? nsText.range(of: "</think>").location
            }
            return nsText.substring(to: cut) + "\(key): \(givenVal)\n"
        }
        return nil
    }
}
