import AVFoundation
import Foundation
import MLX
import MLXNN
import XCTest

@testable import ACEMusicAudio
@testable import ACEMusicCore
@testable import ACEMusicLM
@testable import ACEMusicSynthesis

final class ACEMusicTests: XCTestCase {
    private static var repoRoot: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    private static var syntheticFixturesDir: URL {
        repoRoot.appendingPathComponent("Tests/Fixtures/synthetic", isDirectory: true)
    }

    override class func setUp() {
        super.setUp()
        setenv("MLX_CONV_WINOGRAD", "0", 0)
        MetallibBootstrap.bootstrap()
        MemoryHygiene.configure()
    }

    private func snrDB(got: MLXArray, ref: MLXArray) -> Double {
        let g = got.asType(.float32)
        let r = ref.asType(.float32)
        let sigPower = Double(MLX.sum(r * r).item(Float.self))
        let diff = g - r
        let noisePower = Double(MLX.sum(diff * diff).item(Float.self))
        if noisePower == 0 {
            return Double.infinity
        }
        return 10.0 * log10(sigPower / noisePower)
    }

    func testPromptContractAndExamples() throws {
        XCTAssertEqual(ExamplesCatalog.all.count, 200)
        let ex009 = try XCTUnwrap(ExamplesCatalog.find(id: "009"))
        XCTAssertFalse(ex009.caption.isEmpty)

        let userPrompt = try PromptContract.prepareUserPrompt(caption: ex009.caption, lyrics: ex009.lyrics)
        let chat = PromptContract.buildChatPrompt(userPrompt: userPrompt)
        XCTAssertTrue(chat.contains("<|im_start|>system"))
        XCTAssertTrue(chat.contains("# Caption"))

        let cot = "<think>\nbpm: 120\nkeyscale: C major\ntimesignature: 4\nduration: 18\ncaption: Upbeat acoustic groove\nlanguage: en\n</think>"
        let meta = try PromptContract.parseCoTMetadata(cot)
        XCTAssertEqual(meta.bpm, 120)
        XCTAssertEqual(meta.keyscale, "C major")
        XCTAssertEqual(meta.timesignature, "4")
        XCTAssertEqual(meta.duration, 18)
        XCTAssertEqual(meta.language, "en")

        let (_, resolvedDur) = try PromptContract.automaticCodeGenerationBudget(meta)
        XCTAssertEqual(resolvedDur, 30.0, accuracy: 1e-6)

        let updatedCot = try PromptContract.replaceCoTDuration(in: cot, durationSeconds: 48)
        XCTAssertTrue(updatedCot.contains("duration: 48"))

        let ditCond = DiTCondition(
            caption: ex009.caption,
            lyrics: "",
            durationSeconds: 48,
            bpm: 120,
            timesignature: "4",
            keyscale: "C major"
        )
        let (capPrompt, lyrPrompt) = ditCond.formatted()
        XCTAssertTrue(capPrompt.contains("- duration: 48 seconds"))
        XCTAssertTrue(lyrPrompt.contains("# Languages\nzxx"))
    }

    func testSongTimelineStitchingPastWindowBoundary() throws {
        try assertTimelineStitching(fixedWindow: false, expectedWindows: [(0, 256), (0, 768), (512, 1200)])
        try assertTimelineStitching(fixedWindow: true, expectedWindows: [(0, 768), (512, 1200)])
    }

    private func assertTimelineStitching(
        fixedWindow: Bool,
        expectedWindows: [(Int, Int)]
    ) throws {
        let totalFrames = 1200 // 48.0 s > 30.72 s (768 frames)
        let timeline = try SongTimeline(redo: 16, fixedWindow: fixedWindow)

        var renderedWindows: [(Int, Int)] = []
        var totalSamples: [Float] = []

        func renderChunk(_ win: StreamingWindow) throws {
            let frames = win.end - win.start
            let ref = timeline.referenceLatent(for: win)
            XCTAssertEqual(ref.count, win.overlap * 128)
            var lat = ref
            for f in win.overlap ..< frames {
                for c in 0 ..< 128 {
                    lat.append(Float((win.start + f) * 128 + c) * 0.0001)
                }
            }
            let pcmStart = max(0, timeline.committedSamples - win.start * TimelineConstants.samplesPerFrame)
            let totalPCMSamples = frames * TimelineConstants.samplesPerFrame - pcmStart
            var pcm = [Float](repeating: 0, count: totalPCMSamples * 2)
            for i in 0 ..< totalPCMSamples {
                let s = sin(Float(i + pcmStart) * 0.01) * 0.25
                pcm[i * 2] = s
                pcm[i * 2 + 1] = -s
            }
            let (_, committed) = try timeline.accept(window: win, windowLatent: lat, pcm: pcm, pcmStart: pcmStart)
            totalSamples.append(contentsOf: committed)
            renderedWindows.append((win.start, win.end))
        }

        // Stream tokens progressively past the 768-frame boundary
        for avail in stride(from: 256, through: totalFrames, by: 128) {
            while let win = timeline.nextWindow(availableFrames: avail, closed: false) {
                try renderChunk(win)
            }
        }
        while let win = timeline.nextWindow(availableFrames: totalFrames, closed: true) {
            try renderChunk(win)
        }
        let (_, tail) = timeline.finish()
        totalSamples.append(contentsOf: tail)

        XCTAssertEqual(renderedWindows.count, expectedWindows.count)
        for (got, exp) in zip(renderedWindows, expectedWindows) {
            XCTAssertEqual(got.0, exp.0)
            XCTAssertEqual(got.1, exp.1)
        }
        XCTAssertEqual(totalSamples.count, totalFrames * TimelineConstants.samplesPerFrame * 2)
        XCTAssertTrue(totalSamples.allSatisfy(\.isFinite))
    }

    func testAudioMasteringAndWAVFLACWriters() throws {
        let frames = AudioMastering.sampleRate * 2 // 2s
        var pcm = [Float](repeating: 0, count: frames * 2)
        for i in 0 ..< frames {
            let t = Double(i) / Double(AudioMastering.sampleRate)
            let v = Float(0.35 * sin(2.0 * .pi * 440.0 * t))
            pcm[i * 2] = v
            pcm[i * 2 + 1] = v * 0.8
        }

        let gain = try AudioMastering.trackGain(interleavedStereo: pcm)
        XCTAssertTrue(gain.isFinite && gain > 0.1 && gain < 10.0)

        let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent("acemusic-audio-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let wavURL = tempDir.appendingPathComponent("test.wav")
        let flacURL = tempDir.appendingPathComponent("test.flac")
        try AudioFileWriter.write(interleavedStereo: pcm, to: wavURL, applyMastering: true)
        try AudioFileWriter.write(interleavedStereo: pcm, to: flacURL, applyMastering: true)

        for url in [wavURL, flacURL] {
            let file = try AVAudioFile(forReading: url)
            XCTAssertEqual(file.processingFormat.sampleRate, 48_000)
            XCTAssertEqual(file.processingFormat.channelCount, 2)
            XCTAssertEqual(Int(file.length), frames)
        }
    }

    private func loadSyntheticFixture(_ filename: String) throws -> [String: MLXArray] {
        let fixtureURL = Self.syntheticFixturesDir.appendingPathComponent(filename)
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: fixtureURL.path),
            "Synthetic parity fixtures not present; generate with Scripts/dump_parity_fixtures.py --mode synthetic"
        )
        return try MLX.loadArrays(url: fixtureURL)
    }

    func testSyntheticGate1LoopedLM() throws {
        let g1 = try loadSyntheticFixture("gate1_lm_synthetic.safetensors")
        let lmDir = Self.syntheticFixturesDir.appendingPathComponent("lm_synth", isDirectory: true)
        let inputIds = try XCTUnwrap(g1["input_ids"])
        let nextToken = try XCTUnwrap(g1["next_token"])

        for depth in [1, 2, 3] {
            let model = try FlashLoopedLM(checkpointDirectory: lmDir, loopDepth: depth, quantization: .none)

            let fullLogits = model.forward(inputIds).logits.asType(.float32)
            let refFull = try XCTUnwrap(g1["logits_depth_\(depth)"])
            eval(fullLogits, refFull)
            let fullDiff = MLX.max(MLX.abs(fullLogits - refFull)).item(Float.self)
            let fullSNR = snrDB(got: fullLogits, ref: refFull)
            let maxAllowed: Float = depth < 3 ? 5e-2 : 6e-2
            XCTAssertLessThan(fullDiff, maxAllowed, "Gate 1 full logits diff at depth \(depth)")
            XCTAssertGreaterThan(fullSNR, 38.0, "Gate 1 full logits SNR at depth \(depth)")

            let caches = model.makeCaches()
            let prefillLogits = model.forward(inputIds, caches: caches).logits.asType(.float32)
            let refPrefill = try XCTUnwrap(g1["prefill_depth_\(depth)"])
            eval(prefillLogits, refPrefill)
            let prefillDiff = MLX.max(MLX.abs(prefillLogits - refPrefill)).item(Float.self)
            XCTAssertLessThan(prefillDiff, maxAllowed, "Gate 1 cached prefill diff at depth \(depth)")

            let stepLogits = model.forward(nextToken, caches: caches).logits.asType(.float32)
            let refStep = try XCTUnwrap(g1["step_depth_\(depth)"])
            eval(stepLogits, refStep)
            let stepDiff = MLX.max(MLX.abs(stepLogits - refStep)).item(Float.self)
            XCTAssertLessThan(stepDiff, 5e-2, "Gate 1 cached step diff at depth \(depth)")
        }
    }

    func testSyntheticGate2DiTTowerAPGAndAB3() throws {
        let g2 = try loadSyntheticFixture("gate2_dit_synthetic.safetensors")

        var towerWeights: [String: MLXArray] = [:]
        for (k, v) in g2 where k.hasPrefix("tower.") && k != "tower.final_norm.weight" {
            towerWeights[String(k.dropFirst("tower.".count))] = v
        }
        let finalNormW = try XCTUnwrap(g2["tower.final_norm.weight"])
        let ditCfg = Qwen35TextConfig(
            hiddenSize: 64,
            intermediateSize: 128,
            numHiddenLayers: 4,
            numAttentionHeads: 4,
            numKeyValueHeads: 2,
            headDim: 32,
            linearNumValueHeads: 4,
            linearNumKeyHeads: 4,
            linearKeyHeadDim: 32,
            linearValueHeadDim: 32,
            linearConvKernelDim: 4,
            rmsNormEps: 1e-6,
            maxPositionEmbeddings: 2048,
            ropeTheta: 10_000_000,
            partialRotaryFactor: 0.25
        )
        let tower = try DiTTower(config: ditCfg, weights: &towerWeights, normWeight: finalNormW, bidirectional: false)
        let ditX = try XCTUnwrap(g2["dit_x"])
        let ditOutGot = tower.forward(ditX, causal: true)
        let ditOutRef = try XCTUnwrap(g2["dit_out"])
        let towerSNR = snrDB(got: ditOutGot, ref: ditOutRef)
        XCTAssertGreaterThan(towerSNR, 35.0, "Synthetic DiT tower SNR \(towerSNR)")

        // APG parity
        let apgCond = try XCTUnwrap(g2["apg_cond"])
        let apgUncond = try XCTUnwrap(g2["apg_uncond"])
        let apgPrev = try XCTUnwrap(g2["apg_prev"])
        let apgValid = try XCTUnwrap(g2["apg_valid"]).asType(.bool)
        let (guidedGot, deltaGot) = AceMusicFlashDiT.apg(
            cond: apgCond,
            uncond: apgUncond,
            previous: apgPrev,
            valid: apgValid,
            momentum: -0.75,
            eta: 0.0,
            threshold: 2.5,
            scale: 2.0
        )
        let apgSNR = snrDB(got: guidedGot, ref: try XCTUnwrap(g2["apg_guided"]))
        XCTAssertGreaterThan(apgSNR, 55.0)
        eval(deltaGot)
        let deltaRef = try XCTUnwrap(g2["apg_delta"]).asType(.float32)
        let deltaDiff = MLX.max(MLX.abs(deltaGot.asType(.float32) - deltaRef)).item(Float.self)
        XCTAssertLessThan(deltaDiff, 5e-2)

        // AB3 parity
        let noise0 = try XCTUnwrap(g2["ab3_noise"])
        let grid: [Float] = (0 ... 15).map { 1.0 - Float($0) / 15.0 }
        let odeGot = AB3Solver.ab3(
            initial: noise0,
            grid: grid,
            velocity: { x, t, _, _ in
                (x * Float(0.7) - apgCond.asType(.float32) * Float(1.0 + 0.5 * Double(t))) * apgValid.asType(.float32)
            },
            update: { s, v, d in
                let r = s - d * v
                eval(r)
                return r
            }
        )
        let odeRef = try XCTUnwrap(g2["ab3_out"])
        eval(odeGot, odeRef)
        let odeDiff = MLX.max(MLX.abs(odeGot - odeRef)).item(Float.self)
        XCTAssertLessThan(odeDiff, 1e-4)
    }

    func testSyntheticGate3AudioDecoder() throws {
        let g3 = try loadSyntheticFixture("gate3_decoder_synthetic.safetensors")
        let decDir = Self.syntheticFixturesDir.appendingPathComponent("decoder_synth", isDirectory: true)
        let decoder = try AceMusicFlashAudioDecoder(directory: decDir, dtype: .float32)
        let latent = try XCTUnwrap(g3["latent"])
        let pcmRef = try XCTUnwrap(g3["pcm"])
        let pcmGot = try decoder.decode(latent: latent)
        let snr = snrDB(got: pcmGot, ref: pcmRef)
        XCTAssertGreaterThan(snr, 55.0, "Synthetic decoder SNR \(snr)")
    }

    func testMusicStageVocabularySortingAndHeadAlignment() throws {
        // Real checkpoint layout: stop tokens (248044, 248046) have smaller IDs than music tokens (248077...280844).
        let firstMusicId = 248_077
        let lastMusicId = 280_844
        let stopIds: Set<Int> = [248_044, 248_046]
        let (vocabIds, tokenToIndex) = StageMachine.buildMusicVocabulary(
            firstMusicId: firstMusicId,
            lastMusicId: lastMusicId,
            stopIds: stopIds
        )

        XCTAssertEqual(vocabIds.count, 32_768 + 2)
        XCTAssertEqual(Array(vocabIds.prefix(4)), [248_044, 248_046, 248_077, 248_078])
        XCTAssertEqual(vocabIds.last, lastMusicId)
        XCTAssertEqual(vocabIds, vocabIds.sorted())
        XCTAssertEqual(tokenToIndex[248_044], 0)
        XCTAssertEqual(tokenToIndex[248_046], 1)
        XCTAssertEqual(tokenToIndex[248_077], 2)
        XCTAssertEqual(tokenToIndex[280_844], 32_769)

        // Verify RestrictedEmbeddingHead sorts allowed IDs in the exact same order and preserves row alignment.
        let vocabCount = 280_845
        let embedWeight = MLXArray(Array(0 ..< vocabCount).map { Float($0) }).reshaped(vocabCount, 1)
        let embed = Embedding(weight: embedWeight)
        let head = RestrictedEmbeddingHead(embedTokens: embed)
        head.restrict(.allow(vocabIds))
        XCTAssertEqual(head.allowedIdsList, vocabIds)

        let unitHidden = MLXArray([Float(1.0)]).reshaped(1, 1)
        let scores = head.project(unitHidden, materializeFullWhenRestricted: false).reshaped(-1)
        eval(scores)
        XCTAssertEqual(scores[0].item(Float.self), 248_044.0)
        XCTAssertEqual(scores[1].item(Float.self), 248_046.0)
        XCTAssertEqual(scores[2].item(Float.self), 248_077.0)
        XCTAssertEqual(scores[32_769].item(Float.self), 280_844.0)
    }
}
