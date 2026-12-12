import ArgumentParser
import Foundation
import MLX
import MLXLMCommon

import ACEMusicAudio
import ACEMusicCore
import ACEMusicLM
import ACEMusicSynthesis

extension QuantizationOption: ExpressibleByArgument {}
extension HubSource: ExpressibleByArgument {}

@main
struct ACEMusicCLI: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "acemusic-cli",
        abstract: "Pure Swift MLX CLI for ACE-Music-V1-Flash.",
        subcommands: [Run.self, Download.self, Examples.self, VerifyParity.self],
        defaultSubcommand: Run.self
    )

    static func prepareRuntime(cacheLimitBytes: Int = MemoryHygiene.defaultCacheLimitBytes) {
        setenv("MLX_CONV_WINOGRAD", "0", 0)
        MetallibBootstrap.bootstrap()
        MemoryHygiene.configure(cacheLimitBytes: cacheLimitBytes)
    }
}

extension ACEMusicCLI {
    struct Run: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "run",
            abstract: "Generate a 48 kHz stereo song from a caption, lyrics, or built-in example ID."
        )

        @Option(name: .long, help: "Text description of the music to generate.")
        var caption: String?

        @Option(name: .long, help: "Lyrics text (empty for instrumental).")
        var lyrics: String = ""

        @Option(name: .long, help: "Built-in example ID from acemusic examples (e.g., 009).")
        var example: String?

        @Option(name: .long, help: "Requested duration in seconds (default: LM CoT plan / up to 600s).")
        var duration: Double?

        @Option(name: .long, help: "Optional BPM constraint.")
        var bpm: Double?

        @Option(name: .long, help: "Optional key/scale constraint (e.g. 'C major').")
        var keyscale: String?

        @Option(name: .long, help: "Optional time signature constraint (e.g. '4').")
        var timesignature: String?

        @Option(name: .long, help: "Optional vocal language code override for DiT condition.")
        var language: String?

        @Flag(name: .long, help: "Generate an intermediate ABC score before music tokens.")
        var abc: Bool = false

        @Option(name: .long, help: "Looped LM depth (1, 2, or 3).")
        var loopDepth: Int = 2

        @Option(name: .long, help: "LM & Drafter quantization: none, 8bit, or 4bit.")
        var quantize: QuantizationOption = .none

        @Option(name: .long, help: "DiT text encoder quantization: none, 8bit, or 4bit.")
        var ditTextQuantize: QuantizationOption = .int4

        @Flag(name: .long, help: "Disable DSpark speculative drafter even if present in models dir.")
        var noDrafter: Bool = false

        @Option(name: .long, help: "ODE solver steps (default: 15 for ab3, 16 for euler).")
        var steps: Int?

        @Option(name: .long, help: "ODE sampler (ab3 or euler).")
        var sampler: String = "ab3"

        @Option(name: .long, help: "Classifier-free / APG guidance scale.")
        var cfgScale: Float = 1.0

        @Option(name: .long, help: "Sliding window overlap redo frames (12, 16, or 32).")
        var redo: Int = 16

        @Flag(name: .long, help: "Render the whole track in one full-context DiT pass at the end.")
        var fullContext: Bool = false

        @Flag(inversion: .prefixedNo, help: "Use 768-frame fixed windows (default: on for file export, off with --play).")
        var fixedWindow: Bool?

        @Flag(name: .long, help: "Disable overlapped LM/Audio execution and run windows serially.")
        var serial: Bool = false

        @Option(name: .long, help: "Random seed.")
        var seed: Int = 42

        @Option(name: .long, help: "Path to ACE-Music-V1-Flash models directory.")
        var models: String?

        @Option(name: [.short, .long], help: "Output audio path (.flac, .wav, .m4a).")
        var output: String = "output.flac"

        @Flag(name: .long, help: "Stream audio live via AVAudioEngine while rendering.")
        var play: Bool = false

        @Flag(name: .long, help: "Emit JSON summary report to stdout.")
        var json: Bool = false

        func run() async throws {
            ACEMusicCLI.prepareRuntime()
            let totalStart = ContinuousClock.now

            var resolvedCaption = caption
            var resolvedLyrics = lyrics
            if let exampleId = example {
                guard let item = ExamplesCatalog.find(id: exampleId) else {
                    throw ACEMusicError.invalidConfiguration("Unknown example ID '\(exampleId)'. Run 'acemusic-cli examples' to list IDs.")
                }
                if resolvedCaption == nil {
                    resolvedCaption = item.caption
                }
                if lyrics.isEmpty {
                    resolvedLyrics = item.lyrics
                }
            }
            guard let finalCaption = resolvedCaption, !finalCaption.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw ACEMusicError.invalidConfiguration("Provide --caption <text> or --example <id>")
            }

            let layout = try ModelDirectoryLayout.resolve(explicitPath: models, requireDrafter: false)

            let isJSON = json
            @Sendable func log(_ message: String) {
                if !isJSON {
                    fputs("\(message)\n", stderr)
                }
            }

            log("Loading ACE-Music-V1-Flash from \(layout.root.path)...")
            async let lmTokenizerTask = ACETokenizer.load(from: layout.lm)
            async let ditTask = AceMusicFlashDiT.load(directory: layout.dit, textQuantization: ditTextQuantize)

            let lm = try FlashLoopedLM(
                checkpointDirectory: layout.lm,
                loopDepth: loopDepth,
                quantization: quantize
            )
            let drafter: DSparkDrafter?
            if !noDrafter, let dDir = layout.drafter {
                drafter = try DSparkDrafter(directory: dDir, loopDepth: loopDepth, quantization: quantize)
                log("Loaded DSpark speculative drafter.")
            } else {
                drafter = nil
            }

            let lmTokenizer = try await lmTokenizerTask
            let dit = try await ditTask
            let decoder = try AceMusicFlashAudioDecoder(directory: layout.decoder, dtype: .float16)
            let stageMachine = try StageMachine(lm: lm, tokenizer: lmTokenizer, drafter: drafter)

            let useFixedWindow = fixedWindow ?? !play
            let timeline = try SongTimeline(redo: redo, fixedWindow: useFixedWindow)
            let odeSteps = steps ?? AB3Solver.defaultSteps(sampler: sampler)
            let streamer = play ? try LiveAudioStreamer() : nil
            let overlapAudio = !fullContext && !serial

            final class StageTimings: @unchecked Sendable {
                var loadSeconds = 0.0
                var planSeconds = 0.0
                var abcSeconds = 0.0
                var musicSeconds = 0.0
            }
            let stageTimings = StageTimings()

            final class SynthesisState: @unchecked Sendable {
                let timeline: SongTimeline
                let dit: AceMusicFlashDiT
                let decoder: AceMusicFlashAudioDecoder
                let streamer: LiveAudioStreamer?
                let fullContext: Bool
                let seed: Int
                let odeSteps: Int
                let cfgScale: Float
                let sampler: String
                let isJSON: Bool

                var musicTokens: [Int] = []
                var committedPCM: [Float] = []
                var windowsRendered = 0
                var ditSeconds = 0.0
                var decoderSeconds = 0.0
                var activeCondition: DiTCondition?
                var renderError: Error?

                init(
                    timeline: SongTimeline,
                    dit: AceMusicFlashDiT,
                    decoder: AceMusicFlashAudioDecoder,
                    streamer: LiveAudioStreamer?,
                    fullContext: Bool,
                    seed: Int,
                    odeSteps: Int,
                    cfgScale: Float,
                    sampler: String,
                    isJSON: Bool
                ) {
                    self.timeline = timeline
                    self.dit = dit
                    self.decoder = decoder
                    self.streamer = streamer
                    self.fullContext = fullContext
                    self.seed = seed
                    self.odeSteps = odeSteps
                    self.cfgScale = cfgScale
                    self.sampler = sampler
                    self.isJSON = isJSON
                }

                func renderReadyWindows(closed: Bool) {
                    guard !fullContext, renderError == nil else { return }
                    do {
                        try renderReadyWindowsThrowing(closed: closed)
                    } catch {
                        renderError = error
                    }
                }

                func renderReadyWindowsThrowing(closed: Bool) throws {
                    guard !fullContext, let cond = activeCondition else { return }
                    while let window = timeline.nextWindow(availableFrames: musicTokens.count, closed: closed) {
                        let refFloats = timeline.referenceLatent(for: window)
                        let refArray: MLXArray
                        if window.overlap > 0 {
                            refArray = MLXArray(refFloats).reshaped(window.overlap, 128)
                        } else {
                            refArray = MLXArray.zeros([0, 128], dtype: .float32)
                        }
                        let windowTokens = Array(musicTokens[window.start ..< window.end])

                        let (latent, metrics) = try dit.generate(
                            musicTokenIds: windowTokens,
                            condition: cond,
                            reference: refArray,
                            seed: seed,
                            redo: window.redo,
                            steps: odeSteps,
                            cfgScale: cfgScale,
                            sampler: sampler,
                            fullContext: false
                        )
                        ditSeconds += metrics.seconds

                        let decStart = ContinuousClock.now
                        let pcmStartOffset = max(0, timeline.committedSamples - window.start * TimelineConstants.samplesPerFrame)
                        let pcmArray = try decoder.decode(latent: latent, startSample: pcmStartOffset)
                        let decEnd = ContinuousClock.now
                        let dur = decStart.duration(to: decEnd)
                        let decElapsed = Double(dur.components.seconds) + Double(dur.components.attoseconds) * 1e-18
                        decoderSeconds += decElapsed

                        let latentFloats = latent.asType(.float32).asArray(Float.self)
                        let pcmFloats = pcmArray.asType(.float32).asArray(Float.self)

                        let (_, newlyCommitted) = try timeline.accept(
                            window: window,
                            windowLatent: latentFloats,
                            pcm: pcmFloats,
                            pcmStart: pcmStartOffset,
                            codecTail: 0
                        )
                        if !newlyCommitted.isEmpty {
                            committedPCM.append(contentsOf: newlyCommitted)
                            streamer?.enqueue(interleavedStereo: newlyCommitted)
                        }
                        windowsRendered += 1
                        if !isJSON {
                            let peakGB = Double(MemoryHygiene.Stats.current().peakMiB) / 1024.0
                            fputs(String(
                                format: "Window %d: frames %d..<%d (overlap %d, redo %d) | DiT %.2fs | Dec %.2fs | PeakGPU %.2f GB\n",
                                windowsRendered, window.start, window.end, window.overlap, window.redo,
                                metrics.seconds, decElapsed, peakGB
                            ), stderr)
                        }
                        MemoryHygiene.clearCache()
                    }
                }
            }

            let state = SynthesisState(
                timeline: timeline,
                dit: dit,
                decoder: decoder,
                streamer: streamer,
                fullContext: fullContext,
                seed: seed,
                odeSteps: odeSteps,
                cfgScale: cfgScale,
                sampler: sampler,
                isJSON: json
            )

            let loadDuration = totalStart.duration(to: ContinuousClock.now)
            stageTimings.loadSeconds = Double(loadDuration.components.seconds) + Double(loadDuration.components.attoseconds) * 1e-18

            enum AudioWorkerCommand: Sendable {
                case prepareCondition(DiTCondition)
                case musicTokens([Int])
                case finish
            }

            let cmdPipe: (stream: AsyncStream<AudioWorkerCommand>, continuation: AsyncStream<AudioWorkerCommand>.Continuation)? =
                overlapAudio ? AsyncStream.makeStream(of: AudioWorkerCommand.self) : nil
            let audioWorkerTask: Task<Void, any Error>? = cmdPipe.map { pipe in
                Task.detached(priority: .userInitiated) {
                    try await Stream.withNewDefaultStream(device: .gpu) {
                        for await command in pipe.stream {
                            switch command {
                            case .prepareCondition(let cond):
                                state.activeCondition = cond
                                let (promptEmb, lyricEmb, _) = state.dit.encodeConditions(cond)
                                eval(promptEmb, lyricEmb)
                            case .musicTokens(let chunk):
                                state.musicTokens.append(contentsOf: chunk)
                                try state.renderReadyWindowsThrowing(closed: false)
                            case .finish:
                                try state.renderReadyWindowsThrowing(closed: true)
                                let (_, tail) = state.timeline.finish()
                                if !tail.isEmpty {
                                    state.committedPCM.append(contentsOf: tail)
                                    state.streamer?.enqueue(interleavedStereo: tail)
                                }
                                return
                            }
                        }
                    }
                }
            }

            let stageResult: StageRunResult
            do {
                let continuation = cmdPipe?.continuation
                stageResult = try Stream.withNewDefaultStream(device: .gpu) {
                    try stageMachine.run(
                        caption: finalCaption,
                        lyrics: resolvedLyrics,
                        useABC: abc,
                        requestedDuration: duration,
                        bpm: bpm,
                        keyscale: keyscale,
                        timesignature: timesignature,
                        seed: seed,
                        onEvent: { event in
                            switch event {
                            case .stageStart(let st):
                                log("Stage start: \(st.rawValue)")
                            case .metadata(let meta, var cond):
                                if let language {
                                    cond.vocalLanguage = language
                                }
                                if let continuation {
                                    continuation.yield(.prepareCondition(cond))
                                } else {
                                    state.activeCondition = cond
                                    if !state.fullContext {
                                        let (promptEmb, lyricEmb, _) = state.dit.encodeConditions(cond)
                                        eval(promptEmb, lyricEmb)
                                    }
                                }
                                log("CoT Plan: bpm=\(meta.bpm.map { String(Int($0)) } ?? "?") key=\(meta.keyscale ?? "?") dur=\(cond.durationSeconds)s")
                            case .stageEnd(let st, let tokens, let secs, let reason):
                                switch st {
                                case .plan: stageTimings.planSeconds += secs
                                case .abc: stageTimings.abcSeconds += secs
                                case .music: stageTimings.musicSeconds += secs
                                }
                                log(String(format: "Stage end: %@ (%d tokens in %.2fs, reason=%@)", st.rawValue, tokens, secs, reason))
                            case .retryPlan(let attempt):
                                log("Retrying malformed CoT plan (attempt \(attempt))...")
                            case .delta:
                                break
                            }
                        },
                        onMusicTokens: { chunk in
                            if let continuation {
                                continuation.yield(.musicTokens(chunk))
                            } else {
                                state.musicTokens.append(contentsOf: chunk)
                                state.renderReadyWindows(closed: false)
                            }
                        }
                    )
                }
            } catch {
                cmdPipe?.continuation.finish()
                _ = try? await audioWorkerTask?.value
                throw error
            }

            if let continuation = cmdPipe?.continuation, let audioWorkerTask {
                continuation.yield(.finish)
                continuation.finish()
                try await audioWorkerTask.value
            } else {
                if let err = state.renderError {
                    throw err
                }
                if fullContext {
                    var cond = stageResult.condition
                    if let language { cond.vocalLanguage = language }
                    let (latent, metrics) = try dit.generate(
                        musicTokenIds: state.musicTokens,
                        condition: cond,
                        reference: MLXArray.zeros([0, 128], dtype: .float32),
                        seed: seed,
                        redo: 0,
                        steps: odeSteps,
                        cfgScale: cfgScale,
                        sampler: sampler,
                        fullContext: true
                    )
                    state.ditSeconds += metrics.seconds
                    let decStart = ContinuousClock.now
                    let pcmArray = try decoder.decode(latent: latent, startSample: 0)
                    let dur = decStart.duration(to: ContinuousClock.now)
                    state.decoderSeconds += Double(dur.components.seconds) + Double(dur.components.attoseconds) * 1e-18
                    let pcmFloats = pcmArray.asType(.float32).asArray(Float.self)
                    state.committedPCM = pcmFloats
                    state.windowsRendered = 1
                    streamer?.enqueue(interleavedStereo: pcmFloats)
                    MemoryHygiene.clearCache()
                } else {
                    state.renderReadyWindows(closed: true)
                    if let err = state.renderError {
                        throw err
                    }
                    let (_, tail) = timeline.finish()
                    if !tail.isEmpty {
                        state.committedPCM.append(contentsOf: tail)
                        streamer?.enqueue(interleavedStereo: tail)
                    }
                }
            }

            if let streamer {
                await streamer.drain()
            }

            let outURL = URL(fileURLWithPath: output)
            let (writtenFormat, appliedGain) = try AudioFileWriter.write(
                interleavedStereo: state.committedPCM,
                to: outURL
            )

            let memStats = MemoryHygiene.Stats.current()
            let totalDuration = totalStart.duration(to: ContinuousClock.now)
            let totalSeconds = Double(totalDuration.components.seconds) + Double(totalDuration.components.attoseconds) * 1e-18
            let audioSeconds = Double(state.committedPCM.count / 2) / Double(AudioMastering.sampleRate)

            if json {
                struct Report: Codable {
                    let output: String
                    let format: String
                    let exampleId: String?
                    let audioSeconds: Double
                    let sampleCount: Int
                    let sampleRate: Int
                    let channels: Int
                    let musicTokens: Int
                    let windowsRendered: Int
                    let loopDepth: Int
                    let usedDrafter: Bool
                    let useABC: Bool
                    let abcScore: String?
                    let planText: String
                    let condition: DiTCondition
                    let appliedGain: Float
                    let loadSeconds: Double
                    let planSeconds: Double
                    let abcSeconds: Double
                    let musicSeconds: Double
                    let fixedWindow: Bool
                    let overlappedAudio: Bool
                    let ditSeconds: Double
                    let decoderSeconds: Double
                    let totalSeconds: Double
                    let activeMemoryBytes: Int
                    let peakMemoryBytes: Int
                }
                let report = Report(
                    output: outURL.path,
                    format: writtenFormat.rawValue,
                    exampleId: example,
                    audioSeconds: audioSeconds,
                    sampleCount: state.committedPCM.count / 2,
                    sampleRate: AudioMastering.sampleRate,
                    channels: 2,
                    musicTokens: stageResult.musicTokens.count,
                    windowsRendered: state.windowsRendered,
                    loopDepth: loopDepth,
                    usedDrafter: drafter != nil,
                    useABC: abc,
                    abcScore: stageResult.abcScore,
                    planText: stageResult.planText,
                    condition: stageResult.condition,
                    appliedGain: appliedGain,
                    loadSeconds: stageTimings.loadSeconds,
                    planSeconds: stageTimings.planSeconds,
                    abcSeconds: stageTimings.abcSeconds,
                    musicSeconds: stageTimings.musicSeconds,
                    fixedWindow: useFixedWindow,
                    overlappedAudio: overlapAudio,
                    ditSeconds: state.ditSeconds,
                    decoderSeconds: state.decoderSeconds,
                    totalSeconds: totalSeconds,
                    activeMemoryBytes: memStats.activeMiB * 1024 * 1024,
                    peakMemoryBytes: memStats.peakMiB * 1024 * 1024
                )
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                let data = try encoder.encode(report)
                print(String(decoding: data, as: UTF8.self))
            } else {
                print(String(
                    format: "Wrote %@ (%.2fs stereo 48kHz %@, %d tokens, %d windows, total %.2fs, peak GPU %.2f GB)",
                    outURL.path, audioSeconds, writtenFormat.rawValue.uppercased(),
                    stageResult.musicTokens.count, state.windowsRendered, totalSeconds,
                    Double(memStats.peakMiB) / 1024.0
                ))
            }
        }
    }
}

extension ACEMusicCLI {
    struct Download: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "download",
            abstract: "Selectively download MLX/shared model weights from Hugging Face or ModelScope."
        )

        @Option(name: .long, help: "Destination directory (default: ~/.local/share/acemusic/models/ACE-Music-V1-Flash).")
        var models: String?

        @Option(name: .long, help: "Download source: huggingface or modelscope.")
        var source: HubSource = .huggingface

        @Flag(name: .long, help: "Skip the optional 3.1 GB DSpark speculative drafter.")
        var noDrafter: Bool = false

        @Option(name: .long, help: "Optional Hugging Face token.")
        var token: String?

        func run() async throws {
            let dest = URL(fileURLWithPath: models ?? ModelDirectoryLayout.defaultModelsDirectory().path, isDirectory: true)
            let downloader = HubModelDownloader(source: source, token: token)
            _ = try await downloader.downloadModels(
                to: dest,
                includeDrafter: !noDrafter
            ) { message in
                print(message)
            }
            print("Download complete: \(dest.path)")
        }
    }
}

extension ACEMusicCLI {
    struct Examples: ParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "examples",
            abstract: "List or inspect built-in prompt examples from ACE-Music-V1-Flash."
        )

        @Option(name: .long, help: "Show details for one example ID (e.g., 009).")
        var id: String?

        @Option(name: .long, help: "Filter by language code or substring.")
        var filter: String?

        func run() throws {
            if let id {
                guard let ex = ExamplesCatalog.find(id: id) else {
                    throw ACEMusicError.invalidConfiguration("Unknown example ID '\(id)'")
                }
                print("ID: \(ex.id) | \(ex.language) | \(ex.family) | \(ex.style)")
                print("Caption: \(ex.caption)")
                if !ex.lyrics.isEmpty {
                    print("Lyrics:\n\(ex.lyrics)")
                }
                return
            }

            let items: [SongExample]
            if let filter, !filter.isEmpty {
                let q = filter.lowercased()
                items = ExamplesCatalog.all.filter {
                    $0.language.lowercased().contains(q)
                        || $0.family.lowercased().contains(q)
                        || $0.style.lowercased().contains(q)
                        || $0.caption.lowercased().contains(q)
                }
            } else {
                items = ExamplesCatalog.all
            }
            for ex in items {
                print("[\(ex.id)] (\(ex.language), \(ex.style)) \(ex.caption)")
            }
        }
    }
}

extension ACEMusicCLI {
    struct VerifyParity: AsyncParsableCommand {
        static let configuration = CommandConfiguration(
            commandName: "verify-parity",
            abstract: "Verify numerical parity against Python MLX safetensors fixtures (Gates 1–3)."
        )

        @Option(name: .long, help: "Directory containing gate1/2/3 safetensors fixtures.")
        var fixtures: String

        @Option(name: .long, help: "Real model directory for --mode full parity check; omit for synthetic fixtures.")
        var models: String?

        @Flag(name: .long, help: "Emit JSON parity report.")
        var json: Bool = false

        func run() async throws {
            ACEMusicCLI.prepareRuntime()
            let fixturesURL = URL(fileURLWithPath: fixtures, isDirectory: true)

            if let modelsPath = models {
                let layout = try ModelDirectoryLayout.resolve(explicitPath: modelsPath, requireDrafter: false)

                // Gate 1: Looped LM depths 1, 2, 3
                let g1 = try MLX.loadArrays(url: fixturesURL.appendingPathComponent("gate1_lm_full.safetensors"))
                let inputIds = g1["input_ids"]!
                var gate1MaxDiffs: [Int: Float] = [:]
                for depth in [1, 2, 3] {
                    let lm = try FlashLoopedLM(checkpointDirectory: layout.lm, loopDepth: depth, quantization: .none)
                    let got = lm.forward(inputIds).logits.asType(.float32)
                    let ref = g1["logits_depth_\(depth)"]!.asType(.float32)
                    eval(got, ref)
                    let diff = MLX.max(MLX.abs(got - ref)).item(Float.self)
                    gate1MaxDiffs[depth] = diff
                    MemoryHygiene.clearCache()
                }
                let g1Worst = gate1MaxDiffs.values.max() ?? .infinity

                // Gate 2: DiT Single Step + Full 15-Step AB3 ODE (full 16-bit text encoders to match ACEMUSIC_WEIGHT_BITS=16)
                let g2 = try MLX.loadArrays(url: fixturesURL.appendingPathComponent("gate2_dit_full.safetensors"))
                let condData = try Data(contentsOf: fixturesURL.appendingPathComponent("gate2_condition.json"))
                let cond = try JSONDecoder().decode(DiTCondition.self, from: condData)
                let dit = try await AceMusicFlashDiT.load(directory: layout.dit, textQuantization: .none)
                let tokens = g2["music_tokens"]!.asArray(Int32.self).map { Int($0) }
                let noise = g2["noise"]!
                let emptyRef = MLXArray.zeros([0, 128], dtype: .float32)

                let (singleGot, _) = try dit.generate(
                    musicTokenIds: tokens,
                    condition: cond,
                    reference: emptyRef,
                    seed: 42,
                    redo: 0,
                    steps: 1,
                    cfgScale: 1.0,
                    sampler: "euler",
                    noise: noise,
                    fullContext: true
                )
                let singleRef = g2["single_step_latent"]!.asType(.float32)
                let singleSNR = Self.snrDB(got: singleGot.asType(.float32), ref: singleRef)

                let (odeGot, _) = try dit.generate(
                    musicTokenIds: tokens,
                    condition: cond,
                    reference: emptyRef,
                    seed: 42,
                    redo: 0,
                    steps: 15,
                    cfgScale: 1.0,
                    sampler: "ab3",
                    noise: noise,
                    fullContext: true
                )
                let odeRef = g2["full_ode_latent"]!.asType(.float32)
                let odeSNR = Self.snrDB(got: odeGot.asType(.float32), ref: odeRef)
                MemoryHygiene.clearCache()

                // Gate 3: Audio Decoder
                let g3 = try MLX.loadArrays(url: fixturesURL.appendingPathComponent("gate3_decoder_full.safetensors"))
                let decoder = try AceMusicFlashAudioDecoder(directory: layout.decoder, dtype: .float16)
                let pcmGot = try decoder.decode(latent: g3["latent"]!)
                let pcmRef = g3["pcm"]!.asType(.float32)
                let decoderSNR = Self.snrDB(got: pcmGot.asType(.float32), ref: pcmRef)
                MemoryHygiene.clearCache()

                let passed = (g1Worst < 5e-2) && (singleSNR > 35.0) && (odeSNR > 35.0) && (decoderSNR > 45.0)

                if json {
                    struct FullReport: Codable {
                        let gate1MaxAbsDiffByDepth: [String: Float]
                        let gate2SingleStepSNR: Double
                        let gate2FullODESNR: Double
                        let gate3DecoderSNR: Double
                        let passed: Bool
                    }
                    let rep = FullReport(
                        gate1MaxAbsDiffByDepth: Dictionary(uniqueKeysWithValues: gate1MaxDiffs.map { (String($0.key), $0.value) }),
                        gate2SingleStepSNR: singleSNR,
                        gate2FullODESNR: odeSNR,
                        gate3DecoderSNR: decoderSNR,
                        passed: passed
                    )
                    let enc = JSONEncoder()
                    enc.outputFormatting = [.prettyPrinted, .sortedKeys]
                    print(String(decoding: try enc.encode(rep), as: UTF8.self))
                } else {
                    print("Gate 1 (Looped LM maxAbsDiff): d1=\(gate1MaxDiffs[1] ?? -1) d2=\(gate1MaxDiffs[2] ?? -1) d3=\(gate1MaxDiffs[3] ?? -1) (target < 0.05)")
                    print(String(format: "Gate 2 (DiT single-step SNR): %.2f dB (target > 35 dB)", singleSNR))
                    print(String(format: "Gate 2 (DiT 15-step AB3 SNR): %.2f dB (target > 35 dB)", odeSNR))
                    print(String(format: "Gate 3 (Audio Decoder SNR):   %.2f dB (target > 45 dB)", decoderSNR))
                    print("PARITY RESULT: \(passed ? "PASS" : "FAIL")")
                }

                if !passed {
                    throw ACEMusicError.verificationFailed("Parity thresholds not met")
                }
            } else {
                // Synthetic verification
                let g1 = try MLX.loadArrays(url: fixturesURL.appendingPathComponent("gate1_lm_synthetic.safetensors"))
                let lmSynthDir = fixturesURL.appendingPathComponent("lm_synth")
                let inputIds = g1["input_ids"]!
                var worstLM: Float = 0
                for depth in [1, 2, 3] {
                    let lm = try FlashLoopedLM(checkpointDirectory: lmSynthDir, loopDepth: depth, quantization: .none)
                    let got = lm.forward(inputIds).logits.asType(.float32)
                    let ref = g1["logits_depth_\(depth)"]!.asType(.float32)
                    eval(got, ref)
                    worstLM = max(worstLM, MLX.max(MLX.abs(got - ref)).item(Float.self))
                }

                let g3 = try MLX.loadArrays(url: fixturesURL.appendingPathComponent("gate3_decoder_synthetic.safetensors"))
                let decSynth = try AceMusicFlashAudioDecoder(directory: fixturesURL.appendingPathComponent("decoder_synth"), dtype: .float32)
                let decGot = try decSynth.decode(latent: g3["latent"]!)
                let decSNR = Self.snrDB(got: decGot, ref: g3["pcm"]!.asType(.float32))

                let passed = worstLM < 5e-2 && decSNR > 45.0
                print(String(format: "Synthetic Gate 1 maxAbsDiff: %.6f | Gate 3 SNR: %.2f dB -> %@", worstLM, decSNR, passed ? "PASS" : "FAIL"))
                if !passed {
                    throw ACEMusicError.verificationFailed("Synthetic parity failed")
                }
            }
        }

        static func snrDB(got: MLXArray, ref: MLXArray) -> Double {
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
    }
}
