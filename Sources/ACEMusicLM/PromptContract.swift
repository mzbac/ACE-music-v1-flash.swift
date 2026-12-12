import Foundation
import NaturalLanguage
import Yams

import ACEMusicCore

/// Byte-stable prompt format, CoT YAML metadata contract, and DiT condition formatting
/// (port of `acemusic/lm/contract.py`, `acemusic/lm/conditions.py`, and `acemusic/options.py`).
public enum PromptContract {
    public static let systemPrompt = "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n"
    public static let musicTokenRateHz = 25
    public static let musicTokenVocab = 32_768
    public static let minAutomaticDurationSeconds: Double = 30.0
    public static let maxDurationSeconds: Double = 600.0
    public static let maxCodeNewTokens: Int = 600 * 25
    public static let cotRetrySeedStride: Int = 1_000_003

    public static func usableCaption(_ value: Any?) -> String? {
        guard let str = value as? String else { return nil }
        let trimmed = str.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        let lower = trimmed.lowercased()
        if lower == "n/a" || lower == "none" || lower == "null" {
            return nil
        }
        return trimmed
    }

    public static func isInstrumentalLyric(_ value: String) -> Bool {
        if value.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return true
        }
        let starPattern = try! NSRegularExpression(pattern: #"^\[\s*\*\s*\]$"#)
        let tagPattern = try! NSRegularExpression(pattern: #"^(?:\[\d{1,2}:\d{2}\]\s*)*(?:\[[^\]]+\]\s*)+$"#)
        for rawLine in value.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline) {
            let stripped = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if stripped.isEmpty { continue }
            let range = NSRange(stripped.startIndex ..< stripped.endIndex, in: stripped)
            if starPattern.firstMatch(in: stripped, range: range) != nil { continue }
            if tagPattern.firstMatch(in: stripped, range: range) != nil { continue }
            return false
        }
        return true
    }

    public static func prepareUserPrompt(caption: String, lyrics: String) throws -> String {
        let trimmedCaption = caption.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedCaption.isEmpty else {
            throw ACEMusicError.invalidConfiguration("LM caption cannot be empty")
        }
        var norm = lyrics.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
        norm = norm
            .split(omittingEmptySubsequences: false, whereSeparator: { $0 == "\n" })
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .joined(separator: "\n")
        if isInstrumentalLyric(norm) {
            norm = "[Instrumental]"
        }
        let full = "# Caption\n\(trimmedCaption)\n\n# Lyric\n\(norm)\n"
        if full.count > 4096 {
            return String(full.prefix(4096))
        }
        return full
    }

    public static func buildChatPrompt(userPrompt: String, systemPrompt: String = PromptContract.systemPrompt) -> String {
        let strippedSystem = systemPrompt.replacingOccurrences(of: #"\s+$"#, with: "", options: .regularExpression)
        return "<|im_start|>system\n\(strippedSystem)<|im_end|>\n"
            + "<|im_start|>user\n\(userPrompt)<|im_end|>\n"
            + "<|im_start|>assistant\n"
    }

    public static func validateMusicTokenizer(_ tokenizer: ACETokenizer) throws -> (first: Int, last: Int) {
        guard let first = tokenizer.convertTokenToId("<|00000|>"),
              let last = tokenizer.convertTokenToId("<|32767|>")
        else {
            throw ACEMusicError.invalidConfiguration("Tokenizer does not expose <|00000|>..<|32767|> music tokens")
        }
        guard last - first + 1 == musicTokenVocab else {
            throw ACEMusicError.invalidConfiguration("Music token range is not contiguous: \(first)..\(last)")
        }
        for raw in [0, 1, 17, 1024, 32767] {
            let tok = String(format: "<|%05d|>", raw)
            guard tokenizer.convertTokenToId(tok) == first + raw else {
                throw ACEMusicError.invalidConfiguration("Music token \(tok) is not contiguous")
            }
        }
        return (first, last)
    }

    public static func stopTokenIds(_ tokenizer: ACETokenizer) -> Set<Int> {
        var ids = Set<Int>()
        if let eos = tokenizer.eosTokenId, eos >= 0 { ids.insert(eos) }
        if let imEnd = tokenizer.convertTokenToId("<|im_end|>"), imEnd >= 0 { ids.insert(imEnd) }
        return ids
    }

    public static func cotStopTokenIds(_ tokenizer: ACETokenizer) throws -> Set<Int> {
        let encoded = tokenizer.encode(text: "</think>", addSpecialTokens: false)
        guard let markerId = tokenizer.convertTokenToId("</think>"),
              encoded.count == 1,
              encoded[0] == markerId
        else {
            throw ACEMusicError.invalidConfiguration("Tokenizer must encode </think> as one exact special token")
        }
        return stopTokenIds(tokenizer).union([markerId])
    }

    public static func extractCoT(_ text: String) -> (text: String, complete: Bool) {
        let marker = "</think>"
        if let range = text.range(of: marker) {
            return (String(text[..<range.upperBound]), true)
        }
        return (text, false)
    }

    public struct CoTMetadata: Sendable, Equatable, Codable {
        public var caption: String?
        public var bpm: Double?
        public var keyscale: String?
        public var timesignature: String?
        public var duration: Double?
        public var language: String?
    }

    public static func parseCoTMetadata(_ cotText: String) throws -> CoTMetadata {
        let body = cotText
            .replacingOccurrences(of: "<think>", with: "")
            .replacingOccurrences(of: "</think>", with: "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard let parsed = try Yams.load(yaml: body) as? [String: Any] else {
            throw ACEMusicError.invalidState("CoT YAML must be a mapping")
        }
        var meta = CoTMetadata()
        meta.caption = usableCaption(parsed["caption"])
        if let v = parsed["bpm"] {
            if let d = v as? Double { meta.bpm = d }
            else if let i = v as? Int { meta.bpm = Double(i) }
            else if let s = v as? String, let d = Double(s) { meta.bpm = d }
        }
        if let ks = parsed["keyscale"] as? String {
            let trimmed = ks.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty && trimmed != "N/A" { meta.keyscale = trimmed }
        }
        if let ts = parsed["timesignature"] {
            let s = "\(ts)".trimmingCharacters(in: .whitespacesAndNewlines)
            if !s.isEmpty && s != "N/A" && s != "<null>" { meta.timesignature = s }
        }
        if let v = parsed["duration"], !(v is Bool) {
            if let d = v as? Double { meta.duration = d }
            else if let i = v as? Int { meta.duration = Double(i) }
            else if let s = v as? String, let d = Double(s) { meta.duration = d }
        }
        if let lang = parsed["language"] as? String {
            let trimmed = lang.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty && trimmed != "N/A" { meta.language = trimmed }
        }
        return meta
    }

    public static func codeGenerationBudget(durationSeconds: Double, configuredMax: Int = maxCodeNewTokens) throws -> Int {
        guard durationSeconds.isFinite, durationSeconds > 0, durationSeconds <= maxDurationSeconds else {
            throw ACEMusicError.invalidConfiguration("durationSeconds must be finite and in (0, \(maxDurationSeconds)]")
        }
        let budget = Int(floor(durationSeconds * Double(musicTokenRateHz)))
        guard budget >= 2 else {
            throw ACEMusicError.invalidConfiguration("durationSeconds must allow at least 2 music tokens")
        }
        guard budget <= configuredMax else {
            throw ACEMusicError.invalidConfiguration("duration requires \(budget) tokens > \(configuredMax)")
        }
        return budget
    }

    public static func automaticCodeGenerationBudget(
        _ meta: CoTMetadata,
        configuredMax: Int = maxCodeNewTokens
    ) throws -> (budget: Int, resolvedDuration: Double) {
        guard let rawDuration = meta.duration, rawDuration.isFinite else {
            throw ACEMusicError.invalidState("CoT duration must be a finite number")
        }
        let ceiling = min(maxDurationSeconds, Double(configuredMax) / Double(musicTokenRateHz))
        let resolved = max(minAutomaticDurationSeconds, min(rawDuration, ceiling))
        return (try codeGenerationBudget(durationSeconds: ceiling, configuredMax: configuredMax), resolved)
    }

    public static func replaceCoTDuration(in cotText: String, durationSeconds: Double) throws -> String {
        _ = try codeGenerationBudget(durationSeconds: durationSeconds)
        let formatted = formatNumber(durationSeconds)
        guard let thinkStart = cotText.range(of: "<think>")?.upperBound,
              let thinkEnd = cotText.range(of: "</think>", range: thinkStart ..< cotText.endIndex)?.lowerBound
        else {
            throw ACEMusicError.invalidState("Missing <think>...</think> span")
        }
        let body = String(cotText[thinkStart ..< thinkEnd])
        let lines = body.split(omittingEmptySubsequences: false, whereSeparator: { $0 == "\n" }).map(String.init)
        var replaced = false
        let updatedLines = lines.map { line -> String in
            if !replaced, line.range(of: #"^\s*duration\s*:"#, options: .regularExpression) != nil {
                replaced = true
                return "duration: \(formatted)"
            }
            return line
        }
        let newBody: String
        if replaced {
            newBody = updatedLines.joined(separator: "\n")
        } else {
            let trimmedEnd = body.replacingOccurrences(of: #"\s+$"#, with: "", options: .regularExpression)
            newBody = "\(trimmedEnd)\nduration: \(formatted)\n"
        }
        return String(cotText[..<thinkStart]) + newBody + String(cotText[thinkEnd...])
    }

    public static func formatNumber(_ value: Double) -> String {
        if value.isFinite, value.rounded() == value, abs(value) < 1e15 {
            return String(Int64(value))
        }
        return String(format: "%.15g", value)
    }

    public static func rawMusicTokens(from tokenIds: [Int], first: Int, last: Int) -> [Int] {
        tokenIds.compactMap { id in
            (first ... last).contains(id) ? (id - first) : nil
        }
    }
}

/// DiT text conditioning formatter (`acemusic/lm/conditions.py`).
public struct DiTCondition: Sendable, Codable {
    public var caption: String
    public var lyrics: String
    public var durationSeconds: Double
    public var bpm: Double?
    public var timesignature: String?
    public var keyscale: String?
    public var vocalLanguage: String?
    public var captionSource: String

    enum CodingKeys: String, CodingKey {
        case caption
        case lyrics
        case durationSeconds = "duration_seconds"
        case bpm
        case timesignature
        case keyscale
        case vocalLanguage = "vocal_language"
        case captionSource = "caption_source"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.caption = try c.decode(String.self, forKey: .caption)
        self.lyrics = try c.decode(String.self, forKey: .lyrics)
        self.durationSeconds = try c.decode(Double.self, forKey: .durationSeconds)
        self.bpm = try c.decodeIfPresent(Double.self, forKey: .bpm)
        self.timesignature = try c.decodeIfPresent(String.self, forKey: .timesignature)
        self.keyscale = try c.decodeIfPresent(String.self, forKey: .keyscale)
        self.vocalLanguage = try c.decodeIfPresent(String.self, forKey: .vocalLanguage)
        self.captionSource = try c.decodeIfPresent(String.self, forKey: .captionSource) ?? "cot"
    }

    public init(
        caption: String,
        lyrics: String,
        durationSeconds: Double,
        bpm: Double? = nil,
        timesignature: String? = nil,
        keyscale: String? = nil,
        vocalLanguage: String? = nil,
        captionSource: String = "cot"
    ) {
        self.caption = caption
        self.lyrics = lyrics
        self.durationSeconds = durationSeconds
        self.bpm = bpm
        self.timesignature = timesignature
        self.keyscale = keyscale
        self.vocalLanguage = vocalLanguage
        self.captionSource = captionSource
    }

    private static let instruction = "Generate audio semantic tokens based on the given conditions:"

    private static let trainingLanguages: [String] = [
        "en", "es", "pt", "ja", "fr", "ru", "ko", "de", "it", "tr", "id", "pl", "th", "hi",
        "sv", "vi", "ar", "he", "nl", "zh", "nb", "uk", "el", "tl", "fi", "hu", "cs", "hr",
        "da", "ca", "ro", "ms", "fa", "sr", "pa", "bn", "af", "ta", "az", "sk", "sw", "zu",
        "lv", "te", "bg", "lt", "kk", "is", "ur", "la",
    ]

    public static func ditLanguage(planned: String?, lyrics: String) -> String {
        let stripped = lyrics
            .replacingOccurrences(of: #"\[[^\]]*\]"#, with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if stripped.isEmpty {
            return "zxx"
        }
        if let planned {
            let first = planned.split(separator: ",").first.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) } ?? ""
            if !first.isEmpty && !["unknown", "und", "zxx", "None", "none", "null", "N/A"].contains(first) {
                return first
            }
        }
        let recognizer = NLLanguageRecognizer()
        recognizer.languageConstraints = trainingLanguages.map { NLLanguage($0) }
        recognizer.processString(stripped)
        if let dominant = recognizer.dominantLanguage {
            let code = dominant.rawValue
            if trainingLanguages.contains(code) {
                return code
            }
        }
        return "en"
    }

    private static func metaText(_ value: String?) -> String {
        guard let value else { return "N/A" }
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty || ["-1", "None", "none", "null", "N/A"].contains(trimmed) {
            return "N/A"
        }
        return trimmed
    }

    public func formatted() -> (captionPrompt: String, lyricPrompt: String) {
        let bpmText: String
        if let bpm, bpm.isFinite {
            bpmText = PromptContract.formatNumber(bpm)
        } else {
            bpmText = "N/A"
        }
        var ts = Self.metaText(timesignature)
        if ts != "N/A" {
            ts = ts.replacingOccurrences(of: "time signature", with: "").trimmingCharacters(in: .whitespacesAndNewlines)
            if ts.isEmpty { ts = "N/A" }
        }
        let ks = Self.metaText(keyscale)
        let dur = Int(ceil(durationSeconds))
        let metas = "- bpm: \(bpmText)\n- timesignature: \(ts)\n- keyscale: \(ks)\n- duration: \(dur) seconds\n"

        let captionPrompt = """
            # Instruction
            \(Self.instruction)

            # Caption
            \(caption)

            # Metas
            \(metas)<|endoftext|>

            """
        let lang = Self.ditLanguage(planned: vocalLanguage, lyrics: lyrics)
        let lyricPrompt = """
            # Languages
            \(lang)

            # Lyric
            \(lyrics)<|endoftext|>

            """
        return (captionPrompt, lyricPrompt)
    }
}

public struct StageSamplingConfig: Sendable, Codable {
    public var temperature: Float
    public var topK: Int
    public var topP: Float
    public var penalty: Float
    public var window: Int

    public init(temperature: Float, topK: Int, topP: Float, penalty: Float, window: Int) {
        self.temperature = temperature
        self.topK = topK
        self.topP = topP
        self.penalty = penalty
        self.window = window
    }

    public static let planDefault = StageSamplingConfig(temperature: 1.0, topK: 30, topP: 0.9, penalty: 1.0, window: 0)
    public static let abcDefault = StageSamplingConfig(temperature: 0.7, topK: 30, topP: 0.9, penalty: 1.005, window: 100)
    public static let musicDefault = StageSamplingConfig(temperature: 1.0, topK: 100, topP: 0.95, penalty: 1.2, window: 50)
}
