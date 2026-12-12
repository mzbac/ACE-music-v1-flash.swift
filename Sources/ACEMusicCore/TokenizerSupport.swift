import Foundation
import Tokenizers

/// Protocol-backed wrapper around `Tokenizers.Tokenizer` for both LM and DiT tokenizers.
public final class ACETokenizer: @unchecked Sendable {
    private let upstream: any Tokenizers.Tokenizer

    private init(_ upstream: any Tokenizers.Tokenizer) {
        self.upstream = upstream
    }

    public static func load(from directory: URL) async throws -> ACETokenizer {
        let upstream = try await AutoTokenizer.from(modelFolder: directory)
        return ACETokenizer(upstream)
    }

    public func encode(text: String, addSpecialTokens: Bool = false) -> [Int] {
        upstream.encode(text: text, addSpecialTokens: addSpecialTokens)
    }

    public func decode(tokenIds: [Int], skipSpecialTokens: Bool = false) -> String {
        upstream.decode(tokens: tokenIds, skipSpecialTokens: skipSpecialTokens)
    }

    public func convertTokenToId(_ token: String) -> Int? {
        upstream.convertTokenToId(token)
    }

    public func convertIdToToken(_ id: Int) -> String? {
        upstream.convertIdToToken(id)
    }

    public var eosToken: String? { upstream.eosToken }

    public var eosTokenId: Int? {
        guard let eosToken else { return nil }
        return convertTokenToId(eosToken)
    }
}
