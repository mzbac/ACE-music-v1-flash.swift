// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "ace-music-swift",
    platforms: [
        .macOS(.v15)
    ],
    products: [
        .library(name: "ACEMusicCore", targets: ["ACEMusicCore"]),
        .library(name: "ACEMusicLM", targets: ["ACEMusicLM"]),
        .library(name: "ACEMusicSynthesis", targets: ["ACEMusicSynthesis"]),
        .library(name: "ACEMusicAudio", targets: ["ACEMusicAudio"]),
        .executable(name: "acemusic-cli", targets: ["acemusic-cli"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", .upToNextMinor(from: "0.33.1")),
        .package(url: "https://github.com/ml-explore/mlx-swift-lm", .upToNextMinor(from: "3.33.0")),
        .package(url: "https://github.com/huggingface/swift-huggingface", from: "0.9.0"),
        .package(url: "https://github.com/huggingface/swift-transformers", from: "1.3.0"),
        .package(url: "https://github.com/apple/swift-argument-parser", from: "1.5.0"),
        .package(url: "https://github.com/jpsim/Yams", from: "5.1.0"),
    ],
    targets: [
        .target(
            name: "ACEMusicCore",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLXHuggingFace", package: "mlx-swift-lm"),
                .product(name: "HuggingFace", package: "swift-huggingface"),
                .product(name: "Tokenizers", package: "swift-transformers"),
                .product(name: "Yams", package: "Yams"),
            ]
        ),
        .target(
            name: "ACEMusicLM",
            dependencies: [
                "ACEMusicCore",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers"),
                .product(name: "Yams", package: "Yams"),
            ]
        ),
        .target(
            name: "ACEMusicSynthesis",
            dependencies: [
                "ACEMusicCore",
                "ACEMusicLM",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]
        ),
        .target(
            name: "ACEMusicAudio",
            dependencies: [
                "ACEMusicCore",
                .product(name: "MLX", package: "mlx-swift"),
            ],
            linkerSettings: [
                .linkedFramework("AVFoundation"),
                .linkedFramework("AudioToolbox"),
                .linkedFramework("Accelerate"),
            ]
        ),
        .executableTarget(
            name: "acemusic-cli",
            dependencies: [
                "ACEMusicCore",
                "ACEMusicLM",
                "ACEMusicSynthesis",
                "ACEMusicAudio",
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
                .product(name: "MLX", package: "mlx-swift"),
            ]
        ),
        .testTarget(
            name: "ACEMusicTests",
            dependencies: [
                "ACEMusicCore",
                "ACEMusicLM",
                "ACEMusicSynthesis",
                "ACEMusicAudio",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
            ]
        ),
    ]
)
