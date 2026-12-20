# ACE-Music-V1-Flash (Swift MLX)

Pure Swift / [`mlx-swift`](https://github.com/ml-explore/mlx-swift) port of [**ACE-Music/ACE-Music-V1-Flash**](https://github.com/ACE-Music/ACE-Music-V1-Flash) for Apple Silicon, packaged as a standalone single-file CLI binary (`acemusic-cli`).

## Features

- **Looped Qwen3.5-2B LM (`ACEMusicLM`)**: 8–8–8 prelude / recurrent / coda loop (`--loop-depth 1|2|3`, default `2`), orthogonal state injection, constrained Plan → optional ABC Score (`--abc`) → 25 Hz Music Token stage machine, and **DSpark** speculative decoding.
- **2B DiT & Spectral Audio Decoder (`ACEMusicSynthesis`)**: compiled flow-matching DiT with 1D RoPE, bidirectional GatedDeltaNet + refiner layers, AB3 / Euler ODE solvers, APG/CFG guidance, and 48 kHz stereo spectral convolution + iSTFT decoder.
- **Overlapped Streaming Pipeline (`acemusic-cli`)**: concurrent LM & Audio GPU streams (`Stream.withNewDefaultStream`), 768-frame sliding windows (`--fixed-window` / `--no-fixed-window`, `--redo 12|16|32`), and BS.1770 −16 LUFS mastered 4x oversampled audio output.
- **Zero External C Audio Libraries (`ACEMusicAudio`)**: native Apple `AudioToolbox` (`ExtAudioFile`) writer for `.flac`, `.wav`, and `.m4a`, plus live `AVAudioEngine` playback (`--play`).
- **True Single-Binary Packaging**: embeds `mlx.metallib` in Mach-O `__DATA,__mlx_metallib` via `./Scripts/package-single-binary.sh` and self-extracts on startup before initializing Metal.

## Requirements

- macOS 15+ on Apple Silicon
- Xcode 16+ (with Metal toolchain for building `mlx.metallib`)
- ~13 GB disk space for downloaded model weights (`lm/`, `dit/`, `decoder/`, `drafter/`)

## Package Architecture

| Target | Responsibility |
| --- | --- |
| `ACEMusicCore` | Model configs, Hugging Face / ModelScope selective downloader, tokenizers, `MetallibBootstrap`, sliding-window `SongTimeline`, 200 built-in `ExamplesCatalog` prompts |
| `ACEMusicLM` | `FlashLoopedLM`, custom `exactGatedDeltaUpdate` Metal kernel, `StageMachine`, `DSparkDrafter` |
| `ACEMusicSynthesis` | Compiled `AceMusicFlashDiT`, `AB3Solver`, `AceMusicFlashAudioDecoder`, `ISTFT` |
| `ACEMusicAudio` | `AudioMastering` (BS.1770 LUFS + 4x oversampled soft-clip via Accelerate), `AudioFileWriter`, `LiveAudioStreamer` |
| `acemusic-cli` | Standalone CLI (`run`, `download`, `examples`, `verify-parity`) |

## Build & Packaging

### Build Standalone Single-File Release Binary

```sh
./Scripts/package-single-binary.sh
```

This compiles the required MLX Metal kernels into `.build/mlx.metallib` and links `.build/out/Products/Release/acemusic-cli` with `__DATA,__mlx_metallib` embedded, so the binary runs standalone without external bundles.

### Standard SwiftPM Build & Tests

```sh
swift build -c release
swift test
```

## Usage

### 1. Download Weights

```sh
# Hugging Face (default) or --source modelscope
.build/out/Products/Release/acemusic-cli download --models ./models
```

Optional environment variables: `HF_TOKEN`, `HF_ENDPOINT`, `MODELSCOPE_API_TOKEN`, `ACEMUSIC_MODELS_DIR`.

### 2. Generate Music

```sh
# Built-in model card example (48s stereo 48 kHz FLAC with ABC score)
.build/out/Products/Release/acemusic-cli run \
  --example 009 --abc --duration 48 --seed 42 \
  --models ./models -o example_009.flac

# Fast 4-bit LM + drafter mode
.build/out/Products/Release/acemusic-cli run \
  --example 009 --abc --duration 48 --quantize 4bit \
  --models ./models -o example_009_4bit.flac

# Custom caption and lyrics with live playback
.build/out/Products/Release/acemusic-cli run \
  --caption "Warm acoustic piano trio with upright bass and brushed drums" \
  --lyrics "[Instrumental]" \
  --quantize 4bit --play --models ./models -o trio.wav

# List the 200 built-in example prompts
.build/out/Products/Release/acemusic-cli examples
```

Key options:
- `--quantize none|8bit|4bit`: LM and DSpark drafter precision (`none` = BF16 default, `4bit` for faster generation and lower RAM).
- `--dit-text-quantize 4bit|8bit|none`: DiT prompt/lyric encoder quantization (default `4bit`).
- `--fixed-window` / `--no-fixed-window`: Use 768-frame fixed windows (default on for file export, off with `--play`).
- `--serial`: Disable overlapped LM/Audio GPU execution.
- `--full-context`: Render the whole song in one DiT pass at the end.
- `--no-drafter`: Disable DSpark speculative decoding.

## Numerical Parity & Performance

Verified against the upstream Python MLX backend (`ACE-Music/ACE-Music-V1-Flash`) on Apple Silicon:

- **Gate 1 (Looped LM logits, `[1, 64]` real weights):** `maxAbsDiff = 0` at `loop_depth = 1, 2, 3`.
- **Gate 2 (2B DiT flow matching):** `35.02 dB` SNR (1-step Euler) / `39.23 dB` SNR (15-step AB3 ODE).
- **Gate 3 (Spectral Audio Decoder + iSTFT, FP16):** `47.35 dB` SNR at 48 kHz stereo.
- **Gate 4 (End-to-End 48.0 s `--example 009 --abc --seed 42`, cold start → 48 kHz 24-bit stereo FLAC):**
  - `--quantize 4bit`: **35.72 s** total (**1.34× real-time**; Official Python MLX `--bits 4`: `36.13 s`)
  - `--quantize none` (BF16): **44.52 s** total (**1.08× real-time**; Official Python MLX `--bits 16`: `56.0 s`)

To regenerate parity fixtures from a local upstream checkout and run `verify-parity`:

```sh
python Scripts/dump_parity_fixtures.py --mode synthetic --out Tests/Fixtures/synthetic --upstream /path/to/ACE-Music-V1-Flash
python Scripts/dump_parity_fixtures.py --mode full --models ./models --out Tests/Fixtures/full --upstream /path/to/ACE-Music-V1-Flash
.build/out/Products/Release/acemusic-cli verify-parity --fixtures Tests/Fixtures/full --models ./models --json
```

## License & Acknowledgements

- [MITNC-1.0](LICENSE) applies only to original code and documentation by Anchen Li. The upstream ACE-Music implementation retains its original terms. Model weights and fixtures are excluded. Third-party materials remain subject to their own terms. See [LICENSE-APACHE](LICENSE-APACHE) for the original Apache-2.0 terms and notices.
- Derived from [**ACE-Music/ACE-Music-V1-Flash**](https://github.com/ACE-Music/ACE-Music-V1-Flash) (Qwen3.5 looped transformer, DSpark speculative drafter, 2B DiT, and convolutional spectral audio decoder).
- Downloaded model weights are subject to the [ACE Music v1 Flash Community License Agreement](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE).
