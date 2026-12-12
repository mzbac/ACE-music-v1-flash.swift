import Foundation
import MLX

/// Inverse STFT overlap-add on the Apple GPU (4096-point Hann window, hop 480, centered).
/// Port of `acemusic/backend/mlx/istft.py`.
public enum DecoderISTFT {
    public static let fftSize = 4096
    public static let hopSize = 480

    private static let overlapAddKernel: MLXFast.MLXFastKernel = {
        MLXFast.metalKernel(
            name: "decoder_istft_overlap_add",
            inputNames: ["frames", "window"],
            outputNames: ["audio"],
            source: """
                uint index = thread_position_in_grid.x;
                if (index >= CHANNELS * SAMPLES) return;
                uint channel = index / SAMPLES;
                int sample = int(index % SAMPLES) + FFT_SIZE / 2;
                int first = max(0, (sample - FFT_SIZE + HOP_SIZE) / HOP_SIZE);
                int last = min(FRAMES - 1, sample / HOP_SIZE);
                float signal = 0.0f;
                float norm = 0.0f;
                for (int frame = first; frame <= last; ++frame) {
                    int offset = sample - frame * HOP_SIZE;
                    float w = window[offset];
                    signal += frames[(channel * FRAMES + frame) * FFT_SIZE + offset] * w;
                    norm += w * w;
                }
                audio[index] = signal / norm;
            """
        )
    }()

    private nonisolated(unsafe) static let hannWindow: MLXArray = {
        let samples = MLXArray(0 ..< fftSize).asType(.float32)
        let w = Float(0.5) - Float(0.5) * cos(samples * Float(2.0 * Double.pi / Double(fftSize)))
        eval(w)
        return w
    }()

    /// Windowed overlap-add of IRFFT frames `[channels, frames, fftSize]` -> `[channels, samples]`.
    public static func overlapAdd(frames: MLXArray, samples: Int) -> MLXArray {
        let channels = frames.dim(0)
        let time = frames.dim(1)
        let total = channels * samples
        guard total > 0 else {
            return MLXArray.zeros([channels, samples], dtype: .float32)
        }
        return overlapAddKernel(
            [frames, hannWindow],
            template: [
                ("CHANNELS", channels),
                ("SAMPLES", samples),
                ("FRAMES", time),
                ("FFT_SIZE", fftSize),
                ("HOP_SIZE", hopSize),
            ],
            grid: (total, 1, 1),
            threadGroup: (min(256, total), 1, 1),
            outputShapes: [[channels, samples]],
            outputDTypes: [.float32],
            stream: .gpu
        )[0]
    }
}
