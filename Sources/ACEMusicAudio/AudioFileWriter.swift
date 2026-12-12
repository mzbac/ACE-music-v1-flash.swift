import AudioToolbox
import Foundation

import ACEMusicCore

public enum AudioOutputFormat: String, Sendable, CaseIterable {
    case wav
    case flac
    case m4a

    public static func from(url: URL) throws -> AudioOutputFormat {
        switch url.pathExtension.lowercased() {
        case "wav", "wave": return .wav
        case "flac": return .flac
        case "m4a", "aac": return .m4a
        default:
            throw ACEMusicError.invalidConfiguration("Unsupported output audio extension '.\(url.pathExtension)' (supported: .flac, .wav, .m4a)")
        }
    }
}

/// Zero-dependency native Apple AudioToolbox (`ExtAudioFile`) stereo 48 kHz writer for WAV, FLAC, and M4A.
public enum AudioFileWriter {
    @discardableResult
    public static func write(
        interleavedStereo: [Float],
        to destination: URL,
        format explicitFormat: AudioOutputFormat? = nil,
        applyMastering: Bool = true
    ) throws -> (format: AudioOutputFormat, appliedGain: Float) {
        let format = try explicitFormat ?? AudioOutputFormat.from(url: destination)
        let parent = destination.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)

        let mastered: [Float]
        let gain: Float
        if applyMastering {
            (mastered, gain) = try AudioMastering.master(interleavedStereo: interleavedStereo)
        } else {
            mastered = interleavedStereo.map { min(1.0, max(-1.0, $0)) }
            gain = 1.0
        }

        let tempURL = parent.appendingPathComponent(".\(UUID().uuidString).\(destination.pathExtension)")
        defer { try? FileManager.default.removeItem(at: tempURL) }

        var clientASBD = AudioStreamBasicDescription(
            mSampleRate: Double(AudioMastering.sampleRate),
            mFormatID: kAudioFormatLinearPCM,
            mFormatFlags: kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked,
            mBytesPerPacket: 8,
            mFramesPerPacket: 1,
            mBytesPerFrame: 8,
            mChannelsPerFrame: 2,
            mBitsPerChannel: 32,
            mReserved: 0
        )

        var fileType: AudioFileTypeID
        var destASBD: AudioStreamBasicDescription

        switch format {
        case .wav:
            fileType = kAudioFileWAVEType
            destASBD = AudioStreamBasicDescription(
                mSampleRate: Double(AudioMastering.sampleRate),
                mFormatID: kAudioFormatLinearPCM,
                mFormatFlags: kLinearPCMFormatFlagIsSignedInteger | kLinearPCMFormatFlagIsPacked,
                mBytesPerPacket: 6,
                mFramesPerPacket: 1,
                mBytesPerFrame: 6,
                mChannelsPerFrame: 2,
                mBitsPerChannel: 24,
                mReserved: 0
            )
        case .flac:
            fileType = kAudioFileFLACType
            destASBD = AudioStreamBasicDescription(
                mSampleRate: Double(AudioMastering.sampleRate),
                mFormatID: kAudioFormatFLAC,
                mFormatFlags: kAppleLosslessFormatFlag_24BitSourceData,
                mBytesPerPacket: 0,
                mFramesPerPacket: 4096,
                mBytesPerFrame: 0,
                mChannelsPerFrame: 2,
                mBitsPerChannel: 0,
                mReserved: 0
            )
        case .m4a:
            fileType = kAudioFileM4AType
            destASBD = AudioStreamBasicDescription(
                mSampleRate: Double(AudioMastering.sampleRate),
                mFormatID: kAudioFormatMPEG4AAC,
                mFormatFlags: 0,
                mBytesPerPacket: 0,
                mFramesPerPacket: 1024,
                mBytesPerFrame: 0,
                mChannelsPerFrame: 2,
                mBitsPerChannel: 0,
                mReserved: 0
            )
        }

        var extFile: ExtAudioFileRef?
        var status = ExtAudioFileCreateWithURL(
            tempURL as CFURL,
            fileType,
            &destASBD,
            nil,
            AudioFileFlags.eraseFile.rawValue,
            &extFile
        )
        guard status == noErr, let extFile else {
            throw ACEMusicError.invalidState("ExtAudioFileCreateWithURL failed with OSStatus \(status)")
        }

        status = ExtAudioFileSetProperty(
            extFile,
            kExtAudioFileProperty_ClientDataFormat,
            UInt32(MemoryLayout<AudioStreamBasicDescription>.size),
            &clientASBD
        )
        guard status == noErr else {
            ExtAudioFileDispose(extFile)
            throw ACEMusicError.invalidState("ExtAudioFileSetProperty(ClientDataFormat) failed with OSStatus \(status)")
        }

        let totalFrames = mastered.count / 2
        let chunkFrames = AudioMastering.sampleRate * 2
        var writtenFrames = 0

        try mastered.withUnsafeBytes { rawBytes in
            guard let basePtr = rawBytes.baseAddress else { return }
            while writtenFrames < totalFrames {
                let count = min(chunkFrames, totalFrames - writtenFrames)
                let byteOffset = writtenFrames * 2 * MemoryLayout<Float>.size
                let chunkPtr = UnsafeMutableRawPointer(mutating: basePtr.advanced(by: byteOffset))
                var bufferList = AudioBufferList(
                    mNumberBuffers: 1,
                    mBuffers: AudioBuffer(
                        mNumberChannels: 2,
                        mDataByteSize: UInt32(count * 2 * MemoryLayout<Float>.size),
                        mData: chunkPtr
                    )
                )
                let writeStatus = ExtAudioFileWrite(extFile, UInt32(count), &bufferList)
                guard writeStatus == noErr else {
                    ExtAudioFileDispose(extFile)
                    throw ACEMusicError.invalidState("ExtAudioFileWrite failed with OSStatus \(writeStatus)")
                }
                writtenFrames += count
            }
        }

        let disposeStatus = ExtAudioFileDispose(extFile)
        guard disposeStatus == noErr else {
            throw ACEMusicError.invalidState("ExtAudioFileDispose failed with OSStatus \(disposeStatus)")
        }

        if FileManager.default.fileExists(atPath: destination.path) {
            try FileManager.default.removeItem(at: destination)
        }
        try FileManager.default.moveItem(at: tempURL, to: destination)
        return (format, gain)
    }
}
