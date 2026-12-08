import AVFoundation
import CohereMetal
import Foundation

// A minimal external consumer. Real apps keep one Engine alive and feed 16 kHz mono samples.
let args = Array(CommandLine.arguments.dropFirst())
if args.isEmpty || args == ["--version"] {
    print("CohereMetal \(CohereMetalVersion.current)")
} else {
    do {
        guard args.count == 1 else { throw EngineError.invalidInput("provide one 16 kHz mono audio file") }
        let file = try AVAudioFile(forReading: URL(fileURLWithPath: args[0]))
        guard file.processingFormat.sampleRate == 16_000, file.processingFormat.channelCount == 1,
              file.length > 0, file.length <= 35 * 16_000,
              let audio = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)) else {
            throw EngineError.invalidInput("example accepts 16 kHz mono audio up to 35 seconds")
        }
        try file.read(into: audio)
        guard let channel = audio.floatChannelData?[0] else { throw EngineError.invalidInput("expected Float32 PCM") }
        let samples = Array(UnsafeBufferPointer(start: channel, count: Int(audio.frameLength)))
        let engine = try Engine(backend: .hybrid)
        let (text, timing) = try engine.transcribe(samples, mode: .verbatim)
        print(text)
        print("Core ML / Metal chunks: \(timing.coreMLChunks) / \(timing.metalChunks)")
    } catch {
        FileHandle.standardError.write(Data("\(error.localizedDescription)\n".utf8))
        exit(2)
    }
}
