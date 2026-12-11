import AVFoundation
import CohereMetal
import Foundation

let usage = """
cohere-metal \(CohereMetalVersion.current): Cohere Transcribe 2.0 Nano on Metal or hybrid Core ML + Metal.

  cohere-metal --version | --help
  cohere-metal validate-model     checks exported model metadata, storage and vocabulary without GPU

  cohere-metal transcribe [--verbatim] [--timing] <audio>...
      Prints the transcript of each file (any format macOS can read: wav, m4a, mp3, flac, ...).
      --verbatim keeps fillers and false starts; the default is clean text.
  cohere-metal eval --manifest m.jsonl --out r.jsonl [--verbatim]
      Transcribes every clip in a manifest ({"id", "wav"} per line) and writes {"id", "hyp", "proc_s"} per line,
      plus r.jsonl.meta.json. Used by bench/librispeech.sh.
  cohere-metal bench <audio> [n]       times n runs of one file (default 20)
  cohere-metal profile <audio>         GPU time per kernel (one compute pass each, so slower than a real run)

Developer probes: gemmbench, gemvbench, stepbench [cfg...], idlebench <audio> [gap s] [n] (see main.swift).
Global options: --backend metal|hybrid (default metal), --coreml-units ane|gpu|all|cpu (default ane).
--experimental-coreml permits unqualified encoder buckets/precision for diagnostics only.
--decoder-prenorm enables experimental normalized INT4 decoder prepass (off by default).
Set COHERE_COREML_DIR to the exported encoder packages (default <weights>/coreml).
The model is read from ~/.cache/cohere-metal/nano, or $COHERE_METAL_DIR (make it with tools/export.py).
"""

// MARK: - Audio I/O

/// Reads any audio file macOS can decode as 16 kHz mono float samples.
func readAudio(_ path: String) throws -> [Float] {
    let file = try AVAudioFile(forReading: URL(fileURLWithPath: path))
    guard file.processingFormat.sampleRate > 0 else {
        throw EngineError.invalidInput("invalid audio sample rate for \(path)")
    }
    guard let target = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false),
          let converter = AVAudioConverter(from: file.processingFormat, to: target) else {
        throw EngineError.invalidInput("cannot convert \(path) to 16 kHz mono")
    }
    let inCapacity: AVAudioFrameCount = 1 << 16
    guard let input = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: inCapacity) else {
        throw EngineError.resourceFailure("could not allocate audio input buffer")
    }
    var samples: [Float] = []
    if file.length > 0 {
        samples.reserveCapacity(Int(Double(file.length) * 16000 / file.processingFormat.sampleRate) + 16)
    }
    var finished = false
    while true {
        guard let out = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: inCapacity) else {
            throw EngineError.resourceFailure("could not allocate audio output buffer")
        }
        var error: NSError?
        var readError: Error?
        let status = converter.convert(to: out, error: &error) { _, outStatus in
            // AVAudioFile can throw when a compressed stream is read again at EOF.
            // Treat a known end position as normal completion, not a read failure.
            if finished || file.framePosition >= file.length {
                finished = true; outStatus.pointee = .endOfStream; return nil
            }
            do {
                try file.read(into: input, frameCount: inCapacity)
            } catch {
                if file.framePosition < file.length { readError = error }
                finished = true; outStatus.pointee = .endOfStream; return nil
            }
            if input.frameLength == 0 { finished = true; outStatus.pointee = .endOfStream; return nil }
            outStatus.pointee = .haveData
            return input
        }
        if let readError { throw readError }
        if let error { throw error }
        guard status != .error else { throw EngineError.invalidInput("audio conversion failed for \(path)") }
        if out.frameLength > 0, let channel = out.floatChannelData?[0] {
            samples.append(contentsOf: UnsafeBufferPointer(start: channel, count: Int(out.frameLength)))
        }
        if status == .endOfStream { break }
    }
    return samples
}

// MARK: - CLI helpers

func chipName() -> String {
    var size = 0
    sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0)
    var buf = [CChar](repeating: 0, count: max(size, 1))
    sysctlbyname("machdep.cpu.brand_string", &buf, &size, nil, 0)
    return String(cString: buf)
}

func writeStderr(_ message: String) {
    FileHandle.standardError.write(Data((message + "\n").utf8))
}

func fail(_ message: String) -> Never {
    writeStderr(message)
    exit(2)
}

// MARK: - Option parsing

var args = Array(CommandLine.arguments.dropFirst())
if args == ["--version"] || args == ["-V"] {
    print("cohere-metal-coreml \(CohereMetalVersion.current)")
    exit(0)
}
if args.isEmpty || args == ["--help"] || args == ["-h"] { print(usage); exit(0) }

func takeOption(_ name: String, default fallback: String) -> String {
    let indices = args.indices.filter { args[$0] == name }
    guard !indices.isEmpty else { return fallback }
    guard indices.count == 1, let i = indices.first else { fail("duplicate option \(name)") }
    guard i + 1 < args.count, !args[i + 1].hasPrefix("--") else { fail("missing value for \(name)") }
    let value = args[i + 1]
    args.removeSubrange(i...i + 1)
    return value
}
func takeFlag(_ name: String) -> Bool {
    let count = args.filter { $0 == name }.count
    guard count <= 1 else { fail("duplicate flag \(name)") }
    args.removeAll { $0 == name }
    return count == 1
}
func positiveCount(_ value: String, label: String) -> Int {
    guard let n = Int(value), n > 0 else { fail("\(label) must be a positive integer") }
    return n
}
func nonnegativeSeconds(_ value: String, label: String) -> Double {
    guard let n = Double(value), n.isFinite, n >= 0 else { fail("\(label) must be finite and nonnegative") }
    return n
}
func roles(_ value: String) -> Set<Engine.Role> {
    if value == "all" { return Set(Engine.Role.allCases) }
    if value == "none" { return [] }
    let names = value.split(separator: ",", omittingEmptySubsequences: false)
    let roles = names.compactMap { Engine.Role(rawValue: String($0)) }
    guard !names.isEmpty, roles.count == names.count, Set(roles).count == roles.count else {
        fail("invalid or duplicate decoder role in \(value)")
    }
    return Set(roles)
}
guard let backend = Engine.EncoderBackend(rawValue: takeOption("--backend", default: "metal")) else { fail("invalid backend") }
guard let units = Engine.CoreMLUnits(rawValue: takeOption("--coreml-units", default: "ane")) else { fail("invalid Core ML compute units") }
let experimental = takeFlag("--experimental-coreml")
let decoderPreNorm = takeFlag("--decoder-prenorm")
if decoderPreNorm && !["transcribe", "eval", "bench", "profile", "stepbench", "idlebench"].contains(args.first ?? "") {
    fail("--decoder-prenorm is only supported by inference commands")
}
if experimental && backend != .hybrid { fail("--experimental-coreml requires --backend hybrid") }
let coreMLDir = ProcessInfo.processInfo.environment["COHERE_COREML_DIR"].flatMap { $0.isEmpty ? nil : URL(fileURLWithPath: $0) }
let mode: Engine.Mode = takeFlag("--verbatim") ? .verbatim : .clean
let showTiming = takeFlag("--timing")
if showTiming && args.first != "transcribe" { fail("--timing is only supported by transcribe") }
let int4 = roles(ProcessInfo.processInfo.environment["COHERE_METAL_INT4"] ?? "all")
func makeEngine() throws -> Engine {
    try Engine(int4: int4, backend: backend, coreMLDirectory: coreMLDir, coreMLUnits: units, allowExperimentalCoreML: experimental, decoderPreNormalization: decoderPreNorm)
}

// MARK: - Commands

do {
    switch args.first {
    case "validate-model":
        guard args.count == 1, backend == .metal else { fail(usage) }
        try Model.validateExport()
        print("Model export structure and tokenizer OK (no numerical or Core ML validation)")

    case "transcribe":
        let files = args.dropFirst()
        guard !files.isEmpty, files.allSatisfy({ !$0.hasPrefix("--") }) else { fail(usage) }
        let engine = try makeEngine()
        for path in files {
            let audio = try readAudio(path)
            let (text, t) = try engine.transcribe(audio, mode: mode)
            print(files.count > 1 ? "\(path): \(text)" : text)
            if showTiming {
                writeStderr(String(format: "  %.1f s of audio in %.1f ms (encoder %.1f, decoder %.1f; %d tokens, Core ML %.1f ms, hybrid/Metal chunks %d/%d)",
                                   Double(audio.count) / 16000, t.total * 1000, t.encoder * 1000, t.decoder * 1000, t.tokens, t.coreMLSeconds * 1000, t.coreMLChunks, t.metalChunks))
            }
        }

    case "bench":
        guard (2...3).contains(args.count), !args[1].hasPrefix("--") else { fail(usage) }
        let n = args.count == 3 ? positiveCount(args[2], label: "benchmark count") : 20
        let audio = try readAudio(args[1])
        let engine = try makeEngine()
        _ = try engine.transcribe(audio, mode: mode)
        var totals: [Double] = [], encoders: [Double] = [], decoders: [Double] = [], coreMLTimes: [Double] = []
        var last = Engine.Timing()
        for _ in 0..<n {
            let start = DispatchTime.now().uptimeNanoseconds
            let (_, t) = try engine.transcribe(audio, mode: mode)
            totals.append(Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6)
            encoders.append(t.encoder * 1000); decoders.append(t.decoder * 1000); coreMLTimes.append(t.coreMLSeconds * 1000)
            last = t
        }
        func median(_ values: [Double]) -> Double {
            let sorted = values.sorted(), mid = values.count / 2
            return values.count.isMultiple(of: 2) ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid]
        }
        print(String(format: "%.1f s audio, %d warm runs: p50 %.2f ms, min %.2f ms (encoder median %.2f, decoder median %.2f; Core ML median %.2f ms; %d tokens, hybrid/Metal chunks %d/%d)",
                     Double(audio.count) / 16000, n, median(totals), totals.min()!, median(encoders), median(decoders),
                     median(coreMLTimes), last.tokens, last.coreMLChunks, last.metalChunks))

    case "eval":
        let manifest = takeOption("--manifest", default: ""), outPath = takeOption("--out", default: "")
        guard !manifest.isEmpty, !outPath.isEmpty, args.count == 1 else { fail(usage) }
        let metaPath = outPath + ".meta.json"
        guard !FileManager.default.fileExists(atPath: outPath), !FileManager.default.fileExists(atPath: metaPath) else {
            fail("refusing to overwrite evaluation output or metadata: \(outPath)")
        }
        var ids = Set<String>()
        let clips: [[String: Any]] = try String(contentsOfFile: manifest, encoding: .utf8).split(separator: "\n").map {
            guard let row = try JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any],
                  let id = row["id"] as? String, !id.isEmpty, ids.insert(id).inserted,
                  let wav = row["wav"] as? String, !wav.isEmpty else {
                throw EngineError.invalidInput("manifest needs unique nonempty id and wav fields")
            }
            if let duration = row["dur"] {
                let isBoolean = CFGetTypeID(duration as CFTypeRef) == CFBooleanGetTypeID()
                if isBoolean || (duration as? Double).map({ !$0.isFinite || $0 < 0 }) ?? true {
                    throw EngineError.invalidInput("manifest duration must be nonnegative and finite")
                }
            }
            return row
        }
        guard !clips.isEmpty else { fail("empty evaluation manifest") }
        let t0 = Date()
        let engine = try makeEngine()
        let loadS = Date().timeIntervalSince(t0)
        print(String(format: "model loaded in %.2f s", loadS))
        // Warm up the shortest and longest clip (both Core ML buckets in the pilot).
        let byDuration = clips.sorted { ($0["dur"] as? Double ?? 0) < ($1["dur"] as? Double ?? 0) }
        if let shortest = byDuration.first, let wav = shortest["wav"] as? String {
            _ = try engine.transcribe(try readAudio(wav), mode: mode)
        }
        if let longest = byDuration.last, let wav = longest["wav"] as? String, wav != byDuration.first?["wav"] as? String {
            _ = try engine.transcribe(try readAudio(wav), mode: mode)
        }
        let outputURL = URL(fileURLWithPath: outPath)
        try Data().write(to: outputURL, options: .withoutOverwriting)
        let out = try FileHandle(forWritingTo: outputURL)
        defer { try? out.close() }
        var failed = 0
        var audioS = 0.0, procS = 0.0
        for (n, clip) in clips.enumerated() {
            let id = clip["id"] as? String ?? ""
            var row: [String: Any] = ["id": id]
            do {
                let audio = try readAudio(clip["wav"] as? String ?? "")
                let start = DispatchTime.now().uptimeNanoseconds
                let (text, timing) = try engine.transcribe(audio, mode: mode)
                let s = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
                row["hyp"] = text
                row["proc_s"] = s
                row["dur"] = Double(audio.count) / 16000
                row["coreml_chunks"] = timing.coreMLChunks
                row["metal_chunks"] = timing.metalChunks
                row["coreml_s"] = timing.coreMLSeconds
                row["encoder_s"] = timing.encoder
                row["decoder_s"] = timing.decoder
                audioS += Double(audio.count) / 16000
                procS += s
            } catch {
                failed += 1
                row["error"] = String(describing: error)
            }
            try out.write(contentsOf: JSONSerialization.data(withJSONObject: row))
            try out.write(contentsOf: Data([0x0A]))
            if (n + 1) % 100 == 0 || n + 1 == clips.count { print("\(n + 1)/\(clips.count) done") }
        }
        try out.close()
        let meta: [String: Any] = [
            "engine": "cohere-metal", "version": CohereMetalVersion.current, "backend": backend.rawValue, "coreml_units": units.rawValue, "experimental_coreml": experimental, "model": engine.model.config.model, "mode": mode.rawValue,
            "int4": int4.count == Engine.Role.allCases.count ? "all" : int4.map(\.rawValue).sorted().joined(separator: ","),
            "decoder_prenorm": decoderPreNorm, "load_s": loadS, "clips": clips.count, "failed": failed, "audio_s": audioS, "proc_s": procS,
            "chip": chipName(), "macos": ProcessInfo.processInfo.operatingSystemVersionString,
            "timing": "wall clock around Engine.transcribe on 16 kHz samples in memory (features + Metal/Core ML encoder + Metal decoder + detokenize)",
        ]
        try JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted, .sortedKeys]).write(to: URL(fileURLWithPath: metaPath), options: .withoutOverwriting)
        print(String(format: "%.0f s of audio in %.1f s: %.0fx real time", audioS, procS, audioS / max(procS, 1e-9)))
        if failed > 0 { fail("\(failed) evaluation clips failed; partial results retained at \(outPath)") }

    case "profile":
        guard backend == .metal else { fail("GPU kernel profile only supports --backend metal") }
        guard args.count == 2 else { fail(usage) }
        let engine = try makeEngine()
        let audio = try readAudio(args[1])
        _ = try engine.transcribe(audio, mode: mode)
        _ = try engine.transcribe(audio, mode: mode)
        guard let profiler = Profiler(device: engine.device) else { fail("no GPU timestamps on this device") }
        engine.profiler = profiler
        let (_, t) = try engine.transcribe(audio, mode: mode)
        let rows = profiler.report()
        let total = rows.reduce(0) { $0 + $1.1 }
        print(String(format: "%.1f s audio, %d tokens: GPU busy %.2f ms (profiled run, wall %.2f ms)", Double(audio.count) / 16000, t.tokens,
                     total / 1000, t.total * 1000))
        for (name, us, n) in rows.prefix(30) {
            print(String(format: "  %-34@ %8.1f µs  %5.1f%%  x%d", name as NSString, us, us / total * 100, n))
        }

    case "gemmbench":
        guard args.count == 1, backend == .metal else { fail(usage) }
        // Checks and times the sequence matrix multiply (encoder) for each tile and shape.
        let gpu = try GPU()
        for M in [65, 138, 397] {
            for (N, K, epi) in [(2304, 768, Int32(1)), (768, 2304, 4), (2304, 768, 0), (768, 768, 2), (768, 768, 4), (768, 768, 5)] {
                try GemmProbe.run(gpu: gpu, M: M, N: N, K: K, epi: epi)
            }
        }

    case "gemvbench":
        guard args.count == 1, backend == .metal else { fail(usage) }
        // Times the int8 matrix-vector kernel (decoder) for each rows-per-simdgroup.
        let gpu = try GPU()
        for (N, K, paired) in [(1024, 1024, false), (2048, 1024, false), (3072, 1024, true), (1024, 3072, false), (16384, 1024, false), (32768, 1024, false), (98304, 1024, false)] {
            try GemvProbe.run(gpu: gpu, N: N, K: K, paired: paired)
        }

    case "stepbench":
        guard backend == .metal else { fail("stepbench only supports Metal") }
        // stepbench [config...]: GPU time per decoder step. Each config is "<int4 roles, all or none>/<role=rows,...>";
        // rounds are interleaved and the best kept.
        let configs = args.count > 1 ? Array(args.dropFirst()) : ["none/", "all/"]
        let engines = try configs.map { c -> Engine in
            let parts = c.split(separator: "/", omittingEmptySubsequences: false).map(String.init)
            guard (1...2).contains(parts.count), !parts[0].isEmpty else { fail("invalid stepbench configuration") }
            let four = roles(parts[0])
            var rows: [Engine.Role: Int] = [:]
            for kv in (parts.count > 1 ? parts[1] : "").split(separator: ",") {
                let p = kv.split(separator: "=")
                guard p.count == 2, let r = Engine.Role(rawValue: String(p[0])), let n = Int(p[1]),
                      [1, 2, 4, 8].contains(n), rows[r] == nil else { fail("invalid stepbench row option \(kv)") }
                rows[r] = n
            }
            return try Engine(int4: four, rows: rows, decoderPreNormalization: decoderPreNorm)
        }
        var best = [Double](repeating: .infinity, count: engines.count), idle = best
        for _ in 0..<8 {
            for (i, e) in engines.enumerated() {
                best[i] = min(best[i], try e.stepCost(steps: 60, S: 138, idle: false))
                idle[i] = min(idle[i], try e.stepCost(steps: 60, S: 138, idle: true))
            }
        }
        for (i, c) in configs.enumerated() {
            print(String(format: "%-40@ step %.1f µs (idle %.1f µs)", c as NSString, best[i] * 1000, idle[i] * 1000))
        }

    case "idlebench":
        // First run after each idle gap, with optional COHERE_HEARTBEAT milliseconds of silence refreshes.
        guard (2...4).contains(args.count), !args[1].hasPrefix("--") else { fail(usage) }
        let gap = args.count > 2 ? nonnegativeSeconds(args[2], label: "idle gap") : 5
        let n = args.count > 3 ? positiveCount(args[3], label: "idle benchmark count") : 6
        let beat = nonnegativeSeconds(ProcessInfo.processInfo.environment["COHERE_HEARTBEAT"] ?? "0", label: "heartbeat milliseconds") / 1000
        let audio = try readAudio(args[1])
        let engine = try makeEngine()
        _ = try engine.transcribe(audio, mode: mode)
        let silence = [Float](repeating: 0, count: 16000)
        for _ in 0..<n {
            if beat > 0 {
                let until = Date().addingTimeInterval(gap)
                while Date() < until {
                    _ = try engine.transcribe(silence)
                    Thread.sleep(forTimeInterval: beat)
                }
            } else {
                Thread.sleep(forTimeInterval: gap)
            }
            let start = DispatchTime.now().uptimeNanoseconds
            let (_, t) = try engine.transcribe(audio, mode: mode)
            let wall = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
            print(String(format: "after %.1f s idle: wall %.1f ms (encoder %.1f, decoder %.1f)", gap, wall * 1000,
                         t.encoder * 1000, t.decoder * 1000))
        }

    default:
        fail(usage)
    }
} catch {
    fail("error: \(error.localizedDescription)")
}
