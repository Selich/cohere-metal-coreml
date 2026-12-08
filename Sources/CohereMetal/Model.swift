import Foundation
import Metal

/// The exported model (tools/export.py): weights mapped straight from disk into one GPU buffer, plus the config.
public final class Model {
    public struct Config: Decodable {
        struct Mel: Decodable {
            let n_fft, hop, win, bins: Int
            let preemphasis, log_guard, norm_eps, max_clip_s, overlap_s: Double
            let min_energy_window: Int
        }
        struct Encoder: Decodable {
            let layers, dim, heads, ffn, conv_kernel: Int
            let eps, rope_theta: Double
        }
        struct Decoder: Decodable {
            let layers, dim, heads, kv_heads, head_dim, ffn, vocab, max_positions: Int
            let eps, rope_theta: Double
        }
        public let model: String
        let mel: Mel
        let encoder: Encoder
        let decoder: Decoder
        let eos: Int
        let max_length: Int
        let prompts: [String: [Int]]
    }

    struct Entry: Decodable {
        let offset: Int
        let shape: [Int]
        let dtype: String
    }

    struct Index: Decodable {
        let config: Config
        let tensors: [String: Entry]
    }

    public let config: Config
    let buffer: MTLBuffer
    let entries: [String: Entry]
    private let mapping: UnsafeMutableRawPointer
    private let mappedLength: Int
    public let folder: URL

    public static var defaultFolder: URL {
        if let env = ProcessInfo.processInfo.environment["COHERE_METAL_DIR"], !env.isEmpty {
            return URL(fileURLWithPath: env, isDirectory: true)
        }
        return FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".cache/cohere-metal/nano", isDirectory: true)
    }

    /// The kernels implement the Nano tensor layout, not an arbitrary exported architecture.
    /// Validate before mapping weights or allocating GPU buffers; the hot path can then use fixed shapes.
    static func validate(_ index: Index, length: Int) throws {
        let c = index.config, m = c.mel, e = c.encoder, d = c.decoder
        guard length > 0, length % Int(getpagesize()) == 0 else {
            throw EngineError.badModel("weights.bin must be nonempty and page-aligned")
        }
        guard m.n_fft == 512, m.hop == 160, m.win == 400, m.bins == 128,
              m.max_clip_s.isFinite, m.max_clip_s > 0, m.max_clip_s <= Engine.maxClipSeconds,
              m.overlap_s >= 0, m.overlap_s < m.max_clip_s, m.min_energy_window > 0,
              m.min_energy_window <= Int(m.max_clip_s * 16000),
              m.preemphasis.isFinite, m.log_guard.isFinite, m.log_guard > 0,
              m.norm_eps.isFinite, m.norm_eps > 0 else {
            throw EngineError.badModel("unsupported mel configuration")
        }
        guard e.layers == 24, e.dim == 768, e.heads == 8, e.ffn == 2304, e.conv_kernel == 9,
              e.eps.isFinite, e.eps > 0, e.rope_theta.isFinite, e.rope_theta > 0,
              d.layers == 4, d.dim == 1024, d.heads == 8, d.kv_heads == 4, d.head_dim == 128,
              d.ffn == 3072, d.vocab == 16384, d.max_positions == 4096,
              d.eps.isFinite, d.eps > 0, d.rope_theta.isFinite, d.rope_theta > 0,
              (1...d.max_positions).contains(c.max_length), (0..<d.vocab).contains(c.eos) else {
            throw EngineError.badModel("unsupported Nano encoder/decoder configuration")
        }
        for mode in ["clean", "verbatim"] {
            guard let prompt = c.prompts[mode], !prompt.isEmpty, prompt.count <= Engine.maxRows,
                  prompt.count < c.max_length, prompt.allSatisfy({ (0..<d.vocab).contains($0) }) else {
                throw EngineError.badModel("invalid \(mode) prompt")
            }
        }

        func expect(_ name: String, _ shape: [Int], _ dtype: String) throws {
            guard let entry = index.tensors[name], entry.shape == shape, entry.dtype == dtype else {
                throw EngineError.badModel("missing or invalid tensor \(name) (expected \(shape), \(dtype))")
            }
        }
        try expect("mel.filters", [128, 257], "f32")
        try expect("mel.window", [400], "f32")
        for name in ["conv0", "dw1", "dw2"] {
            try expect("sub.\(name).w", [256, 9], "f32")
            try expect("sub.\(name).b", [256], "f32")
        }
        for name in ["pw1", "pw2"] {
            try expect("sub.\(name).w", [256, 256], "f16")
            try expect("sub.\(name).b", [256], "f32")
        }
        try expect("sub.out.w", [e.dim, 4096], "f16")
        try expect("sub.out.b", [e.dim], "f32")
        for i in 0..<e.layers {
            let prefix = "enc.\(i).", D = e.dim, F = e.ffn
            for ff in ["ff1", "ff2"] {
                try expect(prefix + ff + ".gu.w", [2 * F, D], "f16")
                try expect(prefix + ff + ".gu.b", [2 * F], "f32")
                try expect(prefix + ff + ".down.w", [D, F], "f16")
                try expect(prefix + ff + ".down.b", [D], "f32")
            }
            try expect(prefix + "attn.qkv.w", [3 * D, D], "f16")
            try expect(prefix + "attn.o.w", [D, D], "f16")
            try expect(prefix + "attn.o.b", [D], "f32")
            for name in ["attn.qn", "attn.kn"] { try expect(prefix + name, [D / e.heads], "f32") }
            try expect(prefix + "conv.pw1.w", [2 * D, D], "f16")
            try expect(prefix + "conv.pw1.b", [2 * D], "f32")
            try expect(prefix + "conv.dw.w", [D, e.conv_kernel], "f32")
            try expect(prefix + "conv.dw.b", [D], "f32")
            try expect(prefix + "conv.pw2.w", [D, D], "f16")
            try expect(prefix + "conv.pw2.b", [D], "f32")
            for name in ["norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2"] {
                try expect(prefix + name, [D], "f32")
            }
        }
        try expect("enc.out_norm", [e.dim], "f32")
        try expect("dec.embed", [d.vocab, d.dim], "f16")
        try expect("dec.norm", [d.dim], "f32")
        for i in 0..<d.layers {
            let prefix = "dec.\(i).", D = d.dim
            try expect(prefix + "self.qkv.w", [(d.heads + 2 * d.kv_heads) * d.head_dim, D], "f16")
            for name in ["self.o.w", "cross.q.w", "cross.o.w"] { try expect(prefix + name, [D, D], "f16") }
            for name in ["self.qn", "self.kn", "cross.qn", "cross.kn"] { try expect(prefix + name, [d.head_dim], "f32") }
            try expect(prefix + "cross.kv.w", [2 * D, e.dim], "f16")
            try expect(prefix + "mlp.gu.w", [2 * d.ffn, D], "f16")
            try expect(prefix + "mlp.down.w", [D, d.ffn], "f16")
            for name in ["input_layernorm", "post_attention_layernorm", "final_layernorm"] {
                try expect(prefix + name, [D], "f32")
            }
        }
        var ranges: [(Int, Int, String)] = []
        for (name, entry) in index.tensors {
            guard entry.offset >= 0, entry.offset % 16384 == 0, entry.offset <= length,
                  !entry.shape.isEmpty, ["f16", "f32"].contains(entry.dtype) else {
                throw EngineError.badModel("invalid storage for \(name)")
            }
            var bytes = entry.dtype == "f16" ? 2 : 4
            for dimension in entry.shape {
                let (size, overflow) = bytes.multipliedReportingOverflow(by: dimension)
                guard dimension > 0, !overflow else { throw EngineError.badModel("invalid size for \(name)") }
                bytes = size
            }
            guard bytes <= length - entry.offset else { throw EngineError.badModel("truncated tensor \(name)") }
            ranges.append((entry.offset, entry.offset + bytes, name))
        }
        ranges.sort { $0.0 < $1.0 }
        var end = 0
        for (start, next, name) in ranges {
            guard start >= end else { throw EngineError.badModel("overlapping tensor \(name)") }
            end = next
        }
    }

    private static func readIndex(folder: URL) throws -> Index {
        let url = folder.appendingPathComponent("index.json")
        guard FileManager.default.fileExists(atPath: url.path) else { throw EngineError.missingModel(folder.path) }
        return try JSONDecoder().decode(Index.self, from: Data(contentsOf: url))
    }

    private static func openWeights(folder: URL) throws -> Int32 {
        let url = folder.appendingPathComponent("weights.bin")
        let fd = open(url.path, O_RDONLY)
        guard fd >= 0 else { throw EngineError.missingModel(url.path) }
        return fd
    }

    private static func weightLength(fd: Int32) throws -> Int {
        var info = stat()
        guard fstat(fd, &info) == 0, info.st_mode & mode_t(S_IFMT) == mode_t(S_IFREG), let length = Int(exactly: info.st_size) else {
            throw EngineError.badModel("cannot stat weights.bin")
        }
        return length
    }

    /// Validate the local export's schema, byte ranges, and tokenizer without loading Metal.
    /// This is a structural check, not a numerical validation of weight contents.
    public static func validateExport(folder: URL = Model.defaultFolder) throws {
        let index = try readIndex(folder: folder)
        let fd = try openWeights(folder: folder)
        defer { close(fd) }
        try validate(index, length: weightLength(fd: fd))
        _ = try Detokenizer(folder: folder, vocabularySize: index.config.decoder.vocab)
    }

    public init(device: MTLDevice, folder: URL = Model.defaultFolder) throws {
        self.folder = folder
        let index = try Self.readIndex(folder: folder)
        config = index.config
        entries = index.tensors
        let fd = try Self.openWeights(folder: folder)
        defer { close(fd) }
        let length = try Self.weightLength(fd: fd)
        try Self.validate(index, length: length)
        guard let pointer = mmap(nil, length, PROT_READ, MAP_PRIVATE, fd, 0), pointer != MAP_FAILED else {
            throw EngineError.badModel("mmap failed")
        }
        mapping = pointer
        mappedLength = length
        guard let buffer = device.makeBuffer(bytesNoCopy: pointer, length: length, options: .storageModeShared, deallocator: nil)
        else {
            munmap(pointer, length)
            throw EngineError.badModel("could not wrap weights in a GPU buffer")
        }
        self.buffer = buffer
    }

    deinit { munmap(mapping, mappedLength) }

    /// Byte offset of a tensor inside `buffer`.
    func offset(_ name: String) -> Int {
        guard let entry = entries[name] else { fatalError("missing tensor \(name)") }
        return entry.offset
    }

    /// A tensor's fp32 values, read on the CPU (mel tables and the like).
    func floats(_ name: String) -> [Float] {
        guard let entry = entries[name], entry.dtype == "f32" else { fatalError("\(name) is not fp32") }
        let count = entry.shape.reduce(1, *)
        let base = buffer.contents().advanced(by: entry.offset).assumingMemoryBound(to: Float.self)
        return Array(UnsafeBufferPointer(start: base, count: count))
    }
}
