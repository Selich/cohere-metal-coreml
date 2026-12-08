import CoreML
import CryptoKit
import Foundation
import Metal

/// A fixed-shape Core ML Conformer encoder. Metal owns the audio frontend and decoder.
final class CoreMLEncoder {
    static let validatedBuckets: Set<Int> = [64, 128]
    let buckets: [Int]
    private let urls: [Int: URL]
    private let config: MLModelConfiguration
    private let indexHash: String
    private let weightsURL: URL
    private let dimension: Int
    private let allowExperimental: Bool
    private var weightHash: String?
    private var models: [Int: MLModel] = [:]
    private var temporaryCompiled: [URL] = []

    init(directory: URL, weights: URL, units: Engine.CoreMLUnits, dim: Int, allowExperimental: Bool) throws {
        let files = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
        var found: [Int: URL] = [:]
        for url in files where ["mlpackage", "mlmodelc"].contains(url.pathExtension) {
            let name = url.deletingPathExtension().lastPathComponent
            guard name.hasPrefix("encoder-"), let n = Int(name.dropFirst(8)), (1...448).contains(n),
                  allowExperimental || Self.validatedBuckets.contains(n) else { continue }
            // Prefer a compiled model if both are present.
            if found[n] == nil || url.pathExtension == "mlmodelc" { found[n] = url }
        }
        guard !found.isEmpty else {
            throw EngineError.badModel("no usable Core ML encoder buckets in \(directory.path); export 64/128 or opt in to experimental buckets")
        }
        buckets = found.keys.sorted()
        urls = found
        config = Self.configuration(units)
        weightsURL = weights.appendingPathComponent("weights.bin")
        dimension = dim
        self.allowExperimental = allowExperimental
        indexHash = SHA256.hash(data: try Data(contentsOf: weights.appendingPathComponent("index.json")))
            .map { String(format: "%02x", $0) }.joined()
    }

    deinit {
        models.removeAll()
        for url in temporaryCompiled { try? FileManager.default.removeItem(at: url) }
    }

    static func configuration(_ units: Engine.CoreMLUnits) -> MLModelConfiguration {
        let config = MLModelConfiguration()
        switch units {
        case .ane: config.computeUnits = .cpuAndNeuralEngine
        case .gpu: config.computeUnits = .cpuAndGPU
        case .all: config.computeUnits = .all
        case .cpu: config.computeUnits = .cpuOnly
        }
        return config
    }

    func bucket(for frames: Int) -> Int? { buckets.first { $0 >= frames } }

    static func sha256(of url: URL) throws -> String {
        let file = try FileHandle(forReadingFrom: url)
        defer { try? file.close() }
        var hash = SHA256()
        while let bytes = try file.read(upToCount: 4 * 1024 * 1024), !bytes.isEmpty { hash.update(data: bytes) }
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private func model(for bucket: Int) throws -> MLModel {
        if let model = models[bucket] { return model }
        guard let url = urls[bucket] else { throw EngineError.badModel("missing encoder bucket \(bucket)") }
        let compiled = url.pathExtension == "mlmodelc" ? url : try MLModel.compileModel(at: url)
        if url.pathExtension != "mlmodelc" { temporaryCompiled.append(compiled) }
        let model = try MLModel(contentsOf: compiled, configuration: config)
        let metadata = model.modelDescription.metadata[.creatorDefinedKey] as? [String: String]
        guard metadata?["weights_index_sha256"] == indexHash else {
            throw EngineError.badModel("Core ML encoder weights index doesn't match the Metal model")
        }
        // New exporters fingerprint both index and actual weight bytes. Legacy packages
        // remain usable (index-only), to keep previously validated exports compatible.
        if let expected = metadata?["weights_sha256"] {
            if weightHash == nil { weightHash = try Self.sha256(of: weightsURL) }
            guard weightHash == expected else { throw EngineError.badModel("Core ML encoder weight bytes do not match the Metal model") }
        }
        guard allowExperimental || metadata?["precision"] == "fp16" else {
            throw EngineError.badModel("unqualified Core ML precision; use --experimental-coreml for diagnostics")
        }
        let inputs = model.modelDescription.inputDescriptionsByName
        let outputs = model.modelDescription.outputDescriptionsByName
        func matches(_ description: MLFeatureDescription?, shape: [Int], type: MLMultiArrayDataType) -> Bool {
            guard let constraint = description?.multiArrayConstraint else { return false }
            return constraint.shape.map(\.intValue) == shape && constraint.dataType == type
        }
        guard inputs.count == 2, outputs.count == 1,
              matches(inputs["features"], shape: [1, bucket, dimension], type: .float32),
              matches(inputs["mask"], shape: [1, 1, 1, bucket], type: .float16),
              matches(outputs["encoded"], shape: [1, bucket, dimension], type: .float16) else {
            throw EngineError.badModel("Core ML encoder interface does not match bucket \(bucket)")
        }
        models[bucket] = model
        return model
    }

    /// Load all buckets ahead of timing; compilation and specialization are not transcription latency.
    func preload() throws {
        for bucket in buckets { _ = try model(for: bucket) }
    }

    func encode(input: MTLBuffer, output: MTLBuffer, frames: Int, dim: Int, bucket: Int) throws {
        guard dim == dimension, frames > 0, frames <= bucket,
              frames * dim * MemoryLayout<Float>.stride <= input.length,
              frames * dim * MemoryLayout<Float16>.stride <= output.length else {
            throw EngineError.badModel("Core ML encoder input/output buffer dimensions do not match")
        }
        let model = try model(for: bucket)
        let features = try MLMultiArray(shape: [1, NSNumber(value: bucket), NSNumber(value: dim)], dataType: .float32)
        let mask = try MLMultiArray(shape: [1, 1, 1, NSNumber(value: bucket)], dataType: .float16)
        let featureStrides = features.strides.map(\.intValue)
        let maskStride = mask.strides[3].intValue
        let maskData = mask.dataPointer.assumingMemoryBound(to: Float16.self)
        let source = input.contents().assumingMemoryBound(to: Float.self)
        let destination = features.dataPointer.assumingMemoryBound(to: Float.self)
        for r in 0..<bucket {
            for d in 0..<dim {
                destination[r * featureStrides[1] + d * featureStrides[2]] = r < frames ? source[r * dim + d] : 0
            }
            maskData[r * maskStride] = r < frames ? 1 : 0
        }
        let provider = try MLDictionaryFeatureProvider(dictionary: ["features": MLFeatureValue(multiArray: features), "mask": MLFeatureValue(multiArray: mask)])
        let result = try model.prediction(from: provider)
        guard let encoded = result.featureValue(for: "encoded")?.multiArrayValue,
              encoded.dataType == .float16, encoded.shape.map(\.intValue) == [1, bucket, dim] else {
            throw EngineError.badModel("Core ML encoder returned an unexpected output shape or type")
        }
        let strides = encoded.strides.map(\.intValue)
        let data = encoded.dataPointer.assumingMemoryBound(to: Float16.self)
        let target = output.contents().assumingMemoryBound(to: Float16.self)
        for r in 0..<frames {
            for d in 0..<dim {
                let value = data[r * strides[1] + d * strides[2]]
                guard value.isFinite else { throw EngineError.badModel("non-finite Core ML encoder output") }
                target[r * dim + d] = value
            }
        }
    }
}
