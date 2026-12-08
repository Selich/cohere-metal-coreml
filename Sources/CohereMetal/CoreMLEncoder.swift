import CoreML
import CryptoKit
import Foundation
import Metal

/// A fixed-shape Core ML Conformer encoder. Metal owns the audio frontend and decoder.
final class CoreMLEncoder {
    let buckets: [Int]
    private let urls: [Int: URL]
    private let config: MLModelConfiguration
    private let indexHash: String
    private var models: [Int: MLModel] = [:]
    private var temporaryCompiled: [URL] = []

    init(directory: URL, weights: URL, units: Engine.CoreMLUnits) throws {
        let files = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
        var found: [Int: URL] = [:]
        for url in files where ["mlpackage", "mlmodelc"].contains(url.pathExtension) {
            let name = url.deletingPathExtension().lastPathComponent
            guard name.hasPrefix("encoder-"), let n = Int(name.dropFirst(8)), n > 0 else { continue }
            // Prefer a compiled model if both are present.
            if found[n] == nil || url.pathExtension == "mlmodelc" { found[n] = url }
        }
        guard !found.isEmpty else { throw EngineError.badModel("no Core ML encoder buckets in \(directory.path)") }
        buckets = found.keys.sorted()
        urls = found
        config = Self.configuration(units)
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
        models[bucket] = model
        return model
    }

    /// Load all buckets ahead of timing; compilation and specialization are not transcription latency.
    func preload() throws {
        for bucket in buckets { _ = try model(for: bucket) }
    }

    func encode(input: MTLBuffer, output: MTLBuffer, frames: Int, dim: Int, bucket: Int) throws {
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
