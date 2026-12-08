// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "SwiftConsumer",
    platforms: [.macOS("26.0")],
    dependencies: [.package(path: "../..")],
    targets: [
        .executableTarget(name: "SwiftConsumer", dependencies: [.product(name: "CohereMetal", package: "cohere-metal-coreml")]),
    ],
    swiftLanguageModes: [.v5]
)
