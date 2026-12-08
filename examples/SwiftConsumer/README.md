# Swift package integration example

Run from the repository root, after exporting the default Metal weights and 64/128 Core ML packages:

```bash
swift run -c release --package-path examples/SwiftConsumer SwiftConsumer --version
swift run -c release --package-path examples/SwiftConsumer SwiftConsumer /path/to/16khz-mono.flac
```

The example intentionally accepts 16 kHz mono audio of up to 35 seconds. The engine itself accepts in-memory samples and splits longer clips. An application should retain a single `Engine` instance, serialize its calls, and do audio resampling before handing samples to it. Export once; configure `COHERE_METAL_DIR` for the model folder or pass a folder explicitly, and pass `coreMLDirectory` to `Engine` for non-default encoder artifacts.

The manifest uses a local package path when checked out in this repository. For an independent app, use the Git URL and a published semantic version (see the top-level README). The library does not require unsafe Swift compiler settings in v0.2.1.
