# v0.2.1 integration and resource-handling validation

Question: can the library remove its inherited `-Ounchecked` unsafe compiler setting (so other SwiftPM packages can consume the versioned product) and replace fallible Metal resource force-unwraps while preserving transcription correctness and warm performance?

Control: v0.2.0, commit `776be2b`; candidate v0.2.1, standard release optimization, guarded Metal allocations/encoders, pending-command drain on error. No model/kernel/quantization changes. Existing weights and 64/128-frame Core ML packages; M1 Pro 16 GB. Same frozen 160-clip test-clean pilot, verbatim/INT4, serial old/new/old for Metal and hybrid. Accept if no failed clips, exact transcript/routing parity, and no meaningful (>3%) speed loss against stable controls; record uncertainty if controls differ. No new full-set speedup claim. Check real separate versioned SwiftPM consumer and `swift build`, automated CLI/model/benchmark tests, short Core ML and long Metal fallback. No new downloads or paid resources; AC, one accelerator workload at a time. Preserve all receipts.

SwiftPM's [PackageDescription documentation](https://docs.swift.org/package-manager/PackageDescription/PackageDescription.html) describes unsafe flags as disqualifying products from dependency use. Removing the flag addresses this integration restriction; only an actual external consumer build can verify the candidate.

## Results

| Backend | 0.2.0 before RTFx | 0.2.1 RTFx | 0.2.0 after RTFx | 0.2.1 p50 ms | exact transcripts and routing |
|---|---:|---:|---:|---:|---|
| Metal | 92.77 | 93.24 | 93.34 | 56.16 | 160/160 vs each control |
| Hybrid | 122.34 | 122.46 | 123.52 | 42.84 | 160/160 vs each control |

All six runs produced 1.6674% WER and no failed clips. The maximum slowdown against either control was 0.86% (hybrid vs after), inside the 3% gate. The standard optimization/resource guards preserve the pilot's speed/accuracy; no fresh full-set or energy claim. Release build and 12 contract tests passed. [Raw paired receipts](results/release-0.2.1/).

Versioned dependency baseline: an independent Swift package resolved v0.2.0 from a local Git fixture using a versioned `file://` dependency and the build failed with `the target 'CohereMetal' in product 'CohereMetal' contains unsafe build flags`. No GitHub/network publication.

Versioned dependency candidate: independent SwiftPM consumer resolved v0.2.1 from a separate local Git fixture and built successfully. `SwiftConsumer --version` returned `CohereMetal 0.2.1`; real 3.5 s LibriSpeech audio produced `Concord returned to its place amidst the tents.` and `Core ML / Metal chunks: 1 / 0`. This verifies library API, bundled Metal resources and actual Core ML inference through an external versioned package. No network or remote release was used. Actual allocation failure was not induced; the guard/drain changes are code-reviewed and normal paths tested.

Final repository check: release build, all 12 automated contract tests, 3.5 s Core ML / 10.435 s Metal fallback evaluation, and the checked-in local SwiftConsumer example (`--version`) all passed. The inherited non-fatal Accelerate probe deprecation remains.
