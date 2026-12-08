# 0.2.0 release review validation

Purpose: catch model/encoder metadata mismatches, invalid CLI input, dropped GPU errors and unsynchronized decoder state reads. No architecture or quantization change. The historic 2026-12-08 benchmark receipts remain unmodified.

- Tests: GPU-free `validate-model` contract tests (fixture is the original public exported index metadata, no weight data), CLI unit tests with a release binary, Python syntax/lint checks.
- Live regression: same installed M1 Pro 16 GB weights and 64/128 Core ML packages, same frozen 160-clip pilot, verbatim and INT4, compare previous release (`e71d8c8`) vs new release for each backend. Preserve exact raw results and outputs. Use bracketed controls where practical; no claim of new speedup from this check. Acceptance: no failed clips, exact text parity for same backend, note any latency change (including potential late-step synchronization overhead). The performance figures in the README remain the original version's results until a new full matched benchmark is run.
- Local AC-powered machine, one accelerator workload at a time, no new benchmark dataset or paid resources. Runtime checks use the existing cached model and actual audio; malformed input contract checks do not load the model. Stop on failures or memory pressure.

Initial live regression stopped before output on a compressed FLAC end-of-stream: AVAudioFile may throw at normal EOF. The revised reader checks frame position and propagates actual pre-EOF errors. The failed run is not a comparison result; rerun with a fresh output directory.

## Result

Matched old/new/old controls, M1 Pro 16 GB, AC, existing index-only Core ML packages, 160 clips; no failures.

| Backend | 0.1.0 before RTFx | 0.2.0 RTFx | 0.1.0 after RTFx | 0.2.0 p50 ms | identical transcript/routing |
|---|---:|---:|---:|---:|---:|
| Metal | 92.72 | 92.90 | 92.63 | 55.90 | 160/160 vs both controls |
| Hybrid | 121.70 | 124.45 | 123.07 | 42.77 | 160/160 vs both controls |

All six runs had 1.6674% WER. The changes are within ordinary variation; no new optimization-speedup claim. Hybrid 0.2.0 vs Metal 0.2.0 on this pilot was 1.34× RTFx. The previous full 2,620-clip results remain historical. Initial failed regression was not scored. Commands and all successful raw outputs are retained in [results](results/release-0.2.0/).

The first attempted Swift test target failed because Command Line Tools lacked both importable `XCTest` and `Testing`; replaced with GPU-free subprocess contract tests using `validate-model`, including sparse files (no inference attempted) and CLI argument contracts. All nine tests passed.

New exporter/runtime smoke: 64-frame FP16 Core ML package exported and compiled from the installed real weights; metadata `weights_sha256` matched the independently recorded binary SHA-256 (`352d349dd143375b0421cc295e367f85bb844df7c8906c31d1b30f65ef0d6918`). The updated hybrid engine loaded it and produced the correct public 3.5 s speech transcript with one Core ML chunk. Unqualified 256-frame export without `--experimental` was rejected before loading weights or creating output.

Final clone release build passed, as did all 12 executable contract tests (including benchmark duplicate-ID, failed/missing result and invalid-time cases). `--version` returned 0.2.0; `validate-model` passed the actual installed model. Final real-audio two-clip eval exercised the 3.5 s Core ML route (1/0) and the 10.435 s Metal fallback (0/1), with zero failures. No new full-set run or energy measurement. The inherited Accelerate probe deprecation warning remains non-fatal.

Runtime qualification guard: a directory containing only the rejected 256-frame package was correctly refused in default hybrid mode (exit 2).
