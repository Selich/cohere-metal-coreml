# Changelog

All notable changes to this independent fork are documented here. The engine command and MIT/Apache model-license distinction remain unchanged. Version numbers use semantic versioning for this early-stage project.

## Unreleased

### Added

- Opt-in `--decoder-prenorm` CLI flag and `Engine.init(..., decoderPreNormalization:)` parameter to share FP32 weighted activations, group sums, and inverse RMS across single-row INT4 decoder projections (disabled by default; documented on a 144-clip M1 Pro comparison).
- Experimental `--palettize-bits {6,8}` weight-only K-means palettization option in `tools/export_coreml.py` (requires `--experimental` and FP16 compute; rejected by default runtime unless `--experimental-coreml` is passed).
- Experimental 192-frame long-clip Core ML benchmark results and receipts (`bench/results/m1-pro-192-2026-12-08/`), Core ML optimization roadmap (`docs/coreml-roadmap.md`), and benchmark evaluation plan (`bench/evaluation-plan.md`).
- Model-free GitHub Actions CI (`.github/workflows/ci.yml`), deterministic README/SVG benchmark generator (`bench/readme_report.py`), optional local pre-push refresh hook (`.githooks/pre-push`, `bench/prepush.py`), and contributor guide (`CONTRIBUTING.md`).
- Stricter benchmark metadata validation in `bench/compare_hybrid.py` (matching `version` and `decoder_prenorm` across arms while remaining compatible with legacy runs) and `experimental_coreml` recording in `eval` sidecar metadata.

### Fixed

- Fixed `GemvProbe.run` (`gemvbench`) passing a 16-byte parameter struct instead of the 20-byte `GemvParams` expected by `Kernels.metal`, and replaced deprecated `cblas_sgemm` with `vDSP_mtrans`/`vDSP_mmul` for a zero-warning release build.
- Hardened `cohere-metal` CLI audio buffer allocation (removed force-unwraps and zero-sample-rate crash), rejected boolean `"dur"` values in `eval` manifests, allowed `--decoder-prenorm` in `stepbench`, and added defensive chunk capacity and `dec_prenorm` width invariants in `Engine.swift`.
- Prevented division-by-zero crashes in `bench/score.py` on empty or all-failed result files, improved missing-dataset diagnostics in `bench/prepush.py`, and cleaned up an unused variable in `tools/reference.py` and dead code in `tools/export.py`.

## 0.2.1 — 2026-12-08

### Fixed and improved

- Standard Swift release optimization: remove the inherited `-Ounchecked` unsafe compiler flag so external versioned SwiftPM consumers can import `CohereMetal`.
- Metal buffer and encoder creation now returns typed resource errors rather than crashing on nil; early decoder errors drain already-submitted GPU commands before buffers can be reused. Diagnostic probes also check command-buffer errors.
- Added an independent Swift integration example and explicit upstream-versus-fork architecture/reasoning in the README. Preserved original license and attribution.

### Validation

- All 12 contract tests pass. 160-clip old/new/old regression: exact transcript and routing parity for both backends; 1.67% WER in all six runs, 93.24× Metal and 122.46× hybrid. This is a release regression check, not a new full-set benchmark.
- An independent versioned SwiftPM consumer rejected v0.2.0 because of unsafe flags; v0.2.1 built and transcribed actual audio through the library. See [release validation](bench/release-validation-0.2.1.md).

## 0.2.0 — 2026-12-08

### Added

- `cohere-metal --version` and GPU-free `validate-model` structural checking.
- Model config, prompt, tensor layout, byte-range, alignment, overlap and tokenizer validation before inference.
- Core ML package interface validation and SHA-256 of weight contents for newly exported packages (legacy index-only packages remain supported).
- Explicit `--experimental` (export) / `--experimental-coreml` (runtime) options for unqualified buckets or precision; default runtime limits Core ML to the validated 64/128-frame FP16 configurations.
- Executable CLI/model contract tests, stricter paired benchmark analysis, latency and duration-stratified plots, release-regression procedure, and launch/contribution notes.

### Fixed

- CPU no longer reads shared decoder completion state while queued GPU writers may still be running; errors from completed command buffers are propagated.
- Audio conversion read failures, invalid numeric arguments, unknown/duplicate options and role names now produce actionable errors instead of silent defaults or crashes.
- `eval` checks unique manifest IDs, refuses to overwrite existing results, records the release version, and reports unsuccessful clips as a failed run.
- `bench` measures warm sample-to-text wall time and reports real medians instead of using the last run for stage breakdowns.
- Export checks all requested output destinations before loading model weights; unavailable or unqualified packages are not silently selected as production accelerators.

### Compatibility and validation

- Model architecture, Metal kernels, quantization, and default Metal backend remain unchanged. Previously validated 64/128 encoder packages still work.
- Matched old/new/old 160-clip release check: exact transcript/routing parity for both backends; 0.2.0 Metal 92.90× and hybrid 124.45× at 1.67% WER. Historical full LibriSpeech figures remain from the initial hybrid release. No new claim of full-dataset speedup is implied by the hardening changes.
- This remains an experimental, English-only local ASR engine, not a streaming or timestamp-capable transcription app.

## 0.1.0 — 2026-12-08

- Initial independent hybrid fork based on Bradley Farquharson's MIT-licensed Metal implementation.
- Optional Core ML Conformer encoder on CPU + ANE, 64/128-frame masked buckets, retaining the INT4 Metal decoder and long-input Metal fallback.
- On M1 Pro: bracketed 160-clip pilot 122× vs 93×/93× real time at identical 1.67% WER; full test-clean 113× vs 103×/88×, 1.78% vs 1.77% WER. Includes raw receipts, compute plan and failed 256-frame preflight investigations.
- Model export provenance, reproducible scripts, and separate Apache-2.0 model notices.
