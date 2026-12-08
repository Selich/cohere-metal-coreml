# Changelog

All notable changes to this independent fork are documented here. The engine command and MIT/Apache model-license distinction remain unchanged. Version numbers use semantic versioning for this early-stage project.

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
