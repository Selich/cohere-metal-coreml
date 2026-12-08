# Cohere Metal + Core ML — Neural Engine Fork

**An Apple Silicon modification of cohere-metal, with an optional ANE encoder and the original INT4 Metal decoder.**

**Version:** `0.2.1` · **License:** MIT (source) / Apache-2.0 (model) · **Platform:** Apple Silicon, macOS 26+

[Quick start](#quick-start) · [Benchmarks](#m1-pro-core-ml--metal-vs-metal) · [Changelog](CHANGELOG.md) · [Model notice](MODEL_NOTICE.md) · [Launch & contribution guide](docs/launch.md)

**This repository is a modification, not the original implementation.** It is an independent MIT-licensed fork of [Bradley Farquharson's cohere-metal](https://github.com/BradleyFarquharson/cohere-metal) (upstream base commit `4b6b50d`). Credit for the original Swift/Metal engine, its hand-written kernels, decoder optimization, weight export and upstream M5 Pro results belongs to Bradley. The model itself, [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano), was developed by Cohere and Cohere Labs. This fork adds the Core ML encoder, integration safeguards, evaluation and documentation described below. No Python, PyTorch or MLX is needed at inference time; Core ML is an Apple system framework used by the hybrid backend.

On an M1 Pro, the hybrid backend reached **113× real time** across all 2,620 LibriSpeech test-clean clips, vs **103× / 88×** for bracketed Metal controls, with **1.78% / 1.77%** WER. On a matched 160-clip pilot covered entirely by Core ML, it reached **122× vs 93×** at identical 1.67% WER. The original upstream Metal result (397×) was measured on a different chip (M5 Pro), not directly comparable.

The project is not affiliated with Cohere or Apple. Cohere Labs released the separate model under Apache 2.0. See [model notices](MODEL_NOTICE.md).

## What we changed from upstream — and why

The original project uses hand-written Metal kernels for the entire speech model. Our hypothesis was that, particularly on older Apple Silicon such as the M1 Pro, the separate Apple Neural Engine could be a useful accelerator for whole-sequence encoder computation, while the original GPU decoder was already very well optimized. Replacing the entire engine with Core ML would sacrifice that decoder and introduce framework calls or synchronization on each generated token. Instead, we offload a single contiguous encoder stage and retain the original Metal path around it.

| Component | Original cohere-metal | This modification | Reason |
|---|---|---|---|
| Audio frontend | Metal mel spectrogram and subsampling | **Unchanged Metal path** | Preserve the existing feature extraction and sample handling. |
| Conformer encoder | FP16 Metal matrix operations | **Optional 24-block Core ML encoder**, CPU + ANE configuration | Explore a different accelerator for sequence-parallel computation on M1 Pro. |
| Variable-length input | Dynamic Metal frames | Masked FP16 64/128-frame Core ML buckets; Metal fallback | Keep shapes amenable to compilation and preserve correct padding/attention/convolution behavior; avoid using unqualified longer models. |
| Decoder and cross-attention KV | INT4 Metal decoder and GPU token selection | **Unchanged kernels and quantization** | Avoid a Core ML prediction for every token, preserve the optimized memory-bandwidth path. |
| Model export and validation | Folded Metal weights and FP32 reference | Added Core ML exporter, shape/weight fingerprints, parity and placement checks | Ensure both backends consume matching weights and measure actual numerical/device behavior. |
| User interface and evaluation | Metal command-line tools and upstream benchmarks | Backend/compute-unit selection, new version and structural validator, matched M1 Pro benchmarks, contract tests | Make the extension selectable and independently reproducible without changing the Metal default. |

```text
16 kHz mono audio
        |
        v
  Metal mel + subsampler                 (upstream)
        |
        v
  Core ML Conformer encoder / ANE        (this fork)
        |  or Metal encoder fallback
        v
  Metal cross-attention + INT4 decoder   (upstream)
        |
        v
  Transcription
```

**Why not always use Core ML?** There is a real one-time load/specialization cost and a handoff at the encoder boundary. The rejected 256-frame experiments show that numerical precision and device placement matter, rather than simply moving a model to Core ML. The M1 Pro matched measurements below justify the 64/128-frame option on this machine; they do not establish a benefit on M5 Pro or a guaranteed tail-latency improvement. Metal remains the default.

## What's new in 0.2.1

- Compatible with versioned SwiftPM dependencies: standard Swift release optimization replaces the inherited unsafe `-Ounchecked` setting. The model, kernel code and quantization are unchanged.
- Metal buffer, command-buffer and compute-encoder allocation failures now throw an actionable error rather than force-unwrapping; submitted GPU work is drained on early decoding errors.
- A [minimal independent Swift consumer](examples/SwiftConsumer/) shows library integration and real local speech inference. A versioned external SwiftPM build rejected v0.2.0 for unsafe flags, but v0.2.1 compiled and transcribed actual speech successfully. See [release validation](bench/release-validation-0.2.1.md) for the versioned-dependency check.
- Clear upstream attribution, architecture rationale and the original-versus-fork comparison above.

The new 160-clip old/new/old regression test preserved exact transcript and routing parity for both backends. Metal: **93.24×** (prior controls 92.77× / 93.34×); hybrid: **122.46×** (prior controls 122.34× / 123.52×). Every run scored 1.67% WER. Differences are within ordinary run-to-run variation; the safer build and resource handling did not demonstrate a meaningful performance regression. [Raw results](bench/results/release-0.2.1/).

## What changed in 0.2.0

- Structural model validation before Metal buffer mapping, including the Nano tensor shapes, dtypes, byte ranges, config, prompts and tokenizer. Run `cohere-metal validate-model` without creating a GPU device.
- Verified Core ML interfaces and index fingerprints; new exports also fingerprint the actual weight bytes. Previously validated index-only packages remain compatible.
- The hybrid runtime permits the qualified 64/128-frame FP16 buckets by default. Unqualified buckets or mixed precision require explicit experimental opt-in.
- Decoder state is synchronized before CPU reads, and completed GPU command-buffer errors are propagated. Invalid CLI options and malformed evaluation inputs fail clearly; existing results are not overwritten.
- `--version`, stricter benchmark comparison, automated CLI/model contract tests, and new latency plots.

See [CHANGELOG.md](CHANGELOG.md) for the release history and [release validation](bench/release-validation-0.2.0.md) for the checks. The detailed 2026-12-08 benchmark below is the original hybrid implementation (`e71d8c8`, 0.1.0); 0.2.0 keeps the model and kernels but hardens validation and decoder synchronization, so historical timings are not represented as new full-set results.

### 0.2.0 release regression (160 clips)

Both backends produced **160/160 identical transcripts and routing decisions** versus the previous version, with no failures. Warm RTFx: Metal 92.90× (prior controls 92.72× / 92.63×); hybrid 124.45× (prior controls 121.70× / 123.07×). All runs scored 1.67% WER. This verifies the hardening changes on the existing pilot, not a new full-set benchmark. [Raw release-check receipts](bench/results/release-0.2.0/).

## M1 Pro: Core ML + Metal vs Metal

### Full LibriSpeech test-clean (2,620 clips, 5.4 h)

Two exported buckets (64/128 frames); `--backend hybrid --coreml-units ane`. The same 2,620 clips were evaluated in order, with the hybrid run bracketed by Metal controls; batch size one, verbatim mode, same INT4 decoder. Counts and WER are computed from matched clip IDs with no failures.

| Backend | WER ↓ | RTFx ↑ | p50 ms ↓ | p95 ms ↓ | Load s |
|---|---:|---:|---:|---:|---:|
| Metal (before) | 1.77% | 103 | 62.7 | 143.6 | 0.62 |
| **Hybrid (CPU + ANE)** | 1.78% | **113** | **46.9** | 151.8 | 20.20 |
| Metal (after) | 1.77% | 88 | 64.0 | 190.3 | 0.67 |

![M1 Pro throughput, pilot, Core-ML-covered clips and full test-clean with both Metal controls](bench/results/m1-pro-hybrid-2026-12-08/throughput.png)

![Full LibriSpeech test-clean median and p95 latency, both Metal controls and hybrid](bench/results/m1-pro-hybrid-2026-12-08/latency-summary.png)

- **9.5% higher throughput and 25.1% lower median latency than the faster Metal control** (28% higher throughput than the slower control). Full-set WER changed by +0.0094 percentage points, and 2,606/2,620 transcripts were identical to Metal-before.
- 2,035 clips were encoded by Core ML; for these clips alone, RTFx was 113.46 vs 90.96 / 79.24 for Metal, and median latency was 41.5 vs 52.1 / 53.4 ms. 585 long clips used Metal fallback; their transcripts all matched Metal-before.
- Excluding the 160 pilot clips, RTFx was 112.35 vs 103.35 / 88.43, with WER 1.79% vs 1.78% for both controls. This confirms that the pilot gain is not confined to those selected utterances.
- The full controls vary considerably (background apps and thermal/clock state were not fully isolated), and hybrid p95 is worse than Metal-before, better than Metal-after. The two-bucket configuration therefore improves warm throughput/median on this machine, **not guaranteed tail latency**. First-load cost and model memory footprint make Metal the safer default for one-shot invocations.

### Controlled 160-clip pilot

40 clips from each duration stratum (0–2.56, 2.56–5.12, 5.12–7.68, 7.68–10.24 s), deterministic IDs, 854.7 seconds of audio; all 160 clips used Core ML in the hybrid run. AC power, M1 Pro 16 GB, macOS 26.7.3, Swift 6.2, Core ML Tools 9.0, torch 2.15.0. Same INT4 Metal decoder, same model weights, same verbatim prompts, same clips/order. Timed from samples in memory to finished text (no batching); shortest/longest clips warmed before each run. The host was not isolated from all background apps.

| Backend | WER ↓ | RTFx ↑ | p50 ms ↓ | p95 ms ↓ | Load s |
|---|---:|---:|---:|---:|---:|
| Metal (before) | 1.67% | 93 | 56.2 | 86.1 | 0.18 |
| **Hybrid (CPU + ANE)** | **1.67%** | **122** | **43.5** | **62.0** | 42.90 |
| Metal (after) | 1.67% | 93 | 56.1 | 86.3 | 0.15 |

The hybrid was ~31% faster in RTFx and ~23% lower in median latency; 159/160 transcripts exactly matched the first Metal run. No failed clips. Pilot load time includes the first compilation/specialization of the 128-frame package and is **not** included in the timed inference. Precompile with `--compile` and keep the engine alive for interactive use.

| Clip duration | Metal p50 (before) | Hybrid p50 | Metal p50 (after) |
|---|---:|---:|---:|
| 0–2.56 s | 36.9 ms | 31.8 ms | 36.7 ms |
| 2.56–5.12 s | 46.9 ms | 36.5 ms | 47.1 ms |
| 5.12–7.68 s | 63.9 ms | 47.1 ms | 63.7 ms |
| 7.68–10.24 s | 80.8 ms | 57.8 ms | 81.3 ms |

![Median latency by audio-duration stratum, 160-clip pilot](bench/results/m1-pro-hybrid-2026-12-08/latency-by-duration.png)

Core ML's compute plan for both buckets preferred ANE for 3,190 operations and CPU for one operation, corresponding to 99.994% (64 frames) and 99.951% (128 frames) of estimated operation cost on ANE. This is planned placement, not a measured utilization or energy figure. On one real speech clip, FP32 padded encoder results matched the unpadded reference to ~1e-6 relative RMSE; Core ML FP16 relative RMSE versus reference was 1.83% / 1.90% for 64 / 128 frames, cosine similarity >0.9998. See [compute plan and raw receipts](bench/results/m1-pro-hybrid-2026-12-08/) and [experimental plan](bench/coreml-plan.md).

### Rejected long-sequence extensions

The 256-frame bucket (~20.48 s) was tested on a 10.435 s real utterance (131 encoder frames) before running the 509-clip long benchmark. The predefined Core ML encoder relative-RMSE gate was 5% and ANE estimated-cost gate 90%. Both attempted variants failed a gate:

| 256-frame precision | Relative RMSE vs FP32 | Cosine | Core ML plan | Decision |
|---|---:|---:|---|---|
| FP16 | 14.16% | 0.99002 | ANE preferred for 3,190 ops, CPU for 1 | Reject: numerical parity |
| Mixed (FP16 conv/matmul, FP32 other ops) | 0.79% | 0.99997 | 3,672 CPU ops, ANE compilation error | Reject: no ANE acceleration established |

The FP32 masked implementation itself agreed with the exact-length reference to ~1e-6 relative RMSE. The mixed variant corrected the numerical deviation but did not execute on the ANE under the selected configuration. Neither variant was timed on the long corpus, and the recommended exporter defaults remain **64 and 128**. The runtime explicitly falls back to Metal for longer chunks. See the two `plan256-rejected-*.jsonlog` receipts in [results](bench/results/m1-pro-hybrid-2026-12-08/).

## Upstream results (M5 Pro, original cohere-metal)

LibriSpeech test-clean: 2,620 clips, 5.4 hours of read English speech. Measured on a MacBook Pro (M5 Pro, 24 GB, macOS 27.2) that was also running other apps. Each clip is timed from samples in memory to finished text, one clip at a time, with no batching.

| Engine | WER | Speed (RTFx) | Per clip (median) | Per clip (p95) |
|---|---|---|---|---|
| **cohere-metal** (upstream, 4-bit decoder) | **1.77%** | **397x** | **16.1 ms** | **34.0 ms** |
| cohere-metal, 8-bit decoder | 1.77% | 351x | 18.1 ms | 40.2 ms |
| Cohere's PyTorch code (transformers on the GPU via MPS, bf16) | 1.78% | 67x | 92.3 ms | 232 ms |
| Parakeet TDT 0.6B v2 (FluidAudio's Core ML port, CPU + Neural Engine) | 2.00% | 165x | 41.7 ms | 69.0 ms |

Clean mode, which drops fillers and false starts, scores 1.82% on Metal and 1.83% on PyTorch, at 399x and 62x real time.

The Metal engine and Cohere's code wrote word-for-word the same text on 2,465 of the 2,620 clips (94%). The other 155 differ. The two use different number formats (fp16 and 4-bit here, bf16 there), and on a close call between two words that can tip the choice either way.

Parakeet's model card reports 1.69% on this set, using NVIDIA's own code and normalizer. The 2.00% here comes from FluidAudio's Core ML port, scored with the same normalizer as every other row. A repeat run of Metal and Parakeet landed within 3% of these speeds.

- **WER**: word error rate, where lower is better. References and transcripts both go through Whisper's English normalizer, the one the Open ASR Leaderboard uses, here without its British-to-American spelling map.
- **RTFx**: seconds of audio transcribed per second of compute, where higher is better.
- **Per clip**: the median and 95th-percentile time for one clip. The median clip is 5.8 s long, and the longest is 35 s (59 ms with `cohere-metal bench`).
- **Versions**: transformers 5.27.0.dev0, torch 2.15.0, FluidAudio 0.17.7.

The 4-bit decoder scores exactly the same as the 8-bit one, and runs 13% faster.

The M5 Pro numbers above are reported by the upstream project, not reproduced on the M1 Pro. Run `bench/librispeech.sh --pytorch` to compare the original Metal and PyTorch paths on your own Mac.

## Quick start

You need macOS 26 or later on Apple Silicon and the matching Swift/SDK toolchain (tested here with Swift 6.2 and Command Line Tools SDK 26.0; upstream tested Xcode 27.1/Swift 6.4). Use Python 3.12 for the one-time export.

```bash
git clone https://github.com/Selich/cohere-metal-coreml && cd cohere-metal-coreml

# 1. Export the model once (downloads about 0.9 GB from Hugging Face and writes 845 MB to ~/.cache/cohere-metal/nano)
python3.12 -m venv .venv && .venv/bin/pip install -r tools/requirements.txt
.venv/bin/python tools/export.py --revision 5c711e69110b7a9759876fe2e1ad4d831ab7bdc8

# 2. Build and transcribe
swift build -c release
.build/release/cohere-metal --version
.build/release/cohere-metal validate-model
.build/release/cohere-metal transcribe recording.m4a
```

The CLI reads anything macOS can decode, including wav, m4a, mp3, flac and aiff. Recordings longer than 35 s are split at their quietest points, the same way Cohere's own code does it. Use `--verbatim` to keep fillers and false starts, and `--timing` to see where the time goes.

The first Metal run after a build may be longer while macOS compiles the GPU kernels. Once loaded, the Metal engine is ready for repeated requests.

### Enable the hybrid backend

```bash
# Optional one-time export: FP16 encoder packages, 64 and 128 frames, plus compiled bundles.
.venv/bin/pip install -r tools/requirements-coreml.txt
.venv/bin/python tools/export_coreml.py --out ~/.cache/cohere-metal/nano/coreml --compile

# Metal remains the default, hybrid is opt-in.
.build/release/cohere-metal transcribe --backend hybrid --coreml-units ane --timing recording.m4a
.build/release/cohere-metal transcribe --backend metal --timing recording.m4a
```

The encoder packages are roughly 677 MiB each before compilation, with compiled copies of similar size. `--compile` also stores compiled bundles; these are preferred on subsequent starts. A directory with matching packages is required; use `COHERE_COREML_DIR` to override the default `<weights>/coreml`. The exporter refuses to overwrite existing buckets: choose a fresh output folder if changing weights or precision. The engine checks the model interface and index fingerprint. New Core ML exports contain a SHA-256 of the actual weights, checked once on initialization; existing index-only packages remain supported. The input, mask and output tensor shapes/types must match. `validate-model` checks structure and storage ranges, not numerical weight contents. All model artifacts stay local. `--coreml-units ane` means CPU + Neural Engine, not an ANE-only restriction; `all`, `gpu`, and `cpu` are also available for diagnostics (not benchmarked here).

Core ML handles the 24 Conformer blocks and final RMSNorm after the Metal mel/subsampler pass. The unpadded feature/encoder results are copied through shared buffers once in each direction; the rest of the GPU path remains the same. Attention masks exclude padded keys and convolution inputs are masked so the real clip ends at the correct boundary. The decoder reuses the original cross-attention KV projection, INT4 weights, queued decoding and GPU token selection. Clips above the largest exported bucket (128 encoder frames, about 10.24 seconds by default) use the original Metal encoder; `--timing` reports the Core ML/Metal chunk counts. Additional buckets are available for research using `tools/export_coreml.py --experimental --buckets ...`; use `--backend hybrid --experimental-coreml` to explicitly allow them at runtime. The two 256-frame attempts were rejected in preflight (see above). The default runtime excludes those buckets and rejects unqualified precision.

### Reproduce the hybrid benchmarks

After exporting and building, download/unpack LibriSpeech test-clean using `bench/librispeech.sh` or point `bench/prep.py` at an existing dataset. Then:

```bash
.venv/bin/python bench/prep.py /path/to/LibriSpeech/test-clean bench/data
.venv/bin/python bench/coreml_subset.py bench/data
bench/hybrid.sh bench/data bench/data/m1-pilot
bench/hybrid.sh bench/data bench/data/m1-full --full
.venv/bin/python bench/compare_hybrid.py bench/data/refs.jsonl bench/data/m1-full --exclude-pilot bench/data/pilot-refs.jsonl
```

The runner performs serial Metal/hybrid/Metal controls, refuses to overwrite earlier runs, verifies identical IDs and valid timings, and retains per-clip results, analysis and memory-pressure snapshots. Use AC power, avoid other accelerator workloads, and do not compare across chips without re-running both arms. To independently check encoder parity and device placement, run `tools/check_coreml.py --weights ~/.cache/cohere-metal/nano --package ~/.cache/cohere-metal/nano/coreml/encoder-64.mlpackage --audio /path/to/16khz-mono.flac` with an utterance that fits the selected bucket.

### Release checks

```bash
swift build -c release
python3 -m unittest discover -s tests -v
```

These contract tests require no model download or accelerator. Run with `.venv/bin/python` to also enable the optional benchmark-normalizer tests. The test fixture contains exported index metadata only; sparse files are used solely for structural checking. For actual speech checks against a previous version, see [release validation](bench/release-validation-0.2.0.md).

## Use it from Swift

```swift
// Package.swift
.package(url: "https://github.com/Selich/cohere-metal-coreml", from: "0.2.1")
// target dependency: .product(name: "CohereMetal", package: "cohere-metal-coreml")

import CohereMetal

let engine = try Engine()                                   // Metal, default backend
// Or: let engine = try Engine(backend: .hybrid, coreMLUnits: .ane)
let (text, timing) = try engine.transcribe(samples)         // 16 kHz mono Float samples in [-1, 1)
let (raw, _) = try engine.transcribe(samples, mode: .verbatim)
```

An `Engine` handles one transcription at a time. Make one when your app starts and keep it. Use [the runnable SwiftPM consumer example](examples/SwiftConsumer/) for a complete 16 kHz mono audio example. The versioned dependency snippet requires the corresponding tag to be published on GitHub.

## How the original Metal backend gets its speed

The model has two halves: an encoder that reads the whole clip at once, and a decoder that writes the text one token at a time.

- **Features on the GPU.** The mel spectrogram is computed by a kernel, so audio goes to the GPU once and stays there.
- **Encoder on the matrix units.** Multiplies across the whole sequence use Metal 4 tensor ops, which run on the GPU's matrix hardware. The bias, activation and residual add are done on the result while it is still in registers, so nothing makes an extra trip through memory. The encoder stays in fp16.
- **Decoder at 4 bits.** Generating each token means reading every decoder weight, so the decoder is limited by memory bandwidth. Its matrices are re-packed to 4-bit groups when the model loads, which reads 37% fewer bytes per token than int8 at the same accuracy. The matrix-vector kernels keep many loads in flight.
- **The CPU never holds up the GPU.** Decoder steps are queued well ahead. The next token is chosen on the GPU, and the position and end-of-text flag live there too. The CPU only checks between batches of steps whether the text has ended.
- **No copies.** The weights file is memory-mapped straight into one GPU buffer.
- **Exact folds at export.** BatchNorm folds into the convolution before it. Q, K and V become one matrix. The cross-attention keys and values absorb the encoder-to-decoder projection. Each of these is exact up to rounding.

`cohere-metal profile <audio>` shows GPU time per kernel for the Metal backend. Hybrid timing is reported by `--timing` or the eval JSONL.

### Latency after idle (upstream Metal measurements)

Apple GPUs lower their clocks after a few seconds of idle. The first clip after a pause can take 47 to 180 ms instead of 15 ms (`cohere-metal idlebench`). For dictation, transcribe one second of silence every 200 ms while the person is speaking. That keeps the clocks up, so the real transcription is fast when they stop talking (19 to 24 ms in the same test).

## Checking it's the same model

`tools/reference.py check <wav>` runs a plain fp32 PyTorch forward pass over the exported weights and compares its tokens with Cohere's own implementation. The upstream LibriSpeech table compares the Metal engine with Cohere's code on 2,620 clips. `tools/check_coreml.py` additionally checks the hybrid encoder against the FP32 reference and prints Core ML compute placement.

## Limits

- **English only.** The export builds English prompts. The model supports 14 languages, but the others are untested here.
- **No word timestamps.** The model can produce them, but this engine leaves those heads out.
- **No streaming.** It transcribes whole clips. At these speeds you can re-run on the growing clip if you want live text.
- **Hardware scope:** upstream Metal tested on M5 Pro; hybrid tested on M1 Pro (16 GB). Other chips may prefer Metal, particularly those with GPU neural accelerators. Energy and sustained concurrent inference were not measured.
- **Hybrid startup and memory:** large Core ML packages and first-load compilation incur overhead. No speedup is guaranteed for a cold one-shot invocation; keep an engine alive. Two buckets were qualified; 256-frame experiments were rejected. Metal remains the default.

## Layout

```
Sources/CohereMetal/    the engine: Engine.swift (the passes), Kernels.metal (every GPU kernel), Model.swift (weights)
Sources/cohere-metal/   the CLI
tools/export.py         Hugging Face model -> weights.bin + index.json + vocab.json
tools/reference.py      fp32 PyTorch reference over the exported weights
tools/export_coreml.py  Core ML Conformer export from the same weights
tools/check_coreml.py   numerical parity and compute-plan diagnostics
tests/                  GPU-free CLI and model contract tests
CHANGELOG.md            versioned changes and compatibility notes
bench/                  LibriSpeech download, runners and scoring
```

## License

Source code is under the [MIT License](LICENSE), including upstream copyright and attribution. The separate model weights and converted model artifacts are under [Apache 2.0](licenses/Apache-2.0.txt); see [model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) and [MODEL_NOTICE.md](MODEL_NOTICE.md). Both are permissive licenses, subject to their conditions; model artifacts and dependencies are not redistributed in this source repository. This is an independent implementation, not an official Cohere or Apple product.
