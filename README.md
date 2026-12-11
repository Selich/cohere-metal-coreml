# cohere-metal-coreml

Native, local speech recognition for [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) on Apple Silicon. Run the full model on Metal, or combine a Core ML encoder using the CPU + Neural Engine configuration with the original INT4 Metal decoder. After the one-time model export, transcription needs no Python runtime, server, or API key.

Independent fork of [Bradley Farquharson’s cohere-metal](https://github.com/BradleyFarquharson/cohere-metal), developed with Google Neon. [MIT source](LICENSE) · [Apache-2.0 model](MODEL_NOTICE.md) · macOS 26+ (Apple Silicon).

[Quick start](#quick-start) · [Benchmarks](#benchmarks) · [Swift integration](#use-it-from-swift) · [Architecture](#architecture) · [Experiments](#experimental-optimizations) · [Reproduce](#reproduce-the-hybrid-benchmarks) · [Contribute](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)

---

## Quick start

Requires an Apple Silicon Mac with macOS 26+, a matching Swift/macOS SDK toolchain, Git, and Python 3.12 for model export. Tested on M1 Pro with Swift 6.2 / SDK 26.0. If the developer tools are missing, install Command Line Tools (`xcode-select --install`) or Xcode first.

```bash
git clone https://github.com/Selich/cohere-metal-coreml.git
cd cohere-metal-coreml
python3.12 -m venv .venv
.venv/bin/pip install -r tools/requirements.txt
.venv/bin/python tools/export.py --revision 5c711e69110b7a9759876fe2e1ad4d831ab7bdc8
swift build -c release
.build/release/cohere-metal validate-model
```

Transcribe any local audio file:

```bash
.build/release/cohere-metal transcribe --timing recording.m4a
```

No recording handy? Try a local smoke test using macOS speech synthesis:

```bash
say -o /tmp/cohere-demo.aiff "Speech recognition runs locally on this Mac."
.build/release/cohere-metal transcribe /tmp/cohere-demo.aiff
```

- **Formats & splitting:** Reads anything macOS can decode (`wav`, `m4a`, `mp3`, `flac`, `aiff`, etc.). Recordings longer than 35 s are split at their quietest points, the same way Cohere's own code does it.
- **Flags:** Pass `--verbatim` to keep fillers and false starts, and `--timing` to print stage timings.
- **Storage & paths:** The one-time export downloads about 0.9 GB of weights and writes approximately 845 MB to `~/.cache/cohere-metal/nano`. Set `COHERE_METAL_DIR` (and matching `--out` in `tools/export.py`) to override the location. Add `.build/release` to your `PATH` (`export PATH="$PWD/.build/release:$PATH"`), keeping the build directory intact so SwiftPM can locate its Metal kernel resources.
- **First run:** The first Metal run after a build may take longer while macOS compiles the GPU kernels; once loaded, the engine stays ready for repeated requests.

### Enable the hybrid backend

```bash
# Optional one-time export: FP16 encoder packages (64 and 128 frames) plus compiled bundles.
.venv/bin/pip install -r tools/requirements-coreml.txt
.venv/bin/python tools/export_coreml.py --out ~/.cache/cohere-metal/nano/coreml --compile

# Metal remains the default; hybrid is opt-in.
.build/release/cohere-metal transcribe --backend hybrid --coreml-units ane --timing recording.m4a
.build/release/cohere-metal transcribe --backend metal --timing recording.m4a
```

<details>
<summary><strong>Hybrid requirements, storage and runtime details</strong></summary>

**Storage and compatibility.** The encoder packages are roughly 677 MiB each before compilation, with compiled copies of similar size. `--compile` also stores compiled bundles; these are preferred on subsequent starts. For the hybrid backend, a directory with matching packages is required; use `COHERE_COREML_DIR` to override the default `<weights>/coreml`. The exporter refuses to overwrite existing buckets: choose a fresh output folder if changing weights or precision. The engine checks the model interface and index fingerprint. New Core ML exports contain a SHA-256 of the actual weights, checked once on initialization; existing index-only packages remain supported. The input, mask and output tensor shapes/types must match. `validate-model` checks structure and storage ranges, not numerical weight contents. All model artifacts stay local. `--coreml-units ane` means CPU + Neural Engine, not an ANE-only restriction; `all`, `gpu`, and `cpu` are also available for diagnostics (not benchmarked here).

**Execution boundary.** Core ML handles the 24 Conformer blocks and final RMSNorm after the Metal mel/subsampler pass. The unpadded feature/encoder results are copied through shared buffers once in each direction; the rest of the GPU path remains the same. Attention masks exclude padded keys and convolution inputs are masked so the real clip ends at the correct boundary. The decoder reuses the original cross-attention KV projection, INT4 weights, queued decoding and GPU token selection. Clips above the largest exported bucket (128 encoder frames, about 10.24 seconds by default) use the original Metal encoder; `--timing` reports the Core ML/Metal chunk counts. Additional buckets are available for research using `tools/export_coreml.py --experimental --buckets ...`; use `--backend hybrid --experimental-coreml` to explicitly allow them at runtime. The experimental [192-frame result](#experimental-core-ml-encoder-for-longer-clips) passed a separate long-clip evaluation; two 256-frame attempts were [rejected in preflight](#rejected-long-sequence-extensions). The default runtime excludes those buckets and rejects unqualified precision.

</details>

---

## Benchmarks

**M1 Pro, 16 GB · [LibriSpeech test-clean](https://www.openslr.org/12) · warm, single-clip inference** ([Panayotov et al., 2015](https://doi.org/10.1109/ICASSP.2015.7178964))

<!-- BEGIN GENERATED BENCHMARKS -->

| Historical sample | Metal before | Core ML + Metal | Metal after | WER (Metal / hybrid) |
| :-- | --: | --: | --: | --: |
| Full test-clean (2,620 clips) | 103× | **113×** | 88× | 1.77% / 1.78% |
| Short-clip pilot (160 clips) | 93× | **122×** | 93× | 1.67% / 1.67% |
| Experimental 192 (long subset) (371 clips) | 115× | **155×** | 116× | 1.43% / 1.44% |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/benchmark-throughput-dark.svg">
  <img alt="Historical matched M1 Pro warm throughput" src="docs/figures/benchmark-throughput-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/benchmark-latency-dark.svg">
  <img alt="Historical matched M1 Pro median latency" src="docs/figures/benchmark-latency-light.svg">
</picture>

The 192-frame result is an isolated experimental subset, not the combined default configuration.

<!-- END GENERATED BENCHMARKS -->

Higher real-time factor (RTFx) means more seconds of audio transcribed per second of compute. The full-set hybrid median latency was **46.9 ms** versus 62.7 ms for the faster Metal control. It did not improve p95 against that control, and Core ML takes longer to load. Metal is the default; hybrid is best suited to a persistent engine and supported clip lengths. These are historical matched M1 Pro results, not a cross-chip or current-release speed claim. See [detailed M1 Pro methodology](#m1-pro-benchmark-details).

---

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

An `Engine` handles one transcription at a time — create one when your app starts and keep it alive. See [examples/SwiftConsumer](examples/SwiftConsumer/) for a complete runnable 16 kHz mono SwiftPM consumer. The versioned dependency snippet requires the corresponding tag to be published on GitHub; for unpublished commits, use a local checkout (`.package(path: "../cohere-metal-coreml")`) or pin a reviewed commit revision.

---

## Architecture

**Attribution.** The original Swift engine, handcrafted Metal kernels, INT4 decoder, weight export and M5 Pro benchmarks are Bradley Farquharson's work (upstream base [`4b6b50d`](https://github.com/BradleyFarquharson/cohere-metal/commit/4b6b50d)). The speech model is by Cohere and Cohere Labs. This fork adds an optional Core ML encoder, runtime validation, SwiftPM integration and reproducible M1 Pro evaluation (developed with Google Neon). It is not an official Cohere or Apple product.

Nano uses a FastConformer-based encoder ([Rekesh et al., 2023](https://doi.org/10.1109/ASRU57964.2023.10389701)) and a lightweight Transformer decoder, as described in the [Cohere model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano). On older Apple Silicon such as the M1 Pro, offloading the contiguous 24-block Conformer encoder to the Apple Neural Engine via Core ML accelerates whole-sequence encoding, while keeping the original hand-tuned Metal audio frontend and queued INT4 Metal decoder avoids per-token framework synchronization overhead.

```mermaid
flowchart LR
    A["16 kHz mono audio"] --> B["Metal mel + subsampler"]
    B --> C{"Encoder backend"}
    C -->|Hybrid, qualified bucket| D["Core ML · CPU + ANE"]
    C -->|Metal default or fallback| E["Metal encoder"]
    D --> F["Metal INT4 decoder"]
    E --> F
    F --> G["Transcription"]
```

**Why not always use Core ML?** Core ML carries a real one-time load/specialization cost and a handoff at the encoder boundary. The rejected 256-frame experiments show that numerical precision and device placement matter, rather than simply moving a model to Core ML. The M1 Pro matched measurements below justify the 64/128-frame option on this machine; they do not establish a benefit on M5 Pro or a guaranteed tail-latency improvement. Metal remains the default.

<details>
<summary><strong>Component-by-component comparison with upstream</strong></summary>

| Component | Original cohere-metal | This modification | Reason |
|---|---|---|---|
| Audio frontend | Metal mel spectrogram and subsampling | **Unchanged Metal path** | Preserve the existing feature extraction and sample handling. |
| Conformer encoder | FP16 Metal matrix operations | **Optional 24-block Core ML encoder**, CPU + ANE configuration | Explore a different accelerator for sequence-parallel computation on M1 Pro. |
| Variable-length input | Dynamic Metal frames | Masked FP16 64/128-frame Core ML buckets; Metal fallback | Keep shapes amenable to compilation and preserve correct padding/attention/convolution behavior; avoid using unqualified longer models. |
| Decoder and cross-attention KV | INT4 Metal decoder and GPU token selection | **Original decoder and quantization by default** | Keep the upstream GPU path; the optional [decoder prepass](#experimental-decoder-pre-normalization) is a separate experiment. |
| Model export and validation | Folded Metal weights and FP32 reference | Added Core ML exporter, shape/weight fingerprints, parity and placement checks | Ensure both backends consume matching weights and measure actual numerical/device behavior. |
| User interface and evaluation | Metal command-line tools and upstream benchmarks | Backend/compute-unit selection, version/structural validator, matched M1 Pro benchmarks, CI & contract tests | Make the extension selectable and independently reproducible without changing the Metal default. |

</details>

<details>
<summary><strong>How the original Metal backend gets its speed</strong></summary>

The original engine is Bradley Farquharson's work. The model has two halves: an encoder that reads the whole clip at once, and a decoder that writes the text one token at a time.

- **Features on the GPU.** The mel spectrogram is computed by a kernel, so audio goes to the GPU once and stays there.
- **Encoder on the matrix units.** Multiplies across the whole sequence use Metal 4 tensor ops, which run on the GPU's matrix hardware. The bias, activation and residual add are done on the result while it is still in registers, so nothing makes an extra trip through memory. The encoder stays in fp16.
- **Decoder at 4 bits.** Generating each token means reading every decoder weight, so the decoder is limited by memory bandwidth. Its matrices are re-packed to 4-bit groups when the model loads, which reads 37% fewer bytes per token than int8 at the same accuracy. The matrix-vector kernels keep many loads in flight.
- **The CPU never holds up the GPU.** Decoder steps are queued well ahead. The next token is chosen on the GPU, and the position and end-of-text flag live there too. The CPU only checks between batches of steps whether the text has ended.
- **No copies.** The weights file is memory-mapped straight into one GPU buffer.
- **Exact folds at export.** BatchNorm folds into the convolution before it. Q, K and V become one matrix. The cross-attention keys and values absorb the encoder-to-decoder projection. Each of these is exact up to rounding.

`cohere-metal profile <audio>` shows GPU time per kernel for the Metal backend. Hybrid timing is reported by `--timing` or the eval JSONL.

#### Latency after idle (upstream Metal measurements)

Apple GPUs lower their clocks after a few seconds of idle. The first clip after a pause can take 47 to 180 ms instead of 15 ms (`cohere-metal idlebench`). For dictation, transcribe one second of silence every 200 ms while the person is speaking. That keeps the clocks up, so the real transcription is fast when they stop talking (19 to 24 ms in the same test).

#### Checking it's the same model

`tools/reference.py check <wav>` runs a plain fp32 PyTorch forward pass over the exported weights and compares its tokens with Cohere's own implementation. The upstream LibriSpeech table compares the Metal engine with Cohere's code on 2,620 clips. `tools/check_coreml.py` additionally checks the hybrid encoder against the FP32 reference and prints Core ML compute placement.

</details>

---

## M1 Pro benchmark details

### Full LibriSpeech test-clean (2,620 clips, 5.4 h)

Two exported buckets (64/128 frames); `--backend hybrid --coreml-units ane`. The same 2,620 clips were evaluated in order, with the hybrid run bracketed by Metal controls; batch size one, verbatim mode, same INT4 decoder. Counts and WER are computed from matched clip IDs with no failures.

| Backend | WER ↓ | RTFx ↑ | p50 ms ↓ | p95 ms ↓ | Load s |
|---|---:|---:|---:|---:|---:|
| Metal (before) | 1.77% | 103 | 62.7 | 143.6 | 0.62 |
| **Hybrid (CPU + ANE)** | 1.78% | **113** | **46.9** | 151.8 | 20.20 |
| Metal (after) | 1.77% | 88 | 64.0 | 190.3 | 0.67 |

![Full LibriSpeech test-clean median and p95 latency, both Metal controls and hybrid](bench/results/m1-pro-hybrid-2026-12-08/latency-summary.png)

- **9.5% higher throughput and 25.1% lower median latency than the faster Metal control** (28% higher throughput than the slower control). Full-set WER changed by +0.0094 percentage points, and 2,606/2,620 transcripts were identical to Metal-before.
- 2,035 clips were encoded by Core ML; for these clips alone, RTFx was 113.46 vs 90.96 / 79.24 for Metal, and median latency was 41.5 vs 52.1 / 53.4 ms. 585 long clips used Metal fallback; their transcripts all matched Metal-before.
- Excluding the 160 pilot clips, RTFx was 112.35 vs 103.35 / 88.43, with WER 1.79% vs 1.78% for both controls. This confirms that the pilot gain is not confined to those selected utterances.
- The full controls vary considerably (background apps and thermal/clock state were not fully isolated), and hybrid p95 is worse than Metal-before, better than Metal-after. The two-bucket configuration therefore improves warm throughput/median on this machine, **not guaranteed tail latency**. First-load cost and model memory footprint make Metal the safer default for one-shot invocations.

<details>
<summary><strong>Controlled 160-clip pilot, duration breakdown and compute-plan evidence</strong></summary>

#### Controlled 160-clip pilot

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

</details>

<details>
<summary><strong>Upstream M5 Pro context (original cohere-metal, not a cross-chip comparison)</strong></summary>

**Upstream credit and context, not a comparison against our M1 Pro.** See [Bradley's original repository](https://github.com/BradleyFarquharson/cohere-metal) for the original measurements.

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

- **WER**: word error rate, where lower is better. References and transcripts both go through [Whisper's](https://proceedings.mlr.press/v202/radford23a.html) English normalizer, the one the Open ASR Leaderboard uses, here without its British-to-American spelling map.
- **RTFx**: seconds of audio transcribed per second of compute, where higher is better.
- **Per clip**: the median and 95th-percentile time for one clip. The median clip is 5.8 s long, and the longest is 35 s (59 ms with `cohere-metal bench`).
- **Versions**: transformers 5.27.0.dev0, torch 2.15.0, FluidAudio 0.17.7.

The 4-bit decoder scores exactly the same as the 8-bit one, and runs 13% faster.

The M5 Pro numbers above are reported by the upstream project, not reproduced on the M1 Pro. Run `bench/librispeech.sh --pytorch` to compare the original Metal and PyTorch paths on your own Mac.

</details>

---

## Experimental optimizations

All experimental paths below are strictly opt-in and off by default. See the [Core ML optimization roadmap](docs/coreml-roadmap.md) for prioritized next experiments (including experimental 6/8-bit weight palettization in `tools/export_coreml.py`).

### Experimental Core ML encoder for longer clips

A separate **192-frame** FP16 encoder experiment on the M1 Pro covered all 371 test-clean clips in the approximately 10.24–15.36 s range. With the existing INT4 decoder and the experimental bucket enabled, warm throughput improved from 115.63× (faster Metal control) to **154.68×** (+33.8%). WER was 1.43% / 1.44% (Metal / hybrid), and p95 was 127.6 / 93.4 ms. Three numerical/compute-placement preflight samples passed the planned gates. This is a long-clip subset, not a measurement of a combined 64/128/192 configuration; the 192-frame bucket remains experimental.

[Protocol, raw results and plot](bench/results/m1-pro-192-2026-12-08/) · [Core ML optimization roadmap](docs/coreml-roadmap.md)

### Experimental decoder pre-normalization

The optional `--decoder-prenorm` flag shares FP32 weighted activations, group sums and inverse RMS across the single-row INT4 decoder projections instead of recomputing them for every output SIMDgroup. The prompt's multi-row projections, quantized weights, and INT8 paths are unchanged. It works with both encoder backends and is disabled by default; Swift callers can pass `decoderPreNormalization: true` to `Engine`.

```bash
.build/release/cohere-metal transcribe --backend hybrid --coreml-units ane --decoder-prenorm --timing recording.m4a
```

On the M1 Pro (16 GB), an opt-in development experiment based on v0.2.1 used 144 duration-stratified LibriSpeech test-clean clips excluded from the earlier 160-clip tuning pilot, including 48 long Metal fallbacks, and compared control / prepass / control on the same inputs. All six runs had 1.79% WER and the candidate text matched both controls exactly within each backend.

| Backend | Faster control RTFx | With prepass RTFx | Throughput gain | Decoder time reduction (conservative) |
|---|---:|---:|---:|---:|
| Hybrid (CPU + ANE) | 125.55 | 133.41 | 6.25% | 12.54% |
| Metal | 112.49 | 118.39 | 5.25% | 12.03% |

These are warm single-clip inference timings on this specific sample and machine, not a full-corpus or other-chip result. The existing historical benchmark results and default options remain unchanged.

<details>
<summary><strong>Rejected long-sequence extensions (256-frame buckets)</strong></summary>

### Rejected long-sequence extensions

The 256-frame bucket (~20.48 s) was tested on a 10.435 s real utterance (131 encoder frames) before running the 509-clip long benchmark. The predefined Core ML encoder relative-RMSE gate was 5% and ANE estimated-cost gate 90%. Both attempted variants failed a gate:

| 256-frame precision | Relative RMSE vs FP32 | Cosine | Core ML plan | Decision |
|---|---:|---:|---|---|
| FP16 | 14.16% | 0.99002 | ANE preferred for 3,190 ops, CPU for 1 | Reject: numerical parity |
| Mixed (FP16 conv/matmul, FP32 other ops) | 0.79% | 0.99997 | 3,672 CPU ops, ANE compilation error | Reject: no ANE acceleration established |

The FP32 masked implementation itself agreed with the exact-length reference to ~1e-6 relative RMSE. The mixed variant corrected the numerical deviation but did not execute on the ANE under the selected configuration. Neither variant was timed on the long corpus, and the recommended exporter defaults remain **64 and 128**. The runtime explicitly falls back to Metal for longer chunks. See the two `plan256-rejected-*.jsonlog` receipts in [results](bench/results/m1-pro-hybrid-2026-12-08/).

</details>

---

## Reproducibility, benchmarks and CI

### Reproduce the hybrid benchmarks

After exporting and building, download/unpack LibriSpeech test-clean using `bench/librispeech.sh` or point `bench/prep.py` at an existing dataset. Then:

```bash
.venv/bin/python bench/prep.py /path/to/LibriSpeech/test-clean bench/data
.venv/bin/python bench/coreml_subset.py bench/data
bench/hybrid.sh bench/data bench/data/m1-pilot
bench/hybrid.sh bench/data bench/data/m1-full --full
.venv/bin/python bench/compare_hybrid.py bench/data/refs.jsonl bench/data/m1-full --exclude-pilot bench/data/pilot-refs.jsonl
```

The runner performs serial Metal/hybrid/Metal controls, refuses to overwrite earlier runs, verifies identical IDs, valid timings and matching evaluation metadata (model, quantization, decoder prepass, software and device settings), and retains per-clip results, analysis and memory-pressure snapshots. The comparator also rejects missing sidecars, non-matching release metadata, and Core ML routing in a Metal control. Historical metadata without version or prepass fields remains valid when all arms lack them. Use AC power, avoid other accelerator workloads, and do not compare across chips without re-running both arms. To independently check encoder parity and device placement, run `tools/check_coreml.py --weights ~/.cache/cohere-metal/nano --package ~/.cache/cohere-metal/nano/coreml/encoder-64.mlpackage --audio /path/to/16khz-mono.flac` with an utterance that fits the selected bucket.

### Next benchmarks

We focus on widely reported English ASR datasets: **LibriSpeech test-clean and test-other**, plus **Earnings-22** for long-form speech. Test-clean is already measured; test-other is the next independent split, and Earnings-22 is a secondary long-form evaluation. The short LibriSpeech pilot remains a local pre-push regression check, not a separate public benchmark. See the [evaluation plan](bench/evaluation-plan.md). Additional full-split results are not yet available.

### Automatically refresh benchmark results

The tracked [pre-push hook](.githooks/pre-push) can run the matched local benchmark and regenerate the overview tables and plots before a code-changing push. It uses a prepared public dataset and existing local models, never downloads or pushes automatically, and stops a push if generated results need review and a commit. The next push reuses the snapshot when the measured inputs and source are identical. [Setup and details](CONTRIBUTING.md#pre-push-benchmark-and-readme-refresh).

### Release checks

```bash
swift build -c release
python3 -m unittest discover -s tests -v
python3 bench/readme_report.py --check
swift run -c release --package-path examples/SwiftConsumer SwiftConsumer --version
```

The [model-free CI workflow](.github/workflows/ci.yml) runs these commands on Apple Silicon macOS 26. These contract tests require no model download or accelerator. Run with `.venv/bin/python` to also enable the optional benchmark-normalizer test. CI does not qualify speech accuracy, hardware placement or inference speed. The test fixture contains exported index metadata only; sparse files are used solely for structural checking. For actual speech checks against a previous version, see [release validation](bench/release-validation-0.2.0.md).

---

## Release history and limits

See [CHANGELOG.md](CHANGELOG.md) for full versioned history (including unreleased changes) and [docs/launch.md](docs/launch.md) for project positioning and launch notes. Historical benchmark receipts are retained unchanged.

<details>
<summary><strong>0.2.1 — SwiftPM integration and resource handling</strong></summary>

- Compatible with versioned SwiftPM dependencies: standard Swift release optimization replaces the inherited unsafe `-Ounchecked` setting. The 0.2.1 release keeps the original model, kernel code and quantization unchanged; the later opt-in decoder prepass is documented separately.
- Metal buffer, command-buffer and compute-encoder allocation failures now throw an actionable error rather than force-unwrapping; submitted GPU work is drained on early decoding errors.
- A [minimal independent Swift consumer](examples/SwiftConsumer/) shows library integration and real local speech inference. A versioned external SwiftPM build rejected v0.2.0 for unsafe flags, but v0.2.1 compiled and transcribed actual speech successfully. See [release validation](bench/release-validation-0.2.1.md) for the versioned-dependency check.
- Clear upstream attribution, architecture rationale and the original-versus-fork comparison above.

The new 160-clip old/new/old regression test preserved exact transcript and routing parity for both backends. Metal: **93.24×** (prior controls 92.77× / 93.34×); hybrid: **122.46×** (prior controls 122.34× / 123.52×). Every run scored 1.67% WER. Differences are within ordinary run-to-run variation; the safer build and resource handling did not demonstrate a meaningful performance regression. [Raw results](bench/results/release-0.2.1/).

</details>

<details>
<summary><strong>0.2.0 — validation and runtime hardening</strong></summary>

- Structural model validation before Metal buffer mapping, including the Nano tensor shapes, dtypes, byte ranges, config, prompts and tokenizer. Run `cohere-metal validate-model` without creating a GPU device.
- Verified Core ML interfaces and index fingerprints; new exports also fingerprint the actual weight bytes. Previously validated index-only packages remain compatible.
- The hybrid runtime permits the qualified 64/128-frame FP16 buckets by default. Unqualified buckets or mixed precision require explicit experimental opt-in.
- Decoder state is synchronized before CPU reads, and completed GPU command-buffer errors are propagated. Invalid CLI options and malformed evaluation inputs fail clearly; existing results are not overwritten.
- `--version`, stricter benchmark comparison, automated CLI/model contract tests, and new latency plots.

See [CHANGELOG.md](CHANGELOG.md) for the release history and [release validation](bench/release-validation-0.2.0.md) for the checks. The detailed 2026-12-08 benchmark above is the original hybrid implementation (`e71d8c8`, 0.1.0); 0.2.0 keeps the model and kernels but hardens validation and decoder synchronization, so historical timings are not represented as new full-set results.

**0.2.0 release regression (160 clips):** Both backends produced **160/160 identical transcripts and routing decisions** versus the previous version, with no failures. Warm RTFx: Metal 92.90× (prior controls 92.72× / 92.63×); hybrid 124.45× (prior controls 121.70× / 123.07×). All runs scored 1.67% WER. This verifies the hardening changes on the existing pilot, not a new full-set benchmark. [Raw release-check receipts](bench/results/release-0.2.0/).

</details>

### Limits

- **English only.** The export builds English prompts. The model supports 14 languages, but the others are untested here.
- **No word timestamps.** The model can produce them, but this engine leaves those heads out.
- **No streaming.** It transcribes whole clips. At these speeds you can re-run on the growing clip if you want live text.
- **Hardware scope:** upstream Metal tested on M5 Pro; hybrid tested on M1 Pro (16 GB). Other chips may prefer Metal, particularly those with GPU neural accelerators. Energy and sustained concurrent inference were not measured.
- **Hybrid startup and memory:** large Core ML packages and first-load compilation incur overhead. No speedup is guaranteed for a cold one-shot invocation; keep an engine alive. Two buckets were qualified; 256-frame experiments were rejected. Metal remains the default.

---

## Repository layout

```text
Sources/CohereMetal/    core Swift/Metal library (Engine, CoreMLEncoder, Model, GPU, Pass, Tokenizer, Probe, Version, Kernels.metal)
Sources/cohere-metal/   CLI entry point (transcribe, eval, bench, profile, validate-model, developer probes)
examples/SwiftConsumer/ runnable external SwiftPM consumer example
tools/                  model export (export.py, export_coreml.py), FP32 PyTorch reference (reference.py), parity/compute-plan checks (check_coreml.py)
bench/                  LibriSpeech prep/runners, matched comparison, scoring, README/SVG report generator, pre-push helper, and recorded results
tests/                  model-free CLI, model-validation, benchmark-validation, and report/pre-push contract tests
docs/                   Core ML roadmap (coreml-roadmap.md), launch/X guide (launch.md), and dual-theme figures
.github/                Apple Silicon model-free CI workflow and benchmark issue template
.githooks/              optional local pre-push benchmark refresh hook
```

---

## References

- Julian Mack et al., [*cohere-transcribe-2.0: robust speech recognition with timestamps*](https://cohere.com/research/papers/cohere-transcribe-2-0-robust-speech-recognition-with-timestamps-2026-12-07), Cohere technical report, 2026. Model citation supplied in the [official Nano model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano#citation).
- Anmol Gulati et al., [*Conformer: Convolution-augmented Transformer for Speech Recognition*](https://doi.org/10.21437/Interspeech.2020-3015), Interspeech 2020.
- Dima Rekesh et al., [*Fast Conformer with Linearly Scalable Attention for Efficient Speech Recognition*](https://doi.org/10.1109/ASRU57964.2023.10389701), IEEE ASRU 2023 (workshop).
- Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur, [*LibriSpeech: An ASR Corpus Based on Public Domain Audio Books*](https://doi.org/10.1109/ICASSP.2015.7178964), IEEE ICASSP 2015.
- Alec Radford et al., [*Robust Speech Recognition via Large-Scale Weak Supervision*](https://proceedings.mlr.press/v202/radford23a.html), ICML 2023 (Whisper and its evaluation convention).
- Apple Machine Learning Research, [*Deploying Transformers on the Apple Neural Engine*](https://machinelearning.apple.com/research/neural-engine-transformers), technical article, 2022 (deployment background, not a benchmark of this engine).

For dataset citations and the proposed robustness evaluation, see [the evaluation plan](bench/evaluation-plan.md). Please cite the original [cohere-metal](https://github.com/BradleyFarquharson/cohere-metal) implementation and this fork's exact Git commit when using our runtime or benchmark results; cite the model report when using the model itself.

## License

Source code is under the [MIT License](LICENSE), including upstream copyright and attribution. The separate model weights and converted model artifacts are under [Apache 2.0](licenses/Apache-2.0.txt); see [model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) and [MODEL_NOTICE.md](MODEL_NOTICE.md). Both are permissive licenses, subject to their conditions; model artifacts and dependencies are not redistributed in this source repository. This is an independent implementation, not an official Cohere or Apple product.
