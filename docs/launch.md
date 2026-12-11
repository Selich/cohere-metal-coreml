# Launch and contributor guide

## Positioning

A small, independent, locally running speech recognition engine for Apple Silicon: use Core ML for the Conformer encoder where qualified, while preserving Bradley Farquharson's hand-written INT4 Metal decoder. The strongest demonstrated claim is **same-machine M1 Pro acceleration on short, supported audio clips**; full test-clean throughput improves more modestly because longer chunks use Metal.

This is an engine/CLI, not a polished dictation application. Avoid claiming universal speedups, M5 acceleration, energy savings, real-time streaming, official Cohere affiliation, or unchanged accuracy across every language. Keep the cold-load cost, fallback and the full p95 caveat visible. A commercial app can use this engine, but the engine code is MIT and the underlying model is separately Apache-2.0; retain attribution and avoid branding confusion.

## GitHub launch checklist

1. Push the reviewed commits and verify the Apple Silicon CI run passes. Use the README title **cohere-metal-coreml** and credit the original project in launch posts. In the repository About field use: **Local Apple Silicon ASR: Neural Engine Conformer + INT4 Metal decoder, benchmarked on M1 Pro.** Suggested topics: `speech-recognition`, `apple-silicon`, `coreml`, `metal`, `neural-engine`, `swift`, `asr`, `on-device-ai`.
2. Pair posts with clean, labeled charts only where they clarify the numbers: `docs/figures/throughput-dark.png` (static PNG for platforms that do not accept SVG) and `bench/results/m1-pro-hybrid-2026-12-08/latency-by-duration.png`. Both Metal controls stay visible so caveats remain transparent.
3. Optional offline demo: transcribe the same 3-8 s public audio clip with both backends on a warmed engine (`--timing`), noting explicitly that cold load is excluded.
4. Credit Bradley Farquharson (upstream `cohere-metal`) and Cohere Labs; invite matched same-machine comparisons on M2/M3/M4/M5 Macs using `bench/hybrid.sh` and the benchmark issue template.

## Release post drafts (X, Bluesky & LinkedIn)

Tone: understated technical summary with direct numbers, caveats, and upstream credit. Plain hyphens (` - `), colons (`:`), and `&`; no emojis, em-dashes, or hype.

### Option A: Compact X post (under 280 characters)

> Forked Bradley Farquharson's cohere-metal: Cohere Transcribe 2.0 Nano's Conformer encoder on Core ML (CPU + ANE) with his INT4 Metal decoder.
>
> M1 Pro: 122-125x vs 91-94x on 160 clips (1.67% WER); 113x vs 103x/88x full test-clean.
>
> https://github.com/Selich/cohere-metal-coreml

*Attach `docs/figures/throughput-dark.png` (alt text: Warm M1 Pro throughput on LibriSpeech test-clean comparing Metal-before, Core ML + Metal hybrid, and Metal-after across full 2,620 clips, Core ML-covered clips, and the 160-clip pilot).*

### Option B: Release announcement / short X thread

1. Built an independent fork of Bradley Farquharson's `cohere-metal` that offloads Cohere Transcribe 2.0 Nano's 24-block Conformer encoder to Core ML (CPU + ANE) while keeping his Metal audio frontend & INT4 Metal decoder. On my M1 Pro (16GB, warm, bracketed controls): 122-125x vs 91-94x on 160 LibriSpeech clips at identical 1.67% WER, and 113x vs 103x/88x on full test-clean (2,620 clips, 5.4 h; 1.78% vs 1.77% WER; p50 46.9 vs 62.7 ms). *[Attach `docs/figures/throughput-dark.png`]*
2. Kept the frontend and INT4 decoder on Metal so there is only one Core ML prediction per clip rather than per token. Core ML's compute plan preferred ANE for 3,190 encoder ops in the qualified 64/128-frame buckets, while clips longer than ~10.24 s fall back to Metal. Precompiled load is ~0.8 s, but first-time compilation is slower and full-set p95 is not a guaranteed win, so Metal stays the default. *[Attach `bench/results/m1-pro-hybrid-2026-12-08/latency-by-duration.png`]*
3. What did not work: a 256-frame FP16 encoder failed the 5% numerical parity gate (14.16% rel RMSE vs FP32), and mixed precision fixed the error (0.79%) but Core ML placed it on CPU instead of ANE. Two opt-in experiments look more promising: an isolated 192-frame bucket hit 155x vs 116x on 371 longer clips (10-15 s), and an opt-in `--decoder-prenorm` pass added ~5-6% throughput on a 144-clip holdout at exact transcript parity.
4. Works as a CLI or SwiftPM library (`CohereMetal`), runs locally after a one-time export, MIT source / Apache-2.0 model. Curious how the matched Metal/hybrid/Metal bracket behaves on M2-M5 chips (especially M4/M5 with GPU neural accelerators). Code, raw receipts & scripts: https://github.com/Selich/cohere-metal-coreml

### Bluesky adaptation (under 300 characters)

> Forked Bradley Farquharson's cohere-metal: Core ML (CPU + ANE) Conformer encoder + his INT4 Metal decoder for Cohere Transcribe 2.0 Nano.
>
> M1 Pro: 125x vs 91-94x on 160 clips (1.67% WER); 113x vs 103x/88x full test-clean (Metal fallback on long clips).
>
> https://github.com/Selich/cohere-metal-coreml

*Attach `docs/figures/throughput-dark.png` with descriptive alt text.*

### LinkedIn adaptation (concise, no hype)

> Built an independent fork of Bradley Farquharson's cohere-metal that pairs a Core ML (CPU + Neural Engine) Conformer encoder with the original hand-written INT4 Metal decoder for Cohere Transcribe 2.0 Nano on Apple Silicon.
>
> Rather than porting the whole pipeline to Core ML and paying per-token overhead, Core ML runs a single static encoder pass (64/128-frame FP16 buckets) and hands back to Metal. On an M1 Pro (16 GB, warm single-clip inference, bracketed controls), this moved throughput from 91-94x to 122-125x real time on the 160-clip LibriSpeech pilot at identical 1.67% WER, and from 103x/88x to 113x on full test-clean (2,620 clips, median 46.9 vs 62.7 ms, WER 1.78% vs 1.77%).
>
> Long clips fall back to Metal, cold compilation adds load overhead, and 256-frame buckets were rejected in preflight for FP16 parity / CPU fallback, so Metal remains the default. The repo includes opt-in 192-frame and decoder pre-normalization experiments, a SwiftPM consumer example, model-free Apple Silicon CI, and all raw benchmark receipts.
>
> Independent MIT source fork / Apache-2.0 model weights: https://github.com/Selich/cohere-metal-coreml

### Replies

**Reply to Bradley Farquharson's upstream thread:** Great Metal engine - kept your audio frontend & INT4 decoder and offloaded the 24 Conformer blocks to Core ML (CPU + ANE). On my M1 Pro, the matched 160-clip LibriSpeech pilot went from 91-94x to 122-125x real time at identical 1.67% WER, and full test-clean went from 103x/88x to 113x (longer clips still fall back to Metal). Thanks for open-sourcing the original.

**Reply to cross-chip questions:** These hybrid numbers are M1 Pro only - upstream's 397x Metal figure is on M5 Pro, so they are not directly comparable. Would be genuinely curious to see matched Metal/hybrid/Metal runs from `bench/hybrid.sh` on M2-M5 chips.

## What to ask contributors for

Open an issue with: Apple chip, RAM, macOS/SDK, release version, compute-unit setting, bucket list, model revision and the JSONL/analysis files from `bench/hybrid.sh`. Report startup separately, no missing clips, normalized WER and p50/p95 latency. Tests on different machines should not be merged into a speedup number without a same-machine control.

## Next opportunities

- Measure cold/warm start overhead and energy per minute of audio. Prioritize persistent engine integration over cold CLI invocation for dictation.
- Qualify newer Apple Silicon chips and additional languages with matched references; benchmark concurrent workloads before promising GPU headroom.
- Build an independent, privacy-first GUI/dictation workflow around the engine. Keep source/model notices, local audio default and clear limitations. Publish a simple setup experience before pursuing commercial distribution.
