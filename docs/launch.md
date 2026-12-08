# Launch and contributor guide

## Positioning

A small, independent, locally running speech recognition engine for Apple Silicon: use Core ML for the Conformer encoder where qualified, while preserving Bradley Farquharson's hand-written INT4 Metal decoder. The strongest demonstrated claim is **same-machine M1 Pro acceleration on short, supported audio clips**; full test-clean throughput improves more modestly because longer chunks use Metal.

This is an engine/CLI, not a polished dictation application. Avoid claiming universal speedups, M5 acceleration, energy savings, real-time streaming, official Cohere affiliation, or unchanged accuracy across every language. Keep the cold-load cost, fallback and the full p95 caveat visible. A commercial app can use this engine, but the engine code is MIT and the underlying model is separately Apache-2.0; retain attribution and avoid branding confusion.

## GitHub launch checklist

1. Push the reviewed version and tag after reviewing the changelog. Use the README title **Cohere Metal + Core ML — Neural Engine Fork** and credit the original project in launch posts. In the repository About field use: **Local Apple Silicon ASR: Neural Engine Conformer + INT4 Metal decoder, benchmarked on M1 Pro.** Suggested topics: `speech-recognition`, `apple-silicon`, `coreml`, `metal`, `neural-engine`, `swift`, `asr`, `on-device-ai`.
2. Use the README throughput and duration-latency plots as the main launch images. Both Metal controls are shown; the full tail-latency plot makes limitations transparent.
3. Create a short offline demo: the same 3–8 s public audio file transcribed by both backends using a persistent or warmed engine. Show measured wall time and text, and say cold starts are excluded. Do not reuse synthetic or private speech without permission.
4. Credit and share the work with upstream cohere-metal; invite comparison on M1/M2/M3/M4/M5 hardware. A reproducible benchmark issue is more valuable than a blanket "fastest" headline.
5. Publish the measured figures on X, the Apple Silicon/ASR developer community, and a Show HN-style technical post only where the community permits self-promotion. Lead with measurements and a reproducible command; do not spam replies or imply affiliation.

## Copy-ready X thread (post after publishing)

1. I added a hybrid Neural Engine + Metal backend to cohere-metal. On my M1 Pro: 122× real time vs 93× for Metal on 160 matched LibriSpeech clips, with the same 1.67% WER. Full test-clean: 113× vs the fastest Metal control at 103×. 🧵
2. The trick: keep Metal's audio frontend and INT4 decoder. Core ML handles the 24 Conformer blocks, with ANE preferred for 3,190 encoder operations in the compute plan. One Core ML prediction per clip, not per token.
3. Full test-clean: 2,620 clips / 5.4 h. Metal 103× → hybrid 113× → Metal 88×. Median 62.7 → 46.9 ms, WER 1.77% → 1.78%. Longer clips fall back to Metal; p95 is not a guaranteed win.
4. The 256-frame FP16 encoder failed the numerical gate. Mixed precision corrected the error but Core ML preferred CPU. I kept the qualified 64/128-frame buckets. The 0.2.1 release also makes the library consumable by SwiftPM apps and preserves its measured accuracy.
5. MIT source, Apache-2.0 model, independent fork of Bradley Farquharson's cohere-metal. Fully local inference after export. Code, raw benchmark receipts and reproducible scripts: https://github.com/Selich/cohere-metal-coreml

**Suggested reply to upstream:** Excellent Metal engine! I kept your INT4 decoder and added a Core ML encoder. On my M1 Pro, the matched 160-clip pilot improved from 93× to 122× real time at identical WER. Thanks for making the original open source.

**Suggested reply to cross-chip questions:** The hybrid results are M1 Pro only. Upstream's M5 Pro Metal numbers are on a different chip. I'd love matched Metal/hybrid/Metal results from other Apple Silicon users.

## What to ask contributors for

Open an issue with: Apple chip, RAM, macOS/SDK, release version, compute-unit setting, bucket list, model revision and the JSONL/analysis files from `bench/hybrid.sh`. Report startup separately, no missing clips, normalized WER and p50/p95 latency. Tests on different machines should not be merged into a speedup number without a same-machine control.

## Next opportunities

- Measure cold/warm start overhead and energy per minute of audio. Prioritize persistent engine integration over cold CLI invocation for dictation.
- Qualify newer Apple Silicon chips and additional languages with matched references; benchmark concurrent workloads before promising GPU headroom.
- Build an independent, privacy-first GUI/dictation workflow around the engine. Keep source/model notices, local audio default and clear limitations. Publish a simple setup experience before pursuing commercial distribution.
