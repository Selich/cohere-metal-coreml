# Core ML performance roadmap

The goal is lower end-to-end latency on Apple Silicon without changing the model, prompt, or transcript quality. Metal remains the default; everything below is either a historical observation or a proposed experiment, not a promised speedup.

## Where time goes today

The [original full test-clean run](../bench/results/m1-pro-hybrid-2026-12-08/) included 2,035 clips routed to Core ML and 585 falling back to Metal. The latter accounted for **46.5% of total hybrid inference time** (80.39 of 172.72 s). On the 2,035 covered clips, the timed Core ML call (including input/output handling) accounted for 38.46 of 92.33 s, while the decoder accounted for 46.79 s. These are aggregate historical timings, not hardware utilization measurements.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/stage-timing-dark.png">
  <img alt="Aggregate stage time on 2,035 matched clips: encoder/frontend/cross-KV and decoder for both Metal controls and hybrid" src="figures/stage-timing-light.png">
</picture>

These stage measurements include the frontend, host wait and cross-KV/prompt embedding in the encoder field. The decoder time is the remainder after that stage, not an isolated GPU kernel timer. The controls differed, so do not treat differences in decoder timing as a direct effect of Core ML.

## Priorities

| Priority | Experiment | Why / first test |
| --- | --- | --- |
| 1 | Qualify the **192-frame** encoder alongside 64/128 | [The isolated 371-clip experiment](../bench/results/m1-pro-192-2026-12-08/) already passed its parity, routing, throughput and WER gates. Test the combined configuration on all 2,620 clips against both Metal and the current 64/128 hybrid; measure startup, peak memory and p95 separately. Do not change the default until this is complete. |
| 2 | Compress encoder weights (8-bit, then 6-bit palettization) | The FP16 package is ~677 MiB per bucket. Apple documents that palettization can reduce weight traffic on ANE when supported by the runtime. Export one 128-frame candidate using `coremltools.optimize.coreml`, verify numerical parity and placement, and measure warm prediction, load, package size and RSS against FP16. Only try 4-bit/grouped-channel after accuracy passes. [Apple optimization overview](https://apple.github.io/coremltools/docs-guides/source/opt-overview.html) · [Palettization performance](https://apple.github.io/coremltools/docs-guides/source/opt-palettization-perf.html). |
| 3 | Share bucket weights in one multifunction ML Program | Each static bucket currently carries the same large weights. Core ML's [multifunction model support](https://apple.github.io/coremltools/docs-guides/source/multifunction-models.html) can deduplicate identical tensors. Keep functions fixed-shape, choose via model configuration, and check package bytes, cold/warm load, memory and prediction parity. Shared on-disk weights do not guarantee shared resident memory or faster predictions. |
| 4 | Reduce padding for very short clips; reuse prediction buffers | A 32-frame bucket would target <=2.56 s clips currently padded to 64. Test it separately, including storage and load overhead. Independently instrument `CoreMLEncoder.encode` to separate allocation, input copy, `prediction`, output validation/copy. Reuse per-bucket `MLMultiArray` inputs/masks and test output backing where supported; preserve padding zeroes, stride handling and finite checks. Only optimize measured overhead. [Core ML performance reports](https://developer.apple.com/documentation/coreml/analyzing-a-core-ml-model-s-performance-in-xcode). |
| 5 | Move more sequence-parallel operations into the same Core ML graph | Prototype mel-normalized subsampling before the Conformer, or fold the post-encoder cross-attention KV projections and key normalization into the graph. For the latter, compare the enlarged per-layer KV outputs and host-copy cost against the existing small encoder output. Keep the autoregressive INT4 decoder on Metal unless an independent comparison proves otherwise. Check exact-length vs padded parity at every new boundary. |
| 6 | Overlap ANE encoding and Metal decoding across independent clips | A bounded two-stage pipeline might improve batch/file throughput, not necessarily single-clip latency. Separate buffers and ownership are essential: `Engine` is currently non-thread-safe. Compare serialized and pipelined processing at equal input order, concurrency, peak memory and tail latency. Shared unified-memory bandwidth can negate the overlap benefit. |
| 7 | Explore newer hardware-specific precision and operator paths | Apple documents W8A8 ANE acceleration on A17 Pro/M4-class hardware; do not assume it speeds M1 Pro. Evaluate activation quantization and compute units `ane`/`all`/`gpu` per chip, rather than generalizing from one Mac. A stateful Core ML decoder is a higher-risk research path: it must beat the existing queued INT4 Metal decoder, including per-token dispatch and KV state. [Apple optimization availability](https://apple.github.io/coremltools/docs-guides/source/opt-whats-new.html). |

## Experimental weight compression

The exporter now supports weight-only 8-/6-bit K-means palettization of large projection weights, retaining FP16 compute and keeping the default encoder untouched. Use a separate output directory and the explicit experimental flags; the runtime rejects these precision labels unless opted in. Start with 8 bits:

```bash
.venv/bin/python tools/export_coreml.py --experimental --buckets 128 --palettize-bits 8 --out ~/.cache/cohere-metal/nano/coreml-palette8 --compile
COHERE_COREML_DIR=~/.cache/cohere-metal/nano/coreml-palette8 .build/release/cohere-metal transcribe --backend hybrid --experimental-coreml --coreml-units ane --timing recording.m4a
```

The Core ML Tools 9.0 compression API was verified on a small FP16 convolution (the converted graph contains a LUT decompression op). This is an API preflight only; the real Nano encoder has not yet been exported or measured with palettization. First run `tools/check_coreml.py` against the candidate package and the same real speech inputs, then compare the uncompressed 128-frame model / compressed 128-frame model / uncompressed model under fixed timing and accuracy gates. Do not compare the compressed single-bucket model against a two-bucket model without accounting for routing differences. Capture package size, load time, memory, WER, and speed. Compression is not a claimed acceleration yet.

## Qualification policy

Use an isolated candidate directory, a frozen public corpus, matching model/index hashes and INT4 settings, identical clip order, AC power and no competing accelerator work. Run small real-speech parity and compute-plan checks before timing. Compare control/candidate/control (and use the fastest control for speed claims). Report WER, exact transcripts, failures, RTFx, p50/p95, actual routing, warm/cold load and peak memory. A reasonable initial throughput gate is >5% against both controls with <=0.10 percentage-point WER increase, no failures, and no >3% p95 regression; for placement, inspect the compute plan and compare numerical output (<=5% relative RMSE against FP32, at least 90% estimated cost on ANE). These gates originate from the earlier encoder experiments; use a separate startup/storage gate for deployment-only improvements. A compute plan is not measured hardware utilization.

The 256-frame FP16 and mixed-precision attempts failed numerical parity and ANE placement respectively. Do not retry the same conversion unchanged. If longer context is needed, test the 192-frame integration first and then investigate the numerical instability in the larger attention/normalization graph. Any alternative shape policy must preserve masks and convolution boundary semantics. [Existing experiment plan](../bench/coreml-plan.md).
