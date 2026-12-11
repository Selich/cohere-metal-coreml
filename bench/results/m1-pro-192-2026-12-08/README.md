# Experimental 192-frame Core ML encoder — M1 Pro, 2026-12-08

This follow-up tested 371 LibriSpeech test-clean clips that exceeded the existing 128-frame bucket but fit a 192-frame bucket (about 10.24–15.36 s, 4,661.49 s total). It used a single FP16 192-frame package, the same Nano weights and INT4 Metal decoder, CPU + ANE Core ML configuration, verbatim mode, batch size one. M1 Pro, 16 GB, macOS 26.7.3; runtime version reported 0.2.1, source and binary hashes in `protocol.json`. Decoder pre-normalization was disabled. The original dataset and model are not redistributed.

| Backend | RTFx ↑ | WER ↓ | p50 ms ↓ | p95 ms ↓ | Load s |
|---|---:|---:|---:|---:|---:|
| Metal before | 115.11 | 1.427% | 106.72 | 127.75 | 0.70 |
| Hybrid 192 | **154.68** | 1.443% | **81.12** | **93.36** | 28.00 |
| Metal after | 115.63 | 1.427% | 106.55 | 127.60 | 0.14 |

![Warm throughput for the experimental 192-frame encoder and two Metal controls](throughput.png)

Compared with the faster control, warm throughput was 33.78% higher; p95 was 26.83% lower, and WER increased by 0.0158 percentage points. All 371 clips were routed to Core ML in the hybrid run, zero failed, and 359 transcripts matched Metal-before exactly. These measurements exclude audio decoding, initialization and warm-up; the load penalty is separate. The initial interrupted control was excluded due to competing workload; the three arms in this directory were from the subsequent fresh run. This is not a new full-corpus result or a claim about the combined 64/128/192 configuration.

Preflight used three real utterances at 129, 160 and 192 encoder frames. Relative RMSE vs FP32 was 1.19%, 1.14%, 1.12%, respectively; planned ANE estimated-cost fraction was 99.952% in each case. The gates were <=5% error, >=90% ANE planned cost and <=0.2% padded/exact FP32 error. Timing acceptance used >5% throughput gain against both controls, <=0.10 percentage-point WER increase and <=3% p95 regression; all passed for this subset. The default buckets remain 64/128 until combined qualification.

## Recompute

`preflight.json` and `protocol.json` retain the numerical checks and source/weight/input fingerprints; the three result JSONL files, sidecars, `analysis.json`, `summary.json` and reference IDs/text preserve the completed comparison. The data is derived from LibriSpeech test-clean. Use the repository's pinned normalizer dependencies:

```bash
.venv/bin/python bench/compare_hybrid.py bench/results/m1-pro-192-2026-12-08/refs.jsonl bench/results/m1-pro-192-2026-12-08
```

The plot is a visualization of the existing run, not a new measurement.
