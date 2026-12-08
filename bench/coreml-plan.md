# Core ML hybrid pilot — 2026-12-08

Question: does moving the 24 Conformer blocks and final RMSNorm to Core ML, keeping exactly the same Metal mel, subsampler, cross-KV and INT4 decoder, improve warm end-to-end latency on the M1 Pro (16 GB)?

- Control: commit 4b6b50d Metal path, int4 decoder, verbatim. Candidate: hybrid using the same exported weights; ANE+CPU first, GPU+CPU/all diagnostic alternatives if needed. Explicit unsupported-length fallback tracked; do not conflate with hybrid acceleration.
- Preflight: build, compare masked vs exact-length encoder and PyTorch reference activations, transcribe short real speech. Inspect Core ML compute plan; predicted placement is not timing.
- Fixed input: LibriSpeech test-clean, sorted IDs; use a duration-stratified fixed subset for pilot if full set is too expensive, retain IDs and inputs. No subset chosen from results. Frozen 160 clips (40 each in duration strata 0–2.56, 2.56–5.12, 5.12–7.68, 7.68–10.24 s, sorted evenly spaced IDs, see coreml_subset.py); buckets 64/128, all expected to run hybrid. Three evaluations control/candidate/control on same ordered clips, no concurrent benchmark GPU jobs, AC power. Record failures, WER, RTFx, p50/p95, warm-up and loading separately. Benchmark plan is local only, using public model/data, no paid resources.
- Accept only if candidate beats both control runs by >5% in RTFx without meaningful latency regression or >0.10 percentage point WER increase; no failed clips, and compute plan must be inspected before claiming ANE placement. Otherwise keep Metal default. Full-set held-out qualification beyond pilot if necessary. Preserve raw results and tool/version details.
- Budget: temporary local dependencies, weights, LibriSpeech dataset and Core ML packages; no unrelated setting changes or deletion. 16 GB unified memory, run serially; abort on memory pressure or errors. Record whether host was idle; a noisy or abbreviated comparison is diagnostic only.

## Follow-up qualification (after pilot)

Pilot met the gate (93× / 122× / 93× RTFx, equal 1.67% WER). Freeze the same model, backends, compute units and two buckets, now all 2,620 test-clean IDs, three serial evaluations on AC. Long chunks exceeding 128 encoder frames explicitly use Metal; report actual Core ML and Metal chunk counts. This is a hybrid-system comparison, not a claim that every clip runs on ANE. Full-set includes pilot, so also verify non-pilot WER/speed separately. Use persistent compiled packages for both buckets, record load time separately. Same acceptance gate.

## Follow-up long bucket

Full 64/128 hybrid evaluation identified 585 pure-Metal fallback clips; 509 are 10.24 < duration <= 20.48 seconds. Compare all 509 (fixed IDs, separate C/A/C) using only a 256-frame package; remaining >20.48 clips still Metal. Do not conflate a long-only win with a measured full-set 3-bucket result. Same WER and failure criteria, test both throughput and p95. No 448-frame package unless separately qualified.

FP16 256 preflight rejected: on 131 valid frames, FP32 padding/reference relative RMSE 9.6e-7, but Core ML FP16 relative RMSE 14.16% (cosine 0.99002), vs predefined <=5%; no long benchmark run. Follow-up changes only compute precision: FP16 conv/matmul/linear, retain other ops FP32. Same audio, padding, weights, bucket and gate. Run 509-clip C/A/C only if numerical gate passes and preferred ANE estimated-cost weight is >=90%; otherwise reject, no statement of performance gain.

Mixed 256 preflight: padded-vs-reference 9.6e-7, Core ML-vs-reference relative RMSE 0.7938%, cosine 0.9999685, finite. Core ML compute plan preferred CPU for 3,672 operations, no estimated costs, and logged ANECompiler failure. Rejected (placement gate not met). No 509-clip timed run; both rejected candidates retained as receipts, not production packages. Default two-bucket configuration remains opt-in: pilot passed accuracy/throughput/tail gate; full throughput and median improved but p95 regressed versus faster control, so no universal latency claim.
