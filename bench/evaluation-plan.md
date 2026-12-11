# Evaluation plan: next benchmarks

The historical results use LibriSpeech test-clean (2,620 clips). The 160-clip pilot and 371-clip 192-frame experiment are subsets of that corpus, not independent external test sets. The next evaluation should test both harder speech and the file lengths users actually transcribe. The runtime currently exports English prompts, so do not combine multilingual model-card numbers with our own results.

## Selected public benchmarks

| Priority | Dataset | Purpose |
|---|---|---|
| 1 | [LibriSpeech test-clean](https://www.openslr.org/12), full official split | Standard comparison and continuity with the historical results. |
| 2 | [LibriSpeech test-other](https://www.openslr.org/12), full official split | More challenging English read speech; next independent quality check. |
| 3 | [Earnings-22](https://arxiv.org/abs/2203.15591), long-form test set | Established real-world long-form comparison; test whole-file chunking and file-level throughput. Run after the LibriSpeech splits are qualified. |

The 160-clip LibriSpeech pilot is an inexpensive local regression check for pre-push, not a new headline dataset. Do not expand the suite to every leaderboard dataset. Use the same selected public splits and reference normalization for each engine. The [Open ASR Leaderboard](https://github.com/huggingface/open_asr_leaderboard) provides broader context, but these three results alone are not its official overall score.

Coding-generation benchmarks are for a **separate local LLM** report (HumanEval+ and SWE-bench Lite), not for this speech model. Do not report a code-generation score as ASR accuracy.

## Run test-other

Build and export Metal and the qualified Core ML packages as described in the README. Download and unpack [test-other](https://www.openslr.org/12) using the dataset instructions; point the preparation script at the extracted split. From the repository root:

```bash
.venv/bin/python bench/prep.py /path/to/LibriSpeech/test-other bench/data/test-other
bench/hybrid.sh bench/data/test-other bench/data/test-other-run1 --full
```

The runner brackets hybrid with Metal and validates matched IDs and metadata. Use a fresh run directory; record dataset/source/model revision, package hashes, chip, RAM, OS, toolchain and compute units. Record startup separately from warm inference. This command tests the qualified default 64/128 Core ML packages, **not** the experimental 192-frame addition. The other datasets require a verified manifest and reference adapter; do not reuse the LibriSpeech parser on incompatible formats.

## Compare the engines, not different hardware

1. Metal-only baseline: same weights and INT4 decoder as hybrid.
2. Qualified 64/128 CPU+ANE hybrid; qualify 192 and compression separately against this backend before combining them.
3. Official Cohere Nano in PyTorch/MPS using the same model revision and prompt as a reference/runtime comparison.
4. Where practical, local Parakeet (e.g. FluidAudio) and Whisper (e.g. WhisperKit or whisper.cpp) on the **same Mac**; pin versions, precision and decoding settings. Cross-model WER comparisons and speed comparisons are meaningful only on identical inputs and timing boundaries. Do not mix upstream M5 Pro results with M1 Pro timings.

Keep single-clip latency (batch size one) separate from batched/offline throughput. Report normalized micro WER (total edits / total reference words), error counts, RTFx, p50/p95, cold and warm model load, peak process memory (not total unified-memory use), package disk size, failures, exact transcript parity and Core ML routing. For long-form, score full-file transcripts, record whole-file end-to-end RTFx including decoding/resampling as a separate metric, use the same segmentation policy for same-model controls, and never compare full-file p95 against short-clip p95. Include duration strata and tail latency; do not omit failed clips. Evaluate optional energy only with an explicit power measurement protocol.

Use AC power, no competing accelerator workload, serial bracketed controls and same order/inputs. Retain per-clip receipts, adaptation version/hash and scoring command. Freeze IDs and acceptance gates before measurement; for speed improvements require >5% RTFx over both controls, <=0.10 percentage point WER increase, zero failures, and <=3% p95 regression. Any changed input/normalizer requires a fresh baseline. The current scorer uses Whisper's English normalizer with no British-to-American spelling map; it is not a claim of identical official leaderboard scoring. Repeat promising comparisons on different Apple chips with their own same-machine controls.

## Dataset and evaluation references

- Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur, [*LibriSpeech: An ASR Corpus Based on Public Domain Audio Books*](https://doi.org/10.1109/ICASSP.2015.7178964), IEEE ICASSP 2015.
- Miguel Del Rio, Peter Ha, Quinten McNamara, Corey Miller and Shipra Chandra, [*Earnings-22: A Practical Benchmark for Accents in the Wild*](https://arxiv.org/abs/2203.15591), 2022 arXiv preprint (conference publication unverified).
- Alec Radford et al., [*Robust Speech Recognition via Large-Scale Weak Supervision*](https://proceedings.mlr.press/v202/radford23a.html), ICML 2023. Whisper evaluation normalization background.

All tests above are proposed unless linked to a completed benchmark receipt in the README. Public availability does not establish that an evaluation set was absent from model training.
