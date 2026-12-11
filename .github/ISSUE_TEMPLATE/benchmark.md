---
name: Apple Silicon benchmark report
about: Share matched Metal/Core ML results on an Apple Silicon Mac
title: '[Benchmark] Chip / model version'
labels: ''
assignees: ''
---

**Environment**
- Chip and RAM:
- macOS / SDK / Swift version:
- `cohere-metal --version` and exact Git commit:
- Model revision, Core ML buckets, compute units:
- Decoder INT4 roles, `--decoder-prenorm` state, experimental flags:

**Method**
- Dataset and clip counts (pilot or full test-clean):
- AC power and competing workloads:
- `bench/hybrid.sh` run (Metal before / hybrid / Metal after):

**Results**
Attach the scores, analysis and metadata JSON; state any failures and fallback counts. Include loading time separately and note if any experimental buckets were enabled. Do not attach private audio or credentials.
