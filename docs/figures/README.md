# Figures

- `benchmark-throughput-{light,dark}.svg` and `benchmark-latency-{light,dark}.svg`: deterministic SVGs rendered in `README.md` by `python3 bench/readme_report.py` from the three historical matched analyses (and optionally the latest validated pre-push snapshot). `python3 bench/readme_report.py --check` enforces zero drift in CI.
- `stage-timing-{light,dark}.png`: embedded in [docs/coreml-roadmap.md](../coreml-roadmap.md). Sums `encoder_s` and `decoder_s` from the full run's three JSONL arms across the 2,035 IDs where the hybrid arm had `coreml_chunks > 0`, rounded to three decimals.
- `throughput-{light,dark}.png`: static PNG counterparts of the historical throughput comparison (from `all` and `coreml_only` in [full analysis](../../bench/results/m1-pro-hybrid-2026-12-08/full/analysis.json) and `all` in [pilot analysis](../../bench/results/m1-pro-hybrid-2026-12-08/pilot/analysis.json)), retained for contexts that do not support SVG uploads (such as social posts).

All values come directly from recorded receipts; no timings are synthesized.
