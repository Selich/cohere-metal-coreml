# Contributing

Thanks for helping improve this independent research fork of [Bradley Farquharson's cohere-metal](https://github.com/BradleyFarquharson/cohere-metal). The original Swift/Metal engine and optimized decoder are upstream work; [Cohere Labs](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) supplies the speech model. Keep contributions and claims attributable to the right project.

## Before opening a pull request

Use an Apple Silicon Mac with macOS 26 or later and a matching Swift/SDK toolchain. The following checks require no model export, model download or GPU access:

```bash
swift build -c release
python3 -B -m unittest discover -s tests -v
swift run -c release --package-path examples/SwiftConsumer SwiftConsumer --version
```

The [CI workflow](.github/workflows/ci.yml) runs these checks on GitHub's macOS 26 Apple Silicon runner. The normalizer-dependent scoring test is optional in the default environment. To exercise it with the real English normalizer, use the exporter environment from the [quick start](README.md#quick-start):

```bash
.venv/bin/python -B -m unittest discover -s tests -v
```

The structural validator tests use sparse synthetic weight files with exported shape/index metadata; passing them does not prove numerical model parity. CI does not establish ANE placement, real speech accuracy, throughput, or cold-start latency.

## Inference changes and benchmarks

For changes to the encoder, decoder, export or routing, test actual speech with the same model snapshot and inputs on both affected backends. Preserve raw transcript and timing receipts, include failed cases and report setup separately from warm inference. For performance claims use a matched, bracketed comparison on the same chip with the same model revision, decoding mode and quantization. Keep experimental options explicitly opt-in until qualified. See [benchmark reproduction](README.md#reproduce-the-hybrid-benchmarks) and [release validation](bench/release-validation-0.2.1.md).

Report issues using the [benchmark template](.github/ISSUE_TEMPLATE/benchmark.md) when relevant. Include the exact commit, Apple chip, macOS/SDK, model revision and decoder configuration, along with a minimal reproduction. Do not attach private audio, credentials, model artifacts or sensitive paths.

Keep each commit focused and use a concise imperative subject followed by the rationale and validation. Preserve upstream MIT attribution and the separate Apache-2.0 model notice.

## Pre-push benchmark and README refresh

GitHub CI checks the generated benchmark table and SVGs without downloading models. To enable the local pre-push hook, run once inside this checkout (preserve any existing hooks):

```bash
git config --local core.hooksPath .githooks
git config --local cohere.benchmarkData /absolute/path/to/prepared/benchmark-data
git config --local cohere.benchmarkMode pilot
git config --local cohere.benchmarkLabel "LibriSpeech 160-clip pilot"
git config --local cohere.benchmarkPython "$PWD/.venv/bin/python"
```

Use `full` for a complete prepared split (`manifest.jsonl` and `refs.jsonl`), or `pilot` for `pilot-manifest.jsonl` and `pilot-refs.jsonl`. Use only public evaluation data; the default pilot is intentionally short. Existing model weights and qualified Core ML bundles must already be exported. Python 3.12 is required for the fingerprint/scorer. No network or paid providers are invoked by the workflow. The hook checks the committed source, selected audio/reference bytes, weights, Core ML bundles, toolchain and scorer version; it runs the matched bracket on a stale snapshot (AC power and sufficient memory/battery required). It rejects failed or incomplete arms and a hybrid WER increase over 0.10 percentage points against either Metal control; throughput and tail latency remain visible (not guaranteed improvements). It writes raw receipts to ignored `bench/data/prepush-runs/`, and only aggregate metrics and hashes to `bench/results/prepush-latest.json`. It does not automatically commit or publish raw transcripts. If the hook stops a push after refreshing, review and commit the generated README, SVGs and snapshot, then push again. A documentation-only follow-up commit does not require another inference run.

Use `python3 bench/readme_report.py` to regenerate historical figures and tables without inference, and `python3 bench/readme_report.py --check` to verify them; `python3 bench/prepush.py --data PATH --mode full --label "LibriSpeech test-other"` runs or reuses a specific snapshot before committing it. Unset `cohere.benchmarkData` to disable hardware inference while retaining the deterministic report check. The hook handles pushes of the checked-out branch only; release performance claims should still be based on the frozen full evaluation protocol, not the latest pilot. CI never runs the heavy benchmark on untrusted pull requests or pretends hosted hardware matches your device.
