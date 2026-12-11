#!/bin/zsh
# Matched control/candidate/control, using a prepared LibriSpeech manifest and Core ML packages.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$here/.."
data="${1:?Usage: bench/hybrid.sh DATA RUN_DIR}"
run="${2:?Usage: bench/hybrid.sh DATA RUN_DIR [--full|--long]}"
py="${PYTHON:-$root/.venv/bin/python}"
[[ -x "$py" ]] || py=python3
bin="${COHERE_BIN:-$root/.build/release/cohere-metal}"
[[ -x "$bin" ]] || { echo 'Build with swift build -c release first.' >&2; exit 2; }
mkdir -p "$run"
if [[ "${3:-}" == --full ]]; then
  manifest="$data/manifest.jsonl"
  refs="$data/refs.jsonl"
elif [[ "${3:-}" == --long ]]; then
  manifest="$data/long-manifest.jsonl"
  refs="$data/long-refs.jsonl"
else
  manifest="$data/pilot-manifest.jsonl"
  refs="$data/pilot-refs.jsonl"
fi
[[ -f "$manifest" && -f "$refs" ]]
export COHERE_METAL_INT4=all
for name in metal-before hybrid-ane metal-after; do
  for output in "$run/$name.jsonl" "$run/$name.jsonl.meta.json"; do
    [[ ! -e "$output" ]] || { echo "Refusing overwrite: $output" >&2; exit 2; }
  done
done
for output in "$run/analysis.json" "$run/scores.txt" "$run/memory-pressure.txt"; do
  [[ ! -e "$output" ]] || { echo "Refusing overwrite: $output" >&2; exit 2; }
done
for name in metal-before hybrid-ane metal-after; do
  backend=metal
  [[ "$name" != hybrid-ane ]] || backend=hybrid
  "$bin" eval --manifest "$manifest" --out "$run/$name.jsonl" --backend "$backend" --coreml-units ane --verbatim
  memory_pressure -Q >> "$run/memory-pressure.txt"
done
# Validate matched clips and configuration before publishing either score report.
analysis=$("$py" "$here/compare_hybrid.py" "$refs" "$run")
printf '%s\n' "$analysis" > "$run/analysis.json"
"$py" "$here/score.py" "$refs" "$run/metal-before.jsonl" "$run/hybrid-ane.jsonl" "$run/metal-after.jsonl" | tee "$run/scores.txt"
