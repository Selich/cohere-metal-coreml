"""Run a bounded, local benchmark before pushing changed inference code.

No network access, automatic commits, or uploads. A refreshed report must be
reviewed and committed; the next push reuses it for identical inputs/code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path

from readme_report import (
    ARMS,
    LATEST,
    ROOT,
    read_json,
    refresh,
    valid_label,
    validate_metrics,
)

SOURCE = (
    "Package.swift",
    "Sources",
    "tools",
    "bench/hybrid.sh",
    "bench/compare_hybrid.py",
    "bench/score.py",
    "bench/prepush.py",
)


def command(*args: str, timeout: int = 30) -> str:
    return subprocess.check_output(args, cwd=ROOT, text=True, timeout=timeout).strip()


def config(key: str, default: str = "") -> str:
    result = subprocess.run(
        ["git", "config", "--local", "--get", key],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else default


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def file_tree(path: Path) -> str:
    files = sorted(p for p in path.rglob("*") if p.is_file() and p.name != ".DS_Store")
    if not files:
        raise ValueError(f"empty model bundle: {path}")
    return hashlib.sha256(
        json.dumps([(str(p.relative_to(path)), digest(p)) for p in files]).encode()
    ).hexdigest()


def fingerprint(data: Path, mode: str, python: str, label: str) -> tuple[str, dict]:
    prefix = "" if mode == "full" else "pilot-"
    manifest, refs = (data / f"{prefix}{name}.jsonl" for name in ("manifest", "refs"))
    if not manifest.is_file() or not refs.is_file():
        raise ValueError(
            f"Prepared benchmark files not found in {data} ({manifest.name}, {refs.name}); "
            "prepare the dataset or unset cohere.benchmarkData"
        )
    if command("git", "status", "--porcelain", "--untracked-files=all", "--", *SOURCE):
        raise ValueError(
            "Commit inference/benchmark source changes before benchmarking a push"
        )
    weights = Path(
        os.environ.get("COHERE_METAL_DIR") or Path.home() / ".cache/cohere-metal/nano"
    )
    coreml = Path(os.environ.get("COHERE_COREML_DIR") or weights / "coreml")
    # Qualified runtime accepts 64 and 128 only; fingerprint what it actually loads.
    models = {}
    for n in (64, 128):
        for ext in ("mlmodelc", "mlpackage"):
            p = coreml / f"encoder-{n}.{ext}"
            if p.is_dir():
                models[str(n)] = file_tree(p)
                break
    if not models:
        raise ValueError(
            "No qualified Core ML model bundles; follow README export instructions"
        )
    clips = [json.loads(line) for line in manifest.read_text().splitlines()]
    if not clips:
        raise ValueError("empty benchmark manifest")
    audio = [(row["id"], digest(Path(row["wav"]))) for row in clips]
    inputs = {
        "source_tree": hashlib.sha256(
            command("git", "ls-tree", "-r", "HEAD", "--", *SOURCE).encode()
        ).hexdigest(),
        "manifest_sha256": digest(manifest),
        "refs_sha256": digest(refs),
        "audio_sha256": hashlib.sha256(json.dumps(audio).encode()).hexdigest(),
        "weights": {
            name: digest(weights / name)
            for name in ("index.json", "weights.bin", "vocab.json")
        },
        "coreml_bundles": models,
        "chip": command("sysctl", "-n", "machdep.cpu.brand_string"),
        "macos": command("sw_vers", "-productVersion"),
        "swift": command("swift", "--version"),
        "sdk": command("xcrun", "--sdk", "macosx", "--show-sdk-version"),
        "scorer": command(
            python,
            "-c",
            "import sys, transformers; print(sys.version); print(transformers.__version__)",
        ),
        "mode": mode,
        "label": label,
        "decoder": "INT4",
        "units": "ane",
        "prompt": "verbatim",
    }
    return hashlib.sha256(
        json.dumps(inputs, sort_keys=True).encode()
    ).hexdigest(), inputs


def admit() -> None:
    pressure = command("memory_pressure", "-Q")
    power = command("pmset", "-g", "batt")
    free = re.search(r"free percentage: (\d+)%", pressure)
    battery = re.search(r"(\d+)%;", power)
    if (
        not free
        or int(free[1]) < 35
        or "AC Power" not in power
        or (battery and int(battery[1]) < 25)
    ):
        raise ValueError(
            "Benchmark admission refused: use AC power, battery >=25% if present, and >=35% free memory. No other process is stopped."
        )


def run_bounded(
    args: list[str], timeout: int, env: dict[str, str] | None = None
) -> None:
    proc = subprocess.Popen(args, cwd=ROOT, env=env, start_new_session=True)
    try:
        if proc.wait(timeout=timeout):
            raise subprocess.CalledProcessError(proc.returncode, args)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        raise


def snapshot(run: Path, label: str, stamp: str, inputs: dict, commit: str) -> dict:
    metrics = read_json(run / "analysis.json")["all"]
    validate_metrics(metrics)
    if (
        max(
            metrics["hybrid-ane"]["wer"] - metrics[arm]["wer"]
            for arm in ("metal-before", "metal-after")
        )
        > 0.001
    ):
        raise ValueError(
            "Hybrid WER exceeds the 0.10 percentage-point regression gate; raw receipts retained"
        )
    meta = {arm: read_json(run / f"{arm}.jsonl.meta.json") for arm in ARMS}
    hybrid = meta["hybrid-ane"]
    # Only aggregate metrics, approved labels and fingerprints leave ignored runs.
    valid_label(hybrid["chip"])
    valid_label(hybrid["version"])
    valid_label(commit)
    for arm in ARMS:
        if meta[arm]["failed"] != 0 or meta[arm]["clips"] != metrics[arm]["clips"]:
            raise ValueError("failed/incomplete benchmark cannot update README")
    return {
        "schema": 1,
        "label": label,
        "date": date.today().isoformat(),
        "fingerprint": stamp,
        "source_commit": commit,
        "chip": hybrid["chip"],
        "version": hybrid["version"],
        "inputs": inputs,
        "metrics": metrics,
        "load_s": {arm: meta[arm]["load_s"] for arm in ARMS},
        "receipts_sha256": {arm: digest(run / f"{arm}.jsonl") for arm in ARMS},
    }


def publish(report: dict) -> None:
    dest = ROOT / LATEST
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    temp.replace(dest)
    refresh(ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, help="prepared public benchmark data directory"
    )
    parser.add_argument("--mode", choices=("pilot", "full"))
    parser.add_argument("--label")
    parser.add_argument(
        "--python", help="Python containing pinned exporter/scorer dependencies"
    )
    parser.add_argument(
        "--hook", action="store_true", help="read outgoing ref records from Git"
    )
    args = parser.parse_args()
    data = args.data or config("cohere.benchmarkData")
    if args.hook:
        refs = [line.split() for line in sys.stdin if line.strip()]
        branches = [
            row
            for row in refs
            if len(row) == 4 and row[2].startswith("refs/heads/") and row[1] != "0" * 40
        ]
        if not branches:
            data = ""
        elif any(row[1] != command("git", "rev-parse", "HEAD") for row in branches):
            raise ValueError(
                "Benchmark hook supports pushing the checked-out branch only; check out other branches first"
            )
    if not data:
        if refresh(ROOT, check=True):
            raise ValueError(
                "Generated benchmark files are stale; run python3 bench/readme_report.py"
            )
        print("Benchmark report is consistent; no hardware benchmark configured.")
        return
    data = Path(data).expanduser().resolve()
    mode = args.mode or config("cohere.benchmarkMode", "pilot")
    if mode not in ("pilot", "full"):
        raise ValueError("benchmark mode must be pilot or full")
    label = valid_label(
        args.label
        or config(
            "cohere.benchmarkLabel",
            "LibriSpeech pilot" if mode == "pilot" else "LibriSpeech full",
        )
    )
    python = args.python or config(
        "cohere.benchmarkPython", str(ROOT / ".venv/bin/python")
    )
    # Fresh snapshots still require exact input hashes; no GPU is used in that path.
    stamp, inputs = fingerprint(data, mode, python, label)
    commit = command("git", "rev-parse", "HEAD")
    latest = ROOT / LATEST
    if latest.exists() and read_json(latest).get("fingerprint") == stamp:
        if refresh(ROOT, check=True):
            raise ValueError(
                "Generated figures are stale; run python3 bench/readme_report.py"
            )
        if args.hook and command(
            "git",
            "status",
            "--porcelain",
            "--",
            "README.md",
            str(LATEST),
            "docs/figures/benchmark-*.svg",
        ):
            raise ValueError("Commit refreshed benchmark files before pushing")
        print(
            "Benchmark snapshot matches code, data, model and environment; no rerun needed."
        )
        return
    admit()
    run_bounded(["swift", "build", "-c", "release"], 600)
    admit()
    base = ROOT / "bench/data/prepush-runs"
    base.mkdir(parents=True, exist_ok=True)
    run = Path(
        tempfile.mkdtemp(
            prefix=datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-"), dir=base
        )
    )
    # Explicit binary prevents a stale COHERE_BIN override; no network or exports.
    env = dict(
        os.environ, PYTHON=python, COHERE_BIN=str(ROOT / ".build/release/cohere-metal")
    )
    args_run = [str(ROOT / "bench/hybrid.sh"), str(data), str(run)]
    if mode == "full":
        args_run.append("--full")
    print(f"Benchmark receipts: {run}", flush=True)
    run_bounded(args_run, 1200, env)
    # Ensure input and source identity did not change while measuring.
    if stamp != fingerprint(data, mode, python, label)[0]:
        raise ValueError("Benchmark inputs changed during run; README not updated")
    publish(snapshot(run, label, stamp, inputs, commit))
    if args.hook:
        raise ValueError(
            "Benchmark report refreshed. Review and commit README, figures and aggregate snapshot, then push again."
        )
    print("Benchmark report refreshed; review and commit generated outputs.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        raise SystemExit(str(error)) from error
