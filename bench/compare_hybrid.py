"""Validate matched benchmark IDs and report speed/WER for all and covered subsets."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from score import edits, normalize


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def metrics(rows: list[dict], refs: dict[str, dict]) -> dict:
    times = sorted(row["proc_s"] for row in rows)
    texts = [
        (normalize(refs[row["id"]]["ref"]).split(), normalize(row["hyp"]).split())
        for row in rows
    ]
    errors = sum(edits(ref, hyp) for ref, hyp in texts)
    words = sum(len(ref) for ref, _ in texts)
    audio = sum(refs[row["id"]]["dur"] for row in rows)
    return {
        "clips": len(rows),
        "audio_s": audio,
        "proc_s": sum(times),
        "word_errors": errors,
        "reference_words": words,
        "wer": errors / words,
        "rtfx": audio / sum(times),
        "p50_ms": statistics.median(times) * 1000,
        "p95_ms": times[int(len(times) * 0.95)] * 1000,
        "coreml_chunks": sum(row["coreml_chunks"] for row in rows),
        "metal_chunks": sum(row["metal_chunks"] for row in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("refs", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--exclude-pilot", type=Path, help="also report clips outside these IDs"
    )
    args = parser.parse_args()
    refs = {r["id"]: r for r in read_rows(args.refs)}
    names = ("metal-before", "hybrid-ane", "metal-after")
    arms = [read_rows(args.run / f"{name}.jsonl") for name in names]
    ids = list(refs)
    for name, rows in zip(names, arms):
        if [row["id"] for row in rows] != ids or any("hyp" not in row for row in rows):
            raise SystemExit(f"{name}: missing, failed, duplicate, or reordered clip")
    candidate = arms[1]
    groups = {
        "all": set(ids),
        "coreml_only": {
            r["id"] for r in candidate if r["coreml_chunks"] and not r["metal_chunks"]
        },
        "metal_only": {
            r["id"] for r in candidate if r["metal_chunks"] and not r["coreml_chunks"]
        },
    }
    if args.exclude_pilot:
        groups["outside_pilot"] = set(ids) - {
            r["id"] for r in read_rows(args.exclude_pilot)
        }
    report = {}
    for group, selected in groups.items():
        if not selected:
            continue
        data = {
            name: metrics([r for r in rows if r["id"] in selected], refs)
            for name, rows in zip(names, arms)
        }
        data["identical_hybrid_vs_before"] = sum(
            a["hyp"] == b["hyp"]
            for a, b in zip(arms[0], candidate)
            if a["id"] in selected
        )
        data["speedup_vs_before"] = (
            data["hybrid-ane"]["rtfx"] / data["metal-before"]["rtfx"]
        )
        data["speedup_vs_after"] = (
            data["hybrid-ane"]["rtfx"] / data["metal-after"]["rtfx"]
        )
        report[group] = data
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
