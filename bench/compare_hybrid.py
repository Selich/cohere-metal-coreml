"""Validate matched benchmark IDs and report speed/WER for all and covered subsets."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

ARM_BACKENDS = {"metal-before": "metal", "hybrid-ane": "hybrid", "metal-after": "metal"}
MATCHED_FIELDS = (
    "engine",
    "model",
    "mode",
    "int4",
    "coreml_units",
    "chip",
    "macos",
    "timing",
)


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def validate_references(rows: list[dict]) -> dict[str, dict]:
    refs = {}
    for row in rows:
        cid, duration = row.get("id"), row.get("dur")
        if (
            not isinstance(cid, str)
            or not cid
            or cid in refs
            or not isinstance(row.get("ref"), str)
        ):
            raise SystemExit(
                "reference IDs must be unique, nonempty, and have reference text"
            )
        if (
            type(duration) not in (int, float)
            or not math.isfinite(duration)
            or duration < 0
        ):
            raise SystemExit(f"invalid duration for {cid}")
        refs[cid] = row
    if not refs:
        raise SystemExit("empty reference file")
    return refs


def validate_arm(
    name: str, rows: list[dict], ids: list[str], *, backend: str | None = None
) -> None:
    if [row.get("id") for row in rows] != ids:
        raise SystemExit(f"{name}: missing, duplicate, or reordered clip")
    for row in rows:
        duration = row.get("proc_s")
        if (
            not isinstance(row.get("hyp"), str)
            or "error" in row
            or type(duration) not in (int, float)
            or not math.isfinite(duration)
            or duration <= 0
        ):
            raise SystemExit(f"{name}: failed or invalid timing for {row['id']}")
        if any(
            type(row.get(field)) is not int or row[field] < 0
            for field in ("coreml_chunks", "metal_chunks")
        ):
            raise SystemExit(f"{name}: invalid backend counts for {row['id']}")
        if backend == "metal" and row["coreml_chunks"] != 0:
            raise SystemExit(f"{name}: Metal control used Core ML for {row['id']}")


def read_metadata(path: Path) -> dict:
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise SystemExit(f"cannot read benchmark metadata {path}: {error}") from error
    if not isinstance(value, dict):
        raise SystemExit(f"invalid benchmark metadata {path}")
    return value


def validate_hybrid_metadata(metadata: dict[str, dict], clip_count: int) -> None:
    """Require the bracketed runs to differ only in encoder backend.

    Historical runs predating version and decoder_prenorm metadata remain
    comparable if all three arms lack those fields. Never mix known and unknown
    settings in the same comparison.
    """
    for name, backend in ARM_BACKENDS.items():
        meta = metadata[name]
        if meta.get("backend") != backend or meta.get("coreml_units") != "ane":
            raise SystemExit(f"{name}: unexpected backend or Core ML compute units")
        if (
            type(meta.get("clips")) is not int
            or meta["clips"] != clip_count
            or type(meta.get("failed")) is not int
            or meta["failed"] != 0
        ):
            raise SystemExit(f"{name}: metadata clip count or failures do not match")
        for field in MATCHED_FIELDS:
            if not isinstance(meta.get(field), str) or (
                field != "int4" and not meta[field]
            ):
                raise SystemExit(f"{name}: missing or invalid {field} metadata")
        if "version" in meta and (
            not isinstance(meta["version"], str) or not meta["version"]
        ):
            raise SystemExit(f"{name}: invalid version metadata")
        if "decoder_prenorm" in meta and type(meta["decoder_prenorm"]) is not bool:
            raise SystemExit(f"{name}: invalid decoder_prenorm metadata")
    baseline = metadata["metal-before"]
    for name in ("hybrid-ane", "metal-after"):
        for field in (*MATCHED_FIELDS, "version", "decoder_prenorm"):
            if (field in metadata[name]) != (field in baseline) or metadata[name].get(
                field
            ) != baseline.get(field):
                raise SystemExit(f"{name}: mismatched {field} metadata")


def metrics(rows: list[dict], refs: dict[str, dict]) -> dict:
    # Import the optional text normalizer only when scoring, not validating.
    from score import edits, normalize

    times = sorted(row["proc_s"] for row in rows)
    texts = [
        (normalize(refs[row["id"]]["ref"]).split(), normalize(row["hyp"]).split())
        for row in rows
    ]
    errors = sum(edits(ref, hyp) for ref, hyp in texts)
    words = sum(len(ref) for ref, _ in texts)
    audio = sum(refs[row["id"]]["dur"] for row in rows)
    if words == 0:
        raise SystemExit("cannot score a group with zero reference words")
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
    refs = validate_references(read_rows(args.refs))
    names = tuple(ARM_BACKENDS)
    metadata = {
        name: read_metadata(args.run / f"{name}.jsonl.meta.json") for name in names
    }
    validate_hybrid_metadata(metadata, len(refs))
    arms = [read_rows(args.run / f"{name}.jsonl") for name in names]
    ids = list(refs)
    for name, rows in zip(names, arms):
        validate_arm(name, rows, ids, backend=ARM_BACKENDS[name])
    candidate = arms[1]
    groups = {
        "all": set(ids),
        "coreml_only": {
            r["id"] for r in candidate if r["coreml_chunks"] and not r["metal_chunks"]
        },
        "metal_only": {
            r["id"] for r in candidate if r["metal_chunks"] and not r["coreml_chunks"]
        },
        "mixed": {
            r["id"] for r in candidate if r["metal_chunks"] and r["coreml_chunks"]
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
