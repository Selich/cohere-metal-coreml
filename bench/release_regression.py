"""Bracket a release candidate with the previous executable on the same frozen clips."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from compare_hybrid import metrics, read_rows, validate_arm, validate_references


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--refs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    refs = validate_references(read_rows(args.refs))
    ids = list(refs)
    env = {**os.environ, "COHERE_METAL_INT4": "all"}
    report = {}
    passed = True
    for backend in ("metal", "hybrid"):
        results = {}
        for name, binary in [
            ("old-before", args.old),
            ("new", args.new),
            ("old-after", args.old),
        ]:
            path = args.out / f"{backend}-{name}.jsonl"
            subprocess.run(
                [
                    str(binary),
                    "eval",
                    "--manifest",
                    str(args.manifest),
                    "--out",
                    str(path),
                    "--backend",
                    backend,
                    "--coreml-units",
                    "ane",
                    "--verbatim",
                ],
                env=env,
                check=True,
            )
            results[name] = read_rows(path)
            validate_arm(name, results[name], ids)
        summary = {name: metrics(rows, refs) for name, rows in results.items()}
        comparisons = {}
        for name in ("old-before", "old-after"):
            pairs = list(zip(results[name], results["new"]))
            same = sum(a["hyp"] == b["hyp"] for a, b in pairs)
            same_route = sum(
                (a["coreml_chunks"], a["metal_chunks"])
                == (b["coreml_chunks"], b["metal_chunks"])
                for a, b in pairs
            )
            comparisons[name] = {
                "identical_transcripts": same,
                "identical_backend_counts": same_route,
                "rtfx_ratio": summary["new"]["rtfx"] / summary[name]["rtfx"],
            }
            passed &= same == len(ids) and same_route == len(ids)
        report[backend] = {"metrics": summary, "comparisons": comparisons}
    report["passed"] = passed
    (args.out / "analysis.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit("release text or routing regression detected")


if __name__ == "__main__":
    main()
