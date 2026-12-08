"""Freeze deterministic test-clean pilot or long-bucket qualification inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument(
        "--long", action="store_true", help="all clips with 10.24 < duration <= 20.48 s"
    )
    args = parser.parse_args()
    data = args.data
    manifest = [
        json.loads(line) for line in (data / "manifest.jsonl").read_text().splitlines()
    ]
    refs = {
        row["id"]: row
        for row in map(json.loads, (data / "refs.jsonl").read_text().splitlines())
    }
    chosen = []
    prefix = "long" if args.long else "pilot"
    if args.long:
        chosen = [r for r in manifest if 10.24 < r["dur"] <= 20.48]
    else:
        # Exact frames = floor(samples/160); three ceil-div2 operations. 128 rows covers ~10.24s.
        for lo, hi in [(0, 2.56), (2.56, 5.12), (5.12, 7.68), (7.68, 10.24)]:
            candidates = sorted(
                (r for r in manifest if lo < r["dur"] <= hi), key=lambda r: r["id"]
            )
            n = min(40, len(candidates))
            chosen.extend(
                candidates[(2 * i + 1) * len(candidates) // (2 * n)] for i in range(n)
            )
    chosen.sort(key=lambda r: r["id"])
    for name, rows in [
        (f"{prefix}-manifest", chosen),
        (f"{prefix}-refs", [refs[r["id"]] for r in chosen]),
    ]:
        (data / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"Frozen {len(chosen)} clips, {sum(r['dur'] for r in chosen):.1f}s")


if __name__ == "__main__":
    main()
