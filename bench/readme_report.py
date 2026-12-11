"""Regenerate benchmark overview and SVGs from validated recorded metrics."""

from __future__ import annotations

import argparse
import html
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START = "<!-- BEGIN GENERATED BENCHMARKS -->"
END = "<!-- END GENERATED BENCHMARKS -->"
ARMS = ("metal-before", "hybrid-ane", "metal-after")
COLORS = ("#3778ad", "#e9a15b", "#70a985")
NAMES = ("Metal before", "Hybrid", "Metal after")
HISTORICAL = (
    ("Full test-clean", "m1-pro-hybrid-2026-12-08/full/analysis.json"),
    ("Short-clip pilot", "m1-pro-hybrid-2026-12-08/pilot/analysis.json"),
    ("Experimental 192 (long subset)", "m1-pro-192-2026-12-08/analysis.json"),
)
LATEST = Path("bench/results/prepush-latest.json")


def read_json(path: Path) -> dict:
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"expected object: {path}")
    return data


def validate_metrics(group: dict) -> None:
    """Fail closed on malformed or internally inconsistent aggregate metrics."""
    for name in ARMS:
        row = group[name]
        for field in ("audio_s", "proc_s", "rtfx", "p50_ms", "p95_ms", "wer"):
            value = row[field]
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name}: invalid {field}")
            if field != "wer" and value == 0:
                raise ValueError(f"{name}: zero {field}")
        for field in (
            "clips",
            "word_errors",
            "reference_words",
            "coreml_chunks",
            "metal_chunks",
        ):
            if type(row[field]) is not int or row[field] < 0:
                raise ValueError(f"{name}: invalid {field}")
        if (
            not row["clips"]
            or not row["reference_words"]
            or row["p95_ms"] < row["p50_ms"]
        ):
            raise ValueError(f"{name}: invalid sample or latency")
        if not math.isclose(
            row["wer"], row["word_errors"] / row["reference_words"], rel_tol=1e-8
        ):
            raise ValueError(f"{name}: inconsistent WER")
        if not math.isclose(row["rtfx"], row["audio_s"] / row["proc_s"], rel_tol=1e-8):
            raise ValueError(f"{name}: inconsistent RTFx")
        if name != "hybrid-ane" and row["coreml_chunks"]:
            raise ValueError(f"{name}: unexpected Core ML routing")
        for field in ("clips", "audio_s", "reference_words"):
            if row[field] != group[ARMS[0]][field]:
                raise ValueError(f"{name}: unmatched {field}")


def valid_label(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9 ._()/+-]{0,63}", value
    ):
        raise ValueError("benchmark label must be 1–64 plain characters")
    return value


def reports(root: Path) -> tuple[list[tuple[str, dict]], dict | None]:
    rows = []
    for label, path in HISTORICAL:
        metrics = read_json(root / "bench/results" / path)["all"]
        validate_metrics(metrics)
        rows.append((label, metrics))
    latest_path = root / LATEST
    latest = read_json(latest_path) if latest_path.exists() else None
    if latest is not None:
        if latest.get("schema") != 1 or not re.fullmatch(
            r"[0-9a-f]{64}", latest["fingerprint"]
        ):
            raise ValueError("invalid latest benchmark snapshot")
        valid_label(latest["label"])
        for field in ("chip", "version", "source_commit", "date"):
            # These fields end up in Markdown, so reject formatting injection.
            valid_label(latest[field])
        validate_metrics(latest["metrics"])
    return rows, latest


def chart(rows: list[tuple[str, dict]], field: str, dark: bool) -> str:
    unit = "×" if field == "rtfx" else " ms"
    title = (
        "Warm throughput (higher is better)"
        if field == "rtfx"
        else "Median latency (lower is better)"
    )
    bg, fg, muted = (
        ("#161b22", "#f0f6fc", "#a1aab5") if dark else ("#ffffff", "#202124", "#57606a")
    )
    width, left, right = 1040, 290, 100
    height = 112 + 105 * len(rows)
    span = width - left - right
    scale = max(group[arm][field] for _, group in rows for arm in ARMS) * 1.1
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
        f'<title>{title}</title>',
        f'<rect width="100%" height="100%" fill="{bg}"/>',
        f'<g font-family="system-ui,sans-serif" fill="{fg}">',
        f'<text x="24" y="32" font-size="24" font-weight="700">{title}</text>',
    ]
    for index, (name, color) in enumerate(zip(NAMES, COLORS)):
        x = left + index * 210
        parts += [
            f'<rect x="{x}" y="48" width="18" height="13" rx="2" fill="{color}"/>',
            f'<text x="{x + 25}" y="60" font-size="16" fill="{muted}">{name}</text>',
        ]
    for i, (label, group) in enumerate(rows):
        y = 82 + 105 * i
        parts.append(
            f'<text x="{left - 12}" y="{y + 38}" font-size="16" text-anchor="end">{html.escape(label)}</text>'
        )
        for j, (arm, color) in enumerate(zip(ARMS, COLORS)):
            value = group[arm][field]
            bar = value / scale * span
            yy = y + j * 26
            parts += [
                f'<rect x="{left}" y="{yy}" width="{bar:.2f}" height="19" rx="3" fill="{color}"/>',
                f'<text x="{left + bar + 8:.2f}" y="{yy + 15}" font-size="16">{value:.1f}{unit}</text>',
            ]
    parts.extend(("</g>", "</svg>"))
    return "\n".join(parts) + "\n"


def picture(name: str, alt: str) -> str:
    return (
        f'<picture>\n  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/{name}-dark.svg">\n'
        f'  <img alt="{alt}" src="docs/figures/{name}-light.svg">\n</picture>'
    )


def markdown(rows: list[tuple[str, dict]], latest: dict | None) -> str:
    lines = [
        START,
        "",
        "| Historical sample | Metal before | Core ML + Metal | Metal after | WER (Metal / hybrid) |",
        "| :-- | --: | --: | --: | --: |",
    ]
    for label, group in rows:
        a, b, c = [group[arm] for arm in ARMS]
        lines.append(
            f"| {label} ({b['clips']:,} clips) | {a['rtfx']:.0f}× | **{b['rtfx']:.0f}×** | {c['rtfx']:.0f}× | {a['wer']:.2%} / {b['wer']:.2%} |"
        )
    lines += [
        "",
        picture("benchmark-throughput", "Historical matched M1 Pro warm throughput"),
        "",
        picture("benchmark-latency", "Historical matched M1 Pro median latency"),
        "",
        "The 192-frame result is an isolated experimental subset, not the combined default configuration.",
    ]
    if latest:
        lines += [
            "",
            "### Latest pre-push benchmark",
            "",
            f"{latest['label']} · {latest['chip']} · version {latest['version']} · {latest['date']} · source `{latest['source_commit'][:12]}`.",
            "",
            "| Backend | RTFx ↑ | WER ↓ | p50 ms ↓ | p95 ms ↓ | Load s |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for name, arm in zip(NAMES, ARMS):
            m = latest["metrics"][arm]
            load = latest["load_s"][arm]
            if type(load) not in (int, float) or not math.isfinite(load) or load < 0:
                raise ValueError("invalid model load time")
            lines.append(
                f"| {name} | {m['rtfx']:.2f} | {m['wer']:.2%} | {m['p50_ms']:.2f} | {m['p95_ms']:.2f} | {load:.2f} |"
            )
        lines += [
            "",
            picture("benchmark-latest", "Latest matched pre-push benchmark throughput"),
            "",
            "[Recorded aggregate metrics](bench/results/prepush-latest.json). Raw local receipts are retained in the ignored benchmark run directory; this snapshot is separate from the historical full-set measurements.",
        ]
    lines += ["", END]
    return "\n".join(lines)


def expected_files(root: Path) -> dict[Path, str]:
    rows, latest = reports(root)
    readme = (root / "README.md").read_text()
    if (
        readme.count(START) != 1
        or readme.count(END) != 1
        or readme.index(START) > readme.index(END)
    ):
        raise ValueError("README needs exactly one generated benchmark block")
    result = {
        root / "README.md": readme[: readme.index(START)]
        + markdown(rows, latest)
        + readme[readme.index(END) + len(END) :]
    }
    for dark in (False, True):
        theme = "dark" if dark else "light"
        for name, field in (
            ("benchmark-throughput", "rtfx"),
            ("benchmark-latency", "p50_ms"),
        ):
            result[root / f"docs/figures/{name}-{theme}.svg"] = chart(rows, field, dark)
        if latest:
            result[root / f"docs/figures/benchmark-latest-{theme}.svg"] = chart(
                [("Latest snapshot", latest["metrics"])], "rtfx", dark
            )
    return result


def refresh(root: Path, check: bool = False) -> list[Path]:
    changed = []
    for path, content in expected_files(root).items():
        if not path.exists() or path.read_text() != content:
            changed.append(path)
            if not check:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content)
    return changed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="fail if checked-in outputs are stale"
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    changes = refresh(args.root, args.check)
    for path in changes:
        print(path.relative_to(args.root))
    if args.check and changes:
        raise SystemExit(
            "Stale benchmark report; run python3 bench/readme_report.py and commit outputs"
        )


if __name__ == "__main__":
    main()
