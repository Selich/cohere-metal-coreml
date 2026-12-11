"""Model-free report generation and pre-push lifecycle tests."""

from __future__ import annotations

import importlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
prepush = importlib.import_module("prepush")
report = importlib.import_module("readme_report")


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for _, relative in report.HISTORICAL:
            source = ROOT / "bench/results" / relative
            dest = self.root / "bench/results" / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
        (self.root / "README.md").write_text(
            f"Before\n{report.START}\n{report.END}\nAfter\n"
        )

    def test_report_is_deterministic_and_preserves_prose(self):
        changed = report.refresh(self.root)
        self.assertEqual(len(changed), 5)
        self.assertEqual(report.refresh(self.root, check=True), [])
        rendered = (self.root / "README.md").read_text()
        self.assertTrue(rendered.startswith("Before\n"))
        self.assertTrue(rendered.endswith("\nAfter\n"))
        self.assertIn("**155×**", rendered)
        svg = self.root / "docs/figures/benchmark-throughput-dark.svg"
        self.assertIn("154.7×", svg.read_text())
        svg.write_text("changed")
        self.assertEqual(report.refresh(self.root, check=True), [svg])
        self.assertEqual(svg.read_text(), "changed")

    def test_rejects_corrupt_aggregate_before_rendering(self):
        data = self.root / "bench/results" / report.HISTORICAL[0][1]
        metrics = json.loads(data.read_text())
        metrics["all"]["hybrid-ane"]["rtfx"] *= 2
        data.write_text(json.dumps(metrics))
        before = (self.root / "README.md").read_text()
        with self.assertRaisesRegex(ValueError, "inconsistent RTFx"):
            report.refresh(self.root)
        self.assertEqual((self.root / "README.md").read_text(), before)

    def test_missing_or_duplicate_markers_fail(self):
        (self.root / "README.md").write_text(report.START * 2 + report.END)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            report.refresh(self.root)

    def test_pre_push_refresh_then_reuse_without_infinitely_rerunning(self):
        report.refresh(self.root)
        commit = "a" * 40
        stamp = "b" * 64
        fixture = ROOT / "bench/results/m1-pro-192-2026-12-08"
        commands = []

        def fake_run(args, timeout, env=None):
            commands.append(args)
            if args[0].endswith("hybrid.sh"):
                run = Path(args[2])
                for p in fixture.glob("*.jsonl*"):
                    shutil.copyfile(p, run / p.name)
                shutil.copyfile(fixture / "analysis.json", run / "analysis.json")

        def invoke():
            with (
                patch.object(
                    sys,
                    "argv",
                    [
                        "prepush",
                        "--data",
                        str(self.root),
                        "--label",
                        "Public pilot",
                        "--hook",
                    ],
                ),
                patch.object(
                    sys,
                    "stdin",
                    io.StringIO(
                        f"refs/heads/main {commit} refs/heads/main {'0' * 40}\n"
                    ),
                ),
            ):
                prepush.main()

        with (
            patch.object(prepush, "ROOT", self.root),
            patch.object(
                prepush,
                "command",
                side_effect=lambda *args: commit if "rev-parse" in args else "",
            ),
            patch.object(
                prepush, "config", side_effect=lambda key, default="": default
            ),
            patch.object(prepush, "fingerprint", return_value=(stamp, {})),
            patch.object(prepush, "admit"),
            patch.object(prepush, "run_bounded", side_effect=fake_run),
        ):
            with self.assertRaisesRegex(ValueError, "review|Review"):
                invoke()
            self.assertEqual(len(commands), 2)
            self.assertEqual(report.refresh(self.root, check=True), [])
            latest = json.loads((self.root / report.LATEST).read_text())
            self.assertEqual(latest["fingerprint"], stamp)
            self.assertIn(
                "Latest pre-push benchmark", (self.root / "README.md").read_text()
            )
            invoke()
            self.assertEqual(len(commands), 2)

    def test_pre_push_missing_benchmark_data_reports_clear_error(self):
        missing = self.root / "does-not-exist"
        with self.assertRaisesRegex(ValueError, "Prepared benchmark files not found"):
            prepush.fingerprint(missing, "pilot", sys.executable, "Public pilot")


if __name__ == "__main__":
    unittest.main()
