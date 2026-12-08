"""Benchmark integrity checks; uses the optional exporter environment's normalizer."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


@unittest.skipUnless(
    importlib.util.find_spec("transformers"), "requires benchmark normalizer"
)
class BenchmarkValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
        import compare_hybrid

        cls.compare = compare_hybrid

    def test_duplicate_reference_rejected(self) -> None:
        row = {"id": "a", "ref": "one two", "dur": 1.0}
        with self.assertRaisesRegex(SystemExit, "unique"):
            self.compare.validate_references([row, row])

    def test_failed_missing_and_invalid_timing_rejected(self) -> None:
        row = {
            "id": "a",
            "hyp": "one two",
            "proc_s": 0.02,
            "coreml_chunks": 1,
            "metal_chunks": 0,
        }
        for value in (-1, float("nan"), True, None):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(SystemExit, "invalid timing"),
            ):
                self.compare.validate_arm(
                    "candidate", [{**row, "proc_s": value}], ["a"]
                )
        with self.assertRaisesRegex(SystemExit, "missing"):
            self.compare.validate_arm("candidate", [row], ["a", "b"])
        failed = {**row, "hyp": None}
        with self.assertRaisesRegex(SystemExit, "failed"):
            self.compare.validate_arm("candidate", [failed], ["a"])

    def test_matched_metrics(self) -> None:
        refs = self.compare.validate_references(
            [{"id": "a", "ref": "one two", "dur": 1.0}]
        )
        rows = [
            {
                "id": "a",
                "hyp": "one two",
                "proc_s": 0.02,
                "coreml_chunks": 1,
                "metal_chunks": 0,
            }
        ]
        self.compare.validate_arm("candidate", rows, ["a"])
        result = self.compare.metrics(rows, refs)
        self.assertEqual(result["wer"], 0)
        self.assertEqual(result["rtfx"], 50)
        self.assertEqual(result["p50_ms"], 20)
        self.assertEqual(result["coreml_chunks"], 1)


if __name__ == "__main__":
    unittest.main()
