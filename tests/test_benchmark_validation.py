"""Benchmark integrity checks and optional normalizer-dependent scoring."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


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
        for failed in ({**row, "hyp": None}, {**row, "error": "failed"}):
            with self.assertRaisesRegex(SystemExit, "failed"):
                self.compare.validate_arm("candidate", [failed], ["a"])

    def test_metal_control_cannot_use_coreml(self) -> None:
        row = {
            "id": "a",
            "hyp": "one",
            "proc_s": 0.02,
            "coreml_chunks": 1,
            "metal_chunks": 0,
        }
        with self.assertRaisesRegex(SystemExit, "Metal control used Core ML"):
            self.compare.validate_arm("metal-before", [row], ["a"], backend="metal")

    def metadata(self) -> dict[str, dict]:
        common = {
            "engine": "cohere-metal",
            "model": "nano",
            "mode": "verbatim",
            "int4": "all",
            "coreml_units": "ane",
            "chip": "M1 Pro",
            "macos": "26",
            "timing": "sample-to-text",
            "clips": 2,
            "failed": 0,
            "version": "0.2.1",
            "decoder_prenorm": False,
        }
        return {
            name: {**common, "backend": backend}
            for name, backend in self.compare.ARM_BACKENDS.items()
        }

    def test_matched_metadata_and_legacy_runs(self) -> None:
        metadata = self.metadata()
        self.compare.validate_hybrid_metadata(metadata, 2)
        for arm in metadata.values():
            del arm["version"]
            del arm["decoder_prenorm"]
        self.compare.validate_hybrid_metadata(metadata, 2)

    def test_mismatched_metadata_rejected(self) -> None:
        for field, value in [
            ("version", "0.2.0"),
            ("decoder_prenorm", True),
            ("model", "other"),
            ("mode", "clean"),
            ("int4", ""),
            ("chip", "M5 Pro"),
            ("macos", "27"),
            ("timing", "GPU"),
        ]:
            metadata = self.metadata()
            metadata["hybrid-ane"][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(SystemExit, field):
                self.compare.validate_hybrid_metadata(metadata, 2)
        for field in ("version", "decoder_prenorm", "model"):
            metadata = self.metadata()
            del metadata["hybrid-ane"][field]
            with self.subTest(missing=field), self.assertRaisesRegex(SystemExit, field):
                self.compare.validate_hybrid_metadata(metadata, 2)

    def test_invalid_metadata_rejected(self) -> None:
        for field, value in [
            ("backend", "metal"),
            ("coreml_units", "gpu"),
            ("clips", 1),
            ("failed", 1),
            ("decoder_prenorm", 1),
        ]:
            metadata = self.metadata()
            metadata["hybrid-ane"][field] = value
            with self.subTest(field=field), self.assertRaises(SystemExit):
                self.compare.validate_hybrid_metadata(metadata, 2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metadata.json"
            with self.assertRaisesRegex(SystemExit, "cannot read"):
                self.compare.read_metadata(path)
            path.write_text("[]")
            with self.assertRaisesRegex(SystemExit, "invalid"):
                self.compare.read_metadata(path)

    def test_comparator_rejects_missing_sidecar_before_scoring(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            refs = root / "refs.jsonl"
            refs.write_text(json.dumps({"id": "a", "ref": "hello", "dur": 1.0}) + "\n")
            result = subprocess.run(
                [sys.executable, "-B", self.compare.__file__, str(refs), str(root)],
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("cannot read benchmark metadata", result.stderr)
            self.assertEqual(result.stdout, "")

    @unittest.skipUnless(
        importlib.util.find_spec("transformers"), "requires benchmark normalizer"
    )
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
