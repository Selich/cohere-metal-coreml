"""CLI contract tests without downloading weights or requiring a GPU."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = Path(os.environ.get("COHERE_BIN", str(ROOT / ".build/release/cohere-metal")))


class CLITests(unittest.TestCase):
    def run_cli(
        self, *args: str, env: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(BIN), *args],
            capture_output=True,
            text=True,
            env=env,
            timeout=15,
            check=False,
        )

    def test_version_and_help(self) -> None:
        result = self.run_cli("--version")
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout.strip(), "cohere-metal-coreml 0.2.1")
        self.assertEqual(self.run_cli("--help").returncode, 0)

    def test_invalid_options_fail_before_model_load(self) -> None:
        for args in [
            ("bench", "missing.wav", "0"),
            ("bench", "missing.wav", "not-a-number"),
            ("idlebench", "missing.wav", "nan"),
            ("transcribe", "--backend", "metal", "--backend", "hybrid", "missing.wav"),
            ("transcribe", "--backend", "--timing"),
            ("transcribe", "--experimental-coreml", "missing.wav"),
            ("transcribe", "--unknown", "missing.wav"),
            ("transcribe", "--decoder-prenorm", "--decoder-prenorm", "missing.wav"),
            ("validate-model", "--decoder-prenorm"),
            ("unknown-command",),
        ]:
            with self.subTest(args=args):
                result = self.run_cli(*args)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertNotIn("No Metal GPU", result.stderr)

    def test_duplicate_manifest_ids_and_existing_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.jsonl"
            output = Path(directory) / "results.jsonl"
            row = json.dumps({"id": "duplicate", "wav": "missing.wav", "dur": 1})
            manifest.write_text(row + "\n" + row + "\n")
            result = self.run_cli(
                "eval", "--manifest", str(manifest), "--out", str(output)
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("unique", result.stderr)
            self.assertFalse(output.exists())
            output.write_text("existing-result")
            result = self.run_cli(
                "eval", "--manifest", str(manifest), "--out", str(output)
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("overwrite", result.stderr)
            self.assertEqual(output.read_text(), "existing-result")
            bool_manifest = Path(directory) / "bool-dur.jsonl"
            bool_out = Path(directory) / "bool-out.jsonl"
            bool_manifest.write_text(
                json.dumps({"id": "a", "wav": "missing.wav", "dur": True}) + "\n"
            )
            result = self.run_cli(
                "eval", "--manifest", str(bool_manifest), "--out", str(bool_out)
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("duration", result.stderr)
            self.assertFalse(bool_out.exists())

    def test_bad_int4_role_rejected(self) -> None:
        env = {**os.environ, "COHERE_METAL_INT4": "not-a-role"}
        result = self.run_cli("transcribe", "missing.wav", env=env)
        self.assertEqual(result.returncode, 2)
        self.assertIn("decoder role", result.stderr)


if __name__ == "__main__":
    unittest.main()
