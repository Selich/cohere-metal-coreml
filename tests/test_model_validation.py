"""Structural validator contracts; sparse files carry no model weights and never reach GPU."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from test_cli import BIN

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "nano-index.json"
WEIGHT_LENGTH = 885_800_960


class ModelValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.folder = Path(self.directory.name)
        self.index = json.loads(FIXTURE.read_text())
        self.vocab = {"pieces": ["piece"] * 16384, "special": [0, 3]}
        self.write_index(self.index)
        (self.folder / "vocab.json").write_text(json.dumps(self.vocab))
        self.set_length(WEIGHT_LENGTH)

    def write_index(self, index: dict) -> None:
        (self.folder / "index.json").write_text(json.dumps(index))

    def set_length(self, length: int) -> None:
        with (self.folder / "weights.bin").open("wb") as output:
            output.truncate(length)

    def run_validator(self) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(BIN), "validate-model"],
            env={**os.environ, "COHERE_METAL_DIR": str(self.folder)},
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )

    def assert_invalid(self, message: str) -> None:
        result = self.run_validator()
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn(message, result.stderr)

    def test_exported_index_structure(self) -> None:
        result = self.run_validator()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("no numerical", result.stdout)

    def test_truncated_or_empty_weights(self) -> None:
        self.set_length(0)
        self.assert_invalid("page-aligned")
        self.set_length(WEIGHT_LENGTH - 16384)
        self.assert_invalid("truncated tensor")

    def test_invalid_tensor_metadata(self) -> None:
        for field, value, message in [
            ("shape", [2, 1024], "invalid tensor"),
            ("dtype", "f32", "invalid tensor"),
            ("offset", 0, "overlapping tensor"),
        ]:
            with self.subTest(field=field):
                changed = copy.deepcopy(self.index)
                changed["tensors"]["dec.embed"][field] = value
                self.write_index(changed)
                self.assert_invalid(message)
        changed = copy.deepcopy(self.index)
        del changed["tensors"]["enc.0.ff1.gu.w"]
        self.write_index(changed)
        self.assert_invalid("missing or invalid tensor")

    def test_invalid_config_or_prompt(self) -> None:
        changed = copy.deepcopy(self.index)
        changed["config"]["mel"]["hop"] = 0
        self.write_index(changed)
        self.assert_invalid("mel configuration")
        changed = copy.deepcopy(self.index)
        changed["config"]["prompts"]["verbatim"] = []
        self.write_index(changed)
        self.assert_invalid("prompt")

    def test_bad_tokenizer(self) -> None:
        (self.folder / "vocab.json").write_text(
            json.dumps({"pieces": [], "special": [0]})
        )
        self.assert_invalid("tokenizer vocabulary")


if __name__ == "__main__":
    unittest.main()
