# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from bootstrap import activate

activate()
from gazewam_release.predictions import compare, stem
from gazewam_release.protocol import SAMPLE_INDICES


class PredictionComparisonTest(unittest.TestCase):
    def fixture(self, root: Path) -> tuple[Path, Path, list[dict]]:
        rows = [{"output_index": 11, "sample_id": "frozen_clip"}]
        directories = [root / "candidate", root / "reference"]
        for directory in directories:
            directory.mkdir()
            for k in SAMPLE_INDICES:
                name = stem(11, "", k)
                record = {
                    **rows[0],
                    "condition": "",
                    "k": k,
                    "sampling_seed": 1712 + k * 1_000_000,
                }
                (directory / (name + ".json")).write_text(json.dumps(record))
                np.savez(
                    directory / (name + ".npz"),
                    target=np.zeros((32, 29), dtype=np.float32),
                    generated=np.ones((32, 29), dtype=np.float32),
                    gaze_valid=np.ones(32, dtype=bool),
                )
        return (*directories, rows)

    def test_complete_arrays_pass_and_missing_seed_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            new, old, rows = self.fixture(Path(tmp))
            self.assertTrue(compare(rows, [""], new, [old])["passed"])
            last = SAMPLE_INDICES[-1]
            (new / (stem(11, "", last) + ".json")).unlink()
            result = compare(rows, [""], new, [old])
            self.assertFalse(result["passed"])
            self.assertEqual([stem(11, "", last)], result["missing_candidate"])

    def test_wrong_seed_and_changed_array_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            new, old, rows = self.fixture(Path(tmp))
            record = new / "00011_k0.json"
            data = json.loads(record.read_text())
            data["sampling_seed"] = 1701
            record.write_text(json.dumps(data))
            np.savez(
                new / "00011_k1.npz",
                target=np.zeros((32, 29), dtype=np.float32),
                generated=np.zeros((32, 29), dtype=np.float32),
                gaze_valid=np.ones(32, dtype=bool),
            )
            result = compare(rows, [""], new, [old])
            self.assertFalse(result["passed"])
            self.assertIn("00011_k0", result["failures"])
            self.assertIn("00011_k1", result["failures"])
            self.assertEqual(1.0, result["max_absolute_difference"]["generated"])

    def test_sampling_differences_are_reported_when_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            new, old, rows = self.fixture(Path(tmp))
            np.savez(
                new / "00011_k2.npz",
                target=np.zeros((32, 29), dtype=np.float32),
                generated=np.full((32, 29), 1.25, dtype=np.float32),
                gaze_valid=np.ones(32, dtype=bool),
            )
            result = compare(rows, [""], new, [old], exact_generated=False)
            self.assertTrue(result["passed"])
            self.assertEqual(0.25, result["max_absolute_difference"]["generated"])
            np.savez(
                new / "00011_k2.npz",
                target=np.ones((32, 29), dtype=np.float32),
                generated=np.ones((32, 29), dtype=np.float32),
                gaze_valid=np.ones(32, dtype=bool),
            )
            result = compare(rows, [""], new, [old], exact_generated=False)
            self.assertFalse(result["passed"])
            self.assertIn("00011_k2", result["failures"])

    def test_duplicate_reference_identity_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            new, old, rows = self.fixture(Path(tmp))
            with self.assertRaisesRegex(ValueError, "Duplicate inference identity"):
                compare(rows, [""], new, [old, old])
