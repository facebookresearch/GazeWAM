# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import export_weights
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import restore_weights
import torch
import torch.distributed.checkpoint as dcp
from bootstrap import activate
from prepare_dataset import selected_shard

ROOT = activate()
from gazewam_data.pipeline.make_gaze_intent_windows import build_sequence
from gazewam_eval.decision import choose_share
from gazewam_eval.scene import box_dist, world_traj
from gazewam_model.assets import preview_file, sample_indices
from gazewam_release.protocol import check, csv_rows, validate_selection


class ProtocolTest(unittest.TestCase):
    def test_complete_frozen_protocol(self):
        self.assertEqual({"eval_516": 516}, check(ROOT / "data"))
        rows = csv_rows(ROOT / "data")
        self.assertEqual(
            {"strictv": 105, "loc0405": 162, "negext": 249},
            {
                part: sum(r["part"] == part for r in rows)
                for part in ("strictv", "loc0405", "negext")
            },
        )

    def test_nonconsecutive_indices_and_selected_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "selection.json"
            f.write_text(
                json.dumps(
                    [
                        {"output_index": 3, "pool": "V3", "sample_id": "a"},
                        {"output_index": 27, "pool": "V3", "sample_id": "b"},
                    ]
                )
            )
            self.assertEqual(
                [3, 27],
                [r["output_index"] for r in validate_selection(f, ROOT / "data")],
            )
        self.assertEqual(
            (0, 3, 4), sample_indices(SimpleNamespace(sample_indices="0,3,4"))
        )
        with self.assertRaisesRegex(ValueError, "distinct"):
            sample_indices(SimpleNamespace(sample_indices="1,1"))

    def test_reject_unpublished_negative_and_duplicate_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "selection.json"
            f.write_text(
                json.dumps(
                    [
                        {
                            "output_index": 3,
                            "pool": "RN_only",
                            "sample_id": "not_published",
                        }
                    ]
                )
            )
            with self.assertRaises(ValueError):
                validate_selection(f, ROOT / "data")
            f.write_text(
                json.dumps([{"output_index": 3, "pool": "V3", "sample_id": "a"}] * 2)
            )
            with self.assertRaises(ValueError):
                validate_selection(f, ROOT / "data")

    def test_preview_mapping_and_content_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "nested/preview.mp4"
            video.parent.mkdir()
            video.write_bytes(b"frozen preview fixture")
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "preview.mp4": {
                            "file": "nested/preview.mp4",
                            "sha1": hashlib.new(
                                "sha1", video.read_bytes(), usedforsecurity=False
                            ).hexdigest(),
                        }
                    }
                )
            )
            with patch.dict(
                os.environ,
                {"NYMERIA_RAW_ROOT": tmp, "NYMERIA_PREVIEW_MANIFEST": str(manifest)},
            ):
                self.assertEqual(
                    video.resolve(), preview_file("historical/root/preview.mp4")
                )
                video.write_bytes(b"changed preview content")
                with self.assertRaises(ValueError):
                    preview_file("historical/root/preview.mp4")

    def test_negative_identity_includes_sequence_and_target(self):
        rows = json.loads((ROOT / "data/eval_516_selection.json").read_text())
        groups = {}
        for row in rows:
            groups.setdefault(row["sample_id"], []).append(row)
        same_window = next(
            group
            for group in groups.values()
            if len({r["target_uid"] for r in group}) > 1
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "selection.json"
            path.write_text(json.dumps(same_window))
            self.assertEqual(same_window, validate_selection(path, ROOT / "data"))
            for field, replacement in (("seq", "wrong_sequence"), ("target_uid", -1)):
                with self.subTest(field=field):
                    changed = dict(same_window[0], **{field: replacement})
                    path.write_text(json.dumps([changed]))
                    with self.assertRaisesRegex(
                        ValueError, "sequence or target differs"
                    ):
                        validate_selection(path, ROOT / "data")


class DatasetTest(unittest.TestCase):
    def test_repacked_npz_bytes_and_order_are_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.tar"
            target = Path(tmp) / "target.tar"
            payloads = {
                "a.npz": b"first exact bytes",
                "b.npz": b"remove",
                "c.npz": b"custom gaze bytes",
            }
            with tarfile.open(source, "w") as tf:
                for name, value in payloads.items():
                    member = tarfile.TarInfo(name)
                    member.size = len(value)
                    tf.addfile(member, io.BytesIO(value))
            selected_shard(source, target, ["c", "a"])
            with tarfile.open(target) as tf:
                self.assertEqual(["a.npz", "c.npz"], tf.getnames())
                self.assertEqual(payloads["c.npz"], tf.extractfile("c.npz").read())
                self.assertEqual(payloads["a.npz"], tf.extractfile("a.npz").read())
            with self.assertRaises(ValueError):
                selected_shard(source, Path(tmp) / "missing.tar", ["missing"])
            self.assertFalse((Path(tmp) / "missing.tar").exists())

    def test_test_window_generation_is_frozen_and_training_keeps_natural_pool(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            labels = root / "labels.json"
            labels.write_text(json.dumps({"cats": {}, "fields": [], "records": []}))
            rgb = root / "rgb.parquet"
            pq.write_table(
                pa.table(
                    {"device_time_ns": np.arange(0, 2250, dtype=np.int64) * 62500000}
                ),
                rgb,
            )
            seq = {
                "sequence_id": "20230719_s0_shane_smith_act1_fuugcm",
                "split": "test",
                "orig_split": "test",
            }
            test = build_sequence(seq, labels, labels, rgb)
            permitted = set(
                json.loads((ROOT / "data/test_windows.json").read_text())[
                    seq["sequence_id"]
                ]
            )
            self.assertTrue(test["windows"])
            self.assertTrue(all(w["b"] in permitted for w in test["windows"]))
            train = build_sequence(dict(seq, split="train"), labels, labels, rgb)
            self.assertGreater(len(train["windows"]), len(test["windows"]))
            self.assertEqual(48, train["windows"][0]["b"])


class MetricTest(unittest.TestCase):
    def test_oriented_surface_distance_and_tie_credit(self):
        box = {
            "R": np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]]),
            "t": np.array([2.0, 3, 0]),
            "c": np.zeros(3),
            "h": np.array([1.0, 2, 1]),
        }
        self.assertEqual(0.0, float(box_dist(np.array([3.0, 3, 0]), box)))
        self.assertEqual(1.0, float(box_dist(np.array([5.0, 3, 0]), box)))
        self.assertEqual(0.5, choose_share({"a": 0.2, "b": 0.2, "c": 0.4}, "a"))
        self.assertEqual(0.0, choose_share({"a": 0.2, "b": 0.2, "c": 0.4}, "c"))

    def test_head_delta_scale_and_future_wrist_mapping(self):
        actions = np.zeros((32, 29))
        identity = np.array([1.0, 0, 0, 0, 1, 0])
        for offset in (0, 9, 18):
            actions[:, offset + 3 : offset + 9] = identity
        actions[:, 0] = 2.0
        actions[:, 9] = 1.0
        actions[:, 18] = -1.0
        head, left, right = world_traj(actions, np.eye(4))
        np.testing.assert_allclose(head[-1, :3, 3], [3.2, 0, 0], atol=1e-14)
        np.testing.assert_allclose(left[-1], [4.2, 0, 0], atol=1e-14)
        np.testing.assert_allclose(right[-1], [2.2, 0, 0], atol=1e-14)
        self.assertEqual((32, 4, 4), head.shape)


class WeightsTest(unittest.TestCase):
    def test_dcp_export_restore_keeps_custom_ema_keys_dtypes_and_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            values = {
                "net_ema.custom_gaze.weight": torch.arange(
                    700000, dtype=torch.float32
                ).reshape(700, 1000),
                "net_ema.reasoner.weight": torch.arange(
                    6, dtype=torch.bfloat16
                ).reshape(2, 3),
                "net_ema.video.bias": torch.tensor([1.0, -3.0]),
                "net.video.bias": torch.tensor([99.0, 99.0]),
            }
            dcp.save(values, checkpoint_id=str(source))
            with patch.object(
                sys,
                "argv",
                [
                    "export",
                    "--checkpoint",
                    str(source),
                    "--output",
                    str(root / "export"),
                    "--max-shard-mb",
                    "1",
                ],
            ):
                export_weights.main()
            with patch.object(
                sys,
                "argv",
                [
                    "restore",
                    "--source",
                    str(root / "export"),
                    "--output",
                    str(root / "restore"),
                ],
            ):
                restore_weights.main()
            expected = {k: v for k, v in values.items() if k.startswith("net_ema.")}
            restored = {k: torch.empty_like(v) for k, v in expected.items()}
            dcp.load(restored, checkpoint_id=str(root / "restore"))
            self.assertEqual(set(expected), set(restored))
            for key in expected:
                self.assertEqual(expected[key].dtype, restored[key].dtype)
                self.assertTrue(torch.equal(expected[key], restored[key]), key)
            manifest = json.loads(
                (root / "export/model.safetensors.index.json").read_text()
            )
            self.assertEqual(3, manifest["tensor_count"])
            self.assertNotIn("net.video.bias", manifest["weight_map"])
            shard = root / "export" / next(iter(manifest["sha256"]))
            shard.write_bytes(b"corrupt")
            with patch.object(
                sys,
                "argv",
                [
                    "restore",
                    "--source",
                    str(root / "export"),
                    "--output",
                    str(root / "bad"),
                ],
            ):
                with self.assertRaises(ValueError):
                    restore_weights.main()
