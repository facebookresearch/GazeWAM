# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from bootstrap import activate

ROOT = activate()
from gazewam_model.inference_runtime import prepare_inference_launch
from gazewam_release.runtime import module_provenance, ReleaseImports


class InferenceLaunchTest(unittest.TestCase):
    def test_worker_isolation_keeps_global_shard_identity(self):
        environment = {
            "RANK": "11",
            "WORLD_SIZE": "16",
            "LOCAL_RANK": "3",
            "CUDA_VISIBLE_DEVICES": "GPU-a,GPU-b,GPU-c,GPU-d",
        }
        with patch.dict(os.environ, environment, clear=True):
            self.assertEqual((11, 16, 3), prepare_inference_launch())
            self.assertEqual("GPU-d", os.environ["CUDA_VISIBLE_DEVICES"])
            self.assertEqual("0", os.environ["RANK"])
            self.assertEqual("1", os.environ["WORLD_SIZE"])
            self.assertEqual("1", os.environ["TORCHDYNAMO_DISABLE"])
            self.assertEqual((11, 16, 3), prepare_inference_launch())
            self.assertEqual("GPU-d", os.environ["CUDA_VISIBLE_DEVICES"])

    def test_single_worker_and_invalid_local_device(self):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-a"}, clear=True):
            self.assertEqual((0, 1, 0), prepare_inference_launch())
            self.assertEqual("GPU-a", os.environ["CUDA_VISIBLE_DEVICES"])
        with patch.dict(
            os.environ,
            {
                "WORLD_SIZE": "8",
                "RANK": "3",
                "LOCAL_RANK": "3",
                "CUDA_VISIBLE_DEVICES": "0,1",
            },
            clear=True,
        ):
            with self.assertRaisesRegex(ValueError, "outside CUDA_VISIBLE_DEVICES"):
                prepare_inference_launch()


class ImportBoundaryTest(unittest.TestCase):
    def test_framework_module_cached_from_outside_the_release_is_rejected(self):
        fake = ModuleType("cosmos_framework.foreign")
        fake.__file__ = str(Path("/outside_publication/foreign.py"))
        with patch.dict(sys.modules, {fake.__name__: fake}):
            with self.assertRaisesRegex(ImportError, "outside the release tree"):
                module_provenance(ROOT)

    def test_framework_namespace_packages_resolve_inside_the_release(self):
        utils = ROOT / "third_party/cosmos_framework/utils"
        parent = ModuleType("cosmos_framework.utils")
        parent.__path__ = [str(utils)]
        parent.__file__ = str(utils / "__init__.py")
        finder = ReleaseImports(ROOT)
        with patch.dict(sys.modules, {parent.__name__: parent}):
            spec = finder.find_spec("cosmos_framework.utils.env_parsers", [str(utils)])
            self.assertIsNone(spec.origin)
            namespace = ModuleType("cosmos_framework.utils.env_parsers")
            namespace.__spec__ = spec
            with patch.dict(sys.modules, {namespace.__name__: namespace}):
                report = module_provenance(ROOT)
            self.assertEqual(
                "third_party/cosmos_framework/utils/env_parsers",
                report["cosmos_framework.utils.env_parsers"]["namespace"],
            )
            with tempfile.TemporaryDirectory() as outside:
                (Path(outside) / "env_parsers").mkdir()
                with self.assertRaisesRegex(ImportError, "outside the release tree"):
                    finder.find_spec("cosmos_framework.utils.env_parsers", [outside])

    def test_local_modules_have_auditable_source_hashes(self):
        report = module_provenance(ROOT)
        self.assertIn("gazewam_model.inference_runtime", report)
        self.assertEqual(
            "src/gazewam_model/inference_runtime.py",
            report["gazewam_model.inference_runtime"]["file"],
        )
        self.assertEqual(64, len(report["gazewam_model.inference_runtime"]["sha256"]))
        self.assertIsNone(ReleaseImports(ROOT).find_spec("json"))
