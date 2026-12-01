# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Local R5 provenance: hash the actual manifest rather than inventing a source hash."""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def r5_manifest_sha256() -> str:
    root = Path(os.environ["GAZEWAM_R5_ROOT"])
    manifest = root / "dataset_manifest.json"
    records = json.loads(manifest.read_text())["sequences"]
    for record in records:
        actual = root / "sequences" / record["sequence_id"] / "_SUCCESS.json"
        if hashlib.sha256(actual.read_bytes()).hexdigest() != record["success_sha256"]:
            raise ValueError("R5 sequence manifest differs from the dataset contract")
    return hashlib.sha256(manifest.read_bytes()).hexdigest()
