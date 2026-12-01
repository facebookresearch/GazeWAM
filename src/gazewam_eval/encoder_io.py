# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Safe numerical encoder bundle: safetensors weights and pickle-free NPZ statistics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file, save_file


def save_encoder(value: dict, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=False)
    save_file(value["state_dict"], destination / "model.safetensors")
    np.savez(
        destination / "normalization.npz",
        **{k: value[k] for k in ("mean", "std", "pca_mean", "pca_components")},
    )
    (destination / "config.json").write_text(
        json.dumps(value["config"], indent=2) + "\n"
    )


def load_encoder(source: Path) -> dict:
    with np.load(source / "normalization.npz", allow_pickle=False) as arrays:
        out = {k: arrays[k] for k in arrays.files}
    out["state_dict"] = load_file(source / "model.safetensors")
    out["config"] = json.loads((source / "config.json").read_text())
    return out
