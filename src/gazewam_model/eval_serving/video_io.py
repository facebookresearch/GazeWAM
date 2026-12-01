# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shard member reading, video decoding and video statistics for evaluation."""

from __future__ import annotations

import io
import tarfile
from typing import Any

import numpy as np
import torch
from gazewam_model.assets import checkpoint_directory


def _read_npz_member(dataset: Any, shard: str, sample_id: str) -> dict[str, np.ndarray]:
    local = dataset.stage_shard(shard)
    member_name = f"{sample_id}.npz"
    with tarfile.open(local, "r") as archive:
        try:
            member = archive.getmember(member_name)
        except KeyError as error:
            raise ValueError(f"{member_name} is absent from {shard}") from error
        extracted = archive.extractfile(member)
        if extracted is None:
            raise ValueError(f"cannot read {shard}/{member_name}")
        with np.load(io.BytesIO(extracted.read()), allow_pickle=False) as loaded:
            return {key: loaded[key] for key in loaded.files}


def _decode(model: Any, latent: torch.Tensor) -> np.ndarray:
    if latent.ndim == 4:
        latent = latent.unsqueeze(0)
    if latent.ndim != 5 or latent.shape[0] != 1:
        raise ValueError(f"unexpected video latent shape: {tuple(latent.shape)}")
    decoded = model.decode(latent.cuda().to(dtype=torch.bfloat16)).clamp(-1.0, 1.0)
    frames = (
        ((decoded[0].permute(1, 2, 3, 0).float() + 1.0) * 127.5)
        .round()
        .clamp(0, 255)
        .to(dtype=torch.uint8)
        .cpu()
        .numpy()
    )
    del decoded
    return frames


def _motion_magnitude(frames: np.ndarray) -> float:
    return float(np.mean(np.abs(np.diff(frames.astype(np.float32), axis=0))))


def _global_ssim(target: np.ndarray, generated: np.ndarray) -> float:
    target_f = target.astype(np.float64)
    generated_f = generated.astype(np.float64)
    mu_x = generated_f.mean(axis=(1, 2))
    mu_y = target_f.mean(axis=(1, 2))
    var_x = generated_f.var(axis=(1, 2))
    var_y = target_f.var(axis=(1, 2))
    covariance = (
        (generated_f - mu_x[:, None, None]) * (target_f - mu_y[:, None, None])
    ).mean(axis=(1, 2))
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    score = (
        (2.0 * mu_x * mu_y + c1)
        * (2.0 * covariance + c2)
        / ((mu_x**2 + mu_y**2 + c1) * (var_x + var_y + c2))
    )
    return float(score.mean())


def _stage_checkpoint(source: str) -> str:
    return str(checkpoint_directory(source))
