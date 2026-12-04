# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""GazeWAM evaluation inputs and per-sample metrics.

Builds one evaluation sample (context video latents, action rows with the 13 gaze
tokens, the reasoner prompt with the 13 gaze crops) and computes the per-sample
action and video metrics. Actions are de-normalized before scoring; head rotation
is additionally reported as geodesic degrees and future gaze as angular error over
valid rows. Importing this module runs the framework's ``init_script``, which must
precede every other cosmos_framework import.
"""

from __future__ import annotations

import logging
import os
import pathlib
import sys
from pathlib import Path
from typing import Any

_BUNDLE_ROOT = Path(__file__).resolve().parents[2]
if str(_BUNDLE_ROOT) not in sys.path:
    sys.path.insert(0, str(_BUNDLE_ROOT))
from cosmos_framework.inference.common.init import init_script

init_script()
import numpy as np
import torch
from gazewam_model.datasets.gazewam_dataset import (
    ACTION_DIM,
    ACTION_ROWS,
    ACTION_ROWS_WITH_GAZE_TOKENS,
    aligned_gaze,
    configure_sequence_plan,
    CONTEXT_ACTIONS,
    CONTEXT_FRAMES,
    denormalize_actions,
    MODEL_ACTION_DIM,
    tokenize_reasoner_prompt,
)
from gazewam_model.eval_serving import video_io as base
from gazewam_model.eval_serving.wrist_metrics import (
    _rot6d_to_rotation,
    common_wrist_metrics,
)

logger: logging.Logger = logging.getLogger(__name__)
sys.modules.setdefault("pathlib._local", pathlib)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
EXPERIMENT = "gazewam"


def _attach_gaze_prompt(dataset: Any, sample: dict[str, Any]) -> None:
    processor = dataset.processor()
    images = sample["gaze_roi_images"]
    caption = str(sample.get("ai_caption", ""))
    if not caption:
        raise ValueError("GazeWAM evaluation requires the fixed caption")
    conditional = tokenize_reasoner_prompt(processor, images, caption)
    unconditional = tokenize_reasoner_prompt(processor, images, "")
    if not torch.equal(
        conditional["gaze_roi_pixel_values"], unconditional["gaze_roi_pixel_values"]
    ):
        raise ValueError("conditional and unconditional crop tensors differ")
    sample.update(conditional)
    sample["gaze_roi_uncond_text_token_ids"] = unconditional["text_token_ids"]


def _load_sample(
    dataset: Any,
    output_index: int,
    sample_id: str,
    shard: str,
    *,
    tokenize: bool,
) -> tuple[dict[str, Any], torch.Tensor, dict[str, np.ndarray]]:
    arrays = base._read_npz_member(dataset, shard, sample_id)
    sample = dataset.build_sample(arrays)
    target_latent = sample["video_latent"].clone()
    sample = dataset.transform(sample, dataset.resolution)
    configure_sequence_plan(sample["sequence_plan"])
    if int(sample["raw_action_dim"]) != ACTION_DIM:
        raise ValueError(f"bad raw action dim for {sample_id}")
    rows = ACTION_ROWS_WITH_GAZE_TOKENS
    if tuple(sample["action"].shape) != (rows, MODEL_ACTION_DIM):
        raise ValueError(f"bad action shape for {sample_id}: {sample['action'].shape}")
    if tuple(sample["gaze_target_valid"].shape) != (rows,):
        raise ValueError(f"bad gaze target mask for {sample_id}")
    if tuple(target_latent.shape) != tuple(dataset.latent_shape):
        raise ValueError(f"bad latent shape for {sample_id}: {target_latent.shape}")
    if torch.count_nonzero(sample["action"][:CONTEXT_ACTIONS, 27:]):
        raise ValueError("GazeWAM action rows must not carry context gaze inputs")
    if tuple(sample["gaze_roi_images"].shape) != (CONTEXT_FRAMES, 3, 256, 256):
        raise ValueError(f"bad gaze ROI shape for {sample_id}")
    if tokenize:
        _attach_gaze_prompt(dataset, sample)
    sample.pop("gaze_roi_images", None)
    return (sample, target_latent, arrays)


def _future_rows(value: torch.Tensor) -> np.ndarray:
    if value.ndim != 2 or value.shape[0] < ACTION_ROWS:
        raise ValueError(f"unexpected action shape: {tuple(value.shape)}")
    return (
        value[CONTEXT_ACTIONS:ACTION_ROWS, :ACTION_DIM]
        .float()
        .cpu()
        .numpy()
        .astype(np.float64)
    )


def _gaze_unit(yaw_pitch: np.ndarray) -> np.ndarray:
    yaw, pitch = (yaw_pitch[..., 0], yaw_pitch[..., 1])
    return np.stack(
        [np.cos(pitch) * np.sin(yaw), np.sin(pitch), np.cos(pitch) * np.cos(yaw)], -1
    )


def _angle_deg(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    cosine = np.clip(np.sum(first * second, axis=-1), -1.0, 1.0)
    return np.degrees(np.arccos(cosine))


def _action_metrics(
    target_norm: np.ndarray,
    generated_norm: np.ndarray,
    gaze_valid: np.ndarray,
    last_gaze: np.ndarray | None,
) -> dict[str, float | int | None]:
    target = denormalize_actions(target_norm)
    generated = denormalize_actions(generated_norm)
    error = np.abs(target - generated)
    head_target, _ = _rot6d_to_rotation(target[:, 3:9])
    head_generated, _ = _rot6d_to_rotation(generated[:, 3:9])
    relative = np.swapaxes(head_target, -1, -2) @ head_generated
    head_geodesic = np.degrees(
        np.arccos(np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1.0) / 2.0, -1, 1))
    )
    metrics: dict[str, float | int | None] = {
        "action_mae_normalized": float(np.abs(target_norm - generated_norm).mean()),
        "pose_mae": float(error[:, :27].mean()),
        "head_delta_mae": float(error[:, 0:9].mean()),
        "head_translation_mae": float(error[:, 0:3].mean()),
        "head_rot6d_mae": float(error[:, 3:9].mean()),
        "head_rotation_geodesic_deg": float(head_geodesic.mean()),
        "wrist_pose_mae": float(error[:, 9:27].mean()),
        "gaze_valid_rows": int(gaze_valid.sum()),
        "gaze_angular_error_deg": None,
        "gaze_hold_last_angular_error_deg": None,
    }
    metrics.update(common_wrist_metrics(target[:, 9:27], generated[:, 9:27]))
    if gaze_valid.any():
        target_unit = _gaze_unit(target[gaze_valid, 27:29])
        metrics["gaze_angular_error_deg"] = float(
            _angle_deg(target_unit, _gaze_unit(generated[gaze_valid, 27:29])).mean()
        )
        if last_gaze is not None:
            metrics["gaze_hold_last_angular_error_deg"] = float(
                _angle_deg(target_unit, _gaze_unit(last_gaze)[None]).mean()
            )
    return metrics


def _video_metrics(target: np.ndarray, generated: np.ndarray) -> dict[str, float]:
    pixel_mse = float(
        np.mean((target.astype(np.float32) - generated.astype(np.float32)) ** 2)
    )
    target_motion = base._motion_magnitude(target)
    generated_motion = base._motion_magnitude(generated)
    return {
        "pixel_mse_8bit": pixel_mse,
        "psnr_db": 20.0 * np.log10(255.0) - 10.0 * np.log10(max(pixel_mse, 1e-08)),
        "ssim": base._global_ssim(target, generated),
        "target_motion_l1": target_motion,
        "generated_motion_l1": generated_motion,
        "motion_ratio": generated_motion / max(target_motion, 1e-08),
    }


def _last_observed_gaze(arrays: dict[str, np.ndarray]) -> np.ndarray | None:
    yaw_pitch, valid = aligned_gaze(arrays)
    observed = np.flatnonzero(valid[:CONTEXT_FRAMES])
    return yaw_pitch[observed[-1]] if observed.size else None
