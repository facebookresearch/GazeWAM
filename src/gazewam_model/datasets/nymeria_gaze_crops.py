# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Gaze-centered crops of the context frames and their per-frame gaze metadata.

Each crop spans 30 degrees of the 110-degree Aria RGB field of view (about 384 of
the 1408 native preview pixels) around the gaze point and is resized once to
256x256, which the Qwen3-VL ViT turns into 64 merged visual tokens.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
from gazewam_model.datasets.nymeria_pose_actions import CONTEXT_FRAMES

GAZE_ROI_SIZE = 256
GAZE_ROI_TOKENS_PER_FRAME = 64
GAZE_ROI_METADATA_DIM = 11
GAZE_VALID_MAX_AGE_NS = 20_000_000
GAZE_ROI_FOV_DEGREES = 30.0
ARIA_RGB_FOV_DEGREES = 110.0


def sensor_to_preview_uv(sensor_uv: np.ndarray) -> np.ndarray:
    """Map normalized native Aria RGB coordinates to clockwise-rotated preview."""
    uv = np.asarray(sensor_uv, dtype=np.float32)
    if uv.shape[-1] != 2:
        raise ValueError(f"expected [...,2] gaze coordinates, got {uv.shape}")
    return np.stack((1.0 - uv[..., 1], uv[..., 0]), axis=-1)


def angular_crop_side(
    image_height: int,
    image_width: int,
    *,
    crop_fov_degrees: float = GAZE_ROI_FOV_DEGREES,
    sensor_fov_degrees: float = ARIA_RGB_FOV_DEGREES,
) -> int:
    """Convert an angular FOV into pixels for the square Aria preview."""
    if image_height <= 0 or image_width <= 0:
        raise ValueError("image dimensions must be positive")
    if not 0.0 < crop_fov_degrees <= sensor_fov_degrees:
        raise ValueError("crop FOV must be positive and no larger than sensor FOV")
    # The Aria RGB stream is wide-angle. The equidistant angular scale is the
    # stable crop-size contract; the calibrated gaze projection supplies the
    # gaze centre before this native->preview orientation transform.
    side = round(min(image_height, image_width) * crop_fov_degrees / sensor_fov_degrees)
    return max(1, int(side))


def extract_gaze_roi(
    frame_rgb: np.ndarray,
    sensor_uv_normalized: np.ndarray,
    valid: bool,
) -> tuple[torch.Tensor, np.ndarray, float, float]:
    """One fixed-angular crop, the preview gaze point, padding fraction and scale."""
    frame = np.asarray(frame_rgb, dtype=np.uint8)
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"expected HWC RGB frame, got {frame.shape}")
    height, width = frame.shape[:2]
    side = angular_crop_side(height, width)
    preview_uv = sensor_to_preview_uv(sensor_uv_normalized)
    if not valid or not np.isfinite(preview_uv).all():
        return (
            torch.zeros((3, GAZE_ROI_SIZE, GAZE_ROI_SIZE), dtype=torch.uint8),
            np.zeros(2, dtype=np.float32),
            1.0,
            side / float(min(height, width)),
        )

    center_x = float(preview_uv[0]) * (width - 1)
    center_y = float(preview_uv[1]) * (height - 1)
    left = int(round(center_x - (side - 1) / 2.0))
    top = int(round(center_y - (side - 1) / 2.0))
    right = left + side
    bottom = top + side

    src_left = max(0, left)
    src_top = max(0, top)
    src_right = min(width, right)
    src_bottom = min(height, bottom)
    crop = np.zeros((side, side, 3), dtype=np.uint8)
    if src_right > src_left and src_bottom > src_top:
        crop[
            src_top - top : src_bottom - top,
            src_left - left : src_right - left,
        ] = frame[src_top:src_bottom, src_left:src_right]
    copied = max(0, src_right - src_left) * max(0, src_bottom - src_top)
    padding_fraction = 1.0 - copied / float(side * side)
    interpolation = cv2.INTER_AREA if side >= GAZE_ROI_SIZE else cv2.INTER_LINEAR
    resized = cv2.resize(
        crop,
        (GAZE_ROI_SIZE, GAZE_ROI_SIZE),
        interpolation=interpolation,
    )
    return (
        torch.from_numpy(resized.copy()).permute(2, 0, 1),
        preview_uv.astype(np.float32),
        float(padding_fraction),
        side / float(min(height, width)),
    )


def build_gaze_roi_metadata(
    preview_uv: np.ndarray,
    valid: np.ndarray,
    frame_timestamps_ns: np.ndarray,
    gaze_timestamps_ns: np.ndarray,
    padding_fraction: np.ndarray,
    crop_scale: np.ndarray,
) -> np.ndarray:
    """Build per-frame physical metadata broadcast to each frame's 64 tokens."""
    uv = np.asarray(preview_uv, dtype=np.float32)
    keep = np.asarray(valid, dtype=np.bool_)
    frame_time = np.asarray(frame_timestamps_ns, dtype=np.int64)
    gaze_time = np.asarray(gaze_timestamps_ns, dtype=np.int64)
    if uv.shape != (CONTEXT_FRAMES, 2):
        raise ValueError(f"unexpected preview gaze shape: {uv.shape}")
    if any(value.shape != (CONTEXT_FRAMES,) for value in (keep, frame_time, gaze_time)):
        raise ValueError("gaze masks and timestamps must contain exactly 13 rows")

    metadata = np.zeros((CONTEXT_FRAMES, GAZE_ROI_METADATA_DIM), dtype=np.float32)
    metadata[:, 0:2] = 2.0 * uv - 1.0
    delta_seconds = (
        np.diff(frame_time, prepend=frame_time[0]).astype(np.float64) / 1.0e9
    )
    safe_delta = np.maximum(delta_seconds, 1.0 / 120.0)
    velocity = np.zeros_like(uv)
    pair_valid = keep & np.roll(keep, 1)
    pair_valid[0] = False
    velocity[pair_valid] = (
        uv[pair_valid] - np.roll(uv, 1, axis=0)[pair_valid]
    ) / safe_delta[pair_valid, None]
    metadata[:, 2:4] = np.clip(velocity / 8.0, -1.0, 1.0)
    duration = max(float(frame_time[-1] - frame_time[0]), 1.0)
    metadata[:, 4] = ((frame_time - frame_time[0]) / duration).astype(np.float32)
    metadata[:, 5] = ((frame_time - frame_time[-1]) / duration).astype(np.float32)
    metadata[:, 6] = keep.astype(np.float32)
    metadata[:, 7] = np.clip(
        (gaze_time - frame_time) / float(GAZE_VALID_MAX_AGE_NS), -1.0, 1.0
    ).astype(np.float32)
    metadata[:, 8] = GAZE_ROI_FOV_DEGREES / 180.0
    metadata[:, 9] = np.asarray(crop_scale, dtype=np.float32)
    metadata[:, 10] = np.asarray(padding_fraction, dtype=np.float32)
    metadata[~keep, 0:4] = 0.0
    return metadata
