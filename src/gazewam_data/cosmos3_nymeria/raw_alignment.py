# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Auditable temporal alignment primitives for raw Nymeria training views."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class InterpolationPlan:
    left_index: np.ndarray
    right_index: np.ndarray
    nearest_index: np.ndarray
    left_delta_ns: np.ndarray
    right_delta_ns: np.ndarray
    nearest_delta_ns: np.ndarray
    alpha: np.ndarray
    valid: np.ndarray


@dataclass(frozen=True, slots=True)
class BodyFrameAlignment:
    plan: InterpolationPlan
    translation_m: np.ndarray
    quaternion_wxyz: np.ndarray
    joint_valid: np.ndarray


@dataclass(frozen=True, slots=True)
class GazeFrameAlignment:
    source_index: np.ndarray
    source_timestamp_ns: np.ndarray
    age_ns: np.ndarray
    valid: np.ndarray


def build_interpolation_plan(
    source_timestamps_ns: np.ndarray,
    query_timestamps_ns: np.ndarray,
    *,
    max_nearest_age_ns: int,
) -> InterpolationPlan:
    """Find bracketing rows without extrapolating outside source coverage."""
    source = np.asarray(source_timestamps_ns, dtype=np.int64)
    query = np.asarray(query_timestamps_ns, dtype=np.int64)
    if source.ndim != 1 or query.ndim != 1 or len(source) < 2:
        raise ValueError("source/query timestamps must be one-dimensional")
    if np.any(np.diff(source) <= 0):
        raise ValueError("source timestamps must be strictly increasing")
    if max_nearest_age_ns < 0:
        raise ValueError("max_nearest_age_ns must be non-negative")
    insertion = np.searchsorted(source, query, side="left")
    right = np.clip(insertion, 0, len(source) - 1)
    left = np.clip(insertion - 1, 0, len(source) - 1)
    left_delta = source[left] - query
    right_delta = source[right] - query
    choose_left = np.abs(left_delta) <= np.abs(right_delta)
    nearest = np.where(choose_left, left, right).astype(np.int64, copy=False)
    nearest_delta = source[nearest] - query
    inside = (query >= source[0]) & (query <= source[-1])
    denominator = source[right] - source[left]
    alpha = np.divide(
        query - source[left],
        denominator,
        out=np.zeros(len(query), dtype=np.float64),
        where=denominator != 0,
    )
    valid = inside & (np.abs(nearest_delta) <= max_nearest_age_ns)
    return InterpolationPlan(
        left_index=left.astype(np.int64, copy=False),
        right_index=right.astype(np.int64, copy=False),
        nearest_index=nearest,
        left_delta_ns=left_delta.astype(np.int64, copy=False),
        right_delta_ns=right_delta.astype(np.int64, copy=False),
        nearest_delta_ns=nearest_delta.astype(np.int64, copy=False),
        alpha=alpha.astype(np.float32),
        valid=valid,
    )


def interpolate_body_frames(
    source_timestamps_ns: np.ndarray,
    translation_m: np.ndarray,
    quaternion_wxyz: np.ndarray,
    query_timestamps_ns: np.ndarray,
    *,
    max_nearest_age_ns: int = 8000000,
) -> BodyFrameAlignment:
    """Interpolate absolute 23-segment poses and retain per-joint validity."""
    translation = np.asarray(translation_m, dtype=np.float64)
    quaternion = np.asarray(quaternion_wxyz, dtype=np.float64)
    if translation.ndim != 3 or translation.shape[-1] != 3:
        raise ValueError("translation_m must have shape [samples,joints,3]")
    if quaternion.shape != (*translation.shape[:-1], 4):
        raise ValueError("quaternion_wxyz must match translation leading dimensions")
    if len(translation) != len(source_timestamps_ns):
        raise ValueError("pose arrays and source timestamps must have equal length")
    plan = build_interpolation_plan(
        source_timestamps_ns, query_timestamps_ns, max_nearest_age_ns=max_nearest_age_ns
    )
    left_translation = translation[plan.left_index]
    right_translation = translation[plan.right_index]
    weight = plan.alpha[:, None, None]
    interpolated_translation = left_translation + weight * (
        right_translation - left_translation
    )
    left_quaternion = quaternion[plan.left_index]
    right_quaternion = quaternion[plan.right_index]
    joint_valid = (
        plan.valid[:, None]
        & np.isfinite(left_translation).all(axis=-1)
        & np.isfinite(right_translation).all(axis=-1)
        & _valid_quaternion(left_quaternion)
        & _valid_quaternion(right_quaternion)
    )
    interpolated_quaternion = slerp_quaternion_wxyz(
        left_quaternion,
        right_quaternion,
        np.broadcast_to(plan.alpha[:, None], left_quaternion.shape[:-1]),
    )
    interpolated_translation[~joint_valid] = np.nan
    interpolated_quaternion[~joint_valid] = np.nan
    return BodyFrameAlignment(
        plan=plan,
        translation_m=interpolated_translation.astype(np.float32),
        quaternion_wxyz=interpolated_quaternion.astype(np.float32),
        joint_valid=joint_valid,
    )


def slerp_quaternion_wxyz(
    left_wxyz: np.ndarray, right_wxyz: np.ndarray, alpha: np.ndarray
) -> np.ndarray:
    """Shortest-arc quaternion interpolation with normalized linear fallback."""
    left = _normalize_quaternion(np.asarray(left_wxyz, dtype=np.float64))
    right = _normalize_quaternion(np.asarray(right_wxyz, dtype=np.float64))
    weight = np.asarray(alpha, dtype=np.float64)
    if left.shape != right.shape or left.shape[-1] != 4:
        raise ValueError("left/right quaternions must have matching [...,4] shapes")
    if weight.shape != left.shape[:-1]:
        raise ValueError("alpha must match quaternion leading dimensions")
    dot = np.sum(left * right, axis=-1, keepdims=True)
    right = np.where(dot < 0.0, -right, right)
    dot = np.clip(np.abs(dot), 0.0, 1.0)
    angle = np.arccos(dot)
    sine = np.sin(angle)
    expanded_weight = weight[..., None]
    safe_sine = np.where(sine > 1e-07, sine, 1.0)
    spherical = (
        np.sin((1.0 - expanded_weight) * angle) / safe_sine * left
        + np.sin(expanded_weight * angle) / safe_sine * right
    )
    linear = left + expanded_weight * (right - left)
    result = np.where(sine > 1e-07, spherical, linear)
    return _normalize_quaternion(result)


def align_gaze_to_frames(
    source_timestamps_ns: np.ndarray,
    source_row_valid: np.ndarray,
    frame_timestamps_ns: np.ndarray,
    *,
    max_age_ns: int = 20000000,
) -> GazeFrameAlignment:
    """Select the nearest valid raw gaze row; never average or fill a gap."""
    source = np.asarray(source_timestamps_ns, dtype=np.int64)
    row_valid = np.asarray(source_row_valid, dtype=np.bool_)
    frames = np.asarray(frame_timestamps_ns, dtype=np.int64)
    if source.ndim != 1 or row_valid.shape != source.shape:
        raise ValueError("gaze timestamps and validity must be matching vectors")
    if frames.ndim != 1 or max_age_ns < 0:
        raise ValueError("frame timestamps must be a vector and max age non-negative")
    valid_source_indices = np.flatnonzero(row_valid)
    if len(valid_source_indices) == 0:
        return GazeFrameAlignment(
            source_index=np.full(len(frames), -1, dtype=np.int64),
            source_timestamp_ns=np.full(len(frames), -1, dtype=np.int64),
            age_ns=np.full(len(frames), np.iinfo(np.int64).max, dtype=np.int64),
            valid=np.zeros(len(frames), dtype=np.bool_),
        )
    valid_timestamps = source[valid_source_indices]
    if np.any(np.diff(valid_timestamps) <= 0):
        raise ValueError("valid gaze timestamps must be strictly increasing")
    plan = build_interpolation_plan(
        valid_timestamps, frames, max_nearest_age_ns=max_age_ns
    )
    source_index = valid_source_indices[plan.nearest_index]
    source_timestamp = source[source_index]
    return GazeFrameAlignment(
        source_index=source_index.astype(np.int64, copy=False),
        source_timestamp_ns=source_timestamp.astype(np.int64, copy=False),
        age_ns=(source_timestamp - frames).astype(np.int64, copy=False),
        valid=plan.valid,
    )


def native_window_indices(
    source_timestamps_ns: np.ndarray, start_ns: int, end_ns: int
) -> np.ndarray:
    """Return raw rows inside an inclusive clip interval in source order."""
    source = np.asarray(source_timestamps_ns, dtype=np.int64)
    if source.ndim != 1 or start_ns > end_ns:
        raise ValueError("invalid native window bounds")
    return np.flatnonzero((source >= start_ns) & (source <= end_ns)).astype(
        np.int64, copy=False
    )


def _valid_quaternion(quaternion: np.ndarray) -> np.ndarray:
    return np.isfinite(quaternion).all(axis=-1) & (
        np.linalg.norm(quaternion, axis=-1) >= 0.1
    )


def _normalize_quaternion(quaternion: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(quaternion, axis=-1, keepdims=True)
    return np.divide(
        quaternion, norm, out=np.full_like(quaternion, np.nan), where=norm >= 1e-12
    )
