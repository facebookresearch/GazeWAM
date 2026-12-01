# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Frame-exact gaze alignment for fixed Nymeria clips.

Nymeria R5 head RGB runs at 30 FPS and personalized MPS gaze at 10 Hz; every
gaze sample is captured by the same trigger as every third RGB frame and is
timestamped about 0.1 ms after it. The 16 FPS clip timeline therefore has a
measured gaze sample for only about one frame in three. Each frame instead
receives gaze evaluated at its own capture time: the coincident measured
sample when one exists, otherwise interpolation between the two bracketing
measured samples. Context frames never use a sample after the prediction
boundary beyond the same-trigger tolerance.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

CONTEXT_FRAMES = 13
TOTAL_FRAMES = 45
SAME_TRIGGER_TOLERANCE_NS = 1000000
MAX_BRACKET_SPAN_NS = 110000000
MAX_HOLD_AGE_NS = 110000000
GAP_NEAREST_MAX_AGE_NS = 50000000
RGB_NATIVE_SIZE = 1408


class AlignmentSource(IntEnum):
    NONE = 0
    EXACT = 1
    INTERPOLATED = 2
    CAUSAL_HOLD = 3
    GAP_NEAREST = 4


@dataclass(frozen=True)
class FrameAlignmentPlan:
    source: np.ndarray
    prev: np.ndarray
    next: np.ndarray
    alpha: np.ndarray
    effective_timestamp_ns: np.ndarray

    @property
    def has_support(self) -> np.ndarray:
        return self.source != AlignmentSource.NONE

    @property
    def nearest_support(self) -> np.ndarray:
        return np.where(self.alpha > 0.5, self.next, self.prev)


def plan_frame_alignment(
    frame_timestamp_ns: np.ndarray,
    row_timestamp_ns: np.ndarray,
    row_valid: np.ndarray,
    boundary_ns: int,
    context_frames: int = CONTEXT_FRAMES,
) -> FrameAlignmentPlan:
    """Select measured support rows for gaze at each frame's capture time."""
    frames = np.asarray(frame_timestamp_ns, dtype=np.int64)
    rows = np.asarray(row_timestamp_ns, dtype=np.int64)
    valid = np.asarray(row_valid, dtype=np.bool_)
    if rows.shape != valid.shape:
        raise ValueError("gaze row timestamps and validity must align")
    if np.any(np.diff(rows) <= 0):
        raise ValueError("gaze rows must be strictly increasing in time")
    count = len(frames)
    source = np.zeros(count, dtype=np.uint8)
    prev = np.full(count, -1, dtype=np.int64)
    nxt = np.full(count, -1, dtype=np.int64)
    alpha = np.zeros(count, dtype=np.float32)
    effective = frames.copy()
    valid_index = np.flatnonzero(valid)
    valid_time = rows[valid_index]
    causal_limit = int(boundary_ns) + SAME_TRIGGER_TOLERANCE_NS
    for frame in range(count):
        time = int(frames[frame])
        causal = frame < context_frames
        usable = (
            valid_time <= causal_limit if causal else np.ones_like(valid_time, bool)
        )
        index, stamps = (valid_index[usable], valid_time[usable])
        if len(stamps) == 0:
            continue
        nearest = int(np.argmin(np.abs(stamps - time)))
        if abs(int(stamps[nearest]) - time) <= SAME_TRIGGER_TOLERANCE_NS:
            source[frame] = AlignmentSource.EXACT
            prev[frame] = nxt[frame] = index[nearest]
            continue
        right = int(np.searchsorted(stamps, time))
        if (
            0 < right < len(stamps)
            and stamps[right] - stamps[right - 1] <= MAX_BRACKET_SPAN_NS
        ):
            source[frame] = AlignmentSource.INTERPOLATED
            prev[frame], nxt[frame] = (index[right - 1], index[right])
            alpha[frame] = (time - int(stamps[right - 1])) / float(
                stamps[right] - stamps[right - 1]
            )
            continue
        future_exists = bool(np.any(valid_time > max(time, causal_limit)))
        if (
            causal
            and right == len(stamps)
            and (right > 0)
            and future_exists
            and (time - int(stamps[right - 1]) <= MAX_HOLD_AGE_NS)
        ):
            source[frame] = AlignmentSource.CAUSAL_HOLD
            prev[frame] = nxt[frame] = index[right - 1]
            effective[frame] = stamps[right - 1]
            continue
        if abs(int(stamps[nearest]) - time) <= GAP_NEAREST_MAX_AGE_NS:
            source[frame] = AlignmentSource.GAP_NEAREST
            prev[frame] = nxt[frame] = index[nearest]
            effective[frame] = stamps[nearest]
    return FrameAlignmentPlan(source, prev, nxt, alpha, effective)


def interpolate_rows(values: np.ndarray, plan: FrameAlignmentPlan) -> np.ndarray:
    """Linear interpolation of per-row values at frame times; NaN without support."""
    data = np.asarray(values, dtype=np.float64)
    out = np.full((len(plan.source), *data.shape[1:]), np.nan, dtype=np.float64)
    ok = plan.has_support
    weight = plan.alpha[ok].astype(np.float64).reshape(-1, *[1] * (data.ndim - 1))
    out[ok] = (1.0 - weight) * data[plan.prev[ok]] + weight * data[plan.next[ok]]
    return out


def interpolate_unit_vectors(
    vectors: np.ndarray, plan: FrameAlignmentPlan
) -> np.ndarray:
    """Spherical interpolation of unit vectors at frame times; zeros without support."""
    data = np.asarray(vectors, dtype=np.float64)
    out = np.zeros((len(plan.source), 3), dtype=np.float64)
    for frame in np.flatnonzero(plan.has_support):
        a, b = (data[plan.prev[frame]], data[plan.next[frame]])
        t = float(plan.alpha[frame])
        cosine = float(np.clip(np.dot(a, b), -1.0, 1.0))
        angle = np.arccos(cosine)
        if np.sin(angle) > 1e-08:
            value = (np.sin((1 - t) * angle) * a + np.sin(t * angle) * b) / np.sin(
                angle
            )
        else:
            value = (1 - t) * a + t * b
        out[frame] = value / max(float(np.linalg.norm(value)), 1e-12)
    return out


def supported(mask: np.ndarray, plan: FrameAlignmentPlan) -> np.ndarray:
    """True where every support row used by a frame satisfies ``mask``."""
    rows = np.asarray(mask, dtype=np.bool_)
    ok = plan.has_support.copy()
    ok[ok] = rows[plan.prev[ok]] & rows[plan.next[ok]]
    return ok


def validity_masks(
    plan: FrameAlignmentPlan, frame_timestamp_ns: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return (20 ms, 50 ms) temporal-registration masks for aligned gaze."""
    age = np.abs(plan.effective_timestamp_ns - np.asarray(frame_timestamp_ns, np.int64))
    registered = np.isin(
        plan.source, (AlignmentSource.EXACT, AlignmentSource.INTERPOLATED)
    )
    held = plan.has_support & ~registered
    return (
        registered | held & (age <= 20000000),
        registered | held & (age <= 50000000),
    )


def rotation_from_quaternion_xyzw(quaternion: np.ndarray) -> np.ndarray:
    x, y, z, w = np.asarray(quaternion, dtype=np.float64) / np.linalg.norm(quaternion)
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def native_to_preview_uv(uv: np.ndarray) -> np.ndarray:
    """Map native Aria RGB normalized (u, v) to the clockwise-rotated preview."""
    value = np.asarray(uv, dtype=np.float64)
    return np.stack((1.0 - value[..., 1], value[..., 0]), axis=-1)
