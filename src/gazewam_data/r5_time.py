# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Time-domain primitives for the R5 NymeriaPlus canonical dataset."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

XSENS_NOMINAL_PERIOD_US: float = 1000000.0 / 240.0
XSENS_PERIOD_TOLERANCE_US: int = 1000
XSENS_MAX_REPAIR_DRIFT_US: int = 10000


@dataclass(frozen=True, slots=True)
class NearestBrackets:
    left_index: np.ndarray
    right_index: np.ndarray
    nearest_index: np.ndarray
    left_delta_ns: np.ndarray
    right_delta_ns: np.ndarray
    nearest_delta_ns: np.ndarray
    inside_coverage: np.ndarray


@dataclass(frozen=True, slots=True)
class RepairedTimestamps:
    raw_us: np.ndarray
    repaired_us: np.ndarray
    irregular_interval_after_row: np.ndarray
    repair_applied: bool
    proposed_final_drift_us: int


def stable_sort_unique_timestamps(
    timestamps_ns: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return sorted unique timestamps, source indices, and duplicate masks."""
    timestamps = np.asarray(timestamps_ns, dtype=np.int64)
    if timestamps.ndim != 1:
        raise ValueError("timestamps must be one-dimensional")
    order = np.argsort(timestamps, kind="stable")
    sorted_timestamps = timestamps[order]
    duplicate = np.zeros(len(sorted_timestamps), dtype=bool)
    if len(sorted_timestamps) > 1:
        duplicate[1:] = np.diff(sorted_timestamps) == 0
    return (sorted_timestamps[~duplicate], order[~duplicate], duplicate)


def stable_timestamp_order(timestamps_ns: np.ndarray) -> np.ndarray:
    """Return a stable chronological row order without dropping duplicates."""
    timestamps = np.asarray(timestamps_ns, dtype=np.int64)
    if timestamps.ndim != 1:
        raise ValueError("timestamps must be one-dimensional")
    return np.argsort(timestamps, kind="stable").astype(np.int64, copy=False)


def nearest_brackets(query_ns: np.ndarray, source_ns: np.ndarray) -> NearestBrackets:
    """Find deterministic bracketing and nearest samples without extrapolation."""
    query = np.asarray(query_ns, dtype=np.int64)
    source = np.asarray(source_ns, dtype=np.int64)
    if query.ndim != 1 or source.ndim != 1 or len(source) == 0:
        raise ValueError("query and source must be non-empty one-dimensional arrays")
    if np.any(np.diff(source) <= 0):
        raise ValueError("source timestamps must be strictly increasing")
    insertion = np.searchsorted(source, query, side="left")
    right = np.clip(insertion, 0, len(source) - 1)
    left = np.clip(insertion - 1, 0, len(source) - 1)
    left_delta = source[left] - query
    right_delta = source[right] - query
    choose_left = np.abs(left_delta) <= np.abs(right_delta)
    nearest = np.where(choose_left, left, right)
    nearest_delta = source[nearest] - query
    inside = (query >= source[0]) & (query <= source[-1])
    return NearestBrackets(
        left_index=left.astype(np.int64, copy=False),
        right_index=right.astype(np.int64, copy=False),
        nearest_index=nearest.astype(np.int64, copy=False),
        left_delta_ns=left_delta.astype(np.int64, copy=False),
        right_delta_ns=right_delta.astype(np.int64, copy=False),
        nearest_delta_ns=nearest_delta.astype(np.int64, copy=False),
        inside_coverage=inside,
    )


def repair_xsens_timestamps(timestamps_us: np.ndarray) -> RepairedTimestamps:
    """Apply the released Nymeria timestamp repair while retaining raw time."""
    raw = np.asarray(timestamps_us, dtype=np.int64)
    if raw.ndim != 1 or len(raw) < 2:
        raise ValueError("XSens timestamps must contain at least two samples")
    intervals = np.diff(raw)
    irregular = np.abs(intervals - XSENS_NOMINAL_PERIOD_US) > XSENS_PERIOD_TOLERANCE_US
    proposed_intervals = intervals.copy()
    proposed_intervals[irregular] = int(XSENS_NOMINAL_PERIOD_US)
    proposed = raw[0] + np.concatenate(
        [np.zeros(1, dtype=np.int64), np.cumsum(proposed_intervals)]
    )
    proposed_drift = int(abs(proposed[-1] - raw[-1]))
    apply_repair = (
        bool(np.any(irregular)) and proposed_drift <= XSENS_MAX_REPAIR_DRIFT_US
    )
    return RepairedTimestamps(
        raw_us=raw,
        repaired_us=proposed if apply_repair else raw.copy(),
        irregular_interval_after_row=irregular,
        repair_applied=apply_repair,
        proposed_final_drift_us=proposed_drift,
    )


def quaternion_validity_wxyz(quaternion: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return finite/non-degenerate masks and norms for WXYZ quaternions."""
    value = np.asarray(quaternion)
    if value.ndim < 2 or value.shape[-1] != 4:
        raise ValueError("quaternion input must end in four WXYZ components")
    norms = np.linalg.norm(value.astype(np.float64), axis=-1)
    valid = np.isfinite(value).all(axis=-1) & (norms >= 0.1)
    return (valid, norms)
