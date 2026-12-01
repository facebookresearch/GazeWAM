# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Frame-exact gaze fields of one window, used by Stage A.

The gaze fields of each window are computed from its native gaze rows and the R5
canonical per-sample gaze relations, aligned to the 45 frames (``transform_sample``);
``StatsAccumulator`` collects the per-sequence alignment statistics.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from gazewam_data.cosmos3_nymeria.gaze_alignment import (
    AlignmentSource,
    CONTEXT_FRAMES,
    interpolate_rows,
    interpolate_unit_vectors,
    native_to_preview_uv,
    plan_frame_alignment,
    RGB_NATIVE_SIZE,
    rotation_from_quaternion_xyzw,
    SAME_TRIGGER_TOLERANCE_NS,
    supported,
    TOTAL_FRAMES,
    validity_masks,
)
from gazewam_data.local_io import transfer

logger: logging.Logger = logging.getLogger(__name__)
DATASET_PROTOCOL = "nymeria_cosmos3_gaze_aligned_r1"
PIPELINE_REVISION = "frame_exact_gaze_v1_20260930"
DROP_KEYS = frozenset(
    {
        "point_xyz_boundary_m",
        "point_attributes",
        "point_uid",
        "point_mask",
        "point_context_observed_unique",
    }
)
MAX_HEAD_POSE_AGE_NS = 3000000
RELATION_COLUMNS = [
    "source_gaze_row_index",
    "timestamp_device_ns",
    "world_ray_valid",
    "origin_world_x_m",
    "origin_world_y_m",
    "origin_world_z_m",
    "direction_world_x",
    "direction_world_y",
    "direction_world_z",
    "reported_depth_m",
    "reported_depth_valid",
    "rgb_projection_u",
    "rgb_projection_v",
    "rgb_projection_valid",
    "rgb_projection_in_frame",
]
HEAD_COLUMNS = [
    "timestamp_device_ns",
    "tx_world_device",
    "ty_world_device",
    "tz_world_device",
    "qx_world_device",
    "qy_world_device",
    "qz_world_device",
    "qw_world_device",
]


def _bucket_path(remote: str) -> str:
    return remote


def _local_transfer(args: list[str], attempts: int = 5) -> None:
    transfer(args)


def _get(remote: str, local: Path) -> Path:
    local.parent.mkdir(parents=True, exist_ok=True)
    local.unlink(missing_ok=True)
    _local_transfer(["get", _bucket_path(remote), str(local)])
    return local


class SequenceSources:
    """Per-sequence R5 canonical tables needed for aligned gaze geometry."""

    def __init__(self, work: Path, r5_sequence_root: str) -> None:
        relations = pq.read_table(
            _get(
                f"{r5_sequence_root}/relations/gaze_scene_soft_candidates.parquet",
                work / "relations.parquet",
            ),
            columns=RELATION_COLUMNS,
        )
        column = {
            name: relations[name].to_numpy(zero_copy_only=False)
            for name in RELATION_COLUMNS
        }
        self.row = column["source_gaze_row_index"].astype(np.int64)
        if np.any(np.diff(self.row) <= 0):
            order = np.argsort(self.row)
            column = {name: value[order] for name, value in column.items()}
            self.row = self.row[order]
        self.timestamp_ns = column["timestamp_device_ns"].astype(np.int64)
        self.world_valid = column["world_ray_valid"].astype(bool)
        self.origin_world = np.stack(
            [column[f"origin_world_{a}_m"] for a in "xyz"], -1
        ).astype(np.float64)
        self.direction_world = np.stack(
            [column[f"direction_world_{a}"] for a in "xyz"], -1
        ).astype(np.float64)
        self.depth_m = column["reported_depth_m"].astype(np.float64)
        self.depth_valid = column["reported_depth_valid"].astype(bool)
        self.uv_px = np.stack(
            [column["rgb_projection_u"], column["rgb_projection_v"]], -1
        ).astype(np.float64)
        self.uv_valid = column["rgb_projection_valid"].astype(bool) & column[
            "rgb_projection_in_frame"
        ].astype(bool)
        head = pq.read_table(
            _get(
                f"{r5_sequence_root}/trajectories/head_closed.parquet",
                work / "head.parquet",
            ),
            columns=HEAD_COLUMNS,
        )
        self.head_time = head["timestamp_device_ns"].to_numpy().astype(np.int64)
        self.head_t = np.stack(
            [head[f"t{a}_world_device"].to_numpy() for a in "xyz"], -1
        ).astype(np.float64)
        self.head_q = np.stack(
            [head[f"q{a}_world_device"].to_numpy() for a in "xyzw"], -1
        ).astype(np.float64)
        (work / "head.parquet").unlink()
        rgb = pq.read_table(
            _get(f"{r5_sequence_root}/rgb_frames.parquet", work / "rgb.parquet"),
            columns=["device_time_ns"],
        )
        self.rgb_time = rgb["device_time_ns"].to_numpy().astype(np.int64)

    def lookup(self, source_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        index = np.clip(np.searchsorted(self.row, source_rows), 0, len(self.row) - 1)
        return (index, self.row[index] == source_rows)

    def boundary_pose(self, boundary_ns: int) -> tuple[np.ndarray, np.ndarray, int]:
        right = int(
            np.clip(
                np.searchsorted(self.head_time, boundary_ns), 1, len(self.head_time) - 1
            )
        )
        index = (
            right - 1
            if abs(boundary_ns - int(self.head_time[right - 1]))
            <= abs(int(self.head_time[right]) - boundary_ns)
            else right
        )
        age = abs(int(self.head_time[index]) - boundary_ns)
        if age > MAX_HEAD_POSE_AGE_NS:
            raise ValueError(f"boundary head pose age {age} ns exceeds 3 ms")
        return (self.head_t[index], self.head_q[index], age)


def _legacy_rotation(quaternion: np.ndarray) -> np.ndarray:
    rotation = rotation_from_quaternion_xyzw(quaternion)
    x, _, z, w = np.asarray(quaternion, np.float64) / np.linalg.norm(quaternion)
    rotation[1, 1] = 1 - 2 * (x * x + z * w)
    return rotation


def transform_sample(
    arrays: Any, sources: SequenceSources
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    frame_ts = np.asarray(arrays["device_timestamps_ns"], np.int64)
    boundary = int(np.asarray(arrays["prediction_boundary_device_time_ns"]).item())
    if frame_ts.shape != (TOTAL_FRAMES,) or boundary != int(
        frame_ts[CONTEXT_FRAMES - 1]
    ):
        raise ValueError("unexpected frame timeline or prediction boundary")
    columns = [str(c) for c in np.asarray(arrays["gaze_numeric_columns"]).tolist()]
    values = np.asarray(arrays["gaze_numeric_values"], np.float64)
    row_ts = np.asarray(arrays["gaze_timestamp_ns"], np.int64)
    source_rows = np.asarray(arrays["gaze_source_row"], np.int64)
    angles = values[
        :,
        [
            columns.index("left_yaw_rads_cpf"),
            columns.index("right_yaw_rads_cpf"),
            columns.index("pitch_rads_cpf"),
        ],
    ]
    row_ok = np.asarray(arrays["gaze_row_valid"], bool) & np.isfinite(angles).all(-1)
    plan = plan_frame_alignment(frame_ts, row_ts, row_ok, boundary)
    within_20ms, within_50ms = validity_masks(plan, frame_ts)
    has = plan.has_support
    nearest = plan.nearest_support
    numeric = interpolate_rows(values, plan).astype(np.float32)
    rel_index, rel_found = sources.lookup(source_rows)
    uv_rows = sources.uv_px[rel_index] / (RGB_NATIVE_SIZE - 1.0)
    uv_ok_rows = rel_found & sources.uv_valid[rel_index]
    uv = interpolate_rows(uv_rows, plan)
    uv_valid = (
        supported(uv_ok_rows, plan)
        & np.isfinite(uv).all(-1)
        & (uv >= 0).all(-1)
        & (uv <= 1).all(-1)
    )
    uv = np.where(uv_valid[:, None], uv, 0.0)
    center, quaternion, pose_age = sources.boundary_pose(boundary)
    rotation = rotation_from_quaternion_xyzw(quaternion)
    world_ok_rows = rel_found & sources.world_valid[rel_index]
    origin = interpolate_rows(sources.origin_world[rel_index], plan)
    direction = interpolate_unit_vectors(sources.direction_world[rel_index], plan)
    scene_valid = supported(world_ok_rows, plan)[:CONTEXT_FRAMES]
    origin_boundary = np.where(
        scene_valid[:, None], (origin[:CONTEXT_FRAMES] - center) @ rotation, 0.0
    )
    direction_boundary = np.where(
        scene_valid[:, None], direction[:CONTEXT_FRAMES] @ rotation, 0.0
    )
    depth_ok_rows = (
        rel_found
        & sources.depth_valid[rel_index]
        & np.isfinite(sources.depth_m[rel_index])
    )
    depth = interpolate_rows(sources.depth_m[rel_index], plan)[:CONTEXT_FRAMES]
    depth_valid = supported(depth_ok_rows, plan)[:CONTEXT_FRAMES]
    effective = plan.effective_timestamp_ns
    sessions = np.asarray(arrays["gaze_session_uid"])
    frame_session = np.where(has, sessions[np.maximum(nearest, 0)], "").astype(
        sessions.dtype
    )
    world_from_device = np.eye(4)
    world_from_device[:3, :3] = rotation
    world_from_device[:3, 3] = center
    sample = {
        key: np.asarray(arrays[key]) for key in arrays.files if key not in DROP_KEYS
    }
    sample.update(
        {
            "gaze_frame_nearest_age_ns": np.asarray(
                arrays["gaze_frame_age_ns"], np.int64
            ),
            "gaze_frame_nearest_source_row": np.asarray(
                arrays["gaze_frame_source_row"], np.int64
            ),
            "gaze_frame_numeric_values": numeric,
            "gaze_frame_timestamp_ns": effective.astype(np.int64),
            "gaze_frame_age_ns": (effective - frame_ts).astype(np.int64),
            "gaze_frame_source_row": np.where(
                has, source_rows[np.maximum(nearest, 0)], -1
            ).astype(np.int64),
            "gaze_frame_native_index": np.where(has, nearest, -1).astype(np.int64),
            "gaze_frame_session_uid": frame_session,
            "gaze_frame_source_available": has,
            "gaze_frame_valid": within_20ms,
            "gaze_frame_valid_20ms": within_20ms,
            "gaze_frame_valid_50ms": within_50ms,
            "gaze_frame_alignment_source": plan.source.astype(np.uint8),
            "gaze_frame_bracket_prev_index": plan.prev,
            "gaze_frame_bracket_next_index": plan.next,
            "gaze_frame_bracket_prev_dt_ns": np.where(
                has, row_ts[np.maximum(plan.prev, 0)] - frame_ts, 0
            ).astype(np.int64),
            "gaze_frame_bracket_next_dt_ns": np.where(
                has, row_ts[np.maximum(plan.next, 0)] - frame_ts, 0
            ).astype(np.int64),
            "gaze_frame_interp_alpha": plan.alpha.astype(np.float32),
            "gaze_frame_rgb_uv_normalized": uv.astype(np.float32),
            "gaze_frame_rgb_uv_valid": uv_valid,
            "gaze_frame_preview_uv_normalized": np.where(
                uv_valid[:, None], native_to_preview_uv(uv), 0.0
            ).astype(np.float32),
            "gaze_rgb_uv_normalized": uv[:CONTEXT_FRAMES].astype(np.float32),
            "gaze_rgb_valid": uv_valid[:CONTEXT_FRAMES] & has[:CONTEXT_FRAMES],
            "gaze_relation_timestamp_ns": effective[:CONTEXT_FRAMES].astype(np.int64),
            "gaze_reported_depth_m": np.where(depth_valid, depth, 0.0).astype(
                np.float32
            ),
            "gaze_reported_depth_valid": depth_valid,
            "gaze_origin_boundary_m": origin_boundary.astype(np.float32),
            "gaze_direction_boundary": direction_boundary.astype(np.float32),
            "gaze_scene_valid": scene_valid,
            "boundary_head_pose_age_ns": np.asarray(pose_age, np.int64),
            "boundary_world_from_device": world_from_device,
            "gaze_aligned_protocol": np.asarray(DATASET_PROTOCOL),
            "gaze_aligned_pipeline_revision": np.asarray(PIPELINE_REVISION),
        }
    )
    rgb_rows = np.asarray(arrays["source_r5_rgb_row_indices"], np.int64)
    frame_error = np.abs(frame_ts - sources.rgb_time[rgb_rows])
    exact = plan.source == AlignmentSource.EXACT
    legacy_rows = np.asarray(arrays["gaze_frame_source_row"], np.int64)[:CONTEXT_FRAMES]
    legacy_valid = np.asarray(arrays["gaze_scene_valid"], bool)
    legacy_err, fix_err = ([], [])
    if legacy_valid.any():
        idx, found = sources.lookup(legacy_rows)
        legacy_rotation = _legacy_rotation(quaternion)
        for frame in np.flatnonzero(legacy_valid & found):
            stored = np.asarray(arrays["gaze_direction_boundary"][frame], np.float64)
            d = sources.direction_world[idx[frame]]
            old = d @ legacy_rotation
            old /= np.linalg.norm(old)
            new = d @ rotation
            legacy_err.append(
                float(np.degrees(np.arccos(np.clip(old @ stored, -1, 1))))
            )
            fix_err.append(float(np.degrees(np.arccos(np.clip(new @ stored, -1, 1)))))
    context_causal = effective[:CONTEXT_FRAMES][has[:CONTEXT_FRAMES]] - boundary
    loader_roi_valid = (
        sample["gaze_rgb_valid"]
        & within_20ms[:CONTEXT_FRAMES]
        & (sample["gaze_relation_timestamp_ns"] <= boundary)
        & (frame_ts[:CONTEXT_FRAMES] <= boundary)
    )
    stats = {
        "source_by_frame": np.stack(
            [plan.source == s for s in AlignmentSource], -1
        ).astype(np.int64),
        "uv_valid_by_frame": uv_valid.astype(np.int64),
        "valid20_by_frame": within_20ms.astype(np.int64),
        "valid50_by_frame": within_50ms.astype(np.int64),
        "loader_roi_valid_by_frame": loader_roi_valid.astype(np.int64),
        "scene_valid_by_frame": scene_valid.astype(np.int64),
        "frame_rgb_error_max_ns": int(frame_error.max()),
        "exact_offsets_ns": (row_ts[plan.prev[exact]] - frame_ts[exact]).tolist(),
        "context_max_after_boundary_ns": int(context_causal.max())
        if len(context_causal)
        else -(10**18),
        "relation_join_fraction": float(rel_found.mean()),
        "legacy_reproduction_err_deg": legacy_err,
        "legacy_vs_fixed_deg": fix_err,
        "bracket_span_ms": (
            (row_ts[plan.next] - row_ts[plan.prev])[
                plan.source == AlignmentSource.INTERPOLATED
            ]
            / 1000000.0
        ).tolist(),
    }
    if stats["context_max_after_boundary_ns"] > SAME_TRIGGER_TOLERANCE_NS:
        raise ValueError("context gaze crossed the prediction boundary")
    return (sample, stats)


class StatsAccumulator:
    def __init__(self) -> None:
        self.samples = 0
        self.arrays: dict[str, np.ndarray] = {}
        self.frame_rgb_error_max_ns = 0
        self.context_max_after_boundary_ns = -(10**18)
        self.relation_join_min = 1.0
        self.lists: dict[str, list[float]] = {
            "exact_offsets_ns": [],
            "legacy_reproduction_err_deg": [],
            "legacy_vs_fixed_deg": [],
            "bracket_span_ms": [],
        }

    def add(self, stats: dict[str, Any]) -> None:
        self.samples += 1
        for key in (
            "source_by_frame",
            "uv_valid_by_frame",
            "valid20_by_frame",
            "valid50_by_frame",
            "loader_roi_valid_by_frame",
            "scene_valid_by_frame",
        ):
            self.arrays[key] = self.arrays.get(key, 0) + stats[key]
        self.frame_rgb_error_max_ns = max(
            self.frame_rgb_error_max_ns, stats["frame_rgb_error_max_ns"]
        )
        self.context_max_after_boundary_ns = max(
            self.context_max_after_boundary_ns, stats["context_max_after_boundary_ns"]
        )
        self.relation_join_min = min(
            self.relation_join_min, stats["relation_join_fraction"]
        )
        for key in self.lists:
            self.lists[key].extend(stats[key])

    def to_json(self) -> dict[str, Any]:
        def summary(values: list[float]) -> dict[str, float]:
            if not values:
                return {"count": 0}
            array = np.asarray(values, np.float64)
            return {
                "count": int(len(array)),
                "min": float(array.min()),
                "p50": float(np.median(array)),
                "p99": float(np.percentile(array, 99)),
                "max": float(array.max()),
            }

        return {
            "samples": self.samples,
            **{key: np.asarray(value).tolist() for key, value in self.arrays.items()},
            "frame_rgb_error_max_ns": self.frame_rgb_error_max_ns,
            "context_max_after_boundary_ns": self.context_max_after_boundary_ns,
            "relation_join_min_fraction": self.relation_join_min,
            **{key: summary(values) for key, values in self.lists.items()},
        }
