# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Independent structural and checksum verification for R5 sequences."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pyarrow.parquet as pq
from gazewam_data.r5_schema import R5QualityGates


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected JSON object in {path}")
    return value


def _parquet_rows(path: Path) -> int:
    return pq.ParquetFile(path).metadata.num_rows


def _column(path: Path, name: str) -> np.ndarray:
    return np.asarray(pq.read_table(path, columns=[name])[name])


def _assert_sorted(path: Path, column: str, *, strict: bool) -> int:
    values = _column(path, column).astype(np.int64, copy=False)
    difference = np.diff(values)
    invalid = difference <= 0 if strict else difference < 0
    invalid_count = int(np.sum(invalid))
    if invalid_count:
        qualifier = "strictly " if strict else ""
        raise ValueError(f"{path}:{column} is not {qualifier}sorted")
    return len(values)


def _verify_observation_buckets(root: Path) -> dict[str, int]:
    manifest_value = json.loads(
        (root / "scene" / "observations_manifest.json").read_text(encoding="utf-8")
    )
    if not isinstance(manifest_value, list):
        raise TypeError("observation manifest must be a list")
    rows = 0
    previous_bucket: int | None = None
    for value in manifest_value:
        if not isinstance(value, dict):
            raise TypeError("observation manifest entries must be objects")
        bucket = int(value["bucket"])
        if previous_bucket is not None and bucket <= previous_bucket:
            raise ValueError("observation buckets are not strictly ordered")
        path = root / str(value["path"])
        parquet_rows = _parquet_rows(path)
        if parquet_rows != int(value["rows"]):
            raise ValueError(f"observation row-count mismatch in {path}")
        rows += parquet_rows
        previous_bucket = bucket
    return {"bucket_count": len(manifest_value), "rows": rows}


def _verify_object_annotations(root: Path) -> dict[str, int | bool]:
    source = _read_json(root / "source_catalog.json")
    release = source.get("public_release")
    artifacts = release.get("artifacts") if isinstance(release, dict) else None
    required = isinstance(artifacts, dict) and "object_bounding_box" in artifacts
    if not required:
        return {"required": False, "file_count": 0}
    expected = (
        root / "objects" / "instances.json",
        root / "objects" / "3dbb.parquet",
        root / "objects" / "scene_objects.parquet",
        root / "objects" / "2dbb_recording_head.parquet",
    )
    missing = [str(path) for path in expected if not path.is_file()]
    if missing:
        raise ValueError(
            f"released object annotations were not materialized: {missing}"
        )
    return {"required": True, "file_count": len(expected)}


def _alignment_specifications(root: Path) -> list[tuple[str, str, Path, str, int]]:
    gates = R5QualityGates()
    return [
        (
            "gaze",
            "rgb_device_time_ns",
            root / "gaze" / "personalized.parquet",
            "timestamp_device_ns",
            gates.gaze_max_age_ns,
        ),
        (
            "xsens",
            "rgb_timecode_ns",
            root / "body" / "xsens_frame_index.parquet",
            "repaired_timecode_ns",
            gates.body_max_age_ns,
        ),
        (
            "smpl",
            "rgb_timecode_ns",
            root / "body" / "smpl_frame_index.parquet",
            "timecode_ns",
            gates.body_max_age_ns,
        ),
        (
            "mhr",
            "rgb_timecode_ns",
            root / "body" / "mhr_frame_index.parquet",
            "timecode_ns",
            gates.body_max_age_ns,
        ),
        (
            "head",
            "rgb_device_time_ns",
            root / "trajectories" / "head_closed.parquet",
            "timestamp_device_ns",
            gates.trajectory_max_age_ns,
        ),
        (
            "calibration",
            "rgb_device_time_ns",
            root / "calibration" / "online_calibration_index.parquet",
            "timestamp_device_ns",
            gates.calibration_max_age_ns,
        ),
        (
            "left_wrist",
            "left_wrist_query_device_time_ns",
            root / "trajectories" / "left_wrist_closed.parquet",
            "timestamp_device_ns",
            gates.trajectory_max_age_ns,
        ),
        (
            "right_wrist",
            "right_wrist_query_device_time_ns",
            root / "trajectories" / "right_wrist_closed.parquet",
            "timestamp_device_ns",
            gates.trajectory_max_age_ns,
        ),
    ]


def _verify_one_alignment(
    aligned: Mapping[str, np.ndarray],
    prefix: str,
    query_name: str,
    source_path: Path,
    source_column: str,
    max_age_ns: int,
) -> dict[str, int | float]:
    source = _column(source_path, source_column).astype(np.int64, copy=False)
    query = aligned[query_name].astype(np.int64, copy=False)
    index = aligned[f"{prefix}_nearest_source_index"].astype(np.int64, copy=False)
    if np.any(index < 0) or np.any(index >= len(source)):
        raise ValueError(f"{prefix} alignment contains out-of-range source indices")
    expected_delta = source[index] - query
    delta = aligned[f"{prefix}_nearest_delta_ns"].astype(np.int64, copy=False)
    if not np.array_equal(expected_delta, delta):
        raise ValueError(f"{prefix} alignment residual does not round-trip")
    inside = aligned[f"{prefix}_inside_coverage"].astype(bool, copy=False)
    expected_inside = (query >= source[0]) & (query <= source[-1])
    if not np.array_equal(expected_inside, inside):
        raise ValueError(f"{prefix} alignment coverage mask is inconsistent")
    valid = aligned[f"{prefix}_valid"].astype(bool, copy=False)
    expected_valid = inside & (np.abs(delta) <= max_age_ns)
    if not np.array_equal(expected_valid, valid):
        raise ValueError(f"{prefix} alignment validity mask is inconsistent")
    return {
        "rows": len(query),
        "valid_fraction": float(np.mean(valid)),
        "maximum_valid_age_ns": int(np.max(np.abs(delta[valid])))
        if np.any(valid)
        else 0,
    }


def _verify_alignments(root: Path) -> dict[str, dict[str, int | float]]:
    path = root / "aligned" / "rgb_native_alignment.parquet"
    table = pq.read_table(path)
    aligned = {name: np.asarray(table[name]) for name in table.column_names}
    reports: dict[str, dict[str, int | float]] = {}
    for (
        prefix,
        query,
        source_path,
        source_column,
        max_age_ns,
    ) in _alignment_specifications(root):
        reports[prefix] = _verify_one_alignment(
            aligned, prefix, query, source_path, source_column, max_age_ns
        )
    required = np.logical_and.reduce(
        [
            aligned[f"{prefix}_valid"].astype(bool, copy=False)
            for prefix, _, _, _, _ in _alignment_specifications(root)
        ]
    )
    if not np.array_equal(required, aligned["all_required_time_matches_valid"]):
        raise ValueError("combined alignment validity mask is inconsistent")
    return reports


def verify_sequence_structure(root: Path) -> dict[str, Any]:
    """Verify row counts, sortedness, and exact alignment round trips."""
    quality = _read_json(root / "quality_report.json")
    rows = {
        "rgb": _assert_sorted(
            root / "rgb_frames.parquet", "device_time_ns", strict=True
        ),
        "gaze": _assert_sorted(
            root / "gaze" / "personalized.parquet", "timestamp_device_ns", strict=False
        ),
        "xsens": _assert_sorted(
            root / "body" / "xsens_frame_index.parquet",
            "repaired_timecode_ns",
            strict=False,
        ),
        "smpl": _assert_sorted(
            root / "body" / "smpl_frame_index.parquet", "timecode_ns", strict=False
        ),
        "mhr": _assert_sorted(
            root / "body" / "mhr_frame_index.parquet", "timecode_ns", strict=True
        ),
        "points": _parquet_rows(root / "scene" / "semidense_points.parquet"),
    }
    expected = {
        "rgb": int(quality["vrs"]["rgb_frames"]),
        "gaze": int(quality["gaze"]["personalized"]["rows"]),
        "xsens": int(quality["body"]["xsens_frames"]),
        "smpl": int(quality["body"]["smpl_frames"]),
        "mhr": int(quality["body"]["mhr_frames"]),
        "points": int(quality["points"]["rows"]),
    }
    if rows != expected:
        raise ValueError(
            f"canonical row counts differ from report: {rows} != {expected}"
        )
    observations = _verify_observation_buckets(root)
    if observations["rows"] != int(quality["observations"]["rows"]):
        raise ValueError("observation bucket total differs from quality report")
    return {
        "status": "passed",
        "row_counts": rows,
        "observations": observations,
        "objects": _verify_object_annotations(root),
        "alignments": _verify_alignments(root),
    }
