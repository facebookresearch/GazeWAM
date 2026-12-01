# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Build a model-independent NymeriaPlus R5 sequence from staged OSS files."""

from __future__ import annotations

import csv
import gzip
import json
import logging
import math
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
from gazewam_data.r5_parquet import (
    artifact_record,
    write_json,
    write_parquet,
    write_table,
)
from gazewam_data.r5_schema import (
    DEFAULT_GAZE_DEPTH_CAP_M,
    DEFAULT_POINT_MAX_DISTANCE_STD_M,
    DEFAULT_POINT_MAX_INVERSE_DISTANCE_STD,
    POINT_OBSERVATION_BUCKET_NS,
    R5_BUILDER_VERSION,
    R5_SCHEMA_VERSION,
    R5QualityGates,
    XSENS_PART_NAMES,
)
from gazewam_data.r5_time import (
    nearest_brackets,
    quaternion_validity_wxyz,
    repair_xsens_timestamps,
    stable_sort_unique_timestamps,
    stable_timestamp_order,
)
from gazewam_data.r5_verify import verify_sequence_structure
from projectaria_tools.core import data_provider, mps
from projectaria_tools.core.sensor_data import TimeDomain, TimeQueryOptions
from pymomentum.geometry import Character
from scipy.spatial import cKDTree

logger: logging.Logger = logging.getLogger(__name__)
_MISSING_I64 = np.iinfo(np.int64).min
_MHR_MODEL_DIMS = 204
_WORLD_POSE_COLUMNS: tuple[str, ...] = (
    "tx_world_device",
    "ty_world_device",
    "tz_world_device",
    "qx_world_device",
    "qy_world_device",
    "qz_world_device",
    "qw_world_device",
)
_ODOMETRY_POSE_COLUMNS: tuple[str, ...] = (
    "tx_odometry_device",
    "ty_odometry_device",
    "tz_odometry_device",
    "qx_odometry_device",
    "qy_odometry_device",
    "qz_odometry_device",
    "qw_odometry_device",
)


def discover_object_root(root: Path) -> Path | None:
    for relative in ("objects/boxy", "objects", "."):
        candidate = root / relative
        if (candidate / "instances.json").is_file():
            return candidate
    return None


@dataclass(frozen=True, slots=True)
class SequencePaths:
    root: Path
    metadata: Path
    head_data_vrs: Path
    head_motion_vrs: Path
    head_audio_vrs: Path | None
    head_eye_vrs: Path | None
    personalized_gaze: Path
    general_gaze: Path | None
    head_closed_loop: Path
    head_open_loop: Path | None
    head_online_calibration: Path
    semidense_points: Path
    semidense_observations: Path
    left_data_vrs: Path | None
    left_motion_vrs: Path
    left_closed_loop: Path
    left_open_loop: Path | None
    right_data_vrs: Path | None
    right_motion_vrs: Path
    right_closed_loop: Path
    right_open_loop: Path | None
    xsens_npz: Path
    smpl_npz: Path
    mhr_glb: Path
    objects_root: Path | None

    @classmethod
    def discover(cls, root: Path) -> "SequencePaths":
        def required(*candidates: str) -> Path:
            value = _first_existing(root, candidates)
            if value is None:
                raise FileNotFoundError(
                    f"none of the required paths exist under {root}: {candidates}"
                )
            return value

        def optional(*candidates: str) -> Path | None:
            return _first_existing(root, candidates)

        objects_root = discover_object_root(root)
        return cls(
            root=root,
            metadata=required("metadata.json", "metadata/metadata.json"),
            head_data_vrs=required("recording_head/data/data.vrs", "data.vrs"),
            head_motion_vrs=required("recording_head/data/motion.vrs", "motion.vrs"),
            head_audio_vrs=optional("recording_head/data/audio.vrs", "audio.vrs"),
            head_eye_vrs=optional("recording_head/data/et.vrs", "et.vrs"),
            personalized_gaze=required(
                "recording_head/mps/eye_gaze/personalized_eye_gaze.csv",
                "personalized_eye_gaze.csv",
            ),
            general_gaze=optional(
                "recording_head/mps/eye_gaze/general_eye_gaze.csv",
                "general_eye_gaze.csv",
            ),
            head_closed_loop=required(
                "recording_head/mps/slam/closed_loop_trajectory.csv",
                "closed_loop_trajectory.csv",
            ),
            head_open_loop=optional(
                "recording_head/mps/slam/open_loop_trajectory.csv",
                "open_loop_trajectory.csv",
            ),
            head_online_calibration=required(
                "recording_head/mps/slam/online_calibration.jsonl",
                "online_calibration.jsonl",
            ),
            semidense_points=required(
                "recording_head/mps/slam/semidense_points.csv.gz",
                "semidense_points.csv.gz",
            ),
            semidense_observations=required(
                "recording_head/mps/slam/semidense_observations.csv.gz",
                "semidense_observations.csv.gz",
            ),
            left_data_vrs=optional("recording_lwrist/data/data.vrs"),
            left_motion_vrs=required("recording_lwrist/data/motion.vrs"),
            left_closed_loop=required(
                "recording_lwrist/mps/slam/closed_loop_trajectory.csv"
            ),
            left_open_loop=optional(
                "recording_lwrist/mps/slam/open_loop_trajectory.csv"
            ),
            right_data_vrs=optional("recording_rwrist/data/data.vrs"),
            right_motion_vrs=required("recording_rwrist/data/motion.vrs"),
            right_closed_loop=required(
                "recording_rwrist/mps/slam/closed_loop_trajectory.csv"
            ),
            right_open_loop=optional(
                "recording_rwrist/mps/slam/open_loop_trajectory.csv"
            ),
            xsens_npz=required("body/xdata.npz", "xdata.npz"),
            smpl_npz=required("body/xdata_smpl_neutral.npz", "xdata_smpl_neutral.npz"),
            mhr_glb=required("body/xdata_mhr.glb", "xdata_mhr.glb"),
            objects_root=objects_root,
        )


@dataclass(frozen=True, slots=True)
class BuildOptions:
    quality_gates: R5QualityGates = R5QualityGates()
    observation_bucket_ns: int = POINT_OBSERVATION_BUCKET_NS
    point_max_inverse_distance_std: float = DEFAULT_POINT_MAX_INVERSE_DISTANCE_STD
    point_max_distance_std_m: float = DEFAULT_POINT_MAX_DISTANCE_STD_M
    gaze_depth_cap_m: float = DEFAULT_GAZE_DEPTH_CAP_M
    index_exposure_metadata: bool = True
    build_gaze_scene_relations: bool = True
    copy_body_payloads: bool = True


@dataclass(frozen=True, slots=True)
class BodyTimeline:
    xsens_timecode_ns: np.ndarray
    smpl_timecode_ns: np.ndarray
    mhr_timecode_ns: np.ndarray


@dataclass(frozen=True, slots=True)
class TrajectoryTimeline:
    source_row_index: np.ndarray
    device_ns: np.ndarray
    graph_uid: np.ndarray


@dataclass(frozen=True, slots=True)
class PointData:
    uid: np.ndarray
    graph_uid: np.ndarray
    xyz_world: np.ndarray
    inv_dist_std: np.ndarray
    dist_std: np.ndarray
    default_valid: np.ndarray


@dataclass(frozen=True, slots=True)
class Box2DIndex:
    timestamps_ns: np.ndarray
    frames: Mapping[int, Sequence[Mapping[str, float | int]]]


@dataclass(slots=True)
class ObservationStats:
    rows: int = 0
    finite_uv_rows: int = 0
    source_regressions: int = 0
    previous_timestamp_ns: int | None = None
    previous_camera_ns: dict[str, int] = field(default_factory=dict)
    per_camera_regressions: Counter[str] = field(default_factory=Counter)

    def update(
        self, timestamp_ns: np.ndarray, camera: np.ndarray, finite_uv: np.ndarray
    ) -> None:
        if len(timestamp_ns) == 0:
            return
        if self.previous_timestamp_ns is not None:
            self.source_regressions += int(timestamp_ns[0] < self.previous_timestamp_ns)
        self.source_regressions += int(np.sum(np.diff(timestamp_ns) < 0))
        self.previous_timestamp_ns = int(timestamp_ns[-1])
        for serial in np.unique(camera):
            key = str(serial)
            values = timestamp_ns[camera == serial]
            previous = self.previous_camera_ns.get(key)
            if previous is not None:
                self.per_camera_regressions[key] += int(values[0] < previous)
            self.per_camera_regressions[key] += int(np.sum(np.diff(values) < 0))
            self.previous_camera_ns[key] = int(values[-1])
        self.rows += len(timestamp_ns)
        self.finite_uv_rows += int(np.sum(finite_uv))


def build_r5_sequence(
    *,
    sequence_id: str,
    input_root: Path,
    output_root: Path,
    source_catalog: Mapping[str, object] | None = None,
    split: str | None = None,
    options: BuildOptions | None = None,
) -> dict[str, Any]:
    """Materialize one immutable sequence and return its success manifest."""
    options = options or BuildOptions()
    if output_root.exists():
        raise FileExistsError(f"R5 output already exists: {output_root}")
    paths = SequencePaths.discover(input_root)
    output_root.mkdir(parents=True)
    metadata = _read_json(paths.metadata)
    logger.info("R5 %s: indexing body", sequence_id)
    body, body_report = _build_body(paths, output_root, options)
    logger.info("R5 %s: indexing trajectories", sequence_id)
    trajectories, trajectory_reports = _build_trajectories(paths, output_root)
    logger.info("R5 %s: indexing native VRS streams", sequence_id)
    vrs_report, rgb = _build_vrs_indices(paths, output_root, options)
    static_calibration_report = _build_static_calibration(paths, output_root)
    logger.info("R5 %s: indexing gaze", sequence_id)
    gaze_times, gaze_reports = _build_gaze_tables(paths, output_root)
    logger.info("R5 %s: partitioning online calibration", sequence_id)
    calibration_times, calibration_report = _build_online_calibration(
        paths.head_online_calibration, output_root / "calibration"
    )
    logger.info("R5 %s: indexing scene points", sequence_id)
    points, point_report = _build_points(
        paths.semidense_points,
        output_root,
        max_inverse_distance_std=options.point_max_inverse_distance_std,
        max_distance_std_m=options.point_max_distance_std_m,
    )
    logger.info("R5 %s: partitioning point observations", sequence_id)
    observation_report = build_observation_partitions(
        paths.semidense_observations,
        output_root,
        bucket_ns=options.observation_bucket_ns,
    )
    logger.info("R5 %s: indexing annotations and objects", sequence_id)
    annotation_report = _build_annotations(paths, output_root)
    logger.info("R5 %s: building native RGB alignment table", sequence_id)
    alignment_report = _build_rgb_alignment(
        paths,
        output_root,
        rgb,
        gaze_times,
        body,
        trajectories,
        calibration_times,
        options.quality_gates,
    )
    gaze_scene_report: dict[str, Any] = {"status": "disabled"}
    if options.build_gaze_scene_relations:
        logger.info("R5 %s: building soft gaze-scene relations", sequence_id)
        gaze_scene_report = _build_gaze_scene_relations(
            paths, output_root, points, options
        )
    source_payload: dict[str, object] = {"sequence_id": sequence_id}
    if source_catalog is not None:
        source_payload["public_release"] = dict(source_catalog)
    write_json(output_root / "source_catalog.json", source_payload)
    write_json(
        output_root / "schema.json",
        {
            "schema_version": R5_SCHEMA_VERSION,
            "builder_version": R5_BUILDER_VERSION,
            "sequence_id": sequence_id,
            "split": split,
            "coordinate_contract": {
                "aria": "MPS graph_uid world; meters; transforms are T_world_source",
                "gaze_native": "CPF yaw/pitch in device time",
                "body_native": "XSens world in master timecode",
                "smpl": "released NymeriaPlus Aria world in master timecode",
            },
            "quality_gates": options.quality_gates.as_dict(),
            "point_observation_bucket_ns": options.observation_bucket_ns,
            "default_point_candidate_filter": {
                "max_inverse_distance_std": options.point_max_inverse_distance_std,
                "max_distance_std_m": options.point_max_distance_std_m,
                "truth_status": "view parameter; not ground truth",
            },
        },
    )
    report = {
        "schema_version": R5_SCHEMA_VERSION,
        "builder_version": R5_BUILDER_VERSION,
        "sequence_id": sequence_id,
        "split": split,
        "metadata": metadata,
        "body": body_report,
        "trajectories": trajectory_reports,
        "vrs": vrs_report,
        "static_calibration": static_calibration_report,
        "gaze": gaze_reports,
        "calibration": calibration_report,
        "points": point_report,
        "observations": observation_report,
        "annotations": annotation_report,
        "rgb_alignment": alignment_report,
        "gaze_scene": gaze_scene_report,
    }
    write_json(output_root / "quality_report.json", report)
    verification = verify_sequence_structure(output_root)
    write_json(output_root / "verification_report.json", verification)
    artifacts = sorted(
        (
            artifact_record(path, output_root)
            for path in output_root.rglob("*")
            if path.is_file() and path.name != "_SUCCESS.json"
        ),
        key=lambda item: str(item["path"]),
    )
    success = {
        "schema_version": R5_SCHEMA_VERSION,
        "builder_version": R5_BUILDER_VERSION,
        "sequence_id": sequence_id,
        "split": split,
        "artifact_count": len(artifacts),
        "total_bytes": sum((int(item["size_bytes"]) for item in artifacts)),
        "artifacts": artifacts,
    }
    write_json(output_root / "_SUCCESS.json", success)
    return success


def _first_existing(root: Path, candidates: Sequence[str]) -> Path | None:
    for candidate in candidates:
        path = root / candidate
        if path.is_file() or path.is_dir():
            return path
    return None


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected JSON object in {path}")
    return value


def _copy_payload(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def _build_body(
    paths: SequencePaths, output_root: Path, options: BuildOptions
) -> tuple[BodyTimeline, dict[str, Any]]:
    body_root = output_root / "body"
    body_root.mkdir(parents=True, exist_ok=True)
    with np.load(paths.xsens_npz, allow_pickle=False) as arrays:
        raw_us = np.asarray(arrays["timestamps_us"], dtype=np.int64)
        repaired = repair_xsens_timestamps(raw_us)
        quaternions = np.asarray(arrays["segment_qWXYZ"]).reshape(
            -1, len(XSENS_PART_NAMES), 4
        )
        quaternion_valid, quaternion_norm = quaternion_validity_wxyz(quaternions)
        frame_index = np.asarray(arrays["frame_index"], dtype=np.int64)
        finite_translation = (
            np.isfinite(np.asarray(arrays["segment_tXYZ"]))
            .reshape(len(raw_us), -1)
            .all(axis=1)
        )
    irregular_after = np.concatenate(
        [repaired.irregular_interval_after_row, np.zeros(1, dtype=bool)]
    )
    xsens_order = stable_timestamp_order(repaired.repaired_us)
    xsens_sorted_us = repaired.repaired_us[xsens_order]
    write_parquet(
        body_root / "xsens_frame_index.parquet",
        {
            "source_row_index": xsens_order,
            "frame_index": frame_index[xsens_order],
            "raw_timecode_us": repaired.raw_us[xsens_order],
            "raw_timecode_ns": repaired.raw_us[xsens_order] * 1000,
            "repaired_timecode_us": xsens_sorted_us,
            "repaired_timecode_ns": xsens_sorted_us * 1000,
            "irregular_interval_after_source_row": irregular_after[xsens_order],
            "duplicate_repaired_timestamp": np.concatenate(
                [np.zeros(1, dtype=bool), np.diff(xsens_sorted_us) == 0]
            ),
            "invalid_quaternion_count": np.sum(~quaternion_valid, axis=1).astype(
                np.int16
            )[xsens_order],
            "minimum_quaternion_norm": np.min(quaternion_norm, axis=1).astype(
                np.float32
            )[xsens_order],
            "finite_translation": finite_translation[xsens_order],
        },
        metadata={"time_domain": "master_timecode"},
    )
    with np.load(paths.smpl_npz, allow_pickle=False) as arrays:
        smpl_timestamps_us = np.asarray(arrays["timestamps"], dtype=np.int64)
        smpl_fields = {
            key: {
                "shape": list(np.asarray(arrays[key]).shape),
                "dtype": str(np.asarray(arrays[key]).dtype),
                "finite": bool(np.isfinite(np.asarray(arrays[key])).all()),
            }
            for key in arrays.files
            if key != "timestamps"
        }
    smpl_order = np.argsort(smpl_timestamps_us, kind="stable")
    smpl_sorted_us = smpl_timestamps_us[smpl_order]
    write_parquet(
        body_root / "smpl_frame_index.parquet",
        {
            "source_row_index": smpl_order.astype(np.int64),
            "timecode_us": smpl_sorted_us,
            "timecode_ns": smpl_sorted_us * 1000,
            "duplicate_timestamp": np.concatenate(
                [np.zeros(1, dtype=bool), np.diff(smpl_sorted_us) == 0]
            ),
        },
        metadata={"time_domain": "master_timecode"},
    )
    _, mhr_motion, _, mhr_fps = Character.load_gltf_with_motion_model_parameter_scales(
        str(paths.mhr_glb)
    )
    mhr_motion = np.asarray(mhr_motion, dtype=np.float32)
    if mhr_motion.ndim != 2 or mhr_motion.shape[1] != _MHR_MODEL_DIMS:
        raise ValueError(
            f"MHR motion must be [N,{_MHR_MODEL_DIMS}], got {mhr_motion.shape}"
        )
    mhr_timestamps_us = np.asarray(
        Character.load_motion_timestamps(str(paths.mhr_glb)), dtype=np.int64
    )
    if len(mhr_timestamps_us) != len(mhr_motion):
        raise ValueError("MHR timestamp and model-parameter counts differ")
    if not np.isfinite(mhr_motion).all():
        raise ValueError("MHR model parameters contain non-finite values")
    np.save(body_root / "mhr_model_params_204d.npy", mhr_motion, allow_pickle=False)
    write_parquet(
        body_root / "mhr_frame_index.parquet",
        {
            "source_row_index": np.arange(len(mhr_timestamps_us), dtype=np.int64),
            "timecode_us": mhr_timestamps_us,
            "timecode_ns": mhr_timestamps_us * 1000,
        },
        metadata={"time_domain": "master_timecode"},
    )
    if options.copy_body_payloads:
        _copy_payload(paths.xsens_npz, body_root / "xdata.npz")
        _copy_payload(paths.smpl_npz, body_root / "xdata_smpl_neutral.npz")
        _copy_payload(paths.mhr_glb, body_root / "xdata_mhr.glb")
    return (
        BodyTimeline(
            xsens_timecode_ns=xsens_sorted_us * 1000,
            smpl_timecode_ns=smpl_sorted_us * 1000,
            mhr_timecode_ns=mhr_timestamps_us * 1000,
        ),
        {
            "xsens_frames": len(raw_us),
            "xsens_timestamp_repair_applied": repaired.repair_applied,
            "xsens_proposed_final_drift_us": repaired.proposed_final_drift_us,
            "xsens_irregular_intervals": int(
                np.sum(repaired.irregular_interval_after_row)
            ),
            "xsens_invalid_quaternions": int(np.sum(~quaternion_valid)),
            "smpl_frames": len(smpl_timestamps_us),
            "smpl_fields": smpl_fields,
            "mhr_frames": len(mhr_timestamps_us),
            "mhr_fps": float(mhr_fps),
            "mhr_dims": int(mhr_motion.shape[1]),
            "identity_and_expression_status": "not present in release; no zero placeholders were exported",
        },
    )


def _read_csv_table(path: Path) -> pa.Table:
    return pacsv.read_csv(
        path,
        read_options=pacsv.ReadOptions(block_size=64 * 1024 * 1024),
        parse_options=pacsv.ParseOptions(delimiter=",", ignore_empty_lines=True),
        convert_options=pacsv.ConvertOptions(strings_can_be_null=True),
    )


def trajectory_graph_uids(
    table: pa.Table, *, required: bool
) -> tuple[np.ndarray, bool]:
    if "graph_uid" in table.column_names:
        return (np.asarray(table["graph_uid"].to_pylist(), dtype=object), True)
    if required:
        raise ValueError("closed-loop trajectory is missing graph_uid")
    return (np.full(len(table), "", dtype=object), False)


def trajectory_pose_columns(
    table: pa.Table, *, require_world: bool
) -> tuple[tuple[str, ...], str]:
    columns = set(table.column_names)
    if set(_WORLD_POSE_COLUMNS) <= columns:
        return (_WORLD_POSE_COLUMNS, "MPS graph_uid world")
    if not require_world and set(_ODOMETRY_POSE_COLUMNS) <= columns:
        return (_ODOMETRY_POSE_COLUMNS, "MPS session_uid odometry")
    expected = "world" if require_world else "world or odometry"
    raise ValueError(f"trajectory is missing a complete {expected} pose")


def _trajectory_table(
    path: Path, *, require_graph_uid: bool
) -> tuple[pa.Table, TrajectoryTimeline, dict[str, Any]]:
    table = _read_csv_table(path)
    timestamps_us = np.asarray(table["tracking_timestamp_us"], dtype=np.int64)
    source_row = np.arange(len(table), dtype=np.int64)
    order = np.lexsort((source_row, timestamps_us))
    sorted_table = table.take(pa.array(order))
    sorted_us = timestamps_us[order]
    graph_uid, graph_uid_available = trajectory_graph_uids(
        sorted_table, required=require_graph_uid
    )
    pose_columns, coordinate_frame = trajectory_pose_columns(
        sorted_table, require_world=require_graph_uid
    )
    regressions = int(np.sum(np.diff(timestamps_us) < 0))
    duplicate = np.concatenate([np.zeros(1, dtype=bool), np.diff(sorted_us) == 0])
    sorted_table = sorted_table.append_column(
        "source_row_index", pa.array(source_row[order])
    )
    sorted_table = sorted_table.append_column(
        "timestamp_device_ns", pa.array(sorted_us * 1000)
    )
    sorted_table = sorted_table.append_column(
        "duplicate_timestamp", pa.array(duplicate)
    )
    finite_pose = np.ones(len(sorted_table), dtype=bool)
    for column in pose_columns:
        finite_pose &= np.isfinite(np.asarray(sorted_table[column], dtype=np.float64))
    sorted_table = sorted_table.append_column("finite_pose", pa.array(finite_pose))
    timeline = TrajectoryTimeline(
        source_row_index=source_row[order],
        device_ns=sorted_us * 1000,
        graph_uid=graph_uid,
    )
    return (
        sorted_table,
        timeline,
        {
            "rows": len(table),
            "source_timestamp_regressions": regressions,
            "duplicate_timestamps": int(np.sum(duplicate)),
            "finite_pose_fraction": float(np.mean(finite_pose)),
            "graph_uid_available": graph_uid_available,
            "graph_uids": sorted({str(value) for value in graph_uid}),
            "coordinate_frame": coordinate_frame,
        },
    )


def _build_trajectories(
    paths: SequencePaths, output_root: Path
) -> tuple[dict[str, TrajectoryTimeline], dict[str, Any]]:
    specifications = {
        "head_closed": (paths.head_closed_loop, True),
        "head_open": (paths.head_open_loop, False),
        "left_wrist_closed": (paths.left_closed_loop, True),
        "left_wrist_open": (paths.left_open_loop, False),
        "right_wrist_closed": (paths.right_closed_loop, True),
        "right_wrist_open": (paths.right_open_loop, False),
    }
    timelines: dict[str, TrajectoryTimeline] = {}
    reports: dict[str, Any] = {}
    for name, (path, require_graph_uid) in specifications.items():
        if path is None:
            reports[name] = {"present": False}
            continue
        table, timeline, report = _trajectory_table(
            path, require_graph_uid=require_graph_uid
        )
        write_table(
            output_root / "trajectories" / f"{name}.parquet",
            table,
            metadata={
                "time_domain": "device_time",
                "coordinate_frame": str(report["coordinate_frame"]),
            },
        )
        timelines[name] = timeline
        reports[name] = {"present": True, **report}
    return (timelines, reports)


def _safe_name(value: str) -> str:
    normalized = re.sub("[^A-Za-z0-9_.-]+", "_", value).strip("_")
    return normalized or "unnamed"


def _vrs_timestamps(
    provider: Any, stream_id: Any, domain: TimeDomain
) -> np.ndarray | None:
    try:
        values = np.asarray(
            provider.get_timestamps_ns(stream_id, domain), dtype=np.int64
        )
    except (RuntimeError, ValueError):
        return None
    return values if len(values) else None


def _index_vrs_file(
    path: Path, output_dir: Path, recording: str, container: str
) -> list[dict[str, Any]]:
    provider = data_provider.create_vrs_data_provider(str(path))
    records: list[dict[str, Any]] = []
    for stream_id in sorted(provider.get_all_streams(), key=str):
        label = provider.get_label_from_stream_id(stream_id) or str(stream_id)
        device = _vrs_timestamps(provider, stream_id, TimeDomain.DEVICE_TIME)
        timecode = _vrs_timestamps(provider, stream_id, TimeDomain.TIME_CODE)
        if device is None and timecode is None:
            continue
        count = len(device) if device is not None else len(timecode)
        if device is None or len(device) != count:
            device_values = np.full(count, _MISSING_I64, dtype=np.int64)
            device_valid = np.zeros(count, dtype=bool)
        else:
            device_values = device
            device_valid = np.ones(count, dtype=bool)
        if timecode is None or len(timecode) != count:
            timecode_values = np.full(count, _MISSING_I64, dtype=np.int64)
            timecode_valid = np.zeros(count, dtype=bool)
        else:
            timecode_values = timecode
            timecode_valid = np.ones(count, dtype=bool)
        relative = (
            Path("vrs_streams")
            / recording
            / container
            / f"{_safe_name(str(stream_id))}_{_safe_name(label)}.parquet"
        )
        write_parquet(
            output_dir / relative,
            {
                "sample_index": np.arange(count, dtype=np.int64),
                "device_time_ns": device_values,
                "device_time_valid": device_valid,
                "timecode_ns": timecode_values,
                "timecode_valid": timecode_valid,
            },
            metadata={
                "source_container": str(path.name),
                "stream_id": str(stream_id),
                "stream_label": label,
            },
        )
        records.append(
            {
                "recording": recording,
                "container": container,
                "stream_id": str(stream_id),
                "label": label,
                "sample_count": count,
                "index_path": str(relative),
                "device_time_available": bool(np.any(device_valid)),
                "timecode_available": bool(np.any(timecode_valid)),
            }
        )
    return records


def optional_vrs_provider_unsupported(error: RuntimeError, *, required: bool) -> bool:
    return not required and "No stream activated" in str(error)


def _build_rgb_frames(
    path: Path, output_root: Path, *, with_exposure: bool
) -> dict[str, np.ndarray]:
    provider = data_provider.create_vrs_data_provider(str(path))
    stream_id = provider.get_stream_id_from_label("camera-rgb")
    device_ns = np.asarray(
        provider.get_timestamps_ns(stream_id, TimeDomain.DEVICE_TIME), dtype=np.int64
    )
    timecode_ns = np.asarray(
        provider.get_timestamps_ns(stream_id, TimeDomain.TIME_CODE), dtype=np.int64
    )
    if len(device_ns) == 0 or len(device_ns) != len(timecode_ns):
        raise ValueError("native RGB device/timecode timestamps are empty or unequal")
    capture_ns = device_ns.copy()
    frame_number = np.arange(len(device_ns), dtype=np.int64)
    exposure = np.full(len(device_ns), np.nan, dtype=np.float32)
    gain = np.full(len(device_ns), np.nan, dtype=np.float32)
    metadata_valid = np.zeros(len(device_ns), dtype=bool)
    if with_exposure:
        for index in range(len(device_ns)):
            _, record = provider.get_image_data_by_index(stream_id, index)
            capture_ns[index] = int(record.capture_timestamp_ns)
            frame_number[index] = int(record.frame_number)
            exposure[index] = float(record.exposure_duration)
            gain[index] = float(record.gain)
            metadata_valid[index] = bool(
                np.isfinite(exposure[index]) and np.isfinite(gain[index])
            )
            if index and index % 2000 == 0:
                logger.info("indexed %d/%d RGB metadata records", index, len(device_ns))
    write_parquet(
        output_root / "rgb_frames.parquet",
        {
            "source_decode_index": np.arange(len(device_ns), dtype=np.int64),
            "frame_number": frame_number,
            "device_time_ns": device_ns,
            "timecode_ns": timecode_ns,
            "capture_timestamp_device_ns": capture_ns,
            "exposure_duration_s": exposure,
            "gain": gain,
            "image_metadata_valid": metadata_valid,
        },
        metadata={
            "stream_id": str(stream_id),
            "stream_label": "camera-rgb",
            "source_container": path.name,
        },
    )
    return {
        "device_ns": device_ns,
        "timecode_ns": timecode_ns,
        "capture_ns": capture_ns,
    }


def _build_vrs_indices(
    paths: SequencePaths, output_root: Path, options: BuildOptions
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    rgb = _build_rgb_frames(
        paths.head_data_vrs, output_root, with_exposure=options.index_exposure_metadata
    )
    specifications: list[tuple[str, str, Path | None, bool]] = [
        ("head", "data", paths.head_data_vrs, True),
        ("head", "motion", paths.head_motion_vrs, True),
        ("head", "audio", paths.head_audio_vrs, False),
        ("head", "eye", paths.head_eye_vrs, False),
        ("left_wrist", "data", paths.left_data_vrs, False),
        ("left_wrist", "motion", paths.left_motion_vrs, True),
        ("right_wrist", "data", paths.right_data_vrs, False),
        ("right_wrist", "motion", paths.right_motion_vrs, True),
    ]
    records: list[dict[str, Any]] = []
    missing: list[str] = []
    unsupported: list[str] = []
    for recording, container, path, required in specifications:
        if path is None:
            missing.append(f"{recording}/{container}")
            continue
        logger.info("indexing VRS container %s/%s", recording, container)
        try:
            records.extend(_index_vrs_file(path, output_root, recording, container))
        except RuntimeError as error:
            if not optional_vrs_provider_unsupported(error, required=required):
                raise
            unsupported.append(f"{recording}/{container}")
    write_json(output_root / "vrs_stream_inventory.json", records)
    return (
        {
            "stream_count": len(records),
            "missing_optional_containers": missing,
            "unsupported_optional_containers": unsupported,
            "rgb_frames": len(rgb["device_ns"]),
            "rgb_timestamp_regressions": int(np.sum(np.diff(rgb["device_ns"]) <= 0)),
            "rgb_timecode_regressions": int(np.sum(np.diff(rgb["timecode_ns"]) <= 0)),
        },
        rgb,
    )


def _build_static_calibration(
    paths: SequencePaths, output_root: Path
) -> dict[str, Any]:
    provider = data_provider.create_vrs_data_provider(str(paths.head_data_vrs))
    calibration = provider.get_device_calibration()
    transform = calibration.get_transform_device_cpf().to_matrix()
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("invalid static T_device_CPF calibration")
    payload = {
        "source_container": paths.head_data_vrs.name,
        "transform_name": "T_device_CPF",
        "matrix_row_major": transform.tolist(),
        "coordinate_contract": "p_device = T_device_CPF * p_CPF",
    }
    write_json(output_root / "calibration" / "static_device_cpf.json", payload)
    return payload


def _gaze_csv_table(path: Path) -> tuple[pa.Table, np.ndarray, dict[str, Any]]:
    table = _read_csv_table(path)
    timestamps_us = np.asarray(table["tracking_timestamp_us"], dtype=np.int64)
    source_row = np.arange(len(table), dtype=np.int64)
    order = np.lexsort((source_row, timestamps_us))
    sorted_table = table.take(pa.array(order))
    sorted_us = timestamps_us[order]
    sorted_table = sorted_table.append_column(
        "source_row_index", pa.array(source_row[order])
    )
    sorted_table = sorted_table.append_column(
        "timestamp_device_ns", pa.array(sorted_us * 1000)
    )
    yaw_columns = [
        name
        for name in ("left_yaw_rads_cpf", "right_yaw_rads_cpf", "yaw_rads_cpf")
        if name in sorted_table.column_names
    ]
    pitch_columns = [
        name
        for name in ("pitch_rads_cpf", "pitch_low_rads_cpf", "pitch_high_rads_cpf")
        if name in sorted_table.column_names
    ]
    finite_direction = np.ones(len(sorted_table), dtype=bool)
    for name in yaw_columns + pitch_columns[:1]:
        finite_direction &= np.isfinite(
            np.asarray(sorted_table[name], dtype=np.float64)
        )
    depth_valid = np.ones(len(sorted_table), dtype=bool)
    if "depth_m" in sorted_table.column_names:
        depth = np.asarray(sorted_table["depth_m"], dtype=np.float64)
        depth_valid = np.isfinite(depth) & (depth > 0)
    sorted_table = sorted_table.append_column(
        "finite_direction", pa.array(finite_direction)
    )
    sorted_table = sorted_table.append_column("positive_depth", pa.array(depth_valid))
    report = {
        "rows": len(table),
        "source_timestamp_regressions": int(np.sum(np.diff(timestamps_us) < 0)),
        "duplicate_timestamps": int(np.sum(np.diff(sorted_us) == 0)),
        "finite_direction_fraction": float(np.mean(finite_direction)),
        "positive_depth_fraction": float(np.mean(depth_valid)),
    }
    return (sorted_table, sorted_us * 1000, report)


def _build_gaze_tables(
    paths: SequencePaths, output_root: Path
) -> tuple[np.ndarray, dict[str, Any]]:
    reports: dict[str, Any] = {}
    personalized, timestamps_ns, report = _gaze_csv_table(paths.personalized_gaze)
    write_table(
        output_root / "gaze" / "personalized.parquet",
        personalized,
        metadata={"time_domain": "head_device_time", "coordinate_frame": "CPF"},
    )
    reports["personalized"] = report
    if paths.general_gaze is not None:
        general, _, general_report = _gaze_csv_table(paths.general_gaze)
        write_table(
            output_root / "gaze" / "general.parquet",
            general,
            metadata={"time_domain": "head_device_time", "coordinate_frame": "CPF"},
        )
        reports["general"] = general_report
    else:
        reports["general"] = {"present": False}
    return (timestamps_ns, reports)


def _build_online_calibration(
    path: Path, output_root: Path, bucket_ns: int = POINT_OBSERVATION_BUCKET_NS
) -> tuple[np.ndarray, dict[str, Any]]:
    rows: list[tuple[int, int, str]] = []
    regressions = 0
    previous = -1
    with path.open("r", encoding="utf-8") as handle:
        for source_row, line in enumerate(handle):
            if not line.strip():
                continue
            value = json.loads(line)
            timestamp_ns = int(value["tracking_timestamp_us"]) * 1000
            regressions += int(previous > timestamp_ns)
            previous = timestamp_ns
            rows.append((timestamp_ns, source_row, line.rstrip("\n")))
    rows.sort(key=lambda item: (item[0], item[1]))
    buckets: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    for row in rows:
        buckets[row[0] // bucket_ns].append(row)
    index_timestamp: list[int] = []
    index_source: list[int] = []
    index_bucket: list[int] = []
    index_in_bucket: list[int] = []
    for bucket, values in sorted(buckets.items()):
        output = output_root / "online" / f"bucket_{bucket:012d}.jsonl.gz"
        output.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(output, "wt", encoding="utf-8", newline="\n") as handle:
            for local_index, (timestamp_ns, source_row, line) in enumerate(values):
                handle.write(line + "\n")
                index_timestamp.append(timestamp_ns)
                index_source.append(source_row)
                index_bucket.append(bucket)
                index_in_bucket.append(local_index)
    timestamps = np.asarray(index_timestamp, dtype=np.int64)
    write_parquet(
        output_root / "online_calibration_index.parquet",
        {
            "timestamp_device_ns": timestamps,
            "source_row_index": np.asarray(index_source, dtype=np.int64),
            "bucket": np.asarray(index_bucket, dtype=np.int64),
            "record_index_in_bucket": np.asarray(index_in_bucket, dtype=np.int32),
        },
        metadata={"time_domain": "head_device_time"},
    )
    return (
        timestamps,
        {
            "rows": len(rows),
            "source_timestamp_regressions": regressions,
            "bucket_count": len(buckets),
            "bucket_ns": bucket_ns,
        },
    )


def _build_points(
    path: Path,
    output_root: Path,
    *,
    max_inverse_distance_std: float,
    max_distance_std_m: float,
) -> tuple[PointData, dict[str, Any]]:
    table = _read_csv_table(path)
    uid = np.asarray(table["uid"], dtype=np.int64)
    graph_uid = np.asarray(table["graph_uid"].to_pylist(), dtype=object)
    xyz = np.column_stack(
        [
            np.asarray(table[name], dtype=np.float32)
            for name in ("px_world", "py_world", "pz_world")
        ]
    )
    inv_std = np.asarray(table["inv_dist_std"], dtype=np.float32)
    dist_std = np.asarray(table["dist_std"], dtype=np.float32)
    finite = np.isfinite(xyz).all(axis=1) & np.isfinite(inv_std) & np.isfinite(dist_std)
    default_valid = (
        finite
        & (inv_std <= max_inverse_distance_std)
        & (dist_std <= max_distance_std_m)
    )
    order = np.lexsort((np.arange(len(uid), dtype=np.int64), uid))
    write_parquet(
        output_root / "scene" / "semidense_points.parquet",
        {
            "source_row_index": np.arange(len(uid), dtype=np.int64)[order],
            "point_uid": uid[order],
            "graph_uid": graph_uid[order],
            "x_world_m": xyz[order, 0],
            "y_world_m": xyz[order, 1],
            "z_world_m": xyz[order, 2],
            "inverse_distance_std": inv_std[order],
            "distance_std_m": dist_std[order],
            "finite": finite[order],
            "default_candidate_valid": default_valid[order],
        },
        metadata={
            "coordinate_frame": "MPS graph_uid world",
            "truth_status": "offline SLAM estimate; not physical ground truth",
        },
    )
    data = PointData(
        uid=uid,
        graph_uid=graph_uid,
        xyz_world=xyz,
        inv_dist_std=inv_std,
        dist_std=dist_std,
        default_valid=default_valid,
    )
    return (
        data,
        {
            "rows": len(uid),
            "unique_point_uids": int(len(np.unique(uid))),
            "duplicate_point_uids": int(len(uid) - len(np.unique(uid))),
            "finite_fraction": float(np.mean(finite)),
            "default_candidate_fraction": float(np.mean(default_valid)),
            "graph_uids": sorted({str(value) for value in graph_uid}),
        },
    )


def _canonical_observation_batch(
    batch: pa.RecordBatch, source_start: int, bucket_ns: int
) -> tuple[pa.Table, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    table = pa.Table.from_batches([batch])
    timestamp_ns = (
        np.asarray(table["frame_tracking_timestamp_us"], dtype=np.int64) * 1000
    )
    camera = np.asarray(table["camera_serial"].to_pylist(), dtype=object)
    u = np.asarray(table["u"], dtype=np.float32)
    v = np.asarray(table["v"], dtype=np.float32)
    finite_uv = np.isfinite(u) & np.isfinite(v)
    source_row = np.arange(source_start, source_start + len(table), dtype=np.int64)
    canonical = pa.table(
        {
            "source_row_index": source_row,
            "point_uid": np.asarray(table["uid"], dtype=np.int64),
            "timestamp_device_ns": timestamp_ns,
            "camera_serial": camera,
            "u": u,
            "v": v,
            "finite_uv": finite_uv,
        }
    )
    return (canonical, timestamp_ns // bucket_ns, timestamp_ns, camera, finite_uv)


def _append_observation_batch(
    table: pa.Table,
    buckets: np.ndarray,
    temporary_root: Path,
    part_counts: dict[int, int],
) -> None:
    for bucket_id_value in np.unique(buckets):
        bucket_id = int(bucket_id_value)
        selected = np.flatnonzero(buckets == bucket_id)
        part = table.take(pa.array(selected))
        bucket_root = temporary_root / f"bucket_{bucket_id:012d}"
        bucket_root.mkdir(parents=True, exist_ok=True)
        part_index = part_counts.get(bucket_id, 0)
        pq.write_table(
            part,
            bucket_root / f"part_{part_index:06d}.parquet",
            compression=None,
            row_group_size=131072,
        )
        part_counts[bucket_id] = part_index + 1


def _finalize_observation_bucket(
    temporary_root: Path, output_root: Path, bucket_id: int, bucket_ns: int
) -> dict[str, Any]:
    name = f"bucket_{bucket_id:012d}.parquet"
    table = pq.read_table(temporary_root / f"bucket_{bucket_id:012d}")
    order = np.lexsort(
        (
            np.asarray(table["source_row_index"], dtype=np.int64),
            np.asarray(table["point_uid"], dtype=np.int64),
            np.asarray(table["camera_serial"].to_pylist(), dtype=object),
            np.asarray(table["timestamp_device_ns"], dtype=np.int64),
        )
    )
    relative = Path("scene") / "observations" / name
    write_table(
        output_root / relative,
        table.take(pa.array(order)),
        metadata={"time_domain": "head_device_time"},
    )
    return {
        "bucket": bucket_id,
        "start_device_ns": bucket_id * bucket_ns,
        "end_device_ns_exclusive": (bucket_id + 1) * bucket_ns,
        "rows": len(table),
        "path": str(relative),
    }


def build_observation_partitions(
    path: Path, output_root: Path, *, bucket_ns: int
) -> dict[str, Any]:
    reader = pacsv.open_csv(
        path,
        read_options=pacsv.ReadOptions(block_size=64 * 1024 * 1024),
        parse_options=pacsv.ParseOptions(delimiter=",", ignore_empty_lines=True),
        convert_options=pacsv.ConvertOptions(strings_can_be_null=True),
    )
    temporary_root = output_root / "_observations_unsorted"
    part_counts: dict[int, int] = {}
    stats = ObservationStats()
    for batch in reader:
        canonical, buckets, timestamps, cameras, finite = _canonical_observation_batch(
            batch, stats.rows, bucket_ns
        )
        stats.update(timestamps, cameras, finite)
        _append_observation_batch(canonical, buckets, temporary_root, part_counts)
        if stats.rows % 10000000 < len(batch):
            logger.info("partitioned %d observation rows", stats.rows)
    manifest = [
        _finalize_observation_bucket(temporary_root, output_root, bucket_id, bucket_ns)
        for bucket_id in sorted(part_counts)
    ]
    shutil.rmtree(temporary_root)
    write_json(output_root / "scene" / "observations_manifest.json", manifest)
    return {
        "rows": stats.rows,
        "bucket_count": len(manifest),
        "bucket_ns": bucket_ns,
        "source_timestamp_regressions": stats.source_regressions,
        "per_camera_timestamp_regressions": dict(stats.per_camera_regressions),
        "finite_uv_fraction": stats.finite_uv_rows / stats.rows,
    }


def _write_small_csv(path: Path, output: Path) -> dict[str, Any]:
    table = _read_csv_table(path)
    table = table.append_column(
        "source_row_index", pa.array(np.arange(len(table), dtype=np.int64))
    )
    write_table(output, table)
    return {"rows": len(table), "columns": table.column_names}


def _build_annotations(paths: SequencePaths, output_root: Path) -> dict[str, Any]:
    report: dict[str, Any] = {"objects": {}}
    if paths.objects_root is not None:
        instances = paths.objects_root / "instances.json"
        if instances.is_file():
            (output_root / "objects").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(instances, output_root / "objects" / "instances.json")
            report["objects"][instances.name] = {
                "instances": len(_read_json(instances))
            }
        object_csvs = [
            path
            for path in paths.objects_root.glob("*.csv")
            if path.name in {"3dbb.csv", "scene_objects.csv"}
            or path.name.startswith("2dbb_")
        ]
        for path in sorted(object_csvs):
            destination = output_root / "objects" / f"{path.stem}.parquet"
            report["objects"][path.name] = _write_small_csv(path, destination)
    return report


def _append_alignment(
    columns: dict[str, Any],
    prefix: str,
    query_ns: np.ndarray,
    source_ns: np.ndarray,
    max_age_ns: int,
) -> dict[str, Any]:
    unique, unique_source_indices, duplicate = stable_sort_unique_timestamps(source_ns)
    brackets = nearest_brackets(query_ns, unique)
    columns[f"{prefix}_left_source_index"] = unique_source_indices[brackets.left_index]
    columns[f"{prefix}_right_source_index"] = unique_source_indices[
        brackets.right_index
    ]
    columns[f"{prefix}_nearest_source_index"] = unique_source_indices[
        brackets.nearest_index
    ]
    columns[f"{prefix}_left_delta_ns"] = brackets.left_delta_ns
    columns[f"{prefix}_right_delta_ns"] = brackets.right_delta_ns
    columns[f"{prefix}_nearest_delta_ns"] = brackets.nearest_delta_ns
    columns[f"{prefix}_inside_coverage"] = brackets.inside_coverage
    valid = brackets.inside_coverage & (np.abs(brackets.nearest_delta_ns) <= max_age_ns)
    columns[f"{prefix}_valid"] = valid
    return {
        "source_rows": len(source_ns),
        "unique_timestamps": len(unique),
        "duplicate_rows": int(np.sum(duplicate)),
        "valid_frame_fraction": float(np.mean(valid)),
        "nearest_age_ms": _numeric_summary(
            np.abs(brackets.nearest_delta_ns).astype(np.float64) / 1000000.0
        ),
        "nearest_age_ms_inside_coverage": _numeric_summary(
            np.abs(brackets.nearest_delta_ns[brackets.inside_coverage]).astype(
                np.float64
            )
            / 1000000.0
        ),
    }


def _convert_timecode_to_device(provider: Any, timecode_ns: np.ndarray) -> np.ndarray:
    return np.asarray(
        [
            provider.convert_from_timecode_to_device_time_ns(int(timestamp))
            for timestamp in timecode_ns
        ],
        dtype=np.int64,
    )


def _build_rgb_alignment(
    paths: SequencePaths,
    output_root: Path,
    rgb: dict[str, np.ndarray],
    gaze_ns: np.ndarray,
    body: BodyTimeline,
    trajectories: Mapping[str, TrajectoryTimeline],
    calibration_ns: np.ndarray,
    gates: R5QualityGates,
) -> dict[str, Any]:
    columns: dict[str, Any] = {
        "rgb_source_decode_index": np.arange(len(rgb["device_ns"]), dtype=np.int64),
        "rgb_device_time_ns": rgb["device_ns"],
        "rgb_timecode_ns": rgb["timecode_ns"],
    }
    report: dict[str, Any] = {}
    report["personalized_gaze"] = _append_alignment(
        columns, "gaze", rgb["device_ns"], gaze_ns, gates.gaze_max_age_ns
    )
    report["xsens"] = _append_alignment(
        columns,
        "xsens",
        rgb["timecode_ns"],
        body.xsens_timecode_ns,
        gates.body_max_age_ns,
    )
    report["smpl"] = _append_alignment(
        columns,
        "smpl",
        rgb["timecode_ns"],
        body.smpl_timecode_ns,
        gates.body_max_age_ns,
    )
    report["mhr"] = _append_alignment(
        columns, "mhr", rgb["timecode_ns"], body.mhr_timecode_ns, gates.body_max_age_ns
    )
    report["head_closed"] = _append_alignment(
        columns,
        "head",
        rgb["device_ns"],
        trajectories["head_closed"].device_ns,
        gates.trajectory_max_age_ns,
    )
    report["online_calibration"] = _append_alignment(
        columns,
        "calibration",
        rgb["device_ns"],
        calibration_ns,
        gates.calibration_max_age_ns,
    )
    for tag, motion_path, timeline_name in (
        ("left_wrist", paths.left_motion_vrs, "left_wrist_closed"),
        ("right_wrist", paths.right_motion_vrs, "right_wrist_closed"),
    ):
        provider = data_provider.create_vrs_data_provider(str(motion_path))
        query_device_ns = _convert_timecode_to_device(provider, rgb["timecode_ns"])
        columns[f"{tag}_query_device_time_ns"] = query_device_ns
        report[timeline_name] = _append_alignment(
            columns,
            tag,
            query_device_ns,
            trajectories[timeline_name].device_ns,
            gates.trajectory_max_age_ns,
        )
    valid_columns = [
        np.asarray(value, dtype=bool)
        for name, value in columns.items()
        if name.endswith("_valid")
    ]
    all_required = np.logical_and.reduce(valid_columns)
    columns["all_required_time_matches_valid"] = all_required
    write_parquet(
        output_root / "aligned" / "rgb_native_alignment.parquet",
        columns,
        metadata={
            "contract": "indices and signed residuals only; no silent imputation"
        },
    )
    head_motion = data_provider.create_vrs_data_provider(str(paths.head_motion_vrs))
    converted = np.asarray(
        [
            head_motion.convert_from_device_time_to_timecode_ns(int(timestamp))
            for timestamp in rgb["device_ns"]
        ],
        dtype=np.int64,
    )
    report["head_time_bridge"] = {
        "data_vrs_vs_motion_vrs_timecode_difference_ms": _numeric_summary(
            np.abs(converted - rgb["timecode_ns"]).astype(np.float64) / 1000000.0
        )
    }
    report["rgb_frames"] = len(rgb["device_ns"])
    report["all_required_time_matches_valid_fraction"] = float(np.mean(all_required))
    return report


def _make_mps_provider(paths: SequencePaths) -> Any:
    data_paths = mps.MpsDataPaths()
    data_paths.slam.closed_loop_trajectory = str(paths.head_closed_loop)
    data_paths.slam.online_calibrations = str(paths.head_online_calibration)
    data_paths.eyegaze.personalized_eyegaze = str(paths.personalized_gaze)
    return mps.MpsDataProvider(data_paths)


def _duration_ns(value: Any) -> int:
    if hasattr(value, "total_seconds"):
        return round(value.total_seconds() * 1000000000.0)
    return int(value)


def _gaze_ray_cpf(gaze: Any) -> tuple[np.ndarray, np.ndarray, bool]:
    if gaze.spatial_gaze_point_valid and gaze.combined_gaze_valid:
        origin = np.asarray(gaze.combined_gaze_origin_in_cpf, dtype=np.float64)
        point = np.asarray(gaze.spatial_gaze_point_in_cpf, dtype=np.float64)
        direction = point - origin
        norm = np.linalg.norm(direction)
        if np.isfinite(norm) and norm > 0:
            return (origin, direction / norm, True)
    direction = np.asarray(
        mps.get_unit_vector_from_yaw_pitch(gaze.yaw, gaze.pitch), dtype=np.float64
    )
    valid = bool(np.isfinite(direction).all() and np.linalg.norm(direction) > 0)
    if valid:
        direction /= np.linalg.norm(direction)
    return (np.zeros(3, dtype=np.float64), direction, valid)


def _load_static_objects(root: Path | None) -> list[dict[str, Any]]:
    if root is None:
        return []
    scene_path = root / "scene_objects.csv"
    bounds_path = root / "3dbb.csv"
    if not scene_path.is_file() or not bounds_path.is_file():
        return []
    bounds: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    with bounds_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, skipinitialspace=True):
            uid = int(row["object_uid"])
            bounds[uid] = (
                np.asarray(
                    [
                        float(row["p_local_obj_xmin[m]"]),
                        float(row["p_local_obj_ymin[m]"]),
                        float(row["p_local_obj_zmin[m]"]),
                    ],
                    dtype=np.float64,
                ),
                np.asarray(
                    [
                        float(row["p_local_obj_xmax[m]"]),
                        float(row["p_local_obj_ymax[m]"]),
                        float(row["p_local_obj_zmax[m]"]),
                    ],
                    dtype=np.float64,
                ),
            )
    instances: dict[str, Any] = {}
    instances_path = root / "instances.json"
    if instances_path.is_file():
        instances = _read_json(instances_path)
    objects: list[dict[str, Any]] = []
    with scene_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, skipinitialspace=True):
            uid = int(row["object_uid"])
            if uid not in bounds:
                continue
            quaternion = np.asarray(
                [
                    float(row["q_wo_w"]),
                    float(row["q_wo_x"]),
                    float(row["q_wo_y"]),
                    float(row["q_wo_z"]),
                ],
                dtype=np.float64,
            )
            rotation = _quaternion_wxyz_to_matrix(quaternion)
            transform = np.eye(4, dtype=np.float64)
            transform[:3, :3] = rotation
            transform[:3, 3] = [
                float(row["t_wo_x[m]"]),
                float(row["t_wo_y[m]"]),
                float(row["t_wo_z[m]"]),
            ]
            instance = instances.get(str(uid), {})
            objects.append(
                {
                    "uid": uid,
                    "category": str(instance.get("category", "")),
                    "transform_world_object": transform,
                    "transform_object_world": np.linalg.inv(transform),
                    "bounds_min": bounds[uid][0],
                    "bounds_max": bounds[uid][1],
                }
            )
    return objects


def _quaternion_wxyz_to_matrix(value: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(value, dtype=np.float64)
    quaternion /= np.linalg.norm(quaternion)
    w, x, y, z = quaternion
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _ray_box_hit(
    origin_world: np.ndarray,
    direction_world: np.ndarray,
    object_value: Mapping[str, Any],
) -> float | None:
    inverse = np.asarray(object_value["transform_object_world"], dtype=np.float64)
    origin = (inverse @ np.concatenate([origin_world, np.ones(1)]))[:3]
    direction = inverse[:3, :3] @ direction_world
    lower = np.asarray(object_value["bounds_min"], dtype=np.float64)
    upper = np.asarray(object_value["bounds_max"], dtype=np.float64)
    parallel = np.abs(direction) < 1e-12
    if np.any(parallel & ((origin < lower) | (origin > upper))):
        return None
    first = np.full(3, -np.inf, dtype=np.float64)
    second = np.full(3, np.inf, dtype=np.float64)
    active = ~parallel
    first[active] = (lower[active] - origin[active]) / direction[active]
    second[active] = (upper[active] - origin[active]) / direction[active]
    t_min = float(np.max(np.minimum(first, second)))
    t_max = float(np.min(np.maximum(first, second)))
    if t_max < max(t_min, 0.0):
        return None
    return max(t_min, 0.0)


def _ray_point_support(
    tree: cKDTree, origin: np.ndarray, direction: np.ndarray, max_depth_m: float
) -> tuple[int, float, float]:
    depths = np.linspace(0.2, max_depth_m, 77, dtype=np.float64)
    samples = origin[None] + depths[:, None] * direction[None]
    distances, indices = tree.query(samples, k=1, workers=1)
    best = int(np.argmin(distances))
    return (int(indices[best]), float(distances[best]), float(depths[best]))


def _point_trees_by_graph(points: PointData) -> dict[str, tuple[cKDTree, np.ndarray]]:
    result: dict[str, tuple[cKDTree, np.ndarray]] = {}
    for graph_uid in sorted({str(value) for value in points.graph_uid}):
        indices = np.flatnonzero(
            points.default_valid
            & np.asarray(
                [str(value) == graph_uid for value in points.graph_uid], dtype=bool
            )
        )
        if len(indices):
            result[graph_uid] = (
                cKDTree(points.xyz_world[indices].astype(np.float64)),
                indices,
            )
    return result


def _world_gaze_ray(
    provider: Any, transform_device_cpf: np.ndarray, gaze: Any, timestamp_ns: int
) -> tuple[str, np.ndarray, np.ndarray] | None:
    pose = provider.get_interpolated_closed_loop_pose(timestamp_ns)
    origin_cpf, direction_cpf, direction_valid = _gaze_ray_cpf(gaze)
    if pose is None or not direction_valid:
        return None
    transform_world_cpf = pose.transform_world_device.to_matrix() @ transform_device_cpf
    origin_world = (
        transform_world_cpf @ np.concatenate([origin_cpf, np.ones(1, dtype=np.float64)])
    )[:3]
    direction_world = transform_world_cpf[:3, :3] @ direction_cpf
    norm = np.linalg.norm(direction_world)
    if not np.isfinite(norm) or norm <= 0:
        return None
    return (str(pose.graph_uid), origin_world, direction_world / norm)


def _point_candidate(
    points: PointData,
    trees: Mapping[str, tuple[cKDTree, np.ndarray]],
    graph_uid: str,
    origin_world: np.ndarray,
    direction_world: np.ndarray,
    depth: float,
    depth_positive: bool,
    depth_capped: bool,
    max_depth_m: float,
) -> dict[str, Any]:
    missing: dict[str, Any] = {
        "gaze_point_neighbor_uids": [-1, -1, -1],
        "gaze_point_neighbor_distances_m": [math.nan, math.nan, math.nan],
        "ray_nearest_point_uid": -1,
        "ray_nearest_point_distance_m": math.nan,
        "ray_nearest_point_depth_m": math.nan,
    }
    tree_value = trees.get(graph_uid)
    if tree_value is None:
        return missing
    tree, point_indices = tree_value
    ray_local_index, ray_distance, ray_depth = _ray_point_support(
        tree, origin_world, direction_world, max_depth_m
    )
    result = {
        **missing,
        "ray_nearest_point_uid": int(points.uid[int(point_indices[ray_local_index])]),
        "ray_nearest_point_distance_m": ray_distance,
        "ray_nearest_point_depth_m": ray_depth,
    }
    if depth_positive and (not depth_capped):
        estimated_point = origin_world + depth * direction_world
        neighbor_count = min(3, len(point_indices))
        distances, local_indices = tree.query(
            estimated_point, k=neighbor_count, workers=1
        )
        distance_values = np.atleast_1d(distances)
        local_values = np.atleast_1d(local_indices)
        uids = [
            int(points.uid[int(point_indices[int(index)])]) for index in local_values
        ]
        result["gaze_point_neighbor_uids"] = uids + [-1] * (3 - neighbor_count)
        result["gaze_point_neighbor_distances_m"] = [
            float(value) for value in distance_values
        ] + [math.nan] * (3 - neighbor_count)
    return result


def _object_candidate(
    objects: Sequence[Mapping[str, Any]],
    origin_world: np.ndarray,
    direction_world: np.ndarray,
) -> tuple[int, str, float]:
    hits = [
        (distance, value)
        for value in objects
        if (distance := _ray_box_hit(origin_world, direction_world, value)) is not None
    ]
    if not hits:
        return (-1, "", math.nan)
    distance, value = min(hits, key=lambda item: item[0])
    return (int(value["uid"]), str(value["category"]), float(distance))


def _load_rgb_boxes(root: Path | None) -> Box2DIndex | None:
    if root is None:
        return None
    path = root / "2dbb_recording_head.csv"
    if not path.is_file():
        return None
    frames: dict[int, list[dict[str, float | int]]] = defaultdict(list)
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, skipinitialspace=True):
            if row["stream_id"].strip() != "214-1":
                continue
            timestamp_ns = int(row["timestamp[ns]"])
            frames[timestamp_ns].append(
                {
                    "uid": int(row["object_uid"]),
                    "xmin": float(row["x_min[pixel]"]),
                    "xmax": float(row["x_max[pixel]"]),
                    "ymin": float(row["y_min[pixel]"]),
                    "ymax": float(row["y_max[pixel]"]),
                    "visibility": float(row["visibility_ratio[%]"]),
                }
            )
    if not frames:
        return None
    timestamps = np.asarray(sorted(frames), dtype=np.int64)
    return Box2DIndex(timestamps_ns=timestamps, frames=frames)


def _signed_box_distance(pixel: np.ndarray, box: Mapping[str, float | int]) -> float:
    u, v = (float(pixel[0]), float(pixel[1]))
    xmin, xmax = (float(box["xmin"]), float(box["xmax"]))
    ymin, ymax = (float(box["ymin"]), float(box["ymax"]))
    if xmin <= u <= xmax and ymin <= v <= ymax:
        return min(u - xmin, xmax - u, v - ymin, ymax - v)
    horizontal = max(xmin - u, 0.0, u - xmax)
    vertical = max(ymin - v, 0.0, v - ymax)
    return -math.hypot(horizontal, vertical)


def _box_2d_candidates(
    index: Box2DIndex | None, timestamp_ns: int, projection: Mapping[str, Any]
) -> dict[str, Any]:
    empty: dict[str, Any] = {
        "box2d_timestamp_ns": _MISSING_I64,
        "box2d_timestamp_delta_ns": _MISSING_I64,
        "box2d_candidates_valid": False,
        "box2d_object_uids": [],
        "box2d_signed_pixel_distances": [],
        "box2d_visibility_ratios": [],
    }
    if index is None or not projection["rgb_projection_valid"]:
        return empty
    nearest = nearest_brackets(
        np.asarray([timestamp_ns], dtype=np.int64), index.timestamps_ns
    )
    box_timestamp = int(index.timestamps_ns[int(nearest.nearest_index[0])])
    delta_ns = box_timestamp - timestamp_ns
    if abs(delta_ns) > 50000000:
        return {
            **empty,
            "box2d_timestamp_ns": box_timestamp,
            "box2d_timestamp_delta_ns": delta_ns,
        }
    pixel = np.asarray(
        [projection["rgb_projection_u"], projection["rgb_projection_v"]],
        dtype=np.float64,
    )
    candidates = [
        (_signed_box_distance(pixel, box), box) for box in index.frames[box_timestamp]
    ]
    candidates.sort(key=lambda value: (-value[0], int(value[1]["uid"])))
    return {
        "box2d_timestamp_ns": box_timestamp,
        "box2d_timestamp_delta_ns": delta_ns,
        "box2d_candidates_valid": True,
        "box2d_object_uids": [int(box["uid"]) for _, box in candidates],
        "box2d_signed_pixel_distances": [distance for distance, _ in candidates],
        "box2d_visibility_ratios": [float(box["visibility"]) for _, box in candidates],
    }


def _gaze_rgb_projection(
    provider: Any,
    transform_device_cpf: np.ndarray,
    timestamp_ns: int,
    origin_cpf: np.ndarray,
    direction_cpf: np.ndarray,
    direction_valid: bool,
    depth_m: float,
    max_calibration_age_ns: int,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "rgb_projection_geometry_computable": False,
        "rgb_calibration_valid": False,
        "rgb_projection_valid": False,
        "rgb_projection_in_frame": False,
        "rgb_projection_u": math.nan,
        "rgb_projection_v": math.nan,
        "rgb_calibration_delta_ns": _MISSING_I64,
        "rgb_projection_depth_m": math.nan,
    }
    if not direction_valid:
        return result
    calibration = provider.get_online_calibration(
        timestamp_ns, TimeQueryOptions.CLOSEST
    )
    if calibration is None:
        return result
    camera = calibration.get_camera_calib("camera-rgb")
    if camera is None:
        return result
    projection_depth = depth_m if np.isfinite(depth_m) and depth_m > 0 else 1.0
    point_cpf = origin_cpf + projection_depth * direction_cpf
    point_device = (
        transform_device_cpf @ np.concatenate([point_cpf, np.ones(1, dtype=np.float64)])
    )[:3]
    transform_camera_device = np.linalg.inv(
        camera.get_transform_device_camera().to_matrix()
    )
    point_camera = (
        transform_camera_device
        @ np.concatenate([point_device, np.ones(1, dtype=np.float64)])
    )[:3]
    if not np.isfinite(point_camera).all() or point_camera[2] <= 0:
        return result
    pixel = camera.project(point_camera)
    if pixel is None or not np.isfinite(pixel).all():
        return result
    calibration_delta_ns = _duration_ns(calibration.tracking_timestamp) - timestamp_ns
    calibration_valid = abs(calibration_delta_ns) <= max_calibration_age_ns
    result.update(
        {
            "rgb_projection_geometry_computable": True,
            "rgb_calibration_valid": calibration_valid,
            "rgb_projection_valid": calibration_valid,
            "rgb_projection_in_frame": calibration_valid
            and bool(camera.is_visible(pixel)),
            "rgb_projection_u": float(pixel[0]),
            "rgb_projection_v": float(pixel[1]),
            "rgb_calibration_delta_ns": calibration_delta_ns,
            "rgb_projection_depth_m": float(projection_depth),
        }
    )
    return result


def _relation_row(
    *,
    source_row: int,
    gaze: Any,
    provider: Any,
    transform_device_cpf: np.ndarray,
    points: PointData,
    trees: Mapping[str, tuple[cKDTree, np.ndarray]],
    objects: Sequence[Mapping[str, Any]],
    boxes_2d: Box2DIndex | None,
    depth_cap_m: float,
    max_calibration_age_ns: int,
) -> tuple[dict[str, Any], str | None]:
    timestamp_ns = _duration_ns(gaze.tracking_timestamp)
    origin_cpf, direction_cpf, direction_valid = _gaze_ray_cpf(gaze)
    depth = float(gaze.depth)
    depth_positive = bool(np.isfinite(depth) and depth > 0)
    depth_capped = bool(depth_positive and depth >= depth_cap_m - 0.0001)
    rgb_projection = _gaze_rgb_projection(
        provider,
        transform_device_cpf,
        timestamp_ns,
        origin_cpf,
        direction_cpf,
        direction_valid,
        depth,
        max_calibration_age_ns,
    )
    box_2d_candidates = _box_2d_candidates(boxes_2d, timestamp_ns, rgb_projection)
    world = _world_gaze_ray(provider, transform_device_cpf, gaze, timestamp_ns)
    if world is None:
        failure = "invalid_direction" if not direction_valid else "missing_head_pose"
        graph_uid = ""
        origin_world = np.full(3, np.nan, dtype=np.float64)
        direction_world = np.full(3, np.nan, dtype=np.float64)
        point_candidate = {
            "gaze_point_neighbor_uids": [-1, -1, -1],
            "gaze_point_neighbor_distances_m": [math.nan, math.nan, math.nan],
            "ray_nearest_point_uid": -1,
            "ray_nearest_point_distance_m": math.nan,
            "ray_nearest_point_depth_m": math.nan,
        }
        object_candidate = (-1, "", math.nan)
    else:
        failure = None
        graph_uid, origin_world, direction_world = world
        point_candidate = _point_candidate(
            points,
            trees,
            graph_uid,
            origin_world,
            direction_world,
            depth,
            depth_positive,
            depth_capped,
            depth_cap_m,
        )
        if graph_uid not in trees:
            failure = "point_graph_mismatch"
        object_candidate = _object_candidate(objects, origin_world, direction_world)
    estimated_point = (
        origin_world + depth * direction_world
        if world is not None and depth_positive
        else np.full(3, np.nan, dtype=np.float64)
    )
    row: dict[str, Any] = {
        "source_gaze_row_index": source_row,
        "timestamp_device_ns": timestamp_ns,
        "graph_uid": graph_uid,
        "world_ray_valid": world is not None,
        "reported_depth_m": depth if depth_positive else math.nan,
        "reported_depth_valid": depth_positive,
        "reported_depth_capped": depth_capped,
        "gaze_point_neighbor_0_uid": point_candidate["gaze_point_neighbor_uids"][0],
        "gaze_point_neighbor_1_uid": point_candidate["gaze_point_neighbor_uids"][1],
        "gaze_point_neighbor_2_uid": point_candidate["gaze_point_neighbor_uids"][2],
        "gaze_point_neighbor_0_distance_m": point_candidate[
            "gaze_point_neighbor_distances_m"
        ][0],
        "gaze_point_neighbor_1_distance_m": point_candidate[
            "gaze_point_neighbor_distances_m"
        ][1],
        "gaze_point_neighbor_2_distance_m": point_candidate[
            "gaze_point_neighbor_distances_m"
        ][2],
        "ray_nearest_point_uid": point_candidate["ray_nearest_point_uid"],
        "ray_nearest_point_distance_m": point_candidate["ray_nearest_point_distance_m"],
        "ray_nearest_point_depth_m": point_candidate["ray_nearest_point_depth_m"],
        "ray_hit_object_uid": object_candidate[0],
        "ray_hit_object_category": object_candidate[1],
        "ray_hit_object_entry_depth_m": object_candidate[2],
        **rgb_projection,
        **box_2d_candidates,
    }
    for prefix, value in (
        ("origin_cpf", origin_cpf),
        ("direction_cpf", direction_cpf),
        ("origin_world", origin_world),
        ("direction_world", direction_world),
        ("estimated_gaze_point_world", estimated_point),
    ):
        suffix = "_m" if "direction" not in prefix else ""
        for axis, component in zip("xyz", value):
            row[f"{prefix}_{axis}{suffix}"] = float(component)
    return (row, failure)


def _build_gaze_scene_relations(
    paths: SequencePaths, output_root: Path, points: PointData, options: BuildOptions
) -> dict[str, Any]:
    provider = _make_mps_provider(paths)
    vrs_provider = data_provider.create_vrs_data_provider(str(paths.head_data_vrs))
    transform_device_cpf = (
        vrs_provider.get_device_calibration().get_transform_device_cpf().to_matrix()
    )
    gazes = mps.read_eyegaze(str(paths.personalized_gaze))
    trees = _point_trees_by_graph(points)
    if not trees:
        raise ValueError("no semidense points pass the default candidate filter")
    objects = _load_static_objects(paths.objects_root)
    boxes_2d = _load_rgb_boxes(paths.objects_root)
    columns: dict[str, list[Any]] = defaultdict(list)
    failure_counts: Counter[str] = Counter()
    for source_row, gaze in enumerate(gazes):
        row, failure = _relation_row(
            source_row=source_row,
            gaze=gaze,
            provider=provider,
            transform_device_cpf=transform_device_cpf,
            points=points,
            trees=trees,
            objects=objects,
            boxes_2d=boxes_2d,
            depth_cap_m=options.gaze_depth_cap_m,
            max_calibration_age_ns=options.quality_gates.calibration_max_age_ns,
        )
        if failure is not None:
            failure_counts[failure] += 1
        for name, value in row.items():
            columns[name].append(value)
    write_parquet(
        output_root / "relations" / "gaze_scene_soft_candidates.parquet",
        columns,
        metadata={
            "truth_status": "soft geometry candidate; never an intent/contact label",
            "point_filter": f"inv_dist_std<={options.point_max_inverse_distance_std};dist_std<={options.point_max_distance_std_m}",
            "capped_or_invalid_depth_policy": "sampled ray tube; 0.2m..4.0m",
        },
    )
    valid_world = np.asarray(columns["world_ray_valid"], dtype=bool)
    ray_distance = np.asarray(columns["ray_nearest_point_distance_m"], dtype=np.float64)
    gaze_point_distance = np.asarray(
        columns["gaze_point_neighbor_0_distance_m"], dtype=np.float64
    )
    finite_ray_support = np.isfinite(ray_distance)
    finite_gaze_point_support = np.isfinite(gaze_point_distance)
    projection_valid = np.asarray(columns["rgb_projection_valid"], dtype=bool)
    projection_computable = np.asarray(
        columns["rgb_projection_geometry_computable"], dtype=bool
    )
    projection_in_frame = np.asarray(columns["rgb_projection_in_frame"], dtype=bool)
    calibration_delta_ns = np.asarray(
        columns["rgb_calibration_delta_ns"], dtype=np.int64
    )
    box_candidates_valid = np.asarray(columns["box2d_candidates_valid"], dtype=bool)
    box_contains_gaze = np.asarray(
        [
            bool(distances) and float(distances[0]) >= 0
            for distances in columns["box2d_signed_pixel_distances"]
        ],
        dtype=bool,
    )
    return {
        "rows": len(gazes),
        "world_ray_valid_fraction": float(np.mean(valid_world)),
        "gaze_point_candidate_fraction": float(np.mean(finite_gaze_point_support)),
        "gaze_point_candidate_distance_m": _numeric_summary(gaze_point_distance),
        "ray_point_candidate_fraction": float(np.mean(finite_ray_support)),
        "ray_point_candidate_distance_m": _numeric_summary(ray_distance),
        "ray_point_support_within_10cm_fraction": float(
            np.mean(finite_ray_support & (ray_distance <= 0.1))
        ),
        "object_ray_hit_fraction": float(
            np.mean(np.asarray(columns["ray_hit_object_uid"]) >= 0)
        ),
        "rgb_projection_valid_fraction": float(np.mean(projection_valid)),
        "rgb_projection_geometry_computable_fraction": float(
            np.mean(projection_computable)
        ),
        "rgb_projection_in_frame_fraction": float(np.mean(projection_in_frame)),
        "rgb_calibration_age_ms": _numeric_summary(
            np.abs(calibration_delta_ns[projection_valid]).astype(np.float64)
            / 1000000.0
        ),
        "box2d_candidates_valid_fraction": float(np.mean(box_candidates_valid)),
        "box2d_contains_gaze_fraction": float(np.mean(box_contains_gaze)),
        "failure_counts": dict(failure_counts),
        "truth_status": "soft candidate only",
    }


def _numeric_summary(values: Iterable[float]) -> dict[str, float | int]:
    array = np.asarray(list(values), dtype=np.float64)
    array = array[np.isfinite(array)]
    if len(array) == 0:
        return {"count": 0}
    return {
        "count": int(len(array)),
        "mean": float(np.mean(array)),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "max": float(np.max(array)),
    }
