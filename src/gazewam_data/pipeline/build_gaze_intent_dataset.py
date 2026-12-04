# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Stage A of the gaze-intent Nymeria dataset: every field except the video latent.

Windows live on one global 16 FPS tick grid per sequence (tick k = first R5 RGB
device time + k * 62.5 ms); a window with boundary tick b covers ticks
b-12 .. b+32, so the window lists and intent labels computed on that grid map
one-to-one onto built samples.

* frames: nearest preview-MP4 frame (per-frame DEVICE_TIME from the MP4
  ``description`` metadata) to each tick, resampling error <= 20 ms; TIME_CODE from
  the R5 RGB table;
* gates: R5 XSens nearest age <= 8 ms and head nearest age <= 3 ms on all 45 frames
  (latent-cache contract), body interpolation valid on all frames;
* body / native gaze rows: ``raw_alignment``, with XSens from R5 ``body/xdata.npz``
  and gaze from R5 ``gaze/personalized.parquet``;
* aligned gaze and context relations: ``build_gaze_aligned_dataset.transform_sample``.

Opt-in options for the ~15 FPS NymeriaPlus recordings (off by default; each adds a
``PIPELINE_REVISION`` suffix when on):

* ``--low-fps-repeat-frames``: for sequences whose median RGB interval exceeds 50 ms,
  the nearest-frame error limit is 34 ms and a frame may serve consecutive ticks;
  such samples carry ``source_frame_repeats_allowed`` = True;
* ``--decimate-30hz-gaze``: personalized gaze recorded at 30 Hz keeps every 3rd CSV
  row (the 10 Hz cadence of the other recordings) before any gaze field is built.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import io
import json
import logging
import os
import shutil
import struct
import tarfile
import time
from concurrent.futures import as_completed, ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import av
import numpy as np
import pyarrow.parquet as pq
from gazewam_data.contracts import r5_manifest_sha256
from gazewam_data.cosmos3_nymeria.raw_alignment import (
    align_gaze_to_frames,
    interpolate_body_frames,
    native_window_indices,
)
from gazewam_data.local_io import transfer
from gazewam_data.pipeline.build_gaze_aligned_dataset import (
    SequenceSources,
    StatsAccumulator,
    transform_sample,
)

logger: logging.Logger = logging.getLogger(__name__)
DATASET_PROTOCOL = "nymeria_cosmos3_gaze_intent_r1"
PIPELINE_REVISION = "gaze_intent_stage_a_v1_20261003"
TICK_NS = 62500000
CONTEXT_FRAMES = 13
TOTAL_FRAMES = 45
MAX_RESAMPLE_ERROR_NS = 20000000
LOW_FPS_MIN_MEDIAN_INTERVAL_NS = 50000000
LOW_FPS_MAX_RESAMPLE_ERROR_NS = 34000000
LOW_FPS_REVISION_SUFFIX = "+lowfps_repeat_34ms"
GAZE_30HZ_MAX_MEDIAN_INTERVAL_NS = 50000000
GAZE_DECIMATION = 3
GAZE_DECIMATION_REVISION_SUFFIX = "+gaze_30hz_keep_every_3rd"
REPEAT_FRAMES_KEY = "source_frame_repeats_allowed"
MAX_BODY_AGE_NS = 8000000
MAX_HEAD_AGE_NS = 3000000
MAX_GAZE_AGE_NS = 20000000
RELAXED_GAZE_AGE_NS = 50000000
GAZE_STORAGE_MARGIN_NS = 100000000
XSENS_SEGMENTS = 23
XSENS_NOMINAL_FPS = 240.0
XSENS_DT_TOLERANCE_US = 1000.0
XSENS_MAX_CORRECTION_DRIFT_US = 10000.0
R5_ROOT = __import__("os").environ["GAZEWAM_R5_ROOT"]
PUBLIC_ROOT = __import__("os").environ["NYMERIA_RAW_ROOT"]
R5_MANIFEST_SHA256 = r5_manifest_sha256()
GAZE_MEMBER = "recording_head/mps/eye_gaze/personalized_eye_gaze.csv"
MP4_HEAD_BYTES = 1 << 16
MP4_MAX_TAIL_BYTES = 64 << 20
R5_FILES = (
    "_SUCCESS.json",
    "source_catalog.json",
    "rgb_frames.parquet",
    "aligned/rgb_native_alignment.parquet",
    "body/xsens_frame_index.parquet",
    "body/xdata.npz",
    "gaze/personalized.parquet",
)


def stage_a_revision(low_fps_repeat_frames: bool, decimate_30hz_gaze: bool) -> str:
    return (
        PIPELINE_REVISION
        + (LOW_FPS_REVISION_SUFFIX if low_fps_repeat_frames else "")
        + (GAZE_DECIMATION_REVISION_SUFFIX if decimate_30hz_gaze else "")
    )


def _bucket(remote: str) -> str:
    return remote


@contextlib.contextmanager
def _transfer_slot() -> Iterator[None]:
    """Hold one of GAZE_INTENT_MAX_TRANSFERS (default 4) host-wide transfer slots.

    Each transfer holds ~1-1.4 GB RSS, so unbounded concurrency across workers
    can exhaust host memory.
    """
    limit = int(os.environ.get("GAZE_INTENT_MAX_TRANSFERS", "4"))
    lock_dir = Path(os.environ.get("GAZE_INTENT_LOCK_DIR", "/tmp/gaze_intent_slots"))
    lock_dir.mkdir(parents=True, exist_ok=True)
    while True:
        for index in range(limit):
            handle = (lock_dir / f"slot{index}.lock").open("a")
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                handle.close()
                continue
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)
                handle.close()
            return
        time.sleep(0.5)


def _local_transfer(args: list[str], attempts: int = 5) -> None:
    transfer(args)


def _get(remote: str, local: Path) -> Path:
    local.parent.mkdir(parents=True, exist_ok=True)
    if local.is_file() and local.stat().st_size > 0:
        return local
    partial = local.with_name(f".{local.name}.partial")
    partial.unlink(missing_ok=True)
    _local_transfer(["get", _bucket(remote), str(partial)])
    partial.replace(local)
    return local


def _put(local: Path, remote: str) -> None:
    _local_transfer(
        ["put", "--overwrite", "--threads", "8", str(local), _bucket(remote)]
    )


def _exists(source: str) -> bool:
    return Path(source).exists()


@dataclass(frozen=True)
class XsensTimeline:
    timestamps_ns: np.ndarray
    source_row: np.ndarray
    translation_m: np.ndarray
    quaternion_wxyz: np.ndarray
    timestamp_repairs: int
    timestamp_correction_applied: bool
    timestamp_correction_drift_us: float


@dataclass(frozen=True)
class GazeTimeline:
    timestamps_ns: np.ndarray
    source_row: np.ndarray
    numeric_columns: tuple[str, ...]
    numeric_values: np.ndarray
    session_uid: np.ndarray
    row_valid: np.ndarray
    keep_every: int = 1


def _repair_xsens_timestamps(
    timestamps_us: np.ndarray, frame_rate: float
) -> tuple[np.ndarray, int, float, bool]:
    if frame_rate <= 0:
        raise ValueError("XSens frame rate must be positive")
    nominal_us = 1000000.0 / frame_rate
    delta = np.diff(timestamps_us)
    invalid = np.abs(delta - nominal_us) > XSENS_DT_TOLERANCE_US
    repairs = int(np.count_nonzero(invalid))
    if repairs == 0:
        return (timestamps_us.copy(), 0, 0.0, False)
    corrected_delta = delta.copy()
    corrected_delta[invalid] = int(nominal_us)
    corrected = timestamps_us[0] + np.cumsum(
        np.insert(corrected_delta, 0, 0), dtype=np.int64
    )
    drift = float(abs(int(corrected[-1]) - int(timestamps_us[-1])))
    applied = drift <= XSENS_MAX_CORRECTION_DRIFT_US
    return (corrected if applied else timestamps_us.copy(), repairs, drift, applied)


def load_xsens(path: Path) -> XsensTimeline:
    with np.load(path, allow_pickle=False) as arrays:
        raw_timestamps_us = np.asarray(arrays["timestamps_us"], dtype=np.int64)
        translation = np.asarray(arrays["segment_tXYZ"], dtype=np.float32).reshape(
            -1, XSENS_SEGMENTS, 3
        )
        quaternion = np.asarray(arrays["segment_qWXYZ"], dtype=np.float32).reshape(
            -1, XSENS_SEGMENTS, 4
        )
        frame_rate = (
            float(np.asarray(arrays["frameRate"]).reshape(-1)[0])
            if "frameRate" in arrays
            else XSENS_NOMINAL_FPS
        )
    if (
        not len(raw_timestamps_us) == len(translation) == len(quaternion)
        or len(raw_timestamps_us) < 2
    ):
        raise ValueError("XSens arrays have inconsistent lengths")
    effective, repairs, drift, applied = _repair_xsens_timestamps(
        raw_timestamps_us, frame_rate
    )
    order = np.argsort(effective, kind="stable")
    ordered = effective[order]
    keep = np.concatenate([np.asarray([True], dtype=np.bool_), np.diff(ordered) > 0])
    selected = order[keep]
    timestamps_ns = effective[selected] * 1000
    if np.any(np.diff(timestamps_ns) <= 0):
        raise ValueError("XSens effective timestamps are not strictly increasing")
    return XsensTimeline(
        timestamps_ns,
        selected.astype(np.int64, copy=False),
        translation[selected],
        quaternion[selected],
        repairs,
        applied,
        drift,
    )


def load_gaze_from_r5(path: Path, decimate_30hz: bool = False) -> GazeTimeline:
    """R5 gaze/personalized.parquet holds the personalized CSV rows in CSV order (verified identical)."""
    table = pq.read_table(path)
    names = table.column_names
    numeric_columns = tuple(
        (n for n in names[: names.index("session_uid")] if n != "tracking_timestamp_us")
    )
    source_rows = np.asarray(table["source_row_index"], dtype=np.int64)
    if not np.array_equal(source_rows, np.arange(len(source_rows))):
        raise ValueError("R5 gaze table is not the complete CSV in row order")
    timestamps = np.asarray(table["tracking_timestamp_us"], dtype=np.int64) * 1000
    keep_every = 1
    if (
        decimate_30hz
        and len(timestamps) > 1
        and (np.median(np.diff(timestamps)) < GAZE_30HZ_MAX_MEDIAN_INTERVAL_NS)
    ):
        keep_every = GAZE_DECIMATION
        kept = np.flatnonzero(np.arange(len(source_rows)) % keep_every == 0)
        table = table.take(kept)
        source_rows = source_rows[kept]
        timestamps = timestamps[kept]
    numeric = np.column_stack(
        [
            np.asarray(table[n].to_numpy(zero_copy_only=False), dtype=np.float64)
            for n in numeric_columns
        ]
    ).astype(np.float32)
    sessions = np.asarray(table["session_uid"].to_pylist())
    order = np.argsort(timestamps, kind="stable")
    sorted_timestamps = timestamps[order]
    numeric = numeric[order]
    unique = np.concatenate(
        [np.asarray([True], dtype=np.bool_), np.diff(sorted_timestamps) > 0]
    )
    required = [
        numeric_columns.index(n)
        for n in ("left_yaw_rads_cpf", "right_yaw_rads_cpf", "pitch_rads_cpf")
    ]
    row_valid = np.isfinite(numeric[:, required]).all(axis=1) & unique
    return GazeTimeline(
        sorted_timestamps,
        source_rows[order],
        numeric_columns,
        numeric,
        sessions[order],
        row_valid,
        keep_every,
    )


class SequenceInputs:
    def __init__(
        self,
        work: Path,
        sequence_id: str,
        r5_root: str = R5_ROOT,
        public_root: str = PUBLIC_ROOT,
        low_fps_repeat_frames: bool = False,
        decimate_30hz_gaze: bool = False,
    ) -> None:
        self.sequence_id = sequence_id
        self.pipeline_revision = stage_a_revision(
            low_fps_repeat_frames, decimate_30hz_gaze
        )
        self.r5_sequence_root = f"{r5_root.rstrip('/')}/sequences/{sequence_id}"
        local = {
            rel: _get(f"{self.r5_sequence_root}/{rel}", work / "r5" / rel)
            for rel in R5_FILES
        }
        success = json.loads(local["_SUCCESS.json"].read_text())
        self.artifact_sha256 = {
            str(a["path"]): str(a["sha256"])
            for a in success.get("artifacts", [])
            if "path" in a
        }
        self.success_sha256 = _sha256(local["_SUCCESS.json"])
        catalog = json.loads(local["source_catalog.json"].read_text())
        artifacts = catalog["public_release"]["artifacts"]
        self.video_sha1 = str(artifacts["video_main_rgb"]["sha1"])
        self.preview_remote = f"{public_root.rstrip('/')}/raw_artifacts/{sequence_id}/NymeriaPlus_v1.0_{sequence_id}_preview_rgb.mp4"
        if (
            str(artifacts["video_main_rgb"]["filename"])
            != Path(self.preview_remote).name
        ):
            raise ValueError("catalog video_main_rgb is not the preview MP4")
        self.gaze_archive_remote = f"{public_root.rstrip('/')}/raw_artifacts/{sequence_id}/NymeriaPlus_v1.0_{sequence_id}_eye_tracking.zip"
        rgb = pq.read_table(
            local["rgb_frames.parquet"],
            columns=["source_decode_index", "device_time_ns", "timecode_ns"],
        )
        self.rgb_device_ns = np.asarray(rgb["device_time_ns"], dtype=np.int64)
        self.rgb_timecode_ns = np.asarray(rgb["timecode_ns"], dtype=np.int64)
        if not np.array_equal(
            np.asarray(rgb["source_decode_index"], dtype=np.int64),
            np.arange(len(self.rgb_device_ns)),
        ):
            raise ValueError("R5 RGB rows are not indexed by source decode index")
        aligned = pq.read_table(local["aligned/rgb_native_alignment.parquet"])
        self.aligned = {
            n: np.asarray(aligned[n].to_numpy(zero_copy_only=False))
            for n in (
                "rgb_device_time_ns",
                "xsens_valid",
                "xsens_nearest_delta_ns",
                "xsens_nearest_source_index",
                "head_valid",
                "head_nearest_delta_ns",
            )
        }
        if not np.array_equal(
            self.aligned["rgb_device_time_ns"].astype(np.int64), self.rgb_device_ns
        ):
            raise ValueError("R5 RGB table and alignment table disagree")
        self.xsens_source_row = np.asarray(
            pq.read_table(
                local["body/xsens_frame_index.parquet"], columns=["source_row_index"]
            )["source_row_index"],
            dtype=np.int64,
        )
        self.xsens = load_xsens(local["body/xdata.npz"])
        self.gaze = load_gaze_from_r5(
            local["gaze/personalized.parquet"], decimate_30hz=decimate_30hz_gaze
        )
        rt = np.sort(self.rgb_device_ns)
        self.grid_origin_ns = int(rt[0])
        self.ticks = np.arange(rt[0], rt[-1], TICK_NS, dtype=np.int64)
        self.rgb_median_interval_ns = int(np.median(np.diff(rt)))
        self.repeat_frames_allowed = (
            low_fps_repeat_frames
            and self.rgb_median_interval_ns > LOW_FPS_MIN_MEDIAN_INTERVAL_NS
        )
        self.max_resample_error_ns = (
            LOW_FPS_MAX_RESAMPLE_ERROR_NS
            if self.repeat_frames_allowed
            else MAX_RESAMPLE_ERROR_NS
        )
        local_video = work / "preview_rgb.mp4"
        try:
            device_ns, frames = _mp4_frame_times(
                _sparse_mp4(self.preview_remote, local_video)
            )
            self.mp4_metadata_source = "sparse"
        except (OSError, ValueError, av.error.FFmpegError) as error:
            logger.warning("%s: sparse MP4 read failed (%s)", sequence_id, error)
            local_video.unlink(missing_ok=True)
            device_ns, frames = _mp4_frame_times(_get(self.preview_remote, local_video))
            self.mp4_metadata_source = "full"
        local_video.unlink()
        self.preview_device_ns = device_ns
        if len(self.preview_device_ns) != frames:
            raise ValueError(
                "MP4 per-frame DEVICE_TIME list does not match the frame count"
            )
        steps = np.diff(self.preview_device_ns)
        if np.any(steps < 0):
            raise ValueError("MP4 per-frame DEVICE_TIME list decreases")
        self.duplicate_timestamp_count = int(np.count_nonzero(steps == 0))
        position = np.clip(
            np.searchsorted(self.rgb_device_ns, self.preview_device_ns),
            0,
            len(self.rgb_device_ns) - 1,
        )
        if not np.array_equal(self.rgb_device_ns[position], self.preview_device_ns):
            raise ValueError("preview frames do not map exactly onto R5 RGB rows")

    def nearest_preview(self, ticks: np.ndarray) -> np.ndarray:
        dev = self.preview_device_ns
        right = np.clip(np.searchsorted(dev, ticks), 1, len(dev) - 1)
        left = right - 1
        return np.where(
            np.abs(dev[left] - ticks) <= np.abs(dev[right] - ticks), left, right
        ).astype(np.int64)


def _get_range(remote: str, offset: int, length: int, scratch: Path) -> bytes:
    scratch.unlink(missing_ok=True)
    _local_transfer(
        [
            "get",
            "--offset",
            str(offset),
            "--length",
            str(length),
            _bucket(remote),
            str(scratch),
        ]
    )
    data = scratch.read_bytes()
    scratch.unlink()
    if len(data) != length:
        raise OSError(f"range read of {remote} returned {len(data)}/{length} bytes")
    return data


def _object_size(remote: str) -> int:
    return Path(remote).stat().st_size


def _sparse_mp4(remote: str, local: Path) -> Path:
    """Local copy of an MP4 with every top-level box except the mdat payload.

    The preview MP4s are ~1.2 GB of mdat followed by a ~2 MB moov; only moov (per-frame
    DEVICE_TIME ``description`` and sample tables) is read, so the mdat payload is left
    as a sparse hole and the same PyAV call parses the file.
    """
    total = _object_size(remote)
    scratch = local.with_name(f".{local.name}.range")
    cache = [(0, _get_range(remote, 0, min(MP4_HEAD_BYTES, total), scratch))]

    def read(start: int, length: int) -> bytes:
        for base, data in cache:
            if base <= start and start + length <= base + len(data):
                return data[start - base : start - base + length]
        if total - start > MP4_MAX_TAIL_BYTES:
            raise ValueError(f"MP4 box at {start} lies in a large uncached range")
        cache.append((start, _get_range(remote, start, total - start, scratch)))
        return cache[-1][1][:length]

    pieces: list[tuple[int, bytes]] = []
    kinds: list[bytes] = []
    offset = 0
    while offset < total:
        header = read(offset, min(16, total - offset))
        size, kind = struct.unpack(">I4s", header[:8])
        header_size = 8
        if size == 1:
            size, header_size = (struct.unpack(">Q", header[8:16])[0], 16)
        if size < header_size or offset + size > total:
            raise ValueError(f"unsupported MP4 top-level box layout at {offset}")
        body = header[:header_size] if kind == b"mdat" else read(offset, size)
        pieces.append((offset, body))
        kinds.append(kind)
        offset += size
    if b"moov" not in kinds:
        raise ValueError("MP4 has no moov box")
    with local.open("wb") as handle:
        handle.truncate(total)
        for start, body in pieces:
            handle.seek(start)
            handle.write(body)
    return local


def _mp4_frame_times(video: Path) -> tuple[np.ndarray, int]:
    with av.open(str(video)) as container:
        description = container.metadata.get("description", "")
        frames = int(container.streams.video[0].frames)
    return (np.asarray(json.loads(description), dtype=np.int64), frames)


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(32 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


class _Arrays:
    """Minimal NpzFile-like view so transform_sample can consume an in-memory dict."""

    def __init__(self, values: dict[str, np.ndarray]) -> None:
        self._values = values
        self.files = list(values)

    def __getitem__(self, key: str) -> np.ndarray:
        return self._values[key]


class WindowRejected(Exception):
    pass


def _low_fps_fields(inp: SequenceInputs) -> dict[str, np.ndarray]:
    """Sample fields written only when an opt-in low-FPS option is active."""
    fields: dict[str, np.ndarray] = {}
    if inp.repeat_frames_allowed:
        fields[REPEAT_FRAMES_KEY] = np.asarray(True)
        fields["video_max_resample_error_ns"] = np.asarray(
            inp.max_resample_error_ns, dtype=np.int64
        )
    if inp.gaze.keep_every > 1:
        fields["gaze_source_keep_every"] = np.asarray(
            inp.gaze.keep_every, dtype=np.int64
        )
    return fields


def build_window(
    inp: SequenceInputs,
    sources: SequenceSources,
    frame_indices: np.ndarray,
    ticks: np.ndarray | None,
    sample_id: str,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    frames = np.asarray(frame_indices, dtype=np.int64)
    steps = np.diff(frames)
    if (
        frames.shape != (TOTAL_FRAMES,)
        or np.any(steps < 0)
        or (np.any(steps == 0) and (not inp.repeat_frames_allowed))
    ):
        raise WindowRejected("frames_not_strictly_increasing")
    device_ns = inp.preview_device_ns[frames]
    resample_error = (
        device_ns - ticks
        if ticks is not None
        else np.zeros(TOTAL_FRAMES, dtype=np.int64)
    )
    if np.abs(resample_error).max() > inp.max_resample_error_ns:
        raise WindowRejected(
            f"resample_error_gt_{inp.max_resample_error_ns // 1000000}ms"
        )
    rows = np.searchsorted(inp.rgb_device_ns, device_ns)
    if np.any(inp.rgb_device_ns[rows] != device_ns):
        raise ValueError("preview frame without exact R5 RGB row")
    timecode_ns = inp.rgb_timecode_ns[rows]
    if (
        not inp.aligned["xsens_valid"][rows].all()
        or np.abs(inp.aligned["xsens_nearest_delta_ns"][rows]).max() > MAX_BODY_AGE_NS
    ):
        raise WindowRejected("xsens_gate")
    if (
        not inp.aligned["head_valid"][rows].all()
        or np.abs(inp.aligned["head_nearest_delta_ns"][rows]).max() > MAX_HEAD_AGE_NS
    ):
        raise WindowRejected("head_gate")
    xs = inp.xsens
    body = interpolate_body_frames(
        xs.timestamps_ns,
        xs.translation_m,
        xs.quaternion_wxyz,
        timecode_ns,
        max_nearest_age_ns=MAX_BODY_AGE_NS,
    )
    if not bool(body.plan.valid.all()):
        raise WindowRejected("body_interpolation_gate")
    nearest_source = inp.xsens_source_row[
        inp.aligned["xsens_nearest_source_index"][rows].astype(np.int64)
    ]
    if not np.array_equal(
        nearest_source, xs.source_row[body.plan.nearest_index]
    ) or not np.array_equal(
        inp.aligned["xsens_nearest_delta_ns"][rows].astype(np.int64),
        body.plan.nearest_delta_ns,
    ):
        raise ValueError(
            "raw XSens interpolation disagrees with the R5 alignment table"
        )
    gaze = inp.gaze
    gaze_frames = align_gaze_to_frames(
        gaze.timestamps_ns, gaze.row_valid, device_ns, max_age_ns=MAX_GAZE_AGE_NS
    )
    native = native_window_indices(
        gaze.timestamps_ns,
        int(device_ns[0]) - GAZE_STORAGE_MARGIN_NS,
        int(device_ns[-1]) + GAZE_STORAGE_MARGIN_NS,
    )
    global_to_local = {int(v): i for i, v in enumerate(native)}
    gaze_local_index = np.asarray(
        [global_to_local.get(int(i), -1) for i in gaze_frames.source_index],
        dtype=np.int64,
    )
    gaze_frame_valid = gaze_frames.valid & (gaze_local_index >= 0)
    available = gaze_frames.source_index >= 0
    numeric = np.full(
        (TOTAL_FRAMES, gaze.numeric_values.shape[1]), np.nan, dtype=np.float32
    )
    session = np.full(TOTAL_FRAMES, "", dtype=gaze.session_uid.dtype)
    numeric[available] = gaze.numeric_values[gaze_frames.source_index[available]]
    session[available] = gaze.session_uid[gaze_frames.source_index[available]]
    boundary = int(device_ns[CONTEXT_FRAMES - 1])
    arrays: dict[str, np.ndarray] = {
        "sample_id": np.asarray(sample_id),
        "sequence_id": np.asarray(inp.sequence_id),
        "dataset_protocol": np.asarray(DATASET_PROTOCOL),
        "pipeline_revision": np.asarray(inp.pipeline_revision),
        "context_frames": np.asarray(CONTEXT_FRAMES, dtype=np.int64),
        "future_frames": np.asarray(TOTAL_FRAMES - CONTEXT_FRAMES, dtype=np.int64),
        "prediction_boundary_device_time_ns": np.asarray(boundary, dtype=np.int64),
        "prediction_boundary_timecode_ns": np.asarray(
            timecode_ns[CONTEXT_FRAMES - 1], dtype=np.int64
        ),
        "source_frame_indices": frames,
        "device_timestamps_ns": device_ns.astype(np.int64),
        "timecode_timestamps_ns": timecode_ns.astype(np.int64),
        "video_resample_error_ns": resample_error.astype(np.int64),
        "source_r5_rgb_row_indices": rows.astype(np.int64),
        "source_preview_rgb_path": np.asarray(inp.preview_remote),
        "source_video_sha1": np.asarray(inp.video_sha1),
        "source_video_duplicate_timestamp_count": np.asarray(
            inp.duplicate_timestamp_count, dtype=np.int64
        ),
        "source_xdata_path": np.asarray(f"{inp.r5_sequence_root}/body/xdata.npz"),
        "source_xdata_sha256": np.asarray(
            inp.artifact_sha256.get("body/xdata.npz", "")
        ),
        "source_gaze_archive_path": np.asarray(inp.gaze_archive_remote),
        "source_gaze_member": np.asarray(GAZE_MEMBER),
        "source_gaze_table_path": np.asarray(
            f"{inp.r5_sequence_root}/gaze/personalized.parquet"
        ),
        "source_gaze_table_sha256": np.asarray(
            inp.artifact_sha256.get("gaze/personalized.parquet", "")
        ),
        "source_r5_root": np.asarray(R5_ROOT),
        "source_r5_manifest_sha256": np.asarray(R5_MANIFEST_SHA256),
        "source_r5_sequence_success_sha256": np.asarray(inp.success_sha256),
        "xsens_timestamp_repairs": np.asarray(xs.timestamp_repairs, dtype=np.int64),
        "xsens_timestamp_correction_applied": np.asarray(
            xs.timestamp_correction_applied
        ),
        "xsens_timestamp_correction_drift_us": np.asarray(
            xs.timestamp_correction_drift_us, dtype=np.float64
        ),
        "body_source_row_left": xs.source_row[body.plan.left_index],
        "body_source_row_right": xs.source_row[body.plan.right_index],
        "body_source_row_nearest": xs.source_row[body.plan.nearest_index],
        "body_source_time_left_ns": xs.timestamps_ns[body.plan.left_index],
        "body_source_time_right_ns": xs.timestamps_ns[body.plan.right_index],
        "body_left_delta_ns": body.plan.left_delta_ns,
        "body_right_delta_ns": body.plan.right_delta_ns,
        "body_nearest_delta_ns": body.plan.nearest_delta_ns,
        "body_interpolation_alpha": body.plan.alpha,
        "body_frame_valid": body.plan.valid,
        "body_joint_valid": body.joint_valid,
        "body_translation_m": body.translation_m,
        "body_quaternion_wxyz": body.quaternion_wxyz,
        "gaze_numeric_columns": np.asarray(gaze.numeric_columns),
        "gaze_source_row": gaze.source_row[native],
        "gaze_timestamp_ns": gaze.timestamps_ns[native],
        "gaze_numeric_values": gaze.numeric_values[native],
        "gaze_session_uid": gaze.session_uid[native],
        "gaze_row_valid": gaze.row_valid[native],
        "gaze_row_is_context": gaze.timestamps_ns[native] <= boundary,
        "gaze_frame_source_row": gaze.source_row[gaze_frames.source_index],
        "gaze_frame_native_index": gaze_local_index,
        "gaze_frame_timestamp_ns": gaze_frames.source_timestamp_ns,
        "gaze_frame_age_ns": gaze_frames.age_ns,
        "gaze_frame_numeric_values": numeric,
        "gaze_frame_session_uid": session,
        "gaze_frame_source_available": available,
        "gaze_frame_is_context": np.arange(TOTAL_FRAMES) < CONTEXT_FRAMES,
        "gaze_frame_valid": gaze_frame_valid,
        "gaze_frame_valid_20ms": gaze_frame_valid,
        "gaze_frame_valid_50ms": available
        & (np.abs(gaze_frames.age_ns) <= RELAXED_GAZE_AGE_NS),
        "gaze_scene_valid": np.zeros(CONTEXT_FRAMES, dtype=np.bool_),
        "gaze_direction_boundary": np.zeros((CONTEXT_FRAMES, 3), dtype=np.float32),
    }
    arrays.update(_low_fps_fields(inp))
    try:
        sample, stats = transform_sample(_Arrays(arrays), sources)
    except ValueError as error:
        if "boundary head pose age" in str(error):
            raise WindowRejected("boundary_head_pose_gate") from error
        raise
    validate_sample(sample)
    return (sample, stats)


def validate_sample(sample: dict[str, np.ndarray]) -> None:
    """The raw body/gaze view's sample checks, applied to the final sample."""
    shapes = {
        "body_translation_m": (TOTAL_FRAMES, XSENS_SEGMENTS, 3),
        "body_quaternion_wxyz": (TOTAL_FRAMES, XSENS_SEGMENTS, 4),
        "body_joint_valid": (TOTAL_FRAMES, XSENS_SEGMENTS),
        "gaze_frame_age_ns": (TOTAL_FRAMES,),
        "gaze_frame_valid_20ms": (TOTAL_FRAMES,),
        "gaze_frame_valid_50ms": (TOTAL_FRAMES,),
        "gaze_frame_numeric_values": (
            TOTAL_FRAMES,
            sample["gaze_numeric_values"].shape[1],
        ),
        "gaze_rgb_uv_normalized": (CONTEXT_FRAMES, 2),
        "gaze_rgb_valid": (CONTEXT_FRAMES,),
        "gaze_relation_timestamp_ns": (CONTEXT_FRAMES,),
        "source_frame_indices": (TOTAL_FRAMES,),
        "device_timestamps_ns": (TOTAL_FRAMES,),
    }
    for key, shape in shapes.items():
        if sample[key].shape != shape:
            raise ValueError(f"{key} has shape {sample[key].shape}, expected {shape}")
    norms = np.linalg.norm(
        sample["body_quaternion_wxyz"][sample["body_joint_valid"]], axis=-1
    )
    if len(norms) and (not np.allclose(norms, 1.0, atol=2e-05)):
        raise ValueError("non-unit interpolated body quaternions")
    if int(np.abs(sample["body_nearest_delta_ns"]).max()) > MAX_BODY_AGE_NS:
        raise ValueError("body age gate violated")
    v20, v50 = (sample["gaze_frame_valid_20ms"], sample["gaze_frame_valid_50ms"])
    if np.any(v20 & ~v50):
        raise ValueError("inconsistent gaze masks")
    if (
        len(sample["gaze_frame_age_ns"][v20])
        and int(np.abs(sample["gaze_frame_age_ns"][v20]).max()) > MAX_GAZE_AGE_NS
    ):
        raise ValueError("gaze 20 ms mask violated")
    if (
        len(sample["gaze_frame_age_ns"][v50])
        and int(np.abs(sample["gaze_frame_age_ns"][v50]).max()) > RELAXED_GAZE_AGE_NS
    ):
        raise ValueError("gaze 50 ms mask violated")
    boundary = int(sample["prediction_boundary_device_time_ns"])
    ctx_ok = sample["gaze_frame_source_available"][:CONTEXT_FRAMES]
    if np.any(
        sample["gaze_frame_timestamp_ns"][:CONTEXT_FRAMES][ctx_ok] > boundary + 1000000
    ):
        raise ValueError("context gaze after the prediction boundary")
    if not np.array_equal(
        sample["gaze_row_is_context"], sample["gaze_timestamp_ns"] <= boundary
    ):
        raise ValueError("invalid gaze causality mask")


def _label_fields(window: dict[str, Any], grid_origin_ns: int) -> dict[str, np.ndarray]:
    flags = window["flags"]
    names = list(flags)
    return {
        "grid_origin_device_ns": np.asarray(grid_origin_ns, dtype=np.int64),
        "grid_tick_ns": np.asarray(TICK_NS, dtype=np.int64),
        "grid_boundary_tick": np.asarray(int(window["b"]), dtype=np.int64),
        "intent_pools": np.asarray(window["pools"]),
        "intent_cell": np.asarray(window["cell"]),
        "intent_flag_names": np.asarray(names),
        "intent_flags": np.asarray([bool(flags[n]) for n in names]),
        "intent_records_json": np.asarray(
            json.dumps(window["records"], sort_keys=True)
        ),
        "split": np.asarray(window["split"]),
        "orig_split": np.asarray(window["orig_split"]),
    }


def process_sequence(
    sequence: dict[str, Any], args: argparse.Namespace
) -> dict[str, Any]:
    sequence_id = str(sequence["sequence_id"])
    state_remote = f"{args.output_root}/_sequence_state/{sequence_id}.json"
    if not args.local_only and _exists(state_remote):
        return json.loads(
            _get(
                state_remote, Path(args.work_root) / "_resume" / f"{sequence_id}.json"
            ).read_text()
        )
    work = Path(args.work_root) / sequence_id
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        return _build_sequence(sequence, args, work, state_remote)
    except Exception:
        if not args.local_only:
            shutil.rmtree(work, ignore_errors=True)
        raise


def _build_sequence(
    sequence: dict[str, Any], args: argparse.Namespace, work: Path, state_remote: str
) -> dict[str, Any]:
    sequence_id = str(sequence["sequence_id"])
    inp = SequenceInputs(
        work,
        sequence_id,
        low_fps_repeat_frames=args.low_fps_repeat_frames,
        decimate_30hz_gaze=args.decimate_30hz_gaze,
    )
    with _transfer_slot():
        sources = SequenceSources(work / "l7", inp.r5_sequence_root)
    window_source = f"{args.windows_root}/{sequence_id}.json"
    window_list = json.loads(Path(window_source).read_text())
    if (
        int(window_list["grid_origin_ns"]) != inp.grid_origin_ns
        or int(window_list["grid_length"]) != len(inp.ticks)
        or window_list["split"] != sequence["split"]
    ):
        raise ValueError(f"{sequence_id}: window list is not on this sequence's grid")
    windows = sorted(window_list["windows"], key=lambda w: int(w["b"]))
    accumulator = StatsAccumulator()
    rejected: dict[str, int] = {}
    built: list[dict[str, Any]] = []
    repeats = {"windows_with_repeated_frames": 0, "repeated_frame_slots": 0}
    shard = work / f"{sequence_id}.tar"
    T = len(inp.ticks)
    with tarfile.open(shard, "w") as archive:
        for window in windows:
            b = int(window["b"])
            if b - (CONTEXT_FRAMES - 1) < 0 or b + (TOTAL_FRAMES - CONTEXT_FRAMES) >= T:
                rejected["outside_grid"] = rejected.get("outside_grid", 0) + 1
                continue
            ticks = inp.ticks[
                b - (CONTEXT_FRAMES - 1) : b + (TOTAL_FRAMES - CONTEXT_FRAMES) + 1
            ]
            sample_id = f"{sequence_id}_g{b:06d}"
            try:
                sample, stats = build_window(
                    inp, sources, inp.nearest_preview(ticks), ticks, sample_id
                )
            except WindowRejected as reason:
                rejected[str(reason)] = rejected.get(str(reason), 0) + 1
                continue
            sample.update(_label_fields(window, inp.grid_origin_ns))
            accumulator.add(stats)
            slots = int(np.count_nonzero(np.diff(sample["source_frame_indices"]) == 0))
            repeats["windows_with_repeated_frames"] += int(slots > 0)
            repeats["repeated_frame_slots"] += slots
            payload = io.BytesIO()
            np.savez(payload, **sample)
            info = tarfile.TarInfo(f"{sample_id}.npz")
            info.size = payload.tell()
            payload.seek(0)
            archive.addfile(info, payload)
            built.append(
                {
                    "sample_id": sample_id,
                    "b": b,
                    "cell": window["cell"],
                    "pools": window["pools"],
                    "first_frame": int(sample["source_frame_indices"][0]),
                }
            )
    remote = f"{args.output_root}/sidecar/{sequence['split']}/{sequence_id}.tar"
    digest = _sha256(shard)
    if not args.local_only:
        _put(shard, remote)
    result = {
        "sequence_id": sequence_id,
        "split": sequence["split"],
        "orig_split": sequence["orig_split"],
        "dataset_protocol": DATASET_PROTOCOL,
        "pipeline_revision": inp.pipeline_revision,
        "sidecar_path": remote,
        "sidecar_sha256": digest,
        "requested_windows": len(windows),
        "built_windows": len(built),
        "rejected": rejected,
        "windows": built,
        "alignment": accumulator.to_json(),
        "xsens_timestamp_repairs": inp.xsens.timestamp_repairs,
        "mp4_metadata_source": inp.mp4_metadata_source,
        "source_r5_sequence_success_sha256": inp.success_sha256,
    }
    if args.low_fps_repeat_frames or args.decimate_30hz_gaze:
        result["low_fps_options"] = {
            "rgb_median_interval_ns": inp.rgb_median_interval_ns,
            "repeat_frames_allowed": inp.repeat_frames_allowed,
            "max_resample_error_ns": inp.max_resample_error_ns,
            **repeats,
            "gaze_keep_every": inp.gaze.keep_every,
            "gaze_rows_used": len(inp.gaze.timestamps_ns),
        }
    state = work / "state.json"
    state.write_text(json.dumps(result, sort_keys=True) + "\n")
    if not args.local_only:
        _put(state, state_remote)
        shutil.rmtree(work)
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--windows-root", help="local directory with <sequence_id>.json window lists"
    )
    parser.add_argument(
        "--sequences", help="JSON list of {sequence_id, split, orig_split}"
    )
    parser.add_argument("--output-root")
    parser.add_argument("--work-root", default="/tmp/gaze_intent_stage_a")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--sequence-id")
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument(
        "--low-fps-repeat-frames",
        action="store_true",
        help="sequences with median RGB interval > 50 ms: nearest-frame error <= 34 ms and repeated frames allowed (adds a pipeline revision suffix)",
    )
    parser.add_argument(
        "--decimate-30hz-gaze",
        action="store_true",
        help="30 Hz personalized gaze keeps every 3rd CSV row, i.e. 10 Hz (adds a pipeline revision suffix)",
    )
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = _parser().parse_args()
    work = Path(args.work_root)
    work.mkdir(parents=True, exist_ok=True)
    args.output_root = args.output_root.rstrip("/")
    args.windows_root = args.windows_root.rstrip("/")
    sequences = json.loads(Path(args.sequences).read_text())
    if args.sequence_id:
        sequences = [s for s in sequences if s["sequence_id"] == args.sequence_id]
    if not args.local_only:
        for split in sorted({s["split"] for s in sequences}):
            _local_transfer(["mkdirs", _bucket(f"{args.output_root}/sidecar/{split}")])
        _local_transfer(["mkdirs", _bucket(f"{args.output_root}/_sequence_state")])
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {
            pool.submit(process_sequence, s, args): s["sequence_id"] for s in sequences
        }
        for done, future in enumerate(as_completed(futures), 1):
            sequence_id = futures[future]
            try:
                result = future.result()
                logger.info(
                    json.dumps(
                        {
                            "event": "sequence_complete",
                            "done": done,
                            "total": len(futures),
                            "sequence": sequence_id,
                            "built": result["built_windows"],
                            "requested": result["requested_windows"],
                            "rejected": result["rejected"],
                        }
                    )
                )
            except Exception as error:
                logger.error(
                    json.dumps(
                        {
                            "event": "sequence_failed",
                            "sequence": sequence_id,
                            "error": f"{type(error).__name__}: {error}",
                        }
                    )
                )


if __name__ == "__main__":
    main()
