# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""R5 sequence contract and Wan2.2 latent encoding shared by the latent cache builder."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import shutil
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torchvision.transforms.functional as transforms_F
from gazewam_data.contracts import r5_manifest_sha256
from gazewam_data.local_io import LocalPathManager as PathManager
from torchvision.transforms import InterpolationMode

logger: logging.Logger = logging.getLogger(__name__)
EXPECTED_R5_MANIFEST_SHA256 = r5_manifest_sha256()
TOTAL_FRAMES = 45
LATENT_SHAPE = (48, 12, 30, 30)
BODY_MAX_AGE_NS = 8000000
HEAD_MAX_AGE_NS = 3000000
GAZE_MAX_AGE_NS = 20000000
RELAXED_GAZE_MAX_AGE_NS = 50000000


def _path_manager() -> PathManager:
    return PathManager()


def _digest(path: Path, algorithm: str = "sha256") -> str:
    value = hashlib.new(algorithm)
    with path.open("rb") as handle:
        while block := handle.read(32 * 1024 * 1024):
            value.update(block)
    return value.hexdigest()


def _stage(
    manager: PathManager, remote: str, local: Path, *, sha256: str | None = None
) -> Path:
    if local.is_file() and (sha256 is None or _digest(local) == sha256):
        return local
    local.parent.mkdir(parents=True, exist_ok=True)
    partial = local.with_name(f".{local.name}.partial")
    with manager.open(remote, "rb") as source, partial.open("wb") as target:
        shutil.copyfileobj(source, target, length=32 * 1024 * 1024)
    if sha256 is not None and _digest(partial) != sha256:
        raise ValueError(f"SHA-256 mismatch for {remote}")
    partial.replace(local)
    return local


def _upload(manager: PathManager, local: Path, remote: str) -> None:
    manager.mkdirs(remote.rsplit("/", 1)[0])
    with local.open("rb") as source, manager.open(remote, "wb") as target:
        shutil.copyfileobj(source, target, length=32 * 1024 * 1024)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected JSON object in {path}")
    return value


def _scalar_text(value: Any) -> str:
    return str(np.asarray(value).reshape(-1)[0])


def _artifact_map(success: dict[str, Any]) -> dict[str, dict[str, Any]]:
    artifacts = success.get("artifacts")
    if not isinstance(artifacts, list):
        raise ValueError("R5 sequence success manifest has no artifact list")
    return {
        str(item["path"]): item
        for item in artifacts
        if isinstance(item, dict) and "path" in item
    }


class R5SequenceContract:
    """Small R5 tables needed to prove every cached window's alignment."""

    def __init__(
        self, manager: PathManager, r5_root: str, sequence_id: str, work: Path
    ) -> None:
        remote = f"{r5_root.rstrip('/')}/sequences/{sequence_id}"
        success_path = _stage(
            manager, f"{remote}/_SUCCESS.json", work / "_SUCCESS.json"
        )
        self.success_sha256 = _digest(success_path)
        success = _read_json(success_path)
        if success.get("sequence_id") != sequence_id:
            raise ValueError(f"R5 sequence manifest identity mismatch: {sequence_id}")
        artifacts = _artifact_map(success)
        required = (
            "rgb_frames.parquet",
            "aligned/rgb_native_alignment.parquet",
            "body/xsens_frame_index.parquet",
            "body/xdata.npz",
            "gaze/personalized.parquet",
            "source_catalog.json",
        )
        missing = [name for name in required if name not in artifacts]
        if missing:
            raise ValueError(f"R5 sequence {sequence_id} lacks artifacts: {missing}")

        def stage(relative: str) -> Path:
            item = artifacts[relative]
            return _stage(
                manager,
                f"{remote}/{relative}",
                work / relative,
                sha256=str(item["sha256"]),
            )

        self.xdata_sha256 = str(artifacts["body/xdata.npz"]["sha256"])
        self.source_catalog = _read_json(stage("source_catalog.json"))
        self.rgb = self._table(stage("rgb_frames.parquet"))
        self.aligned = self._table(stage("aligned/rgb_native_alignment.parquet"))
        self.xsens = self._table(stage("body/xsens_frame_index.parquet"))
        self.gaze = self._table(stage("gaze/personalized.parquet"))
        rgb_rows = len(self.rgb["source_decode_index"])
        if len(self.aligned["rgb_source_decode_index"]) != rgb_rows:
            raise ValueError(f"R5 RGB/alignment row mismatch for {sequence_id}")

    @staticmethod
    def _table(path: Path) -> dict[str, np.ndarray]:
        table = pq.read_table(path)
        return {name: np.asarray(table[name]) for name in table.column_names}

    def video_source(self) -> tuple[str, str]:
        public = self.source_catalog["public_release"]
        staging = public["r5_staging"]
        artifact = public["artifacts"]["video_main_rgb"]
        remote = f"{str(staging['public_mirror_sequence_root']).rstrip('/')}/{artifact['filename']}"
        return (remote, str(artifact["sha1"]))

    def _frame_steps_ok(self, steps: np.ndarray) -> bool:
        return bool(np.all(steps > 0))

    def validate_sample(self, sample: dict[str, np.ndarray]) -> np.ndarray:
        preview_frame_indices = np.asarray(
            sample["source_frame_indices"], dtype=np.int64
        )
        if preview_frame_indices.shape != (TOTAL_FRAMES,) or not self._frame_steps_ok(
            np.diff(preview_frame_indices)
        ):
            raise ValueError(
                "preview frame indices are not 45 strictly increasing rows"
            )
        device_time = np.asarray(sample["device_timestamps_ns"], dtype=np.int64)
        r5_device_time = np.asarray(self.rgb["device_time_ns"], dtype=np.int64)
        frame_indices = np.searchsorted(r5_device_time, device_time, side="left")
        if (
            frame_indices.shape != (TOTAL_FRAMES,)
            or int(frame_indices[-1]) >= len(r5_device_time)
            or np.any(r5_device_time[frame_indices] != device_time)
            or (not self._frame_steps_ok(np.diff(frame_indices)))
        ):
            raise ValueError(
                "preview timestamps do not map exactly to 45 increasing R5 RGB rows"
            )
        np.testing.assert_array_equal(
            self.rgb["source_decode_index"][frame_indices], frame_indices
        )
        np.testing.assert_array_equal(
            self.rgb["device_time_ns"][frame_indices], device_time
        )
        np.testing.assert_array_equal(
            self.rgb["timecode_ns"][frame_indices], sample["timecode_timestamps_ns"]
        )
        for prefix, maximum in (("xsens", BODY_MAX_AGE_NS), ("head", HEAD_MAX_AGE_NS)):
            valid = np.asarray(self.aligned[f"{prefix}_valid"])[frame_indices]
            age = np.abs(
                np.asarray(self.aligned[f"{prefix}_nearest_delta_ns"])[frame_indices]
            )
            if not bool(valid.all()) or int(age.max()) > maximum:
                raise ValueError(f"R5 {prefix} gate failed for cached window")
        nearest_sorted = np.asarray(
            self.aligned["xsens_nearest_source_index"], dtype=np.int64
        )[frame_indices]
        nearest_source = np.asarray(self.xsens["source_row_index"], dtype=np.int64)[
            nearest_sorted
        ]
        np.testing.assert_array_equal(nearest_source, sample["body_source_row_nearest"])
        np.testing.assert_array_equal(
            np.asarray(self.aligned["xsens_nearest_delta_ns"])[frame_indices],
            sample["body_nearest_delta_ns"],
        )
        if _scalar_text(sample["source_xdata_sha256"]) != self.xdata_sha256:
            raise ValueError("raw body payload differs from R5 body/xdata.npz")
        self._validate_gaze(sample)
        return frame_indices

    def _validate_gaze(self, sample: dict[str, np.ndarray]) -> None:
        source_rows = np.asarray(self.gaze["source_row_index"], dtype=np.int64)
        row_lookup = {int(value): index for index, value in enumerate(source_rows)}
        selected_source = np.asarray(sample["gaze_frame_source_row"], dtype=np.int64)
        selected_index = np.asarray(
            [row_lookup[int(value)] for value in selected_source], dtype=np.int64
        )
        timestamps = np.asarray(self.gaze["timestamp_device_ns"], dtype=np.int64)
        selected_time = timestamps[selected_index]
        device_time = np.asarray(sample["device_timestamps_ns"], dtype=np.int64)
        np.testing.assert_array_equal(selected_time, sample["gaze_frame_timestamp_ns"])
        np.testing.assert_array_equal(
            selected_time - device_time, sample["gaze_frame_age_ns"]
        )
        expected_20 = np.abs(selected_time - device_time) <= GAZE_MAX_AGE_NS
        expected_50 = np.abs(selected_time - device_time) <= RELAXED_GAZE_MAX_AGE_NS
        np.testing.assert_array_equal(expected_20, sample["gaze_frame_valid_20ms"])
        np.testing.assert_array_equal(expected_50, sample["gaze_frame_valid_50ms"])
        columns = [str(value) for value in sample["gaze_numeric_columns"].tolist()]
        expected = np.column_stack(
            [
                np.asarray(self.gaze[name], dtype=np.float32)[selected_index]
                for name in columns
            ]
        )
        np.testing.assert_allclose(
            expected,
            sample["gaze_frame_numeric_values"],
            rtol=0.0,
            atol=1e-06,
            equal_nan=True,
        )


def _encode_batch(
    tokenizer: Any, videos: list[np.ndarray], device: torch.device
) -> np.ndarray:
    pixels = torch.from_numpy(np.stack(videos)).permute(0, 1, 4, 2, 3)
    batch, frames, channels, height, width = pixels.shape
    resized = transforms_F.resize(
        pixels.reshape(batch * frames, channels, height, width),
        [480, 480],
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    )
    normalized = (
        resized.reshape(batch, frames, channels, 480, 480)
        .permute(0, 2, 1, 3, 4)
        .to(device=device, dtype=torch.bfloat16)
        / 127.5
        - 1.0
    )
    with torch.no_grad():
        latent = tokenizer.encode(normalized).contiguous()
    result = latent.to(dtype=torch.float16).cpu().numpy()
    if result.shape[1:] != LATENT_SHAPE or not np.isfinite(result).all():
        raise ValueError(f"unexpected Wan2.2 latent batch: {result.shape}")
    return result


def _write_shard(path: Path, samples: list[tuple[str, dict[str, np.ndarray]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w") as archive:
        for member_name, sample in samples:
            payload = io.BytesIO()
            np.savez(payload, **sample)
            info = tarfile.TarInfo(member_name)
            info.size = payload.tell()
            payload.seek(0)
            archive.addfile(info, payload)
