# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Streaming reader for the Nymeria latent shards and their source preview frames.

A dataset root holds ``dataset_metadata.json`` and tar shards of per-window NPZ
files. Every window carries the cached Wan2.2 latents of its 45 frames, so only the
13 context frames needed for the gaze crops are decoded from the source preview
video, at its native resolution.
"""

from __future__ import annotations

import io
import json
import tarfile
from collections import OrderedDict
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterator

import av
import numpy as np
import torch
from cosmos_framework.data.vfm.action.transforms import ActionTransformPipeline
from gazewam_model.assets import local_file, preview_file
from gazewam_model.datasets.nymeria_pose_actions import TOTAL_FRAMES
from torch.utils.data import get_worker_info, IterableDataset

_DEFAULT_CAPTION = "first-person view of a person performing an everyday activity"
_VIDEO_DECODE_ATTEMPTS = 3


def video_latent_shape_from_metadata(metadata: dict[str, Any]) -> tuple[int, ...]:
    video_metadata = metadata.get("video", {})
    latent_shape = tuple(
        (int(value) for value in video_metadata.get("latent_shape", [48, 12, 30, 30]))
    )
    if (
        len(latent_shape) != 4
        or latent_shape[0] != 48
        or latent_shape[1] != 12
        or (latent_shape[2] <= 0)
        or (latent_shape[3] <= 0)
        or latent_shape[2] % 2
        or latent_shape[3] % 2
    ):
        raise ValueError(f"unsupported Nymeria video latent shape: {latent_shape}")
    return latent_shape


def decode_video_frames(video_path: str, indices: list[int]) -> dict[int, np.ndarray]:
    """Decode exact constant-rate frame indexes at native resolution."""
    wanted = set(indices)
    first = min(wanted)
    last = max(wanted)
    decoded: dict[int, np.ndarray] = {}
    with av.open(video_path, mode="r") as container:
        if not container.streams.video:
            raise OSError(f"video has no stream: {video_path}")
        stream = container.streams.video[0]
        frame_rate = stream.average_rate
        time_base = stream.time_base
        if frame_rate is None or time_base is None:
            raise OSError(f"video has no frame rate/time base: {video_path}")
        start_pts = int(stream.start_time or 0)
        seek_pts = start_pts + int((Fraction(first, 1) / frame_rate) / time_base)
        container.seek(seek_pts, stream=stream, backward=True, any_frame=False)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            frame_index = int(
                round(float((frame.pts - start_pts) * time_base * frame_rate))
            )
            if frame_index < first:
                continue
            if frame_index > last:
                break
            if frame_index in wanted:
                decoded[frame_index] = frame.to_ndarray(format="rgb24")
    missing = sorted(wanted - decoded.keys())
    if missing:
        error = OSError(
            f"PyAV did not decode requested frame {missing[0]} from {video_path}"
        )
        error.frame_index = missing[0]
        raise error
    return decoded


class NymeriaShardDataset(IterableDataset):
    """Stream one split's shards; subclasses turn each NPZ window into a sample."""

    def __init__(
        self,
        root: str,
        *,
        split: str,
        transform: ActionTransformPipeline,
        resolution: str | int = "480",
        seed: int = 42,
        max_shards: int | None = None,
        frame_cache_size: int = 128,
        video_cache_size: int = 1,
    ) -> None:
        super().__init__()
        self.root = root.rstrip("/")
        self.split = split
        self.transform = transform
        self.resolution = resolution
        self._seed = int(seed)
        self._frame_cache_size = int(frame_cache_size)
        self._video_cache_size = int(video_cache_size)
        if self._frame_cache_size < 1 or self._video_cache_size < 1:
            raise ValueError("Nymeria video cache sizes must be positive")
        metadata_path = local_file(f"{self.root}/dataset_metadata.json")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.latent_shape = video_latent_shape_from_metadata(metadata)
        records: list[tuple[str, int]] = []
        sample_count = 0
        for sequence in metadata.get("sequences", []):
            if sequence.get("split") != split:
                continue
            for record in sequence.get("records", []):
                records.append((str(record["path"]), int(record["samples"])))
                sample_count += int(record["samples"])
        if max_shards is not None:
            records = records[: int(max_shards)]
            sample_count = sum((count for _, count in records))
        if not records:
            raise ValueError(f"no Nymeria shards for split={split!r}")
        self.records = records
        self._sample_count = sample_count
        self._frame_caches: OrderedDict[str, OrderedDict[int, np.ndarray]] = (
            OrderedDict()
        )
        # Set by RankPartitionedDataLoader to the ranks reading this dataset.
        self.shard_world_size = 1
        self.shard_rank = 0

    def __len__(self) -> int:
        return max(1, self._sample_count)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        worker = get_worker_info()
        worker_id = worker.id if worker is not None else 0
        num_workers = worker.num_workers if worker is not None else 1
        partition = int(self.shard_rank) * num_workers + worker_id
        partitions = max(1, int(self.shard_world_size) * num_workers)
        epoch = 0
        while True:
            generator = torch.Generator().manual_seed(self._seed + epoch)
            order = torch.randperm(len(self.records), generator=generator).tolist()
            assigned = order[partition::partitions]
            if not assigned:
                raise RuntimeError(
                    f"Nymeria has {len(order)} shards for {partitions} partitions"
                )
            for index in assigned:
                yield from self._iter_shard(self.records[index][0])
            epoch += 1

    def _iter_shard(self, source: str) -> Iterator[dict[str, Any]]:
        with tarfile.open(self.stage_shard(source), "r") as archive:
            members = sorted(
                (member for member in archive if member.name.endswith(".npz")),
                key=lambda member: member.name,
            )
            for member in members:
                extracted = archive.extractfile(member)
                if extracted is None:
                    raise ValueError(f"cannot read {source}/{member.name}")
                with np.load(
                    io.BytesIO(extracted.read()), allow_pickle=False
                ) as arrays:
                    sample = self.build_sample(arrays)
                yield self.transform(sample, self.resolution)

    def stage_shard(self, source: str) -> Path:
        path = Path(source)
        return path if path.is_absolute() else Path(self.root) / source

    def build_sample(self, arrays: Any) -> dict[str, Any]:
        raise NotImplementedError

    def _build_sample_payload(self, arrays: Any, action: np.ndarray) -> dict[str, Any]:
        if "video_latent" not in arrays:
            raise ValueError("Nymeria cache sample has no video_latent")
        latent = np.asarray(arrays["video_latent"], dtype=np.float16)
        if latent.shape != self.latent_shape or not np.isfinite(latent).all():
            raise ValueError(f"unexpected Wan2.2 latent shape/value: {latent.shape}")
        return {
            "ai_caption": _DEFAULT_CAPTION,
            "action": torch.from_numpy(action),
            "conditioning_fps": torch.tensor(16.0, dtype=torch.float32),
            "conditioning_fps_action": torch.tensor(16.0, dtype=torch.float32),
            "mode": "policy",
            "domain_id": torch.tensor(0, dtype=torch.long),
            "viewpoint": "ego_view",
            # The transform needs only T/H/W to build the text metadata and the
            # sequence plan; the model consumes ``video_latent`` directly.
            "video": torch.empty((3, TOTAL_FRAMES, 1, 1), dtype=torch.uint8),
            "video_latent": torch.from_numpy(latent),
        }

    def _decode_video(self, source: str, indices: np.ndarray) -> np.ndarray:
        key = str(preview_file(source))
        cache = self._frame_caches.get(key)
        if cache is None:
            while len(self._frame_caches) >= self._video_cache_size:
                self._frame_caches.popitem(last=False)
            cache = OrderedDict()
            self._frame_caches[key] = cache
        else:
            self._frame_caches.move_to_end(key)
        requested = {
            int(index): cache[int(index)] for index in indices if int(index) in cache
        }
        missing = [int(index) for index in indices if int(index) not in cache]
        if missing:
            failed_frame = min(missing)
            decoded: dict[int, np.ndarray] | None = None
            last_error: Exception | None = None
            for _attempt in range(_VIDEO_DECODE_ATTEMPTS):
                try:
                    decoded = decode_video_frames(key, missing)
                    break
                except Exception as error:
                    last_error = error
                    failed_frame = int(getattr(error, "frame_index", failed_frame))
            if decoded is None:
                raise OSError(
                    f"failed decoding {source} at frame {failed_frame} after {_VIDEO_DECODE_ATTEMPTS} fresh PyAV attempts"
                ) from last_error
            requested.update(decoded)
            for frame_index, rgb in decoded.items():
                cache[frame_index] = rgb
                cache.move_to_end(frame_index)
                while len(cache) > self._frame_cache_size:
                    cache.popitem(last=False)
        frames = [requested[int(index)] for index in indices]
        return np.stack(frames, axis=0).astype(np.uint8, copy=False)
