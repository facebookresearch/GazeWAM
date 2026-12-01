# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Stage B of the gaze-intent Nymeria dataset: Wan2.2 latents and training shards.

Reads the Stage A sidecars (every non-video field, one tar per sequence, windows in
boundary-tick order), validates each window against the R5 tables with the latent
cache contract of ``nymeria_r5_latent_cache``, decodes the exact preview frames and
encodes them with the same Wan2.2 path (cv2 sequential decode, RGB, bicubic
antialiased 480x480, bf16 [-1, 1], float16 [48, 12, 30, 30] latents).

Shards (<= 64 samples, members sorted by boundary tick; basenames unique per root):
  {split}/random/{sequence}__random__{k}.tar          random pool (non-overlapping grid)
  {split}/cells/{cell}/{sequence}__{cell}__{k}.tar    candidate windows of one cell
A random-grid window that is also a candidate is written to both.

``--allow-repeat-frames`` (opt-in, Stage A roots built with ``--low-fps-repeat-frames``):
samples that declare ``source_frame_repeats_allowed`` may use one preview frame on
consecutive ticks; the frame is decoded once and repeated in the encoded clip.
"""

from __future__ import annotations

import argparse
import faulthandler
import fcntl
import io
import json
import logging
import multiprocessing
import os
import queue
import shutil
import tarfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from gazewam_data.latents.nymeria_r5_latent_cache import (
    _digest,
    _encode_batch,
    _path_manager,
    _read_json,
    _stage,
    _upload,
    _write_shard,
    EXPECTED_R5_MANIFEST_SHA256,
    R5SequenceContract,
    TOTAL_FRAMES,
)
from gazewam_data.local_io import LocalPathManager as PathManager

logger: logging.Logger = logging.getLogger(__name__)
CACHE_PROTOCOL = "nymeria_cosmos3_wan22_r5_441_480p16_gaze_intent_v1"
PIPELINE_REVISION = "gaze_intent_latent_v1_20261003"
STAGE_A_REVISION = "gaze_intent_stage_a_v1_20261003"
REPEAT_FRAMES_KEY = "source_frame_repeats_allowed"
REPEAT_FRAMES_REVISION_SUFFIX = "+repeat_frames"
SHARD_SAMPLES = 64
CHILD_SILENCE_S = 90 * 60
MAX_CHILD_FAILURES = 3


def _pipeline_revision(args: argparse.Namespace) -> str:
    return PIPELINE_REVISION + (
        REPEAT_FRAMES_REVISION_SUFFIX if args.allow_repeat_frames else ""
    )


def _repeats_declared(sample: dict[str, np.ndarray]) -> bool:
    return REPEAT_FRAMES_KEY in sample and bool(
        np.asarray(sample[REPEAT_FRAMES_KEY]).item()
    )


class AlignedSampleContract(R5SequenceContract):
    """The latent-cache R5 contract for frame-exact gaze samples.

    Frame, timecode, XSens/head gate, body-row and xdata checks are inherited. The
    frame-exact gaze transform replaces the per-frame gaze rows by bracket-interpolated
    values and keeps the nearest native row as ``gaze_frame_nearest_*``; that provenance
    is what is checked against the R5 gaze table here. With ``allow_repeat_frames``,
    frame rows of samples that declare ``source_frame_repeats_allowed`` need only be
    non-decreasing; every other sample keeps the strictly increasing rule.
    """

    def __init__(
        self, *args: Any, allow_repeat_frames: bool = False, **kwargs: Any
    ) -> None:
        super().__init__(*args, **kwargs)
        self._allow_repeat_frames = allow_repeat_frames
        self._sample_repeats_allowed = False

    def validate_sample(self, sample: dict[str, np.ndarray]) -> np.ndarray:
        self._sample_repeats_allowed = self._allow_repeat_frames and _repeats_declared(
            sample
        )
        return super().validate_sample(sample)

    def _frame_steps_ok(self, steps: np.ndarray) -> bool:
        if self._sample_repeats_allowed:
            return bool(np.all(steps >= 0))
        return super()._frame_steps_ok(steps)

    def _validate_gaze(self, sample: dict[str, np.ndarray]) -> None:
        if not hasattr(self, "_gaze_row_lookup"):
            source_rows = np.asarray(self.gaze["source_row_index"], dtype=np.int64)
            self._gaze_row_lookup = {int(v): i for i, v in enumerate(source_rows)}
            self._gaze_time = np.asarray(self.gaze["timestamp_device_ns"], np.int64)
        rows = np.asarray(sample["gaze_frame_nearest_source_row"], dtype=np.int64)
        index = np.asarray([self._gaze_row_lookup[int(v)] for v in rows], np.int64)
        np.testing.assert_array_equal(
            self._gaze_time[index]
            - np.asarray(sample["device_timestamps_ns"], dtype=np.int64),
            sample["gaze_frame_nearest_age_ns"],
        )


class RollingVideoDecoder:
    """Sequential cv2 decode (as the latent cache) that serves overlapping windows."""

    def __init__(
        self, path: Path, needed: set[int], allow_repeats: bool = False
    ) -> None:
        self._path = path
        self._capture = cv2.VideoCapture(str(path))
        if not self._capture.isOpened():
            raise OSError(f"cannot open preview video {path}")
        self._needed = needed
        self._allow_repeats = allow_repeats
        self._next_index = 0
        self._frames: dict[int, np.ndarray] = {}

    def close(self) -> None:
        self._capture.release()

    def read(self, indices: np.ndarray, keep_from: int) -> np.ndarray:
        wanted = [int(value) for value in indices]
        ordered = sorted(wanted) if self._allow_repeats else sorted(set(wanted))
        if wanted != ordered or not set(wanted) <= self._needed:
            raise ValueError("window frames must be sorted, unique and pre-declared")
        for index in range(self._next_index, wanted[-1] + 1):
            ok, bgr = self._capture.read()
            if not ok:
                raise OSError(f"failed decoding {self._path} at frame {index}")
            if index in self._needed:
                self._frames[index] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self._next_index = max(self._next_index, wanted[-1] + 1)
        missing = [index for index in wanted if index not in self._frames]
        if missing:
            raise ValueError(f"frame {missing[0]} was evicted; windows out of order")
        output = np.stack([self._frames[index] for index in wanted], axis=0)
        for index in [i for i in self._frames if i < keep_from]:
            del self._frames[index]
        return output


def _read_samples(path: Path) -> list[tuple[str, dict[str, np.ndarray]]]:
    samples: list[tuple[str, dict[str, np.ndarray]]] = []
    with tarfile.open(path, "r") as archive:
        members = sorted(
            (m for m in archive if m.isfile() and m.name.endswith(".npz")),
            key=lambda m: m.name,
        )
        for member in members:
            handle = archive.extractfile(member)
            if handle is None:
                raise OSError(f"cannot extract {path}/{member.name}")
            with np.load(io.BytesIO(handle.read()), allow_pickle=False) as arrays:
                samples.append(
                    (
                        member.name,
                        {k: np.asarray(arrays[k]).copy() for k in arrays.files},
                    )
                )
    return samples


def _text(value: np.ndarray) -> str:
    return str(np.asarray(value).reshape(-1)[0])


class _ShardWriter:
    def __init__(
        self,
        manager: PathManager,
        output_root: str,
        split: str,
        sequence_id: str,
        work: Path,
    ) -> None:
        self._manager = manager
        self._root = output_root.rstrip("/")
        self._split = split
        self._sequence_id = sequence_id
        self._work = work
        self._pending: dict[str, list[tuple[str, dict[str, np.ndarray]]]] = {}
        self._counts: dict[str, int] = {}
        self.records: list[dict[str, Any]] = []

    def add(self, group: str, member: str, sample: dict[str, np.ndarray]) -> None:
        self._pending.setdefault(group, []).append((member, sample))
        if len(self._pending[group]) == SHARD_SAMPLES:
            self._flush(group)

    def close(self) -> None:
        for group in list(self._pending):
            if self._pending[group]:
                self._flush(group)

    def _flush(self, group: str) -> None:
        samples = self._pending.pop(group)
        index = self._counts.get(group, 0)
        self._counts[group] = index + 1
        relative = (
            f"{self._split}/random"
            if group == "random"
            else f"{self._split}/cells/{group}"
        )
        name = f"{self._sequence_id}__{group}__{index:05d}.tar"
        local = self._work / "output" / relative / name
        _write_shard(local, samples)
        remote = f"{self._root}/{relative}/{name}"
        _upload(self._manager, local, remote)
        self.records.append(
            {
                "path": remote,
                "pool": "random" if group == "random" else "candidate",
                "cell": group,
                "samples": len(samples),
                "sha256": _digest(local),
                "sample_ids": [member[: -len(".npz")] for member, _ in samples],
            }
        )
        local.unlink()


def _finish_sample(
    sample: dict[str, np.ndarray],
    latent: np.ndarray,
    args: argparse.Namespace,
    contract: R5SequenceContract,
    vae_sha256: str,
) -> None:
    if (
        _text(sample["source_r5_root"]).rstrip("/") != args.r5_root.rstrip("/")
        or _text(sample["source_r5_manifest_sha256"]) != EXPECTED_R5_MANIFEST_SHA256
        or _text(sample["source_r5_sequence_success_sha256"]) != contract.success_sha256
    ):
        raise ValueError("sidecar R5 provenance differs from the staged R5 sequence")
    sample["video_latent"] = latent
    sample["cache_protocol"] = np.asarray(args.cache_protocol)
    sample["cache_pipeline_revision"] = np.asarray(_pipeline_revision(args))
    sample["wan22_vae_path"] = np.asarray(args.wan_vae_path)
    sample["wan22_vae_sha256"] = np.asarray(vae_sha256)


def _encode_and_write(
    samples: list[tuple[str, dict[str, np.ndarray]]],
    args: argparse.Namespace,
    contract: R5SequenceContract,
    decoder: RollingVideoDecoder,
    tokenizer: Any,
    device: torch.device,
    vae_sha256: str,
    writer: _ShardWriter,
) -> None:
    for offset in range(0, len(samples), args.encode_batch_size):
        batch = samples[offset : offset + args.encode_batch_size]
        frames: list[np.ndarray] = []
        for position, (_, sample) in enumerate(batch):
            rows = contract.validate_sample(sample)
            if not np.array_equal(rows, sample["source_r5_rgb_row_indices"]):
                raise ValueError("sidecar R5 RGB rows differ from the R5 contract")
            following = offset + position + 1
            keep_from = (
                int(samples[following][1]["source_frame_indices"][0])
                if following < len(samples)
                else 1 << 62
            )
            frames.append(decoder.read(sample["source_frame_indices"], keep_from))
        latents = _encode_batch(tokenizer, frames, device)
        for (member, sample), latent in zip(batch, latents, strict=True):
            _finish_sample(sample, latent, args, contract, vae_sha256)
            pools = [str(p) for p in sample["intent_pools"].tolist()]
            if "random" in pools:
                writer.add("random", member, sample)
            if "candidate" in pools:
                writer.add(_text(sample["intent_cell"]), member, sample)
    writer.close()


def _process_sequence(
    manager: PathManager,
    args: argparse.Namespace,
    tokenizer: Any,
    device: torch.device,
    sequence: dict[str, Any],
    rank_work: Path,
    vae_sha256: str,
) -> dict[str, Any]:
    sequence_id = str(sequence["sequence_id"])
    split = str(sequence["split"])
    root = args.output_root.rstrip("/")
    state_remote = f"{root}/_sequence_state/{sequence_id}.json"
    if manager.exists(state_remote):
        with manager.open(state_remote, "r") as handle:
            cached = json.load(handle)
        if cached.get("pipeline_revision") == _pipeline_revision(args):
            return cached
    work = rank_work / sequence_id
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    stage_a_root = args.stage_a_root.rstrip("/")
    stage_a = _read_json(
        _stage(
            manager,
            f"{stage_a_root}/_sequence_state/{sequence_id}.json",
            work / "stage_a_state.json",
        )
    )
    if (
        stage_a["pipeline_revision"] != args.stage_a_revision
        or stage_a["split"] != split
        or stage_a["sequence_id"] != sequence_id
    ):
        raise ValueError(f"Stage A state mismatch for {sequence_id}")
    sidecar = _stage(
        manager,
        str(stage_a["sidecar_path"]),
        work / "sidecar.tar",
        sha256=str(stage_a["sidecar_sha256"]),
    )
    samples = _read_samples(sidecar)
    sidecar.unlink()
    if args.max_windows > 0:
        samples = samples[: args.max_windows]
    expected_ids = [w["sample_id"] for w in stage_a["windows"]]
    if (
        args.max_windows == 0
        and [m[: -len(".npz")] for m, _ in samples] != expected_ids
    ):
        raise ValueError(f"sidecar members differ from Stage A state for {sequence_id}")
    ticks = [int(s["grid_boundary_tick"]) for _, s in samples]
    if ticks != sorted(set(ticks)):
        raise ValueError("sidecar windows are not in boundary-tick order")
    contract = AlignedSampleContract(
        manager,
        args.r5_root,
        sequence_id,
        work / "r5",
        allow_repeat_frames=args.allow_repeat_frames,
    )
    _, video_sha1 = contract.video_source()
    preview_paths = {_text(s["source_preview_rgb_path"]) for _, s in samples}
    sidecar_sha1 = {_text(s["source_video_sha1"]) for _, s in samples}
    if len(preview_paths) != 1 or sidecar_sha1 != {video_sha1}:
        raise ValueError(f"preview video provenance mismatch for {sequence_id}")
    video_remote = preview_paths.pop()
    video = _stage(manager, video_remote, work / "preview_rgb.mp4")
    if _digest(video, "sha1") != video_sha1:
        raise ValueError(f"preview RGB SHA-1 mismatch for {sequence_id}")
    needed = {int(i) for _, s in samples for i in s["source_frame_indices"]}
    decoder = RollingVideoDecoder(video, needed, allow_repeats=args.allow_repeat_frames)
    writer = _ShardWriter(manager, root, split, sequence_id, work)
    try:
        _encode_and_write(
            samples, args, contract, decoder, tokenizer, device, vae_sha256, writer
        )
    finally:
        decoder.close()
    video.unlink()
    result = {
        "cache_protocol": args.cache_protocol,
        "pipeline_revision": _pipeline_revision(args),
        "sequence_id": sequence_id,
        "split": split,
        "orig_split": str(sequence["orig_split"]),
        "windows": len(samples),
        "records": writer.records,
        "stage_a_sidecar_sha256": str(stage_a["sidecar_sha256"]),
        "source_preview_rgb_path": video_remote,
        "source_video_sha1": video_sha1,
        "source_r5_sequence_success_sha256": contract.success_sha256,
        "wan22_vae_sha256": vae_sha256,
    }
    local_state = work / "sequence_state.json"
    local_state.write_text(json.dumps(result, sort_keys=True), encoding="utf-8")
    _upload(manager, local_state, state_remote)
    shutil.rmtree(work)
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-a-root", required=True)
    parser.add_argument("--sequences", help="local JSON list")
    parser.add_argument("--r5-root", default="assets/nymeria_plus_r5_multimodal_v1")
    parser.add_argument("--wan-vae-path", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--work-root", default="/tmp/nymeria_gaze_intent_cache")
    parser.add_argument("--encode-batch-size", type=int, default=4)
    parser.add_argument("--max-sequences", type=int, default=0)
    parser.add_argument("--max-windows", type=int, default=0)
    parser.add_argument(
        "--wait-for-stage-a-hours",
        type=float,
        default=0.0,
        help="poll for missing Stage A sequence states up to this long",
    )
    parser.add_argument(
        "--allow-repeat-frames",
        action="store_true",
        help="accept samples that declare source_frame_repeats_allowed (repeated preview frames); adds a pipeline revision suffix",
    )
    parser.add_argument(
        "--stage-a-revision",
        default=STAGE_A_REVISION,
        help="required pipeline_revision of the Stage A sequence states",
    )
    parser.add_argument("--cache-protocol", default=CACHE_PROTOCOL)
    return parser


def _stage_vae_node_local(
    manager: PathManager, remote: str, work_root: Path
) -> tuple[Path, str]:
    """One download per node, serialized by a file lock instead of a collective."""
    shared = work_root / "shared"
    shared.mkdir(parents=True, exist_ok=True)
    local = shared / "Wan2.2_VAE.pth"
    digest_file = shared / "Wan2.2_VAE.pth.sha256"
    with (shared / ".vae.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not digest_file.is_file():
            _stage(manager, remote, local)
            digest_file.write_text(_digest(local), encoding="utf-8")
    return (local, digest_file.read_text(encoding="utf-8").strip())


def _child_main(
    args_dict: dict[str, Any], rank: int, world_size: int, local_rank: int, events: Any
) -> None:
    """All local file, decode and GPU work; reports progress to the supervising parent."""
    faulthandler.enable()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = argparse.Namespace(**args_dict)
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    manager = _path_manager()
    rank_work = Path(args.work_root) / f"rank_{rank:03d}"
    rank_work.mkdir(parents=True, exist_ok=True)
    vae_path, vae_sha256 = _stage_vae_node_local(
        manager, args.wan_vae_path, Path(args.work_root)
    )
    from cosmos_framework.model.vfm.tokenizers.wan2pt2_vae_4x16x16 import (
        Wan2pt2VAEInterface,
    )

    tokenizer = Wan2pt2VAEInterface(
        vae_path=str(vae_path), encode_exact_durations=[TOTAL_FRAMES]
    )
    sequences = (
        json.loads(Path(args.sequences).read_text(encoding="utf-8"))
        if args.sequences
        else []
    )
    if args.max_sequences > 0:
        sequences = sequences[: args.max_sequences]
    pending = list(sequences[rank::world_size])
    total = len(pending)
    stage_a_root = args.stage_a_root.rstrip("/")
    deadline = time.monotonic() + args.wait_for_stage_a_hours * 3600
    while pending:
        ready = [
            s
            for s in pending
            if manager.exists(f"{stage_a_root}/_sequence_state/{s['sequence_id']}.json")
        ]
        if not ready:
            if time.monotonic() > deadline:
                missing = [s["sequence_id"] for s in pending]
                raise TimeoutError(f"rank {rank}: no Stage A state for {missing}")
            events.put(("wait", len(pending)))
            time.sleep(60)
            continue
        for sequence in ready:
            events.put(("start", sequence["sequence_id"]))
            result = _process_sequence(
                manager, args, tokenizer, device, sequence, rank_work, vae_sha256
            )
            pending.remove(sequence)
            logger.info(
                "rank=%d sequence=%s windows=%d shards=%d (%d/%d)",
                rank,
                result["sequence_id"],
                result["windows"],
                len(result["records"]),
                total - len(pending),
                total,
            )
            events.put(("done", sequence["sequence_id"]))
    events.put(("finished", total))


def _watch_child(child: Any, events: Any, rank: int) -> tuple[str | None, bool]:
    """Follow the child's events until it finishes, dies, or stays silent too long.

    Returns the sequence in flight (None between sequences) and whether it finished.
    """
    current = None
    last_event = time.monotonic()
    while True:
        try:
            event = events.get(timeout=30)
        except queue.Empty:
            if not child.is_alive():
                return (current, False)
            if time.monotonic() - last_event > CHILD_SILENCE_S:
                logger.error("rank=%d child silent for %ds", rank, CHILD_SILENCE_S)
                child.kill()
                return (current, False)
            continue
        last_event = time.monotonic()
        if event[0] == "start":
            current = event[1]
        elif event[0] == "done":
            current = None
        elif event[0] == "finished":
            return (current, True)


def run() -> None:
    """Supervise one child per rank; a native crash or hang restarts only that child.

    No process group: shard assignment comes from torchrun's RANK/WORLD_SIZE and the
    only shared step (VAE staging) uses a node-local file lock. Finished sequences are
    skipped through their state files, and a retried sequence rewrites the same shard
    names with identical bytes before its state file is written.
    """
    faulthandler.enable()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = _parser().parse_args()
    if args.encode_batch_size <= 0:
        raise ValueError("encode batch size must be positive")
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    context = multiprocessing.get_context("spawn")
    crashes: dict[str, int] = {}
    while True:
        events = context.Queue()
        child = context.Process(
            target=_child_main, args=(vars(args), rank, world_size, local_rank, events)
        )
        child.start()
        current, finished = _watch_child(child, events, rank)
        child.join()
        if finished and child.exitcode == 0:
            return
        key = current or "<setup>"
        crashes[key] = crashes.get(key, 0) + 1
        logger.error(
            "rank=%d child exit %s during %s (failure %d/%d); restarting",
            rank,
            child.exitcode,
            key,
            crashes[key],
            MAX_CHILD_FAILURES,
        )
        if crashes[key] >= MAX_CHILD_FAILURES:
            raise RuntimeError(f"rank {rank}: {key} failed {crashes[key]} times")


if __name__ == "__main__":
    run()
