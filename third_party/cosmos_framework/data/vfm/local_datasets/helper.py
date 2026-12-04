# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Shared helpers for local datasets (S3, video decoding, aspect ratio)."""

import io
import subprocess
import time
from collections.abc import Generator
from pathlib import Path
from typing import Any

import numpy as np
from boto3.s3.transfer import TransferConfig
from botocore.config import Config
from cosmos_framework.utils import log

client_config = Config(
    response_checksum_validation="when_required",
    request_checksum_calculation="when_required",
    connect_timeout=10,
    read_timeout=5,
)
transfer_config = TransferConfig(
    use_threads=True, max_concurrency=8, multipart_chunksize=8 * 1024 * 1024
)


def parse_s3_url(s3_url: str) -> tuple[str, str]:
    s3_url = s3_url.removeprefix("s3://")
    bucket, key = s3_url.split("/", 1)
    return bucket, key


def download_from_s3(s3_client: Any, s3_url: str, max_tries: int = 20) -> bytes | None:
    """Download a file from S3."""
    if not s3_url.startswith("s3://"):
        return Path(s3_url).read_bytes()
    tries = 0
    while True:
        tries += 1
        try:
            bucket, key = parse_s3_url(s3_url)
            buffer = io.BytesIO()
            s3_client.download_fileobj(
                Bucket=bucket, Key=key, Fileobj=buffer, Config=transfer_config
            )
            data = buffer.getvalue()
            return data
        except Exception as e:
            log.error(f"Error downloading from S3 (try {tries}): {e}\n{s3_url}")
        if tries >= max_tries:
            return None
        time.sleep(1)


def get_video_metadata(video_path: str) -> dict:
    """
    Get video metadata using OpenCV (cv2).

    [LOCAL PATCH] Was an ffprobe subprocess; cv2 reads metadata via its bundled
    libav with no external ffprobe/ffmpeg binary on PATH.

    Args:
        video_path: Path to the video file

    Returns:
        Dictionary containing width, height, fps, and total_frames
    """
    import cv2

    cap = cv2.VideoCapture(video_path)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"cv2 could not open video: {video_path}")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        video_fps = float(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    return dict(width=width, height=height, fps=video_fps, total_frames=total_frames)


def ffmpeg_decode_video(
    video_path: str, scale_hw: tuple[int, int] | None = None, num_threads: int = 1
) -> Generator[np.ndarray, None, None]:
    """
    Decode video frames using OpenCV (cv2) and yield HWC uint8 RGB frames.

    [LOCAL PATCH] Was an ffmpeg subprocess; cv2.VideoCapture decodes via its
    bundled libav with no external ffmpeg/ffprobe binary on PATH.
    ``num_threads`` is accepted for signature compatibility (cv2 manages its own
    decode threads).

    Args:
        video_path: Path to the video file
        scale_hw: (height, width) to scale each frame to (default: None = native)

    Yields:
        np.ndarray: HWC uint8 RGB frames
    """
    import cv2

    cap = cv2.VideoCapture(video_path)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"cv2 could not open video: {video_path}")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            # cv2 decodes BGR; convert to RGB to match the prior ffmpeg rgb24 output.
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if scale_hw is not None:
                out_height, out_width = scale_hw
                # cv2.resize dsize is (width, height); INTER_CUBIC ~ the prior
                # ffmpeg "bicubic" sws_flags.
                frame = cv2.resize(
                    frame, (out_width, out_height), interpolation=cv2.INTER_CUBIC
                )
            yield np.ascontiguousarray(frame, dtype=np.uint8)
    finally:
        cap.release()


def get_aspect_ratio(width: int, height: int) -> str:
    """Compute aspect ratio bucket from width and height."""
    ratio = width / height

    if ratio < 0.65:
        return "9,16"  # 0.5625
    elif ratio < 0.88:
        return "3,4"  # 0.75
    elif ratio < 1.16:
        return "1,1"  # 1.0
    elif ratio < 1.55:
        return "4,3"  # 1.3333
    else:
        return "16,9"  # 1.7778


def save_video_frames_to_mp4(
    frames: np.ndarray | Any,
    output_path: str,
    fps: float = 24.0,
    overlay_frame_id: bool = False,
    fps_to_show: float | None = None,
) -> None:
    """Encode video frames to MP4 using FFmpeg.

    Args:
        frames: Video frames as numpy (T, H, W, 3) or torch tensor (C, T, H, W), uint8.
        output_path: Path for the output .mp4 file.
        fps: Output video frame rate.
        overlay_frame_id: If True, draw frame index (0, 1, ...) on each frame via FFmpeg drawtext.
        fps_to_show: If provided, draw the FPS value on the video instead of the actual FPS.
    """
    cpu_fn = getattr(frames, "cpu", None)
    if callable(cpu_fn):
        frames = cpu_fn().numpy()  # type: ignore[union-attr]
    frames = np.asarray(frames, dtype=np.uint8)
    if frames.ndim == 4 and frames.shape[0] == 3:
        # CTHW -> THWC
        frames = np.transpose(frames, (1, 2, 3, 0))
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError("frames must be (T, H, W, 3) or (C, T, H, W) uint8")
    t, h, w, _ = frames.shape
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
    ]
    if overlay_frame_id:
        # %{n} = frame index (0-based); add fps and resolution as literal text
        drawtext_frame = "drawtext=text='%{n}':x=10:y=10:fontsize=24:fontcolor=white:box=1:boxcolor=black@0.6"
        drawtext_fps = f"drawtext=text='fps: {fps_to_show or fps}':x=10:y=40:fontsize=24:fontcolor=white:box=1:boxcolor=black@0.6"
        drawtext_res = f"drawtext=text='{w}x{h}':x=10:y=70:fontsize=24:fontcolor=white:box=1:boxcolor=black@0.6"
        cmd += ["-vf", ",".join([drawtext_frame, drawtext_fps, drawtext_res])]
    cmd += [
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        output_path,
    ]
    process = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    _, stderr = process.communicate(input=frames.tobytes())
    if process.returncode != 0:
        log.error(f"FFmpeg failed: {stderr.decode()}")
        raise RuntimeError(f"FFmpeg exited with {process.returncode}")
