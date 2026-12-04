# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
#
# [LOCAL PATCH] An easy_io video handler backed by OpenCV (cv2) instead of
# imageio/ffmpeg, so video read/write works on hosts that have no ffmpeg/ffprobe
# binary on PATH. Registered for all video extensions in
# registry_utils.py (replacing ImageioVideoHandler).
# Copyright (c) Meta Platforms, Inc. and affiliates.

import tempfile
from typing import Any, Dict, IO, Tuple

import cv2
import numpy as np
import torch
from cosmos_framework.utils import log
from cosmos_framework.utils.easy_io.handlers.base import BaseFileHandler


class OpenCVVideoHandler(BaseFileHandler):
    """Video handler using OpenCV, which doesn't require ffmpeg binary."""

    str_like = False

    # Codec mappings for different formats
    CODEC_MAP = {
        "mp4": "mp4v",
        "avi": "XVID",
        "mov": "mp4v",
        "webm": "VP80",
        "mkv": "X264",
    }

    def load_from_fileobj(
        self, file: IO[bytes], format: str = "mp4", mode: str = "rgb", **kwargs
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Load video from a file-like object using OpenCV.

        Parameters:
            file (IO[bytes]): A file-like object containing video data.
            format (str): Format of the video file (default 'mp4').
            mode (str): Color mode of the video, 'rgb' or 'gray' (default 'rgb').

        Returns:
            tuple: A tuple containing an array of video frames and metadata about the video.
        """
        # OpenCV requires a file path, so write to a temp file
        with tempfile.NamedTemporaryFile(suffix=f".{format}", delete=True) as tmp:
            file.seek(0)
            tmp.write(file.read())
            tmp.flush()

            cap = cv2.VideoCapture(tmp.name)
            if not cap.isOpened():
                raise RuntimeError("Failed to open video file")

            frames = []
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                # OpenCV reads in BGR, convert to RGB
                if mode == "rgb":
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                elif mode == "gray":
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    frame = np.expand_dims(frame, axis=2)
                frames.append(frame)

            metadata = {
                "fps": cap.get(cv2.CAP_PROP_FPS),
                "nframes": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                "size": (
                    int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                ),
                "codec": "opencv",
            }
            cap.release()

            return np.array(frames), metadata

    def dump_to_fileobj(
        self,
        obj: np.ndarray | torch.Tensor,
        file: IO[bytes],
        format: str = "mp4",  # pylint: disable=redefined-builtin
        fps: int = 17,
        quality: int = 5,
        codec: str | None = None,
        **kwargs,
    ):
        """
        Save an array of video frames to a file-like object using OpenCV.

        Parameters:
            obj (Union[np.ndarray, torch.Tensor]): An array of frames (T, H, W, C) to be saved as video.
            file (IO[bytes]): A file-like object to which the video data will be written.
            format (str): Format of the video file (default 'mp4').
            fps (int): Frames per second of the output video (default 17).
            quality (int): Quality of the video (0-10, default 5). Not used by OpenCV.
            codec (str): Video codec to use. If None, will be chosen based on format.
        """
        if isinstance(obj, torch.Tensor):
            assert obj.dtype == torch.uint8, "Tensor must be of type uint8"
            obj = obj.cpu().numpy()

        if obj.ndim != 4:
            raise ValueError(f"Expected 4D array (T, H, W, C), got {obj.ndim}D")

        num_frames, height, width, channels = obj.shape

        # Determine codec
        if codec is None:
            codec = self.CODEC_MAP.get(format.lower(), "mp4v")
        fourcc = cv2.VideoWriter_fourcc(*codec)

        # OpenCV requires a file path, so write to temp file then copy to file object
        with tempfile.NamedTemporaryFile(suffix=f".{format}", delete=True) as tmp:
            is_color = channels == 3
            writer = cv2.VideoWriter(tmp.name, fourcc, fps, (width, height), is_color)

            if not writer.isOpened():
                raise RuntimeError(
                    f"Failed to open VideoWriter with codec '{codec}'. "
                    f"Try a different format or ensure OpenCV was built with codec support."
                )

            try:
                for frame in obj:
                    # Convert RGB to BGR for OpenCV
                    if channels == 3:
                        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    elif channels == 1:
                        frame = frame.squeeze(axis=2)
                    writer.write(frame)
            finally:
                writer.release()

            # Read the temp file and write to the file object
            with open(tmp.name, "rb") as f:
                file.write(f.read())

        log.debug(
            f"Saved video with OpenCV: {num_frames} frames, {width}x{height}, {fps} fps, codec={codec}"
        )

    def dump_to_str(self, obj, **kwargs):
        raise NotImplementedError("Video cannot be dumped to string")
