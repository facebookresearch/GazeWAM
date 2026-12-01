# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations


def resolve_robolab_sample_layout(
    *,
    action_chunk_size: int,
    video_subsample_stride: int,
    use_state: bool,
    conditioning_fps: float,
) -> tuple[int, int, float, float]:
    if video_subsample_stride <= 0:
        raise ValueError("video_subsample_stride must be positive")

    video_frames = action_chunk_size // video_subsample_stride + 1
    action_rows = action_chunk_size + (1 if use_state else 0)
    vision_fps = conditioning_fps / video_subsample_stride
    return video_frames, action_rows, vision_fps, conditioning_fps
