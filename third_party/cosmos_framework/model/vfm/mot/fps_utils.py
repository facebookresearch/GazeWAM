# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Resolve per-batch conditioning FPS for vision vs action mRoPE (Y' decouple).

The action-policy framerate/subsampling ablation feeds the VIDEO at an effective
(subsampled) rate ``conditioning_fps = native_fps / stride`` while the action stream
stays DENSE at the native rate. The two modalities therefore need different fps for
mRoPE fps-modulation: vision reads ``conditioning_fps``; action reads
``conditioning_fps_action`` when present, else falls back to ``conditioning_fps``
(baseline data / older checkpoints, where it equals the native rate at stride 1).
"""

from __future__ import annotations

from typing import Any

import torch


def _batch_fps_tensor(value: Any, tensor_kwargs: dict) -> torch.Tensor | None:
    """Normalize a batch fps entry (tensor or list-of-scalar-tensors) to ``(B,)``."""
    if value is None:
        return None
    if isinstance(value, list):
        value = torch.stack(value).flatten()  # list of scalar tensors -> (B,)
    return value.to(**tensor_kwargs)


def resolve_conditioning_fps(
    data_batch: dict, tensor_kwargs: dict
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Return ``(fps_vision, fps_action)`` from ``data_batch``.

    ``fps_vision`` is the (possibly subsampled) video rate from ``conditioning_fps``.
    ``fps_action`` is the native action rate from ``conditioning_fps_action`` when
    present, else ``conditioning_fps`` (back-compat: the two are equal at stride 1).
    """
    fps_vision_raw = data_batch.get("conditioning_fps", None)
    fps_action_raw = data_batch.get("conditioning_fps_action", None)
    if fps_action_raw is None:
        fps_action_raw = fps_vision_raw
    return (
        _batch_fps_tensor(fps_vision_raw, tensor_kwargs),
        _batch_fps_tensor(fps_action_raw, tensor_kwargs),
    )
