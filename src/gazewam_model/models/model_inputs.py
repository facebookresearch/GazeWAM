# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Batch helpers for the GazeWAM model: cached latents and reasoner prompts."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from cosmos_framework.data.vfm.sequence_packing import (
    compute_text_split_length,
    PackedSequence,
)


def batch_tensor(value: Any, sample_ndim: int) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        if value.ndim == sample_ndim:
            return value.unsqueeze(0)
        if value.ndim == sample_ndim + 1:
            return value
        raise ValueError(
            f"expected a {sample_ndim}D sample or batched tensor, got {value.ndim}D"
        )
    if isinstance(value, list) and all(
        isinstance(item, torch.Tensor) for item in value
    ):
        if all(item.ndim == sample_ndim for item in value):
            return torch.stack(value)
        if all(item.ndim == sample_ndim + 1 for item in value):
            return torch.cat(value, dim=0)
        raise ValueError(
            f"unexpected tensor ranks for batched value: {[item.ndim for item in value]}"
        )
    raise TypeError(f"expected a tensor batch, got {type(value).__name__}")


def precomputed_video_latent_batch(value: Any) -> list[torch.Tensor]:
    """Normalize collated cached Wan latents to one ``[1,C,T,H,W]`` per sample."""
    tensors: list[torch.Tensor]
    if isinstance(value, torch.Tensor):
        if value.ndim == 4:
            tensors = [value.unsqueeze(0)]
        elif value.ndim == 5:
            tensors = [value[index : index + 1] for index in range(value.shape[0])]
        else:
            raise ValueError(f"unexpected video latent rank: {value.ndim}")
    elif isinstance(value, list):
        tensors = []
        for item in value:
            if isinstance(item, list) and len(item) == 1:
                item = item[0]
            if not isinstance(item, torch.Tensor):
                raise TypeError("video latent batch must contain tensors")
            if item.ndim == 4:
                item = item.unsqueeze(0)
            if item.ndim != 5 or item.shape[0] != 1:
                raise ValueError(
                    f"expected cached latent [1,C,T,H,W], got {tuple(item.shape)}"
                )
            tensors.append(item)
    else:
        raise TypeError(f"expected cached video latents, got {type(value).__name__}")
    if not tensors:
        raise ValueError("cached video latent batch is empty")
    return tensors


@contextmanager
def disable_cached_latent_spatial_crop(
    data_batch: dict[str, Any],
) -> Iterator[None]:
    """Prevent placeholder pixel dimensions from cropping cached Wan latents.

    Nymeria cache samples carry a 1x1 uint8 placeholder under ``video`` because
    the real 480x480 clip is already represented by ``video_latent``.  The stock
    model interprets the transform's ``image_size`` as a padding boundary and
    would therefore crop a valid 30x30 cached latent to 1x1.  Hide only that
    field while the stock data path consumes the cached latent, then restore it
    for resolution-dependent training logic.
    """
    missing = object()
    image_size = data_batch.pop("image_size", missing)
    try:
        yield
    finally:
        if image_size is not missing:
            data_batch["image_size"] = image_size


def validate_cached_video_latent_shapes(
    expected: list[torch.Tensor], actual: list[torch.Tensor]
) -> None:
    expected_shapes = [tuple(value.shape) for value in expected]
    actual_shapes = [tuple(value.shape) for value in actual]
    if actual_shapes != expected_shapes:
        raise ValueError(
            "cached video latent shape changed inside the stock data path: "
            f"expected={expected_shapes}, actual={actual_shapes}"
        )


def single_generated_video_latent(
    value: torch.Tensor, target_latent: torch.Tensor
) -> torch.Tensor:
    """Normalize one generated sample to CxTxHxW and validate every dimension.

    The stock Cosmos inference API keeps a singleton batch dimension inside each
    item of ``generated[\"vision\"]``; this validates that representation
    explicitly before returning the equivalent 4-D sample.
    """
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"generated video latent must be a tensor, got {type(value)}")
    if target_latent.ndim != 4:
        raise ValueError(
            f"target video latent must be CxTxHxW, got {tuple(target_latent.shape)}"
        )
    if value.ndim == 5:
        if value.shape[0] != 1:
            raise ValueError(
                "generated video latent has a non-singleton batch dimension: "
                f"{tuple(value.shape)}"
            )
        value = value[0]
    if value.shape != target_latent.shape:
        raise ValueError(
            "generated video latent shape changed before stock Wan VAE decode: "
            f"target={tuple(target_latent.shape)} generated={tuple(value.shape)}"
        )
    return value


def prompt_sequence_indexes(
    packed_sequence: PackedSequence,
    prompt_ids: list[list[int]],
    special_tokens: dict[str, int],
) -> list[torch.Tensor]:
    """Return packed UND indexes corresponding to native Qwen prompt tokens."""
    indexes = packed_sequence.text_indexes
    text_ids = packed_sequence.text_ids
    if not isinstance(indexes, torch.Tensor) or not isinstance(text_ids, torch.Tensor):
        raise TypeError("packed text indexes and IDs must be tensors")
    prefix = int("bos_token_id" in special_tokens)
    cursor = 0
    result: list[torch.Tensor] = []
    for ids in prompt_ids:
        split_length = compute_text_split_length(
            len(ids), special_tokens, has_generation=True
        )
        selected = indexes[cursor + prefix : cursor + prefix + len(ids)]
        observed = text_ids[cursor + prefix : cursor + prefix + len(ids)]
        expected = torch.tensor(ids, dtype=observed.dtype, device=observed.device)
        if not torch.equal(observed, expected):
            raise ValueError("packed text IDs do not preserve the Qwen prompt")
        result.append(selected)
        cursor += split_length
    if cursor != indexes.numel():
        raise ValueError(
            f"text packing consumed {cursor} indexes, expected {indexes.numel()}"
        )
    return result


def pad_prompt_ids(
    prompt_ids: list[list[int]], pad_token_id: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad variable chat prompts for one batched Qwen vision pass."""
    if not prompt_ids:
        raise ValueError("at least one prompt is required")
    maximum = max(len(ids) for ids in prompt_ids)
    ids_tensor = torch.full((len(prompt_ids), maximum), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(prompt_ids), maximum), dtype=torch.long)
    for index, ids in enumerate(prompt_ids):
        length = len(ids)
        ids_tensor[index, :length] = torch.tensor(ids, dtype=torch.long)
        attention_mask[index, :length] = 1
    return ids_tensor, attention_mask


def inference_prompt_id_batches(
    data_batch: dict[str, Any],
) -> tuple[list[list[int]], list[list[int]]]:
    """Read the two native multimodal Qwen prompts used by inference CFG."""
    if "gaze_roi_uncond_text_token_ids" not in data_batch:
        raise ValueError(
            "inference requires gaze_roi_uncond_text_token_ids so both "
            "classifier-free guidance branches preserve the 13 image blocks"
        )

    def normalize(value: Any) -> list[list[int]]:
        if isinstance(value, torch.Tensor):
            tensors = [value] if value.ndim == 1 else list(value)
        elif isinstance(value, list):
            tensors = []
            for item in value:
                tensors.extend(item if isinstance(item, list) else [item])
        else:
            raise TypeError(
                f"expected prompt IDs as tensor/list, got {type(value).__name__}"
            )
        result: list[list[int]] = []
        for tensor in tensors:
            if not isinstance(tensor, torch.Tensor):
                raise TypeError("prompt ID batches must contain tensors")
            if tensor.ndim == 2 and tensor.shape[0] == 1:
                tensor = tensor.squeeze(0)
            if tensor.ndim != 1:
                raise ValueError(
                    f"expected one-dimensional prompt IDs, got {tuple(tensor.shape)}"
                )
            result.append(tensor.tolist())
        return result

    return normalize(data_batch["text_token_ids"]), normalize(
        data_batch["gaze_roi_uncond_text_token_ids"]
    )
