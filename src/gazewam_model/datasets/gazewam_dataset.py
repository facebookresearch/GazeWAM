# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""GazeWAM samples: cached video latents, action rows, gaze crops and gaze tokens.

A window has 45 frames at 16 FPS: 13 context frames (0.75 s) and 32 future frames
(2 s). Each sample holds

* ``video_latent``: the cached Wan2.2 latents of the window (4 context latent
  frames);
* ``action``: 57 rows of 29 channels. Rows 0:44 are the transitions between
  consecutive frames: channels 0:27 are the head and wrist poses
  (``nymeria_pose_actions``) and 27:29 the gaze yaw / pitch in CPF, a target in
  the 32 future rows and empty in the 12 context rows. Rows 44:57 are clean
  all-zero rows, one per context frame, whose embeddings the model replaces with
  the 13 gaze tokens;
* the reasoner prompt: the caption, the 13 gaze-centered crops of the context
  frames and the intent question, as Qwen3-VL token IDs and image inputs;
* ``gaze_roi_metadata`` / ``gaze_roi_valid``: the per-context-frame gaze metadata
  and validity read by the gaze tokens and the crops.

Actions are standardized with fixed train statistics. Future gaze rows without a
valid measurement are excluded from the loss via ``gaze_target_valid``.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
import torch
from cosmos_framework.data.vfm.action.transforms import ActionTransformPipeline
from gazewam_model.datasets.nymeria_gaze_crops import (
    build_gaze_roi_metadata,
    extract_gaze_roi,
    GAZE_ROI_SIZE,
    GAZE_ROI_TOKENS_PER_FRAME,
)
from gazewam_model.datasets.nymeria_pose_actions import (
    build_pose_actions,
    CONTEXT_ACTIONS,
    CONTEXT_FRAMES,
    TOTAL_ACTIONS,
    TOTAL_FRAMES,
)
from gazewam_model.datasets.nymeria_shards import NymeriaShardDataset

POSE_ACTION_DIM = 27
ACTION_DIM = 29
MODEL_ACTION_DIM = 64
GAZE_CHANNELS = slice(27, 29)
ACTION_ROWS = TOTAL_ACTIONS
GAZE_TOKEN_ROWS = CONTEXT_FRAMES
ACTION_ROWS_WITH_GAZE_TOKENS = ACTION_ROWS + GAZE_TOKEN_ROWS
CONTEXT_LATENT_FRAMES = 1 + (CONTEXT_FRAMES - 1) // 4
SAME_TRIGGER_TOLERANCE_NS = 1_000_000
# Windows from ~15 FPS recordings may repeat a preview frame on consecutive ticks.
REPEAT_FRAMES_KEY = "source_frame_repeats_allowed"

# Train statistics from 60 random train shards (156,200 rows); gaze statistics use
# the 151,060 rows with valid gaze.
ACTION_MEAN = np.asarray(
    [
        0.12055, 0.00045, 0.044905, 0.998464, 0.000121, -0.001004, -0.000127,
        0.998484, 1.8e-05, 0.309171, 0.11442, -0.367992, 0.140443, 0.100542,
        0.596973, 0.632677, -0.153692, -0.148096, 0.332402, -0.127299,
        -0.341934, 0.085084, 0.00206, 0.617269, -0.678742, -0.09449, 0.109818,
        -0.006156, -0.377876,
    ],
    dtype=np.float64,
)  # fmt: skip
ACTION_STD = np.asarray(
    [
        0.345356, 0.256479, 0.175835, 0.005905, 0.049952, 0.023195, 0.049937,
        0.006043, 0.022369, 0.183717, 0.120933, 0.185958, 0.493876, 0.511079,
        0.32966, 0.333226, 0.387385, 0.54135, 0.180488, 0.122808, 0.185174,
        0.494834, 0.511633, 0.324201, 0.320623, 0.387338, 0.515258, 0.20204,
        0.207396,
    ],
    dtype=np.float64,
)  # fmt: skip

REASONER_ROI_PREFIX = "Gaze-centered views of the last 0.75 seconds, oldest to newest:"
REASONER_INTENT_QUESTION = (
    "In the next 2 seconds, will the wearer reach for or use what they are "
    "looking at, or only look at it?"
)


def normalize_actions(raw: np.ndarray) -> np.ndarray:
    return (np.asarray(raw, np.float64) - ACTION_MEAN) / ACTION_STD


def denormalize_actions(normalized: np.ndarray) -> np.ndarray:
    return np.asarray(normalized, np.float64) * ACTION_STD + ACTION_MEAN


def aligned_gaze(arrays: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return per-frame gaze (yaw, pitch) in CPF [45,2] and its validity [45].

    A frame is valid with a finite measurement within 50 ms; context frames also
    need a causal gaze time (the same-trigger sample at the boundary is allowed).
    """
    columns = [str(c) for c in np.asarray(arrays["gaze_numeric_columns"]).tolist()]
    values = np.asarray(arrays["gaze_frame_numeric_values"], dtype=np.float64)
    if values.shape[0] != TOTAL_FRAMES:
        raise ValueError("gaze values must contain exactly 45 frame rows")
    yaw = 0.5 * (
        values[:, columns.index("left_yaw_rads_cpf")]
        + values[:, columns.index("right_yaw_rads_cpf")]
    )
    pitch = values[:, columns.index("pitch_rads_cpf")]
    depth = values[:, columns.index("depth_m")]
    valid = np.asarray(arrays["gaze_frame_valid_50ms"], dtype=np.bool_).copy()
    valid &= np.isfinite(yaw) & np.isfinite(pitch) & np.isfinite(depth)
    boundary = int(np.asarray(arrays["prediction_boundary_device_time_ns"]).item())
    effective = np.asarray(arrays["gaze_frame_timestamp_ns"], dtype=np.int64)
    valid[:CONTEXT_FRAMES] &= (
        effective[:CONTEXT_FRAMES] <= boundary + SAME_TRIGGER_TOLERANCE_NS
    )
    return np.stack([yaw, pitch], axis=-1), valid


def context_gaze_valid(arrays: Any) -> np.ndarray:
    """Causal per-frame gaze validity [13] for the context frames."""
    return aligned_gaze(arrays)[1][:CONTEXT_FRAMES]


def frame_repeats_allowed(arrays: Any) -> bool:
    names = arrays.files if hasattr(arrays, "files") else arrays
    return REPEAT_FRAMES_KEY in names and bool(
        np.asarray(arrays[REPEAT_FRAMES_KEY]).item()
    )


def build_action_rows(arrays: Any) -> tuple[np.ndarray, np.ndarray]:
    """Build normalized [57,29] action rows and the [57] future gaze-target mask."""
    pose, _ = build_pose_actions(
        arrays["body_translation_m"],
        arrays["body_quaternion_wxyz"],
        arrays["body_joint_valid"],
    )
    gaze, gaze_valid = aligned_gaze(arrays)
    row_gaze, row_valid = gaze[1:], gaze_valid[1:]
    normalized = normalize_actions(np.concatenate([pose, row_gaze], axis=-1))
    action = np.zeros((ACTION_ROWS_WITH_GAZE_TOKENS, ACTION_DIM), dtype=np.float32)
    action[:ACTION_ROWS, :POSE_ACTION_DIM] = normalized[:, :POSE_ACTION_DIM]
    future = slice(CONTEXT_ACTIONS, ACTION_ROWS)
    action[future, GAZE_CHANNELS] = np.where(
        row_valid[future, None], normalized[future, GAZE_CHANNELS], 0.0
    )
    target_valid = np.zeros(ACTION_ROWS_WITH_GAZE_TOKENS, dtype=np.bool_)
    target_valid[future] = row_valid[future]
    return action, target_valid


def action_loss_masks(
    target_valid: torch.Tensor, rows: int, action_dim: int
) -> list[torch.Tensor]:
    """Per-sample [rows, action_dim] loss masks; gaze columns follow target validity."""
    if target_valid.ndim != 2 or target_valid.shape[1] != rows:
        raise ValueError(
            f"expected gaze_target_valid [B,{rows}], got {tuple(target_valid.shape)}"
        )
    masks = []
    for valid in target_valid:
        mask = torch.ones(rows, action_dim, dtype=torch.float32, device=valid.device)
        mask[:, GAZE_CHANNELS] = valid.to(torch.float32).unsqueeze(-1)
        masks.append(mask)
    return masks


def configure_sequence_plan(sequence_plan: Any) -> Any:
    """Keep the context latents, the 12 context actions and the 13 gaze-token rows clean."""
    sequence_plan.condition_frame_indexes_vision = list(range(CONTEXT_LATENT_FRAMES))
    sequence_plan.condition_frame_indexes_action = [
        *range(CONTEXT_ACTIONS),
        *range(ACTION_ROWS, ACTION_ROWS_WITH_GAZE_TOKENS),
    ]
    sequence_plan.action_start_frame_offset = 1
    return sequence_plan


def reasoner_messages(images: torch.Tensor, caption: str) -> list[dict[str, Any]]:
    """One user turn: the caption (absent when CFG drops it), 13 crops, the question."""
    if images.shape != (CONTEXT_FRAMES, 3, GAZE_ROI_SIZE, GAZE_ROI_SIZE):
        raise ValueError(f"unexpected gaze ROI image shape: {tuple(images.shape)}")
    content: list[dict[str, Any]] = []
    if caption:
        content.append({"type": "text", "text": caption})
    content.append({"type": "text", "text": REASONER_ROI_PREFIX})
    content.extend(
        {
            "type": "image",
            "image": image,
            "min_pixels": GAZE_ROI_SIZE * GAZE_ROI_SIZE,
            "max_pixels": GAZE_ROI_SIZE * GAZE_ROI_SIZE,
        }
        for image in images
    )
    content.append({"type": "text", "text": REASONER_INTENT_QUESTION})
    return [{"role": "user", "content": content}]


def tokenize_reasoner_prompt(
    processor: Any, images: torch.Tensor, caption: str
) -> dict[str, torch.Tensor]:
    """Official Qwen multimodal chat template; 64 merged visual tokens per crop."""
    output = processor.apply_chat_template(
        reasoner_messages(images, caption),
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )
    input_ids = output["input_ids"]
    image_grid_thw = output["image_grid_thw"]
    if input_ids.ndim == 2 and input_ids.shape[0] == 1:
        input_ids = input_ids[0]
    if input_ids.ndim != 1 or image_grid_thw.shape != (CONTEXT_FRAMES, 3):
        raise ValueError(
            "Qwen processor returned an unexpected reasoner prompt layout: "
            f"input_ids={tuple(input_ids.shape)}, grid={tuple(image_grid_thw.shape)}"
        )
    merge_size = int(processor.merge_size)
    token_counts = image_grid_thw.prod(dim=-1) // (merge_size * merge_size)
    if token_counts.tolist() != [GAZE_ROI_TOKENS_PER_FRAME] * CONTEXT_FRAMES:
        raise ValueError(
            f"expected 13x64 merged gaze tokens, got {token_counts.tolist()}"
        )
    return {
        "text_token_ids": input_ids,
        "gaze_roi_pixel_values": output["pixel_values"],
        "gaze_roi_image_grid_thw": image_grid_thw,
    }


class GazeWAMDataset(NymeriaShardDataset):
    """GazeWAM training and evaluation samples from one split of the latent shards."""

    def build_sample(self, arrays: Any) -> dict[str, Any]:
        """The sample before the transform: latents, actions, crops and metadata."""
        frame_indices = np.asarray(arrays["source_frame_indices"], dtype=np.int64)
        steps = np.diff(frame_indices)
        if (
            frame_indices.shape != (TOTAL_FRAMES,)
            or np.any(steps < 0)
            or (np.any(steps == 0) and not frame_repeats_allowed(arrays))
        ):
            raise ValueError("source frame indices must be 45 strictly increasing rows")
        action, target_valid = build_action_rows(arrays)
        sample = self._build_sample_payload(arrays, action)
        sample["gaze_target_valid"] = torch.from_numpy(target_valid)
        sample.update(self._gaze_crops(arrays, frame_indices[:CONTEXT_FRAMES]))
        return sample

    def _gaze_crops(
        self, arrays: Any, frame_indices: np.ndarray
    ) -> dict[str, torch.Tensor]:
        frame_timestamps = np.asarray(arrays["device_timestamps_ns"], dtype=np.int64)[
            :CONTEXT_FRAMES
        ]
        sensor_uv = np.asarray(arrays["gaze_rgb_uv_normalized"], dtype=np.float32)
        gaze_timestamps = np.asarray(
            arrays["gaze_relation_timestamp_ns"], dtype=np.int64
        )
        valid = context_gaze_valid(arrays) & np.asarray(
            arrays["gaze_rgb_valid"], dtype=np.bool_
        )
        frames = self._decode_video(
            str(np.asarray(arrays["source_preview_rgb_path"]).item()), frame_indices
        )
        crops, preview_uv, padding, scale = zip(
            *(
                extract_gaze_roi(frames[index], sensor_uv[index], bool(valid[index]))
                for index in range(CONTEXT_FRAMES)
            )
        )
        images = torch.stack(crops)
        crop_valid = torch.from_numpy(valid.copy())
        metadata_valid = valid
        if "gaze_token_uv_override" in arrays:
            # Test-time decoupling (evaluation --counterfactual): the metadata, and
            # so the gaze tokens, follow another gaze point than the crops.
            token_uv = np.asarray(arrays["gaze_token_uv_override"], dtype=np.float32)
            metadata_valid = context_gaze_valid(arrays) & np.asarray(
                arrays["gaze_token_valid_override"], dtype=np.bool_
            )
            _, preview_uv, padding, scale = zip(
                *(
                    extract_gaze_roi(
                        frames[index], token_uv[index], bool(metadata_valid[index])
                    )
                    for index in range(CONTEXT_FRAMES)
                )
            )
        metadata = build_gaze_roi_metadata(
            np.stack(preview_uv),
            metadata_valid,
            frame_timestamps,
            gaze_timestamps,
            np.asarray(padding),
            np.asarray(scale),
        )
        return {
            "gaze_roi_images": images,
            "gaze_roi_valid": crop_valid,
            "gaze_roi_metadata": torch.from_numpy(metadata),
        }

    def processor(self) -> Any:
        if self.transform.text_tokenizer is None:
            raise ValueError("GazeWAM samples require the Qwen processor tokenizer")
        return self.transform.text_tokenizer._processor

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for sample in super().__iter__():
            sample.update(
                tokenize_reasoner_prompt(
                    self.processor(),
                    sample.pop("gaze_roi_images"),
                    str(sample.get("ai_caption", "")),
                )
            )
            configure_sequence_plan(sample["sequence_plan"])
            yield sample


def gazewam_transform(
    *, tokenizer_config: dict, cfg_dropout_rate: float, max_action_dim: int
) -> ActionTransformPipeline:
    return ActionTransformPipeline(
        pad_keys=[],
        tokenizer_config=tokenizer_config,
        cfg_dropout_rate=cfg_dropout_rate,
        max_action_dim=max_action_dim,
        action_channel_masking=True,
        append_viewpoint_info=True,
        append_duration_fps_timestamps=True,
        append_resolution_info=True,
        action_condition_len=CONTEXT_ACTIONS,
        action_frame_offset=1,
    )


def get_gazewam_dataset(
    *,
    root: str,
    split: str,
    tokenizer_config: dict,
    cfg_dropout_rate: float = 0.1,
    resolution: str | int = "480",
    max_action_dim: int = MODEL_ACTION_DIM,
    max_shards: int | None = None,
) -> GazeWAMDataset:
    return GazeWAMDataset(
        root=root,
        split=split,
        transform=gazewam_transform(
            tokenizer_config=tokenizer_config,
            cfg_dropout_rate=cfg_dropout_rate,
            max_action_dim=max_action_dim,
        ),
        resolution=resolution,
        max_shards=max_shards,
        frame_cache_size=16,
    )
