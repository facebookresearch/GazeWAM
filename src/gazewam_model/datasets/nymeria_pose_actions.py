# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Head and wrist pose actions from the Nymeria motion-capture segments.

Row ``r`` of the 44 actions ends at frame ``r + 1`` of the 45-frame window:

  0:9   head delta from frame ``r`` to ``r + 1`` (translation x20, Rot6D)
  9:18  left wrist in the frame-``r + 1`` head frame (translation, Rot6D)
  18:27 right wrist in the frame-``r + 1`` head frame (translation, Rot6D)
"""

from __future__ import annotations

import numpy as np

TOTAL_FRAMES = 45
TOTAL_ACTIONS = TOTAL_FRAMES - 1
CONTEXT_FRAMES = 13
CONTEXT_ACTIONS = CONTEXT_FRAMES - 1
NUM_SEGMENTS = 23
HEAD_INDEX = 6
RIGHT_WRIST_INDEX = 10
LEFT_WRIST_INDEX = 14

_HEAD_DELTA_TRANSLATION_SCALE = 20.0


def _quaternion_wxyz_to_rotation(quaternion: np.ndarray) -> np.ndarray:
    q = np.asarray(quaternion, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(norm < 1e-08):
        raise ValueError("body quaternion has near-zero norm")
    q = q / norm
    w, x, y, z = np.moveaxis(q, -1, 0)
    rotation = np.empty((*q.shape[:-1], 3, 3), dtype=np.float64)
    rotation[..., 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    rotation[..., 0, 1] = 2.0 * (x * y - z * w)
    rotation[..., 0, 2] = 2.0 * (x * z + y * w)
    rotation[..., 1, 0] = 2.0 * (x * y + z * w)
    rotation[..., 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    rotation[..., 1, 2] = 2.0 * (y * z - x * w)
    rotation[..., 2, 0] = 2.0 * (x * z - y * w)
    rotation[..., 2, 1] = 2.0 * (y * z + x * w)
    rotation[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return rotation


def _make_transforms(translation: np.ndarray, quaternion: np.ndarray) -> np.ndarray:
    transform = np.broadcast_to(
        np.eye(4, dtype=np.float64), (*translation.shape[:-1], 4, 4)
    ).copy()
    transform[..., :3, :3] = _quaternion_wxyz_to_rotation(quaternion)
    transform[..., :3, 3] = translation
    return transform


def _inverse_rigid(transform: np.ndarray) -> np.ndarray:
    inverse = np.broadcast_to(np.eye(4), transform.shape).copy()
    inverse[..., :3, :3] = np.swapaxes(transform[..., :3, :3], -1, -2)
    inverse[..., :3, 3] = -np.einsum(
        "...ij,...j->...i", inverse[..., :3, :3], transform[..., :3, 3]
    )
    return inverse


def _translation_rot6d(transform: np.ndarray) -> np.ndarray:
    rotation = transform[..., :3, :3]
    rot6d = np.swapaxes(rotation[..., :, :2], -1, -2).reshape(*rotation.shape[:-2], 6)
    return np.concatenate((transform[..., :3, 3], rot6d), axis=-1)


def _validated_body_inputs(
    translation_m: np.ndarray,
    quaternion_wxyz: np.ndarray,
    joint_valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    translation = np.asarray(translation_m, dtype=np.float64)
    quaternion = np.asarray(quaternion_wxyz, dtype=np.float64)
    valid = np.asarray(joint_valid, dtype=np.bool_)
    if translation.shape != (TOTAL_FRAMES, NUM_SEGMENTS, 3):
        raise ValueError(f"unexpected body translation shape: {translation.shape}")
    if quaternion.shape != (TOTAL_FRAMES, NUM_SEGMENTS, 4):
        raise ValueError(f"unexpected body quaternion shape: {quaternion.shape}")
    if valid.shape != (TOTAL_FRAMES, NUM_SEGMENTS):
        raise ValueError(f"unexpected body validity shape: {valid.shape}")

    finite = np.isfinite(translation).all(axis=-1)
    finite &= np.isfinite(quaternion).all(axis=-1)
    finite &= np.linalg.norm(np.nan_to_num(quaternion), axis=-1) > 1.0e-8
    valid = valid & finite

    safe_translation = np.where(valid[..., None], translation, 0.0)
    safe_quaternion = np.zeros_like(quaternion)
    safe_quaternion[..., 0] = 1.0
    safe_quaternion[valid] = quaternion[valid]
    return safe_translation, safe_quaternion, valid


def build_pose_actions(
    translation_m: np.ndarray,
    quaternion_wxyz: np.ndarray,
    joint_valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    translation, quaternion, pose_valid = _validated_body_inputs(
        translation_m, quaternion_wxyz, joint_valid
    )
    world_from_segment = _make_transforms(translation, quaternion)
    previous_head = world_from_segment[:-1, HEAD_INDEX]
    current_head = world_from_segment[1:, HEAD_INDEX]
    current_from_world = _inverse_rigid(current_head)

    head_delta = _inverse_rigid(previous_head) @ current_head
    head_from_left_wrist = current_from_world @ world_from_segment[1:, LEFT_WRIST_INDEX]
    head_from_right_wrist = (
        current_from_world @ world_from_segment[1:, RIGHT_WRIST_INDEX]
    )

    head_valid = pose_valid[:-1, HEAD_INDEX] & pose_valid[1:, HEAD_INDEX]
    left_valid = pose_valid[1:, HEAD_INDEX] & pose_valid[1:, LEFT_WRIST_INDEX]
    right_valid = pose_valid[1:, HEAD_INDEX] & pose_valid[1:, RIGHT_WRIST_INDEX]

    pose = np.concatenate(
        [
            _translation_rot6d(head_delta),
            _translation_rot6d(head_from_left_wrist),
            _translation_rot6d(head_from_right_wrist),
        ],
        axis=-1,
    ).astype(np.float32)
    pose[:, :3] *= _HEAD_DELTA_TRANSLATION_SCALE
    pose[~head_valid, 0:9] = 0.0
    pose[~left_valid, 9:18] = 0.0
    pose[~right_valid, 18:27] = 0.0
    return pose, np.column_stack([head_valid, left_valid, right_valid])
