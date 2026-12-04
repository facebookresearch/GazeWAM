# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Representation-aligned Nymeria wrist metrics."""

from __future__ import annotations

import numpy as np


def _rot6d_to_rotation(value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rot6d = np.asarray(value, dtype=np.float64)
    if rot6d.shape[-1] != 6:
        raise ValueError(f"Rot6D must end in six values: {rot6d.shape}")
    first = rot6d[..., :3]
    second = rot6d[..., 3:]
    first_norm = np.linalg.norm(first, axis=-1, keepdims=True)
    first_unit = first / np.maximum(first_norm, 1.0e-8)
    second_orthogonal = (
        second - np.sum(first_unit * second, axis=-1, keepdims=True) * first_unit
    )
    second_norm = np.linalg.norm(second_orthogonal, axis=-1, keepdims=True)
    second_unit = second_orthogonal / np.maximum(second_norm, 1.0e-8)
    third_unit = np.cross(first_unit, second_unit)
    valid = (first_norm[..., 0] > 1.0e-6) & (second_norm[..., 0] > 1.0e-6)
    rotation = np.stack((first_unit, second_unit, third_unit), axis=-1)
    if not np.all(valid):
        rotation = rotation.copy()
        rotation[~valid] = np.eye(3, dtype=np.float64)
    return rotation, valid


def common_wrist_metrics(
    target: np.ndarray,
    generated: np.ndarray,
) -> dict[str, float]:
    target_pose = np.asarray(target, dtype=np.float64)
    generated_pose = np.asarray(generated, dtype=np.float64)
    if target_pose.shape != generated_pose.shape or target_pose.shape[-1] != 18:
        raise ValueError(
            "target and generated wrist poses must have matching [time,18] shapes"
        )
    absolute = np.abs(target_pose - generated_pose)
    left_translation = np.linalg.norm(
        target_pose[:, 0:3] - generated_pose[:, 0:3], axis=-1
    )
    right_translation = np.linalg.norm(
        target_pose[:, 9:12] - generated_pose[:, 9:12], axis=-1
    )

    target_left_rotation, target_left_valid = _rot6d_to_rotation(target_pose[:, 3:9])
    generated_left_rotation, generated_left_valid = _rot6d_to_rotation(
        generated_pose[:, 3:9]
    )
    target_right_rotation, target_right_valid = _rot6d_to_rotation(
        target_pose[:, 12:18]
    )
    generated_right_rotation, generated_right_valid = _rot6d_to_rotation(
        generated_pose[:, 12:18]
    )

    def rotation_error_degrees(
        target_rotation: np.ndarray,
        generated_rotation: np.ndarray,
        valid: np.ndarray,
    ) -> np.ndarray:
        relative = np.swapaxes(target_rotation, -1, -2) @ generated_rotation
        cosine = np.clip(
            (np.trace(relative, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0
        )
        angle = np.degrees(np.arccos(cosine))
        return np.where(valid, angle, 180.0)

    left_rotation = rotation_error_degrees(
        target_left_rotation,
        generated_left_rotation,
        target_left_valid & generated_left_valid,
    )
    right_rotation = rotation_error_degrees(
        target_right_rotation,
        generated_right_rotation,
        target_right_valid & generated_right_valid,
    )
    return {
        "common_left_wrist_pose_mae": float(absolute[:, :9].mean()),
        "common_left_wrist_translation_mae": float(absolute[:, :3].mean()),
        "common_left_wrist_translation_l2_m": float(left_translation.mean()),
        "common_left_wrist_rotation_deg": float(left_rotation.mean()),
        "common_right_wrist_pose_mae": float(absolute[:, 9:18].mean()),
        "common_right_wrist_translation_mae": float(absolute[:, 9:12].mean()),
        "common_right_wrist_translation_l2_m": float(right_translation.mean()),
        "common_right_wrist_rotation_deg": float(right_rotation.mean()),
        "common_wrist_pose_mae": float(absolute.mean()),
        "common_wrist_translation_mae": float(
            np.concatenate((absolute[:, :3], absolute[:, 9:12]), axis=-1).mean()
        ),
        "common_wrist_translation_l2_m": float(
            np.concatenate((left_translation, right_translation)).mean()
        ),
        "common_wrist_rotation_deg": float(
            np.concatenate((left_rotation, right_rotation)).mean()
        ),
    }
