# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Future head and wrist positions [32, 9] (head, left wrist, right wrist) in the boundary head
frame, from predicted action rows or from recorded body poses."""

from __future__ import annotations

import numpy as np

HEAD, RIGHT_WRIST, LEFT_WRIST = (6, 10, 14)
CONTEXT_FRAMES, TOTAL_FRAMES = (13, 45)
HEAD_DELTA_SCALE = 20.0


def rot6d_to_matrix(r6):
    a, b = (r6[..., :3], r6[..., 3:])
    a = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-08)
    b = b - np.sum(a * b, axis=-1, keepdims=True) * a
    b = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-08)
    return np.stack((a, b, np.cross(a, b)), axis=-1)


def from_actions(rows):
    rows = np.asarray(rows, dtype=np.float64)
    rh = rot6d_to_matrix(rows[:, 3:9])
    pose = np.eye(4)
    out = np.empty((len(rows), 9))
    for t in range(len(rows)):
        d = np.eye(4)
        d[:3, :3] = rh[t]
        d[:3, 3] = rows[t, :3] / HEAD_DELTA_SCALE
        pose = pose @ d
        r, p = (pose[:3, :3], pose[:3, 3])
        out[t] = np.concatenate([p, r @ rows[t, 9:12] + p, r @ rows[t, 18:21] + p])
    return out


def quaternion_wxyz_to_matrix(q):
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack(
        [
            np.stack(
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1
            ),
            np.stack(
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1
            ),
            np.stack(
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1
            ),
        ],
        -2,
    )


def from_body(translation_m, quaternion_wxyz):
    """[32, 9] future positions from a sample's body_translation_m / body_quaternion_wxyz."""
    t = np.asarray(translation_m, dtype=np.float64)
    r0 = quaternion_wxyz_to_matrix(quaternion_wxyz[CONTEXT_FRAMES - 1, HEAD])
    p0 = t[CONTEXT_FRAMES - 1, HEAD]
    fut = t[CONTEXT_FRAMES:, [HEAD, LEFT_WRIST, RIGHT_WRIST]] - p0
    return np.einsum("ij,tkj->tki", r0.T, fut).reshape(TOTAL_FRAMES - CONTEXT_FRAMES, 9)
