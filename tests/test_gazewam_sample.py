# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
from bootstrap import activate

activate()
from gazewam_model.datasets.gazewam_dataset import (
    ACTION_ROWS_WITH_GAZE_TOKENS,
    aligned_gaze,
    build_action_rows,
    configure_sequence_plan,
    normalize_actions,
    SAME_TRIGGER_TOLERANCE_NS,
)
from gazewam_model.datasets.nymeria_gaze_crops import (
    build_gaze_roi_metadata,
    extract_gaze_roi,
    GAZE_ROI_SIZE,
)

_FRAME_NS = 62_500_000
_COLUMNS = ["left_yaw_rads_cpf", "right_yaw_rads_cpf", "pitch_rads_cpf", "depth_m"]


def _window(invalid_frames: tuple[int, ...] = ()) -> dict[str, np.ndarray]:
    """A 45-frame window: static wrists, a head moving 1 cm per frame along x."""
    translation = np.zeros((45, 23, 3))
    translation[:, :, 0] = 0.01 * np.arange(45)[:, None]
    quaternion = np.zeros((45, 23, 4))
    quaternion[..., 0] = 1.0
    frames = np.arange(45, dtype=np.int64)
    yaw = 0.01 * frames
    values = np.stack([yaw, yaw, -0.5 * yaw, np.full(45, 1.5)], axis=-1)
    valid = np.ones(45, dtype=bool)
    valid[list(invalid_frames)] = False
    timestamps = frames * _FRAME_NS
    return {
        "body_translation_m": translation,
        "body_quaternion_wxyz": quaternion,
        "body_joint_valid": np.ones((45, 23), dtype=bool),
        "gaze_numeric_columns": np.asarray(_COLUMNS),
        "gaze_frame_numeric_values": values,
        "gaze_frame_valid_50ms": valid,
        "gaze_frame_timestamp_ns": timestamps,
        "prediction_boundary_device_time_ns": np.asarray(timestamps[12]),
    }


class ActionRowsTest(unittest.TestCase):
    def test_context_rows_carry_no_gaze_and_gaze_token_rows_are_zero(self):
        action, target_valid = build_action_rows(_window())
        self.assertEqual((ACTION_ROWS_WITH_GAZE_TOKENS, 29), action.shape)
        self.assertFalse(np.any(action[:12, 27:29]))
        self.assertFalse(np.any(action[44:]))
        self.assertFalse(np.any(target_valid[:12]))
        self.assertTrue(np.all(target_valid[12:44]))
        self.assertFalse(np.any(target_valid[44:]))

    def test_future_gaze_targets_are_normalized_and_masked_when_invalid(self):
        window = _window(invalid_frames=(30,))
        action, target_valid = build_action_rows(window)
        self.assertFalse(target_valid[29])
        self.assertFalse(np.any(action[29, 27:29]))
        gaze, _ = aligned_gaze(window)
        raw = np.zeros(29)
        raw[27:29] = gaze[21]
        expected = normalize_actions(raw)[27:29].astype(np.float32)
        np.testing.assert_array_equal(expected, action[20, 27:29])

    def test_context_gaze_after_the_boundary_is_not_causal(self):
        window = _window()
        late = window["gaze_frame_timestamp_ns"].copy()
        late[12] += SAME_TRIGGER_TOLERANCE_NS + 1
        window["gaze_frame_timestamp_ns"] = late
        _, valid = aligned_gaze(window)
        self.assertFalse(valid[12])
        self.assertTrue(np.all(valid[:12]))

    def test_sequence_plan_keeps_context_and_gaze_token_rows_clean(self):
        plan = configure_sequence_plan(SimpleNamespace())
        self.assertEqual([0, 1, 2, 3], plan.condition_frame_indexes_vision)
        self.assertEqual(
            [*range(12), *range(44, 57)], plan.condition_frame_indexes_action
        )
        self.assertEqual(1, plan.action_start_frame_offset)


class GazeCropTest(unittest.TestCase):
    def test_crop_follows_the_gaze_point_and_invalid_frames_are_blank(self):
        frame = np.zeros((1408, 1408, 3), dtype=np.uint8)
        frame[600:800, 600:800] = 255
        center = np.asarray([0.5, 0.5], dtype=np.float32)
        crop, preview_uv, padding, scale = extract_gaze_roi(frame, center, True)
        self.assertEqual((3, GAZE_ROI_SIZE, GAZE_ROI_SIZE), tuple(crop.shape))
        self.assertEqual(
            255, int(crop[:, GAZE_ROI_SIZE // 2, GAZE_ROI_SIZE // 2].min())
        )
        self.assertEqual(0.0, padding)
        self.assertAlmostEqual(384 / 1408, scale)
        np.testing.assert_allclose([0.5, 0.5], preview_uv)
        blank, _, _, _ = extract_gaze_roi(frame, center, False)
        self.assertEqual(0, int(blank.max()))

    def test_metadata_marks_validity_and_clears_invalid_positions(self):
        uv = np.full((13, 2), 0.25, dtype=np.float32)
        valid = np.ones(13, dtype=bool)
        valid[5] = False
        frame_time = np.arange(13, dtype=np.int64) * _FRAME_NS
        metadata = build_gaze_roi_metadata(
            uv, valid, frame_time, frame_time, np.zeros(13), np.ones(13)
        )
        self.assertEqual((13, 11), metadata.shape)
        np.testing.assert_array_equal(valid.astype(np.float32), metadata[:, 6])
        self.assertFalse(np.any(metadata[5, 0:4]))
        np.testing.assert_allclose(-0.5, metadata[0, 0:2])
