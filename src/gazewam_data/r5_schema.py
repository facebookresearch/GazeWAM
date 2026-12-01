# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Stable schema constants for NymeriaPlus R5."""

from __future__ import annotations

from dataclasses import dataclass

R5_SCHEMA_VERSION: str = "nymeria_plus_r5_multimodal_v1"
R5_BUILDER_VERSION: str = "r5_builder_2026_09_08_v5"
POINT_OBSERVATION_BUCKET_NS: int = 10000000000
BODY_MAX_AGE_NS: int = 8000000
TRAJECTORY_MAX_AGE_NS: int = 3000000
GAZE_MAX_AGE_NS: int = 20000000
CALIBRATION_MAX_AGE_NS: int = 100000000
DEFAULT_POINT_MAX_INVERSE_DISTANCE_STD: float = 0.001
DEFAULT_POINT_MAX_DISTANCE_STD_M: float = 0.05
DEFAULT_GAZE_DEPTH_CAP_M: float = 4.0
XSENS_PART_NAMES: tuple[str, ...] = (
    "Pelvis",
    "L5",
    "L3",
    "T12",
    "T8",
    "Neck",
    "Head",
    "R_Shoulder",
    "R_UpperArm",
    "R_Forearm",
    "R_Hand",
    "L_Shoulder",
    "L_UpperArm",
    "L_Forearm",
    "L_Hand",
    "R_UpperLeg",
    "R_LowerLeg",
    "R_Foot",
    "R_Toe",
    "L_UpperLeg",
    "L_LowerLeg",
    "L_Foot",
    "L_Toe",
)


@dataclass(frozen=True, slots=True)
class R5QualityGates:
    body_max_age_ns: int = BODY_MAX_AGE_NS
    trajectory_max_age_ns: int = TRAJECTORY_MAX_AGE_NS
    gaze_max_age_ns: int = GAZE_MAX_AGE_NS
    calibration_max_age_ns: int = CALIBRATION_MAX_AGE_NS

    def as_dict(self) -> dict[str, int]:
        return {
            "body_max_age_ns": self.body_max_age_ns,
            "trajectory_max_age_ns": self.trajectory_max_age_ns,
            "gaze_max_age_ns": self.gaze_max_age_ns,
            "calibration_max_age_ns": self.calibration_max_age_ns,
        }
