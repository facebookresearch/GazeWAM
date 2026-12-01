# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Domain ID helpers for cross-embodiment action datasets."""

EMBODIMENT_TO_DOMAIN_ID: dict[str, int] = {
    "no_action": 0,
    "av": 1,
    "camera_pose": 2,
    "hand_pose": 3,
    "pusht": 4,
    "libero": 5,
    "umi": 6,
    "bridge_orig_lerobot": 7,
    "droid_lerobot": 8,
    "robomind-franka": 8,  # Both Droid and RoboMIND-Franka are using robotiq and franka
    "embodiment_b": 9,
    "robomind-franka-dual": 12,
    "robomind-ur": 13,
    "agibotworld": 15,
    "embodiment_c_gripper": 15,
    "embodiment_c_gripper_ext": 15,
    "fractal": 20,
    # [LOCAL] IDs index checkpoint tensors and must match the trained head table.
    # The WAM action schema outside this framework is the source of truth. These
    # literals avoid an import cycle with it; the schema sync test protects
    # them against drift, including when this framework is re-vendored.
    "wam_hifi_umi_eef_6d": 21,
    "wam_trossen_joint": 22,
    "wam_droid_eef_6d": 23,
    "wam_droid_joint": 24,
    "wam_agibot_world_2026_joint": 25,
    "wam_agibot_world_2026_eef_6d": 26,
    "wam_agibot_beta_gripper_joint": 27,
    "wam_agibot_beta_gripper_eef_6d": 28,
    "wam_agibot_beta_dexhand_joint": 29,
    "wam_agibot_beta_dexhand_eef_6d": 30,
    "wam_abc_joint": 31,
    "wam_abc_eef_6d": 32,
    # Trossen's EEF head was allocated after IDs 21-32.
    "wam_trossen_eef_6d": 33,
    # ManipArena tabletop (x2robot/quanta_x1) -- 6-DOF arms with a jaw gripper. JOINT
    # ONLY: each arm's eef is in its own base frame, not a shared rig frame, so a
    # bimanual Cartesian vector would mix two coordinate systems. No eef id is
    # allocated.
    "wam_maniparena_static_joint": 34,
    # 35-40 held RH20T v2 (flexiv/kuka/franka, joint+eef) until 2026-08-30, when the
    # dataset was assessed, rejected and its tars deleted. Nothing ever trained on
    # these ids, so they are free to reuse -- but the eval tooling and the published
    # assessment still name them, so a reader meeting a stale 35-40 should know why.
    "wam_nero_eef_6d": 41,
    "wam_galaxea_r1lite_joint": 42,
    "wam_galaxea_r1lite_eef_6d": 43,
    "wam_nero_joint": 44,
    # Molmo uses YAM arms with a different gripper from ABC.
    "wam_molmoact2_joint": 46,
}


EMBODIMENT_TO_RAW_ACTION_DIM: dict[str, int] = {
    "av": 9,
    "camera_pose": 9,
    "pusht": 2,
    "umi": 10,
    "bridge_orig_lerobot": 10,
    "droid_lerobot": 10,
    "robomind-franka": 10,
    "robomind-franka-dual": 20,
    "robomind-ur": 10,
    "embodiment_b": 30,
    "agibotworld": 29,
    "embodiment_c_gripper": 29,
    "embodiment_c_gripper_ext": 29,
    "fractal": 10,
    # NOTE: ``libero`` (7/10/13 depending on ``rotation_space``) and ``hand_pose``
    # (variable with ``keypoint_option`` and ``rotation_format``) are absent
    # because their raw width is set per-dataset at construction time. Inference
    # in inverse_dynamics/policy modes is not supported for these domains until
    # canonical widths are added here.
    #
    # [LOCAL] WAM domains; see the block in EMBODIMENT_TO_DOMAIN_ID for the
    # head table. Each width is the sum of that (dataset, space)'s `canonical_action`
    # dims -- the CANONICAL absolute width the reader emits before normalization. It
    # is pinned by the schema and not by the episode, because trossen's layout varies
    # across its table (144,532 episodes carry the mobile base, 1,101 legacy ones do
    # not) and one int cannot describe two widths -- the legacy episodes are
    # zero-padded up to the canonical width instead.
    "wam_hifi_umi_eef_6d": 20,  # 2x(pos 3 + rot6d 6 + grip 1)
    "wam_trossen_joint": 16,  # 2x(joint 6 + grip 1) + base 2
    "wam_droid_eef_6d": 10,  # pos 3 + rot6d 6 + grip 1
    "wam_droid_joint": 8,  # joint 7 + grip 1
    "wam_agibot_world_2026_joint": 30,  # 2x(joint 7 + grip 1) + base 6 + head 3 + waist 5
    "wam_agibot_world_2026_eef_6d": 34,  # 2x(pos 3 + rot6d 6 + grip 1) + base 6 + head 3 + waist 5
    "wam_agibot_beta_gripper_joint": 22,  # 2x(joint 7 + grip 1) + base 2 + head 2 + waist 2
    "wam_agibot_beta_gripper_eef_6d": 26,  # 2x(pos 3 + rot6d 6 + grip 1) + base 2 + head 2 + waist 2
    "wam_agibot_beta_dexhand_joint": 32,  # 2x(joint 7 + hand 6) + base 2 + head 2 + waist 2
    "wam_agibot_beta_dexhand_eef_6d": 36,  # 2x(pos 3 + rot6d 6 + hand 6) + base 2 + head 2 + waist 2
    "wam_abc_joint": 14,  # 2x(joint 6 + grip 1)
    "wam_abc_eef_6d": 20,  # 2x(pos 3 + rot6d 6 + grip 1)
    "wam_trossen_eef_6d": 22,  # 2x(pos 3 + rot6d 6 + grip 1) + base 2
    "wam_molmoact2_joint": 14,  # 2x(joint 6 + grip 1)
    # Same 14 as abc/molmoact2, reached independently: the x2robot arm is 6-DOF (its
    # simulated twin is named `ex001_6r`) and the source's 7-wide joint block carries
    # the gripper as its 7th element, which the derived table strips.
    "wam_maniparena_static_joint": 14,  # 2x(joint 6 + grip 1)
    # bimanual: pos 3+3, Zhou rot6d 6+6, grip 1+1
    "wam_nero_eef_6d": 20,
    # bimanual + MOBILE BASE: joint 6+6, grip 1+1, base lin 3 + ang 3
    "wam_galaxea_r1lite_joint": 20,
    # pos 3+3, Zhou rot6d 6+6, grip 1+1, base lin 3 + ang 3
    "wam_galaxea_r1lite_eef_6d": 26,
    # 2x(joint 7 + grip 1). The joints are state-sourced -- see the schema note.
    "wam_nero_joint": 16,
}


# [LOCAL] Does this domain's TRAIN space express the gripper as openness?
#
# DROID's environment channel is a CLOSURE (`closure_0_open_1_closed`), so the serving
# path has to translate between it and whatever the checkpoint was trained on:
#
#   droid_lerobot   golden trained on `1 - closure` = openness. The server literally
#                   applies that `1.0 - x` on the way in and undoes it on the way out.
#   wam_droid_*     the settled WAM spec maps the closure ORDER-PRESERVINGLY, so the
#                   train space IS a closure (1 = CLOSED). No flip, in either direction.
#
# Flipping for the wrong one does not crash and does not look wrong -- the policy just
# opens when it meant to close, and reads as a grasping regression.
#
# Absent = True, i.e. the shipped behaviour. This table exists to turn the flip OFF for
# the WAM rows, not to re-decide it for embodiments nobody has served through here.
#
# The WAM entries are LITERALS for the same reason the ids above are: `cosmos_framework`
# must not import the code that depends on it (that would be a cycle). They are
# derived from `DATASET_CONFIGS["droid"].gripper_increasing_is_open`, and a sync
# test asserts they still agree.
EMBODIMENT_GRIPPER_TRAIN_SPACE_IS_OPENNESS: dict[str, bool] = {
    # Golden. Its train space really is `1 - closure`, so the serving flip is correct
    # here and must stay.
    "droid_lerobot": True,
    # [LOCAL] EVERY `wam_*` row is False, and not because each source robot happens to
    # record a closure. `wam_normalize.build` is ORDER-NORMALIZING: both direction
    # branches put 1.0 at the CLOSED end (`gripper_increasing_is_open` chooses which of
    # `(x - q001)/R` and `(q999 - x)/R` gets used, and both land closed-at-1). So a
    # WAM-normalized gripper is a closure whatever the source convention was, and
    # flipping it at serve time inverts the grasp.
    #
    # Enumerated rather than folded into the `.get(..., True)` default below, which is
    # load-bearing for non-WAM embodiments nobody has served through here. Absent still
    # means "flip", i.e. the shipped behaviour, for anything outside this list.
    #
    # Previously only the two droid rows were listed and the other WAM rows silently
    # inherited golden's flip -- reachable today by running the vendored server
    # directly with `--domain-name wam_<...>`.
    "wam_trossen_joint": False,  # 22
    "wam_droid_joint": False,  # 24
    "wam_agibot_world_2026_joint": False,  # 25
    "wam_agibot_beta_gripper_joint": False,  # 27
    "wam_agibot_beta_dexhand_joint": False,  # 29
    "wam_abc_joint": False,  # 31
    "wam_molmoact2_joint": False,  # 46
    "wam_maniparena_static_joint": False,  # 34
    "wam_galaxea_r1lite_joint": False,  # 42
    "wam_nero_joint": False,  # 44
    "wam_nero_eef_6d": False,  # 41
    "wam_hifi_umi_eef_6d": False,  # 21
    "wam_trossen_eef_6d": False,  # 33
    "wam_droid_eef_6d": False,  # 23
    "wam_agibot_world_2026_eef_6d": False,  # 26
    "wam_agibot_beta_gripper_eef_6d": False,  # 28
    "wam_agibot_beta_dexhand_eef_6d": False,  # 30
    "wam_abc_eef_6d": False,  # 32
    "wam_galaxea_r1lite_eef_6d": False,  # 43
}


def gripper_train_space_is_openness(embodiment_type: str) -> bool:
    """Whether the serving path must flip the env's gripper closure for this domain."""
    key = embodiment_type.lower().strip()
    return EMBODIMENT_GRIPPER_TRAIN_SPACE_IS_OPENNESS.get(key, True)


def get_domain_id(embodiment_type: str) -> int:
    """Get the domain ID for a given embodiment type."""
    key = embodiment_type.lower().strip()
    if key not in EMBODIMENT_TO_DOMAIN_ID:
        raise KeyError(
            f"Unknown embodiment type: {embodiment_type!r}. "
            f"Available embodiments: {sorted(EMBODIMENT_TO_DOMAIN_ID.keys())}"
        )
    return EMBODIMENT_TO_DOMAIN_ID[key]


def get_action_dim(embodiment_type: str) -> int:
    """Get the raw action dimension for a given embodiment type."""
    key = embodiment_type.lower().strip()
    if key not in EMBODIMENT_TO_RAW_ACTION_DIM:
        raise KeyError(
            f"Unknown embodiment type: {embodiment_type!r}. "
            f"Available embodiments: {sorted(EMBODIMENT_TO_RAW_ACTION_DIM.keys())}"
        )
    return EMBODIMENT_TO_RAW_ACTION_DIM[key]


def is_valid_domain_name(embodiment_type: str) -> bool:
    """Check if the given embodiment type is recognized."""
    key = embodiment_type.lower().strip()
    return key in EMBODIMENT_TO_RAW_ACTION_DIM
