# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Isolate independent inference workers before importing CUDA/model modules."""

from __future__ import annotations

import os


def prepare_inference_launch() -> tuple[int, int, int]:
    """Retain the launcher identity while presenting one GPU/rank to the model."""
    if "GAZEWAM_LAUNCH_WORLD" in os.environ:
        return tuple(
            int(os.environ[f"GAZEWAM_LAUNCH_{key}"])
            for key in ("RANK", "WORLD", "LOCAL")
        )
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if world < 1 or not 0 <= rank < world or local < 0:
        raise ValueError("Invalid inference launcher ranks")
    if world > 1:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        devices = [device for device in visible.split(",") if device]
        if devices and local >= len(devices):
            raise ValueError("Local rank is outside CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = devices[local] if devices else str(local)
        for key in ("RANK", "LOCAL_RANK", "GROUP_RANK", "ROLE_RANK"):
            os.environ[key] = "0"
        for key in (
            "WORLD_SIZE",
            "LOCAL_WORLD_SIZE",
            "ROLE_WORLD_SIZE",
            "GROUP_WORLD_SIZE",
        ):
            os.environ[key] = "1"
    for key, value in (("RANK", rank), ("WORLD", world), ("LOCAL", local)):
        os.environ[f"GAZEWAM_LAUNCH_{key}"] = str(value)
    # Inference runs eagerly (Dynamo disabled), as for the paper's results; training
    # keeps its own compilation setting and never calls this helper.
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
    return rank, world, local
