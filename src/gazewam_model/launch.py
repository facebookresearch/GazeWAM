# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Local launch preparation; the frozen Cosmos trainer owns optimization and resume."""

from __future__ import annotations

import datetime
import importlib
import json
import os
from pathlib import Path

from gazewam_model.assets import local_directory, local_file


def register_recipes() -> None:
    importlib.import_module("gazewam_model.recipes.gazewam")


def configure_paths(path: Path) -> None:
    values = json.loads(local_file(path).read_text())
    files = {"WAN_VAE_PATH", "NYMERIA_PREVIEW_MANIFEST"}
    for key, value in values.items():
        candidate = Path(value).expanduser()
        if not candidate.is_absolute():
            candidate = path.resolve().parent / candidate
        resolved = local_file(candidate) if key in files else local_directory(candidate)
        os.environ[key] = str(resolved.resolve())


def configure_training_runtime() -> None:
    import torch
    import torch._dynamo
    import torch.distributed.distributed_c10d as c10d

    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA GPUs")
    torch.cuda.init()
    if torch.cuda.get_device_capability()[0] == 9:
        from cosmos_framework.model.attention.flash3 import FLASH3_SUPPORTED

        if not FLASH3_SUPPORTED:
            raise RuntimeError(
                "Training on Hopper GPUs requires FlashAttention 3 (flash_attn_3_nv)"
            )
    if os.environ["COSMOS3_ENABLE_COMPILE"] == "1":
        from torch.nn.attention.varlen import varlen_attn  # noqa: F401

        os.environ.pop("TORCHDYNAMO_DISABLE", None)
        torch._dynamo.config.disable = False
    else:
        os.environ["TORCHDYNAMO_DISABLE"] = "1"
        torch._dynamo.config.disable = True
    if hasattr(c10d, "default_pg_nccl_timeout"):
        c10d.default_pg_nccl_timeout = datetime.timedelta(
            seconds=int(os.environ.get("COSMOS3_NCCL_PG_TIMEOUT_SEC", "1800"))
        )
