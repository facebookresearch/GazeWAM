# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Use only the framework shipped with this release."""

from __future__ import annotations

import os
import pathlib
import sys


def activate() -> pathlib.Path:
    root = pathlib.Path(__file__).resolve().parent
    for relative in ("third_party", "src"):
        sys.path.insert(0, str(root / relative))
    sys.modules.setdefault("pathlib._local", pathlib)
    os.environ.setdefault("COSMOS3_DISABLE_AIX_TRAINING_METRICS", "1")
    os.environ.setdefault("COSMOS3_ENABLE_COMPILE", "1")
    os.environ.setdefault("COSMOS3_USE_FA4", "0")
    os.environ.setdefault("COSMOS3_GPU_COLOR_JITTER", "0")
    os.environ.setdefault("WANDB_MODE", "disabled")
    return root
