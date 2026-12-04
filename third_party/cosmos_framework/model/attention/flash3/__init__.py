# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Copyright (c) Meta Platforms, Inc. and affiliates.

"""
Imaginaire4 Attention Subpackage:
Unified implementation for all Attention implementations.

Flash Attention v3 (flash3) Backend
"""

import torch
from cosmos_framework.model.attention.utils.safe_ops import log
from cosmos_framework.model.attention.utils.version import version_at_least

FLASH_ATTENTION_V3_MIN_VERSION = "1.0.3"


def flash3_supported() -> bool:
    """
    Returns whether Flash Attention is supported in this environment.
    Requirements are:
        * Presence of CUDA Runtime (via PyTorch)
        * Presence of Flash Attention, meeting minimum version requirements

    This check guards imports / dependencies on the Flash Attention package.
    """
    if not torch.cuda.is_available():
        log.debug(
            "Flash Attention v3 is not supported because PyTorch did not detect CUDA runtime."
        )
        return False

    try:
        import flash_attn_3_nv

    except ImportError:
        log.debug(
            "Flash Attention v3 is not supported because flash_attn_3_nv was not found."
        )
        return False
    except Exception as e:
        log.debug(
            f"Flash Attention v3 is not supported because importing flash_attn_3_nv failed: {e}"
        )
        return False

    # Some FA3 builds expose no __version__; the version gate applies only when it is present.
    fa3_version = getattr(flash_attn_3_nv, "__version__", None)
    if fa3_version is not None and not version_at_least(
        fa3_version, FLASH_ATTENTION_V3_MIN_VERSION
    ):
        log.debug(
            f"Flash Attention v3 build is not supported; minimum required version is "
            f"{FLASH_ATTENTION_V3_MIN_VERSION}, got {fa3_version}."
        )
        return False

    return True


FLASH3_SUPPORTED = flash3_supported()


if FLASH3_SUPPORTED:
    from cosmos_framework.model.attention.flash3.functions import flash3_attention

else:
    from cosmos_framework.model.attention.flash3.stubs import flash3_attention

__all__ = ["flash3_attention", "FLASH3_SUPPORTED"]
