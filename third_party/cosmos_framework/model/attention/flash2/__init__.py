# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Copyright (c) Meta Platforms, Inc. and affiliates.

"""
Imaginaire4 Attention Subpackage:
Unified implementation for all Attention implementations.

Flash Attention v2 (flash2) Backend
"""

import torch
from cosmos_framework.model.attention.utils.safe_ops import log
from cosmos_framework.model.attention.utils.version import version_in_range

# We lock to safe releases of Flash 2
# We will have a separate backend identifier for 2025 releases with CuTeDSL
# kernels.
FLASH_ATTENTION_V2_MIN_VERSION = "2.7.0"
# [LOCAL PATCH] Upstream 300faa1 caps flash2 at "2.7.4.post1" (it routes 2025 CuTeDSL
# 2.8+ builds to a "separate backend identifier" it has not wired here). flash_attn
# 2.8.3's flash_attn_varlen_func API works with the flash2 backend (functions.py).
# Without this bump FLASH2_SUPPORTED=False and A100 (SM80) has NO dense attention
# backend (flash3 is SM90/Hopper-only), so every A100 run dies in choose_backend().
# Upstream original: "2.7.4.post1".
FLASH_ATTENTION_V2_MAX_VERSION = "2.8.3"


def flash2_supported() -> bool:
    """
    Returns whether Flash Attention is supported in this environment.
    Requirements are:
        * Presence of CUDA Runtime (via PyTorch)
        * Presence of Flash Attention, meeting minimum version requirements

    This check guards imports / dependencies on the Flash Attention package.
    """
    if not torch.cuda.is_available():
        log.debug(
            "Flash Attention v2 is not supported because PyTorch did not detect CUDA runtime."
        )
        return False

    try:
        import flash_attn

    except ImportError:
        log.debug(
            "Flash Attention v2 is not supported because the Python package was not found."
        )
        return False
    except Exception as e:
        log.debug(
            f"Flash Attention v2 is not supported because importing the Python package failed: {e}"
        )
        return False

    flash2_version_str = None
    if not hasattr(flash_attn, "__version__"):
        from importlib.metadata import version

        flash2_version_str = version("flash_attn")
    else:
        flash2_version_str = flash_attn.__version__

    if not version_in_range(
        flash2_version_str,
        FLASH_ATTENTION_V2_MIN_VERSION,
        FLASH_ATTENTION_V2_MAX_VERSION,
    ):
        log.debug(
            "Flash Attention v2 build is not supported; this backend only supports versions "
            f"{FLASH_ATTENTION_V2_MIN_VERSION} through {FLASH_ATTENTION_V2_MAX_VERSION}, got "
            f"{flash2_version_str}."
        )
        return False

    return True


FLASH2_SUPPORTED = flash2_supported()

if FLASH2_SUPPORTED:
    from cosmos_framework.model.attention.flash2.functions import flash2_attention

else:
    from cosmos_framework.model.attention.flash2.stubs import flash2_attention

__all__ = ["flash2_attention", "FLASH2_SUPPORTED"]
