# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Copyright (c) Meta Platforms, Inc. and affiliates.

"""
Imaginaire4 Attention Subpackage:
Unified implementation for all Attention implementations.

Flash Attention v2 (flash2) backend checks
"""

from functools import partial

import torch
from cosmos_framework.model.attention.checks import (
    attention_param_checks,
    attention_tensor_checks,
)
from cosmos_framework.model.attention.flash2 import FLASH2_SUPPORTED
from cosmos_framework.model.attention.flash2.meta import get_bwd_dtypes, get_fwd_dtypes
from cosmos_framework.model.attention.masks import CausalType
from cosmos_framework.model.attention.utils import get_arch_tag, log_or_raise_error


def flash2_attention_check(
    query_shape: torch.Size,
    key_shape: torch.Size,
    value_shape: torch.Size,
    dtype: torch.dtype,
    device: torch.device,
    requires_grad: bool,
    is_causal: bool,
    causal_type: CausalType,
    is_varlen: bool,
    deterministic: bool = False,
    raise_error: bool = False,
) -> bool:
    """
    Input validation function for the flash2 backend.

    Parameters:
        query_shape (torch.Size): Shape of 4-D query tensor (`[batch, seqlen, heads, head_dim]`).

        key_shape (torch.Size): Shape of 4-D key tensor (`[batch, seqlen_kv, heads_kv, head_dim]`).

        value_shape (torch.Size): Shape of 4-D value tensor (`[batch, seqlen_kv, heads_kv, head_dim_v]`).

        dtype (torch.dtype): Data type of tensors.

        device (torch.device): Device of tensors.

        requires_grad (bool): Whether tensors require gradients (training vs inference).

        is_causal (bool): whether or not causal masking is enabled.

        causal_type (CausalType): causal masking mode. Choices: `CausalType.TopLeft`,
            `CausalType.BottomRight`. Required when `is_causal = True`.

        is_varlen (bool): whether or not a variable length (varlen) use case. Must be inferred
            beforehand based on arguments such as seqlens_{Q,KV} or cumulative_seqlen_{Q,KV} being
            passed.

        deterministic (bool): Deterministic backward pass required.

        raise_error (bool): whether to raise an error if any checks fail or no backend is selected,
            instead of just returning False. Default is False.

    Returns:
        success (bool): whether use case is compatible with flash2 backend.

    """
    target_fn = partial(log_or_raise_error, raise_error=raise_error)

    if not FLASH2_SUPPORTED:
        target_fn(
            "Flash Attention v2 (flash2) is not supported in this environment. Run with debug logs to find out why, or choose another backend.",
            exception=RuntimeError,
        )
        return False

    # [LOCAL PATCH] Re-allow flash2 varlen (upstream 300faa1 hard-bans it here,
    # "banned due to instability"). flash2 is the ONLY dense attention backend on
    # A100 (SM80) -- flash3 is Hopper/SM90-only and natten is windowed-only -- so the
    # upstream ban leaves A100 with NO backend for Cosmos3-Nano's sequence-packed
    # (varlen) MoT attention, breaking every A100 run (training + inference) at
    # choose_backend(). The varlen impl is intact (functions.py ->
    # flash_attn_varlen_func) and is stable for this use case. H100 is unaffected
    # (choose_backend still prefers flash3 there). Upstream original was:
    #     if is_varlen:
    #         target_fn("Flash Attention v2 (flash2) varlen is banned ...", exception=ValueError)
    #         return False

    arch_tag = get_arch_tag(device)
    fwd_dtypes = get_fwd_dtypes(arch_tag)
    bwd_dtypes = get_bwd_dtypes(arch_tag)
    if not attention_tensor_checks(
        query_shape=query_shape,
        key_shape=key_shape,
        value_shape=value_shape,
        dtype=dtype,
        requires_grad=requires_grad,
        supported_dtypes_forward=fwd_dtypes,
        supported_dtypes_backward=bwd_dtypes,
        supports_mla=False,
        supports_gqa_mqa=True,
        raise_error=raise_error,
        backend_name="Flash Attention v2 (flash2)",
    ):
        target_fn(
            "Flash Attention v2 (flash2) does not support the given inputs.",
            exception=RuntimeError,
        )
        return False

    # Verifies causal_type is a CausalType instance when is_causal
    # Verifies DontCare is not used unless seqlen_q == seqlen_kv
    attention_param_checks(
        query_shape=query_shape,
        key_shape=key_shape,
        value_shape=value_shape,
        is_causal=is_causal,
        causal_type=causal_type,
    )

    if is_causal and causal_type not in [CausalType.BottomRight, CausalType.DontCare]:
        target_fn(
            "Flash Attention v2 only supports bottom-right causal masking.",
            exception=RuntimeError,
        )
        return False

    return True
