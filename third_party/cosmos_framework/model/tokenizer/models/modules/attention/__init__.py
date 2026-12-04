# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Attention mechanisms for sparse tensors.

This module provides attention implementations:
    - full_attn: Full self-attention and cross-attention
    - modules: Multi-head attention module with RoPE support
"""

from cosmos_framework.model.tokenizer.models.modules.attention.full_attn import (
    sparse_scaled_dot_product_attention,
    tensor_dense_scaled_dot_product_attention,
    tensor_varlen_scaled_dot_product_attention,
)
from cosmos_framework.model.tokenizer.models.modules.attention.modules import (
    RotaryPositionEmbedder,
    SparseMultiHeadAttention,
    SparseMultiHeadRMSNorm,
)

__all__ = [
    "sparse_scaled_dot_product_attention",
    "tensor_dense_scaled_dot_product_attention",
    "tensor_varlen_scaled_dot_product_attention",
    "RotaryPositionEmbedder",
    "SparseMultiHeadAttention",
    "SparseMultiHeadRMSNorm",
]
