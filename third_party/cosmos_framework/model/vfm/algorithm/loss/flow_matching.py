# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Rectified-flow matching loss (vision / action / sound modalities).

Extracted from OmniMoTModel._compute_flow_matching_loss. The loss math is
unchanged; the only structural change is that ``tensor_kwargs_fp32`` is now
passed explicitly instead of being read from ``self``.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from cosmos_framework.model.vfm.diffusion.rectified_flow import RectifiedFlow


def caption_mask_compensation(
    noisy_mask: torch.Tensor, masked_noisy_mask: torch.Tensor
) -> torch.Tensor:
    """Restore a window's weight after a caption mask, preserving conditioning.

    Counts are per window; channel/spatial broadcast factors cancel in N / K.
    An empty supervised prefix contributes zero, including when N is also zero.
    """
    # Citrine C6: keep the count and ratio on device, without scalar extraction.
    before = noisy_mask.sum(dtype=torch.float32)
    kept = masked_noisy_mask.sum(dtype=torch.float32)
    return torch.where(kept > 0, before / kept.clamp(min=1), torch.zeros_like(kept))


def compute_flow_matching_loss(
    pred: list[torch.Tensor],
    target: list[torch.Tensor],
    condition_mask: list[torch.Tensor],
    timesteps: torch.Tensor,
    has_valid_tokens: bool,
    rectified_flow: RectifiedFlow,
    tensor_kwargs_fp32: dict,
    loss_scale: float | None = None,
    raw_action_dim: list[torch.Tensor] | None = None,
    normalize_by_active: bool = False,
    loss_mask: Sequence[torch.Tensor | None] | None = None,
    compensate_caption_mask: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute flow matching loss for a modality.

    Args:
        pred: Predicted velocity field (list of tensors, one per sample).
        target: Target velocity field (list of tensors, one per sample).
            Under rectified flow the target is ``v = eps - x0``.
        condition_mask: Mask where 1 = clean/conditioning, 0 = noisy/generation (list of tensors).
        timesteps: Diffusion timesteps for time weighting. Shape [B,1] for
            base/teacher_forcing (all frames share one timestep) or [B,T_max]
            for diffusion_forcing (per-frame independent timesteps). Time weights
            are applied per-frame before averaging, so non-uniform weight functions
            are handled correctly.
        has_valid_tokens: Whether this modality has valid noisy tokens.
        rectified_flow: The rectified flow object for time weighting.
        tensor_kwargs_fp32: Dict of dtype/device kwargs forwarded to
            ``rectified_flow.train_time_weight``.
        loss_scale: Optional per-modality loss scale. Falls back to the global
            ``rectified_flow_training_config.loss_scale`` when *None*.
            (Currently unused inside the function body — scaling is applied at the
            call site in ``OmniMoTModel._compute_losses``. Kept in the signature
            to preserve the original API.)
        normalize_by_active: When True, normalize per-instance loss by the count of
            active (noisy) elements rather than all elements. Preserves the
            ``sum / active_count`` semantics needed for distillation critics where
            conditioned frames contribute no signal and should not dilute the
            denominator.
        loss_mask: Optional per-sample extra loss weight (list of tensors, same
            T-first shape as ``condition_mask[i]``: ``[T,1,1]`` vision / ``[T,1]``
            action). Multiplied into ``noisy_mask_i`` so frames with mask 0 are still
            NOISED (kept as generation targets) but contribute NO loss. When *None*
            (all existing callers), behavior is byte-identical. Used to stop
            supervising latents beyond a sub-action boundary.
        compensate_caption_mask: Multiply each masked window by N / K, where N
            and K count noisy targets before and after the caption mask. Preserves
            the existing full-tensor denominator and unmasked loss scale. Mutually
            exclusive with ``normalize_by_active``, which already removes masked
            targets from the denominator.

    Returns:
        tuple: A tuple containing two elements:
            - Flow matching loss (or dummy loss for gradient consistency).
            - Per-instance loss (or dummy loss for gradient consistency).
    """
    if compensate_caption_mask and normalize_by_active:
        raise ValueError(
            "compensate_caption_mask and normalize_by_active are mutually exclusive"
        )
    if not has_valid_tokens:
        # Dummy loss to maintain backward graph consistency across ranks
        dummy_loss = 0.0 * sum(p.sum() for p in pred)
        return dummy_loss, dummy_loss.unsqueeze(0)  # make per-instance loss 1-D

    # condition_mask[i] is T-first with trailing singletons: [T,1,1] vision, [T,1] action.
    # tw_i gets the same shape so w(σ_t) broadcasts element-wise over non-T dims.
    per_instance_losses = []
    per_instance_weighted_losses = []

    for i in range(len(pred)):
        T_i = condition_mask[i].shape[0]
        sqerr_i = (pred[i] - target[i]) ** 2  # vision:[C,T,H,W]  action/sound:[T,D]
        noisy_mask_i = 1.0 - condition_mask[i]  # vision:[T,1,1]  action/sound:[T,1]
        compensation = None
        if loss_mask is not None and loss_mask[i] is not None:
            # Zero supervision beyond the sub-action boundary (frames stay noised as
            # generation targets; only their loss is dropped). No-op when loss_mask is None.
            masked_noisy_mask_i = noisy_mask_i * loss_mask[i].to(noisy_mask_i)
            if compensate_caption_mask:
                compensation = caption_mask_compensation(
                    noisy_mask_i, masked_noisy_mask_i
                )
            noisy_mask_i = masked_noisy_mask_i
        if raw_action_dim is not None and raw_action_dim[i] is not None:
            sqerr_i = sqerr_i[:, : raw_action_dim[i]]
        if normalize_by_active:
            active_count = (
                noisy_mask_i.sum() * (sqerr_i.numel() // noisy_mask_i.numel())
            ).clamp(min=1)
            per_instance_losses.append(
                (sqerr_i * noisy_mask_i).sum() / active_count
            )  # []
        else:
            per_instance_losses.append((sqerr_i * noisy_mask_i).mean())  # []

        ts_i = (
            timesteps[i, :T_i] if timesteps.dim() > 1 else timesteps[i]
        )  # DF:[T_i]  TF:[1]
        tw_i = rectified_flow.train_time_weight(
            ts_i, tensor_kwargs_fp32
        )  # DF:[T_i]  TF:[1]
        tw_i = tw_i.reshape(
            -1, *([1] * (condition_mask[i].ndim - 1))
        )  # vision:[T_i,1,1]  action/sound:[T_i,1]
        if normalize_by_active:
            per_instance_weighted_losses.append(
                (sqerr_i * tw_i * noisy_mask_i).sum() / active_count
            )
        else:
            per_instance_weighted_losses.append((sqerr_i * tw_i * noisy_mask_i).mean())

        if compensation is not None:
            per_instance_losses[-1] = per_instance_losses[-1] * compensation
            per_instance_weighted_losses[-1] = (
                per_instance_weighted_losses[-1] * compensation
            )

    per_instance_loss = torch.stack(per_instance_losses)  # [B]
    per_instance_weighted_loss = torch.stack(per_instance_weighted_losses)  # [B]
    return (
        per_instance_weighted_loss.mean(),  # []
        per_instance_loss,  # [B]
    )


def subaction_boundary_loss_masks(
    sequence_plans: list | None,
    condition_mask: list,
    ndim: int,
) -> list | None:
    """Build a per-sample loss mask (list, aligned with ``condition_mask``) from the
    sub-action boundary on each ``SequencePlan``; ``None`` when no plan carries a
    boundary (the default -> byte-identical loss). ``ndim`` is 3 for vision
    (``[T,1,1]``) or 2 for action (``[T,1]``). Frames with index > boundary get mask
    0 (kept noised, unsupervised). Returns ``None`` (safe no-op) if the plan list is
    absent or its length doesn't match ``condition_mask`` (e.g. multi-vision-item
    history samples), so it can never misalign.

    Lives here (module-level, torch-only) rather than on ``OmniMoTModel`` so it stays
    unit-testable without importing the full model graph -- that heavy import's CUDA init
    is unreliable under the CI test sandbox.
    """
    field = "subaction_boundary_vision" if ndim == 3 else "subaction_boundary_action"
    if (
        sequence_plans is None
        or len(sequence_plans) != len(condition_mask)
        or not any(getattr(p, field, None) is not None for p in sequence_plans)
    ):
        return None
    masks: list = []
    for i, cm in enumerate(condition_mask):
        bnd = getattr(sequence_plans[i], field, None)
        if bnd is None:
            masks.append(None)  # full supervision for this sample
            continue
        t = cm.shape[0]
        m = torch.ones((t,) + (1,) * (ndim - 1), dtype=cm.dtype, device=cm.device)
        b = max(0, min(int(bnd), t - 1))
        if b + 1 < t:
            m[b + 1 :] = 0.0
        masks.append(m)
    return masks
