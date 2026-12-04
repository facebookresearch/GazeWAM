# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""GazeWAM model: Cosmos3-Nano action post-training with gaze crops and gaze tokens.

The model stages the cached video latents, the reasoner prompt with the 13 gaze
crops and the gaze metadata for training and inference, and places the 13 gaze
tokens: each takes the 3D RoPE position of the video token at frame ``f``'s gaze
cell, with the temporal index of action row ``f - 1`` (frame ``f``'s time). The
action loss covers the 29 action channels; future gaze rows without a valid
measurement contribute no loss.
"""

from __future__ import annotations

from typing import Any

import torch
from cosmos_framework.data.vfm.sequence_packing import PackedSequence
from cosmos_framework.model.vfm.mot.cosmos3_vfm_network import Cosmos3VFMNetworkConfig
from cosmos_framework.model.vfm.mot.parallelize_vfm_network import (
    parallelize_vfm_network,
)
from cosmos_framework.model.vfm.omni_mot_model import OmniMoTModel
from cosmos_framework.model.vfm.utils import safetensors_loader
from cosmos_framework.model.vfm.utils.data_and_condition import GenerationDataClean
from cosmos_framework.utils import misc
from cosmos_framework.utils.flags import DEVICE, Device
from cosmos_framework.utils.lazy_config import instantiate as lazy_instantiate
from gazewam_model.datasets.gazewam_dataset import (
    ACTION_DIM,
    action_loss_masks,
    ACTION_ROWS,
    ACTION_ROWS_WITH_GAZE_TOKENS,
)
from gazewam_model.models.gazewam_network import GazeWAMNetwork
from gazewam_model.models.model_inputs import (
    batch_tensor,
    disable_cached_latent_spatial_crop,
    inference_prompt_id_batches,
    pad_prompt_ids,
    precomputed_video_latent_batch,
    prompt_sequence_indexes,
    validate_cached_video_latent_shapes,
)
from torch import nn

# Context latent frame of each of the 13 context frames (Wan2.2 VAE, 4x temporal).
_CONTEXT_LATENT_BY_FRAME = (0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3)


def _align_gaze_token_position_ids(
    packed_sequence: PackedSequence,
    preview_uv: torch.Tensor,
    valid: torch.Tensor,
) -> None:
    """Give each of the 13 gaze tokens the 3D RoPE position of its gaze cell."""
    if packed_sequence.action is None or packed_sequence.vision is None:
        raise ValueError("gaze tokens require packed action and vision")
    action_indexes = packed_sequence.action.sequence_indexes
    vision_indexes = packed_sequence.vision.sequence_indexes
    position_ids = packed_sequence.position_ids
    if not isinstance(action_indexes, torch.Tensor) or not isinstance(
        vision_indexes, torch.Tensor
    ):
        raise TypeError("packed modality indexes must be tensors")
    if not isinstance(position_ids, torch.Tensor):
        raise TypeError("packed position IDs must be a tensor")

    action_offset = 0
    vision_offset = 0
    for batch_index, ((action_time,), (vision_time, height, width)) in enumerate(
        zip(
            packed_sequence.action.token_shapes,
            packed_sequence.vision.token_shapes,
            strict=True,
        )
    ):
        if action_time != ACTION_ROWS_WITH_GAZE_TOKENS or vision_time < 4:
            raise ValueError("unexpected gaze-token modality shape")
        for frame_index, latent_index in enumerate(_CONTEXT_LATENT_BY_FRAME):
            uv = preview_uv[batch_index, frame_index]
            if not bool(valid[batch_index, frame_index]):
                uv = torch.tensor([0.5, 0.5], dtype=uv.dtype, device=uv.device)
            column = int(torch.round(uv[0] * (width - 1)).clamp(0, width - 1))
            row = int(torch.round(uv[1] * (height - 1)).clamp(0, height - 1))
            source = vision_indexes[
                vision_offset + latent_index * height * width + row * width + column
            ]
            token = action_indexes[action_offset + ACTION_ROWS + frame_index]
            if position_ids.ndim == 2:
                position_ids[:, token] = position_ids[:, source]
                if frame_index > 0:
                    action_source = action_indexes[action_offset + frame_index - 1]
                    position_ids[0, token] = position_ids[0, action_source]
            else:
                position_ids[token] = position_ids[source]
        action_offset += action_time
        vision_offset += vision_time * height * width


def _align_gaze_token_positions(
    packed_sequence: PackedSequence, data: dict[str, torch.Tensor]
) -> None:
    # Position and validity both come from the metadata (its column 6 equals
    # gaze_roi_valid unless an evaluation decouples the tokens from the crops).
    preview_uv = (data["metadata"][..., 0:2].float() + 1.0) / 2.0
    _align_gaze_token_position_ids(
        packed_sequence, preview_uv, data["metadata"][..., 6] > 0.5
    )


class GazeWAMModel(OmniMoTModel):
    """Cached-latent Cosmos3-Nano model with the gaze reasoner prompt and gaze tokens."""

    # The 13 clean gaze-token rows enter the stock per-element action mean.
    action_loss_correction = ACTION_ROWS_WITH_GAZE_TOKENS / ACTION_ROWS

    def get_data_and_condition(
        self, data_batch: dict[str, torch.Tensor], iteration: int = 1
    ) -> GenerationDataClean:
        if "gaze_target_valid" not in data_batch:
            raise ValueError("GazeWAM batches must carry gaze_target_valid")
        self._gaze_target_valid = batch_tensor(data_batch["gaze_target_valid"], 1)
        cached = data_batch.get("video_latent")
        if cached is None:
            return super().get_data_and_condition(data_batch, iteration)
        cached_latents = precomputed_video_latent_batch(cached)
        self._video_latent_queue = list(cached_latents)
        expected = len(self._video_latent_queue)
        try:
            with disable_cached_latent_spatial_crop(data_batch):
                result = super().get_data_and_condition(data_batch, iteration)
            if self._video_latent_queue:
                raise ValueError(
                    f"consumed {expected - len(self._video_latent_queue)} of "
                    f"{expected} cached video latents"
                )
            validate_cached_video_latent_shapes(cached_latents, result.x0_tokens_vision)
            return result
        finally:
            del self._video_latent_queue

    @torch.no_grad()
    def encode(self, state: torch.Tensor) -> torch.Tensor:
        cached = getattr(self, "_video_latent_queue", None)
        if cached is None:
            return super().encode(state)
        if not cached:
            raise ValueError("received more video items than cached latents")
        return cached.pop(0).to(**self.tensor_kwargs)

    def _compute_flow_matching_loss(self, *args: Any, **kwargs: Any) -> Any:
        raw_action_dim = kwargs.get("raw_action_dim")
        if raw_action_dim is None:
            return super()._compute_flow_matching_loss(*args, **kwargs)
        dims = [int(value.item()) for value in raw_action_dim]
        if dims != [ACTION_DIM] * len(dims):
            raise ValueError(f"unexpected raw action dimensions: {dims}")
        if kwargs.get("loss_mask") is not None:
            raise ValueError("the GazeWAM loss does not combine with other loss masks")
        target_valid = getattr(self, "_gaze_target_valid", None)
        if target_valid is None:
            raise ValueError("gaze_target_valid was not captured for this batch")
        self._gaze_target_valid = None
        rows = int(kwargs["condition_mask"][0].shape[0])
        kwargs["loss_mask"] = action_loss_masks(
            target_valid.to(kwargs["condition_mask"][0].device), rows, ACTION_DIM
        )
        loss, per_instance = super()._compute_flow_matching_loss(*args, **kwargs)
        return (
            loss * self.action_loss_correction,
            per_instance * self.action_loss_correction,
        )

    def _pack_input_sequence(self, *args: Any, **kwargs: Any) -> PackedSequence:
        prompt_ids = args[1] if len(args) > 1 else kwargs["input_text_indexes"]
        packed_sequence = super()._pack_input_sequence(*args, **kwargs)
        sequence_indexes = prompt_sequence_indexes(
            packed_sequence, prompt_ids, self.llm_special_tokens
        )
        packed_sequence.gaze_roi_prompt_sequence_indexes = sequence_indexes
        inference_data = getattr(self, "_inference_reasoner_data", None)
        if inference_data is not None:
            prompt_tensor, attention_mask = pad_prompt_ids(
                prompt_ids, int(self.vlm_tokenizer.pad_token_id or 0)
            )
            packed_sequence.gaze_roi_reasoner_data = {
                **inference_data,
                "prompt_ids": prompt_tensor.to(device=DEVICE, non_blocking=True),
                "attention_mask": attention_mask.to(device=DEVICE, non_blocking=True),
                "prompt_sequence_indexes": [
                    value.to(device=DEVICE, non_blocking=True)
                    for value in sequence_indexes
                ],
            }
            _align_gaze_token_positions(packed_sequence, inference_data)
        return packed_sequence

    def _get_inference_text_tokens(
        self, data_batch: dict, has_negative_prompt: bool
    ) -> tuple[list[list[int]], list[list[int]]]:
        del has_negative_prompt
        return inference_prompt_id_batches(data_batch)

    @torch.no_grad()
    def generate_samples_from_batch(
        self, data_batch: dict[str, Any], **kwargs: Any
    ) -> dict[str, list[torch.Tensor]]:
        required = (
            "gaze_roi_pixel_values",
            "gaze_roi_image_grid_thw",
            "gaze_roi_metadata",
            "gaze_roi_valid",
            "gaze_roi_uncond_text_token_ids",
        )
        missing = [key for key in required if key not in data_batch]
        if missing:
            raise ValueError(f"inference batch is missing: {missing}")
        if hasattr(self, "_inference_reasoner_data"):
            raise RuntimeError("inference is not reentrant")
        self._inference_reasoner_data = {
            "pixel_values": batch_tensor(data_batch["gaze_roi_pixel_values"], 2).to(
                device=DEVICE, non_blocking=True
            ),
            "image_grid_thw": batch_tensor(data_batch["gaze_roi_image_grid_thw"], 2).to(
                device=DEVICE, non_blocking=True
            ),
            "metadata": batch_tensor(data_batch["gaze_roi_metadata"], 2).to(
                device=DEVICE, non_blocking=True
            ),
            "valid": batch_tensor(data_batch["gaze_roi_valid"], 1).to(
                device=DEVICE, non_blocking=True
            ),
        }
        try:
            return super().generate_samples_from_batch(data_batch, **kwargs)
        finally:
            del self._inference_reasoner_data

    def memory_init_training(
        self,
        gen_data_clean: GenerationDataClean,
        data_batch: dict[str, torch.Tensor],
        input_text_indexes: list[list[int]],
    ) -> tuple[GenerationDataClean, dict]:
        gen_data_clean, memory_info = super().memory_init_training(
            gen_data_clean, data_batch, input_text_indexes
        )
        prompt_ids, attention_mask = pad_prompt_ids(
            input_text_indexes, int(self.vlm_tokenizer.pad_token_id or 0)
        )
        metadata = batch_tensor(data_batch["gaze_roi_metadata"], 2)
        batch_size = metadata.shape[0]
        pixel_values = batch_tensor(data_batch["gaze_roi_pixel_values"], 2)
        image_grid_thw = batch_tensor(data_batch["gaze_roi_image_grid_thw"], 2)
        valid = batch_tensor(data_batch["gaze_roi_valid"], 1)
        if pixel_values.shape[0] != batch_size:
            raise ValueError("gaze ROI pixel batch does not match metadata batch")
        memory_info["gaze_roi_reasoner_data"] = {
            "prompt_ids": prompt_ids,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
            "metadata": metadata,
            "valid": valid,
        }
        return gen_data_clean, memory_info

    def pre_noise_memory_hook(
        self,
        packed_sequence: PackedSequence,
        gen_data_clean: GenerationDataClean,
        memory_info: dict,
    ) -> dict:
        del gen_data_clean
        data = memory_info["gaze_roi_reasoner_data"]
        data = {
            key: value.to(device=DEVICE, non_blocking=True)
            for key, value in data.items()
        }
        data["prompt_sequence_indexes"] = [
            value.to(device=DEVICE, non_blocking=True)
            for value in packed_sequence.gaze_roi_prompt_sequence_indexes
        ]
        packed_sequence.gaze_roi_reasoner_data = data
        _align_gaze_token_positions(packed_sequence, data)
        return memory_info

    def load_pretrained_model_if_needed(
        self,
        *,
        has_resumable_checkpoint: bool,
        has_load_path: bool,
    ) -> None:
        # Keep the Cosmos3-Nano reasoner/generator weights restored from the base
        # checkpoint and load only the Qwen3-VL ``visual.*`` (ViT) weights.
        enabled = self.vlm_config.pretrained_weights.enabled
        self.vlm_config.pretrained_weights.enabled = False
        try:
            super().load_pretrained_model_if_needed(
                has_resumable_checkpoint=has_resumable_checkpoint,
                has_load_path=has_load_path,
            )
        finally:
            self.vlm_config.pretrained_weights.enabled = enabled
        if has_resumable_checkpoint:
            return
        pretrained = self.vlm_config.pretrained_weights

        def load_visual(net: nn.Module) -> None:
            safetensors_loader.load_vlm_model(
                model=net.language_model,
                checkpoint_path=pretrained.backbone_path,
                credential_path=pretrained.credentials_path,
                parallel_dims=self.parallel_dims,
                skip_patterns=[r"(?!visual\.).*"],
            )

        print("[gazewam] loading only Qwen3-VL model.visual.* weights")
        load_visual(self.net)
        if self.config.ema.enabled:
            load_visual(self.net_ema)

    def build_net(self, dtype: torch.dtype):
        with torch.device("meta"):
            assert self.vlm_config.model_instance is not None
            language_model = lazy_instantiate(self.vlm_config.model_instance)
            num_train_timesteps = (
                self.config.rectified_flow_inference_config.num_train_timesteps
            )
            network_config = Cosmos3VFMNetworkConfig(
                vlm_config=language_model.config,
                latent_patch_size=self.config.diffusion_expert_config.patch_spatial,
                latent_downsample_factor=self.config.latent_downsample_factor,
                latent_channel_size=self.config.state_ch,
                max_latent_h=self.config.diffusion_expert_config.max_vae_latent_side_after_patchify,
                max_latent_w=self.config.diffusion_expert_config.max_vae_latent_side_after_patchify,
                max_latent_t=self.config.state_t,
                rope_h_extrapolation_ratio=self.config.diffusion_expert_config.rope_h_extrapolation_ratio,
                rope_w_extrapolation_ratio=self.config.diffusion_expert_config.rope_w_extrapolation_ratio,
                rope_t_extrapolation_ratio=self.config.diffusion_expert_config.rope_t_extrapolation_ratio,
                enable_fps_modulation=self.config.diffusion_expert_config.enable_fps_modulation,
                base_fps=self.config.diffusion_expert_config.base_fps,
                vision_gen=self.config.vision_gen,
                action_gen=self.config.action_gen,
                sound_gen=self.config.sound_gen,
                position_embedding_type=self.config.diffusion_expert_config.position_embedding_type,
                joint_attn_implementation=self.config.joint_attn_implementation,
                timestep_scale=1.0
                / float(num_train_timesteps)
                * self.config.diffusion_expert_config.timestep_range,
                action_dim=self.config.max_action_dim,
                num_embodiment_domains=self.config.num_embodiment_domains,
                temporal_compression_factor_vision=self.tokenizer_vision_gen.temporal_compression_factor,
                natten_parameter_list=self.config.natten_parameter_list,
                video_temporal_causal=self.config.video_temporal_causal,
                sound_dim=self.config.sound_dim,
                sound_latent_fps=self.config.sound_latent_fps,
            )
            network_config._attn_implementation_internal = "eager"
            net = GazeWAMNetwork(
                language_model=language_model,
                config=network_config,
            )
            net.pad_for_cuda_graphs = self.config.compile.use_cuda_graphs
        self.install_attention_dispatch(net)
        net = parallelize_vfm_network(
            net,
            parallel_dims=self.parallel_dims,
            compile_config=self.config.compile,
            ac_config=self.config.activation_checkpointing,
        )
        with misc.timer("meta to cuda and broadcast model states"):
            net = net.to(dtype=dtype)
            net.to_empty(device=DEVICE)
            if DEVICE == Device.CUDA:
                net.init_weights(buffer_device=DEVICE)
        net.install_deepstack_hooks()
        return net
