# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""GazeWAM network: Cosmos3-Nano with gaze crops in the reasoner and gaze tokens.

* Reasoner: the 13 gaze-centered crops (256x256) go through the frozen Qwen3-VL ViT
  into 832 visual tokens of the reasoner prompt, which the generator reads through
  the shared attention. The ViT's intermediate-layer (DeepStack) features are added
  to the visual token states after the first reasoner decoder layers, so the frozen
  Qwen layers see images exactly as in native Qwen3-VL. Crops of frames without
  valid gaze are zeroed.
* Generator: the 13 clean rows appended to the action rows carry one gaze token per
  context frame, ``MLP(metadata_f) + embedding`` (zero-initialized).

The reasoner-side metadata modules (``gaze_roi_*``) stay at their zero-output
initialization and are not trained; they are part of the released parameters.
"""

from __future__ import annotations

import functools
from typing import Any, Optional

import torch
from cosmos_framework.data.vfm.sequence_packing import PackedSequence
from cosmos_framework.model.vfm.mot.cosmos3_vfm_network import (
    Cosmos3VFMNetwork,
    Cosmos3VFMNetworkConfig,
)
from cosmos_framework.model.vfm.vlm.qwen3_vl.utils import (
    prepare_multimodal_reasoner_inputs,
)
from gazewam_model.datasets.gazewam_dataset import (
    ACTION_ROWS,
    ACTION_ROWS_WITH_GAZE_TOKENS,
)
from gazewam_model.datasets.nymeria_gaze_crops import (
    GAZE_ROI_METADATA_DIM,
    GAZE_ROI_TOKENS_PER_FRAME,
)
from gazewam_model.datasets.nymeria_pose_actions import CONTEXT_FRAMES
from torch import nn


def gaze_metadata_mlp(hidden_size: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(GAZE_ROI_METADATA_DIM, 256),
        nn.SiLU(),
        nn.Linear(256, hidden_size),
    )


def init_like_reasoner_mlp(mlp: nn.Sequential, reasoner_mlp: nn.Sequential) -> None:
    """Zero output; first layer copied from the reasoner MLP's xavier draw.

    Copying instead of drawing again keeps the global RNG stream after init
    (diffusion noise, timesteps) identical to the model without gaze tokens.
    """
    source, first, output = reasoner_mlp[0], mlp[0], mlp[-1]
    assert isinstance(source, nn.Linear) and isinstance(first, nn.Linear)
    assert isinstance(output, nn.Linear)
    with torch.no_grad():
        first.weight.copy_(source.weight)
    nn.init.zeros_(first.bias)
    nn.init.zeros_(output.weight)
    nn.init.zeros_(output.bias)


class GazeWAMNetwork(Cosmos3VFMNetwork):
    """Cosmos3-Nano network with the gaze-crop reasoner prompt and 13 gaze tokens."""

    def __init__(self, language_model: nn.Module, config: Cosmos3VFMNetworkConfig):
        super().__init__(language_model, config)
        self.gaze_roi_metadata_mlp = gaze_metadata_mlp(self.hidden_size)
        self.gaze_roi_modality_embedding = nn.Parameter(torch.empty(self.hidden_size))
        # FSDP2 does not support scalar parameters; keep this as [1] so it
        # broadcasts identically while remaining shardable.
        self.gaze_roi_gate = nn.Parameter(torch.empty(1))
        self._deepstack_state: dict[str, Any] | None = None
        self.gaze_token_metadata_mlp = gaze_metadata_mlp(self.hidden_size)
        self.gaze_token_modality_embedding = nn.Parameter(torch.empty(self.hidden_size))

    def init_weights(self, buffer_device: torch.device | None):
        super().init_weights(buffer_device)
        first = self.gaze_roi_metadata_mlp[0]
        output = self.gaze_roi_metadata_mlp[-1]
        assert isinstance(first, nn.Linear) and isinstance(output, nn.Linear)
        nn.init.xavier_uniform_(first.weight)
        nn.init.zeros_(first.bias)
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)
        nn.init.zeros_(self.gaze_roi_modality_embedding)
        nn.init.ones_(self.gaze_roi_gate)
        init_like_reasoner_mlp(self.gaze_token_metadata_mlp, self.gaze_roi_metadata_mlp)
        nn.init.zeros_(self.gaze_token_modality_embedding)

    def install_deepstack_hooks(self) -> None:
        """Hook the first UND layers; must run after compile/AC/FSDP wrapping."""
        count = len(self.language_model.visual.deepstack_merger_list)
        layers = list(self.language_model.model.layers.children())
        if count == 0 or count > len(layers):
            raise ValueError(f"invalid DeepStack layer count {count}")
        for index in range(count):
            layers[index].register_forward_hook(
                functools.partial(self._add_deepstack, index)
            )

    def _add_deepstack(
        self, index: int, module: nn.Module, args: Any, output: Any
    ) -> Any:
        del module, args
        state = self._deepstack_state
        if state is None:
            return output
        pack, *rest = output
        if "causal_seq" not in pack or pack.get("is_sharded", False):
            raise ValueError("DeepStack injection expects an unsharded factored pack")
        positions = state.get("und_positions")
        if positions is None:
            causal = pack["_causal_indices"]
            visual = state["packed_indexes"].to(causal.device)
            size = int(torch.maximum(causal.max(), visual.max())) + 1
            inverse = torch.full((size,), -1, dtype=torch.long, device=causal.device)
            inverse[causal] = torch.arange(causal.numel(), device=causal.device)
            positions = inverse[visual]
            if bool((positions < 0).any()):
                raise ValueError("DeepStack visual tokens are not UND tokens")
            state["und_positions"] = positions
        und = pack["causal_seq"]
        updated = dict(pack)
        updated["causal_seq"] = und.index_add(
            0, positions, state["embeds"][index].to(dtype=und.dtype)
        )
        return (updated, *rest)

    def forward(self, packed_seq: PackedSequence, *args: Any, **kwargs: Any) -> dict:
        try:
            return super().forward(packed_seq, *args, **kwargs)
        finally:
            self._deepstack_state = None

    def _encode_text(
        self, packed_seq: PackedSequence
    ) -> tuple[torch.Tensor, torch.dtype]:
        packed, target_dtype = super()._encode_text(packed_seq)
        self._deepstack_state = None
        data = getattr(packed_seq, "gaze_roi_reasoner_data", None)
        if data is None:
            return packed, target_dtype
        if not hasattr(self.language_model, "visual"):
            raise ValueError("the gaze reasoner requires Qwen3-VL include_visual=True")

        prompt_ids = data["prompt_ids"]
        attention_mask = data["attention_mask"]
        with torch.no_grad():
            prompt_embeddings, visual_mask, deepstack, position_ids, _ = (
                prepare_multimodal_reasoner_inputs(
                    self.language_model,
                    input_ids=prompt_ids,
                    pixel_values=data["pixel_values"].flatten(0, 1),
                    image_grid_thw=data["image_grid_thw"].flatten(0, 1),
                    attention_mask=attention_mask,
                )
            )
        prompt_embeddings = prompt_embeddings.to(dtype=target_dtype)
        batch_size = prompt_ids.shape[0]
        expected_visual_tokens = CONTEXT_FRAMES * GAZE_ROI_TOKENS_PER_FRAME
        visual_counts = visual_mask.sum(dim=1)
        if visual_counts.tolist() != [expected_visual_tokens] * batch_size:
            raise ValueError(
                f"expected {expected_visual_tokens} visual tokens per sample, "
                f"got {visual_counts.tolist()}"
            )
        frame_shape = (
            batch_size,
            CONTEXT_FRAMES,
            GAZE_ROI_TOKENS_PER_FRAME,
            self.hidden_size,
        )
        valid = data["valid"].to(dtype=torch.bool)[:, :, None, None]
        visual = prompt_embeddings[visual_mask].reshape(frame_shape)
        visual = visual * valid.to(dtype=visual.dtype)
        metadata = self.gaze_roi_metadata_mlp(data["metadata"].to(dtype=target_dtype))
        residual = metadata + self.gaze_roi_modality_embedding.view(1, 1, -1)
        visual = visual + self.gaze_roi_gate * residual[:, :, None, :]
        prompt_embeddings = prompt_embeddings.clone()
        prompt_embeddings[visual_mask] = visual.reshape(-1, self.hidden_size)

        packed_position_ids = packed_seq.position_ids
        if not isinstance(packed_position_ids, torch.Tensor):
            raise TypeError("packed position IDs must be a tensor")
        lengths = attention_mask.sum(dim=1).tolist()
        visual_indexes: list[torch.Tensor] = []
        for batch_index, (length, sequence_indexes) in enumerate(
            zip(lengths, data["prompt_sequence_indexes"], strict=True)
        ):
            prompt_length = int(length)
            if sequence_indexes.numel() != prompt_length:
                raise ValueError("packed prompt length changed after tokenization")
            packed[sequence_indexes] = prompt_embeddings[batch_index, :prompt_length]
            packed_position_ids[:, sequence_indexes] = position_ids[
                :, batch_index, :prompt_length
            ].to(dtype=packed_position_ids.dtype)
            visual_indexes.append(
                sequence_indexes[visual_mask[batch_index, :prompt_length]]
            )
        self._deepstack_state = {
            "packed_indexes": torch.cat(visual_indexes),
            "embeds": [
                (embed.reshape(frame_shape) * valid.to(dtype=embed.dtype)).reshape(
                    -1, self.hidden_size
                )
                for embed in deepstack
            ],
        }
        return packed, target_dtype

    def _encode_action(
        self,
        packed_seq: PackedSequence,
        packed_sequence: torch.Tensor,
        target_dtype: torch.dtype,
        fps_action: Optional[torch.Tensor] = None,
    ) -> None:
        super()._encode_action(packed_seq, packed_sequence, target_dtype, fps_action)
        data = getattr(packed_seq, "gaze_roi_reasoner_data", None)
        if data is None:
            raise ValueError("gaze tokens require the gaze reasoner inputs")
        action = packed_seq.action
        if action is None or not isinstance(action.sequence_indexes, torch.Tensor):
            raise ValueError("gaze tokens require packed action indexes")
        metadata = data["metadata"].to(
            device=packed_sequence.device, dtype=target_dtype
        )
        tokens = self.gaze_token_metadata_mlp(metadata)
        tokens = tokens + self.gaze_token_modality_embedding.view(1, 1, -1)
        rows: list[torch.Tensor] = []
        offset = 0
        for shape in action.token_shapes:
            if shape != (ACTION_ROWS_WITH_GAZE_TOKENS,):
                raise ValueError(f"expected 57 action/gaze-token rows, got {shape}")
            rows.append(
                action.sequence_indexes[
                    offset + ACTION_ROWS : offset + ACTION_ROWS_WITH_GAZE_TOKENS
                ]
            )
            offset += ACTION_ROWS_WITH_GAZE_TOKENS
        if len(rows) != tokens.shape[0]:
            raise ValueError(f"{tokens.shape[0]} gaze token sets for {len(rows)} items")
        packed_sequence[torch.cat(rows)] = tokens.reshape(-1, self.hidden_size)
