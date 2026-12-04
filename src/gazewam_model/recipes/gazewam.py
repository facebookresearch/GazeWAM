# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""GazeWAM training experiment.

Cosmos3-Nano action post-training with the frozen reasoner reading 13 gaze-centered
crops and the intent question, and 13 gaze tokens in the generator. The batch of 1,024
clips (16 ranks, batch 1, accumulation 64) mixes four pools by integer rank ratio:
``RankPartitionedDataLoader`` pins every rank to one pool, so each batch holds 448
random, 128 look-then-touch (target neither nearest nor faced), 128 other
look-then-touch and 320 look-only clips.
"""

from __future__ import annotations

import copy

from cosmos_framework.data.vfm.processors import build_processor_lazy
from cosmos_framework.utils.lazy_config import LazyCall as L
from gazewam_model.datasets.gazewam_dataset import get_gazewam_dataset, MODEL_ACTION_DIM
from gazewam_model.models.gazewam_model import GazeWAMModel
from gazewam_model.recipes.base_action import base_action_recipe
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf

DATASET_ROOT = "${oc.env:NYMERIA_WDS_ROOT,assets/main}"
# (pool, dataset split, rank ratio); the order fixes the rank-to-pool assignment.
POOLS: tuple[tuple[str, str, int], ...] = (
    ("random", "train", 7),
    ("v3", "train.V3", 2),
    ("v4_not_v3", "train.V4_not_V3", 2),
    ("hard_negative", "train.RN_only", 5),
)
_GRAD_ACCUMULATION = 64
_PER_RANK_BATCH_SIZE = 1024 // (16 * _GRAD_ACCUMULATION)
# Both losses average over the whole window including the clean context; scaling the
# Cosmos3-Nano weight of 10 by the window ratio (12/9 latent frames, 44/33 action rows)
# keeps each noisy element at its official weight.
_VIDEO_LOSS_WEIGHT = 10.0 * 12 / 9
_ACTION_LOSS_WEIGHT = 10.0 * 44 / 33
_LOGGING_ITER = 50
# Parameters added on top of Cosmos3-Nano. The reasoner-side gaze modules stay at
# their zero-output initialisation (not trained); the gaze-token modules are trained
# with a 5x learning rate.
_FROZEN_REASONER_GAZE_MODULES = (
    "gaze_roi_metadata_mlp",
    "gaze_roi_modality_embedding",
    "gaze_roi_gate",
)
_GAZE_TOKEN_MODULES = ("gaze_token_metadata_mlp", "gaze_token_modality_embedding")
_GAZE_TOKEN_LR_MULTIPLIER = 5.0


def _dataset(split: str) -> dict:
    return L(get_gazewam_dataset)(
        root=DATASET_ROOT,
        split=split,
        tokenizer_config="${model.config.vlm_config.tokenizer}",
        cfg_dropout_rate=0.1,
        resolution="480",
        max_action_dim="${model.config.max_action_dim}",
        max_shards=None,
    )


def gazewam_recipe() -> dict:
    recipe = copy.deepcopy(base_action_recipe)
    OmegaConf.set_struct(recipe, False)
    recipe["job"]["project"] = "gazewam"
    recipe["job"]["group"] = "gazewam"
    recipe["job"]["name"] = "gazewam"
    model_config = recipe["model"]["config"]
    model_config["max_action_dim"] = MODEL_ACTION_DIM
    model_config["num_embodiment_domains"] = 1
    model_config["joint_attn_implementation"] = "two_way"
    model_config["video_temporal_causal"] = False
    model_config["max_num_tokens_after_packing"] = -1
    model_config["tokenizer"]["encode_exact_durations"] = [45]
    model_config["vlm_config"]["model_instance"]["config"]["include_visual"] = True
    model_config["vlm_config"]["pretrained_weights"]["enabled"] = True
    model_config["vlm_config"]["pretrained_weights"]["backbone_path"] = (
        "${oc.env:QWEN_VLM_PATH}"
    )
    # Credentials are used only for s3:// backbones; the Qwen weights are a local directory.
    model_config["vlm_config"]["pretrained_weights"]["credentials_path"] = ""
    model_config["vlm_config"]["pretrained_weights"]["enable_gcs_patch_in_boto3"] = (
        False
    )
    model_config["vlm_config"]["tokenizer"] = L(build_processor_lazy)(
        tokenizer_type="${oc.env:TOKENIZER_PATH,Qwen/Qwen3-VL-8B-Instruct}",
        config_variant="hf",
    )
    model_config["rectified_flow_training_config"]["loss_scale"] = _VIDEO_LOSS_WEIGHT
    model_config["rectified_flow_training_config"]["action_loss_weight"] = (
        _ACTION_LOSS_WEIGHT
    )
    recipe["model"] = L(GazeWAMModel)(config=model_config, _recursive_=False)
    optimizer = recipe["optimizer"]
    optimizer["lr"] = 7.071067811865475e-05
    optimizer["keys_to_select"].extend(_GAZE_TOKEN_MODULES)
    for key in _GAZE_TOKEN_MODULES:
        optimizer["lr_multipliers"][key] = _GAZE_TOKEN_LR_MULTIPLIER
    recipe["scheduler"]["cycle_lengths"] = [10000]
    recipe["trainer"]["max_iter"] = 10000
    recipe["trainer"]["grad_accum_iter"] = _GRAD_ACCUMULATION
    recipe["trainer"]["logging_iter"] = _LOGGING_ITER
    recipe["trainer"]["run_validation"] = False
    recipe["checkpoint"]["save_iter"] = 500
    recipe["checkpoint"]["keys_to_skip_loading"].extend(
        _FROZEN_REASONER_GAZE_MODULES + _GAZE_TOKEN_MODULES
    )
    loader = recipe["dataloader_train"]
    loader["dataset_name"] = "gazewam"
    loader["max_samples_per_batch"] = _PER_RANK_BATCH_SIZE
    loader["dataloader"]["num_workers"] = 4
    loader["dataloader"]["datasets"] = {
        name: {"ratio": ratio, "dataset": _dataset(split)}
        for name, split, ratio in POOLS
    }
    return recipe


gazewam = gazewam_recipe()
ConfigStore.instance().store(
    group="experiment", package="_global_", name="gazewam", node=gazewam
)
