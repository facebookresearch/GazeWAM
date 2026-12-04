# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from pathlib import Path
from typing import Any

import torch.distributed.checkpoint as dcp
from cosmos_framework.utils import log
from torch.distributed.checkpoint.filesystem import FileSystemReader
from torch.distributed.checkpoint.metadata import Metadata, STATE_DICT_TYPE


def _replace_keys_with_ema_keys(state_dict: STATE_DICT_TYPE) -> STATE_DICT_TYPE:
    """Rename runtime model parameters from ``net.`` to ``net_ema.``."""
    if not all(key.startswith("net.") for key in state_dict):
        raise ValueError(
            "State dict must start with net. keys when load_ema_to_reg is True"
        )
    return {
        "net_ema." + key[len("net.") :]: value for key, value in state_dict.items()
    }


class CustomLoadPlanner(dcp.DefaultLoadPlanner):
    """Load planner supporting skipped keys and EMA-to-runtime key mapping."""

    def __init__(
        self,
        flatten_state_dict: bool = True,
        flatten_sharded_tensors: bool = True,
        allow_partial_load: bool = False,
        keys_to_skip_loading: list[str] | None = None,
        load_ema_to_reg: bool = False,
    ) -> None:
        super().__init__(
            flatten_state_dict=flatten_state_dict,
            flatten_sharded_tensors=flatten_sharded_tensors,
            allow_partial_load=allow_partial_load,
        )
        self.keys_to_skip_loading = keys_to_skip_loading or []
        self.load_ema_to_reg = load_ema_to_reg
        if self.keys_to_skip_loading:
            log.info(
                "Skipping loading of keys that match the following patterns: "
                f"{self.keys_to_skip_loading}"
            )

    def set_up_planner(
        self,
        state_dict: STATE_DICT_TYPE,
        metadata: Metadata | None = None,
        is_coordinator: bool = False,
    ) -> None:
        state_dict = self._skip_keys_if_found(state_dict)

        if self.load_ema_to_reg:
            state_dict = _replace_keys_with_ema_keys(state_dict)

        super().set_up_planner(
            state_dict=state_dict,
            metadata=metadata,
            is_coordinator=is_coordinator,
        )

    def _skip_keys_if_found(
        self,
        state_dict: STATE_DICT_TYPE,
    ) -> dict[str, Any]:
        if not self.keys_to_skip_loading:
            return state_dict

        new_state_dict = {}
        for fqn, obj in state_dict.items():
            if any(skip_key in fqn for skip_key in self.keys_to_skip_loading):
                log.warning(f"Skipping loading of key: {fqn}")
                continue
            new_state_dict[fqn] = obj
        return new_state_dict


def load_model_state_dict_from_dcp(
    state_dict: STATE_DICT_TYPE,
    checkpoint_path: Path,
    *,
    load_ema_to_reg: bool = False,
) -> None:
    dcp.load(
        state_dict=state_dict,
        storage_reader=FileSystemReader(str(checkpoint_path)),
        planner=CustomLoadPlanner(load_ema_to_reg=load_ema_to_reg),
    )
