# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

from typing import Any, TYPE_CHECKING

import torch
from cosmos_framework.data.shard_resume import SHARD_RESUME_KEY
from cosmos_framework.utils import log
from cosmos_framework.utils.callback import Callback

if TYPE_CHECKING:
    from cosmos_framework.data.vfm.joint_dataloader import PackingDataLoader
    from cosmos_framework.model._base import ImaginaireModel


class ShardDataLoaderStateCallback(Callback):
    checkpoint_component: str = "dataloader"

    def __init__(self, loader: PackingDataLoader) -> None:
        super().__init__()
        self.loader = loader
        tracker = loader.shard_resume_tracker
        if tracker is None:
            raise ValueError("Shard dataloader callback requires an enabled tracker")
        self.tracker = tracker
        self._pending_records: list[dict[str, int]] | None = None

    def has_checkpoint_state(self) -> bool:
        return True

    def state_dict(self) -> dict[str, Any]:
        if self._pending_records is not None:
            raise RuntimeError("Cannot checkpoint an unfinished training batch")
        return self.tracker.state_dict()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if self.loader._started:
            raise RuntimeError("Load shard bookmarks before starting dataloader workers")
        self.tracker.load_state_dict(state_dict)
        log.info(
            f"Loaded shard bookmarks for source_rank={self.tracker.source_rank}: "
            f"{self.tracker.workers}",
            rank0_only=False,
        )

    def start(self) -> None:
        self.loader.start()

    def on_training_step_batch_start(
        self,
        model: ImaginaireModel,
        data: dict[str, Any],
        iteration: int = 0,
    ) -> None:
        if self._pending_records is not None:
            raise RuntimeError("The preceding training batch has not completed")
        self._pending_records = [dict(record) for record in data.pop(SHARD_RESUME_KEY)]

    def on_training_step_batch_end(
        self,
        model: ImaginaireModel,
        data_batch: dict[str, Any],
        output_batch: dict[str, Any],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        if self._pending_records is None:
            raise RuntimeError("Training batch ended without shard records")
        self.tracker.acknowledge(self._pending_records)
        self._pending_records = None
