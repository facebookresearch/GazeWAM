# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

import copy
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

SHARD_RESUME_KEY: str = "_shard_resume"
SHARD_RESUME_VERSION: int = 1


def _nonnegative_int(value: object, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"Invalid shard resume {name}: {value!r}")
    return value


def _copy_bookmarks(
    workers: Mapping[int, Mapping[str, int]],
) -> dict[int, dict[str, int]]:
    result = {}
    for worker_id, bookmark in workers.items():
        worker_id = _nonnegative_int(worker_id, "worker_id")
        if set(bookmark) != {"epoch", "shard_position"}:
            raise ValueError(f"Invalid shard resume bookmark: {bookmark!r}")
        result[worker_id] = {
            key: _nonnegative_int(value, key) for key, value in bookmark.items()
        }
    return result


class ShardResumeSource:
    """Picklable worker configuration for replaying a saved shard occurrence."""

    def __init__(
        self, source_rank: int, worker_states: dict[int, dict[str, int]]
    ) -> None:
        self.source_rank = _nonnegative_int(source_rank, "source_rank")
        self.worker_states = _copy_bookmarks(worker_states)

    def start(self, worker_id: int, default_epoch: int) -> tuple[int, int]:
        bookmark = self.worker_states.get(worker_id)
        if bookmark is None:
            return _nonnegative_int(default_epoch, "epoch"), 0
        return bookmark["epoch"], bookmark["shard_position"]

    def record(
        self, worker_id: int, sequence: int, epoch: int, shard_position: int
    ) -> dict[str, int]:
        return {
            "source_rank": self.source_rank,
            "worker_id": worker_id,
            "sequence": sequence,
            "epoch": epoch,
            "shard_position": shard_position,
        }


class ShardResumeTracker:
    """Track a consumed prefix per worker and checkpoint its last shard."""

    def __init__(
        self,
        source_rank: int,
        loader_identity: dict[str, Any],
        num_workers: int,
        initial_epoch: int = 0,
    ) -> None:
        self.source_rank = _nonnegative_int(source_rank, "source_rank")
        self.loader_identity = copy.deepcopy(loader_identity)
        self.num_workers = max(1, num_workers)
        initial_epoch = _nonnegative_int(initial_epoch, "initial_epoch")
        self.workers: dict[int, dict[str, int]] = {
            worker_id: {"epoch": initial_epoch, "shard_position": 0}
            for worker_id in range(self.num_workers)
        }
        self._next_sequence: dict[int, int] = Counter()
        self._pending: dict[int, dict[int, tuple[int, int]]] = defaultdict(dict)

    def acknowledge(self, records: Iterable[Mapping[str, int]]) -> None:
        for record in records:
            source_rank = _nonnegative_int(record["source_rank"], "source_rank")
            # Context-parallel ranks receive copies of the owning rank's batch.
            if source_rank != self.source_rank:
                continue
            worker_id = _nonnegative_int(record["worker_id"], "worker_id")
            if worker_id >= self.num_workers:
                raise ValueError(f"Unknown shard resume worker {worker_id}")
            sequence = _nonnegative_int(record["sequence"], "sequence")
            cursor = (
                _nonnegative_int(record["epoch"], "epoch"),
                _nonnegative_int(record["shard_position"], "shard_position"),
            )
            if sequence < self._next_sequence[worker_id]:
                continue
            pending = self._pending[worker_id]
            if sequence in pending and pending[sequence] != cursor:
                raise ValueError("Conflicting shard resume records for one sample")
            pending[sequence] = cursor
            self._advance(worker_id)

    def _advance(self, worker_id: int) -> None:
        pending = self._pending[worker_id]
        sequence = self._next_sequence[worker_id]
        # Lookahead packing can consume a later sample while an earlier one waits.
        while sequence in pending:
            epoch, shard_position = pending.pop(sequence)
            previous = self.workers.get(worker_id)
            if previous is not None and (epoch, shard_position) < (
                previous["epoch"],
                previous["shard_position"],
            ):
                raise ValueError("Shard resume position moved backwards")
            self.workers[worker_id] = {
                "epoch": epoch,
                "shard_position": shard_position,
            }
            sequence += 1
        self._next_sequence[worker_id] = sequence

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SHARD_RESUME_VERSION,
            "source_rank": self.source_rank,
            "loader_identity": copy.deepcopy(self.loader_identity),
            "workers": _copy_bookmarks(self.workers),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("schema_version") != SHARD_RESUME_VERSION:
            raise ValueError("Unsupported shard resume checkpoint version")
        if state.get("source_rank") != self.source_rank:
            raise ValueError("Shard resume checkpoint belongs to another rank")
        if state.get("loader_identity") != self.loader_identity:
            raise ValueError("Shard resume dataset, seed or partition layout changed")
        workers = _copy_bookmarks(state["workers"])
        if set(workers) != set(range(self.num_workers)):
            raise ValueError("Shard resume checkpoint worker set does not match the loader")
        self.workers = workers
        # Replaying the bookmarked shard creates new sample sequences from zero.
        self._next_sequence.clear()
        self._pending.clear()
