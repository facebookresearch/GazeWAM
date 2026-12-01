# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Deterministic Parquet helpers used by the R5 exporter."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import pyarrow as pa
import pyarrow.parquet as pq


def write_parquet(
    path: Path,
    columns: Mapping[str, Any],
    *,
    metadata: Mapping[str, str] | None = None,
    row_group_size: int = 131072,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(columns)
    if metadata:
        encoded = {key.encode(): value.encode() for key, value in metadata.items()}
        table = table.replace_schema_metadata(encoded)
    pq.write_table(
        table,
        path,
        compression="zstd",
        compression_level=6,
        use_dictionary=True,
        write_statistics=True,
        row_group_size=row_group_size,
    )


def write_table(
    path: Path,
    table: pa.Table,
    *,
    metadata: Mapping[str, str] | None = None,
    row_group_size: int = 131072,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if metadata:
        encoded = {key.encode(): value.encode() for key, value in metadata.items()}
        table = table.replace_schema_metadata(encoded)
    pq.write_table(
        table,
        path,
        compression="zstd",
        compression_level=6,
        use_dictionary=True,
        write_statistics=True,
        row_group_size=row_group_size,
    )


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def sha256_file(path: Path, block_bytes: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_bytes):
            digest.update(block)
    return digest.hexdigest()


def artifact_record(path: Path, root: Path) -> dict[str, str | int]:
    return {
        "path": str(path.relative_to(root)),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }
