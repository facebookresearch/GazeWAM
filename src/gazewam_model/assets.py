# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Explicit local assets for training and inference."""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any


def local_file(source: str | Path) -> Path:
    path = Path(source).expanduser()
    if "://" in str(source) or not path.is_file():
        raise FileNotFoundError(f"Expected a local file: {source}")
    return path


def local_directory(source: str | Path) -> Path:
    path = Path(source).expanduser()
    if "://" in str(source) or not path.is_dir():
        raise FileNotFoundError(f"Expected a local directory: {source}")
    return path


def checkpoint_directory(source: str | Path) -> Path:
    """DCP model directory; optimizer shards are unnecessary for inference."""
    path = local_directory(source)
    if (path / "model").is_dir():
        path = path / "model"
    if not (path / ".metadata").is_file() or not any(path.glob("*.distcp")):
        raise FileNotFoundError(f"Incomplete DCP model directory: {path}")
    return path


@lru_cache(maxsize=512)
def _verify_preview(path: str, size: int, mtime_ns: int, expected: str) -> None:
    digest = hashlib.new("sha1", usedforsecurity=False)
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Preview bytes differ from the frozen source: {path}")


def preview_file(source: str) -> Path:
    """Resolve the original preview basename, including paths stored in old NPZs."""
    root = local_directory(os.environ["NYMERIA_RAW_ROOT"])
    name = source.rstrip("/").rsplit("/", 1)[-1]
    records = json.loads(local_file(os.environ["NYMERIA_PREVIEW_MANIFEST"]).read_text())
    if name not in records:
        raise ValueError(f"Preview is absent from the frozen manifest: {name}")
    entry = records[name]
    relative = Path(entry["file"])
    path = local_file(root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Preview mapping escapes the dataset root")
    stat = path.stat()
    _verify_preview(str(path), stat.st_size, stat.st_mtime_ns, entry["sha1"])
    return path


def stage_model_assets() -> None:
    local_file(os.environ["WAN_VAE_PATH"])
    local_directory(os.environ["TOKENIZER_PATH"])
    local_directory(os.environ["QWEN_VLM_PATH"])


def sample_indices(args: Any) -> tuple[int, ...]:
    values = tuple(int(k) for k in args.sample_indices.split(","))
    if not values or len(set(values)) != len(values) or any(k < 0 for k in values):
        raise ValueError("Sample indices must be distinct nonnegative integers")
    return values
