# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Filesystem adapter for the frozen preprocessing routines."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any


def _path(value: str) -> Path:
    if "://" in value:
        raise ValueError("Preprocessing accepts local paths only")
    return Path(value)


def transfer(args: list[str]) -> None:
    operation = args[0]
    if operation == "mkdirs":
        _path(args[-1]).mkdir(parents=True, exist_ok=True)
        return
    if operation not in ("get", "put"):
        raise ValueError(f"Unsupported filesystem operation: {operation}")
    source, target = _path(args[-2]), _path(args[-1])
    target.parent.mkdir(parents=True, exist_ok=True)
    if operation == "get" and "--length" in args:
        offset = int(args[args.index("--offset") + 1]) if "--offset" in args else 0
        length = int(args[args.index("--length") + 1])
        with source.open("rb") as reader, target.open("wb") as writer:
            reader.seek(offset)
            writer.write(reader.read(length))
        return
    if source.resolve() != target.resolve():
        shutil.copyfile(source, target)


class LocalPathManager:
    def open(self, path: str, mode: str = "r", **kwargs: Any) -> Any:
        return _path(path).open(mode, **kwargs)

    def exists(self, path: str) -> bool:
        return _path(path).exists()

    def mkdirs(self, path: str) -> None:
        _path(path).mkdir(parents=True, exist_ok=True)

    def get_local_path(self, path: str, **kwargs: Any) -> str:
        return str(_path(path))
