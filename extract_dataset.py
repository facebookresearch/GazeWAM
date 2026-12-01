# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Extract the frozen derived-data ZIP with exact membership and SHA256 verification."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

from bootstrap import activate
from prepare_dataset import digest


def extract(archive: Path, destination: Path, manifest: dict) -> None:
    if digest(archive) != manifest["archive_sha256"]:
        raise ValueError("Frozen dataset ZIP checksum differs")
    with zipfile.ZipFile(archive) as source:
        names = source.namelist()
        if len(names) != len(set(names)) or set(names) != set(manifest["files"]):
            raise ValueError("Frozen dataset archive membership differs")
        for name in names:
            target = (destination / name).resolve()
            if not target.is_relative_to(destination.resolve()):
                raise ValueError("Archive path escapes release root")
            if target.is_file():
                if digest(target) != manifest["files"][name]:
                    raise ValueError(
                        "Existing payload differs; use a clean extraction directory"
                    )
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_suffix(target.suffix + ".partial")
            with source.open(name) as inp, partial.open("xb") as out:
                import shutil

                shutil.copyfileobj(inp, out, 8 * 1024 * 1024)
            if digest(partial) != manifest["files"][name]:
                partial.unlink()
                raise ValueError(f"Dataset member differs: {name}")
            partial.replace(target)


def main() -> None:
    root = activate()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--destination", type=Path, default=root)
    a = p.parse_args()
    manifest = json.loads((root / "DATA_PAYLOAD.json").read_text())
    a.destination.mkdir(parents=True, exist_ok=True)
    extract(a.archive, a.destination, manifest)


if __name__ == "__main__":
    main()
