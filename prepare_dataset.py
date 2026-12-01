# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Verify frozen training shards and retain only published evaluation members."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path

from bootstrap import activate


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def selected_shard(source: Path, target: Path, members: list[str]) -> None:
    wanted = {f"{sid}.npz" for sid in members}
    partial = target.with_suffix(".partial")
    with tarfile.open(source) as original, tarfile.open(partial, "w") as output:
        found = set()
        for member in original:
            if member.name not in wanted:
                continue
            if not member.isfile() or member.name in found:
                raise ValueError("Invalid or duplicate sample member")
            output.addfile(member, original.extractfile(member))
            found.add(member.name)
    if found != wanted:
        partial.unlink(missing_ok=True)
        raise ValueError(f"Missing frozen samples: {sorted(wanted - found)}")
    partial.replace(target)


def main() -> None:
    root = activate()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("main", "loc0405"), required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--split",
        choices=("all", "train", "test"),
        default="all",
        help="prepare only the training or the evaluation shards (test needs ~5%% of the bytes)",
    )
    args = parser.parse_args()
    specification = root / "data/datasets" / args.group
    manifest = json.loads((specification / "shards.json").read_text())
    if args.split != "all":
        manifest = [e for e in manifest if e["file"].split("/")[0] == args.split]
    args.output_root.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for entry in manifest:
        source, target = (
            args.source_root / entry["file"],
            args.output_root / entry["file"],
        )
        if source.resolve() == target.resolve():
            raise ValueError("Source and publication dataset must be separate")
        if digest(source) != entry["source_sha256"]:
            raise ValueError(f"Source shard differs: {entry['file']}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if entry["members"] is None:
            shutil.copyfile(source, target)
        else:
            selected_shard(source, target, entry["members"])
        hashes[entry["file"]] = digest(target)
    metadata = json.loads((specification / "metadata_template.json").read_text())
    for sequence in metadata["sequences"]:
        for record in sequence["records"]:
            if record["path"] in hashes:
                record["sha256"] = hashes[record["path"]]
    for cells in metadata["cells"].values():
        for cell in cells.values():
            for record in cell["records"]:
                if record["path"] in hashes:
                    record["sha256"] = hashes[record["path"]]
    for sequence in metadata["sequences"]:
        sequence["samples"] = sum(int(r["samples"]) for r in sequence["records"])
    for cells in metadata["cells"].values():
        for cell in cells.values():
            cell["samples"] = sum(int(r["samples"]) for r in cell["records"])
    metadata["publication_shard_count"] = len(hashes)
    shutil.copytree(
        specification / "index", args.output_root / "index", dirs_exist_ok=True
    )
    (args.output_root / "dataset_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    (args.output_root / "shards_sha256.json").write_text(
        json.dumps(hashes, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
