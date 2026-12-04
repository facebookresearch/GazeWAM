# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Stage a reviewed official archive layout into the R5 builder's local input tree."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

from bootstrap import activate
from download_nymeria import verify


def confined(root: Path, relative: str) -> Path:
    value = (root / relative).resolve()
    if not value.is_relative_to(root.resolve()):
        raise ValueError("Layout path escapes its root")
    return value


def stage_member(source: Path, member: str | None, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    if member is None:
        shutil.copyfile(source, target)
    else:
        with zipfile.ZipFile(source) as archive:
            info = archive.getinfo(member)
            if info.is_dir():
                raise ValueError("Expected a regular archive member")
            with archive.open(info) as inp, target.open("xb") as out:
                shutil.copyfileobj(inp, out, 8 * 1024 * 1024)


def main() -> None:
    root = activate()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument(
        "--layout",
        type=Path,
        required=True,
        help="Reviewed per-artifact source-member and destination mapping",
    )
    p.add_argument(
        "--sequences",
        type=Path,
        default=root / "data/sequences.json",
        help="JSON list of the sequences to stage",
    )
    a = p.parse_args()
    catalog = json.loads((a.raw_root / "source_catalog.json").read_text())
    layout = json.loads(a.layout.read_text())
    records = []
    for sequence in json.loads(a.sequences.read_text()):
        seq = sequence["sequence_id"]
        for rule in layout["members"]:
            key = rule["artifact_key"]
            if key == "audio" or "audio.vrs" in rule["destination"]:
                raise ValueError("Audio is excluded from this release")
            entry = catalog["sequences"][seq][key]
            source = confined(
                a.raw_root, "raw_artifacts/" + seq + "/" + entry["filename"]
            )
            verify(source, entry["file_size_bytes"], entry["sha1sum"])
            destination = confined(a.output_root, seq + "/" + rule["destination"])
            stage_member(source, rule.get("member"), destination)
            records.append(
                {
                    "sequence_id": seq,
                    "artifact_key": key,
                    "member": rule.get("member"),
                    "destination": str(
                        destination.relative_to(a.output_root.resolve())
                    ),
                    "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
                }
            )
    (a.output_root / "staging_manifest.json").write_text(
        json.dumps(records, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
