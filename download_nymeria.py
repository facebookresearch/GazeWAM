# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Download only the frozen sequences from the user's official NymeriaPlus manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

from bootstrap import activate


def verify(path: Path, size: int, sha1: str) -> None:
    h = hashlib.new("sha1", usedforsecurity=False)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    if path.stat().st_size != size or h.hexdigest() != sha1:
        raise ValueError(f"Official size/hash mismatch: {path.name}")


def download(artifact, root: Path) -> Path:
    if Path(artifact.filename).name != artifact.filename:
        raise ValueError("Artifact filename must be a basename")
    destination = root / "raw_artifacts" / artifact.sequence_id
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / artifact.filename
    if not target.is_file():
        partial = target.with_suffix(target.suffix + ".partial")
        with (
            urllib.request.urlopen(artifact.download_url, timeout=120) as source,
            partial.open("wb") as output,
        ):
            shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
        verify(partial, artifact.size_bytes, artifact.sha1)
        partial.replace(target)
    verify(target, artifact.size_bytes, artifact.sha1)
    return target


def main() -> None:
    root = activate()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--official-manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--verify-only", action="store_true")
    p.add_argument(
        "--sequences",
        type=Path,
        default=root / "data/sequences.json",
        help="JSON list of the frozen sequences to download, e.g. data/sequences_test.json",
    )
    a = p.parse_args()
    from gazewam_data.nymeria_public import (
        load_public_manifest,
        redacted_manifest,
        selected_artifacts,
    )

    manifest = load_public_manifest(a.official_manifest)
    frozen = {
        r["sequence_id"] for r in json.loads((root / "data/sequences.json").read_text())
    }
    ids = {r["sequence_id"] for r in json.loads(a.sequences.read_text())}
    if not ids <= frozen:
        raise ValueError("--sequences lists sequences outside data/sequences.json")
    if not ids.issubset(manifest["sequences"]):
        raise ValueError("Official release is missing frozen sequences")
    artifacts = selected_artifacts(manifest, sequence_ids=ids)
    a.output.mkdir(parents=True, exist_ok=True)
    previews = json.loads((root / "data/preview_manifest.json").read_text())
    for x in artifacts:
        if (
            x.artifact_key == "video_main_rgb"
            and previews[x.filename]["sha1"] != x.sha1
        ):
            raise ValueError("Official preview differs from the paper source")
        if a.verify_only:
            verify(
                a.output / "raw_artifacts" / x.sequence_id / x.filename,
                x.size_bytes,
                x.sha1,
            )
        else:
            download(x, a.output)
    (a.output / "source_catalog.json").write_text(
        json.dumps(redacted_manifest(manifest, artifacts), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
