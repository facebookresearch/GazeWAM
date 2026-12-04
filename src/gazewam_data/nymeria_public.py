# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Select and record the NymeriaPlus artifacts that the data pipeline consumes."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REQUIRED_ARTIFACTS: frozenset[str] = frozenset(
    {
        "LICENSE",
        "body_processed",
        "body_raw",
        "eye_tracking",
        "metadata_json",
        "object_bounding_box",
        "recording_head_data_data_vrs",
        "slam",
        "slam_semidense_observations",
        "timesync_and_imu",
        "video_main_rgb",
    }
)


@dataclass(frozen=True, slots=True)
class PublicArtifact:
    sequence_id: str
    artifact_key: str
    filename: str
    download_url: str
    size_bytes: int
    sha1: str


def load_public_manifest(path: str | Path) -> dict[str, Any]:
    manifest_path = Path(path)
    with manifest_path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    return validate_public_manifest(value)


def validate_public_manifest(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError("NymeriaPlus manifest must be a JSON object")
    # The same page also offers the download file of the original Nymeria release.
    config = value.get("sequence_config")
    name = config.get("dataset_name") if isinstance(config, dict) else None
    if name != "NymeriaPlus":
        raise ValueError(
            f"not a NymeriaPlus download file (dataset_name: {name!r}): download "
            "nymeria_plus_download_urls.json for NymeriaPlus, not the file of the original "
            "Nymeria release, from https://www.projectaria.com/datasets/nymeria/"
        )
    if not isinstance(value.get("sequences"), dict):
        raise ValueError("manifest is missing sequences")
    return value


def selected_artifacts(
    manifest: dict[str, Any], *, sequence_ids: set[str] | None = None
) -> list[PublicArtifact]:
    sequences = manifest["sequences"]
    selected_keys = REQUIRED_ARTIFACTS
    artifacts: list[PublicArtifact] = []
    for sequence_id in sorted(sequences):
        if sequence_ids is not None and sequence_id not in sequence_ids:
            continue
        entries = sequences[sequence_id]
        missing = selected_keys - entries.keys()
        if missing:
            raise ValueError(
                f"{sequence_id}: the download file lacks {sorted(missing)}"
            )
        for artifact_key in sorted(selected_keys):
            entry = entries[artifact_key]
            artifacts.append(
                PublicArtifact(
                    sequence_id=sequence_id,
                    artifact_key=artifact_key,
                    filename=str(entry["filename"]),
                    download_url=str(entry["download_url"]),
                    size_bytes=int(entry["file_size_bytes"]),
                    sha1=str(entry["sha1sum"]),
                )
            )
    return artifacts


def redacted_manifest(
    source: dict[str, Any], artifacts: list[PublicArtifact]
) -> dict[str, Any]:
    sequences: dict[str, dict[str, dict[str, str | int]]] = defaultdict(dict)
    for artifact in artifacts:
        sequences[artifact.sequence_id][artifact.artifact_key] = {
            "filename": artifact.filename,
            "file_size_bytes": artifact.size_bytes,
            "sha1sum": artifact.sha1,
        }
    return {"sequence_config": source["sequence_config"], "sequences": dict(sequences)}
