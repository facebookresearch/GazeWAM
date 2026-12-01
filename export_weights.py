# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Export complete EMA tensors, including custom gaze modules, without model coercion."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from bootstrap import activate


def main() -> None:
    activate()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-shard-mb", type=int, default=1024)
    args = parser.parse_args()
    import torch
    import torch.distributed.checkpoint as dcp
    from safetensors.torch import save_file
    from torch.distributed.checkpoint.metadata import TensorStorageMetadata

    source = (
        args.checkpoint / "model"
        if (args.checkpoint / "model").is_dir()
        else args.checkpoint
    )
    metadata = dcp.FileSystemReader(str(source)).read_metadata()
    tensors = {
        k: v
        for k, v in metadata.state_dict_metadata.items()
        if k.startswith("net_ema.") and isinstance(v, TensorStorageMetadata)
    }
    if not tensors or args.max_shard_mb <= 0:
        raise ValueError("Complete EMA metadata and a positive shard size are required")
    args.output.mkdir(parents=True, exist_ok=False)
    groups, group, size = [], [], 0
    for key, entry in sorted(tensors.items()):
        count = torch.empty((), dtype=entry.properties.dtype).element_size()
        count *= entry.size.numel()
        if group and size + count > args.max_shard_mb * 1024 * 1024:
            groups.append(group)
            group, size = [], 0
        group.append(key)
        size += count
    if group:
        groups.append(group)
    weight_map, checksums = {}, {}
    for index, keys in enumerate(groups):
        values = {
            k: torch.empty(tensors[k].size, dtype=tensors[k].properties.dtype)
            for k in keys
        }
        dcp.load(values, checkpoint_id=str(source))
        name = f"ema-{index + 1:05d}-of-{len(groups):05d}.safetensors"
        save_file(values, args.output / name)
        weight_map.update({k: name for k in keys})
        checksums[name] = hashlib.sha256((args.output / name).read_bytes()).hexdigest()
    manifest = {
        "format": "gazewam_ema_v1",
        "weight_map": weight_map,
        "sha256": checksums,
        "tensor_count": len(tensors),
        "keys_preserved": True,
        "metadata_sha256": hashlib.sha256(
            (source / ".metadata").read_bytes()
        ).hexdigest(),
    }
    (args.output / "model.safetensors.index.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
