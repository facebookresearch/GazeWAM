# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Restore exported EMA tensors to the DCP format used by the frozen inference loader."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from bootstrap import activate


def main() -> None:
    activate()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch.distributed.checkpoint as dcp
    from safetensors.torch import load_file

    manifest = json.loads((args.source / "model.safetensors.index.json").read_text())
    values = {}
    for name, expected in manifest["sha256"].items():
        file = args.source / name
        if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Weight shard differs: {name}")
        loaded = load_file(file)
        if values.keys() & loaded.keys():
            raise ValueError("Duplicate tensor names")
        values.update(loaded)
    if set(values) != set(manifest["weight_map"]):
        raise ValueError("Incomplete EMA tensors")
    args.output.mkdir(parents=True, exist_ok=False)
    dcp.save(values, checkpoint_id=str(args.output))


if __name__ == "__main__":
    main()
