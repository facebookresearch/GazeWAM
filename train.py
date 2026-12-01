# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Train GazeWAM with the frozen Cosmos implementation."""

from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path

from bootstrap import activate


def main() -> None:
    root = activate()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, required=True)
    args, trailing = parser.parse_known_args()
    from gazewam_model.launch import (
        configure_paths,
        configure_training_runtime,
        register_recipes,
    )

    configure_paths(args.paths)
    configure_training_runtime()
    register_recipes()
    sys.argv = [
        "train",
        f"--sft-toml={root / 'configs/gazewam.toml'}",
        "--",
        "job.wandb_mode=disabled",
        *(trailing[1:] if trailing[:1] == ["--"] else trailing),
    ]
    runpy.run_module("cosmos_framework.scripts.train", run_name="__main__")


if __name__ == "__main__":
    main()
