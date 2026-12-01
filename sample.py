# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Generate GazeWAM samples for a frozen selection without changing their seed identities."""

from __future__ import annotations

import argparse
import json
import runpy
import sys
from pathlib import Path

from bootstrap import activate

# Evaluator options whose value is a file path; resolved here so that relative
# paths refer to the caller's working directory.
_PATH_OPTIONS = ("--counterfactual", "--clip-indexes")


def _resolve_paths(trailing: list[str]) -> list[str]:
    resolved = list(trailing)
    for index, flag in enumerate(resolved):
        for option in _PATH_OPTIONS:
            if flag == option and index + 1 < len(resolved):
                resolved[index + 1] = str(Path(resolved[index + 1]).resolve())
            elif flag.startswith(f"{option}="):
                resolved[index] = f"{option}={Path(flag.split('=', 1)[1]).resolve()}"
    return resolved


def main() -> None:
    root = activate()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--sample-indices",
        default="0,1,2,6,7",
        help="comma-separated sample indices k; sample k of a clip uses seed 1701 + output_index + k * 1e6",
    )
    parser.add_argument(
        "--split",
        choices=("test.candidate", "test"),
        default="test.candidate",
        help="dataset split holding the selection's shards: test.candidate for the "
        "scored and counterfactual selections, test for the ordinary-clip selections",
    )
    args, trailing = parser.parse_known_args()
    from gazewam_model.inference_runtime import prepare_inference_launch
    from gazewam_release.runtime import guard_release_imports

    launch_rank = prepare_inference_launch()[0]
    guard_release_imports(root)
    from gazewam_model.launch import configure_paths, register_recipes
    from gazewam_release.protocol import validate_selection

    trailing = _resolve_paths(trailing)
    validate_selection(args.selection, root / "data")
    for index, flag in enumerate(trailing):
        if flag == "--counterfactual":
            validate_selection(Path(trailing[index + 1]), root / "data")
        elif flag.startswith("--counterfactual="):
            validate_selection(Path(flag.split("=", 1)[1]), root / "data")
    configure_paths(args.paths)
    register_recipes()
    sys.argv = [
        "sample",
        "--checkpoint-path",
        str(args.checkpoint),
        "--selection",
        str(args.selection.resolve()),
        "--dataset-root",
        str(args.dataset_root),
        "--split",
        args.split,
        "--output-dir",
        str(args.output_dir),
        "--sample-indices",
        args.sample_indices,
        "--save-future-video-res",
        "256",
        *trailing,
    ]
    runpy.run_module("gazewam_model.eval_serving.generate", run_name="__main__")
    from gazewam_release.runtime import module_provenance

    ledger = args.output_dir / f"release_modules_rank{launch_rank:03d}.json"
    ledger.write_text(json.dumps(module_provenance(root), indent=2) + "\n")


if __name__ == "__main__":
    main()
