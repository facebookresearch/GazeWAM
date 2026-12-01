# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Compare complete fixed-seed inference outputs with immutable reference data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bootstrap import activate


def main() -> None:
    root = activate()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, action="append", required=True)
    parser.add_argument("--conditions", default="")
    parser.add_argument(
        "--sample-indices", default="0,1,2,6,7", help="the sample indices k to check"
    )
    parser.add_argument("--clip-indexes", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--allow-sampling-differences",
        action="store_true",
        help="report, rather than fail on, differences in generated actions; reruns in the "
        "paper configuration differ slightly because cuDNN autotunes its kernels",
    )
    args = parser.parse_args()
    from gazewam_release.predictions import compare
    from gazewam_release.protocol import validate_selection

    rows = validate_selection(args.selection, root / "data")
    if args.clip_indexes:
        keep = set(json.loads(args.clip_indexes.read_text())[args.selection.name])
        rows = [row for row in rows if row["output_index"] in keep]
        if len(rows) != len(keep):
            raise ValueError("Clip indices are outside the frozen selection")
    conditions = args.conditions.split(",") if args.conditions else [""]
    result = compare(
        rows,
        conditions,
        args.candidate_root,
        args.reference_root,
        exact_generated=not args.allow_sampling_differences,
        sample_indices=tuple(int(k) for k in args.sample_indices.split(",")),
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
