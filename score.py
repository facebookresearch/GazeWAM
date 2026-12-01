# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Run a GazeWAM evaluation scorer (src/gazewam_eval/scorers) on local inputs."""

from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
from pathlib import Path

from bootstrap import activate

MODULES = (
    "build_cache",
    "decision_metrics",
    "false_reach",
    "at_least_k",
    "thresholds",
    "lookonly",
    "cf_target_distractor",
    "cf_controls",
    "cf_decouple",
    "cf_choice",
    "video_features",
    "video_metrics",
    "motion_metrics",
    "standard_metrics",
    "ordinary_clips",
    "train_motion_encoder",
    "export_train_motion",
)


def main() -> None:
    root = activate()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("module", choices=MODULES)
    p.add_argument(
        "--settings",
        type=Path,
        help="JSON environment settings for local scoring inputs",
    )
    a, trailing = p.parse_known_args()
    from gazewam_release.protocol import SAMPLE_INDICES

    os.environ["KS"] = ",".join(map(str, SAMPLE_INDICES))
    os.environ["STEP"] = "000010000"
    if a.settings:
        values = json.loads(a.settings.read_text())
        for name, value in values.items():
            os.environ[name] = str(value)
    from gazewam_release.protocol import check, validate_selection

    check(root / "data")
    if os.environ.get("STRICTV_SELECTION"):
        validate_selection(Path(os.environ["STRICTV_SELECTION"]), root / "data")
    for arg in trailing:
        path = Path(arg)
        if path.is_file() and path.suffix == ".json":
            value = json.loads(path.read_text())
            if (
                isinstance(value, list)
                and value
                and "sample_id" in value[0]
                and "output_index" in value[0]
                and "samples" not in value[0]
            ):
                validate_selection(path, root / "data")
    sys.argv = [a.module, *[x for x in trailing if x != "--"]]
    # alter_sys lets worker processes find the scorer's functions under __main__.
    runpy.run_module(
        "gazewam_eval.scorers." + a.module, run_name="__main__", alter_sys=True
    )


if __name__ == "__main__":
    main()
