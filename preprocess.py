# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Run the frozen data pipeline against explicit local input and output directories."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import shutil
import sys
from pathlib import Path

from bootstrap import activate


STAGES = {
    "windows": ("pipeline.make_gaze_intent_windows", "main"),
    "stage-a": ("pipeline.build_gaze_intent_dataset", "main"),
    "latents": ("latents.nymeria_gaze_intent_latent_cache", "run"),
    "finalize": ("pipeline.finalize_gaze_intent_dataset", "main"),
}


def generate_labels(sequences: list[dict], r5: Path, work: Path) -> None:
    from gazewam_data.labels import inputs, refined_labels, strict_labels

    inputs.LOCAL = str(work / "objects")
    for row in sequences:
        if row["split"] != "train":
            continue
        seq = row["sequence_id"]
        destination = work / "objects" / seq
        destination.mkdir(parents=True, exist_ok=True)
        for relative in inputs.FILES:
            shutil.copyfile(
                r5 / "sequences" / seq / relative, destination / Path(relative).name
            )
        for name, implementation in (
            ("out_ctx", strict_labels),
            ("out_ctx3", refined_labels),
        ):
            output = work / name
            output.mkdir(exist_ok=True)
            result = implementation.process((seq, str(output)))
            if not (output / f"{seq}.json").is_file():
                raise RuntimeError(f"Label generation failed: {result}")


def main() -> None:
    root = activate()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*STAGES, "r5", "labels"))
    parser.add_argument("--r5-root", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    args, trailing = parser.parse_known_args()
    os.environ["GAZEWAM_R5_ROOT"] = str(args.r5_root.resolve())
    os.environ["NYMERIA_RAW_ROOT"] = str(args.raw_root.resolve())
    if args.stage in ("r5", "labels"):
        # The later stages take their own --sequences, so it is parsed only here.
        listing = argparse.ArgumentParser()
        listing.add_argument(
            "--sequences", type=Path, default=root / "data/sequences.json"
        )
        sequences = json.loads(listing.parse_args(trailing).sequences.read_text())
    if args.stage == "labels":
        generate_labels(sequences, args.r5_root, args.work_root)
        return
    if args.stage == "r5":
        from gazewam_data.r5_builder import build_r5_sequence

        catalog = json.loads((args.raw_root / "source_catalog.json").read_text())
        manifest_rows = []
        for row in sequences:
            seq = row["sequence_id"]
            build_r5_sequence(
                sequence_id=seq,
                input_root=args.work_root / seq,
                output_root=args.r5_root / "sequences" / seq,
                split=row["split"],
                source_catalog={
                    "artifacts": {
                        key: dict(value, sha1=value["sha1sum"])
                        for key, value in catalog["sequences"][seq].items()
                    },
                    "r5_staging": {
                        "public_mirror_sequence_root": str(
                            args.raw_root.resolve() / "raw_artifacts" / seq
                        )
                    },
                },
            )
            success = args.r5_root / "sequences" / seq / "_SUCCESS.json"
            manifest_rows.append(
                dict(
                    row, success_sha256=hashlib.sha256(success.read_bytes()).hexdigest()
                )
            )
        (args.r5_root / "dataset_manifest.json").write_text(
            json.dumps({"sequences": manifest_rows}, indent=2) + "\n"
        )
        return
    module, function = STAGES[args.stage]
    sys.argv = [args.stage, *trailing]
    if args.stage == "latents":
        # Stage A records this resolved path in every sample; latents compares it verbatim.
        sys.argv += ["--r5-root", os.environ["GAZEWAM_R5_ROOT"]]
    implementation = importlib.import_module(f"gazewam_data.{module}")
    getattr(implementation, function)()


if __name__ == "__main__":
    main()
