# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Convert the public Cosmos3-Nano release into the base DCP checkpoint used for training.

Runs the frozen framework's converter. ``--checkpoint-path`` is either the catalog name
``Cosmos3-Nano`` (downloads nvidia/Cosmos3-Nano from Hugging Face) or a local snapshot
of that repository. The paper's base checkpoint was converted from revision
03c14e74a6dd; later revisions keep the same transformer and vision-encoder files.

usage: python convert_base_checkpoint.py -o assets/cosmos3_nano_dcp --checkpoint-path Cosmos3-Nano
"""

from __future__ import annotations

import runpy

from bootstrap import activate


def main() -> None:
    activate()
    runpy.run_module(
        "cosmos_framework.scripts.convert_model_to_dcp", run_name="__main__"
    )


if __name__ == "__main__":
    main()
