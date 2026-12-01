# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Record public-runtime startup capability without claiming unrun GPU parity."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

from bootstrap import activate


def main() -> None:
    root = activate()
    from gazewam_release.runtime import guard_release_imports, module_provenance

    guard_release_imports(root)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, required=True)
    a = p.parse_args()
    result = {
        "framework_import": False,
        "cuda_available": False,
        "full_model_parity": False,
        "runtime_startup": False,
    }
    import torch

    result.update(
        torch_version=torch.__version__,
        cuda_build=torch.version.cuda,
        cuda_available=torch.cuda.is_available(),
    )
    try:
        importlib.import_module("cosmos_framework.inference.inference")
        result["framework_import"] = True
    except (ImportError, OSError) as error:
        result["framework_import_error"] = str(error)
    if result["cuda_available"]:
        from gazewam_model.launch import configure_training_runtime

        result["gpu"] = torch.cuda.get_device_name()
        try:
            configure_training_runtime()
            result["runtime_startup"] = True
        except (ImportError, OSError, RuntimeError) as error:
            result["runtime_startup_error"] = str(error)
    result["modules"] = module_provenance(root)
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(result, indent=2) + "\n")
    if not result["framework_import"] or not result["runtime_startup"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
