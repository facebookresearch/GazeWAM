# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Verify the frozen evaluation protocol and the checksum of every release file."""

from __future__ import annotations

import hashlib
import json

from bootstrap import activate


def main() -> None:
    root = activate()
    from gazewam_release.protocol import check

    result = check(root / "data")
    manifest = json.loads((root / "provenance/release_sha256.json").read_text())
    for relative, expected in manifest.items():
        if hashlib.sha256((root / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Release file has changed: {relative}")
    print(json.dumps({**result, "verified_files": len(manifest)}, indent=2))


if __name__ == "__main__":
    main()
