# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Require all model and framework imports to come from this release tree."""

from __future__ import annotations

import hashlib
import importlib.abc
import importlib.machinery
import sys
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType

PUBLIC_PACKAGES = (
    "cosmos_framework",
    "gazewam_model",
    "gazewam_data",
    "gazewam_eval",
    "gazewam_release",
)


def matches(name: str, prefixes: tuple[str, ...]) -> bool:
    return any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes)


def require_local(name: str, origin: str | None, root: Path) -> None:
    if origin is None or not Path(origin).resolve().is_relative_to(root):
        raise ImportError(
            f"Release module resolved outside the release tree: {name}: {origin}"
        )


def require_local_namespace(
    name: str, spec: ModuleSpec | None, root: Path
) -> list[str]:
    """Namespace packages (directories without __init__.py) have no origin file."""
    locations = list(spec.submodule_search_locations or []) if spec else []
    if spec is None or spec.origin is not None or not locations:
        raise ImportError(f"Release module resolved outside the release tree: {name}")
    for location in locations:
        require_local(name, location, root)
    return sorted(
        str(Path(location).resolve().relative_to(root)) for location in locations
    )


class ReleaseImports(importlib.abc.MetaPathFinder):
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    def find_spec(self, fullname, path=None, target=None):
        if not matches(fullname, PUBLIC_PACKAGES):
            return None
        specification = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if specification is None:
            raise ModuleNotFoundError(f"Release module is missing: {fullname}")
        if specification.origin is None:
            require_local_namespace(fullname, specification, self.root)
        else:
            require_local(fullname, specification.origin, self.root)
        return specification


def module_provenance(root: Path) -> dict[str, dict[str, str]]:
    root = root.resolve()
    result = {}
    for name, module in tuple(sys.modules.items()):
        if not matches(name, PUBLIC_PACKAGES) or not isinstance(module, ModuleType):
            continue
        origin = getattr(module, "__file__", None)
        if origin is None:
            locations = require_local_namespace(name, module.__spec__, root)
            result[name] = {"namespace": ",".join(locations)}
            continue
        require_local(name, origin, root)
        source = Path(origin).resolve()
        result[name] = {
            "file": str(source.relative_to(root)),
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        }
    return result


def guard_release_imports(root: Path) -> None:
    module_provenance(root)
    if not any(
        isinstance(finder, ReleaseImports) and finder.root == root.resolve()
        for finder in sys.meta_path
    ):
        sys.meta_path.insert(0, ReleaseImports(root))
