# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Check inference coverage, sampling identity and exact uncompressed arrays."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from gazewam_release.protocol import SAMPLE_INDICES


def stem(index: int, condition: str, k: int) -> str:
    middle = f"_{condition}" if condition else ""
    return f"{index:05d}{middle}_k{k}"


def inventory(roots: list[Path], expected: set[str]) -> dict[str, Path]:
    files = {}
    for root in roots:
        if not root.is_dir():
            raise ValueError(f"Prediction root does not exist: {root}")
        for directory, _children, names in os.walk(root):
            for name in names:
                if not name.endswith(".json") or name[:-5] not in expected:
                    continue
                key = name[:-5]
                if key in files:
                    raise ValueError(f"Duplicate inference identity: {key}")
                files[key] = Path(directory) / name
    return files


def identity_error(path: Path, row: dict, condition: str, k: int) -> str | None:
    record = json.loads(path.read_text())
    expected = {
        "sample_id": row["sample_id"],
        "output_index": row["output_index"],
        "k": k,
        "condition": condition,
        "sampling_seed": 1701 + row["output_index"] + k * 1_000_000,
    }
    wrong = [key for key, value in expected.items() if record.get(key) != value]
    return f"Sampling identity differs: {', '.join(wrong)}" if wrong else None


def array_errors(
    candidate: Path, reference: Path, exact_generated: bool = True
) -> tuple[list[str], dict[str, float]]:
    errors, differences = [], {}
    with (
        np.load(candidate, allow_pickle=False) as new,
        np.load(reference, allow_pickle=False) as old,
    ):
        required = {"target", "generated", "gaze_valid"}
        if set(new.files) != required or set(old.files) != required:
            return ["Prediction array names differ"], {}
        for name in sorted(required):
            left, right = new[name], old[name]
            if left.shape != right.shape or left.dtype != right.dtype:
                errors.append(f"{name}: shape or dtype differs")
                continue
            if not np.isfinite(left).all() or not np.isfinite(right).all():
                errors.append(f"{name}: nonfinite values")
                continue
            if name in ("target", "generated") and (
                left.ndim != 2 or left.shape[0] != 32
            ):
                errors.append(f"{name}: expected 32 future action rows")
            delta = np.abs(left.astype(np.float64) - right.astype(np.float64))
            differences[name] = float(delta.max(initial=0))
            # Sampled actions are only reproducible bit for bit when kernel selection is
            # fixed (the paper configuration lets cuDNN autotune); targets always are.
            if left.tobytes() != right.tobytes() and (
                exact_generated or name != "generated"
            ):
                errors.append(f"{name}: values differ")
    return errors, differences


def compare(
    rows: list[dict],
    conditions: list[str],
    candidate: Path,
    references: list[Path],
    exact_generated: bool = True,
    sample_indices: tuple[int, ...] = SAMPLE_INDICES,
) -> dict:
    expected = {
        stem(row["output_index"], condition, k): (row, condition, k)
        for row in rows
        for condition in conditions
        for k in sample_indices
    }
    if (
        not rows
        or not conditions
        or len(expected) != len(rows) * len(conditions) * len(sample_indices)
    ):
        raise ValueError("Empty or duplicate frozen prediction identities")
    candidate_files = inventory([candidate], set(expected))
    reference_files = inventory(references, set(expected))
    missing_candidate = sorted(set(expected) - candidate_files.keys())
    missing_reference = sorted(set(expected) - reference_files.keys())
    failures, max_difference = {}, {}
    checked = 0
    for key in sorted(candidate_files.keys() & reference_files.keys()):
        row, condition, k = expected[key]
        new, old = candidate_files[key], reference_files[key]
        errors = [
            error
            for error in (
                identity_error(new, row, condition, k),
                identity_error(old, row, condition, k),
            )
            if error
        ]
        if (
            not new.with_suffix(".npz").is_file()
            or not old.with_suffix(".npz").is_file()
        ):
            errors.append("Prediction NPZ missing")
        else:
            array_failures, difference = array_errors(
                new.with_suffix(".npz"), old.with_suffix(".npz"), exact_generated
            )
            errors.extend(array_failures)
            for name, value in difference.items():
                max_difference[name] = max(max_difference.get(name, 0.0), value)
        if errors:
            failures[key] = errors
        checked += 1
    return {
        "passed": not (missing_candidate or missing_reference or failures),
        "scope": "sampling identities and exact target/gaze-valid arrays; generated actions "
        + ("exact" if exact_generated else "reported only")
        + "; video and paper scoring are separate checks",
        "clips": len(rows),
        "sample_indices": list(sample_indices),
        "conditions": conditions,
        "expected_predictions": len(expected),
        "checked_predictions": checked,
        "missing_candidate": missing_candidate,
        "missing_reference": missing_reference,
        "failures": failures,
        "max_absolute_difference": max_difference,
    }
