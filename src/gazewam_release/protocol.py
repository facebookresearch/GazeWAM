# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Frozen evaluation identities. Counts and original output indices are contractual."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

EVAL_516_SHA256 = "70cb87c17ecc25bc48bf2548ed6c5c852135129ef79a3906307b2147d54ba347"
# Default sample indices k: five samples per clip, seed 1701 + output_index + k * 1e6.
SAMPLE_INDICES = (0, 1, 2, 6, 7)


def sample_indices() -> tuple[int, ...]:
    """Sample indices to score: $KS (comma-separated) or SAMPLE_INDICES."""
    value = os.environ.get("KS")
    return tuple(int(k) for k in value.split(",")) if value else SAMPLE_INDICES


def csv_rows(data: Path) -> list[dict[str, str]]:
    path = data / "eval_516.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != EVAL_516_SHA256:
        raise ValueError("eval_516.csv differs from the frozen original")
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    identities = {(r["part"], int(r["output_index"])) for r in rows}
    if len(rows) != 516 or len(identities) != 516:
        raise ValueError("Expected exactly 516 distinct evaluation identities")
    return rows


def validate_selection(path: Path, data: Path) -> list[dict]:
    rows = json.loads(path.read_text())
    if not isinstance(rows, list):
        raise ValueError("Expected a frozen selection list")
    frozen = csv_rows(data)
    allowed = {r["sample_id"] for r in frozen}
    reference = {(r["sample_id"], r["seq"], int(r["looked_at_uid"])) for r in frozen}
    indices = []
    for row in rows:
        index = row["output_index"]
        if not isinstance(index, int) or index < 0:
            raise ValueError("An original nonnegative output_index is required")
        if row.get("pool") == "RN_only" and row["sample_id"] not in allowed:
            raise ValueError("Negative clip is outside eval_516")
        if row.get("pool") == "RN_only":
            if (
                row["sample_id"],
                row.get("seq"),
                row.get("target_uid"),
            ) not in reference:
                raise ValueError("Frozen negative sequence or target differs")
        indices.append(index)
    if len(indices) != len(set(indices)):
        raise ValueError("Duplicate output_index in selection")
    return rows


def check(data: Path) -> dict[str, int]:
    rows = csv_rows(data)
    selections = json.loads((data / "eval_516_selection.json").read_text())
    expected = {
        (
            r["part"],
            int(r["output_index"]),
            r["sample_id"],
            r["seq"],
            int(r["looked_at_uid"]),
        )
        for r in rows
    }
    actual = {
        (r["part"], r["output_index"], r["sample_id"], r["seq"], r["target_uid"])
        for r in selections
    }
    if actual != expected or len(selections) != 516:
        raise ValueError("Frozen negative metadata is incomplete or inconsistent")
    for path in (data / "selections").glob("*selection*.json"):
        validate_selection(path, data)
    for path in (data / "cf_specs").glob("*.json"):
        validate_selection(path, data)
    return {"eval_516": len(rows)}
