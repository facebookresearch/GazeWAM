# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""GazeWAM false reach on the 516 look-only clips of the frozen data/eval_516.csv.

usage: false_reach.py OUT.json --cache PART=CACHE.json [--cache PART=CACHE.json ...]

On a look-only clip the recorded future never touches the looked-at object. A sample falsely
reaches when its wrist comes within 25 cm of that object's box, read from the build_cache
outputs of the parts strictv, loc0405 and negext (several caches of one part are merged, for
example samples from separate runs); samples k come from $KS. Reported for GazeWAM:
  level          share of the samples that falsely reach, averaged over clips
                 (pooled over the parts, and per part)
  per_k_percent  false reach (%) of each sample index over all 516 clips, with the mean and the
                 sample SD (ddof 1) over the indices
Each cache record is checked against the CSV: look-only pool, sequence, looked-at object and the
recorded-future reach flag gt_false_reach.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from gazewam_eval.decision import PRED_ARM
from gazewam_release.protocol import csv_rows, sample_indices

DATA = Path(__file__).resolve().parents[3] / "data"
PARTS = ("strictv", "loc0405", "negext")
TAU = 0.25
KS = sample_indices()


def merged_records(paths):
    recs = {}
    for path in paths:
        for r in json.load(open(path)):
            i = r["output_index"]
            if i not in recs:
                recs[i] = r
                continue
            base = recs[i]
            assert (base["seq"], base["target_uid"]) == (r["seq"], r["target_uid"]), (
                path,
                i,
            )
            base["samples"] = base["samples"] + r["samples"]
    return recs


def reach_flags(rows, specs):
    """[clips, KS] false-reach flags in CSV row order, checked against the CSV identity."""
    paths = defaultdict(list)
    for spec in specs:
        part, path = spec.split("=", 1)
        paths[part].append(path)
    if set(paths) != set(PARTS):
        raise ValueError(f"caches of every part are required: {PARTS}")
    recs = {part: merged_records(part_paths) for part, part_paths in paths.items()}
    flags = []
    for c in rows:
        part, i = c["part"], int(c["output_index"])
        rec = recs[part][i]
        t = str(rec["target_uid"])
        assert rec["pool"] == "RN_only" and rec["seq"] == c["seq"], (part, i)
        assert int(c["looked_at_uid"]) == rec["target_uid"], (part, i)
        gt = rec["gt"]["dmin"][t]
        assert int(gt <= TAU) == int(c["gt_false_reach"]), (part, i)
        dmin = {}
        for sample in rec["samples"]:
            if sample["arm"] == PRED_ARM and sample["k"] in KS:
                assert sample["k"] not in dmin, (part, i, sample["k"])
                dmin[sample["k"]] = sample["full"][t]
        flags.append([int(dmin[k] <= TAU) for k in KS])
    return np.array(flags)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out")
    p.add_argument("--cache", action="append", required=True, metavar="PART=CACHE.json")
    a = p.parse_args()
    rows = csv_rows(DATA)
    assert {r["part"] for r in rows} == set(PARTS), sorted({r["part"] for r in rows})
    flags = reach_flags(rows, a.cache)
    per_k = 100 * flags.mean(axis=0)
    by_part = {
        part: [
            float(np.mean(list(f))) for c, f in zip(rows, flags) if c["part"] == part
        ]
        for part in PARTS
    }
    pooled = [v for part in PARTS for v in by_part[part]]
    out = {
        "negative_set": "eval_516",
        "clips": len(rows),
        "n_clips": {part: len(v) for part, v in by_part.items()},
        "sample_indices": list(KS),
        "gazewam": {
            "level": float(np.mean(pooled)),
            "by_part": {part: float(np.mean(v)) for part, v in by_part.items()},
            "per_k_percent": per_k.tolist(),
            "mean_percent": float(per_k.mean()),
            "sd_percent": float(per_k.std(ddof=1)),
        },
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    g = out["gazewam"]
    print("# GazeWAM false reach on eval_516 (tau = 25 cm, %)\n")
    print("| all 516 | " + " | ".join(PARTS) + " | mean ± SD over k |")
    print("| ---: |" + " ---: |" * (len(PARTS) + 1))
    print(
        f"| {100 * g['level']:.2f} | "
        + " | ".join(f"{100 * g['by_part'][part]:.2f}" for part in PARTS)
        + f" | {g['mean_percent']:.2f} ± {g['sd_percent']:.2f} |"
    )


if __name__ == "__main__":
    main()
