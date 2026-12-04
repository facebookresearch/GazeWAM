# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""GazeWAM R&C and false reach at other contact thresholds, and R&C by target size.

usage: thresholds.py STRICTV_CACHE LOC0405_CACHE NEGEXT_CACHE R5_STRICTV R5_LOC0405 OUT.json

Positives (pool != RN_only) come from the strictv and loc0405 build_cache outputs, which must
hold one GazeWAM sample per index in $KS; look-only clips are the 516 clips of the frozen
data/eval_516.csv (recorded-future distance gt_dist_cm), with GazeWAM's samples k in $KS taken
from the three build_cache outputs. For tau = 10-30 cm:
  rc@tau     reach within tau and choose the target (positives; strata all / >=1 / >=3)
  reach@tau  reach of the target without the choice (positives)
  false@tau  the wrist reaches the looked-at object (look-only clips)
"gt" scores the recorded future. Target size is the largest edge of the target's box; size
groups are those of the paper's size table (< 60, 60-100, 100-200, >= 200 cm, and small-target
cutoffs < 40 / < 50 / < 75 cm). Values are percentages.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from gazewam_eval.decision import choose_share, PRED_ARM
from gazewam_release.protocol import csv_rows, sample_indices

DATA = Path(__file__).resolve().parents[3] / "data"
TAUS = (0.1, 0.15, 0.2, 0.25, 0.3)
KS = sample_indices()
# (label, lower, upper) on the largest box edge in metres, as in the paper's size table.
SIZE_GROUPS = (
    ("small target (< 60 cm)", 0.0, 0.6),
    ("60-100 cm", 0.6, 1.0),
    ("100-200 cm", 1.0, 2.0),
    ("large target (>= 200 cm)", 2.0, np.inf),
    ("small target (< 40 cm)", 0.0, 0.4),
    ("small target (< 50 cm)", 0.0, 0.5),
    ("small target (< 75 cm)", 0.0, 0.75),
)


def box_size(r5_dir, seq, uid, cache):
    if seq not in cache:
        bb = pq.read_table(f"{r5_dir}/{seq}/3dbb.parquet").to_pydict()
        cache[seq] = {
            int(u): max(
                (
                    bb[f"p_local_obj_{a}max[m]"][i] - bb[f"p_local_obj_{a}min[m]"][i]
                    for a in "xyz"
                )
            )
            for i, u in enumerate(bb["object_uid"])
        }
    return cache[seq][uid]


def pos_rows(paths_r5):
    rows = defaultdict(list)
    sizes = {}
    for path, r5 in paths_r5:
        for r in json.load(open(path)):
            if r["pool"] == "RN_only":
                continue
            t, c = (str(r["target_uid"]), r["cands"])
            rows["seq"].append(r["seq"])
            rows["closer"].append(
                sum((1 for u, v in c.items() if u != t and v["d0"] < c[t]["d0"]))
            )
            rows["size"].append(box_size(r5, r["seq"], r["target_uid"], sizes))
            gt = r["gt"]["dmin"]
            for tau in TAUS:
                rows[f"gt_rc@{tau}"].append(choose_share(gt, t) * float(gt[t] <= tau))
                rows[f"gt_reach@{tau}"].append(float(gt[t] <= tau))
            ss = [s["full"] for s in r["samples"] if s["arm"] == PRED_ARM]
            assert len(ss) == len(KS)
            for tau in TAUS:
                rows[f"gazewam_rc@{tau}"].append(
                    float(np.mean([choose_share(d, t) * (d[t] <= tau) for d in ss]))
                )
                rows[f"gazewam_reach@{tau}"].append(
                    float(np.mean([d[t] <= tau for d in ss]))
                )
    return {k: np.array(v) for k, v in rows.items()}


def neg_rows(cache_paths):
    caches = {
        part: {r["output_index"]: r for r in json.load(open(path))}
        for part, path in cache_paths.items()
    }
    rows = defaultdict(list)
    for r in csv_rows(DATA):
        rec = caches[r["part"]][int(r["output_index"])]
        assert rec["pool"] == "RN_only" and rec["seq"] == r["seq"], r["output_index"]
        assert rec["target_uid"] == int(r["looked_at_uid"]), r["output_index"]
        rows["seq"].append(r["seq"])
        gt = float(r["gt_dist_cm"]) / 100
        for tau in TAUS:
            rows[f"gt_false@{tau}"].append(float(gt <= tau))
        t = str(rec["target_uid"])
        dmin = {s["k"]: s["full"][t] for s in rec["samples"] if s["arm"] == PRED_ARM}
        d = np.array([dmin[k] for k in KS])
        for tau in TAUS:
            rows[f"gazewam_false@{tau}"].append(float(np.mean(d <= tau)))
    return {k: np.array(v) for k, v in rows.items()}


def compare(rows, key, m):
    return {
        "n": int(m.sum()),
        "gt": 100 * float(rows[f"gt_{key}"][m].mean()) if f"gt_{key}" in rows else None,
        "gazewam": 100 * float(rows[f"gazewam_{key}"][m].mean()),
    }


def fmt(x):
    gt = f"{x['gt']:.1f}" if x["gt"] is not None else "–"
    return f"{x['n']} | {gt} | {x['gazewam']:.1f}"


def main():
    sv, lo, neg_cache, r5_sv, r5_lo, out_path = sys.argv[1:7]
    pos = pos_rows([(sv, r5_sv), (lo, r5_lo)])
    neg = neg_rows({"strictv": sv, "loc0405": lo, "negext": neg_cache})
    n = len(pos["seq"])
    strata = {
        "all": np.ones(n, bool),
        ">=1 closer": pos["closer"] >= 1,
        ">=3 closer": pos["closer"] >= 3,
    }
    sizes = {
        label: (pos["size"] >= lo) & (pos["size"] < hi) for label, lo, hi in SIZE_GROUPS
    }
    res = {"thresholds": {}, "false_reach": {}, "by_size": {}, "by_size_group": {}}
    head = "| n | recorded future | GazeWAM |"
    print("# GazeWAM R&C and false reach at other thresholds, and by target size\n")
    print(f"## R&C@tau on the {n} positives\n")
    print(f"| tau | subset {head}\n| --- | --- | ---: | ---: | ---: |")
    for tau in TAUS:
        for s, m in strata.items():
            x = compare(pos, f"rc@{tau}", m)
            res["thresholds"][f"rc@{tau} {s}"] = x
            print(f"| {100 * tau:.0f} cm | {s} | {fmt(x)} |")
    print(
        "\n## Reach@tau of the target on the positives, false reach@tau on eval_516\n"
    )
    print(f"| tau | quantity {head}\n| --- | --- | ---: | ---: | ---: |")
    for tau in TAUS:
        x = compare(pos, f"reach@{tau}", strata["all"])
        res["thresholds"][f"reach@{tau} all"] = x
        print(f"| {100 * tau:.0f} cm | reach target (positives) | {fmt(x)} |")
        y = compare(neg, f"false@{tau}", np.ones(len(neg["seq"]), bool))
        res["false_reach"][f"false@{tau}"] = y
        print(f"| {100 * tau:.0f} cm | false reach (eval_516) | {fmt(y)} |")
    print("\n## R&C by target size (largest edge of the target's box)\n")
    print(f"| tau | target {head}\n| --- | --- | ---: | ---: | ---: |")
    for tau in (0.15, 0.25):
        for s, m in sizes.items():
            x = compare(pos, f"rc@{tau}", m)
            res["by_size"][f"rc@{tau} {s}"] = x
            print(f"| {100 * tau:.0f} cm | {s} | {fmt(x)} |")
    print("\n## R&C@25 by target size within each difficulty group\n")
    print(f"| target | group {head}\n| --- | --- | ---: | ---: | ---: |")
    for s, m in sizes.items():
        for g, mg in strata.items():
            x = compare(pos, "rc@0.25", m & mg)
            res["by_size_group"][f"rc@0.25 {s} {g}"] = x
            print(f"| {s} | {g} | {fmt(x)} |")
    json.dump(res, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main()
