# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Object-decision metrics of GazeWAM on the positives and the look-only clips.

usage: decision_metrics.py CONFIG.json OUT.json

CONFIG: {"step": "000010000", "ks": [0, 1, 2, 6, 7], "arm": "btok" (optional),
         "parts": [{"name": ..., "cache": <build_cache output>,
                    "prediction_root": <prediction root holding arm_<arm>/step_<step>>}, ...]}

Each quantity is averaged over the selected samples k of a clip, then over clips.
Positives (pool != RN_only), in strata all / >=1 / >=3 (candidates closer to the hand than the
target at the boundary) and by pool:
  rc@tau        reach (wrist within tau of the target box) and choose the target
  dmin_cm       closest wrist-to-target distance
  head_err_cm   endpoint error of the horizontal head position at the last future row
  both_rc@tau   every selected sample reaches and chooses (product over samples)
  any_rc@tau    at least one selected sample does
  gaze_err_deg  future gaze error from the sample JSON (clips without it are skipped)
  reach@tau     reach of the target without the choice
Look-only clips: false@tau = the wrist reaches the looked-at object, on every RN_only clip of
the caches ("neg") and on the frozen eval_516 clips ("neg_set"). "gt" scores the recorded future.
"""

from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from gazewam_eval.decision import choose_share, PRED_ARM, sample_values, TAUS
from gazewam_release.protocol import csv_rows

DATA = Path(__file__).resolve().parents[3] / "data"
ARM = "gazewam"
STRATA = ("all", ">=1", ">=3")
BOTH_ANY = [f"{k}_rc@{tau:.2f}" for k in ("both", "any") for tau in TAUS]


def gaze_errors(root, step, pred_arm, ks):
    out = defaultdict(list)
    for p in glob.glob(f"{root}/arm_{pred_arm}/step_{step}/shard*/samples/*_k*.json"):
        if ks is not None and int(p[:-5].rsplit("_k", 1)[1]) not in ks:
            continue
        v = json.load(open(p)).get("gaze_angular_error_deg")
        if v is not None:
            idx = int(os.path.basename(p).split("_")[0])
            out[idx].append(float(v))
    return out


def trajectory_rows(part, step, pred_arm):
    ks = set(part["ks"]) if part.get("ks") else None
    gerr = gaze_errors(part["prediction_root"], step, pred_arm, ks)
    rows = defaultdict(list)
    for r in json.load(open(part["cache"])):
        t, cands = (str(r["target_uid"]), r["cands"])
        samples = [
            s
            for s in r["samples"]
            if s["arm"] == pred_arm and (ks is None or s["k"] in ks)
        ]
        assert samples, (part["name"], r["output_index"], pred_arm)
        rows["part"].append(part["name"])
        rows["output_index"].append(r["output_index"])
        rows["seq"].append(r["seq"])
        rows["pool"].append(r["pool"])
        rows["neg"].append(r["pool"] == "RN_only")
        rows["closer"].append(
            sum((1 for u, v in cands.items() if u != t and v["d0"] < cands[t]["d0"]))
        )
        gd = r["gt"]["dmin"]
        gch = choose_share(gd, t)
        rows["gt_dmin_cm"].append(100 * gd[t])
        rows["gt_head_err_cm"].append(0.0)
        for tau in TAUS:
            rows[f"gt_rc@{tau:.2f}"].append(gch * float(gd[t] <= tau))
            rows[f"gt_false@{tau:.2f}"].append(float(gd[t] <= tau))
        gt_disp = np.array(r["gt"]["head_disp_32"])
        per = [
            sample_values(s, t, gt_disp) for s in sorted(samples, key=lambda s: s["k"])
        ]
        for k in per[0]:
            rows[f"{ARM}_{k}"].append(float(np.mean([p[k] for p in per])))
        rows[f"{ARM}_n_samples"].append(len(per))
        for tau in TAUS:
            rc = np.array([p[f"rc@{tau:.2f}"] for p in per])
            rows[f"{ARM}_both_rc@{tau:.2f}"].append(float(np.prod(rc)))
            rows[f"{ARM}_any_rc@{tau:.2f}"].append(float(1 - np.prod(1 - rc)))
        g = gerr.get(r["output_index"], [])
        rows[f"{ARM}_gaze_err_deg"].append(float(np.mean(g)) if g else np.nan)
    return {k: np.array(v) for k, v in rows.items()}


def concat(parts):
    keys = set.intersection(*(set(p) for p in parts))
    return {k: np.concatenate([p[k] for p in parts]) for k in sorted(keys)}


def masks(rows):
    pos = ~rows["neg"]
    m = {
        "all": pos,
        ">=1": pos & (rows["closer"] >= 1),
        ">=3": pos & (rows["closer"] >= 3),
    }
    for pool in ("V3", "V4_not_V3"):
        m[pool] = rows["pool"] == pool
    m["neg"] = rows["neg"]
    return m


def level(rows, key, m):
    v = rows[key][m]
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else None


def summarize(rows, neg_set):
    m = masks(rows)
    pos_keys = [f"rc@{tau:.2f}" for tau in TAUS] + ["dmin_cm", "head_err_cm"]
    out = {"n": {k: int(v.sum()) for k, v in m.items()}, "levels": {}}
    for a in ("gt", ARM):
        lv = {}
        for key in pos_keys + BOTH_ANY + ["gaze_err_deg"]:
            if f"{a}_{key}" in rows:
                lv[key] = {
                    s: level(rows, f"{a}_{key}", m[s])
                    for s in STRATA + ("V3", "V4_not_V3")
                }
        for tau in TAUS:
            k = f"{a}_false@{tau:.2f}"
            if k in rows:
                lv[f"false@{tau:.2f}"] = {
                    "neg": level(rows, k, m["neg"]),
                    "neg_set": level(rows, k, neg_set),
                }
                lv[f"reach@{tau:.2f}"] = {
                    s: level(rows, k, m[s]) for s in STRATA + ("V3", "V4_not_V3")
                }
        out["levels"][a] = lv
    out["n"]["neg_set"] = int(neg_set.sum())
    return out


def neg_subset(rows, want):
    return np.array(
        [(p, int(i)) in want for p, i in zip(rows["part"], rows["output_index"])]
    )


def fmt(v, scale=100.0, nd=1):
    return "–" if v is None else f"{scale * v:.{nd}f}"


def print_md(summary, title):
    lv, n = (summary["levels"], summary["n"])
    print(f"# {title}\n")
    print(
        f"positives all {n['all']}, >=1 closer {n['>=1']}, >=3 closer {n['>=3']}; eval_516 look-only {n['neg_set']}\n"
    )
    print(
        "| | R&C@25 all | >=1 | >=3 | false reach@25 | wrist-target cm all | >=1 | >=3 | endpoint cm all | >=1 | >=3 |"
    )
    print("| --- |" + " ---: |" * 10)
    for a, x in lv.items():
        rc = x.get("rc@0.25", {})
        dm = x.get("dmin_cm", {})
        he = x.get("head_err_cm", {})
        name = {"gt": "recorded future", ARM: "GazeWAM"}[a]
        print(
            f"| {name} | {fmt(rc.get('all'))} | {fmt(rc.get('>=1'))} | {fmt(rc.get('>=3'))} | {fmt(x.get('false@0.25', {}).get('neg_set'))} | {fmt(dm.get('all'), 1)} | {fmt(dm.get('>=1'), 1)} | {fmt(dm.get('>=3'), 1)} | {fmt(he.get('all'), 1)} | {fmt(he.get('>=1'), 1)} | {fmt(he.get('>=3'), 1)} |"
        )


def main():
    cfg = json.load(open(sys.argv[1]))
    pred_arm = cfg.get("arm", PRED_ARM)
    for p in cfg["parts"]:
        p["ks"] = cfg.get("ks")
    parts = {p["name"]: trajectory_rows(p, cfg["step"], pred_arm) for p in cfg["parts"]}
    pooled = concat(list(parts.values()))
    want = {(r["part"], int(r["output_index"])) for r in csv_rows(DATA)}
    result = {"config": cfg}
    for name, rows in list(parts.items()) + [("pooled", pooled)]:
        result[name] = summarize(rows, neg_subset(rows, want))
    json.dump(result, open(sys.argv[2], "w"), indent=1)
    print_md(result["pooled"], f"GazeWAM decision metrics (pooled), step {cfg['step']}")
    for name in parts:
        print()
        print_md(result[name], f"{name}, step {cfg['step']}")


if __name__ == "__main__":
    main()
