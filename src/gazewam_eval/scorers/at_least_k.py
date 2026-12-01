# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""GazeWAM R&C@25 met by at least m of the selected samples of a positive clip.

usage: at_least_k.py CONFIG.json OUT.json

CONFIG: {"ks": [0, 1, 2, 6, 7], "arm": "btok" (optional), "parts": [{"cache": ...}, ...]}

Each sample's R&C@25 (reach within 25 cm and choose the target; tied choices share the credit)
is a success probability. Per clip, "ge<m>" is the probability that at least m samples succeed
(Poisson binomial over the samples; ge5 = all five, ge1 = at least one) and "mean" is the mean.
Values are percentages over the positives, in the strata all / >=1 / >=3 closer candidates.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict

import numpy as np
from gazewam_eval.decision import choose_share, PRED_ARM

TAU = 0.25
STRATA = ("all", ">=1", ">=3")


def at_least(x, k):
    """P(at least k successes) for independent successes with probabilities x."""
    p = np.zeros(len(x) + 1)
    p[0] = 1.0
    for xi in x:
        p[1:] = p[1:] * (1 - xi) + p[:-1] * xi
        p[0] *= 1 - xi
    return float(p[k:].sum())


def main():
    cfg, out_path = (json.load(open(sys.argv[1])), sys.argv[2])
    ks = set(cfg["ks"])
    pred_arm = cfg.get("arm", PRED_ARM)
    rows = defaultdict(list)
    for part in cfg["parts"]:
        for r in json.load(open(part["cache"])):
            if r["pool"] == "RN_only":
                continue
            t, cands = (str(r["target_uid"]), r["cands"])
            rc = []
            for s in sorted(r["samples"], key=lambda s: s["k"]):
                if s["arm"] == pred_arm and s["k"] in ks:
                    d = s["full"]
                    rc.append(choose_share(d, t) * float(d[t] <= TAU))
            assert len(rc) == len(ks), r["output_index"]
            rows["seq"].append(r["seq"])
            rows["closer"].append(
                sum(
                    (1 for u, v in cands.items() if u != t and v["d0"] < cands[t]["d0"])
                )
            )
            n = len(ks)
            x = np.array(rc)
            rows["mean"].append(float(x.mean()))
            for k in range(1, n + 1):
                rows[f"ge{k}"].append(at_least(x, k))
    rows = {k: np.array(v) for k, v in rows.items()}
    m = {
        "all": np.ones(len(rows["seq"]), bool),
        ">=1": rows["closer"] >= 1,
        ">=3": rows["closer"] >= 3,
    }
    keys = ["mean"] + [f"ge{k}" for k in range(1, len(ks) + 1)]
    out = {"n": {s: int(v.sum()) for s, v in m.items()}, "ks": sorted(ks)}
    out["gazewam"] = {
        key: {s: 100 * float(rows[key][m[s]].mean()) for s in STRATA} for key in keys
    }
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"# GazeWAM R&C@25 per clip over samples k = {sorted(ks)}; n = {out['n']}\n")
    print("| count | " + " | ".join(STRATA) + " |")
    print("| --- |" + " ---: |" * len(STRATA))
    for key in keys:
        print(
            f"| {key} | "
            + " | ".join(f"{out['gazewam'][key][s]:.1f}" for s in STRATA)
            + " |"
        )


if __name__ == "__main__":
    main()
