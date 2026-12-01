# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""What GazeWAM's wrists do on the 516 look-only clips of the frozen data/eval_516.csv.

usage: lookonly.py STRICTV_CACHE LOC0405_CACHE NEGEXT_CACHE OUT.json

Per sample (k in $KS) and tau = 20 / 25 cm: false reach (the looked-at object), reach
of another candidate, reach of the object the recorded future acts on (the closest other
candidate within tau of the recorded wrists, if any) and no reach at all; percentages averaged
over samples, then over clips. Clips are split by whether the recorded future acts on another
object or on no candidate.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from gazewam_eval.decision import PRED_ARM
from gazewam_release.protocol import csv_rows, sample_indices

DATA = Path(__file__).resolve().parents[3] / "data"
KS = sample_indices()
TAUS = (0.2, 0.25)


def clip_rows(caches, tau):
    rows = []
    for r in csv_rows(DATA):
        rec = caches[r["part"]][int(r["output_index"])]
        assert rec["seq"] == r["seq"] and rec["target_uid"] == int(r["looked_at_uid"])
        looked = rec["target_uid"]
        gt = rec["gt"]["dmin"]
        others = {u: d for u, d in gt.items() if int(u) != looked}
        acted = (
            min(others, key=others.get)
            if others and min(others.values()) <= tau
            else None
        )
        row = {
            "seq": rec["seq"],
            "acts_other": acted is not None,
            "gt_false": gt[str(looked)] <= tau,
        }
        samples = [s for s in rec["samples"] if s["arm"] == PRED_ARM and s["k"] in KS]
        assert len(samples) == len(KS), r["sample_id"]
        vals = []
        for s in samples:
            d = s["full"]
            false = d[str(looked)] <= tau
            other = any((v <= tau for u, v in d.items() if int(u) != looked))
            vals.append(
                (
                    false,
                    other,
                    acted is not None and d[acted] <= tau,
                    not false and (not other),
                )
            )
        row["gazewam"] = 100 * np.mean(vals, axis=0)
        rows.append(row)
    return rows


def main() -> None:
    sv, loc, neg, out = sys.argv[1:5]
    caches = {
        part: {r["output_index"]: r for r in json.load(open(path))}
        for part, path in (("strictv", sv), ("loc0405", loc), ("negext", neg))
    }
    names = (
        "false reach",
        "reach another object",
        "reach the object GT acts on",
        "no reach",
    )
    result = {}
    for tau in TAUS:
        rows = clip_rows(caches, tau)
        acts = np.array([r["acts_other"] for r in rows])
        print(f"\n#### tau = {tau:.2f} m\n")
        print(
            f"clips {len(rows)}; recorded future acts on another object: {acts.sum()} ({100 * acts.mean():.1f}%); recorded future reaches the looked-at object: {sum((r['gt_false'] for r in rows))}\n"
        )
        print("| clips | n | quantity (%) | GazeWAM |")
        print("| --- | ---: | --- | ---: |")
        res = {}
        for label, mask in (
            ("all", np.ones(len(rows), bool)),
            ("GT acts on another object", acts),
            ("GT acts on no candidate", ~acts),
        ):
            sub = [r for r, m in zip(rows, mask) if m]
            res[label] = {"n": len(sub)}
            for q, name in enumerate(names):
                if q == 2 and label == "GT acts on no candidate":
                    continue
                b = np.array([r["gazewam"][q] for r in sub])
                res[label][name] = {"gazewam": b.mean()}
                print(f"| {label} | {len(sub)} | {name} | {b.mean():.1f} |")
        result[f"{tau:.2f}"] = res
    json.dump(result, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
