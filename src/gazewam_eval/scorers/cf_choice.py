# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Where GazeWAM's choice goes under fixation on the target (gT) or on a distractor (gD).

usage: cf_choice.py SPEC.json CF_ROOT OUT.json

SPEC is data/cf_specs/nymeria_gaze_intent_cf_strictv_gTgD_v1.json; positives with a distractor
are scored, CF_ROOT holds IDX_{gT,gD}_kK.npz for k in $KS. Per sample at tau = 25 cm:
choice shares of the target, the distractor, all other candidates and each other candidate,
R&C of the target and of the distractor, and no reach. Percentages averaged over samples and
clips (clips with at least one other candidate), with gD - gT and the distractor-specific shift
(distractor change minus the mean per-candidate change of the others), sequence-cluster
bootstrap CIs. A missing file ends the scoring of the rest of that clip's sequence.
"""

from __future__ import annotations

import glob
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from gazewam_eval import scene
from gazewam_eval.scorers.build_cache import SEL, window_context
from gazewam_eval.scorers.cf_common import dmins
from gazewam_eval.stats import boot
from gazewam_release.protocol import sample_indices

KS = sample_indices()
TAU = 0.25
Q = (
    "choose T",
    "choose D",
    "choose other (all)",
    "choose other (per candidate)",
    "r&c T",
    "r&c D",
    "no reach",
)


def per_sample(d, t, dist):
    uids = list(d)
    v = np.array([d[u] for u in uids])
    tied = v <= v.min() + 1e-09
    share = tied / tied.sum()
    s = dict(zip(uids, share))
    n_other = len(uids) - 2
    other = 1.0 - s[t] - s[dist]
    return np.array(
        [
            s[t],
            s[dist],
            other,
            other / n_other if n_other else np.nan,
            s[t] * (d[t] <= TAU),
            s[dist] * (d[dist] <= TAU),
            float(v.min() > TAU),
        ]
    )


def per_sequence(seq, entries, root):
    zs = scene.read_sidecar(seq, want={x["sample_id"] for x in entries})
    boxes = scene.load_boxes(seq)
    out = []
    for x in entries:
        e = SEL[x["output_index"]]
        S, _h, _gl, _gr, cands, _b = window_context(e, zs[x["sample_id"]], boxes)
        t, dist = (int(x["target_uid"]), int(x["distractor_uid"]))
        row = {
            "seq": seq,
            "same": bool(x.get("same_category")),
            "n_other": len(cands) - 2,
        }
        for cond in ("gT", "gD"):
            vals = []
            for k in KS:
                hits = glob.glob(
                    f"{root}/shard*/samples/{x['output_index']:05d}_{cond}_k{k}.npz"
                )
                if not hits:
                    return out
                vals.append(per_sample(dmins(hits[0], S, boxes, cands), t, dist))
            row[cond] = 100 * np.mean(vals, axis=0)
        out.append(row)
    return out


def main() -> None:
    spec_path, root, out_path = sys.argv[1:4]
    by_seq = defaultdict(list)
    for x in json.load(open(spec_path)):
        if x["pool"] != "RN_only" and "distractor_uid" in x:
            by_seq[x["seq"]].append(x)
    with ProcessPoolExecutor(8) as ex:
        rows = [
            r
            for part in ex.map(
                per_sequence, by_seq, by_seq.values(), [root] * len(by_seq)
            )
            for r in part
        ]
    result = {}
    print(
        f"#### Choice shares under target (gT) and distractor (gD) fixation, tau = {TAU} m, k = {', '.join(map(str, KS))}\n"
    )
    for label, sub in (
        ("positives", rows),
        ("same-category distractor", [r for r in rows if r["same"]]),
    ):
        sub = [r for r in sub if r["n_other"] > 0]
        seqs = np.array([r["seq"] for r in sub])
        print(
            f"\n{label}: {len(sub)} clips with at least one other candidate; mean other candidates {np.mean([r['n_other'] for r in sub]):.1f}\n"
        )
        print("| quantity (%) | gT | gD | gD − gT [95% CI] |")
        print("| --- | ---: | ---: | --- |")
        res = {"n": len(sub)}
        for q, name in enumerate(Q):
            a = np.array([r["gT"][q] for r in sub])
            b = np.array([r["gD"][q] for r in sub])
            m, lo, hi = boot(b - a, seqs)
            sig = "*" if lo > 0 or hi < 0 else ""
            res[name] = {
                "gT": a.mean(),
                "gD": b.mean(),
                "diff": [m, lo, hi],
                "sig": bool(sig),
            }
            print(
                f"| {name} | {a.mean():.1f} | {b.mean():.1f} | {m:+.1f} [{lo:+.1f}, {hi:+.1f}]{sig} |"
            )
        dd = np.array(
            [r["gD"][1] - r["gT"][1] - (r["gD"][3] - r["gT"][3]) for r in sub]
        )
        m, lo, hi = boot(dd, seqs)
        sig = "*" if lo > 0 or hi < 0 else ""
        res["distractor-specific shift"] = {"diff": [m, lo, hi], "sig": bool(sig)}
        print(
            f"| distractor-specific shift (D change − mean other-candidate change) | | | {m:+.1f} [{lo:+.1f}, {hi:+.1f}]{sig} |"
        )
        result[label] = res
    json.dump(result, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main()
