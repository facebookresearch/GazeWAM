# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Crop / token decoupling of GazeWAM's gaze input at test time.

usage: cf_decouple.py SPEC.json CONTROLS_ROOT DECOUPLE_ROOT OUT.json

SPEC is data/cf_specs/nymeria_gaze_intent_cf_strictv_decouple_ge1_v2.json. CONTROLS_ROOT holds
IDX_{gReal,gSwap}_kK.npz, DECOUPLE_ROOT IDX_{gCropOnly,gTokOnly,gCropCtr}_kK.npz for k in $KS.
Conditions: recorded crops and tokens (gReal), crops from another clip
(gCropOnly), tokens from another clip (gTokOnly), both from another clip (gSwap), crops and
tokens at the image centre (gCropCtr). Every spec clip (617) must have every condition and k;
otherwise the scorer stops. Per tau = 20 / 25 cm: R&C and choice of the target per condition (per k, SD over k,
mean), each condition - gReal, and the crop effect, token effect and their interaction, with
sequence-cluster bootstrap CIs.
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
from gazewam_eval.scorers.cf_common import dmins, readouts
from gazewam_eval.stats import boot
from gazewam_release.protocol import sample_indices

KS = sample_indices()
TAUS = (0.2, 0.25)
CONDS = ("gReal", "gCropOnly", "gTokOnly", "gSwap", "gCropCtr")
LABELS = {
    "gReal": "crops recorded, tokens recorded (GazeWAM)",
    "gCropOnly": "crops swapped, tokens recorded",
    "gTokOnly": "crops recorded, tokens swapped",
    "gSwap": "crops swapped, tokens swapped",
    "gCropCtr": "crops and tokens at the image centre",
}


def rc(r, cond, ti):
    return r[cond][ti][2]


EFFECTS = (
    (
        "crop effect (swapped − recorded crops, mean over token sources)",
        lambda r, ti: 0.5
        * (
            rc(r, "gCropOnly", ti)
            - rc(r, "gReal", ti)
            + rc(r, "gSwap", ti)
            - rc(r, "gTokOnly", ti)
        ),
    ),
    (
        "token effect (swapped − recorded tokens, mean over crop sources)",
        lambda r, ti: 0.5
        * (
            rc(r, "gTokOnly", ti)
            - rc(r, "gReal", ti)
            + rc(r, "gSwap", ti)
            - rc(r, "gCropOnly", ti)
        ),
    ),
    (
        "interaction",
        lambda r, ti: rc(r, "gSwap", ti)
        - rc(r, "gCropOnly", ti)
        - rc(r, "gTokOnly", ti)
        + rc(r, "gReal", ti),
    ),
)


def sample_path(roots, cond, idx, k):
    root = roots["ctrl"] if cond in ("gReal", "gSwap") else roots["dec"]
    hits = glob.glob(f"{root}/shard*/samples/{idx:05d}_{cond}_k{k}.npz")
    return hits[0] if hits else None


def per_sequence(seq, entries, roots):
    zs = scene.read_sidecar(seq, want={x["sample_id"] for x in entries})
    boxes = scene.load_boxes(seq)
    out = []
    for x in entries:
        e = SEL[x["output_index"]]
        S, _h, _gl, _gr, cands, _b = window_context(e, zs[x["sample_id"]], boxes)
        row = {"seq": seq}
        for cond in CONDS:
            paths = [sample_path(roots, cond, x["output_index"], k) for k in KS]
            if not all(paths):
                row = None
                break
            vals = []
            for p in paths:
                d = dmins(p, S, boxes, cands)
                vals.append([readouts(d, int(x["target_uid"]), tau) for tau in TAUS])
            row[cond] = 100 * np.mean(vals, axis=0)
            row[cond + "|k"] = 100 * np.array(vals)
        if row is not None:
            out.append(row)
    return out


def effect(rows, fn, seqs):
    m, lo, hi = boot(np.array([fn(r) for r in rows]), seqs)
    return ([m, lo, hi], "*" if lo > 0 or hi < 0 else "")


def main() -> None:
    spec_path, ctrl, dec, out_path = sys.argv[1:5]
    spec = json.load(open(spec_path))
    by_seq = defaultdict(list)
    for x in spec:
        by_seq[x["seq"]].append(x)
    roots = {"ctrl": ctrl, "dec": dec}
    with ProcessPoolExecutor(8) as ex:
        rows = [
            r
            for part in ex.map(
                per_sequence, by_seq, by_seq.values(), [roots] * len(by_seq)
            )
            for r in part
        ]
    if len(rows) != len(spec):
        raise ValueError(f"{len(spec) - len(rows)} spec clips lack prediction files")
    seqs = np.array([r["seq"] for r in rows])
    print(f"#### Crop / token decoupling at test time, k = {', '.join(map(str, KS))}\n")
    print(f"clips scored: {len(rows)} of {len(spec)}\n")
    result = {"n": len(rows)}
    for ti, tau in enumerate(TAUS):
        res = result.setdefault(f"{tau:.2f}", {})
        print(f"\n##### tau = {tau:.2f} m\n")
        print(
            "| condition | R&C T (mean ± s.d. over k) | choose T | R&C − GazeWAM (recorded) [95% CI] |"
        )
        print("| --- | ---: | ---: | --- |")
        for cond in CONDS:
            d, sig = effect(
                rows, lambda r, c=cond, ti=ti: rc(r, c, ti) - rc(r, "gReal", ti), seqs
            )
            per_k = np.mean([r[cond + "|k"][:, ti, 2] for r in rows], axis=0)
            res[cond] = {
                "rc_per_k": dict(zip(map(str, KS), per_k.tolist())),
                "rc_sd_k": float(np.std(per_k, ddof=1)) if len(KS) > 1 else 0.0,
                "rc": float(np.mean([rc(r, cond, ti) for r in rows])),
                "choose": float(np.mean([r[cond][ti][0] for r in rows])),
                "diff_vs_gReal": d,
                "sig": bool(sig),
            }
            cell = (
                "–"
                if cond == "gReal"
                else f"{d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}]{sig}"
            )
            print(
                f"| {LABELS[cond]} | {res[cond]['rc']:.1f} ± {res[cond]['rc_sd_k']:.2f} | {res[cond]['choose']:.1f} | {cell} |"
            )
        print()
        for name, fn in EFFECTS:
            d, sig = effect(rows, lambda r, f=fn, ti=ti: f(r, ti), seqs)
            res[name] = {"diff": d, "sig": bool(sig)}
            print(f"- {name}: R&C {d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}]{sig}")
    json.dump(result, open(out_path, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
