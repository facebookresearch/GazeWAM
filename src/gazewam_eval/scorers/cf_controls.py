# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Content controls: GazeWAM with recorded gaze (gReal) vs gaze from another clip (gSwap).

usage: cf_controls.py SPEC.json ROOT OUT.json [n_k]

SPEC is data/cf_specs/nymeria_gaze_intent_cf_strictv_controls_ge1_v1.json (positives with at
least one closer candidate). ROOT holds IDX_{gReal,gSwap}_kK.npz for k in $KS; a clip is scored
only when every condition and k is present. Per tau = 20 / 25 cm: choose and R&C of the target
per k, mean ± SD over k and pooled over k, and gSwap - gReal pooled over k and over k = 0, 1 with
a sequence-cluster bootstrap CI (rng seeded 0 per tau).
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
from gazewam_eval.scorers.cf_common import boot, dmins, readouts, sample_ks

CONDS = ("gReal", "gSwap")
TAUS = (0.2, 0.25)
QUANT = {"choose": 0, "r&c": 2}


def per_sequence(seq, entries, root, ks_all):
    zs = scene.read_sidecar(seq, want={x["sample_id"] for x in entries})
    boxes = scene.load_boxes(seq)
    out = []
    for x in entries:
        e = SEL[x["output_index"]]
        S, _h, _gl, _gr, cands, _b = window_context(e, zs[x["sample_id"]], boxes)
        row = {"seq": seq}
        for cond in CONDS:
            for k in ks_all:
                hits = glob.glob(
                    f"{root}/shard*/samples/{x['output_index']:05d}_{cond}_k{k}.npz"
                )
                if not hits:
                    break
                d = dmins(hits[0], S, boxes, cands)
                for tau in TAUS:
                    c, r, rc = readouts(d, int(x["target_uid"]), tau)
                    row[tau, cond, k] = (100 * c, 100 * r, 100 * rc)
        if all(((tau, c, k) in row for tau in TAUS for c in CONDS for k in ks_all)):
            out.append(row)
    return out


def level(rows, tau, cond, ks, q):
    i = QUANT[q]
    return float(np.mean([np.mean([r[tau, cond, k][i] for k in ks]) for r in rows]))


def score(rows, ks_all):
    res = {}
    for tau in TAUS:
        rng = np.random.default_rng(0)
        per_k = {
            k: {c: {q: level(rows, tau, c, (k,), q) for q in QUANT} for c in CONDS}
            for k in ks_all
        }
        block = {
            "per_k": per_k,
            "mean_sd": {
                c: {
                    q: (
                        float(np.mean([per_k[k][c][q] for k in ks_all])),
                        float(np.std([per_k[k][c][q] for k in ks_all], ddof=1)),
                    )
                    for q in QUANT
                }
                for c in CONDS
            },
            "pooled": {
                c: {q: level(rows, tau, c, ks_all, q) for q in QUANT} for c in CONDS
            },
        }
        for tag, ks in (("diff_pooled", ks_all), ("diff_k01", (0, 1))):
            block[tag] = {
                q: boot(
                    rows,
                    lambda rs, ks=ks, q=q, tau=tau: level(rs, tau, "gSwap", ks, q)
                    - level(rs, tau, "gReal", ks, q),
                    rng,
                )
                for q in QUANT
            }
        res[f"{tau:.2f}"] = block
    return res


def report(result):
    n_k = result["K"]
    ks_all = result.get("ks", list(range(n_k)))
    print(
        f"#### Content controls, {n_k} sampling seeds per clip (seed = {result['seeds']}); clips {result['n_clips']} of {result['n_spec']}\n"
    )
    for tau, b in result["taus"].items():
        print(f"\n##### tau = {tau} m\n")
        print(
            "| level (% of clips) | "
            + " | ".join((f"k{k}" for k in ks_all))
            + " | mean ± sd (ddof 1) | pooled |"
        )
        print("| --- |" + " ---: |" * (n_k + 2))
        for c in CONDS:
            for q in QUANT:
                m, sd = b["mean_sd"][c][q]
                print(
                    f"| {c} {q} T | "
                    + " | ".join((f"{b['per_k'][str(k)][c][q]:.1f}" for k in ks_all))
                    + f" | {m:.2f} ± {sd:.2f} | {b['pooled'][c][q]:.1f} |"
                )
        for q in QUANT:
            p, lo, hi = b["diff_pooled"][q]
            p2, lo2, hi2 = b["diff_k01"][q]
            star = "*" if lo > 0 or hi < 0 else ""
            print(
                f"\ngSwap − gReal, {q} T: pooled {p:+.1f} [{lo:+.1f}, {hi:+.1f}]{star}; k0, k1 {p2:+.1f} [{lo2:+.1f}, {hi2:+.1f}]"
            )


def main() -> None:
    spec_path, root, out_path = sys.argv[1:4]
    ks_all = sample_ks(int(sys.argv[4]) if len(sys.argv) > 4 else 5)
    spec = json.load(open(spec_path))
    by_seq = defaultdict(list)
    for x in spec:
        by_seq[x["seq"]].append(x)
    with ProcessPoolExecutor(16) as ex:
        res = ex.map(
            per_sequence,
            by_seq,
            by_seq.values(),
            [root] * len(by_seq),
            [ks_all] * len(by_seq),
        )
        rows = [r for part in res for r in part]
    result = {
        "spec": spec_path,
        "n_clips": len(rows),
        "n_spec": len(spec),
        "K": len(ks_all),
        "ks": list(ks_all),
        "seeds": "1701 + output_index + 1e6 * k",
        "taus": score(rows, ks_all),
    }
    json.dump(result, open(out_path, "w"), indent=1, default=float)
    report(json.loads(json.dumps(result, default=float)))


if __name__ == "__main__":
    main()
