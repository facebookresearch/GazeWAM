# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Counterfactual fixation on the target (gT) or on a distractor (gD), GazeWAM.

usage: cf_target_distractor.py SPEC.json CF_ROOT RECORDED_ROOT OUT.json [n_k]
       cf_target_distractor.py --render OUT.json

SPEC is data/cf_specs/nymeria_gaze_intent_cf_strictv_gTgD_v1.json. CF_ROOT holds
IDX_{gT,gD}_kK.npz for k in $KS; RECORDED_ROOT holds GazeWAM's recorded-gaze samples IDX_kK.npz
(reference levels, k = 0, 1). Per clip and tau = 20 / 25 cm: choose / reach / R&C of the target T
and the distractor D. Effects (gD - gT or gT - gD) on positives and on positives whose distractor
has the target's category ("same"), per sample k, as mean ± SD over k, and pooled over k with a
sequence-cluster bootstrap CI (rng seeded 0 per tau). Every spec clip (417 positives) must have
all its files; otherwise the scorer stops.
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

TAUS = (0.2, 0.25)


def per_sequence(seq, entries, roots, ks_cf):
    zs = scene.read_sidecar(seq, want={x["sample_id"] for x in entries})
    boxes = scene.load_boxes(seq)
    jobs = {"fact": ("fact", "", (0, 1))}
    jobs |= {c: ("cf", c, tuple(ks_cf)) for c in ("gT", "gD")}
    out = []
    for x in entries:
        e = SEL[x["output_index"]]
        S, _h, _gl, _gr, cands, _b = window_context(e, zs[x["sample_id"]], boxes)
        targets = {"T": int(x["target_uid"])}
        if "distractor_uid" in x:
            targets["D"] = int(x["distractor_uid"])
        row = {
            "seq": seq,
            "same": x.get("same_category"),
        }
        ok = True
        for name, (root, cond, ks) in jobs.items():
            stem = (
                f"{x['output_index']:05d}_{cond}_k"
                if cond
                else f"{x['output_index']:05d}_k"
            )
            for k in ks:
                hits = glob.glob(f"{roots[root]}/shard*/samples/{stem}{k}.npz")
                if not hits:
                    ok = False
                    break
                d = dmins(hits[0], S, boxes, cands)
                for tau in TAUS:
                    for t, uid in targets.items():
                        c, r, rc = readouts(d, uid, tau)
                        row[tau, name, k, t] = (100 * c, 100 * r, 100 * rc)
            if not ok:
                break
        if ok:
            out.append(row)
    return out


def val(row, tau, cond, ks, t, q):
    i = ("choose", "reach", "r&c").index(q)
    return float(np.mean([row[tau, cond, k, t][i] for k in ks]))


def mean(rows, tau, cond, ks, t, q):
    return float(np.mean([val(r, tau, cond, ks, t, q) for r in rows]))


def effects(rows, tau, ks):
    pos = rows
    same = [r for r in pos if r["same"]]
    m = mean
    out = {}
    for label in ("pos", "same"):
        out[f"{label}|follow"] = lambda rs: m(rs, tau, "gD", ks, "D", "choose") - m(
            rs, tau, "gT", ks, "D", "choose"
        )
        out[f"{label}|loss_rc"] = lambda rs: m(rs, tau, "gT", ks, "T", "r&c") - m(
            rs, tau, "gD", ks, "T", "r&c"
        )
        out[f"{label}|loss_choose"] = lambda rs: m(
            rs, tau, "gT", ks, "T", "choose"
        ) - m(rs, tau, "gD", ks, "T", "choose")
    subsets = {"pos": pos, "same": same}
    return {k: (fn, subsets[k.split("|")[0]]) for k, fn in out.items()}


def levels(rows, tau, ks):
    pos = rows
    lv = {}
    for cond in ("gT", "gD"):
        for t, q in (("T", "choose"), ("T", "r&c"), ("D", "choose"), ("D", "r&c")):
            lv[f"pos|{cond}|{q} {t}"] = mean(pos, tau, cond, ks, t, q)
    for t, q in (("T", "choose"), ("T", "r&c"), ("D", "choose")):
        lv[f"pos|fact|{q} {t}"] = mean(pos, tau, "fact", (0, 1), t, q)
    return lv


def main() -> None:
    spec_path, cf_root, fact_root, out_path = sys.argv[1:5]
    ks_all = sample_ks(int(sys.argv[5]) if len(sys.argv) > 5 else 5)
    n_k = len(ks_all)
    spec = json.load(open(spec_path))
    roots = {"cf": cf_root, "fact": fact_root}
    by_seq = defaultdict(list)
    for x in spec:
        by_seq[x["seq"]].append(x)
    with ProcessPoolExecutor(16) as ex:
        res = ex.map(
            per_sequence,
            by_seq,
            by_seq.values(),
            [roots] * len(by_seq),
            [ks_all] * len(by_seq),
        )
        rows = [r for part in res for r in part]
    if len(rows) != len(spec):
        raise ValueError(f"{len(spec) - len(rows)} spec clips lack prediction files")
    result = {
        "spec": spec_path,
        "n_clips": len(rows),
        "n_spec": len(spec),
        "n_pos": len(rows),
        "n_same": sum((bool(r["same"]) for r in rows)),
        "K": n_k,
        "ks": list(ks_all),
        "seeds": "1701 + output_index + 1e6 * k",
        "taus": {},
    }
    for tau in TAUS:
        rng = np.random.default_rng(0)
        block = {"per_k": {}, "levels_pooled": levels(rows, tau, ks_all)}
        for k in ks_all:
            eff = effects(rows, tau, (k,))
            block["per_k"][k] = {
                "effects": {n: fn(sub) for n, (fn, sub) in eff.items()},
                "levels": levels(rows, tau, (k,)),
            }
        names = list(block["per_k"][ks_all[0]]["effects"])
        block["mean_sd"] = {
            n: (
                float(np.mean([block["per_k"][k]["effects"][n] for k in ks_all])),
                float(
                    np.std([block["per_k"][k]["effects"][n] for k in ks_all], ddof=1)
                ),
            )
            for n in names
        }
        for tag, ks in (("pooled", ks_all), ("k01", (0, 1))):
            eff = effects(rows, tau, ks)
            block[tag] = {n: boot(sub, fn, rng) for n, (fn, sub) in eff.items()}
        result["taus"][f"{tau:.2f}"] = block
    json.dump(result, open(out_path, "w"), indent=1, default=float)
    print(f"wrote {out_path}: {len(rows)} of {len(spec)} clips")


LABELS = {
    "pos|follow": "follow rate: choose D, gD - gT",
    "pos|loss_rc": "target loss: reach-and-choose T, gT - gD",
    "pos|loss_choose": "target loss: choose T, gT - gD",
    "same|follow": "same-category distractor: follow rate",
    "same|loss_rc": "same-category distractor: target loss (r&c)",
    "same|loss_choose": "same-category distractor: target loss (choose)",
}


def render(path: str) -> None:
    r = json.load(open(path))
    n_k = r["K"]
    ks_all = r.get("ks", list(range(n_k)))
    print(
        f"#### gT / gD counterfactual, {n_k} sampling seeds per clip (k = {', '.join(map(str, ks_all))}, seed = {r['seeds']})\n"
    )
    print(
        f"clips: {r['n_clips']} of {r['n_spec']} (positives {r['n_pos']}, of which same-category {r['n_same']}). Recorded-gaze reference: k0 / k1 only."
    )
    for tau, b in r["taus"].items():
        print(f"\n##### tau = {tau} m\n")
        lv = b["levels_pooled"]
        print(
            "| level (% of clips, samples averaged) | recorded gaze (k0,k1) | gT | gD |"
        )
        print("| --- | ---: | ---: | ---: |")
        for q in ("choose T", "r&c T", "choose D"):
            print(
                f"| positives: {q} | "
                + " | ".join(
                    (f"{lv[f'pos|{c}|{q}']:.1f}" for c in ("fact", "gT", "gD"))
                )
                + " |"
            )
        print(
            "\n| effect | "
            + " | ".join((f"k{k}" for k in ks_all))
            + f" | mean ± sd (ddof 1) | pooled {n_k} samples [95% CI] | k0,k1 [95% CI] |"
        )
        print("| --- |" + " ---: |" * (n_k + 3))
        for name, label in LABELS.items():
            pk = [b["per_k"][str(k)]["effects"][name] for k in ks_all]
            m, sd = b["mean_sd"][name]
            cells = [
                f"{p:+.1f} [{lo:+.1f}, {hi:+.1f}]" + ("*" if lo > 0 or hi < 0 else "")
                for p, lo, hi in (b["pooled"][name], b["k01"][name])
            ]
            print(
                f"| {label} | "
                + " | ".join((f"{v:+.1f}" for v in pk))
                + f" | {m:+.1f} ± {sd:.1f} | {cells[0]} | {cells[1]} |"
            )


if __name__ == "__main__" and len(sys.argv) == 3 and (sys.argv[1] == "--render"):
    render(sys.argv[2])
elif __name__ == "__main__":
    main()
