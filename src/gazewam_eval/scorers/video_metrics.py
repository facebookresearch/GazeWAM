# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Generative video metrics of GazeWAM from video_features chunks and the sample JSONs.

usage: video_metrics.py FEATURE_DIRS DATA_DIR OUT.json

FEATURE_DIRS is a comma-separated list of directories with <part>_c<i>of<n>.npz chunks (later
directories add keys to the chunks of the first). DATA_DIR/<part>/arm_<arm>/step_$STEP holds the
sample JSONs. $PART_GROUPS (default scored,natural) selects the parts:
  scored   strictv, loc0405 positives; closer-candidate strata from the build_cache outputs
           $SV_CACHE and $LOC_CACHE
  natural  natural_test, natural_loc0405 (ordinary clips)
  eval516  e516_strictv, e516_loc0405, e516_negext (the 516 look-only clips)
Selections come from data/selections ($SELECTION_<PART> overrides). Samples k come from $KS.
  fvd       Fréchet distance between I3D features of generated and recorded futures (one video
            per clip and k), averaged over k
  kvd_x100  polynomial-kernel MMD^2 (x 100) of the same features, averaged over k
  fid       frame FID on the Inception features of all 32 frames, averaged over k
  lpips, psnr, ssim, roi_psnr
            per clip mean over k, then mean over the clips where it is finite (n_clips);
            roi_psnr (PSNR inside the future gaze region) needs valid future gaze
"""

from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
from gazewam_eval.decision import PRED_ARM
from gazewam_release.protocol import sample_indices

E = Path(__file__).resolve().parents[3] / "data/selections"
KS = sample_indices()
STEP = os.environ.get("STEP", "000010000")
PARTS = {
    "strictv": ("nymeria_gaze_intent_selection_strictv_test_v1.json", "SV_CACHE"),
    "loc0405": ("nymeria_gaze_intent_selection_loc0405_test_v1.json", "LOC_CACHE"),
    "natural_test": ("nymeria_gaze_intent_selection_natural_test_v1.json", None),
    "natural_loc0405": ("nymeria_gaze_intent_selection_natural_loc0405_v1.json", None),
    "e516_strictv": ("nymeria_gaze_intent_selection_strictv_test_v1.json", None),
    "e516_loc0405": ("nymeria_gaze_intent_selection_loc0405_test_v1.json", None),
    "e516_negext": ("nymeria_gaze_intent_selection_strictv_negext_v1.json", None),
}
JSON_KEYS = {"psnr": "psnr_db", "ssim": "ssim", "roi_psnr": "future_gaze_roi_psnr_db"}


def load_part(feat, data, part):
    sel_name, cache_env = PARTS[part]
    cache = os.environ[cache_env] if cache_env else None
    dirs = feat.split(",")
    chunks = sorted(glob.glob(f"{dirs[0]}/{part}_c*.npz"))
    n_expected = int(chunks[0].rsplit("of", 1)[1][:-4]) if chunks else 0
    assert chunks and len(chunks) == n_expected, (part, len(chunks), n_expected)
    zs = []
    for c in chunks:
        z = dict(np.load(c))
        for d in dirs[1:]:
            extra = np.load(f"{d}/{os.path.basename(c)}")
            assert np.array_equal(extra["idx"], z["idx"]), (c, d)
            z.update({k: extra[k] for k in extra.files if k not in z})
        zs.append(z)
    feats = {k: np.concatenate([z[k] for z in zs]) for k in zs[0]}
    order = np.argsort(feats["idx"])
    feats = {k: v[order] for k, v in feats.items()}
    sel = json.load(
        open(os.environ.get("SELECTION_" + part.upper(), f"{E}/{sel_name}"))
    )
    sel = {int(e.get("output_index", i)): e for i, e in enumerate(sel)}
    closer = {}
    if cache:
        for r in json.load(open(cache)):
            t, c = (str(r["target_uid"]), r["cands"])
            closer[r["output_index"]] = sum(
                (1 for u, v in c.items() if u != t and v["d0"] < c[t]["d0"])
            )
    jsons = {}
    for p in glob.glob(
        f"{data}/{part}/arm_{PRED_ARM}/step_{STEP}/shard*/samples/*_k*.json"
    ):
        name = os.path.basename(p)[:-5]
        if "_" in name and name.count("_") == 1:
            jsons[name] = p
    rows = []
    for j, i in enumerate(feats["idx"]):
        i = int(i)
        e = sel[i]
        row = {
            "part": part,
            "idx": i,
            "seq": (
                f"e516:{e['seq']}"
                if part.startswith("e516_")
                else f"{part.split('_')[-1]}:{e['seq']}"
            ),
            "pool": e.get("pool", "natural") if cache else "natural",
            "closer": closer.get(i, -1),
            "row": j,
        }
        for k in KS:
            rec = json.load(open(jsons[f"{i:05d}_k{k}"]))
            for key, src in JSON_KEYS.items():
                v = rec.get(src)
                row[f"{key}_k{k}"] = np.nan if v is None else float(v)
        rows.append(row)
    return (feats, rows)


def frechet(a_mu, a_cov, b_mu, b_cov):
    """||mu_a - mu_b||^2 + tr(A + B - 2 (A B)^1/2), with tr (A B)^1/2 from the eigenvalues of the
    symmetric PSD matrix A^1/2 B A^1/2 (the same value as scipy.linalg.sqrtm's trace).
    """
    w, v = np.linalg.eigh(a_cov)
    root = v * np.sqrt(np.clip(w, 0, None)) @ v.T
    m = root @ b_cov @ root
    tr = np.sqrt(np.clip(np.linalg.eigvalsh((m + m.T) / 2), 0, None)).sum()
    return float(
        ((a_mu - b_mu) ** 2).sum() + np.trace(a_cov) + np.trace(b_cov) - 2 * tr
    )


def stats(x):
    return (x.mean(0), np.cov(x, rowvar=False))


def mmd2_poly(x, y):
    d = x.shape[1]
    kxx = (x @ x.T / d + 1) ** 3
    kyy = (y @ y.T / d + 1) ** 3
    kxy = (x @ y.T / d + 1) ** 3
    n, m = (len(x), len(y))
    return float(
        (kxx.sum() - np.trace(kxx)) / (n * (n - 1))
        + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
        - 2 * kxy.mean()
    )


def i3d_metrics(sub, ix):
    """FVD and KVD (x 100) on the clips ix, averaged over k."""
    real = sub["i3d_target"][ix]
    r = stats(real)
    gens = [sub[f"i3d_{PRED_ARM}_k{k}"][ix] for k in KS]
    return {
        "fvd": float(np.mean([frechet(*stats(g), *r) for g in gens])),
        "kvd_x100": float(np.mean([100 * mmd2_poly(g, real) for g in gens])),
    }


def fid_metrics(sub, ix):
    """Frame FID on the clips ix (all 32 frames of every video), averaged over k."""
    dim = sub["inc_target"].shape[-1]
    r = stats(sub["inc_target"][ix].reshape(-1, dim))
    return {
        "fid": float(
            np.mean(
                [
                    frechet(
                        *stats(sub[f"inc_{PRED_ARM}_k{k}"][ix].reshape(-1, dim)), *r
                    )
                    for k in KS
                ]
            )
        )
    }


def summarize_dist(sub, n):
    everything = np.arange(n)
    point = {**i3d_metrics(sub, everything), **fid_metrics(sub, everything)}
    return {m: {"gazewam": v} for m, v in point.items()}


def summarize_paired(rows, sub):
    res = {}
    per = {"lpips": np.mean([sub[f"lpips_{PRED_ARM}_k{k}"] for k in KS], 0)}
    for key in JSON_KEYS:
        per[key] = np.mean([[r[f"{key}_k{k}"] for r in rows] for k in KS], 0)
    for m, v in per.items():
        ok = np.isfinite(v)
        res[m] = {"gazewam": float(v[ok].mean()), "n_clips": int(ok.sum())}
    return res


def subset(feats_rows, keep):
    feats, rows = ([], [])
    for f, rs in feats_rows:
        js = [r["row"] for r in rs if keep(r)]
        feats.append({k: v[js] for k, v in f.items()})
        rows += [r for r in rs if keep(r)]
    return ({k: np.concatenate([f[k] for f in feats]) for k in feats[0]}, rows)


def main():
    feat, data, out = sys.argv[1:4]
    groups = os.environ.get("PART_GROUPS", "scored,natural").split(",")
    scored = (
        [load_part(feat, data, p) for p in ("strictv", "loc0405")]
        if "scored" in groups
        else []
    )
    natural = (
        [load_part(feat, data, p) for p in ("natural_test", "natural_loc0405")]
        if "natural" in groups
        else []
    )
    e516 = (
        [
            load_part(feat, data, p)
            for p in ("e516_strictv", "e516_loc0405", "e516_negext")
        ]
        if "eval516" in groups
        else []
    )
    defs = {
        "positives_all": (scored, lambda r: r["pool"] != "RN_only"),
        "positives_ge1": (
            scored,
            lambda r: r["pool"] != "RN_only" and r["closer"] >= 1,
        ),
        "positives_ge3": (
            scored,
            lambda r: r["pool"] != "RN_only" and r["closer"] >= 3,
        ),
        "natural_2048": (natural, lambda r: True),
        "lookonly_eval516": (e516, lambda r: True),
    }
    subs = {name: subset(src, keep) for name, (src, keep) in defs.items() if src}
    result = {"arm": PRED_ARM, "ks": list(KS), "step": STEP, "subsets": {}}
    for name, (s, rows) in subs.items():
        result["subsets"][name] = {
            "n_clips": len(rows),
            "n_seqs": int(len({r["seq"] for r in rows})),
            **summarize_dist(s, len(rows)),
            **summarize_paired(rows, s),
        }
    json.dump(result, open(out, "w"), indent=1)
    metrics = ("fvd", "kvd_x100", "fid", "lpips", "psnr", "ssim", "roi_psnr")
    print(f"# GazeWAM video generative metrics, step {STEP}, samples k = {list(KS)}\n")
    print("| subset | n | " + " | ".join(metrics) + " |")
    print("| --- | ---: |" + " ---: |" * len(metrics))
    for name, r in result["subsets"].items():
        print(
            f"| {name} | {r['n_clips']} | "
            + " | ".join(
                f"{r[m]['gazewam']:.{4 if m in ('lpips', 'ssim') else 2}f}"
                for m in metrics
            )
            + " |"
        )


if __name__ == "__main__":
    main()
