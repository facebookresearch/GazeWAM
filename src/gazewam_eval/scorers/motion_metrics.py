# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Generative motion metrics of GazeWAM against the recorded futures.

usage: motion_metrics.py ENCODER_DIR OUT.json [STEP]

$GAZEWAM_EVAL_CONFIG lists parts {name, root, selection, cache}; root holds
arm_<arm>/step_<step>/shard*/samples/IDX_kK.npz (generated and target future rows), cache is a
build_cache output (null for ordinary clips) that gives the closer-candidate strata. Samples k
come from $KS. Every future becomes head and wrist positions (motion_features.from_actions) and
a latent of the motion encoder (train_motion_encoder, ENCODER_DIR from encoder_io).
  motion_fid       Fréchet distance between the latents of generated and recorded futures
                   (one sample per clip and k), averaged over k
  motion_kid_x100  polynomial-kernel MMD^2 (x 100) on the same latents, averaged over k
  pca_fd           Fréchet distance on the encoder's PCA projection, averaged over k
  energy_score_cm  fair energy score of a clip's samples against its recorded future (x 100),
                   divided by sqrt(96) to give cm per 3D position, averaged over clips
Subsets: positives (all / >=1 / >=3 closer candidates), the 516 look-only clips of
data/eval_516.csv, and ordinary clips (selection entries without a pool) when configured.
negext clips outside eval_516 are skipped.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from gazewam_eval.decision import PRED_ARM
from gazewam_eval.scorers import motion_features as MF
from gazewam_eval.scorers.train_motion_encoder import MotionAE
from gazewam_release.protocol import csv_rows, sample_indices
from scipy import linalg

DATA = Path(__file__).resolve().parents[3] / "data"
KS = sample_indices()
METRICS = ("motion_fid", "motion_kid_x100", "pca_fd", "energy_score_cm")


def parts():
    cfg = json.loads(Path(os.environ["GAZEWAM_EVAL_CONFIG"]).read_text())
    return tuple(
        (p["name"], p["root"], p["selection"], p.get("cache")) for p in cfg["parts"]
    )


def sample_index(root, arm, step):
    base = f"{root}/arm_{arm}/step_{step}"
    idx = {}
    for d in sorted(os.listdir(base)):
        if d.startswith("shard"):
            for f in os.listdir(f"{base}/{d}/samples"):
                if f.endswith(".npz") and "video" not in f:
                    idx[f] = f"{base}/{d}/samples/{f}"
    return idx


def load_clips(step):
    e516 = {(r["part"], int(r["output_index"])) for r in csv_rows(DATA)}
    clips = []
    for name, root, sel_path, cache in parts():
        sel = json.load(open(sel_path))
        closer = {}
        for r in json.load(open(cache)) if cache else []:
            t, c = (str(r["target_uid"]), r["cands"])
            closer[r["output_index"]] = sum(
                (1 for u, v in c.items() if u != t and v["d0"] < c[t]["d0"])
            )
        files = sample_index(root, PRED_ARM, step)
        for i, clip in enumerate(sel):
            i = int(clip.get("output_index", i))
            if name == "negext" and (name, i) not in e516:
                continue
            row = {
                "part": name,
                "seq": clip["seq"],
                "pool": clip.get("pool", "natural"),
                "closer": closer.get(i, -1),
                "eval516": (name, i) in e516,
            }
            gen = []
            for k in KS:
                z = np.load(files[f"{i:05d}_k{k}.npz"])
                gen.append(MF.from_actions(z["generated"]))
                gt = MF.from_actions(z["target"])
            row["gazewam"] = np.stack(gen)
            row["gt"] = gt
            clips.append(row)
    return clips


def features(enc, motions):
    x = (np.asarray(motions, dtype=np.float32) - enc["mean"]) / enc["std"]
    with torch.no_grad():
        latent = (
            enc["model"]
            .encode(torch.from_numpy(x.transpose(0, 2, 1)))
            .numpy()
            .astype(np.float64)
        )
    pca = (x.reshape(len(x), -1) - enc["pca_mean"]) @ enc["pca_components"].T
    return (latent, pca)


def frechet(a, b):
    mu1, mu2 = (a.mean(0), b.mean(0))
    s1, s2 = (np.cov(a, rowvar=False), np.cov(b, rowvar=False))
    covmean, _ = linalg.sqrtm(s1 @ s2, disp=False)
    if not np.isfinite(covmean).all():
        off = np.eye(len(s1)) * 1e-06
        covmean = linalg.sqrtm((s1 + off) @ (s2 + off))
    return float(np.sum((mu1 - mu2) ** 2) + np.trace(s1 + s2 - 2 * np.real(covmean)))


def kernel(x, y):
    return (x @ y.T / x.shape[1] + 1.0) ** 3


def mmd2(kxx, kyy, kxy):
    n, m = (len(kxx), len(kyy))
    return float(
        (kxx.sum() - np.trace(kxx)) / (n * (n - 1))
        + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
        - 2 * kxy.mean()
    )


def energy_score_fair(gens, y):
    g = gens.reshape(len(gens), -1)
    t1 = np.mean(np.linalg.norm(g - y.reshape(-1), axis=1))
    t2 = np.mean(
        [
            np.linalg.norm(g[i] - g[j])
            for i in range(len(g))
            for j in range(len(g))
            if i != j
        ]
    )
    return t1 - 0.5 * t2


def subset_metrics(rows, enc):
    seqs = np.array([r["seq"] for r in rows])
    gt_lat, gt_pca = features(enc, [r["gt"] for r in rows])
    feats = {}
    for j, k in enumerate(KS):
        feats[k] = features(enc, [r["gazewam"][j] for r in rows])
    kyy = kernel(gt_lat, gt_lat)
    kern = {k: (kernel(f[0], f[0]), kernel(f[0], gt_lat)) for k, f in feats.items()}
    ix = np.arange(len(rows))
    fid = np.mean([frechet(feats[k][0][ix], gt_lat[ix]) for k in KS])
    pfd = np.mean([frechet(feats[k][1][ix], gt_pca[ix]) for k in KS])
    kid = np.mean(
        [
            mmd2(
                kern[k][0][np.ix_(ix, ix)],
                kyy[np.ix_(ix, ix)],
                kern[k][1][np.ix_(ix, ix)],
            )
            for k in KS
        ]
    )
    # The norm runs over all 32 x 3 head and wrist positions; dividing by sqrt(96)
    # makes a deterministic forecast score its RMS position error.
    es = np.array(
        [
            100 * energy_score_fair(r["gazewam"], r["gt"]) / np.sqrt(r["gt"].size / 3)
            for r in rows
        ]
    )
    return {
        "n_clips": len(rows),
        "n_seqs": int(len(np.unique(seqs))),
        "gazewam": {
            "motion_fid": fid,
            "motion_kid_x100": 100 * kid,
            "pca_fd": pfd,
            "energy_score_cm": float(es.mean()),
        },
    }


def main():
    enc_path, out = (sys.argv[1], sys.argv[2])
    step = sys.argv[3] if len(sys.argv) > 3 else "000010000"
    torch.set_num_threads(16)
    from gazewam_eval.encoder_io import load_encoder

    ck = load_encoder(Path(enc_path))
    model = MotionAE()
    model.load_state_dict(ck["state_dict"])
    model.eval()
    enc = {
        "model": model,
        "mean": ck["mean"],
        "std": ck["std"],
        "pca_mean": ck["pca_mean"],
        "pca_components": ck["pca_components"],
    }
    clips = load_clips(step)
    pos = [r for r in clips if r["pool"] not in ("RN_only", "natural")]
    subsets = {
        "positives_all": pos,
        "positives_ge1": [r for r in pos if r["closer"] >= 1],
        "positives_ge3": [r for r in pos if r["closer"] >= 3],
        "lookonly_eval516": [r for r in clips if r["eval516"]],
    }
    natural = [r for r in clips if r["pool"] == "natural"]
    if natural:
        subsets["natural_2048"] = natural
    result = {
        "step": step,
        "arm": PRED_ARM,
        "ks": list(KS),
        "encoder": enc_path,
        "encoder_config": ck["config"],
        "subsets": {},
    }
    print(f"# GazeWAM generative motion metrics, step {step}, samples k = {list(KS)}\n")
    print("| subset | n | " + " | ".join(METRICS) + " |")
    print("| --- | ---: |" + " ---: |" * len(METRICS))
    for name, rows in subsets.items():
        r = subset_metrics(rows, enc)
        result["subsets"][name] = r
        print(
            f"| {name} | {r['n_clips']} | "
            + " | ".join(f"{r['gazewam'][m]:.4f}" for m in METRICS)
            + " |"
        )
    json.dump(result, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
