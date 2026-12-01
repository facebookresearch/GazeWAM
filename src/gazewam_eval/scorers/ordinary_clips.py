# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Standard video and motion errors of GazeWAM on ordinary (natural) clips.

usage: ordinary_clips.py OUT.json PART=DIR [PART=DIR ...] [--step STEP] [--lpips LPIPS.json]

Each DIR holds arm_<arm>/step_<step>/shard*/samples/IDX_kK.{json,npz} for k in $KS; PART names the part (for example test, loc0405). Per clip, each error is averaged over the
samples that define it, then over the clips where it is finite (n). LPIPS.json, if given, maps
"PART:IDX" to {arm: LPIPS}. Head errors come from the generated vs target future rows.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
from gazewam_eval.decision import PRED_ARM
from gazewam_release.protocol import sample_indices

KS = sample_indices()
HEAD_SCALE = 20.0
METRICS = (
    ("psnr_db", "PSNR (dB)"),
    ("ssim", "SSIM"),
    ("future_gaze_roi_psnr_db", "PSNR in future gaze region (dB)"),
    ("lpips", "LPIPS (AlexNet)"),
    ("wrist_cm", "wrist position error (cm)"),
    ("wrist_deg", "wrist rotation error (deg)"),
    ("head_cm", "head position error, mean 0-2 s (cm)"),
    ("head_end_cm", "head position error at +2 s (cm)"),
    ("head_deg", "head orientation error, mean 0-2 s (deg)"),
    ("gaze_deg", "future gaze error (deg)"),
)


def rot6d_to_matrix(r6):
    a, b = (r6[..., :3], r6[..., 3:])
    a = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-08)
    b = b - np.sum(a * b, axis=-1, keepdims=True) * a
    b = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-08)
    return np.stack((a, b, np.cross(a, b)), axis=-1)


def head_trajectory(rows):
    rot = rot6d_to_matrix(rows[:, 3:9])
    pose = np.eye(4)
    pos, ori = ([], [])
    for t in range(len(rows)):
        delta = np.eye(4)
        delta[:3, :3] = rot[t]
        delta[:3, 3] = rows[t, :3] / HEAD_SCALE
        pose = pose @ delta
        pos.append(pose[:3, 3].copy())
        ori.append(pose[:3, :3].copy())
    return (np.array(pos), np.array(ori))


def head_errors(target, generated):
    pt, rt = head_trajectory(target)
    pg, rg = head_trajectory(generated)
    dist = 100.0 * np.linalg.norm(pt - pg, axis=-1)
    rel = np.swapaxes(rt, -1, -2) @ rg
    ang = np.degrees(
        np.arccos(np.clip((np.trace(rel, axis1=-2, axis2=-1) - 1.0) / 2.0, -1, 1))
    )
    return (float(dist.mean()), float(dist[-1]), float(ang.mean()))


def sample_values(json_path):
    s = json.load(open(json_path))
    z = np.load(json_path[: -len(".json")] + ".npz")
    head_cm, head_end_cm, head_deg = head_errors(z["target"], z["generated"])

    def num(key, scale=1.0):
        v = s.get(key)
        return np.nan if v is None else scale * float(v)

    return (
        s["sample_id"],
        {
            "psnr_db": num("psnr_db"),
            "ssim": num("ssim"),
            "future_gaze_roi_psnr_db": num("future_gaze_roi_psnr_db"),
            "wrist_cm": num("common_wrist_translation_l2_m", 100.0),
            "wrist_deg": num("common_wrist_rotation_deg"),
            "head_cm": head_cm,
            "head_end_cm": head_end_cm,
            "head_deg": head_deg,
            "gaze_deg": num("gaze_angular_error_deg"),
        },
    )


def load(part_dirs, step):
    """{(part, idx): {"seq": ..., "sample_id": ..., "gazewam": {metric: mean over samples}}}"""
    clips = defaultdict(dict)
    for part, root in part_dirs.items():
        base = f"{root}/arm_{PRED_ARM}/step_{step}"
        per = defaultdict(list)
        paths = (glob.glob(f"{base}/shard*/samples/*_k{k}.json") for k in KS)
        for p in sorted((p for ps in paths for p in ps)):
            idx = int(os.path.basename(p).split("_")[0])
            sid, vals = sample_values(p)
            per[idx].append(vals)
            clips[part, idx]["seq"] = sid.rsplit("_g", 1)[0]
            clips[part, idx]["sample_id"] = sid
        for idx, vals in per.items():
            assert len(vals) == len(KS), (part, idx, len(vals))
            clips[part, idx]["gazewam"] = {
                k: float(np.nanmean([v[k] for v in vals]))
                for k, _ in METRICS
                if k != "lpips"
            }
    return clips


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out")
    p.add_argument("parts", nargs="+", metavar="PART=DIR")
    p.add_argument("--step", default="000010000")
    p.add_argument("--lpips", default="")
    a = p.parse_args()
    part_dirs = dict(x.split("=", 1) for x in a.parts)
    clips = load(part_dirs, a.step)
    lp = json.load(open(a.lpips)) if a.lpips else {}
    for (part, idx), c in clips.items():
        if "gazewam" in c:
            c["gazewam"]["lpips"] = lp.get(f"{part}:{idx}", {}).get(PRED_ARM, np.nan)
    keys = sorted((k for k, c in clips.items() if "gazewam" in c))
    seqs = np.array([clips[k]["seq"] for k in keys])
    parts = np.array([k[0] for k in keys])
    result = {
        "n_clips": len(keys),
        "n_by_part": {q: int((parts == q).sum()) for q in part_dirs},
        "n_seqs": len(set(seqs)),
        "levels": {},
    }
    print(
        f"# GazeWAM on ordinary clips, step {a.step}: {len(keys)} clips, {len(set(seqs))} sequences\n"
    )
    print("| metric | GazeWAM | n |")
    print("| --- | ---: | ---: |")
    for key, label in METRICS:
        b = np.array([clips[k]["gazewam"][key] for k in keys])
        ok = np.isfinite(b)
        if not ok.any():
            continue
        result["levels"][key] = {"gazewam": float(b[ok].mean()), "n": int(ok.sum())}
        nd = 4 if key in ("ssim", "lpips") else 2
        print(f"| {label} | {b[ok].mean():.{nd}f} | {int(ok.sum())} |")
    json.dump(result, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
