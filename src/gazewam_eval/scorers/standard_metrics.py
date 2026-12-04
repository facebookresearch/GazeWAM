# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Standard video and motion errors of GazeWAM on the positives.

usage: standard_metrics.py STRICTV_ROOT STRICTV_SELECTION LOC0405_ROOT LOC0405_SELECTION OUT.json
           [STEP]

Each ROOT holds arm_<arm>/step_<step>/shard*/samples/IDX_kK.{json,npz} for k in $KS. Positives
(pool != RN_only) of both selections; per clip each error (ordinary_clips.METRICS without LPIPS)
is averaged over the samples that define it, then over the clips where it is finite (n).
$STRATA_CACHES (two comma-separated build_cache outputs, strictv then loc0405) adds the >=1 / >=3
closer-candidate strata.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
from gazewam_eval.decision import PRED_ARM
from gazewam_eval.scorers.ordinary_clips import METRICS, sample_values
from gazewam_release.protocol import sample_indices

KS = sample_indices()
KEYS = [m for m in METRICS if m[0] != "lpips"]


def closer_counts(cache):
    out = {}
    for r in json.load(open(cache)):
        t, cands = (str(r["target_uid"]), r["cands"])
        out[r["output_index"]] = sum(
            (1 for u, v in cands.items() if u != t and v["d0"] < cands[t]["d0"])
        )
    return out


def load(root, selection, step, closer=None):
    sel = json.load(open(selection))
    sel = (
        sel
        if isinstance(sel, list)
        else next((v for v in sel.values() if isinstance(v, list)))
    )
    rows = []
    for idx, clip in enumerate(sel):
        idx = int(clip.get("output_index", idx))
        if clip["pool"] == "RN_only":
            continue
        row = {"seq": clip["seq"], "closer": closer[idx] if closer else None}
        vals = []
        for k in KS:
            found = [
                os.path.join(d, f"{idx:05d}_k{k}.json")
                for d in shard_dirs(root, PRED_ARM, step)
                if os.path.exists(os.path.join(d, f"{idx:05d}_k{k}.json"))
            ]
            assert len(found) == 1, (root, idx, k, found)
            sid, v = sample_values(found[0])
            assert sid == clip["sample_id"], (sid, clip["sample_id"])
            vals.append(v)
        row["gazewam"] = {
            key: float(np.nanmean([v[key] for v in vals])) for key, _ in KEYS
        }
        rows.append(row)
    return rows


_DIRS = {}


def shard_dirs(root, arm, step):
    key = (root, arm, step)
    if key not in _DIRS:
        base = f"{root}/arm_{arm}/step_{step}"
        _DIRS[key] = sorted(
            (f"{base}/{d}/samples" for d in os.listdir(base) if d.startswith("shard"))
        )
    return _DIRS[key]


def summarize(rows, title):
    seqs = np.array([r["seq"] for r in rows])
    res = {"n_clips": len(rows), "n_seqs": len(set(seqs)), "levels": {}}
    print(f"# {title}: {len(rows)} clips, {len(set(seqs))} sequences\n")
    print("| metric | GazeWAM | n |")
    print("| --- | ---: | ---: |")
    for key, label in KEYS:
        b = np.array([r["gazewam"][key] for r in rows])
        ok = np.isfinite(b)
        res["levels"][key] = {"gazewam": float(b[ok].mean()), "n": int(ok.sum())}
        nd = 4 if key == "ssim" else 2
        print(f"| {label} | {b[ok].mean():.{nd}f} | {int(ok.sum())} |")
    print()
    return res


def main():
    sv_root, sv_sel, loc_root, loc_sel, out = sys.argv[1:6]
    step = sys.argv[6] if len(sys.argv) > 6 else "000010000"
    caches = os.environ.get("STRATA_CACHES", "")
    sv_c, loc_c = (
        (closer_counts(c) for c in caches.split(",")) if caches else (None, None)
    )
    rows = load(sv_root, sv_sel, step, sv_c) + load(loc_root, loc_sel, step, loc_c)
    result = summarize(rows, f"GazeWAM on the positives, step {step}")
    if caches:
        result["strata"] = {
            f">={k}": summarize(
                [r for r in rows if r["closer"] >= k],
                f"Positives with >= {k} closer candidates",
            )
            for k in (1, 3)
        }
    json.dump(result, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
