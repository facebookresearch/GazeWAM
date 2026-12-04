# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Per-candidate distance cache of GazeWAM predictions, read by the object-decision scorers.

usage: build_cache.py OUT.json PREDICTION_ROOT STEP [ARM]

PREDICTION_ROOT holds ARM/step_STEP/shard*/samples/IDX_kK.{npz,json} with ARM = arm_<ARM>
(default arm_btok). One record per clip of $STRICTV_SELECTION whose sequence has a hand-eye
calibration ($GAZE_EVAL_DIR/handeye.json), sidecar and boxes:

    {output_index, seq, pool, target_uid,
     cands {uid: {cat, centre, d0, head_angle, hand_speed, hand_approach, dwell}},
     gt {dmin {uid}, head_disp_16, head_disp_32},
     samples [{arm, k, full {uid: dmin}, head_disp_16, head_disp_32,
               wrist_ade_m, wrist_fde_m, head_fde_m}]}

Candidates are hand-reachable objects 0.15-1.5 m from a wrist at the boundary frame, plus the
target. dmin is the closest wrist-to-box distance over future rows 7..31. Head displacements are
horizontal, relative to the boundary head position. Context dwell per (window, object) comes from
$GAZE_EVAL_DIR/strict_records.parquet.
"""

from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyarrow.parquet as pq
from gazewam_eval import scene
from gazewam_eval.decision import PRED_ARM

EVAL_DIR = os.environ.get("GAZE_EVAL_DIR", "outputs/evaluation_inputs")
SEL = json.load(
    open(
        os.environ.get(
            "STRICTV_SELECTION",
            f"{EVAL_DIR}/nymeria_gaze_intent_selection_strictv_test_v1.json",
        )
    )
)
SEL = {int(e.get("output_index", i)): e for i, e in enumerate(SEL)}
HE = json.load(open(f"{EVAL_DIR}/handeye.json"))
ROWS = slice(7, 32)
CAND_RADIUS = 1.5


def window_context(e, z, boxes):
    X = np.array(HE[e["seq"]]["X"])
    S = z["boundary_world_from_device"].astype(float) @ X
    W = scene.body_T(z)
    toS = S @ scene.inv(W[12, scene.HEAD])
    gt_l = (toS @ W[13:45, scene.LWRIST])[:, :3, 3]
    gt_r = (toS @ W[13:45, scene.RWRIST])[:, :3, 3]
    head_gt = toS @ W[13:45, scene.HEAD]
    bl, br = ((toS @ W[12, scene.LWRIST])[:3, 3], (toS @ W[12, scene.RWRIST])[:3, 3])
    cands = []
    for u, b in boxes.items():
        if b["cat"] not in scene.HAND_CATS:
            continue
        d0 = min(scene.box_dist(bl, b), scene.box_dist(br, b))
        if 0.15 <= d0 <= CAND_RADIUS or u == e["target_uid"]:
            cands.append(u)
    return (S, head_gt, gt_l, gt_r, cands, (bl, br))


def dist_curves(wl, wr, boxes, uids):
    return {
        u: np.minimum(scene.box_dist(wl, boxes[u]), scene.box_dist(wr, boxes[u]))
        for u in uids
    }


def by_seq():
    groups = defaultdict(list)
    for i, e in SEL.items():
        groups[e["seq"]].append((i, e))
    return groups


def dwell_by_window():
    out = defaultdict(dict)
    for r in pq.read_table(f"{EVAL_DIR}/strict_records.parquet").to_pylist():
        out[r["sample_id"]][int(r["uid"])] = float(r["dwell"])
    return out


def angle_deg(u, v):
    return float(
        np.degrees(
            np.arccos(
                np.clip(
                    u @ v / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-09), -1, 1
                )
            )
        )
    )


def cand_features(A_b, boxes, cands, bl, br, ctx_l, ctx_r, dwell):
    fwd = A_b[:3, 2]
    vel_l, vel_r = ((ctx_l[-1] - ctx_l[-5]) / 0.25, (ctx_r[-1] - ctx_r[-5]) / 0.25)
    feats = {}
    for u in cands:
        b = boxes[u]
        centre = b["R"] @ b["c"] + b["t"]
        dl, dr = (float(scene.box_dist(bl, b)), float(scene.box_dist(br, b)))
        ang = angle_deg(fwd, centre - A_b[:3, 3])
        hand, vel = (bl, vel_l) if dl <= dr else (br, vel_r)
        to = centre - hand
        speed = float(np.linalg.norm(vel))
        approach = float(vel @ to / max(np.linalg.norm(to), 1e-09))
        feats[str(u)] = {
            "cat": b["cat"],
            "centre": centre.tolist(),
            "d0": min(dl, dr),
            "head_angle": float(ang),
            "hand_speed": speed,
            "hand_approach": approach,
            "dwell": dwell.get(u, 0.0),
        }
    return feats


def sample_files(root, step, arm):
    files = {}
    for p in glob.glob(f"{root}/arm_{arm}/step_{step}/shard*/samples/*_k*.npz"):
        if os.path.getsize(p) == 0:
            continue
        if not os.path.exists(p[:-4] + ".json"):
            continue
        base = os.path.basename(p)[:-4]
        idx, k = (int(base.split("_")[0]), int(base.rsplit("_k", 1)[1]))
        files.setdefault(idx, []).append((arm, k, p))
    return files


def summary(head_pos, wl, wr, gt, boxes, cands):
    """head_pos [32,3], wrists [32,3] in S; gt = (head_pos, wl, wr, boundary head)."""
    g_head, g_l, g_r, hb = gt
    ade = 0.5 * (np.linalg.norm(wl - g_l, axis=1) + np.linalg.norm(wr - g_r, axis=1))
    return {
        "full": {
            str(u): float(v[ROWS].min())
            for u, v in dist_curves(wl, wr, boxes, cands).items()
        },
        "head_disp_16": (head_pos[15, :2] - hb[:2]).tolist(),
        "head_disp_32": (head_pos[31, :2] - hb[:2]).tolist(),
        "wrist_ade_m": float(ade.mean()),
        "wrist_fde_m": float(ade[31]),
        "head_fde_m": float(np.linalg.norm(head_pos[31] - g_head[31])),
    }


def per_sequence(args):
    seq, items, files, dwell_all = args
    boxes = scene.load_boxes(seq)
    data = scene.read_sidecar(seq, want={e["sample_id"] for _, e in items})
    out = []
    for i, e in items:
        z = data.get(e["sample_id"])
        if z is None or e["target_uid"] not in boxes:
            continue
        S, head_gt, gl, gr, cands, (bl, br) = window_context(e, z, boxes)
        W = scene.body_T(z)
        toS = S @ scene.inv(W[12, scene.HEAD])
        ctx_l = (toS @ W[0:13, scene.LWRIST])[:, :3, 3]
        ctx_r = (toS @ W[0:13, scene.RWRIST])[:, :3, 3]
        A_b = z["boundary_world_from_device"].astype(float)
        feats = cand_features(
            A_b, boxes, cands, bl, br, ctx_l, ctx_r, dwell_all.get(e["sample_id"], {})
        )
        gt = (head_gt[:, :3, 3], gl, gr, S[:3, 3])
        gt_sum = summary(gt[0], gl, gr, gt, boxes, cands)
        rec = {
            "output_index": i,
            "seq": seq,
            "pool": e["pool"],
            "target_uid": int(e["target_uid"]),
            "cands": feats,
            "gt": {
                "dmin": gt_sum["full"],
                "head_disp_16": gt_sum["head_disp_16"],
                "head_disp_32": gt_sum["head_disp_32"],
            },
            "samples": [],
        }
        for arm, k, p in files.get(i, []):
            try:
                with np.load(p) as f:
                    gen = f["generated"].astype(float)
            except (EOFError, OSError, ValueError) as error:
                raise ValueError(f"Unreadable required prediction: {p}") from error
            H, pl, pr = scene.world_traj(gen, S)
            rec["samples"].append(
                {"arm": arm, "k": k, **summary(H[:, :3, 3], pl, pr, gt, boxes, cands)}
            )
        out.append(rec)
    return out


def main():
    out_path, root, step = sys.argv[1:4]
    arm = sys.argv[4] if len(sys.argv) > 4 else PRED_ARM
    files = sample_files(root, step, arm)
    dwell_all = dwell_by_window()
    jobs = []
    for seq, items in sorted(by_seq().items()):
        if seq not in HE:
            continue
        sids = {e["sample_id"] for _, e in items}
        jobs.append(
            (
                seq,
                items,
                {i: files.get(i, []) for i, _ in items},
                {s: dwell_all.get(s, {}) for s in sids},
            )
        )
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "6"))) as ex:
        recs = [r for rs in ex.map(per_sequence, jobs) for r in rs]
    recs.sort(key=lambda r: r["output_index"])
    json.dump(recs, open(out_path, "w"))
    print("clips", len(recs), "samples", sum(len(r["samples"]) for r in recs))


if __name__ == "__main__":
    main()
