# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Refined look-then-touch labels (``out_ctx3``): like the strict labels, but distances
are taken to the fixated object's region (nested or stacked boxes) and the hand is
compared with the 3D gaze point."""

from __future__ import annotations

import json
import os

import numpy as np
import pyarrow.parquet as pq
from gazewam_data.labels import inputs, scene

STRIDE = 5
FIELDS = [
    "b",
    "uid",
    "dwell",
    "region_size",
    "ctx_min_dist_region",
    "pre2s_min_dist_region",
    "hand_to_gaze_point",
    "d_hand_b",
    "d_head",
    "head_approach_mps",
    "head_angle_deg",
    "walking",
    "ncand",
    "fut_min_dist_region",
    "contact20_ticks",
    "contact10_ticks",
]


def ray_entry(o, d, box):
    lo = box["R"].T @ (o - box["t"]) - box["c"]
    ld = box["R"].T @ d
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (-box["h"] - lo) / ld
        t2 = (box["h"] - lo) / ld
    tmin = np.nanmax(np.minimum(t1, t2))
    tmax = np.nanmin(np.maximum(t1, t2))
    if not np.isfinite(tmin) or tmax < max(tmin, 0):
        return None
    return o + max(tmin, 0.0) * d


def process(item):
    seq, out_dir = item
    out = f"{out_dir}/{seq}.json"
    if os.path.exists(out):
        return (seq, "cached")
    d = inputs.fetch(seq)
    try:
        boxes, g, r = inputs.load(d)
        gz = pq.read_table(
            f"{d}/gaze_scene_soft_candidates.parquet",
            columns=[
                "timestamp_device_ns",
                "origin_world_x_m",
                "origin_world_y_m",
                "origin_world_z_m",
                "direction_world_x",
                "direction_world_y",
                "direction_world_z",
                "ray_nearest_point_depth_m",
                "ray_nearest_point_distance_m",
            ],
        ).to_pydict()
        order = np.argsort(np.asarray(gz["timestamp_device_ns"], np.int64))
        g["o"] = np.stack(
            [gz["origin_world_x_m"], gz["origin_world_y_m"], gz["origin_world_z_m"]], 1
        )[order]
        g["d"] = np.stack(
            [gz["direction_world_x"], gz["direction_world_y"], gz["direction_world_z"]],
            1,
        )[order]
        g["pc_depth"] = np.asarray(gz["ray_nearest_point_depth_m"], float)[order]
        g["pc_dist"] = np.asarray(gz["ray_nearest_point_distance_m"], float)[order]
        T = len(r["ts"])
        inter = [i for i, b in enumerate(boxes) if b["cat"] in scene.HAND_CATS]
        col_of = {i: k for k, i in enumerate(inter)}
        uid2i = {boxes[i]["uid"]: i for i in inter}
        region = {}
        for i in inter:
            ci = boxes[i]["R"] @ boxes[i]["c"] + boxes[i]["t"]
            members = [col_of[i]]
            for j in inter:
                if j == i:
                    continue
                cj = boxes[j]["R"] @ boxes[j]["c"] + boxes[j]["t"]
                nested = (
                    float(scene.box_dist(cj, boxes[i])) <= 0.05
                    or float(scene.box_dist(ci, boxes[j])) <= 0.05
                )
                on_top = (
                    boxes[j]["cat"] == "Anything"
                    and float(scene.box_dist(cj, boxes[i])) <= 0.15
                    or (
                        boxes[i]["cat"] == "Anything"
                        and float(scene.box_dist(ci, boxes[j])) <= 0.15
                    )
                )
                if nested or on_top:
                    members.append(col_of[j])
            region[i] = members
        centers = {i: boxes[i]["R"] @ boxes[i]["c"] + boxes[i]["t"] for i in inter}
        D = {}
        for side in ("L", "R"):
            dd = np.stack([scene.box_dist(r["band"][side], boxes[j]) for j in inter], 1)
            dd[~r["band_ok"][side]] = np.inf
            D[side] = dd
        hs = scene.speed(r["head_w"][:, :2, 3], r["t"])
        hs16 = np.convolve(hs, np.ones(16) / 16, mode="same")
        recs, n_valid = ([], 0)
        for b in range(48, T - 33, STRIDE):
            if not r["head_ok"][b - 12 : b + 1].all():
                continue
            t1 = r["ts"][b]
            lo_i, hi_i = np.searchsorted(g["ts"], [t1 - 750000000, t1 + 1])
            idx = np.arange(lo_i, hi_i)[g["valid"][lo_i:hi_i]]
            if len(idx) < 3:
                continue
            n_valid += 1
            hv = g["hit"][idx]
            uids, counts = np.unique(hv, return_counts=True)
            head = r["head_w"][b][:3, 3]
            fwd = r["head_w"][b][:3, 2]
            walking = bool(hs16[b] > 0.375)
            for u, c in zip(uids, counts):
                u = int(u)
                if u not in uid2i or c / len(idx) < 0.33:
                    continue
                i = uid2i[u]
                cols = region[i]
                ctx_d = min(
                    D["L"][b - 12 : b + 1, cols].min(),
                    D["R"][b - 12 : b + 1, cols].min(),
                )
                if not np.isfinite(ctx_d) or ctx_d < 0.2:
                    continue
                pre_d = min(
                    D["L"][b - 32 : b + 1, cols].min(),
                    D["R"][b - 32 : b + 1, cols].min(),
                )
                db = min(D["L"][b, cols].min(), D["R"][b, cols].min())
                if not np.isfinite(db) or db > 1.5:
                    continue
                hgp = np.inf
                for k in idx[hv == u]:
                    if np.isfinite(g["pc_depth"][k]) and g["pc_dist"][k] <= 0.03:
                        p = g["o"][k] + g["pc_depth"][k] * g["d"][k]
                    else:
                        p = ray_entry(g["o"][k], g["d"][k], boxes[i])
                    if p is None:
                        continue
                    tk = int(np.clip(np.searchsorted(r["ts"], g["ts"][k]), 0, T - 1))
                    for side in ("L", "R"):
                        if r["band_ok"][side][tk]:
                            hgp = min(
                                hgp, float(np.linalg.norm(r["band"][side][tk] - p))
                            )
                fut = np.minimum(
                    D["L"][b + 1 : b + 33, cols].min(1),
                    D["R"][b + 1 : b + 33, cols].min(1),
                )
                c20 = np.where(fut[3:] <= 0.2)[0]
                c10 = np.where(fut[3:] <= 0.1)[0]
                d_head = float(scene.box_dist(head, boxes[i]))
                d_head_prev = float(scene.box_dist(r["head_w"][b - 8][:3, 3], boxes[i]))
                radius = 2.5 if walking else 1.0
                hands = [r["band"][s][b] for s in ("L", "R") if r["band_ok"][s][b]]
                ncand = 0
                if hands:
                    p0 = min(hands, key=lambda p: float(scene.box_dist(p, boxes[i])))
                    ncand = sum(
                        (
                            1
                            for j in inter
                            if float(scene.box_dist(p0, boxes[j])) < radius
                        )
                    )
                recs.append(
                    [
                        b,
                        u,
                        round(float(c) / len(idx), 3),
                        len(cols),
                        round(float(ctx_d), 3),
                        None if not np.isfinite(pre_d) else round(float(pre_d), 3),
                        None if not np.isfinite(hgp) else round(hgp, 3),
                        round(float(db), 3),
                        round(d_head, 3),
                        round((d_head_prev - d_head) / 0.5, 3),
                        round(float(scene.ang_deg(fwd, centers[i] - head)), 1),
                        int(walking),
                        ncand,
                        None
                        if not np.isfinite(fut.min())
                        else round(float(fut.min()), 3),
                        int(c20[0] + 4) if len(c20) else -1,
                        int(c10[0] + 4) if len(c10) else -1,
                    ]
                )
        res = {
            "seq": seq,
            "n_windows": n_valid,
            "cats": {str(boxes[i]["uid"]): boxes[i]["cat"] for i in inter},
            "fields": FIELDS,
            "records": recs,
        }
        json.dump(res, open(out + ".tmp", "w"))
        os.replace(out + ".tmp", out)
        status = f"ok windows={n_valid} records={len(recs)}"
    except Exception as exc:
        status = f"error {type(exc).__name__}: {exc}"
    return (seq, status)
