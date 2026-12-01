# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Strict look-then-touch labels (``out_ctx``): per 5-tick window, every object the
wearer fixated in the last 0.75 s with the hands still away from it, and when (if
ever) a new reach to it follows."""

from __future__ import annotations

import json
import os

import numpy as np
from gazewam_data.labels import inputs, scene

STRIDE = 5
RUN_GAP_S = 0.3
FIELDS = [
    "b",
    "uid",
    "dwell",
    "cont",
    "landed_in_ctx",
    "d_hand_b",
    "d_hand_ctx_min",
    "hand_approach_mps",
    "d_head",
    "head_approach_mps",
    "head_angle_deg",
    "walking",
    "ncand",
    "is_nearest",
    "is_headdir",
    "contact_after_ticks",
    "reach_walking",
]


def gaze_runs(g, uids):
    """Per box uid: list of (t_first_ns, t_last_ns) runs of gaze hits, merging gaps <= RUN_GAP_S."""
    out = {}
    ok = g["valid"]
    for u in uids:
        t = g["ts"][ok & (g["hit"] == u)]
        if len(t) == 0:
            continue
        cut = np.where(np.diff(t) > RUN_GAP_S * 1000000000.0)[0]
        starts = np.r_[0, cut + 1]
        ends = np.r_[cut, len(t) - 1]
        out[u] = [(int(t[s]), int(t[e])) for s, e in zip(starts, ends)]
    return out


def dmin(r, box, lo, hi):
    vals = [
        v
        for v in (inputs.min_dist(r, s, box, lo, hi) for s in ("L", "R"))
        if v is not None
    ]
    return min(vals) if vals else None


def process(item):
    seq, out_dir = item
    out = f"{out_dir}/{seq}.json"
    if os.path.exists(out):
        return (seq, "cached")
    d = inputs.fetch(seq)
    try:
        boxes, g, r = inputs.load(d)
        T = len(r["ts"])
        inter = [i for i, b in enumerate(boxes) if b["cat"] in scene.HAND_CATS]
        uid2i = {boxes[i]["uid"]: i for i in inter}
        centers = {i: boxes[i]["R"] @ boxes[i]["c"] + boxes[i]["t"] for i in inter}
        hs = scene.speed(r["head_w"][:, :2, 3], r["t"])
        hs16 = np.convolve(hs, np.ones(16) / 16, mode="same")
        reaches = []
        for e in scene.hand_events(r, boxes):
            e["walking"] = bool(hs16[e["o"] : e["a"] + 1].max() > 0.375)
            dp = inputs.min_dist(
                r, e["hand"], boxes[e["obj"]], e["a"] - 48, e["a"] - 16
            )
            e["new_obj"] = dp is not None and dp >= 0.15
            reaches.append(e)
        by_obj = {}
        for k, e in enumerate(reaches):
            if e["new_obj"]:
                by_obj.setdefault(e["obj"], []).append(k)
        runs = gaze_runs(g, list(uid2i))
        recs, n_valid = ([], 0)
        for b in range(48, T - 33, STRIDE):
            if not r["head_ok"][b - 12 : b + 1].all():
                continue
            t1 = r["ts"][b]
            hits, valid = scene.gaze_window(g, t1 - 750000000, t1 + 1)
            hv = hits[valid]
            if len(hv) < 3:
                continue
            n_valid += 1
            uids, counts = np.unique(hv, return_counts=True)
            head = r["head_w"][b][:3, 3]
            head_prev = r["head_w"][b - 8][:3, 3]
            fwd = r["head_w"][b][:3, 2]
            walking = bool(hs16[b] > 0.375)
            hands = {
                s: r["band"][s][b]
                for s in ("L", "R")
                if r["band_ok"][s][b] and r["band_ok"][s][b - 4]
            }
            for u, c in zip(uids, counts):
                u = int(u)
                if u not in uid2i or c / len(hv) < 0.33:
                    continue
                i = uid2i[u]
                box = boxes[i]
                dc = dmin(r, box, b - 12, b)
                d2 = dmin(r, box, b - 32, b)
                if (
                    dc is None
                    or dc < 0.2
                    or (d2 is not None and d2 < 0.15)
                    or (not hands)
                ):
                    continue
                dist_b = {s: float(scene.box_dist(p, box)) for s, p in hands.items()}
                side = min(dist_b, key=dist_b.get)
                if dist_b[side] > 1.5:
                    continue
                d_prev = float(scene.box_dist(r["band"][side][b - 4], box))
                rr = runs.get(u, [])
                cont = any(
                    (t0 <= t1 - 375000000 and _tt1 >= t1 - 50000000 for t0, _tt1 in rr)
                )
                landed = False
                for j, (t0, _tt1) in enumerate(rr):
                    if t1 - 750000000 < t0 <= t1 - 100000000:
                        prev_end = rr[j - 1][1] if j > 0 else None
                        landed = prev_end is None or t0 - prev_end >= 1000000000
                d_head = float(scene.box_dist(head, box))
                d_head_prev = float(scene.box_dist(head_prev, box))
                p = hands[side]
                radius = 2.5 if walking else 1.0
                cand = [j for j in inter if float(scene.box_dist(p, boxes[j])) < radius]
                if i not in cand:
                    cand.append(i)
                nearest = (
                    cand[
                        int(
                            np.argmin(
                                [float(scene.box_dist(p, boxes[j])) for j in cand]
                            )
                        )
                    ]
                    == i
                )
                angs = [float(scene.ang_deg(fwd, centers[j] - head)) for j in cand]
                headdir = cand[int(np.argmin(angs))] == i
                arr = [
                    (reaches[k]["a"] - b, k)
                    for k in by_obj.get(i, [])
                    if 4 <= reaches[k]["a"] - b <= 32
                ]
                a_off, k0 = min(arr) if arr else (-1, None)
                recs.append(
                    [
                        b,
                        u,
                        round(float(c) / len(hv), 3),
                        int(cont),
                        int(landed),
                        round(dist_b[side], 3),
                        round(dc, 3),
                        round((d_prev - dist_b[side]) / 0.25, 3),
                        round(d_head, 3),
                        round((d_head_prev - d_head) / 0.5, 3),
                        round(float(scene.ang_deg(fwd, centers[i] - head)), 1),
                        int(walking),
                        len(cand),
                        int(nearest),
                        int(headdir),
                        a_off,
                        int(reaches[k0]["walking"]) if k0 is not None else -1,
                    ]
                )
        res = {
            "seq": seq,
            "n_windows": n_valid,
            "cats": {str(boxes[i]["uid"]): boxes[i]["cat"] for i in inter},
            "fields": FIELDS,
            "records": recs,
            "n_new_reaches": sum((1 for e in reaches if e["new_obj"])),
        }
        json.dump(res, open(out + ".tmp", "w"))
        os.replace(out + ".tmp", out)
        status = f"ok windows={n_valid} records={len(recs)}"
    except Exception as exc:
        status = f"error {type(exc).__name__}: {exc}"
    return (seq, status)
