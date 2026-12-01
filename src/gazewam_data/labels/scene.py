# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Scene geometry, closed-loop poses, hand-reach events and gaze hits for labelling."""

from __future__ import annotations

import json

import numpy as np
import pyarrow.parquet as pq

HAND_CATS = {
    "Table",
    "Storage",
    "Refrigerator",
    "Sink",
    "WasherDryer",
    "Screen",
    "Lamp",
    "Anything",
    "Chair",
    "Couch",
    "Bed",
    "Toilet",
}


def quat_rot(q):
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    r = np.empty((*q.shape[:-1], 3, 3))
    r[..., 0, 0] = 1 - 2 * (y * y + z * z)
    r[..., 0, 1] = 2 * (x * y - z * w)
    r[..., 0, 2] = 2 * (x * z + y * w)
    r[..., 1, 0] = 2 * (x * y + z * w)
    r[..., 1, 1] = 1 - 2 * (x * x + z * z)
    r[..., 1, 2] = 2 * (y * z - x * w)
    r[..., 2, 0] = 2 * (x * z - y * w)
    r[..., 2, 1] = 2 * (y * z + x * w)
    r[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return r


def ang_deg(a, b):
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.degrees(np.arccos(np.clip(np.sum(a * b, -1), -1, 1)))


def load_boxes(d):
    inst = json.load(open(f"{d}/instances.json"))
    so = pq.read_table(f"{d}/scene_objects.parquet").to_pydict()
    bb = pq.read_table(f"{d}/3dbb.parquet").to_pydict()
    ext = {u: i for i, u in enumerate(bb["object_uid"])}
    boxes = []
    for i, u in enumerate(so["object_uid"]):
        if u not in ext:
            continue
        j = ext[u]
        lo = np.array(
            [
                bb["p_local_obj_xmin[m]"][j],
                bb["p_local_obj_ymin[m]"][j],
                bb["p_local_obj_zmin[m]"][j],
            ]
        )
        hi = np.array(
            [
                bb["p_local_obj_xmax[m]"][j],
                bb["p_local_obj_ymax[m]"][j],
                bb["p_local_obj_zmax[m]"][j],
            ]
        )
        q = np.array(
            [so["q_wo_w"][i], so["q_wo_x"][i], so["q_wo_y"][i], so["q_wo_z"][i]]
        )
        info = inst.get(str(u), {})
        boxes.append(
            {
                "uid": int(u),
                "cat": info.get("category", "?"),
                "name": info.get("instance_name", "?")[:60],
                "R": quat_rot(q),
                "t": np.array(
                    [so["t_wo_x[m]"][i], so["t_wo_y[m]"][i], so["t_wo_z[m]"][i]]
                ),
                "c": 0.5 * (lo + hi),
                "h": 0.5 * (hi - lo),
            }
        )
    return boxes


def box_dist(p, b):
    """Distance from points p [...,3] (world) to box b (0 inside)."""
    loc = np.einsum("ij,...i->...j", b["R"], p - b["t"]) - b["c"]
    return np.linalg.norm(np.maximum(np.abs(loc) - b["h"], 0.0), axis=-1)


def pose_table(path):
    t = pq.read_table(
        path,
        columns=[
            "timestamp_device_ns",
            "tx_world_device",
            "ty_world_device",
            "tz_world_device",
            "qw_world_device",
            "qx_world_device",
            "qy_world_device",
            "qz_world_device",
        ],
    ).to_pydict()
    ts = np.asarray(t["timestamp_device_ns"], np.int64)
    o = np.argsort(ts)
    p = np.stack([t["tx_world_device"], t["ty_world_device"], t["tz_world_device"]], 1)[
        o
    ]
    q = np.stack(
        [
            t["qw_world_device"],
            t["qx_world_device"],
            t["qy_world_device"],
            t["qz_world_device"],
        ],
        1,
    )[o]
    return (ts[o], p, q)


def sample_pose(tab, tq, tol_ns=5000000):
    ts, p, q = tab
    i = np.clip(np.searchsorted(ts, tq), 1, len(ts) - 1)
    j = np.where(np.abs(ts[i] - tq) < np.abs(ts[i - 1] - tq), i, i - 1)
    ok = np.abs(ts[j] - tq) < tol_ns
    m = np.broadcast_to(np.eye(4), (len(tq), 4, 4)).copy()
    m[:, :3, :3] = quat_rot(q[j])
    m[:, :3, 3] = p[j]
    return (m, ok)


def speed(p, t):
    v = np.zeros(len(p))
    v[1:-1] = np.linalg.norm(p[2:] - p[:-2], axis=-1) / np.maximum(
        t[2:] - t[:-2], 0.001
    )
    v[0], v[-1] = (v[1], v[-2])
    return np.convolve(v, np.ones(3) / 3, mode="same")


def hand_events(r, boxes, m_in=0.1):
    idx = [i for i, b in enumerate(boxes) if b["cat"] in HAND_CATS]
    out = []
    for side in ("L", "R"):
        p = r["band"][side]
        ok = r["band_ok"][side] & r["head_ok"]
        if ok.sum() < 64:
            continue
        D = np.stack([box_dist(p, boxes[i]) for i in idx], 1)
        D[~ok] = np.inf
        s = speed(p, r["t"])
        T = len(p)
        last = -(10**9)
        for a in range(24, T - 8):
            j = int(np.argmin(D[a]))
            if D[a, j] >= m_in or a - last < 8:
                continue
            col = D[:, j]
            if (col[a - 8 : a] < m_in).any() or not ok[a - 16 : a + 8].all():
                continue
            if np.linalg.norm(p[a] - p[a - 16]) < 0.15 or col[a - 16] < 0.15:
                continue
            if (col[a : a + 8] < m_in + 0.03).sum() < 5:
                continue
            o = a
            while o > a - 24 and s[o] >= 0.1:
                o -= 1
            pv = speed(r["pelvis_a"][:, :2], r["t"])
            out.append(
                {
                    "walking": bool(pv[o : a + 1].max() > 0.4),
                    "type": "hand_reach",
                    "hand": side,
                    "obj": idx[j],
                    "a": a,
                    "o": o,
                    "approach_m": float(np.linalg.norm(p[a] - p[o])),
                }
            )
            last = a
    return out


def gaze_window(g, t0_ns, t1_ns):
    a, b = np.searchsorted(g["ts"], [t0_ns, t1_ns])
    sel = slice(a, b)
    return (g["hit"][sel], g["valid"][sel])
