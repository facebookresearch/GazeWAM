# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Per-sequence label inputs: object boxes, 16 Hz head/wrist poses and gaze hits."""

from __future__ import annotations

import numpy as np
import pyarrow.parquet as pq
from gazewam_data.labels import scene

TICK_NS = 62500000
FILES = [
    "objects/3dbb.parquet",
    "objects/instances.json",
    "objects/scene_objects.parquet",
    "relations/gaze_scene_soft_candidates.parquet",
    "aligned/rgb_native_alignment.parquet",
    "trajectories/head_closed.parquet",
    "trajectories/left_wrist_closed.parquet",
    "trajectories/right_wrist_closed.parquet",
]
LOCAL = "work/objects"


def fetch(seq):
    from pathlib import Path

    local = Path(LOCAL) / seq
    if not all(((local / Path(f).name).is_file() for f in FILES)):
        raise FileNotFoundError(
            "Stage the frozen R5 label inputs before computing labels"
        )
    return str(local)


def load(d):
    boxes = scene.load_boxes(d)
    head = scene.pose_table(f"{d}/head_closed.parquet")
    lw = scene.pose_table(f"{d}/left_wrist_closed.parquet")
    rw = scene.pose_table(f"{d}/right_wrist_closed.parquet")
    cols = [
        "rgb_device_time_ns",
        "left_wrist_query_device_time_ns",
        "right_wrist_query_device_time_ns",
        "left_wrist_valid",
        "right_wrist_valid",
    ]
    al = {
        k: np.asarray(v)
        for k, v in pq.read_table(f"{d}/rgb_native_alignment.parquet", columns=cols)
        .to_pydict()
        .items()
    }
    order = np.argsort(al["rgb_device_time_ns"])
    al = {k: v[order] for k, v in al.items()}
    rt = al["rgb_device_time_ns"].astype(np.int64)
    ticks = np.arange(rt[0], rt[-1], TICK_NS, dtype=np.int64)
    i = np.clip(np.searchsorted(rt, ticks), 1, len(rt) - 1)
    k = np.where(np.abs(rt[i] - ticks) < np.abs(rt[i - 1] - ticks), i, i - 1)
    on_tick = np.abs(rt[k] - ticks) <= 40000000
    th, okh = scene.sample_pose(head, ticks)
    lq = np.interp(
        ticks, rt, al["left_wrist_query_device_time_ns"].astype(np.float64)
    ).astype(np.int64)
    rq = np.interp(
        ticks, rt, al["right_wrist_query_device_time_ns"].astype(np.float64)
    ).astype(np.int64)
    tl, okl = scene.sample_pose(lw, lq)
    tr, okr = scene.sample_pose(rw, rq)
    r = {
        "ts": ticks,
        "t": (ticks - ticks[0]) / 1000000000.0,
        "head_w": th,
        "head_ok": okh & on_tick,
        "band": {"L": tl[:, :3, 3], "R": tr[:, :3, 3]},
        "band_ok": {
            "L": okl & on_tick & al["left_wrist_valid"][k].astype(bool),
            "R": okr & on_tick & al["right_wrist_valid"][k].astype(bool),
        },
        "pelvis_a": th[:, :3, 3],
    }
    gcols = ["timestamp_device_ns", "world_ray_valid", "ray_hit_object_uid"]
    gz = pq.read_table(
        f"{d}/gaze_scene_soft_candidates.parquet", columns=gcols
    ).to_pydict()
    g = {
        "ts": np.asarray(gz["timestamp_device_ns"], np.int64),
        "valid": np.asarray(gz["world_ray_valid"], bool),
        "hit": np.asarray(gz["ray_hit_object_uid"], np.int64),
    }
    order = np.argsort(g["ts"])
    g = {kk: v[order] for kk, v in g.items()}
    return (boxes, g, r)


def min_dist(r, side, box, lo, hi):
    lo = max(lo, 0)
    ok = r["band_ok"][side][lo : hi + 1]
    if ok.sum() < max(3, (hi - lo + 1) // 2):
        return None
    return float(scene.box_dist(r["band"][side][lo : hi + 1][ok], box).min())
