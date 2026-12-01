# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Scene geometry and per-sequence scene inputs.

Rigid transforms, oriented-box surface distances and the decoding of predicted future rows
into world-frame head and wrist trajectories, plus readers for the two per-sequence inputs
under $GAZE_EVAL_DIR: sample sidecars (sidecar/SEQ.tar) and object boxes (r5/SEQ/).
"""

from __future__ import annotations

import io
import json
import os
import tarfile

import numpy as np
import pyarrow.parquet as pq

EVAL_DIR = os.environ.get("GAZE_EVAL_DIR", "outputs/evaluation_inputs")
SIDECAR = f"{EVAL_DIR}/sidecar"
R5 = f"{EVAL_DIR}/r5"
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
HEAD, LWRIST, RWRIST = (6, 14, 10)
FIELDS = (
    "sample_id",
    "boundary_world_from_device",
    "body_translation_m",
    "body_quaternion_wxyz",
    "body_joint_valid",
    "device_timestamps_ns",
    "prediction_boundary_device_time_ns",
    "intent_records_json",
    "gaze_frame_preview_uv_normalized",
    "gaze_frame_rgb_uv_valid",
)


def quat_rot(q):
    w, x, y, z = np.moveaxis(np.asarray(q, float), -1, 0)
    return np.stack(
        [
            np.stack(
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1
            ),
            np.stack(
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1
            ),
            np.stack(
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1
            ),
        ],
        -2,
    )


def body_T(z, frames=None):
    """[F,23,4,4] XSens world-from-segment."""
    frames = slice(None) if frames is None else frames
    tr = np.asarray(z["body_translation_m"], float)[frames]
    q = np.asarray(z["body_quaternion_wxyz"], float)[frames]
    T = np.broadcast_to(np.eye(4), (*tr.shape[:-1], 4, 4)).copy()
    T[..., :3, :3] = quat_rot(q)
    T[..., :3, 3] = tr
    return T


def inv(T):
    out = np.broadcast_to(np.eye(4), T.shape).copy()
    R = np.swapaxes(T[..., :3, :3], -1, -2)
    out[..., :3, :3] = R
    out[..., :3, 3] = -np.einsum("...ij,...j->...i", R, T[..., :3, 3])
    return out


def read_sidecar(seq, want=None, fields=FIELDS):
    out = {}
    with tarfile.open(f"{SIDECAR}/{seq}.tar") as a:
        for m in a:
            if not m.name.endswith(".npz"):
                continue
            sid = m.name.rsplit("/", 1)[-1][:-4]
            if want is not None and sid not in want:
                continue
            with np.load(io.BytesIO(a.extractfile(m).read()), allow_pickle=False) as z:
                out[sid] = {k: np.asarray(z[k]) for k in fields if k in z.files}
    return out


def load_boxes(seq):
    d = f"{R5}/{seq}"
    inst = json.load(open(f"{d}/instances.json"))
    so = pq.read_table(f"{d}/scene_objects.parquet").to_pydict()
    bb = pq.read_table(f"{d}/3dbb.parquet").to_pydict()
    ext = {u: i for i, u in enumerate(bb["object_uid"])}
    boxes = {}
    for i, u in enumerate(so["object_uid"]):
        if u not in ext:
            continue
        j = ext[u]
        lo = np.array([bb[f"p_local_obj_{a}min[m]"][j] for a in "xyz"])
        hi = np.array([bb[f"p_local_obj_{a}max[m]"][j] for a in "xyz"])
        q = np.array(
            [so["q_wo_w"][i], so["q_wo_x"][i], so["q_wo_y"][i], so["q_wo_z"][i]]
        )
        info = inst.get(str(u), {})
        boxes[int(u)] = {
            "uid": int(u),
            "cat": info.get("category", "?"),
            "R": quat_rot(q),
            "t": np.array([so["t_wo_x[m]"][i], so["t_wo_y[m]"][i], so["t_wo_z[m]"][i]]),
            "c": 0.5 * (lo + hi),
            "h": 0.5 * (hi - lo),
        }
    return boxes


def box_dist(p, b):
    loc = np.einsum("ij,...i->...j", b["R"], p - b["t"]) - b["c"]
    return np.linalg.norm(np.maximum(np.abs(loc) - b["h"], 0.0), axis=-1)


def rot6d(v):
    a, b = (v[..., :3], v[..., 3:6])
    a = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-08)
    b = b - np.sum(a * b, -1, keepdims=True) * a
    b = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-08)
    return np.stack([a, b, np.cross(a, b)], -1)


def pose9_to_T(v, tscale=1.0):
    T = np.broadcast_to(np.eye(4), (*v.shape[:-1], 4, 4)).copy()
    T[..., :3, :3] = rot6d(v[..., 3:9])
    T[..., :3, 3] = v[..., :3] / tscale
    return T


def world_traj(actions, T_world_head_b):
    """De-normalized future rows [32,29] -> head [32,4,4], wrists [32,3] (frames 13..44)."""
    D = pose9_to_T(actions[:, 0:9], tscale=20.0)
    heads, cur = ([], T_world_head_b.copy())
    for t in range(len(D)):
        cur = cur @ D[t]
        heads.append(cur.copy())
    H = np.stack(heads)
    return (
        H,
        (H @ pose9_to_T(actions[:, 9:18]))[:, :3, 3],
        (H @ pose9_to_T(actions[:, 18:27]))[:, :3, 3],
    )
