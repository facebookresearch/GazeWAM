# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Object-decision rule shared by the scorers.

A sample chooses the candidate its wrists come closest to (future rows 7..31); candidates within
1e-9 m of the minimum tie and share the credit equally. It reaches an object when that distance
is at most tau.
"""

from __future__ import annotations

import numpy as np

TAUS = (0.1, 0.15, 0.2, 0.25)
# Arm label of GazeWAM predictions in prediction directories (arm_<label>) and caches.
PRED_ARM = "btok"


def choose_share(d, t):
    top = min(d.values())
    tied = [u for u, v in d.items() if v <= top + 1e-09]
    return float(t in tied) / len(tied)


def sample_values(s, t, gt_disp):
    d = s["full"]
    ch = choose_share(d, t)
    out = {"dmin_cm": 100 * d[t]}
    out["head_err_cm"] = 100 * float(
        np.linalg.norm(np.array(s["head_disp_32"]) - gt_disp)
    )
    for tau in TAUS:
        out[f"rc@{tau:.2f}"] = ch * float(d[t] <= tau)
        out[f"false@{tau:.2f}"] = float(d[t] <= tau)
    return out
