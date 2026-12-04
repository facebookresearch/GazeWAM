# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared pieces of the counterfactual-gaze scorers.

Counterfactual predictions are GazeWAM samples of the same clips with edited gaze input, saved as
ROOT/shard*/samples/IDX_<condition>_kK.npz. Clips are entries of $STRICTV_SELECTION; their
candidates and frames come from build_cache.window_context.
"""

from __future__ import annotations

import os
from collections import defaultdict

import numpy as np
from gazewam_eval import scene
from gazewam_release.protocol import SAMPLE_INDICES
from gazewam_eval.scorers.build_cache import dist_curves, ROWS


def dmins(path, S, boxes, cands):
    gen = np.load(path)["generated"].astype(float)
    _, pl, pr = scene.world_traj(gen, S)
    curves = dist_curves(pl, pr, boxes, cands)
    return {u: float(c[ROWS].min()) for u, c in curves.items()}


def readouts(d, uid, tau):
    v = np.array(list(d.values()))
    tied = v <= v.min() + 1e-09
    choose = float(tied[list(d).index(uid)]) / float(tied.sum())
    reach = float(d[uid] <= tau)
    return (choose, reach, reach * choose)


def sample_ks(n_k):
    if os.environ.get("KS"):
        return tuple((int(k) for k in os.environ["KS"].split(",")))
    return SAMPLE_INDICES if n_k == len(SAMPLE_INDICES) else tuple(range(n_k))


def boot(rows, fn, rng):
    """Sequence-cluster bootstrap (2,000 draws) of fn over rows, drawing from the shared rng."""
    seqs = sorted({r["seq"] for r in rows})
    by = defaultdict(list)
    for r in rows:
        by[r["seq"]].append(r)
    point = fn(rows)
    draws = []
    for _ in range(2000):
        pick = rng.choice(len(seqs), len(seqs))
        draws.append(fn([r for i in pick for r in by[seqs[i]]]))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return (point, lo, hi)
