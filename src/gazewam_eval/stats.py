# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import numpy as np


def boot(d, seqs):
    rng = np.random.default_rng(0)
    useq = np.unique(seqs)
    idx = {s: np.flatnonzero(seqs == s) for s in useq}
    bs = [
        d[np.concatenate([idx[s] for s in rng.choice(useq, len(useq))])].mean()
        for _ in range(2000)
    ]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return (d.mean(), lo, hi)
