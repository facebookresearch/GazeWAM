# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Export recorded training futures for the motion encoder (train_motion_encoder).

usage: export_train_motion.py OUT.npz [SEED] [WORKERS]

$GAZEWAM_TRAIN_RANDOM_ROOT holds the training shards SEQ__random__*.tar. One shard per training
sequence is drawn with random.Random(SEED); every train-split sample with valid head and wrist
joints contributes its [32, 9] future (motion_features.from_body). OUT holds X, sample_id, seq.
"""

from __future__ import annotations

import io
import json
import os
import random
import sys
import tarfile
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from gazewam_eval.scorers import motion_features as MF

DATA = os.environ["GAZEWAM_TRAIN_RANDOM_ROOT"]
JOINTS = (MF.HEAD, MF.LEFT_WRIST, MF.RIGHT_WRIST)


def list_shards():
    return sorted(
        p.name for p in Path(DATA).iterdir() if p.is_file() and p.suffix == ".tar"
    )


def read_shard(shard, tmp):
    local = os.path.join(DATA, shard)
    rows = []
    try:
        with tarfile.open(local) as tf:
            for m in tf:
                if not m.name.endswith(".npz"):
                    continue
                z = np.load(io.BytesIO(tf.extractfile(m).read()))
                if str(z["split"]) != "train":
                    raise ValueError(f"{shard}: sample split {z['split']}")
                valid = z["body_joint_valid"][MF.CONTEXT_FRAMES - 1 :][:, JOINTS]
                if not valid.all():
                    continue
                x = MF.from_body(z["body_translation_m"], z["body_quaternion_wxyz"])
                if np.isfinite(x).all():
                    rows.append((m.name[: -len(".npz")], x.astype(np.float32)))
    finally:
        pass
    return (shard, rows)


def main():
    out = sys.argv[1]
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    by_seq = defaultdict(list)
    for s in list_shards():
        by_seq[s.split("__random__")[0]].append(s)
    rng = random.Random(seed)
    chosen = [rng.choice(sorted(v)) for _, v in sorted(by_seq.items())]
    print(f"{len(by_seq)} training sequences, {len(chosen)} shards", flush=True)
    xs, sids, seqs = ([], [], [])
    with (
        tempfile.TemporaryDirectory(dir="/tmp") as tmp,
        ThreadPoolExecutor(workers) as ex,
    ):
        for i, (shard, rows) in enumerate(ex.map(lambda s: read_shard(s, tmp), chosen)):
            for sid, x in rows:
                xs.append(x)
                sids.append(sid)
                seqs.append(shard.split("__random__")[0])
            if i % 50 == 0:
                print(f"{i + 1}/{len(chosen)} shards, {len(xs)} clips", flush=True)
    np.savez_compressed(
        out, X=np.stack(xs), sample_id=np.array(sids), seq=np.array(seqs)
    )
    json.dump(
        {"seed": seed, "shards": chosen, "n_clips": len(xs)},
        open(out + ".shards.json", "w"),
        indent=1,
    )
    print(f"EXPORT_DONE {len(xs)} clips from {len(chosen)} shards -> {out}")


if __name__ == "__main__":
    main()
