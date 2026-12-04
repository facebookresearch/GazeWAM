# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Train the motion autoencoder whose latents define motion_metrics' motion FID / KID.

usage: train_motion_encoder.py TRAIN_MOTION.npz OUT_DIR [SEED]

TRAIN_MOTION.npz is export_train_motion's output; a tenth of its sequences is held out for early
stopping. OUT_DIR (encoder_io bundle) holds the weights, normalization and a 16-dim PCA basis.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

LATENT, PCA_DIM, SEED = (32, 16, 0)
EPOCHS, BATCH, LR, PATIENCE = (120, 256, 0.001, 15)


class MotionAE(nn.Module):
    def __init__(self, channels=9, frames=32, latent=LATENT):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv1d(channels, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(64, 128, 4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv1d(128, 128, 4, stride=2, padding=1),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(128 * frames // 4, latent),
        )
        self.dec_in = nn.Linear(latent, 128 * frames // 4)
        self.dec = nn.Sequential(
            nn.GELU(),
            nn.ConvTranspose1d(128, 128, 4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose1d(128, 64, 4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv1d(64, channels, 3, padding=1),
        )
        self.frames = frames

    def encode(self, x):
        return self.enc(x)

    def forward(self, x):
        z = self.enc(x)
        return self.dec(self.dec_in(z).view(len(z), 128, self.frames // 4))


def main():
    global SEED
    data, out = (sys.argv[1], sys.argv[2])
    SEED = int(sys.argv[3]) if len(sys.argv) > 3 else SEED
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(32)
    z = np.load(data)
    x = z["X"].astype(np.float32)
    seqs = z["seq"]
    rng = np.random.default_rng(SEED)
    useq = np.unique(seqs)
    held = set(rng.choice(useq, max(1, len(useq) // 10), replace=False))
    va = np.array([s in held for s in seqs])
    mean = x[~va].reshape(-1, 9).mean(0)
    std = x[~va].reshape(-1, 9).std(0) + 1e-06
    xn = ((x - mean) / std).transpose(0, 2, 1)
    xt, xv = (torch.from_numpy(xn[~va]), torch.from_numpy(xn[va]))
    model = MotionAE()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    best, best_state, wait = (float("inf"), None, 0)
    g = torch.Generator().manual_seed(SEED)
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(xt), generator=g)
        for i in range(0, len(xt), BATCH):
            b = xt[perm[i : i + BATCH]]
            loss = ((model(b) - b) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = float(((model(xv) - xv) ** 2).mean())
        if vl < best - 1e-05:
            best, best_state, wait = (
                vl,
                {k: v.clone() for k, v in model.state_dict().items()},
                0,
            )
        else:
            wait += 1
        if ep % 10 == 0:
            print(f"epoch {ep} train {float(loss):.4f} held-out {vl:.4f}", flush=True)
        if wait >= PATIENCE:
            break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        rec = model(xv).numpy().transpose(0, 2, 1) * std + mean
    err_cm = (
        100 * np.linalg.norm((rec - x[va]).reshape(len(rec), 32, 3, 3), axis=-1).mean()
    )
    flat = xn[~va].reshape(int((~va).sum()), -1)
    pmean = flat.mean(0)
    _, sv, vt = np.linalg.svd(flat - pmean, full_matrices=False)
    explained = float((sv[:PCA_DIM] ** 2).sum() / (sv**2).sum())
    cfg = {
        "latent": LATENT,
        "pca_dim": PCA_DIM,
        "seed": SEED,
        "epochs_run": ep + 1,
        "batch": BATCH,
        "lr": LR,
        "n_train": int((~va).sum()),
        "n_heldout": int(va.sum()),
        "heldout_sequences": len(held),
        "heldout_mse_normalized": best,
        "heldout_position_error_cm": float(err_cm),
        "pca_explained_variance": explained,
        "data": data,
    }
    from gazewam_eval.encoder_io import save_encoder

    save_encoder(
        {
            "state_dict": best_state,
            "mean": mean,
            "std": std,
            "pca_mean": pmean,
            "pca_components": vt[:PCA_DIM],
            "config": cfg,
        },
        Path(out),
    )
    print(json.dumps(cfg, indent=1))
    print(f"ENCODER_DONE {out}")


if __name__ == "__main__":
    main()
