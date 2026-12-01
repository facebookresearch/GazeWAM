# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""I3D / Inception features and LPIPS of GazeWAM's 256 px future videos, for video_metrics.

usage: video_features.py PART_DIR SELECTION CLIPS I3D INCEPTION ALEXNET OUT.npz
           [--arm btok] [--ks 0,1,2,6,7] [--chunk i/n] [--threads 8]
           [--target-dir DIR] [--target-arm ARM] [--step 000010000] [--limit N]

PART_DIR holds arm_<arm>/step_<step>/shard*/samples/IDX_kK_future256_video.npz (generated) and
IDX_target_future256_video.npz (recorded future). CLIPS is "-" for every clip of SELECTION, or a
JSON {selection file name: [output_index, ...]}. The recorded future is read from
--target-dir/arm_<--target-arm> (default: PART_DIR and the GazeWAM arm itself); when that is a
different directory, every 100th clip checks it against GazeWAM's own copy (mean |difference|
< 0.5). Weights are checked by SHA-256 prefix. OUT holds idx, i3d_target, inc_target and
i3d_<arm>_k<k>, inc_<arm>_k<k>, lpips_<arm>_k<k> (LPIPS against the recorded future).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os

import cleanfid.inception_pytorch as fidinc
import lpips
import numpy as np
import torch
import torchvision
from gazewam_eval.decision import PRED_ARM
from gazewam_release.protocol import sample_indices


def sha_prefix(path, prefix):
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    assert digest.startswith(prefix), (path, digest)


def build_i3d(path):
    sha_prefix(path, "bec6519f")
    return torch.jit.load(path, map_location="cpu").eval()


def build_inception(path):
    sha_prefix(path, "6726825d")
    state = torch.load(path, map_location="cpu", weights_only=True)
    fidinc.load_state_dict_from_url = lambda *a, **k: state
    block = fidinc.InceptionV3.BLOCK_INDEX_BY_DIM[2048]
    return fidinc.InceptionV3(
        [block], resize_input=False, normalize_input=True, use_fid_inception=True
    ).eval()


def build_lpips(path):
    sha_prefix(path, "7be5be79")
    model = lpips.LPIPS(net="alex", pretrained=True, pnet_rand=True, verbose=False)
    features = torchvision.models.alexnet()
    features.load_state_dict(torch.load(path, weights_only=True))
    for k in range(1, 6):
        for name, module in getattr(model.net, f"slice{k}").named_children():
            module.load_state_dict(features.features[int(name)].state_dict())
    return model.eval()


def load_video(path):
    v = np.load(path)["video"]
    assert v.shape == (32, 256, 256, 3) and v.dtype == np.uint8, (path, v.shape)
    return torch.from_numpy(v)


def sample_index(part_dir, arm, step):
    out = {}
    for p in glob.glob(
        f"{part_dir}/arm_{arm}/step_{step}/shard*/samples/*_future256_video.npz"
    ):
        out[os.path.basename(p)] = p
    return out


@torch.no_grad()
def features(models, videos):
    """videos: list of uint8 [32, 256, 256, 3] tensors -> (i3d [V, 400], inception [V, 32, 2048]).

    One video per I3D call and 32 frames per Inception call keep the memory per process small;
    eval-mode networks give the same features in any batch split.
    """
    i3d, inception = models
    logits, pools = ([], [])
    for v in videos:
        x = v.permute(3, 0, 1, 2).contiguous().float()[None]
        logits.append(i3d(x, rescale=True, resize=True, return_features=True)[0])
        frames = v.permute(0, 3, 1, 2).float() / 255.0
        frames = torch.nn.functional.interpolate(
            frames, size=(299, 299), mode="bilinear", align_corners=False
        )
        pools.append(inception(frames)[0].flatten(1))
    return (torch.stack(logits).numpy(), torch.stack(pools).numpy())


@torch.no_grad()
def lpips_video(model, gen, target):
    a = gen.permute(0, 3, 1, 2).float() / 127.5 - 1.0
    b = target.permute(0, 3, 1, 2).float() / 127.5 - 1.0
    return float(model(a, b).flatten().mean())


def clip_indexes(selection, clips):
    if clips == "-":
        return sorted(int(r["output_index"]) for r in json.load(open(selection)))
    return sorted(json.load(open(clips))[os.path.basename(selection)])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in (
        "part_dir",
        "selection",
        "clips",
        "i3d",
        "inception",
        "alexnet",
        "out",
    ):
        ap.add_argument(name)
    ap.add_argument("--arm", default=PRED_ARM)
    ap.add_argument("--ks", default=",".join(map(str, sample_indices())))
    ap.add_argument("--chunk", default="0/1")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument(
        "--target-dir",
        default="",
        help="part dir holding the recorded futures (default: part_dir)",
    )
    ap.add_argument(
        "--target-arm",
        default="",
        help="arm directory holding the recorded futures (default: --arm)",
    )
    ap.add_argument("--step", default="000010000")
    ap.add_argument("--limit", type=int, default=0, help="first N clips only (tests)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    arm, ks = (args.arm, [int(k) for k in args.ks.split(",")])
    idxs = clip_indexes(args.selection, args.clips)
    ci, cn = (int(v) for v in args.chunk.split("/"))
    idxs = idxs[ci::cn]
    if args.limit:
        idxs = idxs[: args.limit]
    files = sample_index(args.part_dir, arm, args.step)
    target_arm = args.target_arm or arm
    separate = target_arm != arm or bool(args.target_dir)
    target_files = sample_index(args.target_dir or args.part_dir, target_arm, args.step)
    models = (build_i3d(args.i3d), build_inception(args.inception))
    lp = build_lpips(args.alexnet)
    out = {"idx": [], "i3d_target": [], "inc_target": []}
    for k in ks:
        out.update(
            {f"i3d_{arm}_k{k}": [], f"inc_{arm}_k{k}": [], f"lpips_{arm}_k{k}": []}
        )
    for n, i in enumerate(idxs):
        target = load_video(target_files[f"{i:05d}_target_future256_video.npz"])
        if n % 100 == 0 and separate:
            own = load_video(files[f"{i:05d}_target_future256_video.npz"])
            diff = float((own.float() - target.float()).abs().mean())
            assert diff < 0.5, (args.part_dir, i, diff)
        gens = [load_video(files[f"{i:05d}_k{k}_future256_video.npz"]) for k in ks]
        logits, pool = features(models, [target] + gens)
        out["idx"].append(i)
        out["i3d_target"].append(logits[0])
        out["inc_target"].append(pool[0])
        for j, k in enumerate(ks, start=1):
            out[f"i3d_{arm}_k{k}"].append(logits[j])
            out[f"inc_{arm}_k{k}"].append(pool[j])
            out[f"lpips_{arm}_k{k}"].append(lpips_video(lp, gens[j - 1], target))
        if n % 50 == 0:
            print(
                f"{args.part_dir} chunk {args.chunk}: {n + 1}/{len(idxs)}", flush=True
            )
    np.savez(args.out, **{k: np.array(v) for k, v in out.items()})
    print("VIDEO_FEATURES_DONE", args.out, len(idxs), flush=True)


if __name__ == "__main__":
    main()
