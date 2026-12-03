# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""GazeWAM inference on a frozen clip selection.

Runs one shard of a selection with K seeds per clip and saves every sample's
de-normalized future actions, so the decision metrics can be scored offline against
3D object boxes. Per sample it also records the action and video metrics plus PSNR
inside a 30-degree window around the ground-truth future gaze and around the last
observed context gaze. Shards are contiguous groups of dataset tars so each process
stages only its own data; with several processes per host, every rank takes its own
shard.

With ``--counterfactual``, clips come from a counterfactual-gaze spec instead and
each clip is generated once per named gaze condition with identical seeds: the
condition replaces the context gaze inputs (numeric CPF yaw/pitch/depth, validity
and the crop centres) so only the observed gaze differs between conditions.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import sys
import tarfile
from pathlib import Path
from typing import Any

from gazewam_model.assets import sample_indices, stage_model_assets
from gazewam_model.inference_runtime import prepare_inference_launch

_BUNDLE_ROOT = Path(__file__).resolve().parents[2]
if str(_BUNDLE_ROOT) not in sys.path:
    sys.path.insert(0, str(_BUNDLE_ROOT))
# Each launcher process is an independent single-GPU job: the shard comes from the
# launcher rank, but init_script must not join a process group (model init would
# then run collectives that independent shards cannot keep in step).
_LAUNCH_RANK, _LAUNCH_WORLD, _LAUNCH_LOCAL = prepare_inference_launch()

import numpy as np
import torch
from cosmos_framework.inference.args import OmniSetupOverrides
from cosmos_framework.inference.common.init import init_output_dir
from cosmos_framework.inference.inference import OmniInference
from cosmos_framework.scripts.action_policy_server_robolab import (
    _build_data_batch_from_sample,
)
from cosmos_framework.scripts.action_policy_server_utils import (
    disable_runtime_ema_for_frozen_config,
)
from gazewam_model.datasets.gazewam_dataset import (
    ACTION_ROWS,
    CONTEXT_ACTIONS,
    CONTEXT_FRAMES,
    denormalize_actions,
    get_gazewam_dataset,
    MODEL_ACTION_DIM,
)

# Importing sample_io runs the framework's init_script() exactly once.
from gazewam_model.eval_serving import sample_io, video_io as base
from gazewam_model.models.model_inputs import single_generated_video_latent

logger: logging.Logger = logging.getLogger(__name__)
# Half side of the 30-degree gaze crop (about 384 of 1408 preview pixels).
_ROI_HALF = 0.1365
_SEED_STRIDE = 1000000


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--selection", required=True)
    parser.add_argument(
        "--split", default="test", help="dataset split, e.g. test or test.candidate"
    )
    parser.add_argument("--counterfactual", default="")
    parser.add_argument("--conditions", default="gT,gD")
    parser.add_argument("--job-index", type=int, default=0)
    parser.add_argument("--num-jobs", type=int, default=1)
    parser.add_argument(
        "--sample-indices",
        default="0,1,2,6,7",
        help="comma-separated sample indices k; sample k of a clip uses seed = seed + output_index + k * 1e6",
    )
    parser.add_argument("--max-clips", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--num-steps", type=int, default=35)
    parser.add_argument("--guidance", type=float, default=2.0)
    parser.add_argument("--shift", type=float, default=5.0)
    parser.add_argument(
        "--video-sample-ids",
        default="",
        help="comma-separated sample ids: run only these clips (output_index and seeds unchanged) and also save their decoded 45-frame videos",
    )
    parser.add_argument(
        "--clip-indexes",
        default="",
        help="JSON {selection file name: [output_index, ...]}: run only these clips of --selection, output_index and seeds unchanged (sample ids are not unique within a selection)",
    )
    parser.add_argument(
        "--save-future-video-res",
        type=int,
        default=0,
        help="if > 0, save every clip's 32 future frames (target once, each sample) resized to this square size as uint8, for LPIPS / FVD; generation is unchanged",
    )
    return parser.parse_args()


def _stage(args: argparse.Namespace) -> str:
    stage_model_assets()
    return base._stage_checkpoint(args.checkpoint_path)


def _make_dataset(root: str, tokenizer_config: Any, split: str) -> Any:
    """The training dataset construction without caption dropout."""
    return get_gazewam_dataset(
        root=root,
        split=split,
        tokenizer_config=tokenizer_config,
        cfg_dropout_rate=0.0,
        resolution="480",
        max_action_dim=MODEL_ACTION_DIM,
    )


def shard_rows(
    rows: list[tuple[int, str, str]], shard_index: int, num_shards: int
) -> list[tuple[int, str, str]]:
    """Split (output_index, sample_id, tar) rows by contiguous groups of tar names."""
    names = sorted({row[2] for row in rows})
    per_name = {name: [row for row in rows if row[2] == name] for name in names}
    groups: list[list[str]] = [[] for _ in range(num_shards)]
    target = len(rows) / num_shards
    done = 0
    group = 0
    for name in names:
        groups[group].append(name)
        done += len(per_name[name])
        if done >= target * (group + 1) and group < num_shards - 1:
            group += 1
    return [row for name in groups[shard_index] for row in per_name[name]]


def _resolve_sources(
    rows: list[tuple[int, str, str]], dataset: Any
) -> list[tuple[int, str, str]]:
    """Find the shard holding each selected sample.

    The selections name the frozen test shards. A dataset rebuilt from NymeriaPlus
    packs the same windows into differently numbered shards, so a sample missing
    from its named shard is looked up by member name across the split's shards.
    """
    sources = {Path(source).name: source for source, _count in dataset.records}
    members: dict[str, set[str]] = {}

    def names(source: str) -> set[str]:
        if source not in members:
            with tarfile.open(dataset.stage_shard(source), "r") as archive:
                members[source] = set(archive.getnames())
        return members[source]

    owners: dict[str, list[str]] | None = None
    resolved = []
    for index, sample_id, name in rows:
        member = f"{sample_id}.npz"
        source = sources.get(name)
        if source is None or member not in names(source):
            if owners is None:
                owners = {}
                for candidate, _count in dataset.records:
                    for held in names(candidate):
                        owners.setdefault(held, []).append(candidate)
            found = owners.get(member, [])
            if len(found) != 1:
                raise ValueError(
                    f"{member} is in {len(found)} shards of split {dataset.split!r}"
                )
            source = found[0]
        resolved.append((index, sample_id, source))
    return resolved


def _roi_psnr(
    target: np.ndarray, generated: np.ndarray, uv: np.ndarray, valid: np.ndarray
) -> tuple[float | None, int]:
    height, width = target.shape[1:3]
    errors = []
    for frame in range(target.shape[0]):
        if not valid[frame] or not np.isfinite(uv[frame]).all():
            continue
        cx, cy = (float(uv[frame][0]) * width, float(uv[frame][1]) * height)
        hx, hy = (_ROI_HALF * width, _ROI_HALF * height)
        x0, x1 = (int(max(cx - hx, 0)), int(min(cx + hx, width)))
        y0, y1 = (int(max(cy - hy, 0)), int(min(cy + hy, height)))
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        diff = target[frame, y0:y1, x0:x1].astype(np.float32) - generated[
            frame, y0:y1, x0:x1
        ].astype(np.float32)
        errors.append(float(np.mean(diff * diff)))
    if not errors:
        return (None, 0)
    mse = max(float(np.mean(errors)), 1e-08)
    return (20.0 * math.log10(255.0) - 10.0 * math.log10(mse), len(errors))


def _gaze_roi_metrics(
    arrays: dict[str, np.ndarray], videos: tuple[np.ndarray, np.ndarray]
) -> dict[str, float | int | None]:
    uv = np.asarray(arrays["gaze_frame_preview_uv_normalized"], dtype=np.float64)
    valid = np.asarray(arrays["gaze_frame_rgb_uv_valid"], dtype=bool)
    future_uv, future_valid = (uv[CONTEXT_FRAMES:], valid[CONTEXT_FRAMES:])
    future_psnr, future_n = _roi_psnr(*videos, future_uv, future_valid)
    observed = np.flatnonzero(valid[:CONTEXT_FRAMES])
    last_psnr, last_n = (None, 0)
    if observed.size:
        held = np.repeat(uv[observed[-1]][None], future_uv.shape[0], axis=0)
        last_psnr, last_n = _roi_psnr(
            *videos, held, np.ones(future_uv.shape[0], dtype=bool)
        )
    return {
        "future_gaze_roi_psnr_db": future_psnr,
        "future_gaze_roi_frames": future_n,
        "last_gaze_roi_psnr_db": last_psnr,
        "last_gaze_roi_frames": last_n,
    }


def _sample_files(
    sample_dir: Path, output_index: int, k: int, condition: str = ""
) -> tuple[Path, Path]:
    stem = (
        f"{output_index:05d}_{condition}_k{k}"
        if condition
        else f"{output_index:05d}_k{k}"
    )
    return (sample_dir / f"{stem}.npz", sample_dir / f"{stem}.json")


def _save_future_video(path: Path, frames: np.ndarray, size: int) -> None:
    """[T, H, W, 3] uint8 -> [T, size, size, 3] uint8 (antialiased bilinear)."""
    x = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).float()
    x = torch.nn.functional.interpolate(
        x, size=(size, size), mode="bilinear", antialias=True, align_corners=False
    )
    small = x.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()
    np.savez_compressed(path, video=small)


def _video_file(sample_dir: Path, output_index: int, kind: str, condition: str) -> Path:
    """Decoded uint8 video (45 frames: context + future) for `target` or `k<k>`."""
    middle = f"_{condition}" if condition else ""
    return sample_dir / f"{output_index:05d}{middle}_{kind}_video.npz"


_GAZE_OVERRIDE: dict[str, dict[str, Any] | None] = {"active": None}


def _apply_gaze_override(arrays: dict[str, np.ndarray], cond: dict[str, Any]) -> None:
    """Replace every context gaze input: numeric channels, validity, crop centres.

    Optional keys: ``uv_valid`` (crop validity, default ``valid``) and ``token_uv`` /
    ``token_valid`` (the gaze-token metadata, from another
    gaze than the crops).
    """
    columns = [str(c) for c in arrays["gaze_numeric_columns"].tolist()]
    values = np.array(arrays["gaze_frame_numeric_values"], dtype=np.float32)
    for name in ("left_yaw_rads_cpf", "right_yaw_rads_cpf"):
        values[:CONTEXT_FRAMES, columns.index(name)] = cond["yaw"]
    values[:CONTEXT_FRAMES, columns.index("pitch_rads_cpf")] = cond["pitch"]
    values[:CONTEXT_FRAMES, columns.index("depth_m")] = cond["depth"]
    valid = np.asarray(cond["valid"], dtype=np.bool_)
    frame_valid = np.array(arrays["gaze_frame_valid_50ms"], dtype=np.bool_)
    frame_valid[:CONTEXT_FRAMES] = valid
    arrays["gaze_frame_numeric_values"] = values
    arrays["gaze_frame_valid_50ms"] = frame_valid
    arrays["gaze_rgb_uv_normalized"] = np.asarray(cond["uv"], dtype=np.float32)
    arrays["gaze_rgb_valid"] = np.asarray(cond.get("uv_valid", valid), dtype=np.bool_)
    if "token_uv" in cond:
        arrays["gaze_token_uv_override"] = np.asarray(
            cond["token_uv"], dtype=np.float32
        )
        arrays["gaze_token_valid_override"] = np.asarray(
            cond["token_valid"], dtype=np.bool_
        )


def _install_gaze_override() -> None:
    read = base._read_npz_member

    def read_with_override(
        dataset: Any, shard: str, sample_id: str
    ) -> dict[str, np.ndarray]:
        arrays = read(dataset, shard, sample_id)
        cond = _GAZE_OVERRIDE["active"]
        if cond is not None:
            _apply_gaze_override(arrays, cond)
        return arrays

    base._read_npz_member = read_with_override


@torch.inference_mode()
def _evaluate(
    args: argparse.Namespace,
    pipe: OmniInference,
    dataset: Any,
    rows: list[tuple[int, str, str]],
    sample_dir: Path,
    counterfactual: dict[str, dict[str, Any]],
    conditions: list[str],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    new = 0
    for output_index, sample_id, shard, condition in (
        (*row, condition) for row in rows for condition in conditions
    ):
        pending = []
        for k in sample_indices(args):
            npz_path, json_path = _sample_files(sample_dir, output_index, k, condition)
            if npz_path.is_file() and json_path.is_file():
                records.append(json.loads(json_path.read_text()))
            else:
                pending.append(k)
        _GAZE_OVERRIDE["active"] = (
            counterfactual[sample_id][condition] if condition else None
        )
        target_video = None
        save_video = sample_id in args.video_sample_set
        for k in pending:
            sample, target_latent, arrays = sample_io._load_sample(
                dataset, output_index, sample_id, shard, tokenize=True
            )
            seed = args.seed + output_index + k * _SEED_STRIDE
            generated = pipe.model.generate_samples_from_batch(
                _build_data_batch_from_sample(sample),
                guidance=args.guidance,
                seed=[seed],
                num_steps=args.num_steps,
                shift=args.shift,
            )
            generated_latent = single_generated_video_latent(
                generated["vision"][0], target_latent
            )
            if target_video is None:
                target_full = base._decode(pipe.model, target_latent)
                target_video = target_full[CONTEXT_FRAMES:]
                if args.save_future_video_res > 0:
                    _save_future_video(
                        _video_file(
                            sample_dir,
                            output_index,
                            f"target_future{args.save_future_video_res}",
                            condition,
                        ),
                        target_video,
                        args.save_future_video_res,
                    )
                if save_video:
                    np.savez_compressed(
                        _video_file(sample_dir, output_index, "target", condition),
                        video=target_full,
                    )
            generated_full = base._decode(pipe.model, generated_latent)
            generated_video = generated_full[CONTEXT_FRAMES:]
            if args.save_future_video_res > 0:
                _save_future_video(
                    _video_file(
                        sample_dir,
                        output_index,
                        f"k{k}_future{args.save_future_video_res}",
                        condition,
                    ),
                    generated_video,
                    args.save_future_video_res,
                )
            if save_video:
                np.savez_compressed(
                    _video_file(sample_dir, output_index, f"k{k}", condition),
                    video=generated_full,
                )
            del generated_full
            actions = (
                sample_io._future_rows(sample["action"]),
                sample_io._future_rows(generated["action"][0]),
            )
            gaze_valid = (
                sample["gaze_target_valid"][CONTEXT_ACTIONS:ACTION_ROWS]
                .numpy()
                .astype(bool)
            )
            record: dict[str, Any] = {
                **sample_io._action_metrics(
                    *actions, gaze_valid, sample_io._last_observed_gaze(arrays)
                ),
                **sample_io._video_metrics(target_video, generated_video),
                **_gaze_roi_metrics(arrays, (target_video, generated_video)),
                "output_index": output_index,
                "sample_id": sample_id,
                "k": k,
                "condition": condition,
                "sampling_seed": seed,
            }
            npz_path, json_path = _sample_files(sample_dir, output_index, k, condition)
            np.savez_compressed(
                npz_path,
                target=denormalize_actions(actions[0]),
                generated=denormalize_actions(actions[1]),
                gaze_valid=gaze_valid,
            )
            json_path.write_text(json.dumps(record, sort_keys=True) + "\n")
            records.append(record)
            new += 1
            logger.info(json.dumps({"event": "intent_sample_complete", **record}))
            del sample, target_latent, generated, generated_video
            gc.collect()
            torch.cuda.empty_cache()
    return records


def run() -> None:
    args = _parse_args()
    shard_index = args.job_index * _LAUNCH_WORLD + _LAUNCH_RANK
    num_shards = args.num_jobs * _LAUNCH_WORLD
    tag = f"shard{shard_index:03d}of{num_shards:03d}"
    output_dir = Path(args.output_dir) / tag
    sample_dir = output_dir / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    counterfactual: dict[str, dict[str, Any]] = {}
    conditions = [""]
    if args.counterfactual:
        spec = json.loads(Path(args.counterfactual).read_text())
        counterfactual = {str(x["sample_id"]): x["conditions"] for x in spec}
        conditions = [c for c in args.conditions.split(",") if c]
        all_rows = [
            (int(x["output_index"]), str(x["sample_id"]), str(x["shard"])) for x in spec
        ]
        _install_gaze_override()
    else:
        selection = json.loads(Path(args.selection).read_text())
        all_rows = [
            (int(s.get("output_index", i)), str(s["sample_id"]), str(s["shard"]))
            for i, s in enumerate(selection)
        ]
    args.video_sample_set = {s for s in args.video_sample_ids.split(",") if s}
    if args.video_sample_set:
        all_rows = [row for row in all_rows if row[1] in args.video_sample_set]
        found = {row[1] for row in all_rows}
        if found != args.video_sample_set:
            raise ValueError(
                f"video sample ids absent from selection: {sorted(args.video_sample_set - found)}"
            )
    if args.clip_indexes:
        indexes = json.loads(Path(args.clip_indexes).read_text())
        keep = set(indexes[Path(args.selection).name])
        all_rows = [row for row in all_rows if row[0] in keep]
        if len(all_rows) != len(keep):
            raise ValueError(f"{args.clip_indexes}: indexes outside {args.selection}")
    rows = shard_rows(all_rows, shard_index, num_shards)
    if args.max_clips:
        rows = rows[: args.max_clips]
    checkpoint = _stage(args)
    setup = OmniSetupOverrides(
        checkpoint_path=checkpoint,
        output_dir=output_dir / "runtime",
        experiment=sample_io.EXPERIMENT,
        config_file="cosmos_framework/configs/base/config.py",
        guardrails=False,
        dp_shard_size=1,
        sampler="unipc",
        use_ema_weights=True,
    ).build_setup()
    config = setup.load_config()
    dataset = _make_dataset(
        args.dataset_root, config.model.config.vlm_config.tokenizer, args.split
    )
    rows = _resolve_sources(rows, dataset)
    init_output_dir(setup.output_dir)
    setup = disable_runtime_ema_for_frozen_config(setup)
    pipe = OmniInference.create(setup)
    pipe.model.eval()
    records = _evaluate(
        args, pipe, dataset, rows, sample_dir, counterfactual, conditions
    )
    summary = {
        "model": "gazewam",
        "checkpoint": args.checkpoint_path,
        "shard": tag,
        "clips": len(rows),
        "samples": len(records),
        "sample_indices": sample_indices(args),
        "conditions": conditions,
        "seed_rule": f"{args.seed} + output_index + k * {_SEED_STRIDE}",
        "video_sample_ids": sorted(args.video_sample_set),
        "clip_indexes": args.clip_indexes,
        "selection_clips": len(all_rows),
        "num_steps": args.num_steps,
        "guidance": args.guidance,
        "shift": args.shift,
    }
    (sample_dir / "_SUCCESS.json").write_text(json.dumps(summary, indent=2) + "\n")
    logger.info("evaluation shard complete: %s", json.dumps(summary))


if __name__ == "__main__":
    run()
