# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Finalize the gaze-intent Nymeria view: metadata, window/record index, success marker.

Joins the Stage B sequence states (shards and their sample ids) with the window lists
(flags, label records) and writes:
  dataset_metadata.json   loader contract; ``sequences[].records`` = random-pool shards
                          (the existing loaders read the natural distribution), plus
                          ``cells[split][cell] = {flags, samples, records}``
  index/windows.parquet   one row per built window: flags, cell, pools, shard paths
  index/strict_records.parquet / index/refined_records.parquet   every label record
  _SUCCESS.json
and prints the flag counts recomputed from the index next to the label counts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from gazewam_data.contracts import r5_manifest_sha256
from gazewam_data.local_io import transfer

FLAGS = ("V2", "V3", "V4", "V34", "V5", "R5", "RP", "RC", "R3", "RN")
CACHE_PROTOCOL = "nymeria_cosmos3_wan22_r5_441_480p16_gaze_intent_v1"
PIPELINE_REVISION = "gaze_intent_latent_v1_20261003"
REPEAT_FRAMES_REVISION_SUFFIX = "+repeat_frames"
RGB_FRAME_RULE = "nearest preview-MP4 frame by per-frame DEVICE_TIME (ties to the earlier frame), |error| <= 20 ms"
LOW_FPS_RGB_FRAME_RULE = f"{RGB_FRAME_RULE}; sequences with median RGB interval > 50 ms: |error| <= 34 ms and a frame may repeat on consecutive ticks (samples carry source_frame_repeats_allowed)"
GAZE_DECIMATION_NOTE = (
    "30 Hz personalized gaze keeps every 3rd CSV row (10 Hz) before alignment"
)
FLAG_DEFINITIONS = {
    "V2": "strict record: reach-contact (wristband <= 0.10 m, new object) 0.5-2 s after the boundary",
    "V3": "V2 and the target is neither the nearest nor the head-pointed candidate",
    "V4": "V2 and not a seat (Chair/Couch/Bed/Toilet) reached while walking",
    "V34": "one strict record that is both V3 and V4",
    "V5": "strict record whose box stays within 1.0 m of a hand in the context (pool rule, no outcome)",
    "R5": "refined: hands >= 0.30 m (context) / >= 0.25 m (2 s) from the region, >= 0.30 m from the 3D gaze point, region <= 1.0 m from a hand (pool rule)",
    "RP": "refined hands-free/no-manipulation context and wrist within 0.20 m of the region 0.5-2 s later",
    "RC": "RP and not a seat target while walking",
    "R3": "RC and the same (window, box) strict record is neither nearest nor head-pointed",
    "RN": "R5, no contact, wrist stays > 0.30 m from the region for the 2 s future",
}
POOLS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "candidate": ((), ()),
    **{f: ((f,), ()) for f in FLAGS},
    "RC_not_R3": (("RC",), ("R3",)),
    "RN_only": (("RN",), ("RP", "V2")),
    "V4_not_V3": (("V4",), ("V3",)),
    "V3_not_V4": (("V3",), ("V4",)),
}


def _local_transfer(args: list[str], attempts: int = 5) -> None:
    transfer(args)


def _get(remote: str, local: Path) -> Path:
    local.parent.mkdir(parents=True, exist_ok=True)
    if not (local.is_file() and local.stat().st_size > 0):
        _local_transfer(["get", "--overwrite", remote, str(local)])
    return local


def _put(local: Path, remote: str) -> None:
    _local_transfer(["put", "--overwrite", str(local), remote])


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 25):
            digest.update(block)
    return digest.hexdigest()


def _load(args: argparse.Namespace, sequences: list[dict]) -> tuple[list, list]:
    work = Path(args.work_root)

    def one(seq: dict) -> tuple[dict, dict]:
        sid = seq["sequence_id"]
        state = json.loads(
            _get(
                f"{args.output_root}/_sequence_state/{sid}.json",
                work / "states" / f"{sid}.json",
            ).read_text()
        )
        windows = json.loads(
            _get(
                f"{args.windows_root}/{sid}.json", work / "windows" / f"{sid}.json"
            ).read_text()
        )
        return (state, windows)

    with ThreadPoolExecutor(8) as pool:
        loaded = list(pool.map(one, sequences))
    return ([s for s, _ in loaded], [w for _, w in loaded])


def _pipeline_revision(args: argparse.Namespace) -> str:
    return PIPELINE_REVISION + (
        REPEAT_FRAMES_REVISION_SUFFIX if args.low_fps_repeat_frames else ""
    )


def _alignment_policy(args: argparse.Namespace) -> dict:
    policy = {
        "grid": "tick k = first R5 RGB device time + k * 62.5 ms; window b covers ticks b-12..b+32",
        "rgb_frame_rule": LOW_FPS_RGB_FRAME_RULE
        if args.low_fps_repeat_frames
        else RGB_FRAME_RULE,
        "body_max_age_ms": 8,
        "head_max_age_ms": 3,
        "gaze_input_only": True,
        "gaze_valid_masks_ms": [20, 50],
        "future_gaze_target": False,
    }
    if args.decimate_30hz_gaze:
        policy["gaze_source_decimation"] = GAZE_DECIMATION_NOTE
    return policy


def _index_rows(
    states: list[dict], window_lists: list[dict], pipeline_revision: str
) -> tuple[list, list, list]:
    rows, strict_rows, refined_rows = ([], [], [])
    for state, wl in zip(states, window_lists, strict=True):
        sid = state["sequence_id"]
        if state["pipeline_revision"] != pipeline_revision or wl["sequence_id"] != sid:
            raise ValueError(f"{sid}: state/window list mismatch")
        shard_of: dict[tuple[str, str], str] = {}
        pools_of: dict[str, set[str]] = {}
        cell_of: dict[str, str] = {}
        for record in state["records"]:
            for sample_id in record["sample_ids"]:
                key = (sample_id, record["pool"])
                if key in shard_of:
                    raise ValueError(
                        f"{sid}: {sample_id} written twice to {record['pool']}"
                    )
                shard_of[key] = record["path"]
                pools_of.setdefault(sample_id, set()).add(record["pool"])
                if record["pool"] == "candidate":
                    cell_of[sample_id] = record["cell"]
        indexed = 0
        for w in wl["windows"]:
            sample_id = f"{sid}_g{w['b']:06d}"
            if sample_id not in pools_of:
                continue
            indexed += 1
            if (
                pools_of[sample_id] != set(w["pools"])
                or cell_of.get(sample_id, "random") != w["cell"]
            ):
                raise ValueError(f"{sid}: {sample_id} shards disagree with its labels")
            rows.append(
                {
                    "sequence_id": sid,
                    "split": state["split"],
                    "orig_split": state["orig_split"],
                    "sample_id": sample_id,
                    "boundary_tick": w["b"],
                    "in_random": "random" in w["pools"],
                    "in_candidate": "candidate" in w["pools"],
                    "cell": w["cell"],
                    **{f: bool(w["flags"][f]) for f in FLAGS},
                    "random_shard": shard_of.get((sample_id, "random"), ""),
                    "cell_shard": shard_of.get((sample_id, "candidate"), ""),
                    "n_strict_records": len(w["records"]["strict"]),
                    "n_refined_records": len(w["records"]["refined"]),
                }
            )
            base = {"sequence_id": sid, "split": state["split"], "sample_id": sample_id}
            strict_rows += [{**base, **r} for r in w["records"]["strict"]]
            refined_rows += [{**base, **r} for r in w["records"]["refined"]]
        if indexed != len(pools_of) or indexed != state["windows"]:
            raise ValueError(
                f"{sid}: {indexed} indexed windows vs {state['windows']} encoded"
            )
    return (rows, strict_rows, refined_rows)


def _in_pool(flags: dict[str, bool], pool: str) -> bool:
    required, excluded = POOLS[pool]
    return all((flags[f] for f in required)) and (not any((flags[f] for f in excluded)))


def _metadata(args: argparse.Namespace, states: list[dict], rows: list[dict]) -> dict:
    cells: dict[str, dict[str, dict]] = {}
    flags_of = {r["cell"]: {f: r[f] for f in FLAGS} for r in rows if r["in_candidate"]}
    sequences = []
    pool_entries = []
    for state in states:
        random_records = []
        pool_records: dict[str, list[dict]] = {p: [] for p in POOLS}
        for record in state["records"]:
            entry = {k: record[k] for k in ("path", "samples", "sha256")}
            if record["pool"] == "random":
                random_records.append(entry)
                continue
            cell = cells.setdefault(state["split"], {}).setdefault(
                record["cell"],
                {"flags": flags_of[record["cell"]], "samples": 0, "records": []},
            )
            cell["samples"] += record["samples"]
            cell["records"].append({**entry, "sequence_id": state["sequence_id"]})
            for pool in POOLS:
                if _in_pool(flags_of[record["cell"]], pool):
                    pool_records[pool].append(entry)
        for pool, records in pool_records.items():
            if records:
                pool_entries.append(
                    {
                        "sequence_id": state["sequence_id"],
                        "split": f"{state['split']}.{pool}",
                        "pool": pool,
                        "samples": sum((r["samples"] for r in records)),
                        "records": records,
                    }
                )
        sequences.append(
            {
                "sequence_id": state["sequence_id"],
                "split": state["split"],
                "orig_split": state["orig_split"],
                "samples": sum((r["samples"] for r in random_records)),
                "records": random_records,
                "candidate_samples": sum(
                    (r["samples"] for r in state["records"] if r["pool"] == "candidate")
                ),
                "source_r5_sequence_success_sha256": state[
                    "source_r5_sequence_success_sha256"
                ],
                "source_video_sha1": state["source_video_sha1"],
                "stage_a_sidecar_sha256": state["stage_a_sidecar_sha256"],
            }
        )
    vae = {s["wan22_vae_sha256"] for s in states}
    if len(vae) != 1:
        raise ValueError("sequences were encoded with different VAE weights")
    return {
        "cache_protocol": args.cache_protocol,
        "pipeline_revision": _pipeline_revision(args),
        "dataset_protocol": "nymeria_cosmos3_gaze_intent_r1",
        "source_r5_root": "assets/nymeria_plus_r5_multimodal_v1",
        "source_r5_manifest_sha256": r5_manifest_sha256(),
        "stage_a_root": args.stage_a_root,
        "windows_root": args.windows_root,
        "wan22_vae_path": args.wan_vae_path,
        "wan22_vae_sha256": vae.pop(),
        "video": {
            "fps": 16,
            "context_frames": 13,
            "future_frames": 32,
            "resolution": [480, 480],
            "latent_shape": [48, 12, 30, 30],
            "spatial_compression": 16,
            "temporal_compression": 4,
            "random_pixel_augmentation": False,
        },
        "alignment_policy": _alignment_policy(args),
        "pools": {
            "random": "split 'train'/'test': boundary ticks 48 + 45k (non-overlapping natural distribution)",
            "candidate": "every window with a strict or refined label record (stride 5), stored by cell",
            "named_pools": "split '<split>.<pool>': union of the cells whose flags satisfy pool_definitions",
        },
        "pool_definitions": {
            p: {"require": list(r), "exclude": list(e)} for p, (r, e) in POOLS.items()
        },
        "flags": FLAG_DEFINITIONS,
        "flag_order": list(FLAGS),
        "sequence_count": len(states),
        "sample_count": sum((s["samples"] for s in sequences)),
        "candidate_sample_count": sum((s["candidate_samples"] for s in sequences)),
        "unique_window_count": len(rows),
        "pool_sample_counts": {
            split: sum((e["samples"] for e in pool_entries if e["split"] == split))
            for split in sorted({e["split"] for e in pool_entries})
        },
        "sequences": sequences + pool_entries,
        "cells": cells,
        "index": {
            "windows": "index/windows.parquet",
            "strict_records": "index/strict_records.parquet",
            "refined_records": "index/refined_records.parquet",
        },
    }


def _write_parquet(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path, compression="zstd")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--stage-a-root", required=True)
    parser.add_argument("--windows-root", required=True)
    parser.add_argument("--sequences", required=True)
    parser.add_argument("--wan-vae-path", required=True)
    parser.add_argument("--work-root", default="/tmp/gaze_intent_finalize")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--cache-protocol", default=CACHE_PROTOCOL)
    parser.add_argument(
        "--low-fps-repeat-frames",
        action="store_true",
        help="Stage B ran with --allow-repeat-frames (revision suffix, frame rule)",
    )
    parser.add_argument(
        "--decimate-30hz-gaze",
        action="store_true",
        help="Stage A ran with --decimate-30hz-gaze (alignment policy note)",
    )
    args = parser.parse_args()
    for name in ("output_root", "stage_a_root", "windows_root"):
        setattr(args, name, getattr(args, name).rstrip("/"))
    sequences = json.loads(Path(args.sequences).read_text())
    states, window_lists = _load(args, sequences)
    basenames = Counter(
        (Path(r["path"]).name for state in states for r in state["records"])
    )
    clashes = [name for name, n in basenames.items() if n > 1]
    if clashes:
        raise ValueError(f"{len(clashes)} shard basenames repeat, e.g. {clashes[:3]}")
    rows, strict_rows, refined_rows = _index_rows(
        states, window_lists, _pipeline_revision(args)
    )
    work = Path(args.work_root)
    files = {
        "index/windows.parquet": rows,
        "index/strict_records.parquet": strict_rows,
        "index/refined_records.parquet": refined_rows,
    }
    for relative, data in files.items():
        _write_parquet(data, work / "final" / relative)
    metadata = _metadata(args, states, rows)
    metadata["index_sha256"] = {r: _sha256(work / "final" / r) for r in files}
    metadata_path = work / "final" / "dataset_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=1, sort_keys=True) + "\n")
    counts: Counter[str] = Counter()
    labels: Counter[str] = Counter()
    for wl in window_lists:
        for w in wl["windows"]:
            for f in FLAGS:
                labels[f"{wl['split']}|{f}"] += int(w["flags"][f])
    for r in rows:
        for f in FLAGS:
            counts[f"{r['split']}|{f}"] += int(r[f])
        counts[f"{r['split']}|random"] += int(r["in_random"])
        counts[f"{r['split']}|candidate"] += int(r["in_candidate"])
        counts[f"{r['split']}|windows"] += 1
    for key in sorted(set(counts) | set(labels)):
        print(f"{key:<20} built {counts[key]:>8}  labelled {labels.get(key, '-')}")
    success = {
        "status": "complete",
        "cache_protocol": args.cache_protocol,
        "pipeline_revision": _pipeline_revision(args),
        "sequence_count": metadata["sequence_count"],
        "sample_count": metadata["sample_count"],
        "candidate_sample_count": metadata["candidate_sample_count"],
        "unique_window_count": metadata["unique_window_count"],
        "dataset_metadata_sha256": _sha256(metadata_path),
        "built_flag_counts": dict(sorted(counts.items())),
    }
    success_path = work / "final" / "_SUCCESS.json"
    success_path.write_text(json.dumps(success, indent=1, sort_keys=True) + "\n")
    if args.dry_run:
        return
    _local_transfer(["mkdirs", f"{args.output_root}/index"])
    for relative in files:
        _put(work / "final" / relative, f"{args.output_root}/{relative}")
    _put(metadata_path, f"{args.output_root}/dataset_metadata.json")
    _put(success_path, f"{args.output_root}/_SUCCESS.json")


if __name__ == "__main__":
    main()
