# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Window lists, intent flags and training cells for the gaze-intent Nymeria dataset.

Inputs are the per-sequence label records on the global 16 FPS grid (boundary ticks
48 + 5k) written by ``labels/strict_labels.py`` (strict, per looked-at box) and
``labels/refined_labels.py`` (refined, per looked-at target region). Window-level
flags are "any record of the window satisfies the rule":

  V2   strict record with a reach-contact 0.5-2 s after the boundary
  V3   V2 record whose target is neither the nearest nor the head-pointed candidate
  V4   V2 record that is not a seat (Chair/Couch/Bed/Toilet) reached while walking
  V34  one record that is both V3 and V4
  V5   strict record whose box stays within 1.0 m of a hand in the context (pool rule)
  R5   refined: hands >= 0.30 m (context) / >= 0.25 m (2 s), not near the 3D gaze
       point, region <= 1.0 m from the hand (pool rule)
  RP   R5 rule without the 1.0 m cap and wrist within 0.20 m of the region 0.5-2 s later
  RC   RP and not a seat target while walking
  R3   RC and the same (window, box) strict record is neither nearest nor head-pointed
  RN   R5, no contact, wrist stays > 0.30 m from the region for the 2 s future

Pools: ``random`` = boundary ticks 48 + 45k (non-overlapping natural distribution, on the
label grid); ``candidate`` = every window with a strict or refined record. Cell = the
window's full flag vector, so any boolean combination of flags is an exact union of cells.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

SEAT = {"Chair", "Couch", "Bed", "Toilet"}
TICK_NS = 62500000
LABEL_START, LABEL_STRIDE = (48, 5)
RANDOM_START, RANDOM_STRIDE = (48, 45)
FLAGS = ("V2", "V3", "V4", "V34", "V5", "R5", "RP", "RC", "R3", "RN")


def strict_flags(rec: dict, cat: str) -> dict[str, bool]:
    pos = 8 <= rec["contact_after_ticks"] <= 32
    amb = rec["is_nearest"] == 0 and rec["is_headdir"] == 0
    seatwalk = cat in SEAT and rec["reach_walking"] == 1
    return {
        "V2": pos,
        "V3": pos and amb,
        "V4": pos and (not seatwalk),
        "V34": pos and amb and (not seatwalk),
        "V5": rec["d_hand_ctx_min"] <= 1.0,
    }


def refined_flags(rec: dict, cat: str, strict_rec: dict | None) -> dict[str, bool]:
    pre = rec["pre2s_min_dist_region"]
    hgp = rec["hand_to_gaze_point"]
    fut = rec["fut_min_dist_region"]
    free = (
        rec["ctx_min_dist_region"] >= 0.3
        and (pre is None or pre >= 0.25)
        and (hgp is None or hgp >= 0.3)
    )
    contact = 8 <= rec["contact20_ticks"] <= 32
    reachable = free and rec["d_hand_b"] <= 1.0
    clean = free and contact and (not (cat in SEAT and rec["walking"] == 1))
    amb = (
        strict_rec is not None
        and strict_rec["is_nearest"] == 0
        and (strict_rec["is_headdir"] == 0)
    )
    return {
        "R5": reachable,
        "RP": free and contact,
        "RC": clean,
        "R3": clean and amb,
        "RN": reachable and (not contact) and (fut is None or fut > 0.3),
    }


def cell_name(flags: dict[str, bool]) -> str:
    return "-".join((f for f in FLAGS if flags[f])) or "none"


def rgb_grid(rgb_frames: Path) -> tuple[int, int]:
    dev = np.sort(
        np.asarray(
            pq.read_table(rgb_frames, columns=["device_time_ns"])["device_time_ns"],
            dtype=np.int64,
        )
    )
    return (int(dev[0]), len(np.arange(dev[0], dev[-1], TICK_NS, dtype=np.int64)))


def _records(path: Path) -> tuple[dict[str, str], list[dict]]:
    data = json.loads(path.read_text())
    return (data["cats"], [dict(zip(data["fields"], x)) for x in data["records"]])


def build_sequence(
    seq: dict, strict_path: Path, refined_path: Path, rgb_frames: Path
) -> dict:
    strict_cats, strict = _records(strict_path)
    refined_cats, refined = _records(refined_path)
    origin, length = rgb_grid(rgb_frames)
    strict_by_key = {(r["b"], r["uid"]): r for r in strict}
    if len(strict_by_key) != len(strict):
        raise ValueError(f"{seq['sequence_id']}: duplicate strict (b, uid) records")
    windows: dict[int, dict] = {}

    def window(b: int) -> dict:
        if (b - LABEL_START) % LABEL_STRIDE or b - 12 < 0 or b + 32 >= length:
            raise ValueError(
                f"{seq['sequence_id']}: boundary {b} is off the label grid"
            )
        return windows.setdefault(
            b,
            {
                "pools": set(),
                "strict": [],
                "refined": [],
                "flags": dict.fromkeys(FLAGS, False),
            },
        )

    for rec in strict:
        cat = strict_cats.get(str(rec["uid"]), "?")
        f = strict_flags(rec, cat)
        w = window(rec["b"])
        w["pools"].add("candidate")
        w["strict"].append({**rec, "category": cat, **f})
        for k, v in f.items():
            w["flags"][k] |= v
    for rec in refined:
        cat = refined_cats.get(str(rec["uid"]), "?")
        f = refined_flags(rec, cat, strict_by_key.get((rec["b"], rec["uid"])))
        w = window(rec["b"])
        w["pools"].add("candidate")
        w["refined"].append({**rec, "category": cat, **f})
        for k, v in f.items():
            w["flags"][k] |= v
    for b in range(RANDOM_START, length - 33, RANDOM_STRIDE):
        window(b)["pools"].add("random")
    out = [
        {
            "b": b,
            "pools": sorted(w["pools"]),
            "cell": cell_name(w["flags"]) if "candidate" in w["pools"] else "random",
            "flags": w["flags"],
            "records": {"strict": w["strict"], "refined": w["refined"]},
            "split": seq["split"],
            "orig_split": seq["orig_split"],
        }
        for b, w in sorted(windows.items())
    ]
    if seq["split"] == "test":
        published = json.loads(
            (Path(__file__).resolve().parents[3] / "data/test_windows.json").read_text()
        )
        permitted = set(published.get(seq["sequence_id"], []))
        out = [w for w in out if w["b"] in permitted]
    return {
        "sequence_id": seq["sequence_id"],
        "split": seq["split"],
        "orig_split": seq["orig_split"],
        "grid_origin_ns": origin,
        "grid_length": length,
        "windows": out,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict-dir", required=True)
    parser.add_argument("--refined-dir", required=True)
    parser.add_argument(
        "--rgb-dir",
        required=True,
        help="directory with <sequence_id>.parquet copies of R5 rgb_frames.parquet",
    )
    parser.add_argument(
        "--sequences",
        required=True,
        help="JSON list of {sequence_id, split, orig_split}",
    )
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary: Counter[str] = Counter()
    for seq in json.loads(Path(args.sequences).read_text()):
        sid = seq["sequence_id"]
        result = build_sequence(
            seq,
            Path(args.strict_dir) / f"{sid}.json",
            Path(args.refined_dir) / f"{sid}.json",
            Path(args.rgb_dir) / f"{sid}.parquet",
        )
        (out / f"{sid}.json").write_text(json.dumps(result))
        sp = seq["split"]
        for w in result["windows"]:
            summary[f"{sp}|windows"] += 1
            for p in w["pools"]:
                summary[f"{sp}|pool:{p}"] += 1
            for k, v in w["flags"].items():
                summary[f"{sp}|flag:{k}"] += int(v and "candidate" in w["pools"])
            summary[f"{sp}|cell:{w['cell']}"] += 1
    (out / "_summary.json").write_text(
        json.dumps(dict(sorted(summary.items())), indent=1)
    )
    for key, value in sorted(summary.items()):
        print(f"{key:<48} {value}")


if __name__ == "__main__":
    main()
