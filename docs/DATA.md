# Data

GazeWAM is trained and evaluated on 462 NymeriaPlus v1.0 sequences: 383 for training and 79 for testing (`data/sequences.json`). Every sample is a 45-frame window at 16 FPS (13 context frames, 32 future frames) with cached Wan2.2 latents, XSens body poses, eye gaze and the preview video frame indices.

## Training pools

Training batches mix four pools of the training split by rank ratio 7:2:2:5 (`src/gazewam_model/recipes/gazewam.py`):

| Pool | Dataset split | Content |
| --- | --- | --- |
| random | `train` | non-overlapping windows on a fixed grid (natural distribution) |
| v3 | `train.V3` | look-then-touch windows whose target is neither the object nearest to the hand nor the one the head points at |
| v4_not_v3 | `train.V4_not_V3` | the other look-then-touch windows (no seat reached while walking) |
| hard_negative | `train.RN_only` | look-only windows: the wearer fixates an object within reach and does not touch it for 2 s |

The window flags and pools are defined in `src/gazewam_data/pipeline/make_gaze_intent_windows.py`.

## Evaluation sets

| Set | Clips | Files |
| --- | --- | --- |
| Positives (look-then-touch) | 1,245: 1,040 main test + 205 Loc_04/05 | `data/selections/nymeria_gaze_intent_selection_strictv_test_v1.json`, `..._loc0405_test_v1.json` (pools `V3`, `V4_not_V3`) |
| Look-only | 516: 105 main test + 162 Loc_04/05 + 249 extended | `data/eval_516.csv`, `data/eval_516_selection.json` (and pool `RN_only` of the selections, `..._strictv_negext_v1.json`) |
| Ordinary clips | 2,048: 1,550 main test + 498 Loc_04/05 | `..._natural_test_v1.json`, `..._natural_loc0405_v1.json` |
| Gaze interventions | 417 / 617 / 617 | `data/cf_specs/` (target vs distractor, recorded vs other-clip gaze, crops vs tokens) |

Every selection row keeps its original `output_index`; sampling seeds are derived from it, so never renumber or trim a selection. `src/gazewam_release/protocol.py` checks the look-only identities (part, output index, sample, sequence, looked-at object) against `data/eval_516_selection.json` and every selection and intervention spec against `data/eval_516.csv`. The CSV holds the identity of each look-only clip and its recorded-future wrist–object distance and reach flag (SHA-256 `70cb87c17ecc25bc48bf2548ed6c5c852135129ef79a3906307b2147d54ba347`).

`data/handeye_main.json` and `data/handeye_loc0405.json` hold the per-sequence hand-eye calibration that maps predicted head poses into the world frame for scoring. `data/test_windows.json` is the exact union of all evaluation windows; it restricts which test windows are built.

## Frozen payload

`artifacts/gazewam_frozen_data_v1.zip` (restore with `python extract_dataset.py --archive PATH`) holds the label records and the dataset contracts; `DATA_PAYLOAD.json` pins the archive and the SHA-256 of each of its 934 files:

- `data/labels/{main,loc0405}/out_ctx/` and `out_ctx3/`: strict and refined look-then-touch label records per sequence (`src/gazewam_data/labels`);
- `data/datasets/{main,loc0405}/`: `metadata_template.json`, `shards.json` (source SHA-256 of every shard and the retained test members) and the window/record indexes (`index/*.parquet`).

## Preparing the dataset from frozen shards

`prepare_dataset.py --group main --source-root SOURCE --output-root assets/main` (and `--group loc0405`) checks every source shard against `shards.json`, copies the training shards unchanged and repacks the test shards with only the published members (NPZ members stay byte-identical). `--split test` prepares only the evaluation shards (about 5% of the bytes). The frozen shards themselves are not distributed; without them, rebuild the dataset from NymeriaPlus as described next.

## Rebuilding from the official NymeriaPlus release

1. `download_nymeria.py --official-manifest nymeria_plus_download_urls.json --output assets/raw` downloads the required artifacts of the 462 sequences with your own NymeriaPlus download file (README, step 2; official size and SHA-1 are checked; the 462 preview videos must match `data/preview_manifest.json`; audio is not downloaded).
2. `stage_raw.py --raw-root assets/raw --output-root work/raw --layout configs/raw_layout.example.json` extracts the declared members of the NymeriaPlus v1.0 archives into `work/raw/SEQUENCE/`, rejecting path escapes and conflicting files.
3. `preprocess.py r5 --r5-root assets/r5 --raw-root assets/raw --work-root work/raw` builds the R5 sequence tables and timing.
4. `preprocess.py labels --r5-root assets/r5 --raw-root assets/raw --work-root work/labels` rebuilds the training labels into `work/labels/out_ctx` (strict) and `out_ctx3` (refined). Test labels are taken from the frozen payload.
5. `preprocess.py windows ... --strict-dir ... --refined-dir ... --rgb-dir ... --sequences data/sequences_GROUP.json --output-dir work/windows` builds window lists, flags and cells; test windows are restricted to `data/test_windows.json`.
6. `preprocess.py stage-a ... --windows-root work/windows --sequences data/sequences_GROUP.json --output-root work/stage_a` builds every field except the video latents.
7. `torchrun ... preprocess.py latents ... --stage-a-root work/stage_a --sequences data/sequences_GROUP.json --wan-vae-path assets/Wan2.2_VAE.pth --output-root $PWD/assets/GROUP` encodes the Wan2.2 latents and writes the shards.
8. `preprocess.py finalize ... --output-root $PWD/assets/GROUP --stage-a-root work/stage_a --windows-root work/windows --wan-vae-path assets/Wan2.2_VAE.pth --sequences data/sequences_GROUP.json` writes the pool metadata and indexes.

Steps 1–4 process all 462 sequences of `data/sequences.json`; `--sequences FILE` restricts them to a list in the same format. In steps 5–8, `...` stands for the `--r5-root`, `--raw-root` and `--work-root` arguments of step 4. Run them once per group, with a separate output root for each: `data/sequences_main.json` (441 sequences: all training and the main test sequences) and `data/sequences_loc0405.json` (21 test sequences). `--strict-dir` and `--refined-dir` must hold one file per listed sequence: the rebuilt training labels plus the frozen test labels in `data/labels/GROUP/out_ctx` and `out_ctx3` (the frozen directories also hold the training labels, for comparison with the rebuilt ones). `--rgb-dir` holds `SEQUENCE.parquet` copies of `assets/r5/sequences/SEQUENCE/rgb_frames.parquet`. Give `--output-root` as an absolute path: shards are recorded under the given path, and training joins relative paths to the dataset root again.

The Loc_04/05 sequences were recorded at about 15 FPS with 30 Hz gaze. Build them with `--low-fps-repeat-frames --decimate-30hz-gaze` (Stage A), `--allow-repeat-frames --stage-a-revision gaze_intent_stage_a_v1_20261003+lowfps_repeat_34ms+gaze_30hz_keep_every_3rd --cache-protocol nymeria_cosmos3_wan22_r5_21_480p16_gaze_intent_loc0405_v1` (latents) and `--low-fps-repeat-frames --decimate-30hz-gaze --cache-protocol nymeria_cosmos3_wan22_r5_21_480p16_gaze_intent_loc0405_v1` (finalize), as recorded in `data/datasets/loc0405/metadata_template.json`.

R5 tables built locally record local source paths, so their provenance fingerprints differ from those embedded in the frozen shards; compare numerical arrays, pool membership and order against the frozen dataset before training on a rebuilt copy. The evaluation selections name the frozen test shards; a rebuild packs the published test windows into differently numbered shards, and `sample.py` finds each selected sample by its id among the shards of the requested split.

### Rebuilding the test set

The evaluation needs only the 79 test sequences (`data/sequences_test.json`, downloaded in step 1 with `--sequences data/sequences_test.json`). Their labels come from the frozen payload, so step 4 is skipped. Run from the repository root:

```sh
python stage_raw.py --raw-root assets/raw --output-root work/raw --layout configs/raw_layout.example.json \
  --sequences data/sequences_test.json
python preprocess.py r5 --r5-root assets/r5 --raw-root assets/raw --work-root work/raw \
  --sequences data/sequences_test.json

G=main; SEQ=data/sequences_main_test.json; W=work/$G
C="--r5-root assets/r5 --raw-root assets/raw --work-root $W"
mkdir -p $W/rgb
for S in $(python -c "import json, sys; print(*[r['sequence_id'] for r in json.load(open(sys.argv[1]))])" $SEQ); do
  cp assets/r5/sequences/$S/rgb_frames.parquet $W/rgb/$S.parquet
done
python preprocess.py windows $C --strict-dir data/labels/$G/out_ctx --refined-dir data/labels/$G/out_ctx3 \
  --rgb-dir $W/rgb --sequences $SEQ --output-dir $W/windows
python preprocess.py stage-a $C --windows-root $W/windows --sequences $SEQ --output-root $W/stage_a
torchrun --nproc_per_node=8 preprocess.py latents $C --stage-a-root $W/stage_a --sequences $SEQ \
  --wan-vae-path assets/Wan2.2_VAE.pth --output-root $PWD/assets/$G
python preprocess.py finalize $C --output-root $PWD/assets/$G --stage-a-root $W/stage_a \
  --windows-root $W/windows --wan-vae-path assets/Wan2.2_VAE.pth --sequences $SEQ
```

Then run the block from `G=` on again with `G=loc0405; SEQ=data/sequences_loc0405.json`, adding the Loc_04/05 flags above to the `stage-a`, `latents` and `finalize` commands. Set `--nproc_per_node` to the number of GPUs (plain `python` works on one GPU). The result is `assets/main` and `assets/loc0405`, the `--dataset-root` of `sample.py`; `work/GROUP/stage_a` also holds the sidecars the scorers read (`docs/EVALUATION.md`).

## License

NymeriaPlus non-audio content is licensed under CC BY-NC 4.0 (`licenses/NymeriaPlus_LICENSE.txt`); audio has separate terms and is not used. Derived data requires attribution and a notice of modification.
