# Evaluation

GazeWAM is evaluated on the 79 test sequences (`docs/DATA.md`): which object the predicted hand reaches on look-then-touch positives, how often it reaches the looked-at object on look-only clips, how its decisions change under gaze interventions, and the quality of the generated motion and video. Every quantity is averaged over the samples of a clip (`$KS`, by default k = 0, 1, 2, 6, 7, as in the paper), then over clips; sequence-cluster bootstrap intervals use 2,000 resamples with seed 0.

## Sampling

Run `sample.py` (`README.md`) once per selection; keep `--output-dir` as `outputs/PART/arm_btok/step_000010000` so the scorers find the predictions.

| Part | `--selection` (in `data/selections/`) | `--dataset-root` | `--split` | extra arguments |
| --- | --- | --- | --- | --- |
| strictv | `nymeria_gaze_intent_selection_strictv_test_v1.json` | `assets/main` | `test.candidate` | |
| loc0405 | `nymeria_gaze_intent_selection_loc0405_test_v1.json` | `assets/loc0405` | `test.candidate` | |
| negext | `nymeria_gaze_intent_selection_strictv_negext_v1.json` | `assets/main` | `test.candidate` | |
| natural_test | `nymeria_gaze_intent_selection_natural_test_v1.json` | `assets/main` | `test` | |
| natural_loc0405 | `nymeria_gaze_intent_selection_natural_loc0405_v1.json` | `assets/loc0405` | `test` | |
| target vs distractor | strictv selection | `assets/main` | `test.candidate` | `--counterfactual data/cf_specs/nymeria_gaze_intent_cf_strictv_gTgD_v1.json --conditions gT,gD` |
| recorded vs other-clip gaze | strictv selection | `assets/main` | `test.candidate` | `--counterfactual data/cf_specs/nymeria_gaze_intent_cf_strictv_controls_ge1_v1.json --conditions gReal,gSwap` |
| crops vs tokens | strictv selection | `assets/main` | `test.candidate` | `--counterfactual data/cf_specs/nymeria_gaze_intent_cf_strictv_decouple_ge1_v2.json --conditions gCropOnly,gTokOnly,gCropCtr` |

In an intervention, the condition replaces the observed context gaze (yaw, pitch, depth, validity and the crop centres): `gT`/`gD` fixate the target or a distractor, `gReal` keeps the recorded gaze, `gSwap` takes the gaze of another clip, `gCropOnly`/`gTokOnly` swap only the crops or only the gaze tokens, and `gCropCtr` centres crops and tokens in the image. Seeds are identical across conditions.

## Scoring inputs

Object-decision scorers need, per group, a directory `$GAZE_EVAL_DIR` with the Stage A sidecars of the test sequences (`sidecar/SEQUENCE.tar`), the R5 object tables (`r5/SEQUENCE/{instances.json,scene_objects.parquet,3dbb.parquet}`), `strict_records.parquet` from `data/datasets/GROUP/index/` and the hand-eye calibration `data/handeye_GROUP.json` as `handeye.json`. From the rebuilt test set (`docs/DATA.md`):

```sh
for G in main loc0405; do
  D=assets/scoring/$G; mkdir -p $D/sidecar $D/r5
  cp data/datasets/$G/index/strict_records.parquet $D/
  cp data/handeye_$G.json $D/handeye.json
  for T in work/$G/stage_a/sidecar/test/*.tar; do
    S=$(basename $T .tar); cp $T $D/sidecar/; cp -r assets/r5/sequences/$S/objects $D/r5/$S
  done
done
```

Each part gets a settings file passed with `--settings` (template `configs/eval_paths.example.json`): `GAZE_EVAL_DIR` is `assets/scoring/main` for strictv and negext and `assets/scoring/loc0405` for loc0405, and `STRICTV_SELECTION` names the part's selection. `configs/motion_parts.example.json` is the template for the motion metrics.

The video features use three public weight files (README, step 2), checked against the SHA-256 in `ARTIFACTS.json`: I3D `i3d_torchscript.pt` (StyleGAN-V; on Hugging Face as `flateon/FVD-I3D-torchscript`), the pytorch-fid Inception `pt_inception-2015-12-05-6726825d.pth` and the torchvision AlexNet `alexnet-owt-7be5be79.pth`.

```sh
python score.py SCORER --settings configs/eval_paths.json -- ARGS
```

`score.py` checks `data/eval_516.csv` and every selection it is given against the frozen protocol, sets `KS` (default `0,1,2,6,7`, the sample indices passed to `sample.py`) and `STEP=000010000`, and runs `src/gazewam_eval/scorers/SCORER.py`.

## Scorers

| Scorer | Arguments | Reports |
| --- | --- | --- |
| `build_cache` | `OUT.json PREDICTION_ROOT STEP [ARM]` | per-clip candidate objects and the closest wrist–box distance of every sample (run once per part with that part's `GAZE_EVAL_DIR`/`STRICTV_SELECTION`) |
| `decision_metrics` | `CONFIG.json OUT.json` | R&C@25 (reach the target within 25 cm and choose it), wrist–target distance, endpoint head error, all-five / at-least-one R&C, future gaze error; positives in strata all / ≥1 / ≥3 closer objects; false reach on the look-only clips; recorded-future reference rows |
| `false_reach` | `OUT.json --cache strictv=CACHE --cache loc0405=CACHE --cache negext=CACHE` | false reach on the 516 look-only clips of `data/eval_516.csv`, pooled and per part, per sample index, mean ± SD over the indices |
| `at_least_k` | `CONFIG.json OUT.json` | R&C@25 met by all five / at least three / at least one sample |
| `thresholds` | `STRICTV_CACHE LOC0405_CACHE NEGEXT_CACHE R5_STRICTV R5_LOC0405 OUT.json` | R&C and false reach for τ = 10–30 cm, recorded-future reach, R&C by target size |
| `lookonly` | `STRICTV_CACHE LOC0405_CACHE NEGEXT_CACHE OUT.json` | on look-only clips: false reach, reach of another object, reach of the object the wearer acts on, no reach |
| `cf_target_distractor` | `SPEC CF_ROOT RECORDED_ROOT OUT.json` | choice and R&C of target and distractor under `gT`/`gD`, effects on positives and same-category distractors |
| `cf_controls` | `SPEC ROOT OUT.json` | R&C under recorded vs other-clip gaze |
| `cf_decouple` | `SPEC CONTROLS_ROOT DECOUPLE_ROOT OUT.json` | R&C with crops only, tokens only or image-centre gaze changed; crop and token effects |
| `cf_choice` | `SPEC CF_ROOT OUT.json` | where the choice goes under `gT`/`gD` (target, distractor, other objects, no reach) |
| `motion_metrics` | `ENCODER_DIR OUT.json [STEP]` | motion FID, KID, PCA Fréchet distance and energy score against the recorded futures (`$GAZEWAM_EVAL_CONFIG`) |
| `video_features` | `PART_DIR SELECTION CLIPS I3D INCEPTION ALEXNET OUT.npz [--chunk i/n] [--target-dir DIR]` | I3D and Inception features and LPIPS of the 256-pixel futures |
| `video_metrics` | `FEATURE_DIRS DATA_DIR OUT.json` | FVD, KVD, frame FID, LPIPS, PSNR, SSIM and PSNR around the future gaze point |
| `standard_metrics` | `STRICTV_ROOT STRICTV_SELECTION LOC0405_ROOT LOC0405_SELECTION OUT.json` | per-frame video and wrist/head/gaze errors on the positives |
| `ordinary_clips` | `OUT.json PART=DIR ... [--lpips LPIPS.json]` | the same errors on the ordinary clips |
| `export_train_motion`, `train_motion_encoder` | see module docstrings | rebuild the motion encoder from the training shards (the trained encoder is in `artifacts/weights/motion_encoder`) |

Example: decisions on the main test positives and look-only clips.

```sh
python score.py build_cache --settings configs/eval_paths.json -- outputs/cache_strictv.json outputs/strictv 000010000
python score.py decision_metrics --settings configs/eval_paths.json -- configs/decision_metrics.json outputs/decision_metrics.json
python score.py false_reach -- outputs/false_reach.json --cache strictv=outputs/cache_strictv.json --cache loc0405=outputs/cache_loc0405.json --cache negext=outputs/cache_negext.json
```

with `configs/decision_metrics.json` = `{"step": "000010000", "ks": [0, 1, 2, 6, 7], "parts": [{"name": "strictv", "cache": "outputs/cache_strictv.json", "prediction_root": "outputs/strictv"}, ...]}` (one entry per part).

The video metrics use the recorded future decoded by the Wan2.2 VAE and saved with the predictions (`IDX_target_future256_video.npz`). VAE decoding with cuDNN autotuning is not bit-reproducible, so recorded futures saved by different sampling runs can differ by a few grey levels; FVD, frame FID and LPIPS move accordingly within that decoding variation.

## Look-only cohort

The look-only cohort is the frozen `data/eval_516.csv`; do not resample it.
