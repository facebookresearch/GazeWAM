# GazeWAM dataset card

## Source

462 sequences of NymeriaPlus v1.0 (383 training, 79 test; `data/sequences.json`): Aria RGB preview video, eye gaze, XSens body motion and annotated 3D object boxes. Raw data is obtained from the official provider with each user's own accepted download manifest; audio is not used.

## Derived data

- **Windows:** 45 frames at 16 FPS (13 context, 32 future) with Wan2.2 latents, body poses, gaze aligned to the frames and the preview frame indices.
- **Labels:** strict and refined look-then-touch records per sequence (`data/labels`, frozen payload), from which window flags and training pools are derived.
- **Training pools:** random windows, look-then-touch windows (target neither nearest nor head-pointed; the others) and look-only windows.
- **Evaluation sets:** 1,245 positives, the 516 look-only clips of `data/eval_516.csv`, 2,048 ordinary clips and three gaze-intervention specifications (`docs/DATA.md`).

## Distribution

1. Code and the small protocol files in `data/` (selections, `eval_516`, hand-eye calibration, intervention specifications, test windows, preview manifest).
2. The frozen payload `gazewam_frozen_data_v1.zip` (934 files: labels, shard contracts, window and record indexes), pinned by `DATA_PAYLOAD.json` and restored with `extract_dataset.py`.
3. The derived training and test shards (video latents and windows), prepared with `prepare_dataset.py` against the SHA-256 contracts in `data/datasets/*/shards.json`.
4. The official raw NymeriaPlus files, for rebuilding the dataset (`docs/DATA.md`).

The look-only cohort is the frozen list in `data/eval_516.csv`; it is the evaluation definition and is not resampled.

## License

NymeriaPlus non-audio content: CC BY-NC 4.0 (`licenses/NymeriaPlus_LICENSE.txt`). Derived data requires attribution and a notice of modification.
