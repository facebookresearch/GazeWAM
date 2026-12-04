# GazeWAM model card

## Model

GazeWAM is a world action model: from 0.75 s of egocentric video, head and wrist motion and the wearer's eye gaze, it generates the next 2 s of video and of head, wrist and gaze motion. It post-trains Cosmos3-Nano with gaze-centered crops in the frozen reasoner prompt and gaze tokens in the generator (`docs/MODELS.md`). It is a research model for studying gaze as a signal of intent, not a product or safety system.

## Training

- Data: 383 NymeriaPlus v1.0 training sequences; four pools mixed 7:2:2:5 per batch (random windows, two kinds of look-then-touch windows, look-only windows; `docs/DATA.md`).
- Recipe: `src/gazewam_model/recipes/gazewam.py`, `configs/gazewam.toml`; resolved configuration `configs/gazewam.reference.json`.
- Compute: 16 H100 GPUs, 10,000 steps, batch 1 per GPU with 64 accumulation steps (1,024 clips per step), peak learning rate 2.83e-5, seed 42.

## Inference

EMA weights, UniPC sampler with 35 steps, classifier-free guidance 2, shift 5. Sample k of the clip with original index i uses seed `1701 + i + k * 1,000,000`; five samples per clip (k = 0, 1, 2, 6, 7, as in the paper) by default.

## Evaluation

79 NymeriaPlus test sequences: 1,245 look-then-touch positives, 516 look-only clips and 2,048 ordinary clips, plus gaze interventions on the positives (`docs/EVALUATION.md`).

## Limitations

The model inherits the capture conditions of NymeriaPlus (indoor homes, Aria glasses, a fixed set of participants and object categories with annotated 3D boxes). Its decisions are scored against recorded futures with 3D boxes; it gives no guarantee on other devices or environments. Reruns in the paper's GPU configuration are not bit-identical (cuDNN autotuning, `torch.compile`, data loader order; see `README.md`).

## License and terms

See `NOTICE`. Cosmos3-Nano, Qwen3-VL and Wan2.2 assets are used under their own licenses; NymeriaPlus data under CC BY-NC 4.0.
