# GazeWAM: Intent-Aware Egocentric World Action Models

Dongze Wu<sup>1,2</sup>, Lingni Ma<sup>1</sup>, Yao Xie<sup>2</sup>, Ali Behrooz<sup>1</sup>, Conny Lu<sup>1</sup>

<sup>1</sup>Meta, <sup>2</sup>Georgia Institute of Technology

[![arXiv](https://img.shields.io/badge/arXiv-2612.06653-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.06653)
[![Project page](https://img.shields.io/badge/Project-Page-1f6feb)](https://gazewam.github.io/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-coming%20soon-ffd21e?logo=huggingface&logoColor=black)](https://huggingface.co/facebook/GazeWAM)
[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey)](LICENSE)

GazeWAM is a world action model that reads the wearer's eye gaze. From 0.75 s of egocentric video, head and wrist motion and gaze, it generates the next 2 s of video and of head, wrist and gaze motion. It post-trains Cosmos3-Nano: gaze-centered crops of the context frames enter the frozen reasoner together with an intent question, and one gaze token per context frame enters the generator (`docs/MODELS.md`).

This repository rebuilds the data from NymeriaPlus, samples the trained model, scores it as in the paper and trains it. Steps 1–5 reproduce the paper's evaluation.

## What you need

- Linux, Python 3.12 and an NVIDIA GPU with 80 GB of memory (A100 or H100) for sampling and for encoding the video latents. Training uses two nodes with 8 H100 GPUs each.
- Disk space for the NymeriaPlus files: about 2.3 TB for the 79 test sequences (enough for the evaluation) or 14 TB for all 462 sequences (needed for training), plus about 150 GB for the model files and the restored checkpoint.
- A NymeriaPlus download file and a Hugging Face account (step 2).

## 1. Install

```sh
git clone https://github.com/facebookresearch/GazeWAM.git && cd GazeWAM
python -m pip install -e '.[eval,preprocess]'
python -m pip install --no-deps pymomentum-cpu==0.1.115.post0 pymomentum-core==0.1.115.post0
python verify_release.py                  # checks the release files
python -m unittest discover -s tests      # 25 CPU tests
```

- `pymomentum-cpu` reads the NymeriaPlus body files; it pins an older PyTorch, hence `--no-deps`.
- Sampling needs FlashAttention 2 (2.7.0 to 2.8.3). With the PyPI PyTorch 2.15 it must be compiled from source; `docs/MODELS.md` has the commands. On H100 the framework uses FlashAttention 3 instead when it is installed as `flash_attn_3_nv`. Training needs FlashAttention 3 on H100 and `transformer_engine`.
- `python preflight.py --report outputs/runtime_preflight.json` checks the GPU runtime. `environment/requirements-reference.txt` lists the package versions of the paper's environment.

## 2. Download

| What | Where | Put it at |
| --- | --- | --- |
| NymeriaPlus v1.0 (raw data) | [projectaria.com/datasets/nymeria](https://www.projectaria.com/datasets/nymeria/), "Download the dataset": accept the license and save your personal download file for **NymeriaPlus**, `nymeria_plus_download_urls.json` (not the file of the original Nymeria release). It only lists download links; step 3 fetches the files GazeWAM needs | fetched in step 3 |
| GazeWAM weights | [huggingface.co/facebook/GazeWAM](https://huggingface.co/facebook/GazeWAM) (coming soon; accept the license on the page), or train your own (Training) | `assets/gazewam/` |
| Frozen data, motion encoder | included in this repository | `artifacts/` |
| Qwen3-VL-8B-Instruct | [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | `assets/Qwen3-VL-8B-Instruct/` |
| Wan2.2 VAE | `Wan2.2_VAE.pth` from [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) | `assets/Wan2.2_VAE.pth` |
| Video metric weights (scoring only) | I3D, Inception and AlexNet, see the commands below | `assets/metric_weights/` |
| Cosmos3-Nano (training only) | [nvidia/Cosmos3-Nano](https://huggingface.co/nvidia/Cosmos3-Nano) | converted in Training |

```sh
hf auth login
hf download facebook/GazeWAM --include "gazewam_ema_v1/*" --local-dir assets/gazewam
hf download Qwen/Qwen3-VL-8B-Instruct --local-dir assets/Qwen3-VL-8B-Instruct
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir assets
hf download flateon/FVD-I3D-torchscript i3d_torchscript.pt --local-dir assets/metric_weights
curl -L -o assets/metric_weights/pt_inception-2015-12-05-6726825d.pth https://github.com/mseitzer/pytorch-fid/releases/download/fid_weights/pt_inception-2015-12-05-6726825d.pth
curl -L -o assets/metric_weights/alexnet-owt-7be5be79.pth https://download.pytorch.org/models/alexnet-owt-7be5be79.pth
```

`assets/gazewam/gazewam_ema_v1/` then holds the trained weights (about 63 GB). The frozen data, `artifacts/gazewam_frozen_data_v1.zip` (labels and dataset indexes), and the motion encoder of the motion metrics, `artifacts/weights/motion_encoder/`, come with this repository.

## 3. Prepare the data

```sh
python extract_dataset.py --archive artifacts/gazewam_frozen_data_v1.zip
python download_nymeria.py --official-manifest nymeria_plus_download_urls.json --output assets/raw \
  --sequences data/sequences_test.json
```

The first command restores the labels and dataset indexes into `data/`. The second downloads the 79 test sequences into `assets/raw` and checks the size and SHA-1 of every file; without `--sequences` it downloads all 462 sequences for training. Then rebuild the dataset (video latents, body poses, gaze) from the raw files with the commands in `docs/DATA.md`, "Rebuilding the test set"; it writes `assets/main` and `assets/loc0405`. Rebuilt on H100, the video latents are bit-identical to the paper's.

## 4. Sample

```sh
python restore_weights.py --source assets/gazewam/gazewam_ema_v1 --output assets/gazewam_dcp
cp configs/paths.example.json configs/paths.json
python sample.py --paths configs/paths.json --checkpoint assets/gazewam_dcp \
  --selection data/selections/nymeria_gaze_intent_selection_strictv_test_v1.json \
  --dataset-root assets/main --split test.candidate \
  --output-dir outputs/strictv/arm_btok/step_000010000
```

- `restore_weights.py` checks the downloaded weights and converts them to the checkpoint that `sample.py` reads; it needs enough CPU memory to hold all of them. To sample a model you trained, skip it and pass the training checkpoint, e.g. `--checkpoint $IMAGINAIRE_OUTPUT_ROOT/gazewam/gazewam/gazewam/checkpoints/iter_000010000` (Training).
- `configs/paths.json` points to the files of step 2 (paths relative to `configs/`). Every listed path must exist: delete the `BASE_CHECKPOINT_PATH` line unless you train.
- The command samples the main test positives. `docs/EVALUATION.md` lists the arguments of every evaluation set, including the gaze interventions; run all of them to reproduce the paper.
- Sample k of the clip with original index i uses seed `1701 + i + k * 1,000,000`; by default five samples per clip, k = 0, 1, 2, 6, 7, the samples behind the paper's results (`--sample-indices`). With several GPUs, run one process per GPU under `torchrun`; each writes `shardXXXofYYY/samples` under `--output-dir`.
- Sampling uses the EMA weights, UniPC with 35 steps, guidance 2 and shift 5, and saves the 32 future frames at 256 pixels for the video metrics.

Reruns are not bit-identical: cuDNN autotuning picks convolution kernels per run, which changes the VAE decoding and the ViT patch embedding slightly, and the 35 sampling steps amplify such differences. With cuDNN disabled, sampling is deterministic. `compare_predictions.py --selection SELECTION --candidate-root CANDIDATE --reference-root REFERENCE --report outputs/prediction_parity.json` checks that two prediction roots cover the same clips and seeds and hold identical targets and generated actions (`--allow-sampling-differences` reports differences instead of failing).

## 5. Score

```sh
python score.py SCORER --settings configs/eval_paths.json -- ARGS
```

`docs/EVALUATION.md` lists the scorers, how to set up their inputs from the rebuilt data and an example that computes the decision metrics of Table 1.

## Training

Training needs all 462 sequences rebuilt (`docs/DATA.md`) and the Cosmos3-Nano base checkpoint. Fill in all of `configs/paths.json` (`docs/MODELS.md`), convert the public Cosmos3-Nano release, then train on two 8-GPU nodes:

```sh
python convert_base_checkpoint.py -o assets/cosmos3_nano_dcp --checkpoint-path Cosmos3-Nano
torchrun --nproc_per_node=8 --nnodes=2 --node_rank=0 --master_addr=HOST --master_port=29500 train.py --paths configs/paths.json
```

Run the same command with `--node_rank=1` on the second node. Checkpoints are written every 500 steps to `$IMAGINAIRE_OUTPUT_ROOT/gazewam/gazewam/gazewam/checkpoints/iter_XXXXXXXXX` (default root `/tmp/imaginaire4-output`); the paper's results use `iter_000010000`, and `sample.py` reads its EMA weights. The paper trained for 10,000 steps on 16 H100 GPUs with seed 42, batch 1 per GPU and 64 accumulation steps; each rank reads one of the four pools, in the ratio 7:2:2:5 (`docs/DATA.md`). The peak learning rate is 2.83e-5. Overrides are appended as `key=value` arguments (for example `trainer.max_iter=3`).

Training reruns are not bit-identical in the paper's configuration: the data loader hands over each worker's batch as soon as it is ready (`dataloader_train.dataloader.in_order=False`), and cuDNN autotuning and `torch.compile` choose kernels per run. To compare two installations step by step, append `dataloader_train.dataloader.in_order=true trainer.cudnn.benchmark=false trainer.cudnn.deterministic=true` to both.

`export_weights.py` exports the EMA weights of a training checkpoint to safetensors, the format of `gazewam_ema_v1` (`docs/MODELS.md`).

## Contents

- `src/gazewam_model`: GazeWAM network and model, dataset, training recipe, and the sampler used for evaluation.
- `src/gazewam_data`: dataset construction from NymeriaPlus (R5 tables, labels, windows, Stage A, latents, pool metadata).
- `src/gazewam_eval`: scorers for decisions, false reach, gaze interventions, and motion and video generation (`score.py`).
- `src/gazewam_release`: the frozen evaluation protocol, the import guard and prediction comparison.
- `third_party/cosmos_framework`: the Cosmos framework revision used for the paper (`third_party/PATCHES.md`).
- `configs`: training configuration and path templates. `data`: sequence lists, evaluation selections and intervention specifications. `artifacts`: the frozen data and the motion encoder. `tests`: CPU tests.

## License

The majority of GazeWAM is licensed under CC-BY-NC, however portions of the project are available under separate license terms: https://github.com/NVIDIA/cosmos-framework is licensed under the OpenMDW-1.1 license.

The CC-BY-NC license text is in `LICENSE`; `NOTICE`, `MODEL_CARD.md` and `DATASET_CARD.md` list the terms of the third-party code, models and data.

## Citation

```bibtex
@article{wu2026gazewam,
  title   = {GazeWAM: Intent-Aware Egocentric World Action Models},
  author  = {Wu, Dongze and Ma, Lingni and Xie, Yao and Behrooz, Ali and Lu, Conny},
  journal = {arXiv preprint arXiv:2612.06653},
  year    = {2026}
}
```

## Contributing

See `CONTRIBUTING.md` and `CODE_OF_CONDUCT.md`.
