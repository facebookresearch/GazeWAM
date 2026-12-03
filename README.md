# GazeWAM: Intent-Aware Egocentric World Action Models

Dongze Wu<sup>1,2</sup>, Lingni Ma<sup>1</sup>, Yao Xie<sup>2</sup>, Ali Behrooz<sup>1</sup>, Conny Lu<sup>1</sup>

<sup>1</sup>Meta, <sup>2</sup>Georgia Institute of Technology

[Project page](https://gazewam.github.io/) | [Hugging Face](https://huggingface.co/facebook/GazeWAM) | Paper (arXiv link coming soon)

Training, sampling and scoring code for GazeWAM, a world action model that reads the wearer's eye gaze. From 0.75 s of egocentric video, head and wrist motion and gaze, GazeWAM generates the next 2 s of video and of head, wrist and gaze motion. It post-trains Cosmos3-Nano: gaze-centered crops of the context frames enter the frozen reasoner together with an intent question, and one gaze token per context frame enters the generator (`docs/MODELS.md`).

## Contents

- `src/gazewam_model`: GazeWAM network and model, dataset, training recipe, and the sampler used for evaluation.
- `src/gazewam_data`: dataset construction from NymeriaPlus (R5 tables, labels, windows, Stage A, latents, pool metadata).
- `src/gazewam_eval`: scorers for decisions, false reach, gaze interventions, and motion and video generation (`score.py`).
- `src/gazewam_release`: the frozen evaluation protocol, the import guard and prediction comparison.
- `third_party/cosmos_framework`: the Cosmos framework revision used for the paper (`third_party/PATCHES.md`).
- `configs`: training configuration and path templates. `data`: sequence lists, evaluation selections and intervention specifications. `tests`: CPU tests.

## Installation

Python 3.12. Install the package with its dependencies, then run the checks:

```sh
python -m pip install -e '.[eval,preprocess]'
python -m pip install --no-deps pymomentum-cpu==0.1.115.post0 pymomentum-core==0.1.115.post0
python verify_release.py
python -m unittest discover -s tests -v
python preflight.py --report outputs/runtime_preflight.json
```

`pymomentum-cpu` reads the MHR body files when the dataset is rebuilt; it pins an older PyTorch, hence `--no-deps`. `environment/requirements-reference.txt` lists the package versions of the paper's environment. Sampling and training also need FlashAttention: on H100 the FlashAttention 3 build must import as `flash_attn_3_nv`; on A100 the framework uses FlashAttention 2; training also needs `transformer_engine` (`docs/MODELS.md`).

## Downloads

The release files are hosted at [huggingface.co/facebook/GazeWAM](https://huggingface.co/facebook/GazeWAM) (coming soon). Download them as follows:

| File on Hugging Face | Place it at | Used by |
| --- | --- | --- |
| `frozen_data/gazewam_frozen_data_v1.zip` | `artifacts/gazewam_frozen_data_v1.zip` | `extract_dataset.py` (Data, step 1) |
| `motion_encoder/` | `artifacts/weights/motion_encoder/` | the motion metrics of `score.py` |
| `gazewam_ema_v1/` | any directory, passed to `restore_weights.py --source` | sampling with the trained GazeWAM (Weights) |

## Data

1. Download the frozen payload (Downloads) and extract it (labels and dataset contracts): `python extract_dataset.py --archive artifacts/gazewam_frozen_data_v1.zip`.
2. Obtain NymeriaPlus through the official provider with your own download manifest and run `python download_nymeria.py --official-manifest manifest.json --output assets/raw`. Sizes and SHA-1 are checked against the manifest and the 462 preview videos against `data/preview_manifest.json`. For evaluation only, add `--sequences data/sequences_test.json` to download the 79 test sequences.
3. Rebuild the dataset shards from the raw files with `stage_raw.py` and `preprocess.py` (`docs/DATA.md`, "Rebuilding from the official NymeriaPlus release").

`docs/DATA.md` describes the pools, the evaluation sets and every rebuild step.

## Training

Copy `configs/paths.example.json` to `configs/paths.json` and fill in the asset paths (`docs/MODELS.md`). Convert the public Cosmos3-Nano release into the base checkpoint, then train on two 8-GPU nodes:

```sh
python convert_base_checkpoint.py -o assets/cosmos3_nano_dcp --checkpoint-path Cosmos3-Nano
torchrun --nproc_per_node=8 --nnodes=2 --node_rank=0 --master_addr=HOST --master_port=29500 train.py --paths configs/paths.json
```

Run the same command with `--node_rank=1` on the second node. The paper trained for 10,000 steps on 16 H100 GPUs with seed 42, batch 1 per GPU and 64 accumulation steps; each rank reads one of the four pools, in the ratio 7:2:2:5 (`docs/DATA.md`). The peak learning rate is 2.83e-5. Overrides are appended as `key=value` arguments (for example `trainer.max_iter=3`).

Training reruns are not bit-identical in the paper's configuration: the data loader hands over each worker's batch as soon as it is ready (`dataloader_train.dataloader.in_order=False`), and cuDNN autotuning and `torch.compile` choose kernels per run. To compare two installations step by step, append `dataloader_train.dataloader.in_order=true trainer.cudnn.benchmark=false trainer.cudnn.deterministic=true` to both.

## Inference

```sh
python sample.py --paths configs/paths.json --checkpoint assets/gazewam_dcp \
  --selection data/selections/nymeria_gaze_intent_selection_strictv_test_v1.json \
  --dataset-root assets/main --split test.candidate \
  --output-dir outputs/strictv/arm_btok/step_000010000
```

`--split` names the dataset split that holds the selection's shards: `test.candidate` for the positive, look-only and intervention selections, `test` for the two ordinary-clip selections. With several GPUs, run one process per GPU under `torchrun`; each process writes `shardXXXofYYY/samples` under `--output-dir`. Sample k of the clip with original index i uses seed `1701 + i + k * 1,000,000`; by default five samples per clip, k = 0, 1, 2, 6, 7, the samples behind the paper's results (`--sample-indices`). Sampling uses the EMA weights, UniPC with 35 steps, guidance 2 and shift 5, and saves the 32 future frames at 256 pixels for the video metrics. Gaze interventions add `--counterfactual data/cf_specs/SPEC.json --conditions ...` with the matching selection (`docs/EVALUATION.md`).

Reruns are not bit-identical in the paper's configuration, which enables cuDNN autotuning: the chosen convolution kernels, and with them the VAE decoding and the ViT patch embedding, can change from run to run, and the 35 sampling steps amplify such differences. With cuDNN disabled, sampling is deterministic.

`compare_predictions.py --selection SELECTION --candidate-root CANDIDATE --reference-root REFERENCE --report outputs/prediction_parity.json` checks that two prediction roots cover the same clips, sample indices and seeds and hold identical targets and generated actions; add `--allow-sampling-differences` to report rather than fail on generated-action differences.

## Scoring

`python score.py SCORER --settings configs/eval_paths.json -- ARGS` runs one scorer on local predictions; `docs/EVALUATION.md` lists the scorers and their inputs.

## Weights

`export_weights.py` exports the EMA weights of a training checkpoint to safetensors, including the gaze modules, and `restore_weights.py` restores them to the checkpoint directory that `sample.py` reads (`docs/MODELS.md`). The trained GazeWAM weights (about 63 GB, 63 safetensors shards) are not included here because of their size; they will be released separately on Hugging Face (Downloads).

## License

The majority of GazeWAM is licensed under CC-BY-NC, however portions of the project are available under separate license terms: https://github.com/NVIDIA/cosmos-framework is licensed under the OpenMDW-1.1 license.

The CC-BY-NC license text is in `LICENSE`; `NOTICE`, `MODEL_CARD.md` and `DATASET_CARD.md` list the terms of the third-party code, models and data.

## Citation

```bibtex
@article{wu2026gazewam,
  title   = {GazeWAM: Intent-Aware Egocentric World Action Models},
  author  = {Wu, Dongze and Ma, Lingni and Xie, Yao and Behrooz, Ali and Lu, Conny},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## Contributing

See `CONTRIBUTING.md` and `CODE_OF_CONDUCT.md`.
