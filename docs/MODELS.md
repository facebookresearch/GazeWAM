# Model and assets

GazeWAM post-trains Cosmos3-Nano, a mixture-of-transformers model with a reasoner (understanding) tower initialized from Qwen3-VL and a generator tower that denoises video latents and actions jointly.

- **Inputs:** 13 context frames (0.75 s at 16 FPS) as Wan2.2 latents, 12 context action rows, the fixed caption and the wearer's gaze.
- **Outputs:** the 32 future frames (2 s) and 32 future action rows: head motion, both wrists in the head frame (27 pose channels) and gaze yaw/pitch (2 channels); actions are padded to 64 channels.
- **Gaze in the reasoner:** for each context frame, a 30-degree crop around the gaze point (about 384 of the 1408 native preview pixels, resized once to 256x256) goes through the frozen Qwen3-VL ViT into 64 visual tokens; the 832 crop tokens, with DeepStack features, follow the caption in the reasoner prompt, followed by the question "In the next 2 seconds, will the wearer reach for or use what they are looking at, or only look at it?". Crops of frames without valid gaze are blank. The reasoner and ViT stay frozen.
- **Gaze in the generator:** 13 clean rows appended to the action rows carry one gaze token per context frame, `MLP(gaze metadata) + embedding` (zero-initialized, trained with a 5x learning rate). Each token takes the 3D RoPE position of the video token at that frame's gaze point, with the time of the frame.
- **Loss:** the stock flow-matching loss on video and action; future gaze rows without a valid measurement are masked.

Code: `src/gazewam_model/models/gazewam_network.py` (network), `gazewam_model.py` (training and inference hooks), `src/gazewam_model/datasets/gazewam_dataset.py` (samples), `src/gazewam_model/recipes/gazewam.py` (training recipe). `configs/gazewam.reference.json` is the resolved optimizer, scheduler, trainer, model and data loader configuration.

## Assets

| Path key (`configs/paths.json`) | Asset | Notes |
| --- | --- | --- |
| `BASE_CHECKPOINT_PATH` | Cosmos3-Nano base checkpoint in DCP format (training only) | `python convert_base_checkpoint.py -o assets/cosmos3_nano_dcp --checkpoint-path Cosmos3-Nano` converts the public `nvidia/Cosmos3-Nano` release (revision `03c14e74a6dd` or later; the transformer and vision-encoder files are unchanged across revisions) with the framework's converter. It downloads with `uvx hf download`, so it needs `uv` and network access, or pass a local snapshot. |
| `WAN_VAE_PATH` | `Wan2.2_VAE.pth` from `Wan-AI/Wan2.2-TI2V-5B` | SHA-256 `20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36`. |
| `TOKENIZER_PATH` | Qwen3-VL-8B-Instruct processor files | The `Qwen/Qwen3-VL-8B-Instruct` download (the same directory as `QWEN_VLM_PATH`); the processor reads `tokenizer.json`, `vocab.json`, `merges.txt`, `chat_template.json` and `preprocessor_config.json`. |
| `QWEN_VLM_PATH` | Full `Qwen/Qwen3-VL-8B-Instruct` directory | Training loads only its ViT (`visual.*`) weights; the reasoner weights come from the base checkpoint. Inference restores every weight from the GazeWAM checkpoint but needs the directory to build the model. |
| `NYMERIA_WDS_ROOT`, `NYMERIA_RAW_ROOT`, `NYMERIA_PREVIEW_MANIFEST` | Prepared dataset, NymeriaPlus raw files, `data/preview_manifest.json` | See `docs/DATA.md`. The preview videos are needed for the gaze crops. |

## Trained weights

`export_weights.py --checkpoint CHECKPOINT --output EXPORT` exports every `net_ema.*` tensor of a training checkpoint (DCP) to sharded safetensors, including the gaze modules; `restore_weights.py --source EXPORT --output DCP` recreates the DCP model directory that `sample.py` reads. The GazeWAM export has 1,171 tensors in 63 shards (`ARTIFACTS.json`). Exports hold inference weights only; resuming training needs the original checkpoint with optimizer state. A full restore needs enough CPU memory for all tensors.

The motion encoder used by the motion metrics is stored as safetensors plus NPZ normalization/PCA arrays and a JSON configuration in `artifacts/weights/motion_encoder/` (SHA-256 in `ARTIFACTS.json`, `motion_encoder`).

## GPU runtime

The paper's runs used PyTorch 2.15 (development build), CUDA 13.3, transformers 4.57.1, transformer_engine, FlashAttention 2 and, on H100, FlashAttention 3. The code imports FlashAttention 3 as `flash_attn_3_nv` (the module name used by NVIDIA cosmos-framework); on A100 the framework uses FlashAttention 2. `python preflight.py --report outputs/runtime_preflight.json` records the local runtime and checks that the framework imports and the training runtime starts.

The framework accepts FlashAttention 2 versions 2.7.0 to 2.8.3 (`third_party/cosmos_framework/model/attention/flash2/__init__.py`). With the PyPI PyTorch 2.15 build, flash-attn 2.8.3 compiles only as C++20: its `setup.py` sets `-std=c++17`, which PyTorch 2.15's headers do not accept. A working build from the flash-attn 2.8.3 source distribution:

```sh
sed -i 's/-std=c++17/-std=c++20/g' setup.py
FLASH_ATTENTION_FORCE_BUILD=TRUE FLASH_ATTN_CUDA_ARCHS="80;90" MAX_JOBS=8 python -m pip install --no-build-isolation .
```

The CUDA compiler must match PyTorch's CUDA version (13.2 for `torch==2.15.0+cu132`); with the pip CUDA packages, install `nvidia-cuda-nvcc`, `nvidia-nvvm` and `nvidia-cuda-crt` at the same version (13.2.86), set `CUDA_HOME` to `site-packages/nvidia/cu13` and add `libcudart.so` there as a link to `libcudart.so.13`. Each parallel compile job needs several GB of memory.
