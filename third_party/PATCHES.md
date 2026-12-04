# Vendored Cosmos framework

`cosmos_framework/` is a snapshot of the Cosmos framework at revision `f43fcb8b44314922e4666c184480ec1494fe1830` (635 files), the revision used for the paper's training and inference. It carries the source notices and SPDX headers of NVIDIA CORPORATION & AFFILIATES (OpenMDW-1.1) and the authors' earlier local changes, which are marked `[LOCAL]` / `[LOCAL PATCH]` in the code. It is not represented as pristine upstream code.

Changes made for this release (`framework_public_changes.json`, with the SHA-256 of every changed file before and after):

- The internal Hopper FlashAttention 3 import is replaced by the public module name `flash_attn_3_nv` used by NVIDIA cosmos-framework (`model/attention/flash3/`). Attention equations, tensor layouts, LSE behavior and the compiled varlen dispatch are unchanged.
- Comments, and the help text of `CompileTokenizerCallback.aot_pt2_dir`, that referred to internal infrastructure are reworded; apart from that help text, the syntax trees of those files are unchanged.
- Local change markers read `[LOCAL]` / `[LOCAL PATCH]`, and docstrings, help texts and one log message that named internal code or storage are reworded. No executable statement changes; `identical_ast` is false where such a string changed.
- The default W&B host for an explicit login is the public endpoint (`utils/wandb_util.py`); it is used only when W&B logging is enabled, which this release disables.
- 240 files that nothing in this release imports are removed: modules reached neither by an import statement (any scope), an import-by-name call or a `_target_` reference from the release code and the retained framework modules, nor in the import records of training, inference, checkpoint conversion and weight restoration; and data files that no retained module names.

- Every changed file carries an added line `Copyright (c) Meta Platforms, Inc. and affiliates.` after the NVIDIA notices, which are kept unchanged; `public_sha256` in `framework_public_changes.json` is the SHA-256 of the file as released.

`framework_sha256.json` lists the source SHA-256 of the 395 retained files.
