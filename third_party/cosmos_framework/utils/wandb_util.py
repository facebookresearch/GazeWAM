# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Copyright (c) Meta Platforms, Inc. and affiliates.

from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING

import attrs
import wandb
import wandb.util
from cosmos_framework.utils import distributed, log, object_store
from cosmos_framework.utils.easy_io import easy_io
from cosmos_framework.utils.lazy_config.lazy import LazyConfig
from omegaconf import DictConfig

if TYPE_CHECKING:
    from cosmos_framework.model._base import ImaginaireModel
    from cosmos_framework.utils.config import CheckpointConfig, Config, JobConfig

JOB_INFO = {}


def set_wandb_job_info(job_info: dict) -> None:
    """Set the job info for the W&B logger.

    Args:
        job_info (dict): The job info.
    """
    JOB_INFO.update(job_info)


@distributed.rank0_only
def init_wandb(config: Config, model: ImaginaireModel) -> None:
    """Initialize Weights & Biases (wandb) logger.

    Args:
        config (Config): The config object for the Imaginaire codebase.
        model (ImaginaireModel): The PyTorch model.
    """
    if wandb.run is not None:
        return  # Already initialized.
    if isinstance(config.job, DictConfig):
        from cosmos_framework.utils.config import JobConfig

        config_job = JobConfig(**config.job)
    else:
        config_job = config.job
    config_checkpoint = config.checkpoint
    # [LOCAL] When disabled (local smokes, often no key) skip the explicit login
    # below, but STILL fall through to wandb.init(mode="disabled") so wandb.run is a
    # no-op RunDisabled. An early return would leave wandb.run=None, and the
    # framework's WandBCallback.on_before_optimizer_step calls wandb.log() UNGATED
    # -> "You must call wandb.init() before wandb.log()".
    wandb_disabled = config_job.wandb_mode == "disabled"

    # [LOCAL] Explicit login that pins host ($WANDB_BASE_URL) and key. The key falls
    # back to the WANDB_API_KEY env so the secret stays out of the logged config.
    # Skipped when disabled so a keyless smoke doesn't call wandb.login(key="").
    if not wandb_disabled:
        wandb.login(
            host=os.environ.get("WANDB_BASE_URL", "https://api.wandb.ai"),
            key=config_job.wandb_api_key or os.environ.get("WANDB_API_KEY", ""),
        )
    # Try to fetch the W&B job ID for resuming training.
    wandb_id = _read_wandb_id(config_job, config_checkpoint)
    if wandb_id is None:
        # Generate a new W&B job ID.
        wandb_id = wandb.util.generate_id()
        _write_wandb_id(config_job, config_checkpoint, wandb_id=wandb_id)
        log.info(f"Generating new wandb ID: {wandb_id}")
    else:
        log.info(f"Resuming with existing wandb ID: {wandb_id}")
    # refactor config so that wandb better understands it
    local_safe_yaml_fp = LazyConfig.save_yaml(
        config, os.path.join(config_job.path_local, "config.yaml")
    )
    if os.path.exists(local_safe_yaml_fp):
        config_resolved = easy_io.load(local_safe_yaml_fp)
    else:
        config_resolved = attrs.asdict(config)
    # [LOCAL] Shared wandb.init kwargs: pass entity so runs land in the right org;
    # dir=/tmp keeps wandb's local files out of the mirrored output dir; and Settings
    # disables code/metadata/requirements scanning (slow on network filesystems) with
    # a longer init timeout.
    init_kwargs = dict(
        force=True,
        entity=config_job.wandb_entity or None,
        project=config_job.project,
        group=config_job.group,
        name=config_job.name,
        config=config_resolved,
        # [LOCAL] "main"/"debug" tag from job.wandb_main so serious runs can be
        # filtered from debug/smoke runs in the W&B UI (the flag is also in the
        # logged config).
        tags=["main"] if config_job.wandb_main else ["debug"],
        reinit=True,
        dir="/tmp/",
        settings=wandb.Settings(
            disable_code=True,
            _disable_meta=True,
            _save_requirements=False,
            init_timeout=120,
        ),
    )
    # Initialize the wandb library. If we attempt to resume an existing run
    # but the current user does not have permission to update that run
    # (common when re-using an ID created by someone else), fall back to
    # creating a fresh run ID and re-initializing.
    try:
        wandb.init(
            id=wandb_id, resume="allow", mode=config_job.wandb_mode, **init_kwargs
        )
    except Exception as e:
        # Detect common permission / upload errors from wandb and recover
        msg = str(e)
        if (
            "member role does not have Update Run permission" in msg
            or "Error uploading run" in msg
            or "returned error 403" in msg
        ):
            log.warning(
                "W&B run exists but current user lacks update permission; starting a new run instead."
            )
            # Generate and persist a new wandb id, then create a fresh run.
            wandb_id = wandb.util.generate_id()
            _write_wandb_id(config_job, config_checkpoint, wandb_id=wandb_id)
            wandb.init(id=wandb_id, mode=config_job.wandb_mode, **init_kwargs)
        elif "returned error 401" in msg or "user is not logged in" in msg:
            log.warning(
                "W&B authentication failed (401); falling back to offline mode. Error: %s",
                msg,
            )
            wandb.init(id=wandb_id, mode="offline", **init_kwargs)
        else:
            raise

    # [LOCAL] Give wandb-core time to establish its connection before the training
    # loop floods it with logs. Skipped when disabled (no backend to settle).
    if not wandb_disabled:
        log.info("Sleeping 45s to allow wandb to initialize")
        time.sleep(45)

    if wandb.run:
        wandb.run.config.update(
            {f"JOB_INFO/{k}": v for k, v in JOB_INFO.items()}, allow_val_change=True
        )


def _read_wandb_id(
    config_job: JobConfig, config_checkpoint: CheckpointConfig
) -> str | None:
    """Read the W&B job ID. If it doesn't exist, return None.

    Args:
        config_wandb (JobConfig): The config object for the W&B logger.
        config_checkpoint (CheckpointConfig): The config object for the checkpointer.

    Returns:
        wandb_id (str | None): W&B job ID.
    """
    wandb_id = None
    if config_checkpoint.load_from_object_store.enabled:
        object_store_loader = object_store.ObjectStore(
            config_checkpoint.load_from_object_store
        )
        wandb_id_path = f"{config_job.path}/wandb_id.txt"
        if object_store_loader.object_exists(key=wandb_id_path):
            wandb_id = object_store_loader.load_object(
                key=wandb_id_path, type="text"
            ).strip()
    else:
        wandb_id_path = f"{config_job.path_local}/wandb_id.txt"
        if os.path.isfile(wandb_id_path):
            wandb_id = open(wandb_id_path).read().strip()
    return wandb_id


def _write_wandb_id(
    config_job: JobConfig, config_checkpoint: CheckpointConfig, wandb_id: str
) -> None:
    """Write the generated W&B job ID.

    Args:
        config_wandb (JobConfig): The config object for the W&B logger.
        config_checkpoint (CheckpointConfig): The config object for the checkpointer.
        wandb_id (str): The W&B job ID.
    """
    content = f"{wandb_id}\n"
    if config_checkpoint.save_to_object_store.enabled:
        object_store_saver = object_store.ObjectStore(
            config_checkpoint.save_to_object_store
        )
        wandb_id_path = f"{config_job.path}/wandb_id.txt"
        object_store_saver.save_object(content, key=wandb_id_path, type="text")
    else:
        wandb_id_path = f"{config_job.path_local}/wandb_id.txt"
        with open(wandb_id_path, "w") as file:
            file.write(content)
