"""Modal helpers for running optional safety/RLHF supplement jobs.

Usage: see modal_utils.py.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import modal

from cs336_alignment.modal_utils import (
    GPU,
    MAX_CONTAINERS,
    SUNET_ID,
    image,
    quote_command,
    wandb_secret,
)


app = modal.App(f"cs336-a5-supplement-{SUNET_ID}")

SHARED_VOLUME_NAME = "cs336-a5-supplement"
SHARED_VOLUME_ENVIRONMENT = "cs336-shared-data"
SHARED_VOLUME_MOUNT_PATH = "/mnt/cs336-a5-supplement"
RESULTS_VOLUME_NAME = f"cs336-a5-supplement-results-{SUNET_ID}"
RESULTS_VOLUME_MOUNT_PATH = "/mnt/cs336-a5-supplement-results"

# 仓库根目录（cs336_alignment/ 的上一级），用于把原共享卷路径改成本地路径
REPO_ROOT = Path(__file__).resolve().parents[1]

# [原实现] 以下三个路径原本指向 Modal 共享卷 /mnt/cs336-a5-supplement，本地无共享卷，改为仓库内路径
# BASE_MODEL_PATH = f"{SHARED_VOLUME_MOUNT_PATH}/models/Meta-Llama-3.1-8B"
# JUDGE_MODEL_PATH = f"{SHARED_VOLUME_MOUNT_PATH}/models/Llama-3.3-70B-Instruct"
# SFT_DATA_DIR = (
#     f"{SHARED_VOLUME_MOUNT_PATH}/data/safety_augmented_ultrachat_200k_single_turn"
# )
BASE_MODEL_PATH = str(REPO_ROOT / "model" / "llama")  # Meta-Llama-3.1-8B
JUDGE_MODEL_PATH = str(REPO_ROOT / "model" / "llama-3.3-70b-instruct")  # Llama-3.3-70B-Instruct
SFT_DATA_DIR = str(REPO_ROOT / "data" / "safety_augmented_ultrachat_200k_single_turn")
SFT_TRAIN_PATH = f"{SFT_DATA_DIR}/train.jsonl.gz"
SFT_DEV_PATH = f"{SFT_DATA_DIR}/test.jsonl.gz"
RUN_TIMEOUT_SECONDS = 20 * 60 * 60

shared_volume = modal.Volume.from_name(
    SHARED_VOLUME_NAME,
    environment_name=SHARED_VOLUME_ENVIRONMENT,
)
results_volume = modal.Volume.from_name(RESULTS_VOLUME_NAME, create_if_missing=True)
VOLUME_MOUNTS = {
    SHARED_VOLUME_MOUNT_PATH: shared_volume,
    RESULTS_VOLUME_MOUNT_PATH: results_volume,
}


@app.function(
    image=image,
    gpu=GPU,
    timeout=RUN_TIMEOUT_SECONDS,
    max_containers=MAX_CONTAINERS,
    volumes=VOLUME_MOUNTS,
    secrets=[wandb_secret],
)
def run_command(command: list[str]) -> str:
    command_str = quote_command(command)
    print(command_str, flush=True)
    try:
        subprocess.run(command, check=True)
    finally:
        results_volume.commit()
    return command_str


def submit_commands(commands: list[list[str]]) -> None:
    print(
        f"Submitting {len(commands)} Modal supplement jobs "
        f"with max_containers={MAX_CONTAINERS}, gpu={GPU}, "
        f"timeout={RUN_TIMEOUT_SECONDS}s.",
        flush=True,
    )
    failures = []
    for idx, result in enumerate(run_command.map(commands, return_exceptions=True)):
        command_str = quote_command(commands[idx])
        if isinstance(result, BaseException):
            print(f"Failed: {command_str}", flush=True)
            print(f"Error: {result!r}", flush=True)
            failures.append(command_str)
        else:
            print(f"Completed: {result}", flush=True)

    if failures:
        print(f"{len(failures)} of {len(commands)} Modal jobs failed.", flush=True)
        raise SystemExit(1)
