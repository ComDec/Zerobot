#!/usr/bin/env bash
set -euo pipefail

export HF_USER=YOUR_HF_USERNAME
export DATASET_REPO=${HF_USER}/panda_pick_cube_gamepad_v1

lerobot-train \
  --dataset.repo_id=${DATASET_REPO} \
  --policy.type=act \
  --policy.repo_id=${HF_USER}/act_panda_pick_cube_v1 \
  --output_dir=outputs/train/act_panda_pick_cube_v1 \
  --job_name=act_panda_pick_cube_v1 \
  --policy.device=cuda \
  --batch_size=32 \
  --steps=100000 \
  --wandb.enable=true
