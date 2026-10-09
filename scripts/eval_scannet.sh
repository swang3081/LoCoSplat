#!/bin/bash
# Evaluate on VolSplat's official ScanNet index (72 six-view sequences, 8
# target views), one GPU. This is the only evaluation protocol the ScanNet
# dataset class accepts in test mode (see src/dataset/dataset_scannet.py).
#   scripts/eval_scannet.sh outputs/locosplat_scannet_ft/checkpoints/<ckpt> [overrides...]
set -euo pipefail
cd "$(dirname "$0")/.."
CKPT=$1; shift
export PYTHONUNBUFFERED=1 JAXTYPING_DISABLE=1
exec python -m src.main +experiment=locosplat_scannet \
  mode=test \
  dataset/view_sampler=evaluation \
  dataset.view_sampler.num_context_views=6 \
  dataset.view_sampler.index_path=assets/scannet_evaluation/evaluation_index_scannet.json \
  test.compute_scores=true \
  checkpointing.pretrained_model="$CKPT" \
  output_dir=outputs/eval_scannet_6v \
  wandb.mode=disabled \
  "$@"
