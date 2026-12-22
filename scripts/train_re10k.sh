#!/bin/bash
# Train LoCoSplat on RealEstate10K with 6, 12 or 24 context views under
# VolSplat's official protocol: 256x256, batch 1 per GPU, 150k steps, fp32,
# AdamW + one-cycle (lr 2e-4, 2e-6 for the monocular backbone), MSE + LPIPS +
# intermediate depth supervision. Uses every visible GPU (DDP); the paper's
# runs use 4 GPUs (global batch 4):
#
#   CUDA_VISIBLE_DEVICES=0,1,2,3 scripts/train_re10k.sh 6  [extra hydra overrides...]
#   CUDA_VISIBLE_DEVICES=0,1,2,3 scripts/train_re10k.sh 12
#   CUDA_VISIBLE_DEVICES=0,1,2,3 scripts/train_re10k.sh 24
#
# 12/24 views: the same recipe with exact activation recomputation
# (grad_checkpointing, identical math) so a run fits in 80 GB; for 24 views the
# minimum context span is raised 20 -> 23 frames because 22 distinct interior
# views cannot fit in a shorter span. Evaluation indices for 12/24 views use the
# same 20-50 frame span as the 6-view index, densified with more context views.
#
# Requires datasets/re10k (see README "Datasets") and the two pretrained depth
# networks in pretrained/ (scripts/download_pretrained.sh).
set -euo pipefail
cd "$(dirname "$0")/.."
V=${1:-6}; shift || true
export PYTHONUNBUFFERED=1

VIEW_OVR=(dataset.view_sampler.num_context_views=$V)
case $V in
  6) ;;
  12) VIEW_OVR+=(model.encoder.grad_checkpointing=true) ;;
  24) VIEW_OVR+=(model.encoder.grad_checkpointing=true
                 dataset.view_sampler.min_distance_between_context_views=23
                 dataset.view_sampler.initial_min_distance_between_context_views=23) ;;
  *) echo "views must be 6|12|24"; exit 1 ;;
esac
[ "$V" != 6 ] && export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

exec python -m src.main +experiment=locosplat_re10k \
  "${VIEW_OVR[@]}" \
  checkpointing.pretrained_monodepth=pretrained/depth_anything_v2_vitb.pth \
  checkpointing.pretrained_mvdepth=pretrained/gmflow-scale1-things-e9887eda.pth \
  output_dir=outputs/locosplat_re10k_${V}v \
  wandb.name=locosplat_re10k_${V}v \
  "$@"
