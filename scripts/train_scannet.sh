#!/bin/bash
# Fine-tune a RealEstate10K LoCoSplat checkpoint on ScanNet (FreeSplat's
# preprocessed data, VolSplat's ScanNet protocol, 150k steps, batch 1 / GPU,
# every visible GPU). The paper fine-tunes the 6-view RE10K checkpoint:
#   CUDA_VISIBLE_DEVICES=0,1,2,3 scripts/train_scannet.sh models/locosplat_re10k_6v.ckpt
# Training from scratch (DepthAnything / UniMatch init only) instead:
#   CUDA_VISIBLE_DEVICES=0,1,2,3 scripts/train_scannet.sh none
set -euo pipefail
cd "$(dirname "$0")/.."
INIT=${1:-models/locosplat_re10k_6v.ckpt}; shift || true
export PYTHONUNBUFFERED=1
INIT_OVR=(checkpointing.pretrained_monodepth=pretrained/depth_anything_v2_vitb.pth
          checkpointing.pretrained_mvdepth=pretrained/gmflow-scale1-things-e9887eda.pth)
NAME=locosplat_scannet_scratch
if [ "$INIT" != none ]; then INIT_OVR+=(checkpointing.pretrained_model="$INIT"); NAME=locosplat_scannet_ft; fi
exec python -m src.main +experiment=locosplat_scannet \
  "${INIT_OVR[@]}" \
  output_dir=outputs/$NAME \
  wandb.name=$NAME \
  "$@"
