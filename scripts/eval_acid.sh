#!/bin/bash
# Zero-shot RealEstate10K -> ACID evaluation (VolSplat protocol: every 10th
# test chunk, official 6-view index, 8 target views), one GPU.
#   scripts/eval_acid.sh models/locosplat_re10k_6v.ckpt [hydra overrides...]
#   FAST=1 scripts/eval_acid.sh models/locosplat_re10k_6v.ckpt
set -euo pipefail
cd "$(dirname "$0")/.."
CKPT=$1; shift
export PYTHONUNBUFFERED=1 JAXTYPING_DISABLE=1
FAST_OVR=(); TAG=fp32
if [ "${FAST:-0}" = 1 ]; then
  FAST_OVR=(model.encoder.encoder_half=true model.encoder.cost_volume_half=true
            model.encoder.static_3d=true model.encoder.cuda_graph_full=true
            model.encoder.stream_parallel=true); TAG=fast
fi
exec python -m src.main +experiment=locosplat_acid \
  mode=test \
  dataset/view_sampler=evaluation \
  dataset.view_sampler.num_context_views=6 \
  dataset.view_sampler.index_path=assets/acid_evaluation/evaluation_index_acid.json \
  test.compute_scores=true \
  checkpointing.pretrained_model="$CKPT" \
  "${FAST_OVR[@]}" \
  output_dir=outputs/eval_acid_6v_$TAG \
  wandb.mode=disabled \
  "$@"
