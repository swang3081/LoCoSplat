#!/bin/bash
# Evaluate a LoCoSplat checkpoint on VolSplat's official RealEstate10K indices
# (6 views: evaluation_index_re10k.json, ~700 scenes; 12 / 24 views:
# re10k_ctx_{12,24}v_tgt_8v_n50.json), 8 target views per scene, one GPU.
#
#   scripts/eval_re10k.sh 6  models/locosplat_re10k_6v.ckpt          # plain fp32 (paper "fp32 eager")
#   scripts/eval_re10k.sh 12 models/locosplat_re10k_12v.ckpt
#   scripts/eval_re10k.sh 24 models/locosplat_re10k_24v.ckpt
#   FAST=1 scripts/eval_re10k.sh 6 models/locosplat_re10k_6v.ckpt   # deployed fp16 + CUDA-graph path
#
# Extra hydra overrides are passed through (e.g. test.save_image=true to dump
# renders, dataset.roots=[/path/to/re10k]). Prints PSNR / SSIM / LPIPS and
# writes per-scene scores, timing and peak-memory JSONs under output_dir/metrics.
set -euo pipefail
cd "$(dirname "$0")/.."
V=$1; CKPT=$2; shift 2
export PYTHONUNBUFFERED=1 JAXTYPING_DISABLE=1   # runtime type-checking off (~9 ms/scene)

case $V in
  6)  INDEX=assets/re10k_evaluation/evaluation_index_re10k.json ;;
  12|24) INDEX=assets/re10k_evaluation/re10k_ctx_${V}v_tgt_8v_n50.json ;;
  *) echo "views must be 6|12|24"; exit 1 ;;
esac
FAST_OVR=()
TAG=fp32
if [ "${FAST:-0}" = 1 ]; then
  # fp16 image side, fp16 plane sweep, static-shape 3D stage, whole-encoder CUDA
  # graph, mono/multi-view stream overlap. Metrics match fp32 to 4 decimals.
  FAST_OVR=(model.encoder.encoder_half=true model.encoder.cost_volume_half=true
            model.encoder.static_3d=true model.encoder.cuda_graph_full=true
            model.encoder.stream_parallel=true)
  TAG=fast
fi

exec python -m src.main +experiment=locosplat_re10k \
  mode=test \
  dataset/view_sampler=evaluation \
  dataset.view_sampler.num_context_views=$V \
  dataset.view_sampler.index_path=$INDEX \
  test.compute_scores=true \
  checkpointing.pretrained_model="$CKPT" \
  "${FAST_OVR[@]}" \
  output_dir=outputs/eval_re10k_${V}v_$TAG \
  wandb.mode=disabled \
  "$@"
