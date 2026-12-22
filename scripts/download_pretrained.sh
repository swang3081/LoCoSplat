#!/bin/bash
# Pretrained depth networks used to initialise training (not needed for
# evaluating released LoCoSplat checkpoints, which already contain them):
#   UniMatch GMFlow (multi-view matching init) and Depth Anything V2 ViT-B.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p pretrained
wget -c https://s3.eu-central-1.amazonaws.com/avg-projects/unimatch/pretrained/gmflow-scale1-things-e9887eda.pth -P pretrained
wget -c https://huggingface.co/depth-anything/Depth-Anything-V2-Base/resolve/main/depth_anything_v2_vitb.pth -P pretrained
ls -la pretrained
