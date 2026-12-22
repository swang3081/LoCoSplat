<h1 align="center">LoCoSplat</h1>

<p align="center">
  <strong>Real-Time Feed-Forward 3D Gaussian Splatting<br>with Minimal 3D Reasoning</strong>
</p>

<p align="center">
  <a href="https://sinanw.com/">Sinan Wang</a><sup>*</sup> ·
  <a href="https://jinjinhe2001.github.io/">Jinjin He</a><sup>*</sup> ·
  <a href="https://yuchen-sun-cg.github.io/">Yuchen Sun</a> ·
  <a href="https://cdwj.github.io/">Duowen Chen</a> ·
  <a href="https://orcid.org/0009-0000-2819-0254">Shenyifan Lu</a> ·
  <a href="https://faculty.cc.gatech.edu/~bozhu/">Bo Zhu</a><br>
  Georgia Institute of Technology<br>
  <sub>* Equal contribution</sub>
</p>

<p align="center"><strong>ICLR 2027</strong></p>

<p align="center">
  <a href="https://sinanw.com/locosplat/"><strong>Project Page</strong></a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2610.04351"><strong>Paper</strong></a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/swang3081/LoCoSplat"><strong>Models</strong></a> &nbsp;·&nbsp;
  <a href="https://github.com/swang3081/LoCoSplat/releases/tag/v1.0.0"><strong>Release</strong></a>
</p>

<p align="center">
  <a href="#installation">Installation</a> ·
  <a href="#model-zoo">Model Zoo</a> ·
  <a href="#datasets">Datasets</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#training">Training</a> ·
  <a href="#results">Results</a> ·
  <a href="#your-own-scenes">Your Own Scenes</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <a href="docs/assets/pipeline.png">
    <img src="docs/assets/pipeline.png" alt="LoCoSplat pipeline: local feature aggregation and pointwise fusion predict a 3D Gaussian at each anchor." width="100%">
  </a>
</p>
<p align="center">
  <em>Local feature aggregation and a lightweight pointwise MLP for 3D Gaussian prediction.</em>
</p>

## Overview

Feed-forward 3D Gaussian Splatting (3DGS) increasingly aggregates multi-view evidence with heavy learned 3D networks. LoCoSplat is motivated by the observation that a Gaussian is a *local* primitive: once depth is predicted, what the 3D stage must add (scale, rotation, opacity) depends on the point cloud around each anchor, the kind of quantity a fixed local average computes for free.

Built on this locality, LoCoSplat splats a 16-d linear projection of the point features into a fine and a coarse grid and reads both back at each anchor with a **0.14M-parameter pointwise MLP**; with no learned 3D network and no dynamic sparse computation, its whole encoder runs as one fp16 CUDA graph.

On RealEstate10K, LoCoSplat outperforms every prior feed-forward method on SSIM and LPIPS at 6, 12 and 24 input views and on PSNR at 6 and 12 views. It leads VolSplat, the prior voxel-aligned state of the art, at every view count (+0.6 PSNR at 6 and 12 views; +3.3 at 24, or +0.17 once VolSplat is retrained with our plane-sweep setting, `D=64`), with a margin that grows under zero-shot transfer to ACID and fine-tuning on ScanNet.

- **33 ms reconstruction** for a 6-view scene on one NVIDIA RTX PRO 6000 — the fastest of nine feed-forward methods and 4.2× faster than VolSplat (3.7× at an equal plane-sweep setting).
- **2.7× faster training** and **6.7× less inference memory** than VolSplat.

See [Results](#results) for the full comparisons and measurement protocol.

## Updates

- **2026-12:** LoCoSplat is accepted to **ICLR 2027**. README results follow the accepted version of the paper (TokenGS / QuerySplat baselines, VolSplat retrained with `D=64` at 24 views); checkpoints are also attached to the [v1.0.0 release](https://github.com/swang3081/LoCoSplat/releases/tag/v1.0.0). The VolSplat baseline encoder now honours `num_depth_candidates` (see [Baselines](#volsplat-baseline)).
- **2026-10:** code, configs, evaluation indices and the RealEstate10K checkpoints (6 / 12 / 24 views) released.
- **2026-10-03:** paper released on [arXiv](https://arxiv.org/abs/2610.04351).

## Installation

Developed and tested with **PyTorch 2.8.0 + CUDA 12.8, Python 3.12** on H100 (sm_90) and RTX PRO 6000 Blackwell (sm_120). The original VolSplat stack (PyTorch 2.4.0 / CUDA 12.1 / Python 3.10) also works.

```bash
conda create -n locosplat python=3.12
conda activate locosplat

# PyTorch (pick the wheel matching your CUDA toolkit)
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
# Also builds diff-gaussian-rasterization (requires nvcc)
pip install -r requirements.txt

# MinkowskiEngine (sparse convolutions; used by the VolSplat baseline and by
# LoCoSplat's training path). A CUDA-12-compatible copy is included in-tree.
conda install -c conda-forge openblas
pip install ninja
cd MinkowskiEngine && python setup.py install && cd ..
```

### Installation Notes

- Set `TORCH_CUDA_ARCH_LIST` (e.g. `"9.0;12.0"`) before building the two CUDA extensions if your deployment GPU differs from the build machine; a build without a matching arch fails silently (the rasterizer then reports an absurd out-of-memory error).
- `xformers` is optional. If it is not installed, the SDPA fallback is used automatically (math-identical); you can also force it with `XFORMERS_DISABLED=1`.
- `JAXTYPING_DISABLE=1` turns off runtime shape checking (about 9 ms per scene at inference); the evaluation scripts set it.

## Model Zoo

The RealEstate10K checkpoints are trained at 256 × 256 for 150k steps with 4 GPUs × batch 1 (VolSplat's official recipe); the ScanNet checkpoint is the 6-view one fine-tuned on ScanNet for another 150k steps. Each file contains weights only (optimizer states stripped) and is 397 MB; SHA-256 checksums are in [`models/README.md`](models/README.md).

| Input views | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Checkpoint |
| :--- | ---: | ---: | ---: | :--- |
| 6  | 31.51 | 0.942 | 0.074 | [Hugging Face](https://huggingface.co/swang3081/LoCoSplat/resolve/main/locosplat_re10k_6v.ckpt) · [GitHub](https://github.com/swang3081/LoCoSplat/releases/download/v1.0.0/locosplat_re10k_6v.ckpt) |
| 12 | 31.47 | 0.942 | 0.073 | [Hugging Face](https://huggingface.co/swang3081/LoCoSplat/resolve/main/locosplat_re10k_12v.ckpt) · [GitHub](https://github.com/swang3081/LoCoSplat/releases/download/v1.0.0/locosplat_re10k_12v.ckpt) |
| 24 | 30.57 | 0.934 | 0.082 | [Hugging Face](https://huggingface.co/swang3081/LoCoSplat/resolve/main/locosplat_re10k_24v.ckpt) · [GitHub](https://github.com/swang3081/LoCoSplat/releases/download/v1.0.0/locosplat_re10k_24v.ckpt) |
| 6 (ScanNet, fine-tuned) | 29.16 | 0.911 | 0.115 | [Hugging Face](https://huggingface.co/swang3081/LoCoSplat/resolve/main/locosplat_scannet_6v.ckpt) · [GitHub](https://github.com/swang3081/LoCoSplat/releases/download/v1.0.0/locosplat_scannet_6v.ckpt) |

Metrics use the official evaluation indices. Save the checkpoints to `./models` with their original filenames (`locosplat_re10k_{6,12,24}v.ckpt`, `locosplat_scannet_6v.ckpt`), or download all of them with the Hugging Face CLI:

```bash
hf download swang3081/LoCoSplat --local-dir models
```

The GitHub release assets are byte-identical to the Hugging Face files (same SHA-256).

The 6-view RealEstate10K checkpoint is also the model evaluated zero-shot on ACID and the initialisation of the ScanNet fine-tuning.

## Datasets

### RealEstate10K / ACID

We use the preprocessed `.torch` chunks of [pixelSplat](https://github.com/dcharatan/pixelsplat) / [VolSplat](https://github.com/ziplab/VolSplat). VolSplat hosts them on Hugging Face: [RE10K](https://huggingface.co/datasets/lhmd/re10k_torch) and [ACID](https://huggingface.co/datasets/lhmd/acid_torch). Place (or symlink) them as

```text
datasets/re10k/{train,test}/*.torch + index.json
datasets/acid/{train,test}/*.torch + index.json
```

or pass `dataset.roots=[/path/to/re10k]` to any command. Evaluation indices are in `assets/`: VolSplat's official 6-view RE10K / ACID / ScanNet indices and the 12- and 24-view RE10K indices (`re10k_ctx_{12,24}v_tgt_8v_n50.json`: the same 20-50-frame context span as the 6-view index, densified with more context views, 8 target views).

### ScanNet

We follow [FreeSplat](https://github.com/wangys16/FreeSplat) / VolSplat: FreeSplat's preprocessed ScanNet at 256 × 256, expected under `datasets/scannet` (`train/`, `test/`, `*_idx.txt`). ScanNet's terms of use apply.

## Evaluation

One GPU. Each script prints PSNR / SSIM / LPIPS and writes per-scene scores, encoder / render timings, peak memory and Gaussian counts under `outputs/<run>/metrics/`.

```bash
# RealEstate10K, official indices (6v: ~700 scenes, 12v/24v: ~680 scenes), plain fp32
scripts/eval_re10k.sh 6  models/locosplat_re10k_6v.ckpt
scripts/eval_re10k.sh 12 models/locosplat_re10k_12v.ckpt
scripts/eval_re10k.sh 24 models/locosplat_re10k_24v.ckpt

# deployed inference path: fp16 image side + static 3D stage + one CUDA graph
# (same metrics to four decimals; see docs/FAST_INFERENCE.md)
FAST=1 scripts/eval_re10k.sh 6 models/locosplat_re10k_6v.ckpt

# zero-shot ACID (VolSplat protocol)
scripts/eval_acid.sh models/locosplat_re10k_6v.ckpt

# ScanNet fine-tuned checkpoint (official 72-sequence index)
scripts/eval_scannet.sh models/locosplat_scannet_6v.ckpt
```

Extra hydra overrides pass through, e.g. `test.save_image=true test.save_gt_image=true` to dump renders, or `dataset.roots=[/data/re10k]`.

Scores shift slightly with the evaluation environment (GPU, PyTorch / CUDA build): re-evaluated on a second machine, the 6-view checkpoint gives 31.49 instead of 31.51 PSNR on RealEstate10K and 33.18 instead of 33.16 on ACID, within the replicate noise of repeated training runs (see the paper's appendix).

### Inference Speed

See [Fast Inference](docs/FAST_INFERENCE.md) for the deployed path. To measure pure inference speed under the paper's protocol (median over 100 scenes, encoder and 8-view render timed separately):

```bash
# Plain fp32
JAXTYPING_DISABLE=1 python scripts/bench_speed.py \
    --views 6 --ckpt models/locosplat_re10k_6v.ckpt

# Deployed: fp16 + static 3D stage + CUDA graph
JAXTYPING_DISABLE=1 python scripts/bench_speed.py \
    --views 6 --ckpt models/locosplat_re10k_6v.ckpt \
    model.encoder.encoder_half=true \
    model.encoder.cost_volume_half=true \
    model.encoder.static_3d=true \
    model.encoder.cuda_graph_full=true \
    model.encoder.stream_parallel=true
```

## Training

Download the two pretrained depth networks (UniMatch GMFlow, Depth Anything V2 ViT-B):

```bash
scripts/download_pretrained.sh
```

### RealEstate10K

VolSplat's official protocol: 256 × 256, batch 1 per GPU, 150k steps, fp32, AdamW + one-cycle schedule (lr 2e-4, 2e-6 for the monocular backbone), MSE + LPIPS + intermediate depth supervision. The paper uses 4 GPUs (global batch 4); the script uses every visible GPU.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 scripts/train_re10k.sh 6
CUDA_VISIBLE_DEVICES=0,1,2,3 scripts/train_re10k.sh 12   # + exact activation recomputation
CUDA_VISIBLE_DEVICES=0,1,2,3 scripts/train_re10k.sh 24   # + minimum context span 23 frames
```

Checkpoints land in `outputs/locosplat_re10k_<V>v/checkpoints/`. Resume a crashed run with `checkpointing.resume=true`. Weights and Biases logging is on by default (`wandb.mode=disabled` to turn it off).

The full recipe is a single experiment config, [`config/experiment/locosplat_re10k.yaml`](config/experiment/locosplat_re10k.yaml): the `volsplat_ngp` encoder with `grid_num_levels=2`, `grid_growth_factor=128` (voxel sizes 0.001 and 0.128), `grid_splat_mode=nearest`, `grid_fine_from_base=true`, `pointwise_head=true`, `num_depth_candidates=64`, `mono_vits_interface=true`, `regressor_dwconv=true`, `depth_unet_channels=64`. Every one of these is a flag on the encoder, so ablations are one override away (e.g. `model.encoder.grid_num_levels=8 model.encoder.grid_growth_factor=2` for the eight-octave grid, `model.encoder.grid_base_only=true` to drop the grids).

### ScanNet

Fine-tune the RealEstate10K checkpoint for 150k steps under VolSplat's ScanNet protocol:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 scripts/train_scannet.sh models/locosplat_re10k_6v.ckpt
```

### VolSplat Baseline

`encoder_volsplat.py` is the unchanged VolSplat encoder, trained through `+experiment=re10k`. "VolSplat (retrained)" in the tables uses its default 128 plane-sweep candidates; "VolSplat, D=64 (retrained)" changes only `model.encoder.num_depth_candidates=64`, the setting that cures its 24-view collapse:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m src.main +experiment=re10k \
    model.encoder.monodepth_vit_type=vitb model.encoder.num_scales=2 \
    model.encoder.upsample_factor=2 model.encoder.lowest_feature_resolution=4 \
    model.encoder.num_depth_candidates=64 model.encoder.grad_checkpointing=true \
    dataset.view_sampler.num_context_views=24 \
    dataset.view_sampler.min_distance_between_context_views=23 \
    dataset.view_sampler.initial_min_distance_between_context_views=23 \
    data_loader.train.batch_size=1 trainer.max_steps=150000 \
    checkpointing.pretrained_monodepth=pretrained/depth_anything_v2_vitb.pth \
    checkpointing.pretrained_mvdepth=pretrained/gmflow-scale1-things-e9887eda.pth \
    output_dir=outputs/volsplat_d64_re10k_24v wandb.name=volsplat_d64_re10k_24v
```

Earlier revisions of this repository did not forward `num_depth_candidates` to the VolSplat encoder's depth branch (it always ran 128); the default configs set 128, so existing `D=128` recipes and checkpoints are unaffected.

## Results

↑ Higher is better. ↓ Lower is better. OOM = out of memory.

### RealEstate10K

RealEstate10K (VolSplat's official indices, 8 target views per scene). pixelSplat to GGN are VolSplat's retrainings; VolSplat (retrained) follows its own official protocol in this code base; AnySplat, WorldMirror and QuerySplat are pose-free released checkpoints run on their official evaluation paths (AnySplat, QuerySplat: predicted target cameras; WorldMirror: ground-truth camera priors); TokenGS is a posed released checkpoint with ground-truth cameras (different training corpora and resolutions, no retraining).

#### 6 Input Views

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
| :--- | ---: | ---: | ---: |
| pixelSplat | 28.95 | 0.900 | 0.163 |
| MVSplat | 29.13 | 0.924 | 0.091 |
| TranSplat | 29.62 | 0.928 | 0.084 |
| DepthSplat | 30.52 | 0.931 | 0.079 |
| GGN | 26.68 | 0.879 | 0.133 |
| AnySplat | 23.95 | 0.775 | 0.145 |
| WorldMirror | 29.20 | 0.914 | 0.106 |
| QuerySplat | 28.74 | 0.890 | 0.118 |
| TokenGS | 30.52 | 0.926 | 0.122 |
| VolSplat (reported) | 31.30 | 0.941 | 0.075 |
| VolSplat (retrained) | 30.93 | 0.938 | 0.078 |
| **LoCoSplat** | **31.51** | **0.942** | **0.074** |

<details>
<summary><strong>12 input views — full comparison</strong></summary>

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
| :--- | ---: | ---: | ---: |
| pixelSplat | OOM | OOM | OOM |
| MVSplat | 26.97 | 0.912 | 0.101 |
| TranSplat | 28.00 | 0.920 | 0.089 |
| DepthSplat | 28.54 | 0.919 | 0.088 |
| GGN | 25.83 | 0.870 | 0.142 |
| AnySplat | 25.95 | 0.844 | 0.118 |
| WorldMirror | 29.56 | 0.921 | 0.101 |
| QuerySplat | 29.60 | 0.909 | 0.114 |
| TokenGS | 30.77 | 0.929 | 0.119 |
| VolSplat (reported) | 29.40 | 0.928 | 0.085 |
| VolSplat (retrained) | 30.86 | 0.939 | 0.077 |
| **LoCoSplat** | **31.47** | **0.942** | **0.073** |

</details>

<details>
<summary><strong>24 input views — full comparison</strong></summary>

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
| :--- | ---: | ---: | ---: |
| pixelSplat | OOM | OOM | OOM |
| MVSplat | 26.23 | 0.903 | 0.108 |
| TranSplat | 26.65 | 0.884 | 0.115 |
| DepthSplat | 26.26 | 0.880 | 0.115 |
| GGN | 23.86 | 0.840 | 0.171 |
| AnySplat | 27.23 | 0.882 | 0.107 |
| WorldMirror | 29.37 | 0.920 | 0.103 |
| QuerySplat | 29.98 | 0.916 | 0.114 |
| TokenGS | **30.72** | 0.929 | 0.121 |
| VolSplat (reported) | 27.21 | 0.896 | 0.111 |
| VolSplat (retrained) | 27.24 | 0.881 | 0.127 |
| VolSplat, D=64 (retrained) | 30.40 | 0.932 | 0.083 |
| **LoCoSplat** | 30.57 | **0.934** | **0.082** |

VolSplat's 24-view drop comes from its plane-sweep candidate count: retrained with our `D=64` it reaches 30.40, 0.17 PSNR below LoCoSplat (paired). TokenGS, whose 262K Gaussians do not grow with the views, is 0.15 higher in PSNR at 24 views but behind in SSIM and LPIPS.

</details>

### Six-View Efficiency

Measured on RTX PRO 6000 with the same timing protocol for all methods. Inference measures images to Gaussians (median over 100 scenes); training uses 4 GPUs with batch 1 per GPU. The deployed LoCoSplat path uses an fp16 CUDA graph.

#### Reconstruction

| Method | PSNR ↑ | Time (ms) ↓ | FPS ↑ | Memory (MB) ↓ |
| :--- | ---: | ---: | ---: | ---: |
| MVSplat | 29.13 | 93.8 | 10.7 | 3,528 |
| DepthSplat | 30.52 | 81.2 | 12.3 | 7,204 |
| QuerySplat | 28.74 | 652.4 | 1.5 | 9,777 |
| TokenGS | 30.52 | 72.8 | 13.7 | 1,239 |
| VolSplat (retrained, fp32) | 30.93 | 137.0 | 7.3 | 7,271 |
| LoCoSplat (fp32) | **31.51** | 56.9 | 17.6 | 3,873 |
| **LoCoSplat (deployed)** | **31.51** | **33.0** | **30.3** | **1,081** |

Memory is peak inference memory; FPS is reconstruction throughput. QuerySplat and TokenGS are released checkpoints in plain fp32. With our `D=64`, VolSplat is only 4–8% faster, leaving LoCoSplat 3.7× (deployed) and 2.2× (fp32) faster at 6 views.

#### Training and Model Size

| Method | Parameters (M) | Train (it/s) ↑ | Train time ↓ |
| :--- | ---: | ---: | ---: |
| MVSplat | 12.0 / 12.0 | 2.92 | ~14.3 h |
| DepthSplat | 120.7 / 120.7 | 2.44 | ~17.1 h |
| VolSplat (retrained, fp32) | 51.4 / 138.0 | 1.18 | ~35.4 h |
| LoCoSplat (fp32) | 12.5 / 99.1 | **3.17** | **~13.2 h** |
| **LoCoSplat (deployed)** | 12.5 / 99.1 | **3.17** | **~13.2 h** |

Parameters are listed as **trainable / total**; training time is wall-clock time.

### Zero-Shot Transfer to ACID

RealEstate10K → ACID, 6 input views.

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
| :--- | ---: | ---: | ---: |
| MVSplat | 30.88 | 0.911 | 0.105 |
| DepthSplat | 31.93 | 0.917 | 0.097 |
| QuerySplat | 28.57 | 0.833 | 0.176 |
| TokenGS | 31.03 | 0.900 | 0.189 |
| VolSplat (reported) | 32.65 | **0.932** | 0.092 |
| VolSplat (retrained) | 32.29 | 0.924 | 0.097 |
| **LoCoSplat** | **33.16** | 0.931 | **0.091** |

### ScanNet Fine-Tuning

6 input views, VolSplat's official 72-sequence index.

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
| :--- | ---: | ---: | ---: |
| FreeSplat | 27.45 | 0.829 | 0.222 |
| WorldMirror | 25.83 | 0.819 | 0.136 |
| VolSplat (reported) | 28.41 | 0.906 | 0.127 |
| VolSplat (retrained) | 28.24 | 0.905 | 0.122 |
| **LoCoSplat** | **29.16** | **0.911** | **0.115** |

## Your Own Scenes

`demo/run_custom_views.py` reconstructs a scene from a folder of posed images (`images/view_*.png` + `cameras.npz` with OpenCV camera-to-world poses and pixel intrinsics), re-renders the inputs, renders a few novel views and exports the Gaussians as a 3DGS `.ply`:

```bash
JAXTYPING_DISABLE=1 python demo/run_custom_views.py \
    --input /path/to/scene --out outputs/scene \
    --ckpt models/locosplat_re10k_6v.ckpt \
    --shape 256 256 --near 0.5 --far 100
```

## Code Map

- `src/model/encoder/encoder_volsplat_ngp.py`: the LoCoSplat encoder (depth prediction, unprojection, base voxelization, two-grid splat / query, pointwise fusion MLP and Gaussian head). `encoder_volsplat.py` is the unchanged VolSplat encoder (sparse 3D U-Net baseline).
- `src/model/encoder/common/multires_grid.py`: dynamic (exact sparse / hashed) multi-resolution grids, used in training.
- `src/model/encoder/common/static_grid.py`: the static-shape 3D stage of the deployed path (sort-based exact voxel group-by, fixed-table splat / query, CUDA-graph capturable).
- `src/model/encoder/unimatch/`: DepthAnything-V2 + UniMatch depth branch (multi-view transformer, plane-sweep cost volume, DPT heads) with the SDPA / fp16 / stream-parallel inference paths; `tritonops/`: the optional fused plane-sweep kernel.
- `config/experiment/locosplat_*.yaml`: the released recipes; `config/model/encoder/volsplat_ngp.yaml` documents every encoder flag.
- `tests/`: unit and parity tests (`python tests/test_multires_grid.py`, `tests/test_static_grid.py`, `tests/test_fine_from_base_levels.py`, `tests/test_infer_speed_parity.py`, `tests/smoke_encoder_ngp.py locosplat_re10k`; most need a GPU).

## Citation

If you find LoCoSplat useful, please cite:

```bibtex
@misc{wang2026locosplatrealtimefeedforward3d,
      title={LoCoSplat: Real-Time Feed-Forward 3D Gaussian Splatting with Minimal 3D Reasoning},
      author={Sinan Wang and Jinjin He and Yuchen Sun and Duowen Chen and Shenyifan Lu and Bo Zhu},
      year={2026},
      eprint={2610.04351},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2610.04351},
}
```

## Acknowledgements

This code base is built on [VolSplat](https://github.com/ziplab/VolSplat), which in turn builds on [DepthSplat](https://github.com/cvg/depthsplat), [MVSplat](https://github.com/donydchen/mvsplat) and [pixelSplat](https://github.com/dcharatan/pixelsplat). We use [UniMatch](https://github.com/autonomousvision/unimatch), [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2), [MinkowskiEngine](https://github.com/NVIDIA/MinkowskiEngine) (a CUDA-12 patched copy is included) and the [modified differentiable Gaussian rasterizer](https://github.com/dcharatan/diff-gaussian-rasterization-modified). The grid design is inspired by [Instant-NGP](https://github.com/NVlabs/instant-ngp). We thank the authors for their excellent work.

## License

MIT, see [LICENSE](LICENSE). Datasets and pretrained third-party weights keep their own licenses.
