<p align="center">
  <h1 align="center">LoCoSplat: Real-Time Feed-Forward 3D Gaussian Splatting<br>with Minimal 3D Reasoning</h1>
  <p align="center">
    Sinan Wang*
    ·
    Jinjin He*
    ·
    Yuchen Sun
    ·
    Duowen Chen
    ·
    Shenyifan Lu
    ·
    Bo Zhu
  </p>
  <p align="center">Georgia Institute of Technology &nbsp;&nbsp; (* equal contribution)</p>
  <h3 align="center"><a href="https://arxiv.org/abs/2610.04351">Paper</a> | <a href="https://huggingface.co/swang3081/LoCoSplat">Models</a></h3>
</p>

<p align="center">
  <img src="docs/assets/pipeline.png" alt="LoCoSplat pipeline" width="100%">
</p>

Feed-forward 3D Gaussian Splatting (3DGS) increasingly aggregates multi-view evidence with heavy learned 3D networks. LoCoSplat is motivated by the observation that a Gaussian is a *local* primitive: once depth is predicted, what the 3D stage must add (scale, rotation, opacity) depends on the point cloud around each anchor, the kind of quantity a fixed local average computes for free. Built on this locality, LoCoSplat splats a 16-d linear projection of the point features into a fine and a coarse grid and reads both back at each anchor with a 0.14M-parameter pointwise MLP; with no learned 3D network and no dynamic sparse computation, its whole encoder runs as one fp16 CUDA graph.

On RealEstate10K, LoCoSplat outperforms every prior feed-forward method on PSNR, SSIM and LPIPS at 6, 12 and 24 input views, with a margin that widens as views densify (+3.3 PSNR over VolSplat at 24 views) and grows further under zero-shot transfer to ACID and fine-tuning on ScanNet. It reconstructs a 6-view scene in 33 ms on one NVIDIA RTX PRO 6000 (4.2x faster than VolSplat), trains 2.7x faster and uses 6.7x less inference memory.

## Updates

- **2026-10:** code, configs, evaluation indices and the RealEstate10K checkpoints (6 / 12 / 24 views) released.
- **2026-10-03:** paper released on [arXiv](https://arxiv.org/abs/2610.04351).

## Installation

Developed and tested with **PyTorch 2.8.0 + CUDA 12.8, Python 3.12** on H100 (sm_90) and RTX PRO 6000 Blackwell (sm_120). The original VolSplat stack (PyTorch 2.4.0 / CUDA 12.1 / Python 3.10) also works.

```bash
conda create -n locosplat python=3.12
conda activate locosplat

# PyTorch (pick the wheel matching your CUDA toolkit)
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt        # also builds diff-gaussian-rasterization (needs nvcc)

# MinkowskiEngine (sparse convolutions; used by the VolSplat baseline and by
# LoCoSplat's training path). A CUDA-12-compatible copy is included in-tree.
conda install -c conda-forge openblas
pip install ninja
cd MinkowskiEngine && python setup.py install && cd ..
```

Notes
- Set `TORCH_CUDA_ARCH_LIST` (e.g. `"9.0;12.0"`) before building the two CUDA extensions if your deployment GPU differs from the build machine; a build without a matching arch fails silently (the rasterizer then reports an absurd out-of-memory error).
- `xformers` is optional. If it is not installed, the SDPA fallback is used automatically (math-identical); you can also force it with `XFORMERS_DISABLED=1`.
- `JAXTYPING_DISABLE=1` turns off runtime shape checking (about 9 ms per scene at inference); the evaluation scripts set it.

## Model Zoo

RealEstate10K, 256x256, 150k steps, 4 GPUs x batch 1 (VolSplat's official recipe). Weights only (optimizer states stripped), 397 MB each; sha256 in [`models/README.md`](models/README.md). Place them in `./models` (or `hf download swang3081/LoCoSplat --local-dir models`).

| Model | Trained with | PSNR / SSIM / LPIPS (official index) | Download |
| --- | --- | --- | --- |
| `locosplat_re10k_6v.ckpt`  | 6 views  | 31.51 / 0.942 / 0.074 | [download](https://huggingface.co/swang3081/LoCoSplat/resolve/main/locosplat_re10k_6v.ckpt) |
| `locosplat_re10k_12v.ckpt` | 12 views | 31.47 / 0.942 / 0.073 | [download](https://huggingface.co/swang3081/LoCoSplat/resolve/main/locosplat_re10k_12v.ckpt) |
| `locosplat_re10k_24v.ckpt` | 24 views | 30.57 / 0.934 / 0.082 | [download](https://huggingface.co/swang3081/LoCoSplat/resolve/main/locosplat_re10k_24v.ckpt) |

The 6-view checkpoint is also the model evaluated zero-shot on ACID and the initialisation of the ScanNet fine-tuning.

## Datasets

### RealEstate10K / ACID

We use the preprocessed `.torch` chunks of [pixelSplat](https://github.com/dcharatan/pixelsplat) / [VolSplat](https://github.com/ziplab/VolSplat). VolSplat hosts them on Hugging Face: [RE10K](https://huggingface.co/datasets/lhmd/re10k_torch) and [ACID](https://huggingface.co/datasets/lhmd/acid_torch). Place (or symlink) them as

```
datasets/re10k/{train,test}/*.torch + index.json
datasets/acid/{train,test}/*.torch + index.json
```

or pass `dataset.roots=[/path/to/re10k]` to any command. Evaluation indices are in `assets/`: VolSplat's official 6-view RE10K / ACID / ScanNet indices and the 12- and 24-view RE10K indices (`re10k_ctx_{12,24}v_tgt_8v_n50.json`: the same 20-50-frame context span as the 6-view index, densified with more context views, 8 target views).

### ScanNet

We follow [FreeSplat](https://github.com/wangys16/FreeSplat) / VolSplat: FreeSplat's preprocessed ScanNet at 256x256, expected under `datasets/scannet` (`train/`, `test/`, `*_idx.txt`). ScanNet's terms of use apply.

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

# ScanNet (official 72-sequence index) with a fine-tuned checkpoint
scripts/eval_scannet.sh outputs/locosplat_scannet_ft/checkpoints/<ckpt>
```

Extra hydra overrides pass through, e.g. `test.save_image=true test.save_gt_image=true` to dump renders, or `dataset.roots=[/data/re10k]`.

Pure inference speed under the paper's protocol (median over 100 scenes, encoder and 8-view render timed separately):

```bash
JAXTYPING_DISABLE=1 python scripts/bench_speed.py --views 6 --ckpt models/locosplat_re10k_6v.ckpt            # fp32
JAXTYPING_DISABLE=1 python scripts/bench_speed.py --views 6 --ckpt models/locosplat_re10k_6v.ckpt \
    model.encoder.encoder_half=true model.encoder.cost_volume_half=true \
    model.encoder.static_3d=true model.encoder.cuda_graph_full=true model.encoder.stream_parallel=true  # deployed
```

## Training

Download the two pretrained depth networks (UniMatch GMFlow, Depth Anything V2 ViT-B):

```bash
scripts/download_pretrained.sh
```

### RealEstate10K

VolSplat's official protocol: 256x256, batch 1 per GPU, 150k steps, fp32, AdamW + one-cycle schedule (lr 2e-4, 2e-6 for the monocular backbone), MSE + LPIPS + intermediate depth supervision. The paper uses 4 GPUs (global batch 4); the script uses every visible GPU.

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

## Results

RealEstate10K (VolSplat's official indices, 8 target views per scene). pixelSplat to GGN are VolSplat's retrainings; VolSplat (retrained) follows its own official protocol in this code base; AnySplat and WorldMirror are pose-free released checkpoints run with ground-truth cameras.

| Method | 6v PSNR | SSIM | LPIPS | 12v PSNR | SSIM | LPIPS | 24v PSNR | SSIM | LPIPS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pixelSplat | 28.95 | 0.900 | 0.163 | OOM | OOM | OOM | OOM | OOM | OOM |
| MVSplat | 29.13 | 0.924 | 0.091 | 26.97 | 0.912 | 0.101 | 26.23 | 0.903 | 0.108 |
| TranSplat | 29.62 | 0.928 | 0.084 | 28.00 | 0.920 | 0.089 | 26.65 | 0.884 | 0.115 |
| DepthSplat | 30.52 | 0.931 | 0.079 | 28.54 | 0.919 | 0.088 | 26.26 | 0.880 | 0.115 |
| GGN | 26.68 | 0.879 | 0.133 | 25.83 | 0.870 | 0.142 | 23.86 | 0.840 | 0.171 |
| AnySplat | 25.37 | 0.811 | 0.140 | 25.55 | 0.815 | 0.136 | 27.23 | 0.882 | 0.107 |
| WorldMirror | 29.20 | 0.914 | 0.106 | 29.56 | 0.921 | 0.101 | 29.37 | 0.920 | 0.103 |
| VolSplat (reported) | 31.30 | 0.941 | 0.075 | 29.40 | 0.928 | 0.085 | 27.21 | 0.896 | 0.111 |
| VolSplat (retrained) | 30.93 | 0.938 | 0.078 | 30.86 | 0.939 | 0.077 | 27.24 | 0.881 | 0.127 |
| **LoCoSplat** | **31.51** | **0.942** | **0.074** | **31.47** | **0.942** | **0.073** | **30.57** | **0.934** | **0.082** |

Six-view efficiency (RTX PRO 6000, same timing protocol for all methods; inference = images to Gaussians, median over 100 scenes; training on 4 GPUs, batch 1 per GPU):

| Method | PSNR | Params train. / total | Inference (ms) | Recon. FPS | Peak inference mem (MB) | Train (it/s) | Train wall-clock |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MVSplat | 29.13 | 12.0 / 12.0 M | 93.8 | 10.7 | 3,528 | 2.92 | ~14.3 h |
| DepthSplat | 30.52 | 120.7 / 120.7 M | 81.2 | 12.3 | 7,204 | 2.44 | ~17.1 h |
| VolSplat (retrained), fp32 | 30.93 | 51.4 / 138.0 M | 137.0 | 7.3 | 7,271 | 1.18 | ~35.4 h |
| LoCoSplat, plain fp32 | **31.51** | 12.5 / 99.1 M | 56.9 | 17.6 | 3,873 | **3.17** | **~13.2 h** |
| **LoCoSplat, deployed (fp16 CUDA graph)** | **31.51** | 12.5 / 99.1 M | **33.0** | **30.3** | **1,081** | **3.17** | **~13.2 h** |

Zero-shot RealEstate10K to ACID (6 views) and ScanNet fine-tuning (6 views, VolSplat's 72-sequence index):

| Method | ACID PSNR | SSIM | LPIPS | | Method | ScanNet PSNR | SSIM | LPIPS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MVSplat | 30.88 | 0.911 | 0.105 | | FreeSplat | 27.45 | 0.829 | 0.222 |
| DepthSplat | 31.93 | 0.917 | 0.097 | | WorldMirror | 25.83 | 0.819 | 0.136 |
| VolSplat (reported) | 32.65 | **0.932** | 0.092 | | VolSplat (reported) | 28.41 | 0.906 | 0.127 |
| VolSplat (retrained) | 32.29 | 0.924 | 0.097 | | VolSplat (retrained) | 28.24 | 0.905 | 0.122 |
| **LoCoSplat** | **33.16** | 0.931 | **0.091** | | **LoCoSplat** | **29.16** | **0.911** | **0.115** |

## Your own scenes

`demo/run_custom_views.py` reconstructs a scene from a folder of posed images (`images/view_*.png` + `cameras.npz` with OpenCV camera-to-world poses and pixel intrinsics), re-renders the inputs, renders a few novel views and exports the Gaussians as a 3DGS `.ply`:

```bash
JAXTYPING_DISABLE=1 python demo/run_custom_views.py --input /path/to/scene --out outputs/scene \
    --ckpt models/locosplat_re10k_6v.ckpt --shape 256 256 --near 0.5 --far 100
```

## Code map

- `src/model/encoder/encoder_volsplat_ngp.py`: the LoCoSplat encoder (depth prediction, unprojection, base voxelization, two-grid splat / query, pointwise fusion MLP and Gaussian head). `encoder_volsplat.py` is the unchanged VolSplat encoder (sparse 3D U-Net baseline).
- `src/model/encoder/common/multires_grid.py`: dynamic (exact sparse / hashed) multi-resolution grids, used in training.
- `src/model/encoder/common/static_grid.py`: the static-shape 3D stage of the deployed path (sort-based exact voxel group-by, fixed-table splat / query, CUDA-graph capturable).
- `src/model/encoder/unimatch/`: DepthAnything-V2 + UniMatch depth branch (multi-view transformer, plane-sweep cost volume, DPT heads) with the SDPA / fp16 / stream-parallel inference paths; `tritonops/`: the optional fused plane-sweep kernel.
- `config/experiment/locosplat_*.yaml`: the released recipes; `config/model/encoder/volsplat_ngp.yaml` documents every encoder flag.
- `tests/`: unit and parity tests (`python tests/test_multires_grid.py`, `tests/test_static_grid.py`, `tests/test_fine_from_base_levels.py`, `tests/test_infer_speed_parity.py`, `tests/smoke_encoder_ngp.py locosplat_re10k`; most need a GPU).

## Citation

If you find LoCoSplat useful, please cite:

```bibtex
@article{wang2026locosplat,
  title   = {LoCoSplat: Real-Time Feed-Forward 3D Gaussian Splatting with Minimal 3D Reasoning},
  author  = {Wang, Sinan and He, Jinjin and Sun, Yuchen and Chen, Duowen and Lu, Shenyifan and Zhu, Bo},
  journal = {arXiv preprint arXiv:2610.04351},
  year    = {2026}
}
```

## Acknowledgements

This code base is built on [VolSplat](https://github.com/ziplab/VolSplat), which in turn builds on [DepthSplat](https://github.com/cvg/depthsplat), [MVSplat](https://github.com/donydchen/mvsplat) and [pixelSplat](https://github.com/dcharatan/pixelsplat). We use [UniMatch](https://github.com/autonomousvision/unimatch), [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2), [MinkowskiEngine](https://github.com/NVIDIA/MinkowskiEngine) (a CUDA-12 patched copy is included) and the [modified differentiable Gaussian rasterizer](https://github.com/dcharatan/diff-gaussian-rasterization-modified). The grid design is inspired by [Instant-NGP](https://github.com/NVlabs/instant-ngp). We thank the authors for their excellent work.

## License

MIT, see [LICENSE](LICENSE). Datasets and pretrained third-party weights keep their own licenses.
