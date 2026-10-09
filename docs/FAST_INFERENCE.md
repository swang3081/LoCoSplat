# Deployed inference path (fp16 + one CUDA graph)

The released checkpoints are trained and, by default, evaluated in plain
fp32 ("fp32 eager"). The paper's real-time numbers come from the deployed
path, which is **checkpoint-compatible and numerically faithful**: on the
official 6-view RealEstate10K index the PSNR / SSIM / LPIPS match fp32 eager
to four decimals. Enable it with these hydra overrides (`FAST=1` in
`scripts/eval_re10k.sh` / `scripts/eval_acid.sh` does exactly this):

```bash
JAXTYPING_DISABLE=1 python -m src.main +experiment=locosplat_re10k mode=test ... \
  model.encoder.encoder_half=true \
  model.encoder.cost_volume_half=true \
  model.encoder.static_3d=true \
  model.encoder.cuda_graph_full=true \
  model.encoder.stream_parallel=true
```

| flag | what it does |
| --- | --- |
| `JAXTYPING_DISABLE=1` (env) | turns off runtime shape/type checking (~9 ms per scene) |
| `encoder_half` | the 2D image side (ViT-B backbone, multi-view transformer, cost-volume U-Net, DPT heads) runs under fp16 autocast; depth values, pose math and the plane-sweep warp stay fp32, as does the whole 3D stage |
| `cost_volume_half` | fp16 plane-sweep cost volume at inference (training stays fp32) |
| `static_3d` | the 3D stage in static shapes: exact sort-based voxel group-by padded to `V*H*W` rows (dead rows get zero opacity and are parked out of view), fixed-table splat / query, pointwise fusion MLP and head. No data-dependent shapes, no host syncs, no MinkowskiEngine at inference. Batch size 1 only |
| `cuda_graph_full` | captures image side + static 3D stage into **one** CUDA graph per input shape and replays it per scene (requires `static_3d`) |
| `stream_parallel` | runs the monocular ViT branch and the DPT feature upsampler on a side CUDA stream, overlapped with the matching / cost-volume chain (event fork/join, math-identical) |

Other inference knobs (all off by default, all checkpoint-compatible):

- `cuda_graph_2d=true`: graph-capture only the 2D image side; the 3D stage
  stays dynamic. Useful when `static_3d` is not applicable (batch > 1).
- `fused_cost_volume=true`: fused Triton plane-sweep correlation
  (`tritonops/fused_sweep_kernel.py`) that never materialises the warped
  volume; saves ~1.6 GB of intermediates, slightly slower on H100. For
  memory-constrained deployment.
- `torch_compile=true`: `torch.compile` the static 2D conv stacks at the
  first forward.

The first scene of a shape triggers warm-up (eager pass + graph capture);
timing scripts discard warm-up scenes (`scripts/bench_speed.py --warmup`).
Paper reference numbers for 6 views (RTX PRO 6000, median over 100 scenes,
encoder = images to Gaussians): fp32 eager 56.9 ms, deployed path 33.0 ms,
peak inference memory 1.08 GB.

The parity tests behind these claims: `tests/test_infer_speed_parity.py`,
`tests/test_static_grid.py`, `tests/test_fused_sweep.py` (GPU required).
