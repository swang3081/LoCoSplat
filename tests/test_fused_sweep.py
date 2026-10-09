"""Parity test for the fused Triton plane-sweep correlation.

Two comparisons per case:
  1. vs an fp32-exact reference (fp32 grid_sample on upcast features, same
     fp32 grid) — tight tolerance; isolates the kernel's math.
  2. vs the production eager path (which casts the grid to the feature dtype
     before grid_sample) — loose tolerance; the delta there is the eager
     path's own fp16 grid quantization (<0.02 px), which the fused kernel
     does not have.

Run on a GPU machine:  python tests/test_fused_sweep.py
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from einops import rearrange  # noqa: E402

from src.model.encoder.unimatch.fused_sweep import (  # noqa: E402
    fused_sweep_available,
    fused_sweep_corr,
)
from src.model.encoder.unimatch.matching import (  # noqa: E402
    compute_sweep_grid,
    warp_with_pose_depth_candidates,
)

DEVICE = "cuda"


def reference_exact(ref, tgt, grid):
    """fp32 grid_sample on the same fp32 grid: the kernel's exact target."""
    bv, c, h, w = ref.shape
    m = tgt.shape[1]
    d = grid.shape[1]
    warped = F.grid_sample(
        tgt.reshape(bv * m, c, h, w).float(),
        grid.view(bv * m, d * h, w, 2),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    ).view(bv, m, c, d, h, w)
    return ((ref.float().unsqueeze(1).unsqueeze(-3) * warped).sum(2)
            / (c ** 0.5)).mean(1)


def reference_eager(ref, tgt, intrinsics, pose, inv_depth):
    """Mirror of the production eager `_build_cost_volume_impl` math
    (grid cast to feature dtype inside warp_with_pose_depth_candidates)."""
    b, m, c = tgt.shape[:3]
    warped = warp_with_pose_depth_candidates(
        rearrange(tgt, "b v ... -> (b v) ..."),
        rearrange(intrinsics, "b v ... -> (b v) ..."),
        rearrange(pose, "b v ... -> (b v) ..."),
        1.0 / inv_depth,
    )
    warped = rearrange(warped, "(b v) ... -> b v ...", b=b, v=m)
    cost = ((ref.unsqueeze(-3).unsqueeze(1) * warped).sum(2) / (c ** 0.5)).mean(1)
    return cost.float()


def run_case(bv, m, c, h, w, d, dtype):
    torch.manual_seed(0)
    ref = torch.randn(bv, c, h, w, device=DEVICE, dtype=dtype)
    tgt = torch.randn(bv, m, c, h, w, device=DEVICE, dtype=dtype)
    k = torch.tensor(
        [[w * 0.9, 0.0, w / 2], [0.0, h * 0.9, h / 2], [0.0, 0.0, 1.0]],
        device=DEVICE,
    ).expand(bv, m, 3, 3).contiguous()
    pose = torch.eye(4, device=DEVICE).expand(bv, m, 4, 4).contiguous().clone()
    pose[..., :3, 3] = torch.randn(bv, m, 3, device=DEVICE) * 0.1
    inv_depth = torch.rand(bv * m, d, h, w, device=DEVICE) * 1.9 + 0.05

    grid = compute_sweep_grid(
        rearrange(k, "b v ... -> (b v) ..."),
        rearrange(pose, "b v ... -> (b v) ..."),
        1.0 / inv_depth,
    )
    out = fused_sweep_corr(ref, tgt, grid)

    exact = reference_exact(ref, tgt, grid)
    scale = exact.abs().max().item()
    err_exact = (out - exact).abs().max().item() / scale
    assert err_exact < 1e-3, (
        f"{dtype} C={c} {h}x{w} D={d}: vs fp32-exact rel={err_exact:.2e}")

    eager = reference_eager(ref, tgt, k, pose, inv_depth)
    err_eager = (out - eager).abs().max().item() / scale
    # eager quantizes the grid to the feature dtype; fp16 grid => ~0.015 px
    # coordinate noise, so only a loose agreement is expected there
    loose = 3e-2 if dtype == torch.float16 else 1e-3
    assert err_eager < loose, (
        f"{dtype} C={c} {h}x{w} D={d}: vs eager rel={err_eager:.2e}")

    print(f"  fused sweep {str(dtype):14s} C={c:3d} {h}x{w} D={d:3d}: "
          f"vs fp32-exact rel={err_exact:.2e}, vs eager rel={err_eager:.2e}")


if __name__ == "__main__":
    assert fused_sweep_available(), "triton/cuda unavailable"
    torch.backends.cuda.matmul.allow_tf32 = False
    run_case(bv=6, m=2, c=128, h=64, w=64, d=64, dtype=torch.float16)  # scale 0
    run_case(bv=6, m=2, c=64, h=128, w=128, d=16, dtype=torch.float16)  # scale 1
    run_case(bv=2, m=2, c=128, h=64, w=64, d=8, dtype=torch.float32)
    print("FUSED SWEEP PARITY PASSED")
