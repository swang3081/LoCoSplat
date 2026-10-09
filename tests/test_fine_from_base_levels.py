"""grid_fine_from_base at arbitrary level counts (LoCoSplat scale-range controls).

The fine level derived from the base voxelization (per-voxel mean of the
projected features) must equal the generic nearest splat+query of the same
features at the base voxel size, for any number of coarse levels stacked on
top; the coarse levels themselves are the generic path. Run:

  python tests/test_fine_from_base_levels.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.model.encoder.common.multires_grid import (  # noqa: E402
    level_voxel_sizes,
    multires_splat_query,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _scene(n=60000, b=2, base=0.001):
    torch.manual_seed(0)
    pts = torch.rand(n, 3, device=DEVICE) * 0.3
    bidx = torch.randint(0, b, (n,), device=DEVICE)
    quant = torch.round(pts / base).long()
    key = torch.cat([bidx[:, None], quant], 1)
    uniq, inv, cnt = torch.unique(key, dim=0, return_inverse=True, return_counts=True)
    anchors = torch.zeros(uniq.shape[0], 3, device=DEVICE)
    anchors.scatter_add_(0, inv[:, None].expand(-1, 3), pts)
    anchors = anchors / cnt[:, None].float()
    return pts, bidx, uniq[:, 0], inv, cnt, anchors


def fine_from_base(feats0, inv, cnt):
    q = torch.zeros(cnt.shape[0], feats0.shape[1], device=DEVICE)
    q.scatter_add_(0, inv[:, None].expand(-1, feats0.shape[1]), feats0)
    return q / cnt[:, None].float()


def test_fine_from_base_matches_nearest_splat_for_any_level_count():
    base = 0.001
    pts, bidx, abatch, inv, cnt, anchors = _scene(base=base)
    gfd = 16
    for L in (1, 2, 4, 8, 12):
        sizes = level_voxel_sizes(base, 2.0 if L > 2 else 128.0, L)
        feats = [torch.randn(pts.shape[0], gfd, device=DEVICE) for _ in range(L)]
        ref = multires_splat_query(
            pts, feats, bidx, anchors, abatch, sizes, mode="nearest"
        )
        fine_q = fine_from_base(feats[0], inv, cnt)
        if L > 1:
            coarse_q = multires_splat_query(
                pts, feats[1:], bidx, anchors, abatch, sizes[1:], mode="nearest"
            )
            out = torch.cat([fine_q, coarse_q], -1)
        else:
            out = fine_q
        assert out.shape == (anchors.shape[0], L * gfd), (L, out.shape)
        err = (out - ref).abs().max().item()
        assert err < 1e-4, (L, err)
        print(f"L={L:2d} sizes[-1]={sizes[-1]:.3f} max|fine_from_base - nearest| = {err:.2e}")


if __name__ == "__main__":
    test_fine_from_base_matches_nearest_splat_for_any_level_count()
    print("ok")
