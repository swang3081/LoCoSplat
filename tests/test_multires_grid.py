"""Sanity tests for src/model/encoder/common/multires_grid.py.

Run:  python -m pytest tests/test_multires_grid.py -q
  or  python tests/test_multires_grid.py
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.model.encoder.common.multires_grid import (  # noqa: E402
    _corners_and_weights,
    _splat_query_level,
    level_voxel_sizes,
    multires_splat_query,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def test_weights_partition_of_unity():
    pts = torch.randn(1000, 3, device=DEVICE) * 5
    for mode in ("trilinear", "nearest"):
        _, w = _corners_and_weights(pts, 0.13, mode)
        assert torch.allclose(w.sum(-1), torch.ones_like(w.sum(-1)), atol=1e-5), mode
        assert (w >= 0).all(), mode


def test_constant_field_reproduced():
    # A constant feature field must be reproduced exactly wherever every
    # queried corner received mass.
    torch.manual_seed(0)
    pts = torch.rand(20000, 3, device=DEVICE)  # dense in the unit cube
    feats = torch.ones(20000, 4, device=DEVICE) * 3.5
    bidx = torch.zeros(20000, dtype=torch.long, device=DEVICE)
    q = torch.rand(500, 3, device=DEVICE) * 0.5 + 0.25  # interior queries
    qb = torch.zeros(500, dtype=torch.long, device=DEVICE)
    out = _splat_query_level(
        pts, feats, bidx, q, qb, 0.05, "trilinear", False, 1 << 19
    )
    assert torch.allclose(out, torch.full_like(out, 3.5), atol=1e-3), out.mean()


def test_linear_field_approximated():
    # Trilinear splat+query of f(p)=p_x should approximate p_x at interior
    # points much better than the voxel size.
    torch.manual_seed(0)
    pts = torch.rand(200000, 3, device=DEVICE)
    feats = pts[:, :1].clone()
    bidx = torch.zeros(len(pts), dtype=torch.long, device=DEVICE)
    q = torch.rand(1000, 3, device=DEVICE) * 0.6 + 0.2
    qb = torch.zeros(len(q), dtype=torch.long, device=DEVICE)
    vs = 0.05
    out = _splat_query_level(pts, feats, bidx, q, qb, vs, "trilinear", False, 1 << 19)
    err = (out.squeeze(-1) - q[:, 0]).abs()
    assert err.mean() < vs / 4, f"mean err {err.mean().item()} vs voxel {vs}"


def test_nearest_matches_voxel_average():
    # nearest mode must reproduce VolSplat's hard voxel average when queried
    # at the voxel centers.
    torch.manual_seed(0)
    pts = torch.rand(5000, 3, device=DEVICE)
    feats = torch.randn(5000, 8, device=DEVICE)
    bidx = torch.zeros(5000, dtype=torch.long, device=DEVICE)
    vs = 0.1
    quant = torch.round(pts / vs).long()
    uniq, inv = torch.unique(quant, dim=0, return_inverse=True)
    ref = torch.zeros(len(uniq), 8, device=DEVICE).index_add(0, inv, feats)
    counts = torch.zeros(len(uniq), device=DEVICE).index_add(
        0, inv, torch.ones(len(pts), device=DEVICE)
    )
    ref = ref / counts.unsqueeze(-1)
    q = uniq.float() * vs  # query exactly at voxel centers
    qb = torch.zeros(len(q), dtype=torch.long, device=DEVICE)
    out = _splat_query_level(pts, feats, bidx, q, qb, vs, "nearest", False, 1 << 19)
    assert torch.allclose(out, ref, atol=1e-4)


def test_hash_matches_exact_when_no_collisions():
    # With a huge table, hashing should almost surely equal the exact grid.
    torch.manual_seed(0)
    pts = torch.rand(3000, 3, device=DEVICE)
    feats = torch.randn(3000, 4, device=DEVICE)
    bidx = torch.zeros(3000, dtype=torch.long, device=DEVICE)
    q = torch.rand(200, 3, device=DEVICE)
    qb = torch.zeros(200, dtype=torch.long, device=DEVICE)
    exact = _splat_query_level(pts, feats, bidx, q, qb, 0.1, "trilinear", False, 0)
    hashed = _splat_query_level(
        pts, feats, bidx, q, qb, 0.1, "trilinear", True, 1 << 24
    )
    assert torch.allclose(exact, hashed, atol=1e-4)


def test_batch_isolation():
    # Two batch elements with different constant fields must not leak.
    pts = torch.rand(2000, 3, device=DEVICE).repeat(2, 1)
    feats = torch.cat(
        [torch.ones(2000, 2, device=DEVICE), -torch.ones(2000, 2, device=DEVICE)]
    )
    bidx = torch.cat(
        [torch.zeros(2000, dtype=torch.long), torch.ones(2000, dtype=torch.long)]
    ).to(DEVICE)
    q = torch.rand(100, 3, device=DEVICE) * 0.5 + 0.25
    out0 = _splat_query_level(
        pts, feats, bidx, q, torch.zeros(100, dtype=torch.long, device=DEVICE),
        0.05, "trilinear", False, 0,
    )
    out1 = _splat_query_level(
        pts, feats, bidx, q, torch.ones(100, dtype=torch.long, device=DEVICE),
        0.05, "trilinear", False, 0,
    )
    assert torch.allclose(out0, torch.ones_like(out0), atol=1e-3)
    assert torch.allclose(out1, -torch.ones_like(out1), atol=1e-3)


def test_multires_shapes_and_grad():
    torch.manual_seed(0)
    n, m, f, levels = 4096, 128, 6, 5
    pts = torch.rand(n, 3, device=DEVICE) * 4
    feats = [
        (torch.randn(n, f, device=DEVICE) * 0.1).requires_grad_(True)
        for _ in range(levels)
    ]
    bidx = torch.zeros(n, dtype=torch.long, device=DEVICE)
    q = torch.rand(m, 3, device=DEVICE) * 4
    qb = torch.zeros(m, dtype=torch.long, device=DEVICE)
    sizes = level_voxel_sizes(0.05, 2.0, levels)
    assert sizes[0] == 0.05 and abs(sizes[-1] - 0.05 * 16) < 1e-9
    for use_hash in (False, True):
        out = multires_splat_query(
            pts, feats, bidx, q, qb, sizes, "trilinear", use_hash, 18
        )
        assert out.shape == (m, f * levels)
        loss = out.square().mean()
        loss.backward()
        for t in feats:
            assert t.grad is not None and torch.isfinite(t.grad).all()
            t.grad = None


def test_negative_coords_and_far_points():
    # Points far from origin / negative coordinates must not crash or alias.
    pts = torch.tensor(
        [[-50.0, 30.0, -70.0], [-50.02, 30.01, -70.01], [80.0, -90.0, 99.0]],
        device=DEVICE,
    )
    feats = torch.tensor([[1.0], [1.0], [5.0]], device=DEVICE)
    bidx = torch.zeros(3, dtype=torch.long, device=DEVICE)
    out = _splat_query_level(
        pts, feats, bidx, pts, bidx, 0.05, "trilinear", False, 0
    )
    assert torch.isfinite(out).all()
    assert (out[:2] - 1.0).abs().max() < 0.2
    assert (out[2] - 5.0).abs().max() < 0.2


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"all {len(fns)} tests passed on {DEVICE}")
