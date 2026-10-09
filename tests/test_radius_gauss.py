"""Correctness of radius_gauss_query (and the point_mean/tri_mean reuse of
radius_mean_query) against brute-force dense references with the same
bucket-quantized ball/weight definition. Run:
  python -m pytest tests/test_radius_gauss.py -q
"""

import torch

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.model.encoder.common.multires_grid import (
    radius_gauss_query,
    radius_mean_query,
)


def _brute_force(points, feats, batch, radius, bin_size, sigma=None):
    """Dense reference: per-sample weight from its OWN bucket center's
    distance to the query, zero outside the quantized ball or across scenes."""
    n = points.shape[0]
    centers = torch.round(points / bin_size) * bin_size  # [N, 3]
    d2 = (centers.unsqueeze(0) - points.unsqueeze(1)).square().sum(-1)  # [Q, N]
    mask = (d2 <= radius * radius) & (batch.unsqueeze(0) == batch.unsqueeze(1))
    w = torch.ones_like(d2) if sigma is None else torch.exp(-d2 / (2 * sigma**2))
    w = w * mask
    out = w @ feats / (w.sum(-1, keepdim=True) + 1e-8)
    return out


def _random_case(seed, n=2000, b=2, f_dim=7):
    g = torch.Generator().manual_seed(seed)
    points = torch.rand(n, 3, generator=g) * 2.0 - 1.0
    feats = torch.randn(n, f_dim, generator=g)
    batch = torch.randint(0, b, (n,), generator=g)
    return points, feats, batch.long()


def test_gauss_matches_brute_force():
    for seed in (0, 1):
        points, feats, batch = _random_case(seed)
        r, bin_size, sigma = 0.1, 0.05, 0.05
        out = radius_gauss_query(
            points, feats, batch, points, batch,
            radius=r, bin_size=bin_size, sigma=sigma,
        )
        ref = _brute_force(points, feats, batch, r, bin_size, sigma=sigma)
        assert torch.allclose(out, ref, atol=1e-4), (out - ref).abs().max()


def test_mean_matches_brute_force():
    points, feats, batch = _random_case(2)
    r, bin_size = 0.1, 0.05
    out = radius_mean_query(
        points, feats, batch, points, batch, radius=r, bin_size=bin_size
    )
    ref = _brute_force(points, feats, batch, r, bin_size, sigma=None)
    assert torch.allclose(out, ref, atol=1e-4), (out - ref).abs().max()


def test_gauss_large_sigma_equals_mean():
    points, feats, batch = _random_case(3)
    r, bin_size = 0.1, 0.05
    mean = radius_mean_query(
        points, feats, batch, points, batch, radius=r, bin_size=bin_size
    )
    gauss = radius_gauss_query(
        points, feats, batch, points, batch,
        radius=r, bin_size=bin_size, sigma=1e6,
    )
    assert torch.allclose(mean, gauss, atol=1e-4)


def test_gauss_gradient_flows():
    points, feats, batch = _random_case(4, n=500)
    feats.requires_grad_(True)
    out = radius_gauss_query(
        points, feats, batch, points, batch,
        radius=0.1, bin_size=0.05, sigma=0.05,
    )
    out.sum().backward()
    assert feats.grad is not None and torch.isfinite(feats.grad).all()
    assert feats.grad.abs().sum() > 0
