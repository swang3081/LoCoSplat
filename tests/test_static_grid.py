"""Parity tests for the static-shape 3D stage (static_grid.py) against the
dynamic implementations it replaces. Run on a GPU machine with the venv:

  python tests/test_static_grid.py
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model.encoder.common.multires_grid import (  # noqa: E402
    _pack_keys,
    _splat_query_level,
)
from src.model.encoder.common.sparse_net import SparseGaussianHead  # noqa: E402
from src.model.encoder.common.static_grid import (  # noqa: E402
    StaticSparseHead,
    static_splat_query_level,
    static_voxelize,
)

DEVICE = "cuda"


def test_static_voxelize_matches_unique():
    torch.manual_seed(0)
    n = 50000
    quantized = torch.randint(-60, 60, (n, 3), device=DEVICE)
    batch_idx = torch.randint(0, 2, (n,), device=DEVICE)

    combined = torch.cat([batch_idx.unsqueeze(1), quantized], dim=1)
    ref_u, ref_inv, ref_cnt = torch.unique(
        combined, dim=0, return_inverse=True, return_counts=True
    )
    slot_keys, uc, inv, cnt, valid, num_valid = static_voxelize(quantized, batch_idx)
    nv = int(num_valid)
    assert nv == ref_u.shape[0]
    assert torch.equal(uc[:nv], ref_u), "unique coords differ"
    assert torch.equal(inv, ref_inv), "inverse differs"
    assert torch.equal(cnt[:nv], ref_cnt), "counts differ"
    assert bool(valid[:nv].all()) and not bool(valid[nv:].any())
    # slot keys sorted ascending with sentinel tail
    assert bool((slot_keys[1:] >= slot_keys[:-1]).all())
    assert torch.equal(slot_keys[:nv], _pack_keys(ref_u[:, 1:], ref_u[:, 0]))
    print(f"  static_voxelize: {nv} voxels, exact match")


def test_static_splat_query_matches_dynamic():
    torch.manual_seed(1)
    n, m, f = 20000, 4096, 16
    points = torch.randn(n, 3, device=DEVICE) * 0.5
    feats = torch.randn(n, f, device=DEVICE)
    batch_idx = torch.randint(0, 2, (n,), device=DEVICE)
    q_points = torch.randn(m, 3, device=DEVICE) * 0.5
    q_batch = torch.randint(0, 2, (m,), device=DEVICE)
    # include on-gridline points (zero trilinear weights edge case)
    points[:100] = torch.round(points[:100] / 0.1) * 0.1

    for mode in ("trilinear", "nearest"):
        for vs in (0.1, 0.7):
            ref = _splat_query_level(
                points, feats, batch_idx, q_points, q_batch, vs, mode,
                use_hash=False, table_size=0,
            )
            out = static_splat_query_level(
                points, feats, batch_idx, q_points, q_batch, vs, mode
            )
            err = (out - ref).abs().max().item()
            assert err < 1e-4, f"mode={mode} vs={vs}: max|Δ|={err:.2e}"
            print(f"  splat/query mode={mode} voxel={vs}: max|Δ|={err:.2e}")


def test_static_head_matches_me():
    import MinkowskiEngine as ME

    torch.manual_seed(2)
    c_in, c_out = 132, 38
    head = SparseGaussianHead(c_in, c_out).to(DEVICE).eval()

    n = 30000
    quantized = torch.randint(-40, 40, (n, 3), device=DEVICE)
    batch_idx = torch.zeros(n, dtype=torch.long, device=DEVICE)
    slot_keys, uc, inv, cnt, valid, num_valid = static_voxelize(quantized, batch_idx)
    nv = int(num_valid)

    feats = torch.zeros(n, c_in, device=DEVICE)
    feats[:nv] = torch.randn(nv, c_in, device=DEVICE)

    with torch.no_grad():
        st = ME.SparseTensor(
            features=feats[:nv], coordinates=uc[:nv].int(), device=DEVICE
        )
        ref = head(st).F

        sh = StaticSparseHead(head)
        sh.calibrate(c_in, DEVICE)
        out = sh(feats, slot_keys, valid)

    err = (out[:nv] - ref).abs().max().item()
    rel = err / ref.abs().max().item()
    assert rel < 1e-4, f"static head vs ME: max|Δ|={err:.2e} rel={rel:.2e}"
    assert bool((out[nv:] == 0).all()), "dead rows must be zero"
    print(f"  static head vs ME: {nv} voxels, max|Δ|={err:.2e} (rel {rel:.2e})")


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False  # tight comparisons
    test_static_voxelize_matches_unique()
    test_static_splat_query_matches_dynamic()
    test_static_head_matches_me()
    print("ALL STATIC-GRID PARITY TESTS PASSED")
