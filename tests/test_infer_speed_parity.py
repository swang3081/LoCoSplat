"""Parity tests for the infer_speed optimizations: every rewritten component
must reproduce the legacy implementation (same math, trained-checkpoint
compatible). Run on a machine with the project venv:

  python tests/test_infer_speed_parity.py
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import src.model.encoder.unimatch.mv_transformer as mvt  # noqa: E402
from src.model.encoder.unimatch.mv_transformer import (  # noqa: E402
    MultiViewFeatureTransformer,
    batch_features_camera_parameters,
    generate_shift_window_attn_mask,
    sdpa_split_window_attention,
    single_head_split_window_attention,
)
from src.model.encoder.unimatch.mv_unimatch import gather_ref_tgt  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _seed():
    torch.manual_seed(1234)


def _make_nn_matrix(b, v, m):
    """[B, V, M+1] neighbor matrix (column 0 = self), as built by the encoder."""
    xyz = torch.randn(b, v, 3, device=DEVICE)
    dist = torch.cdist(xyz, xyz, p=2)
    return torch.argsort(dist)[:, :, : m + 1]


def test_sdpa_window_attention_matches_legacy():
    _seed()
    b, h, w, c, m, splits = 4, 16, 16, 32, 2, 2
    mask = generate_shift_window_attn_mask(
        (h, w), h // splits, w // splits, h // splits // 2, w // splits // 2,
        device=torch.device(DEVICE),
    )
    for cross in (False, True):
        for shift in (False, True):
            q = torch.randn(b, h * w, c, device=DEVICE)
            if cross:
                k = torch.randn(b, m, h * w, c, device=DEVICE)
            else:
                k = torch.randn(b, h * w, c, device=DEVICE)
            v_ = torch.randn_like(k)
            ref = single_head_split_window_attention(
                q, k, v_, num_splits=splits, with_shift=shift, h=h, w=w,
                attn_mask=mask if shift else None,
            )
            out = sdpa_split_window_attention(
                q, k, v_, num_splits=splits, with_shift=shift, h=h, w=w,
                attn_mask=mask if shift else None,
            )
            err = (out - ref).abs().max().item()
            assert err < 1e-4, f"cross={cross} shift={shift}: max|Δ|={err:.2e}"
            print(f"  attention cross={cross} shift={shift}: max|Δ|={err:.2e}")


def test_transformer_fused_matches_legacy():
    _seed()
    for v, use_nn in ((6, True), (3, False)):
        b, c, h, w, m = 2, 32, 16, 16, 2
        t = (
            MultiViewFeatureTransformer(
                num_layers=2, d_model=c, nhead=1, ffn_dim_expansion=2
            )
            .to(DEVICE)
            .eval()
        )
        feats = [torch.randn(b, c, h, w, device=DEVICE) for _ in range(v)]
        nn_matrix = _make_nn_matrix(b, v, m) if use_nn else None

        old_flag = mvt._USE_FUSED_ATTN
        try:
            mvt._USE_FUSED_ATTN = False
            with torch.no_grad():
                ref = t([f.clone() for f in feats], attn_num_splits=2,
                        nn_matrix=nn_matrix)
            mvt._USE_FUSED_ATTN = True
            with torch.no_grad():
                out = t([f.clone() for f in feats], attn_num_splits=2,
                        nn_matrix=nn_matrix)
        finally:
            mvt._USE_FUSED_ATTN = old_flag

        for i, (a, r) in enumerate(zip(out, ref)):
            err = (a - r).abs().max().item()
            assert err < 2e-4, f"v={v} nn={use_nn} view {i}: max|Δ|={err:.2e}"
        print(f"  transformer v={v} nn_matrix={use_nn}: "
              f"max|Δ|={max((a - r).abs().max().item() for a, r in zip(out, ref)):.2e}")


def test_packed_unique_matches_rowwise():
    _seed()
    from src.model.encoder.encoder_volsplat_ngp import _packed_unique_voxels

    n = 20000
    quantized = torch.randint(-80, 80, (n, 3), device=DEVICE)  # many duplicates
    batch_idx = torch.randint(0, 3, (n,), device=DEVICE)
    combined = torch.cat([batch_idx.unsqueeze(1), quantized], dim=1)
    ref_u, ref_inv, ref_cnt = torch.unique(
        combined, dim=0, return_inverse=True, return_counts=True
    )
    res = _packed_unique_voxels(quantized, batch_idx, 3)
    assert res is not None
    u, inv, cnt = res
    assert torch.equal(u, ref_u), "unique coords differ"
    assert torch.equal(inv, ref_inv), "inverse indices differ"
    assert torch.equal(cnt, ref_cnt), "counts differ"

    # out-of-range coordinates must trigger the fallback
    big = torch.tensor([[600000, 0, 0]], device=DEVICE).repeat(4, 1)
    assert _packed_unique_voxels(big, torch.zeros(4, dtype=torch.long, device=DEVICE), 1) is None
    assert _packed_unique_voxels(quantized, batch_idx, 9) is None
    print(f"  packed unique: {u.shape[0]} voxels, exact match + fallbacks OK")


def test_gather_ref_tgt_matches_legacy():
    _seed()
    for v, use_nn in ((6, True), (3, False)):
        b, c, h, w, m = 2, 8, 4, 4, 2
        feats_bv = torch.randn(b * v, c, h, w, device=DEVICE)  # batch-major
        intrinsics = torch.randn(b, v, 3, 3, device=DEVICE)
        extrinsics = torch.randn(b, v, 4, 4, device=DEVICE)
        nn_matrix = _make_nn_matrix(b, v, m) if use_nn else None

        feats_list = list(feats_bv.view(b, v, c, h, w).unbind(1))
        legacy = batch_features_camera_parameters(
            feats_list,
            list(intrinsics.unbind(1)),
            list(extrinsics.unbind(1)),
            nn_matrix=nn_matrix,
        )
        fused = gather_ref_tgt(feats_bv, intrinsics, extrinsics, nn_matrix, b, v)
        names = ["ref_feat", "ref_intr", "ref_extr", "tgt_feat", "tgt_intr", "tgt_extr"]
        for name, a, r in zip(names, fused, legacy):
            assert a.shape == r.shape, f"{name}: shape {a.shape} vs {r.shape}"
            assert torch.equal(a, r), f"{name}: values differ"
        print(f"  gather_ref_tgt v={v} nn_matrix={use_nn}: exact match")


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False  # tight comparisons
    print(f"device: {DEVICE}")
    test_sdpa_window_attention_matches_legacy()
    test_transformer_fused_matches_legacy()
    test_packed_unique_matches_rowwise()
    test_gather_ref_tgt_matches_legacy()
    print("ALL PARITY TESTS PASSED")
