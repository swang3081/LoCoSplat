"""Fused plane-sweep correlation (Triton).

Replaces grid_sample -> (ref * warped).sum(C) -> mean(M) with ONE kernel that
bilinearly samples the target features at each (pair, depth, pixel) location
and correlates with the reference features on the fly. The warped
[P, C, D, H, W] feature volume and the elementwise product (2x ~800 MB at the
64-candidate scale) are never materialized; DRAM traffic drops to the source
feature maps (L2-resident) plus the [BV, D, H, W] cost output.

Numerics: matches F.grid_sample(mode="bilinear", padding_mode="zeros",
align_corners=True) followed by sum over channels / sqrt(C) and mean over the
M neighbor pairs, with fp32 accumulation throughout (the eager fp16 path also
accumulates reductions in fp32). Inference-only (no backward).
"""

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - triton missing on some platforms
    _HAS_TRITON = False


def fused_sweep_available() -> bool:
    return _HAS_TRITON and torch.cuda.is_available()


if _HAS_TRITON:

    @triton.jit
    def _sweep_corr_kernel(
        ref_ptr,  # [BV, C, H*W] (dtype of features)
        tgt_ptr,  # [BV*M, C, H*W]
        grid_ptr,  # [BV*M, D, H*W, 2] fp32, normalized [-1, 1]
        out_ptr,  # [BV, D, H*W] fp32
        M: tl.constexpr,
        C: tl.constexpr,
        H: tl.constexpr,
        W: tl.constexpr,
        D: tl.constexpr,
        BLOCK: tl.constexpr,
        CBLK: tl.constexpr,
    ):
        pid_bv = tl.program_id(0)
        pid_d = tl.program_id(1)
        pid_p = tl.program_id(2)

        offs = pid_p * BLOCK + tl.arange(0, BLOCK)  # pixel ids
        pmask = offs < H * W

        acc = tl.zeros((BLOCK,), dtype=tl.float32)

        for m in tl.static_range(M):
            pair = pid_bv * M + m
            gbase = ((pair * D + pid_d) * H * W + offs) * 2
            gx = tl.load(grid_ptr + gbase, mask=pmask, other=-2.0)
            gy = tl.load(grid_ptr + gbase + 1, mask=pmask, other=-2.0)

            # align_corners=True unnormalization
            fx = (gx + 1.0) * 0.5 * (W - 1)
            fy = (gy + 1.0) * 0.5 * (H - 1)
            x0f = tl.floor(fx)
            y0f = tl.floor(fy)
            wx1 = fx - x0f
            wy1 = fy - y0f
            x0 = x0f.to(tl.int32)
            y0 = y0f.to(tl.int32)
            x1 = x0 + 1
            y1 = y0 + 1

            # per-texel validity (zeros padding) + clamped safe addresses
            v00 = (x0 >= 0) & (x0 < W) & (y0 >= 0) & (y0 < H) & pmask
            v01 = (x1 >= 0) & (x1 < W) & (y0 >= 0) & (y0 < H) & pmask
            v10 = (x0 >= 0) & (x0 < W) & (y1 >= 0) & (y1 < H) & pmask
            v11 = (x1 >= 0) & (x1 < W) & (y1 >= 0) & (y1 < H) & pmask
            x0c = tl.minimum(tl.maximum(x0, 0), W - 1)
            x1c = tl.minimum(tl.maximum(x1, 0), W - 1)
            y0c = tl.minimum(tl.maximum(y0, 0), H - 1)
            y1c = tl.minimum(tl.maximum(y1, 0), H - 1)
            i00 = y0c * W + x0c
            i01 = y0c * W + x1c
            i10 = y1c * W + x0c
            i11 = y1c * W + x1c
            w00 = (1.0 - wx1) * (1.0 - wy1)
            w01 = wx1 * (1.0 - wy1)
            w10 = (1.0 - wx1) * wy1
            w11 = wx1 * wy1

            d00 = tl.zeros((BLOCK,), dtype=tl.float32)
            d01 = tl.zeros((BLOCK,), dtype=tl.float32)
            d10 = tl.zeros((BLOCK,), dtype=tl.float32)
            d11 = tl.zeros((BLOCK,), dtype=tl.float32)

            for c0 in range(0, C, CBLK):
                cids = c0 + tl.arange(0, CBLK)
                # ref chunk [CBLK, BLOCK]
                raddr = (pid_bv * C + cids)[:, None] * (H * W) + offs[None, :]
                refv = tl.load(
                    ref_ptr + raddr, mask=pmask[None, :], other=0.0
                ).to(tl.float32)
                tbase = (pair * C + cids)[:, None] * (H * W)
                t00 = tl.load(tgt_ptr + tbase + i00[None, :], mask=v00[None, :], other=0.0).to(tl.float32)
                t01 = tl.load(tgt_ptr + tbase + i01[None, :], mask=v01[None, :], other=0.0).to(tl.float32)
                t10 = tl.load(tgt_ptr + tbase + i10[None, :], mask=v10[None, :], other=0.0).to(tl.float32)
                t11 = tl.load(tgt_ptr + tbase + i11[None, :], mask=v11[None, :], other=0.0).to(tl.float32)
                d00 += tl.sum(refv * t00, axis=0)
                d01 += tl.sum(refv * t01, axis=0)
                d10 += tl.sum(refv * t10, axis=0)
                d11 += tl.sum(refv * t11, axis=0)

            acc += d00 * w00 + d01 * w01 + d10 * w10 + d11 * w11

        obase = (pid_bv * D + pid_d) * H * W + offs
        tl.store(out_ptr + obase, acc, mask=pmask)


def fused_sweep_corr(ref: torch.Tensor, tgt: torch.Tensor, grid: torch.Tensor):
    """ref [BV, C, H, W]; tgt [BV, M, C, H, W] (same dtype as ref);
    grid [BV*M, D, H*W, 2] fp32 (normalized, align_corners convention).
    Returns cost [BV, D, H, W] fp32 = mean_m (ref . bilinear(tgt_m)) / sqrt(C).
    """
    bv, c, h, w = ref.shape
    m = tgt.shape[1]
    d = grid.shape[1]
    ref = ref.contiguous()
    tgt = tgt.reshape(bv * m, c, h, w).contiguous()
    grid = grid.contiguous()
    out = torch.empty(bv, d, h * w, device=ref.device, dtype=torch.float32)

    # swept on H100 (scripts/bench_fused_sweep.py): BLOCK=64/CBLK=16/warps=8
    # wins at both production scales; larger CBLK thrashes registers
    BLOCK = 64
    CBLK = 16
    launch = (bv, d, triton.cdiv(h * w, BLOCK))
    _sweep_corr_kernel[launch](
        ref, tgt, grid, out,
        M=m, C=c, H=h, W=w, D=d, BLOCK=BLOCK, CBLK=CBLK,
        num_warps=8,
    )
    return out.view(bv, d, h, w) * (1.0 / (c ** 0.5) / m)
