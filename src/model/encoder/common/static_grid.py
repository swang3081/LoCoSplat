"""Static-shape (CUDA-graph capturable) reimplementation of the 3D stage.

Every routine here is numerically equivalent to its dynamic counterpart
(`torch.unique`-based voxelization, `multires_grid._splat_query_level`,
MinkowskiEngine 3^3 sparse convolutions) but produces fixed-size outputs
padded to a capacity known from the input shape (num_voxels <= B*V*H*W), with
no host synchronization and no data-dependent shapes:

- group-by is done with torch.sort + boundary cumsum (same ascending key
  order as torch.unique, so the live prefix matches the dynamic path row for
  row);
- dead (padding) rows are masked: they carry finite values and their
  Gaussians get *exactly zero* opacity, so rendering is unchanged;
- the sparse Gaussian head is evaluated as one dense GEMM against the
  concatenated 27-offset kernel + 27 masked gathers via searchsorted over the
  sorted voxel keys (exact sparse convolution; ME's kernel-offset order is
  calibrated empirically once, from the loaded weights).
"""

import torch
import torch.nn.functional as F
from torch import Tensor

from .multires_grid import (
    _COORD_BITS,
    _corners_and_weights,
    _pack_keys,
    _unpack_keys,
)

_SENTINEL = torch.iinfo(torch.int64).max


def _sorted_groupby(keys: Tensor, capacity: int):
    """Sort-based exact group-by with static shapes.

    Returns (sorted_slot_keys [capacity] — ascending unique keys padded with
    _SENTINEL, seg [n] — segment id of each SORTED element, order [n] — sort
    permutation, inverse [n] — segment id of each ORIGINAL element,
    num_valid [] — tensor scalar). Segment ids equal the row order that
    torch.unique(keys) would produce.
    """
    n = keys.shape[0]
    sorted_keys, order = torch.sort(keys)
    is_new = torch.ones(n, dtype=torch.bool, device=keys.device)
    is_new[1:] = sorted_keys[1:] != sorted_keys[:-1]
    seg = torch.cumsum(is_new.to(torch.long), dim=0) - 1  # [n]
    num_valid = seg[-1] + 1
    inverse = torch.empty_like(seg)
    inverse[order] = seg
    slot_keys = torch.full(
        (capacity,), _SENTINEL, dtype=torch.int64, device=keys.device
    )
    slot_keys.scatter_(0, seg, sorted_keys)  # duplicate writes carry equal values
    return slot_keys, seg, order, inverse, num_valid


def static_voxelize(quantized: Tensor, batch_idx: Tensor):
    """Static-shape equivalent of
    `torch.unique(cat([batch, quantized], 1), dim=0, return_inverse=True,
    return_counts=True)` (via the order-preserving packed keys).

    Returns (slot_keys [N] sorted asc + sentinel tail, unique_coords [N, 4]
    — garbage on dead rows, inverse [N], counts [N] — 0 on dead rows,
    valid [N] bool, num_valid tensor scalar), N = quantized.shape[0].
    """
    n = quantized.shape[0]
    keys = _pack_keys(quantized, batch_idx)
    slot_keys, seg, _, inverse, num_valid = _sorted_groupby(keys, n)
    counts = torch.zeros(n, dtype=torch.long, device=keys.device)
    counts.index_add_(0, seg, torch.ones_like(seg))
    coords, batch = _unpack_keys(slot_keys)
    unique_coords = torch.cat([batch.unsqueeze(1), coords], dim=1)
    valid = torch.arange(n, device=keys.device) < num_valid
    return slot_keys, unique_coords, inverse, counts, valid, num_valid


def static_splat_query_level(
    points: Tensor,
    feats: Tensor,
    batch_idx: Tensor,
    query_points: Tensor,
    query_batch_idx: Tensor,
    voxel_size: float,
    mode: str,
    eps: float = 1e-8,
) -> Tensor:
    """Static-shape equivalent of `multires_grid._splat_query_level` (exact
    backend, mean pooling): weight-normalized mean splat into one level,
    trilinear query renormalized over corners with positive splat mass.
    Queries whose key is absent (or dead padded queries) return zeros.
    """
    n, f_dim = feats.shape
    m = query_points.shape[0]
    device = feats.device

    s_corners, s_weights = _corners_and_weights(points.detach(), voxel_size, mode)
    k = s_corners.shape[1]
    s_keys = _pack_keys(
        s_corners.reshape(-1, 3), batch_idx.repeat_interleave(k)
    )  # [n*k]
    slot_keys, seg, order, _, _ = _sorted_groupby(s_keys, n * k)

    contrib = (feats.unsqueeze(1) * s_weights.unsqueeze(-1)).reshape(-1, f_dim)
    table_f = torch.zeros(n * k, f_dim, device=device, dtype=feats.dtype)
    table_f.index_add_(0, seg, contrib[order])
    table_w = torch.zeros(n * k, device=device, dtype=feats.dtype)
    table_w.index_add_(0, seg, s_weights.reshape(-1)[order])

    q_corners, q_weights = _corners_and_weights(
        query_points.detach(), voxel_size, mode
    )
    k_q = q_corners.shape[1]
    q_keys = _pack_keys(
        q_corners.reshape(-1, 3), query_batch_idx.repeat_interleave(k_q)
    )  # [m*k_q]
    pos = torch.searchsorted(slot_keys, q_keys).clamp_max(n * k - 1)
    tw = table_w.gather(0, pos)
    # occupied = key present with positive splat mass (matches table_w > 0
    # in the dynamic implementation)
    found = (slot_keys.gather(0, pos) == q_keys) & (tw > 0)

    gathered = table_f[pos] / (tw.unsqueeze(-1) + eps)  # normalized cell mean
    gathered = gathered.reshape(m, k_q, f_dim)
    eff_w = q_weights * found.reshape(m, k_q).to(q_weights.dtype)
    out = (gathered * eff_w.unsqueeze(-1)).sum(dim=1)
    return out / (eff_w.sum(dim=1, keepdim=True) + eps)


def static_multires_splat_query(
    points: Tensor,
    feats_per_level: list,
    batch_idx: Tensor,
    query_points: Tensor,
    query_batch_idx: Tensor,
    voxel_sizes: list,
    mode: str | list = "trilinear",
) -> Tensor:
    """Static-shape `multires_splat_query` (exact backend, mean pooling);
    `mode` is one stencil for all levels or one per level."""
    modes = [mode] * len(voxel_sizes) if isinstance(mode, str) else list(mode)
    assert len(modes) == len(voxel_sizes)
    outs = [
        static_splat_query_level(
            points, feats, batch_idx, query_points, query_batch_idx,
            voxel_size, modes[i],
        )
        for i, (feats, voxel_size) in enumerate(zip(feats_per_level, voxel_sizes))
    ]
    return torch.cat(outs, dim=-1)


class StaticSparseHead(torch.nn.Module):
    """Exact, capture-safe evaluation of `SparseGaussianHead` (two 3^3 ME
    sparse convolutions with GELU) on the padded static voxel set.

    conv(x)[u] = sum_k W_k @ x[u + offset_k] over occupied neighbors. The
    input voxel keys are sorted (sentinel tail), so each offset's neighbor is
    one packed-key addition + searchsorted. Weights are taken directly from
    the loaded ME kernels; ME's kernel-row -> offset mapping is calibrated
    empirically once (`calibrate`).
    """

    def __init__(self, me_head):
        super().__init__()
        # plain attribute, NOT a registered submodule: the ME head is already
        # registered on the encoder (avoid duplicating it in the state_dict)
        object.__setattr__(self, "me_head", me_head)
        self._ready = False

    @torch.no_grad()
    def calibrate(self, in_channels: int, device):
        """Identify ME's kernel-row order by probing the loaded conv1 with
        one (center, neighbor) voxel pair per offset, then store both convs'
        weights ordered by our offset enumeration."""
        import MinkowskiEngine as ME

        # the caller may be a CUDA-graph warmup running on a side stream; ME
        # launches on the default stream regardless, so pin the whole probe
        # to the default stream with hard syncs (one-time cost)
        torch.cuda.synchronize(device)
        with torch.cuda.stream(torch.cuda.default_stream(device)):
            self._calibrate_impl(ME, in_channels, device)
        torch.cuda.synchronize(device)

    def _calibrate_impl(self, ME, in_channels: int, device):
        conv1, conv2 = self.me_head.conv1, self.me_head.conv2
        r = torch.arange(-1, 2, device=device)
        offsets = torch.stack(
            torch.meshgrid(r, r, r, indexing="ij"), dim=-1
        ).reshape(-1, 3)  # [27, 3], our enumeration; index 13 = center
        probe = torch.randn(in_channels, device=device)

        coords, feats = [], []
        for i, off in enumerate(offsets):
            coords.append(torch.tensor([i, 0, 0, 0], device=device))
            if bool((off == 0).all()):
                # center offset: a lone voxel carrying the probe (a separate
                # neighbor row would coincide with the center coordinate)
                feats.append(probe)
                continue
            # scene i: center voxel (zero features) + one neighbor at `off`
            feats.append(torch.zeros(in_channels, device=device))
            coords.append(
                torch.cat([torch.tensor([i], device=device), off + 0])
            )
            feats.append(probe)
        st = ME.SparseTensor(
            features=torch.stack(feats),
            coordinates=torch.stack(coords).int(),
            device=device,
        )
        out = conv1(st)
        # response at each scene's center voxel = W_{k(off)} @ probe
        resp = torch.zeros(27, conv1.kernel.shape[-1], device=device)
        oc, of = out.C.long(), out.F
        center_rows = (oc[:, 1:] == 0).all(dim=1)
        resp[oc[center_rows, 0]] = of[center_rows]

        kernel1 = conv1.kernel  # [27, in, out]
        cand = torch.einsum("kio,i->ko", kernel1, probe)  # [27, out]
        # perm[i] = ME kernel row matching OUR offset i
        d = (resp.unsqueeze(1) - cand.unsqueeze(0)).abs().sum(-1)  # [27, 27]
        perm = d.argmin(dim=1)
        # center offset must map to the kernel row ME uses for (0,0,0); the
        # center scene has a single voxel whose only contribution is W_center
        assert perm.unique().numel() == 27, "kernel offset calibration failed"

        self.register_buffer("w1", kernel1[perm].contiguous(), persistent=False)
        self.register_buffer("w2", conv2.kernel[perm].contiguous(), persistent=False)
        # packed-key deltas of our offsets (safe: coords are range-checked)
        deltas = (
            offsets[:, 0] * (1 << (2 * _COORD_BITS))
            + offsets[:, 1] * (1 << _COORD_BITS)
            + offsets[:, 2]
        )
        self.register_buffer("deltas", deltas, persistent=False)
        self.center = 13
        self._ready = True

    def _conv(self, x: Tensor, w: Tensor, slot_keys: Tensor, valid: Tensor):
        n, c_in = x.shape
        c_out = w.shape[-1]
        # one GEMM against all 27 offset kernels: [n, 27, c_out]
        z = (x @ w.permute(1, 0, 2).reshape(c_in, 27 * c_out)).view(n, 27, c_out)
        out = z[:, self.center, :].clone()
        live = valid.unsqueeze(-1)
        for i in range(27):
            if i == self.center:
                continue
            nbr = slot_keys + self.deltas[i]
            pos = torch.searchsorted(slot_keys, nbr).clamp_max(n - 1)
            found = (slot_keys.gather(0, pos) == nbr) & valid
            out += z[pos, i, :] * found.unsqueeze(-1)
        return out * live

    def forward(self, feats: Tensor, slot_keys: Tensor, valid: Tensor):
        assert self._ready, "call calibrate() first"
        x = self._conv(feats, self.w1, slot_keys, valid)
        x = F.gelu(x)
        return self._conv(x, self.w2, slot_keys, valid)
