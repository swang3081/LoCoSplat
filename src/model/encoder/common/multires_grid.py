"""Scene-conditioned multi-resolution sparse feature grids (Instant-NGP style).

Unlike Instant-NGP, the grids store no learned scene content: on every forward
pass, per-point features (derived from the current input images) are splatted
into L grid levels with geometrically increasing voxel sizes, then queried by
trilinear interpolation at arbitrary 3D locations. Only the modules that
produce/consume the features are learned, so the representation generalizes
across scenes (feed-forward).

Two storage backends per level:
  * exact sparse: occupied cells are found with `torch.unique` over packed
    integer keys (no collisions),
  * hashed: a fixed-size table indexed by the Instant-NGP spatial hash
    (collisions merge features, as in NGP).
"""

import torch
from torch import Tensor

# Instant-NGP spatial hash primes (pi1 = 1 is replaced so that batched scenes
# hash independently); the 4th prime mixes in the batch index.
_PRIMES = (73856093, 19349663, 83492791, 2654435761)

# Packing layout for exact keys: 4 bits batch | 3 x 20 bits coordinates.
_COORD_BITS = 20
_COORD_OFFSET = 1 << (_COORD_BITS - 1)
_MAX_BATCH = 1 << 4


_CORNER_CACHE: dict = {}
_NEIGHBOR_CACHE: dict = {}


def _corner_offsets(device) -> Tensor:
    """[8, 3] binary corner offsets of a grid cell (cached per device: no
    per-call host->device copy, CUDA-graph capturable)."""
    t = _CORNER_CACHE.get(device)
    if t is None:
        t = torch.tensor(
            [[i >> 2 & 1, i >> 1 & 1, i & 1] for i in range(8)],
            device=device,
            dtype=torch.long,
        )
        _CORNER_CACHE[device] = t
    return t


def _neighbor_offsets(device) -> Tensor:
    """[27, 3] offsets of the 3x3x3 cell neighborhood (cached per device)."""
    t = _NEIGHBOR_CACHE.get(device)
    if t is None:
        r = torch.arange(-1, 2, device=device)
        t = torch.stack(
            torch.meshgrid(r, r, r, indexing="ij"), dim=-1
        ).reshape(-1, 3)
        _NEIGHBOR_CACHE[device] = t
    return t


@torch.no_grad()
def _corners_and_weights(points: Tensor, voxel_size: float, mode: str):
    """Grid cells touched by each point and their interpolation weights.

    points: [N, 3] world coordinates.
    Returns corners [N, K, 3] (long) and weights [N, K] with K = 8 for
    trilinear mode, K = 1 for nearest mode. Grid cell centers sit at integer
    multiples of `voxel_size`, matching VolSplat's `round(p / voxel_size)`
    quantization (nearest mode reproduces it exactly).
    """
    u = points / voxel_size
    if mode == "nearest":
        corners = torch.round(u).long().unsqueeze(1)  # [N, 1, 3]
        weights = torch.ones(
            points.shape[0], 1, device=points.device, dtype=points.dtype
        )
        return corners, weights
    if mode != "trilinear":
        raise ValueError(f"unknown splat mode: {mode}")
    i0 = torch.floor(u).long()  # [N, 3]
    frac = (u - i0).to(points.dtype)  # [N, 3] in [0, 1)
    offs = _corner_offsets(points.device)  # [8, 3]
    corners = i0.unsqueeze(1) + offs.unsqueeze(0)  # [N, 8, 3]
    # weight = prod_d (1 - frac_d) if off_d == 0 else frac_d
    w = torch.where(offs.unsqueeze(0).bool(), frac.unsqueeze(1), 1.0 - frac.unsqueeze(1))
    weights = w.prod(dim=-1)  # [N, 8]
    return corners, weights


@torch.no_grad()
def _pack_keys(corners: Tensor, batch_idx: Tensor) -> Tensor:
    """Pack (batch, i, j, k) into unique int64 keys. corners: [M, 3], batch_idx: [M]."""
    c = torch.clamp(
        corners + _COORD_OFFSET, 0, (1 << _COORD_BITS) - 1
    )  # [M, 3] in [0, 2^20)
    key = (
        (batch_idx.long() << (3 * _COORD_BITS))
        | (c[:, 0] << (2 * _COORD_BITS))
        | (c[:, 1] << _COORD_BITS)
        | c[:, 2]
    )
    return key


@torch.no_grad()
def _hash_keys(corners: Tensor, batch_idx: Tensor, table_size: int) -> Tensor:
    """Instant-NGP spatial hash of (batch, i, j, k). corners: [M, 3]."""
    h = (
        (corners[:, 0] * _PRIMES[0])
        ^ (corners[:, 1] * _PRIMES[1])
        ^ (corners[:, 2] * _PRIMES[2])
        ^ (batch_idx.long() * _PRIMES[3])
    )
    return h & (table_size - 1)


def _splat_query_level(
    points: Tensor,
    feats: Tensor,
    batch_idx: Tensor,
    query_points: Tensor,
    query_batch_idx: Tensor,
    voxel_size: float,
    mode: str,
    use_hash: bool,
    table_size: int,
    eps: float = 1e-8,
    point_weights: Tensor = None,
    table_proj=None,
    neighbor_agg=None,
) -> Tensor:
    """Splat point features into one grid level and query it.

    points [N, 3], feats [N, F], batch_idx [N]; query_points [M, 3],
    query_batch_idx [M]. Returns queried features [M, F]. Cells receive the
    weight-normalized average of the features splatted into them (the
    trilinear generalization of VolSplat's per-voxel mean). Queries are
    renormalized over *occupied* corners, so a constant field is reproduced
    exactly wherever at least one corner received mass; queries whose corners
    are all empty return zeros.

    Coarse-aggregation variants (see docs/EXPERIMENT_NGP.md):
      * point_weights [N] > 0: per-point weights multiplied into the splat
        weights, so cells hold a weighted (instead of plain) average;
        gradients flow through them if they require grad.
      * table_proj: module [num_cells, 2F] -> [num_cells, F]; the cell
        feature becomes table_proj(cat(mean, variance)) of what was splatted.
      * neighbor_agg: module [.., F+3] -> [.., 1]; queries aggregate the
        3x3x3 cell neighborhood around the query's nearest cell with a
        masked softmax over neighbor_agg(cell feature, relative offset),
        replacing trilinear corner interpolation.
    """
    n, f_dim = feats.shape
    m = query_points.shape[0]
    device = feats.device

    s_corners, s_weights = _corners_and_weights(points.detach(), voxel_size, mode)
    if neighbor_agg is None:
        q_corners, q_weights = _corners_and_weights(query_points.detach(), voxel_size, mode)
    else:
        with torch.no_grad():
            u_q = query_points.detach() / voxel_size
            q_corners = torch.round(u_q).long().unsqueeze(1) + _neighbor_offsets(
                device
            ).unsqueeze(0)  # [M, 27, 3]
        q_weights = None
    k_s, k_q = s_corners.shape[1], q_corners.shape[1]

    with torch.no_grad():
        s_batch = batch_idx.repeat_interleave(k_s)
        q_batch = query_batch_idx.repeat_interleave(k_q)
        if use_hash:
            s_idx = _hash_keys(s_corners.reshape(-1, 3), s_batch, table_size)
            q_idx = _hash_keys(q_corners.reshape(-1, 3), q_batch, table_size)
            num_cells = table_size
        else:
            s_keys = _pack_keys(s_corners.reshape(-1, 3), s_batch)
            q_keys = _pack_keys(q_corners.reshape(-1, 3), q_batch)
            uniq, inverse = torch.unique(
                torch.cat([s_keys, q_keys]), return_inverse=True
            )
            s_idx, q_idx = inverse[: s_keys.shape[0]], inverse[s_keys.shape[0]:]
            num_cells = uniq.shape[0]

    # Accumulate weighted features and weights, then normalize (weighted mean).
    s_w = s_weights
    if point_weights is not None:
        s_w = s_weights * point_weights.unsqueeze(1)  # [N, K]
    contrib = feats.unsqueeze(1) * s_w.unsqueeze(-1)  # [N, K, F]
    table_f = torch.zeros(num_cells, f_dim, device=device, dtype=feats.dtype)
    table_f = table_f.index_add(0, s_idx, contrib.reshape(-1, f_dim))
    table_w = torch.zeros(num_cells, device=device, dtype=feats.dtype)
    table_w = table_w.index_add(0, s_idx, s_w.reshape(-1))
    table_f = table_f / (table_w.unsqueeze(-1) + eps)

    if table_proj is not None:
        contrib2 = feats.square().unsqueeze(1) * s_w.unsqueeze(-1)  # [N, K, F]
        table_f2 = torch.zeros(num_cells, f_dim, device=device, dtype=feats.dtype)
        table_f2 = table_f2.index_add(0, s_idx, contrib2.reshape(-1, f_dim))
        table_f2 = table_f2 / (table_w.unsqueeze(-1) + eps)
        var = (table_f2 - table_f.square()).clamp_min(0.0)
        table_f = table_proj(torch.cat([table_f, var], dim=-1))

    gathered = table_f[q_idx].reshape(m, k_q, f_dim)  # [M, K, F]
    occupied_mask = (table_w > 0)[q_idx].reshape(m, k_q)

    if neighbor_agg is not None:
        # Masked softmax over occupied neighbors; all-empty queries -> zeros.
        rel = (q_corners.to(feats.dtype) - u_q.to(feats.dtype).unsqueeze(1))  # [M, 27, 3]
        logits = neighbor_agg(torch.cat([gathered, rel], dim=-1)).squeeze(-1)
        logits = logits.masked_fill(~occupied_mask, -1e4)
        w = torch.softmax(logits, dim=1) * occupied_mask.to(feats.dtype)
        w = w / (w.sum(dim=1, keepdim=True) + eps)
        return (gathered * w.unsqueeze(-1)).sum(dim=1)

    # Interpolate at query locations, renormalizing over occupied corners.
    eff_w = q_weights * occupied_mask.to(q_weights.dtype)  # [M, K]
    out = (gathered * eff_w.unsqueeze(-1)).sum(dim=1)
    out = out / (eff_w.sum(dim=1, keepdim=True) + eps)
    return out


def multires_splat_query(
    points: Tensor,
    feats_per_level: list[Tensor],
    batch_idx: Tensor,
    query_points: Tensor,
    query_batch_idx: Tensor,
    voxel_sizes: list[float],
    mode: str | list[str] = "trilinear",
    use_hash: bool = False,
    hashmap_size_log2: int = 19,
    level_extras: list | None = None,
) -> Tensor:
    """Build all grid levels from the input points and query them.

    feats_per_level: one [N, F_l] tensor per level (features may be shared).
    mode: splat/query stencil ("trilinear" | "nearest"), one string for all
    levels or one per level.
    level_extras: optional per-level dict of `_splat_query_level` extras
    (point_weights / table_proj / neighbor_agg), empty dict for defaults.
    Returns [M, sum_l F_l]: per-query concatenation over levels (fine→coarse
    in the order of `voxel_sizes`).
    """
    assert len(feats_per_level) == len(voxel_sizes)
    assert int(batch_idx.max().item()) < _MAX_BATCH if batch_idx.numel() else True
    if level_extras is not None:
        assert len(level_extras) == len(voxel_sizes)
    table_size = 1 << hashmap_size_log2
    modes = [mode] * len(voxel_sizes) if isinstance(mode, str) else list(mode)
    assert len(modes) == len(voxel_sizes)
    outs = [
        _splat_query_level(
            points,
            feats,
            batch_idx,
            query_points,
            query_batch_idx,
            voxel_size,
            modes[i],
            use_hash,
            table_size,
            **(level_extras[i] if level_extras is not None else {}),
        )
        for i, (feats, voxel_size) in enumerate(zip(feats_per_level, voxel_sizes))
    ]
    return torch.cat(outs, dim=-1)


# ---------------------------------------------------------------------------
# Coarse-source ablation utilities (docs/EXPERIMENT_NGP.md): derive the coarse
# context field from the already-built fine grid (pool / smooth / radius mean)
# instead of re-splatting points, or splat geometric statistics. All exact
# (unhashed); table keys are the sorted output of torch.unique, so lookups use
# searchsorted.
# ---------------------------------------------------------------------------


@torch.no_grad()
def _unpack_keys(keys: Tensor):
    """Inverse of `_pack_keys`: [C] int64 -> (corners [C, 3] long, batch [C])."""
    mask = (1 << _COORD_BITS) - 1
    c2 = (keys & mask) - _COORD_OFFSET
    c1 = ((keys >> _COORD_BITS) & mask) - _COORD_OFFSET
    c0 = ((keys >> (2 * _COORD_BITS)) & mask) - _COORD_OFFSET
    return torch.stack([c0, c1, c2], dim=-1), keys >> (3 * _COORD_BITS)


@torch.no_grad()
def _lookup(table_keys: Tensor, query_keys: Tensor):
    """Exact lookup of query_keys in sorted table_keys -> (index, found)."""
    idx = torch.searchsorted(table_keys, query_keys)
    idx = idx.clamp_max(table_keys.shape[0] - 1)
    return idx, table_keys[idx] == query_keys


def build_level_table(
    points: Tensor,
    feats: Tensor,
    batch_idx: Tensor,
    voxel_size: float,
    mode: str,
    eps: float = 1e-8,
):
    """Splat features into one exact-sparse level and return the table itself.

    Same accumulation as `_splat_query_level` (weight-normalized mean per
    cell). Returns (keys [C] sorted int64, cell_feats [C, F], cell_mass [C]);
    cell centers/batch are recovered with `table_cell_centers`.
    """
    n, f_dim = feats.shape
    s_corners, s_weights = _corners_and_weights(points.detach(), voxel_size, mode)
    k = s_corners.shape[1]
    with torch.no_grad():
        s_batch = batch_idx.repeat_interleave(k)
        s_keys = _pack_keys(s_corners.reshape(-1, 3), s_batch)
        keys, s_idx = torch.unique(s_keys, return_inverse=True)
    num_cells = keys.shape[0]
    contrib = feats.unsqueeze(1) * s_weights.unsqueeze(-1)  # [N, K, F]
    cell_feats = torch.zeros(num_cells, f_dim, device=feats.device, dtype=feats.dtype)
    cell_feats = cell_feats.index_add(0, s_idx, contrib.reshape(-1, f_dim))
    cell_mass = torch.zeros(num_cells, device=feats.device, dtype=feats.dtype)
    cell_mass = cell_mass.index_add(0, s_idx, s_weights.reshape(-1))
    cell_feats = cell_feats / (cell_mass.unsqueeze(-1) + eps)
    return keys, cell_feats, cell_mass


@torch.no_grad()
def table_cell_centers(keys: Tensor, voxel_size: float, dtype=torch.float32):
    """World-space cell centers and batch indices of a level table."""
    corners, batch = _unpack_keys(keys)
    return corners.to(dtype) * voxel_size, batch


def query_level_table(
    keys: Tensor,
    cell_feats: Tensor,
    query_points: Tensor,
    query_batch_idx: Tensor,
    voxel_size: float,
    eps: float = 1e-8,
):
    """Trilinear query of a prebuilt table, renormalized over occupied corners
    (matching `_splat_query_level`'s query; all-empty queries -> zeros).

    Returns (features [M, F], occupancy [M]) where occupancy is the trilinear
    weight mass falling on occupied corners (1 inside the field, 0 outside).
    """
    m = query_points.shape[0]
    q_corners, q_weights = _corners_and_weights(
        query_points.detach(), voxel_size, "trilinear"
    )
    with torch.no_grad():
        q_batch = query_batch_idx.repeat_interleave(8)
        q_keys = _pack_keys(q_corners.reshape(-1, 3), q_batch)
        idx, found = _lookup(keys, q_keys)
    gathered = cell_feats[idx].reshape(m, 8, -1)
    eff_w = q_weights * found.reshape(m, 8).to(q_weights.dtype)
    out = (gathered * eff_w.unsqueeze(-1)).sum(dim=1)
    occ = eff_w.sum(dim=1)
    return out / (occ.unsqueeze(-1) + eps), occ


def gaussian_smooth_query(
    cell_points: Tensor,
    cell_feats: Tensor,
    cell_batch: Tensor,
    query_points: Tensor,
    query_batch_idx: Tensor,
    grid_h: float,
    sigma: float,
    eps: float = 1e-8,
) -> Tensor:
    """Fixed 3D Gaussian low-pass of a sparse field, evaluated at the queries.

    Field samples (cell_points, cell_feats — one sample per occupied fine
    cell) are splatted into an auxiliary grid of spacing `grid_h` over the
    3x3x3 cell neighborhood with weights exp(-d^2 / 2 sigma^2) (d = sample to
    aux-cell-center distance), weight-normalized per cell; queries aggregate
    their own 3x3x3 aux neighborhood with the same Gaussian weighting
    (renormalized over occupied cells, all-empty -> zeros). The effective
    smoothing kernel is ~Gaussian(sigma * sqrt(2)), truncated at ~2 sigma.
    """
    device = cell_feats.device
    f_dim = cell_feats.shape[1]
    offs = _neighbor_offsets(device)  # [27, 3]
    inv2s2 = 1.0 / (2.0 * sigma * sigma)
    dtype = cell_feats.dtype

    with torch.no_grad():
        s_pts = cell_points.detach()
        s_cells = torch.round(s_pts / grid_h).long().unsqueeze(1) + offs.unsqueeze(0)
        s_keys = _pack_keys(
            s_cells.reshape(-1, 3), cell_batch.repeat_interleave(27)
        )
        keys, s_idx = torch.unique(s_keys, return_inverse=True)
        s_idx = s_idx.reshape(-1, 27)
        d2 = (s_cells.to(dtype) * grid_h - s_pts.unsqueeze(1)).square().sum(-1)
        s_w = torch.exp(-d2 * inv2s2)  # [N, 27]
    num_cells = keys.shape[0]
    table_f = torch.zeros(num_cells, f_dim, device=device, dtype=dtype)
    table_w = torch.zeros(num_cells, device=device, dtype=dtype)
    for j in range(27):  # loop bounds the [N*27, F] contribution memory
        table_f = table_f.index_add(0, s_idx[:, j], cell_feats * s_w[:, j : j + 1])
        table_w = table_w.index_add(0, s_idx[:, j], s_w[:, j])
    table_f = table_f / (table_w.unsqueeze(-1) + eps)

    m = query_points.shape[0]
    with torch.no_grad():
        q_pts = query_points.detach()
        q_cells = torch.round(q_pts / grid_h).long().unsqueeze(1) + offs.unsqueeze(0)
        q_keys = _pack_keys(
            q_cells.reshape(-1, 3), query_batch_idx.repeat_interleave(27)
        )
        idx, found = _lookup(keys, q_keys)
        qd2 = (q_cells.to(dtype) * grid_h - q_pts.unsqueeze(1)).square().sum(-1)
        q_w = torch.exp(-qd2 * inv2s2) * found.reshape(m, 27).to(dtype)
    gathered = table_f[idx].reshape(m, 27, f_dim)
    out = (gathered * q_w.unsqueeze(-1)).sum(dim=1)
    return out / (q_w.sum(dim=1, keepdim=True) + eps)


def radius_mean_query(
    cell_points: Tensor,
    cell_feats: Tensor,
    cell_batch: Tensor,
    query_points: Tensor,
    query_batch_idx: Tensor,
    radius: float,
    bin_size: float,
    eps: float = 1e-8,
) -> Tensor:
    """Mean of field samples within ~`radius` of each query (no coarse grid).

    Samples are bucketed (hard assignment) into cells of spacing `bin_size`;
    each query averages, uniformly over samples, all buckets in its 5x5x5
    neighborhood whose centers lie within `radius` of the query point (the
    ball is thus quantized at bin_size). All-empty queries -> zeros.
    """
    device = cell_feats.device
    f_dim = cell_feats.shape[1]
    dtype = cell_feats.dtype
    with torch.no_grad():
        bins = torch.round(cell_points.detach() / bin_size).long()
        keys, s_idx = torch.unique(
            _pack_keys(bins, cell_batch), return_inverse=True
        )
    num_bins = keys.shape[0]
    sums = torch.zeros(num_bins, f_dim, device=device, dtype=dtype)
    sums = sums.index_add(0, s_idx, cell_feats)
    counts = torch.zeros(num_bins, device=device, dtype=dtype)
    counts = counts.index_add(
        0, s_idx, torch.ones(s_idx.shape[0], device=device, dtype=dtype)
    )

    m = query_points.shape[0]
    with torch.no_grad():
        q_pts = query_points.detach()
        q_base = torch.round(q_pts / bin_size).long()
        r = torch.arange(-2, 3, device=device)
        offs = torch.stack(
            torch.meshgrid(r, r, r, indexing="ij"), dim=-1
        ).reshape(-1, 3)  # [125, 3]
        rows, cols = [], []
        for j in range(offs.shape[0]):
            cells = q_base + offs[j]
            in_ball = (
                (cells.to(dtype) * bin_size - q_pts).square().sum(-1)
                <= radius * radius
            )
            idx, found = _lookup(keys, _pack_keys(cells, query_batch_idx))
            keep = in_ball & found
            rows.append(keep.nonzero(as_tuple=True)[0])
            cols.append(idx[keep])
        rows, cols = torch.cat(rows), torch.cat(cols)
        w = torch.sparse_coo_tensor(
            torch.stack([rows, cols]),
            torch.ones(rows.shape[0], device=device, dtype=dtype),
            size=(m, num_bins),
        ).coalesce()
    num = torch.sparse.mm(w, sums)  # [M, F]
    with torch.no_grad():
        den = torch.sparse.mm(w, counts.unsqueeze(-1))  # [M, 1]
    return num / (den + eps)


def radius_gauss_query(
    cell_points: Tensor,
    cell_feats: Tensor,
    cell_batch: Tensor,
    query_points: Tensor,
    query_batch_idx: Tensor,
    radius: float,
    bin_size: float,
    sigma: float,
    eps: float = 1e-8,
) -> Tensor:
    """Gaussian-distance-weighted mean of field samples within ~`radius`.

    Same bucketed-ball structure as `radius_mean_query`, but each bucket is
    weighted by exp(-d^2 / (2 sigma^2)) of its center's distance to the query
    point (the per-sample weight is thus quantized at bin_size), so
    out_i = sum_j w_ij f_j / sum_j w_ij with w_ij = exp(-||c_j - q_i||^2 /
    (2 sigma^2)) over samples j whose bucket center c_j lies within `radius`.
    All-empty queries -> zeros.
    """
    device = cell_feats.device
    f_dim = cell_feats.shape[1]
    dtype = cell_feats.dtype
    inv2s2 = 1.0 / (2.0 * sigma * sigma)
    with torch.no_grad():
        bins = torch.round(cell_points.detach() / bin_size).long()
        keys, s_idx = torch.unique(
            _pack_keys(bins, cell_batch), return_inverse=True
        )
    num_bins = keys.shape[0]
    sums = torch.zeros(num_bins, f_dim, device=device, dtype=dtype)
    sums = sums.index_add(0, s_idx, cell_feats)
    counts = torch.zeros(num_bins, device=device, dtype=dtype)
    counts = counts.index_add(
        0, s_idx, torch.ones(s_idx.shape[0], device=device, dtype=dtype)
    )

    m = query_points.shape[0]
    with torch.no_grad():
        q_pts = query_points.detach()
        q_base = torch.round(q_pts / bin_size).long()
        r = torch.arange(-2, 3, device=device)
        offs = torch.stack(
            torch.meshgrid(r, r, r, indexing="ij"), dim=-1
        ).reshape(-1, 3)  # [125, 3]
        rows, cols, vals = [], [], []
        for j in range(offs.shape[0]):
            cells = q_base + offs[j]
            d2 = (cells.to(dtype) * bin_size - q_pts).square().sum(-1)
            idx, found = _lookup(keys, _pack_keys(cells, query_batch_idx))
            keep = (d2 <= radius * radius) & found
            rows.append(keep.nonzero(as_tuple=True)[0])
            cols.append(idx[keep])
            vals.append(torch.exp(-d2[keep] * inv2s2))
        rows, cols = torch.cat(rows), torch.cat(cols)
        w = torch.sparse_coo_tensor(
            torch.stack([rows, cols]),
            torch.cat(vals),
            size=(m, num_bins),
        ).coalesce()
    num = torch.sparse.mm(w, sums)  # [M, F]
    with torch.no_grad():
        den = torch.sparse.mm(w, counts.unsqueeze(-1))  # [M, 1]
    return num / (den + eps)


def level_voxel_sizes(
    finest_voxel: float, growth_factor: float, num_levels: int
) -> list[float]:
    """Geometric progression of voxel sizes, finest first (NGP-style)."""
    return [finest_voxel * growth_factor**level for level in range(num_levels)]
