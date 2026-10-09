"""VolSplat variant with a scene-conditioned multi-resolution grid (NGP-style).

Identical to `EncoderVolSplat` (depth prediction, feature upsampling, 2D
regressor, per-voxel Gaussian allocation, Gaussian head/adapter, rendering)
except for the 3D stage: instead of a single-resolution voxelization followed
by a sparse 3D U-Net, per-pixel features are trilinearly splatted into L
sparse grid levels with geometrically increasing voxel sizes, queried at the
(unchanged) per-voxel Gaussian anchor locations, concatenated across levels,
and fused by a lightweight MLP. See docs/PIPELINE.md.
"""

from dataclasses import dataclass
from typing import Literal, Optional

import torch
from einops import rearrange, repeat
from torch import nn
import MinkowskiEngine as ME
import torch.nn.functional as F

from ...dataset.shims.patch_shim import apply_patch_shim
from ...dataset.types import BatchedExample, DataShim
from ...geometry.projection import (
    get_world_rays,
    invert_intrinsics,
    sample_image_grid,
)
from ..types import Gaussians
from ...misc import stage_timer

from .common.gaussian_adapter_depth import (
    GaussianAdapter_depth,
    SurfelAdapter_depth,
    surfel_geometry,
)
from .common.multires_grid import (
    _COORD_OFFSET,
    _pack_keys,
    _unpack_keys,
    build_level_table,
    gaussian_smooth_query,
    level_voxel_sizes,
    multires_splat_query,
    query_level_table,
    radius_mean_query,
    table_cell_centers,
)


@torch.no_grad()
def _packed_unique_voxels(quantized, batch_idx, num_batches):
    """Order-preserving fast replacement for
    `torch.unique(cat([batch, xyz], 1), dim=0)`: packs (batch, x, y, z) into
    one int64 key (4 | 3x20 bits, offset-shifted so packed order equals the
    row-lexicographic order) and uniques the 1-D keys, avoiding the slow
    row-wise unique. Returns (unique_coords [N, 4], inverse, counts), or None
    when the inputs exceed the packable range (caller falls back)."""
    if num_batches > 7:  # batch index would spill into the sign bit
        return None
    if int(quantized.abs().amax()) >= _COORD_OFFSET - 1:
        return None
    keys = _pack_keys(quantized, batch_idx)
    uniq, inverse, counts = torch.unique(
        keys, return_inverse=True, return_counts=True
    )
    corners, batch = _unpack_keys(uniq)
    unique_coords = torch.cat([batch.unsqueeze(1), corners], dim=1)
    return unique_coords, inverse, counts
from .common.sparse_net import PointwiseGaussianHead, SparseGaussianHead
from .common.static_grid import (
    StaticSparseHead,
    static_multires_splat_query,
    static_voxelize,
)
from .encoder import Encoder
from .encoder_volsplat import EncoderVolSplatCfg
from .unimatch.mv_unimatch import MultiViewUniMatch
from .unimatch.dpt_head import DPTHead


@dataclass
class EncoderVolSplatNGPCfg(EncoderVolSplatCfg):
    name: Literal["volsplat_ngp"]

    # multi-resolution grid (Instant-NGP style)
    grid_num_levels: int
    grid_growth_factor: float
    grid_finest_voxel: float  # voxel size of the finest level
    grid_feat_dim: int  # per-level feature width
    grid_splat_mode: str  # "trilinear" | "nearest"
    # optional override of the stencil for the FINEST level only (None = use
    # grid_splat_mode). Lets a LoCoSplat-style model (nearest at both levels)
    # revert just its fine level to the trilinear splat/query of plain
    # LoCoSplat: with nearest splat+query at the base voxel size the fine
    # level is the exact per-voxel mean, i.e. identical to
    # grid_fine_from_base, so flipping that flag alone changes nothing.
    grid_fine_splat_mode: str | None
    grid_use_hash: bool
    grid_hashmap_size_log2: int
    grid_decoder_hidden: int
    # capacity-matched controls (see docs/EXPERIMENT_NGP.md, scale ablations):
    # compute only the finest level and duplicate its queried feature into all
    # level slots (level_proj/grid_decoder shapes unchanged)
    grid_dup_fine: bool
    # spatially permute the queried features of all non-finest levels among
    # each scene's anchors (destroys alignment, preserves per-scene statistics)
    grid_shuffle_coarse: bool
    # how the non-finest (coarse) levels aggregate/query features
    # (L2-wide coarse-aggregation ablations, docs/EXPERIMENT_NGP.md):
    #   mean     — weight-normalized mean splat + trilinear query (reference)
    #   conf     — splat weighted by the matching confidence (match_prob)
    #   learned  — splat weighted by exp(MLP(point feature)), trained end-to-end
    #   meanvar  — cells store mean+variance, fused by a linear proj pre-query
    #   neighbor — query aggregates the 3x3x3 cell neighborhood via a small
    #              MLP-scored masked softmax (replaces trilinear query)
    grid_coarse_pool: str
    # where the coarse (non-finest) context feature comes from
    # (coarse-source ablations on L2-wide, docs/EXPERIMENT_NGP.md):
    #   splat       — independent re-splat of learned point features at the
    #                 coarse scale (reference behavior)
    #   pool_fine   — 3D average pooling of the fine grid into the coarse grid
    #   smooth_fine — fixed Gaussian low-pass of the fine grid, support ~coarse
    #   radius_fine — anchor-centred mean of fine cells within r=0.1 (no grid)
    #   geom        — coarse grid of geometric statistics only (no appearance)
    grid_coarse_source: str
    # learned scene-specific tri-plane context branch (docs/EXPERIMENT_NGP.md):
    # per-point features are projected by a small MLP and bilinearly splatted
    # (weight-normalized mean) onto three axis-aligned feature planes (xy/xz/
    # yz) spanning the scene's per-batch bounding box; each plane is refined
    # by a small shared 2D CNN, bilinearly sampled at the Gaussian anchors,
    # fused K-Planes-style (concat(f_xy, f_xz, f_yz, f_xy*f_xz*f_yz) -> MLP)
    # and appended to the multi-scale features entering the fusion decoder.
    use_triplane: bool
    triplane_resolution: int
    triplane_feat_dim: int
    # eval-time ablation: replace f_triplane with zeros (branch not computed)
    triplane_zero: bool
    # feed-forward 2DGS (SurfSplat recipe): flat Gaussians whose rotation and
    # tangential base scales come from the point-map surfel geometry; the head
    # predicts only a bounded 2-channel scale multiplier instead of
    # scales(3) + quaternion(4). See docs/EXPERIMENT_NGP.md.
    surfel: bool
    # build the plane-sweep cost volume in fp16 at inference time (training
    # keeps fp32); saves ~half the bandwidth of the warped feature volume
    cost_volume_half: bool
    # run the whole 2D image-side network (backbone, MVT, DINOv2, regressors,
    # DPT heads) under fp16 autocast at inference; depth values and all 3D
    # math (unprojection, voxelization, adapter) stay fp32. Training keeps
    # fp32 regardless.
    encoder_half: bool
    # lazily torch.compile the static-shape 2D conv stacks (backbone, DPT
    # heads, cost-volume UNet, gaussian regressor) at the first inference
    # forward. Inference-only: never triggers while grad is enabled, and the
    # checkpoint is loaded before the first forward so state_dict keys are
    # unaffected.
    torch_compile: bool
    # capture the whole static-shape 2D image side (nn matrix, depth stack,
    # feature upsampler, gaussian regressor) into a CUDA graph at the first
    # inference forward and replay it per scene: thousands of kernel launches
    # collapse into one, removing the per-scene CPU submission cost.
    # Inference-only; one graph per input shape. Mutually exclusive with
    # torch_compile (dynamo wrappers are not capture-friendly).
    cuda_graph_2d: bool
    # static-shape 3D stage at inference: sort-based voxel group-by padded to
    # B*V*H*W rows (dead rows get exactly-zero opacity), static splat/query,
    # and an exact dense-gather evaluation of the sparse Gaussian head (no
    # MinkowskiEngine, no host syncs). Numerically equivalent to the dynamic
    # path; requires b=1 and the reference grid config (mean pooling, splat
    # source, no triplane/hash/surfel).
    static_3d: bool
    # capture image side + static 3D stage into ONE CUDA graph (requires
    # static_3d; supersedes cuda_graph_2d when active)
    cuda_graph_full: bool
    # ---- retrain-required architecture variants (graph-native package) ----
    # MVT: standard pre-norm C->4C->C FFN, no shifted-window masks, zero-init
    # residual depthwise convs mix across window borders
    mvt_slim: bool
    # per-voxel MLP Gaussian head instead of the 3^3 ME sparse convolutions
    # (occupancy probe: only ~0.4% of voxels have any occupied neighbor)
    pointwise_head: bool
    # fine grid level derived for free from the base voxelization (nearest
    # splat at the base voxel size == per-voxel mean of projected features);
    # requires the mean/splat configuration; any grid_num_levels >= 1 (the
    # remaining L-1 coarse levels are splatted/queried as usual, so the
    # LoCoSplat recipe can be run at 1/4/8/12 levels for the scale-range controls)
    grid_fine_from_base: bool
    # ablation: drop BOTH grid branches (no level_proj, no fine/coarse
    # splat/query). The fusion MLP (`grid_decoder`, same hidden widths and
    # output dim) sees only the base per-voxel mean feature, i.e. the model is
    # base voxelization + pointwise residual MLP + the unchanged Gaussian head.
    # Question answered: how much the two feature grids add beyond base voxel
    # features and pointwise prediction. Retrain-required.
    grid_base_only: bool
    # fuse plane-sweep sampling + correlation into one Triton kernel at
    # inference (no warped-volume / product materialization); training and
    # non-CUDA fall back to the eager path
    fused_cost_volume: bool
    # inference-only: run the mono-ViT branch + DPT feature upsampler on a
    # side CUDA stream, overlapped with the backbone/MVT/cost-volume/UNet
    # chain (event fork/join; math-identical, CUDA-graph capturable)
    stream_parallel: bool
    # mono ViT input resolution ("medium mono"): 0 = original (nearest
    # multiple of 14, 252 at 256px); >0 (multiple of 14, e.g. 196) runs the
    # mono ViT on fewer tokens with the same pretrained weights
    mono_input_size: int
    # retrain-required: keep the monodepth_vit_type backbone (e.g. vitb) but
    # project its 4 intermediate features to 384 channels (new 1x1 convs) and
    # build the whole downstream interface (mono pyramid, UNet concat, both
    # DPT heads) at vits sizes
    mono_vits_interface: bool
    # regressor U-Net ResBlocks: depthwise KxK (groups=channels) + pointwise
    # 1x1 instead of a full KxK conv. Same width/cross-channel mixing, ~K^2x
    # fewer FLOPs on the spatial part. Retrain-required.
    regressor_dwconv: bool


class EncoderVolSplatNGP(Encoder[EncoderVolSplatNGPCfg]):
    def __init__(self, cfg: EncoderVolSplatNGPCfg) -> None:
        super().__init__(cfg)

        self.depth_predictor = MultiViewUniMatch(
            num_scales=cfg.num_scales,
            upsample_factor=cfg.upsample_factor,
            lowest_feature_resolution=cfg.lowest_feature_resolution,
            vit_type=cfg.monodepth_vit_type,
            unet_channels=cfg.depth_unet_channels,
            grid_sample_disable_cudnn=cfg.grid_sample_disable_cudnn,
            cost_volume_half=cfg.cost_volume_half,
            # was silently ignored before (MultiViewUniMatch default 128)
            num_depth_candidates=cfg.num_depth_candidates,
            mvt_slim=cfg.mvt_slim,
            fused_cost_volume=cfg.fused_cost_volume,
            mono_input_size=cfg.mono_input_size,
            mono_vits_interface=cfg.mono_vits_interface,
            regressor_dwconv=cfg.regressor_dwconv,
            # NOTE: cfg.depth_unet_channel_mult / cfg.depth_unet_attn_res are
            # NOT passed here (pre-existing, also true of the baseline
            # EncoderVolSplat) -- MultiViewUniMatch's own defaults
            # ([1,1,1] / [4], 3 levels) are what has actually been trained
            # all along, regardless of the yaml's [1,1,1,1,1] / [16]. Wiring
            # this through would silently change the regressor U-Net's
            # depth for every existing recipe; left alone intentionally.
        )
        self.depth_predictor.use_grad_ckpt = cfg.grad_checkpointing

        if self.cfg.train_depth_only:
            return

        model_configs = {
            'vits': {'in_channels': 384, 'features': 64, 'out_channels': [48, 96, 192, 384]},
            'vitb': {'in_channels': 768, 'features': 96, 'out_channels': [96, 192, 384, 768]},
            'vitl': {'in_channels': 1024, 'features': 128, 'out_channels': [128, 256, 512, 1024]},
        }

        # with mono_vits_interface the intermediate ViT features arrive
        # already projected to 384 channels: the upsampler is built at vits
        # sizes regardless of the backbone type
        interface_vit_type = (
            "vits" if cfg.mono_vits_interface else cfg.monodepth_vit_type
        )
        self.feature_upsampler = DPTHead(**model_configs[interface_vit_type],
                                         downsample_factor=cfg.upsample_factor,
                                         return_feature=True,
                                         num_scales=cfg.num_scales,
                                         )
        feature_upsampler_channels = model_configs[interface_vit_type]["features"]

        if cfg.surfel:
            self.gaussian_adapter = SurfelAdapter_depth(cfg.gaussian_adapter)
        else:
            self.gaussian_adapter = GaussianAdapter_depth(cfg.gaussian_adapter)

        # concat(img, depth, match_prob, features)
        in_channels = 3 + 1 + 1 + feature_upsampler_channels
        channels = self.cfg.gaussian_regressor_channels

        self.gaussian_regressor = nn.Sequential(
            nn.Conv2d(in_channels, channels, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, 1, 1),
        )

        num_gaussian_parameters = self.gaussian_adapter.d_in + 3 + 1

        # concat(img, features, regressor_out, match_prob)
        in_channels = 3 + feature_upsampler_channels + channels + 1
        self.d_point_feature = in_channels

        # --- NGP-style multi-resolution grid (replaces the sparse 3D U-Net) ---
        self.voxel_sizes = level_voxel_sizes(
            cfg.grid_finest_voxel, cfg.grid_growth_factor, cfg.grid_num_levels
        )
        hidden = cfg.grid_decoder_hidden
        if cfg.grid_base_only:
            # base-feature-only ablation: no grid projections / branches; the
            # residual MLP consumes the base voxel feature alone
            decoder_in = in_channels
        else:
            # per-level input projections, fused as a single linear
            self.level_proj = nn.Linear(
                in_channels, cfg.grid_num_levels * cfg.grid_feat_dim
            )
            decoder_in = cfg.grid_num_levels * cfg.grid_feat_dim + in_channels
        if cfg.use_triplane:
            decoder_in += cfg.triplane_feat_dim
        self.grid_decoder = nn.Sequential(
            nn.Linear(decoder_in, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, in_channels),
        )

        # coarse-level aggregation variants (applied to all non-finest levels)
        pool = cfg.grid_coarse_pool
        if pool == "learned":
            self.coarse_weight_mlp = nn.Sequential(
                nn.Linear(in_channels, 32), nn.GELU(), nn.Linear(32, 1)
            )
        elif pool == "meanvar":
            self.coarse_var_proj = nn.Linear(
                2 * cfg.grid_feat_dim, cfg.grid_feat_dim
            )
        elif pool == "neighbor":
            self.coarse_neighbor_mlp = nn.Sequential(
                nn.Linear(cfg.grid_feat_dim + 3, 32), nn.GELU(), nn.Linear(32, 1)
            )
        elif pool not in ("mean", "conf"):
            raise ValueError(f"unknown grid_coarse_pool: {pool}")

        if cfg.use_triplane:
            tf = cfg.triplane_feat_dim
            self.triplane_proj = nn.Sequential(
                nn.Linear(in_channels, tf), nn.GELU(), nn.Linear(tf, tf)
            )
            self.triplane_cnn = nn.Sequential(
                nn.Conv2d(tf, tf, 3, 1, 1),
                nn.GELU(),
                nn.Conv2d(tf, tf, 3, 1, 1),
                nn.GELU(),
                nn.Conv2d(tf, tf, 3, 1, 1),
            )
            self.triplane_fuse = nn.Sequential(
                nn.Linear(4 * tf, 2 * tf), nn.GELU(), nn.Linear(2 * tf, tf)
            )

        # Gaussian head: identical to the baseline, or the pointwise variant
        if cfg.pointwise_head:
            self.gaussian_head = PointwiseGaussianHead(
                in_channels, num_gaussian_parameters
            )
        else:
            self.gaussian_head = SparseGaussianHead(
                in_channels, num_gaussian_parameters
            )

    # ------------------------------------------------------------------
    def _unproject(self, context, depth, b, v):
        """Per-pixel world points, flattened in (b, v, h*w) order like
        `project_features_to_me`.

        Fused form of get_world_rays for this case: with normalized pinhole
        intrinsics, K^-1 [u v 1] has camera z exactly 1, so
        world = (R K^-1) [u v 1] * depth + t — two batched ops instead of the
        ~8-pass einsum chain (identical math)."""
        device = depth.device
        h, w = depth.shape[2:]
        intrinsics = context["intrinsics"].reshape(b * v, 3, 3)
        extrinsics = context["extrinsics"].reshape(b * v, 4, 4)

        uv = sample_image_grid((h, w), device)[0].reshape(-1, 2)  # [(h w), 2]
        uv1 = torch.cat([uv, torch.ones_like(uv[:, :1])], dim=-1)  # [(h w), 3]

        m = extrinsics[:, :3, :3] @ invert_intrinsics(intrinsics)  # [bv, 3, 3]
        dirs = m @ uv1.transpose(0, 1)  # [bv, 3, (h w)], camera z = 1
        pts = dirs * depth.reshape(b * v, 1, h * w) + extrinsics[:, :3, 3:4]
        points = pts.permute(0, 2, 1).reshape(-1, 3)  # (b v hw, 3) order

        batch_idx = torch.arange(b, device=device).repeat_interleave(v * h * w)
        return points, batch_idx

    def _ngp_voxel_features(self, context, out, depth, b, v):
        """Voxelize at the base resolution (identical anchors to the baseline)
        and replace the sparse U-Net with multi-resolution splat/query + MLP.

        Returns the fused sparse tensor (input to the Gaussian head) and the
        per-voxel mean points (Gaussian anchors)."""
        device = out.device
        c = out.shape[1]
        voxel_resolution = self.cfg.voxel_resolution

        points, batch_idx = self._unproject(context, depth, b, v)
        feats_flat = rearrange(out, "(b v) c h w -> (b v) (h w) c", b=b, v=v)
        feats_flat = feats_flat.reshape(-1, c)  # [B*V*H*W, C]

        # --- base voxelization: identical to project_features_to_me ---
        # (packed 1-D unique, same lexicographic output order; falls back to
        # the row-wise unique when coordinates exceed the packable range)
        with torch.no_grad():
            quantized = torch.round(points / voxel_resolution).long()
            packed = _packed_unique_voxels(quantized, batch_idx, b)
            if packed is None:
                combined = torch.cat([batch_idx.unsqueeze(1), quantized], dim=1)
                unique_coords, inverse_indices, counts = torch.unique(
                    combined, dim=0, return_inverse=True, return_counts=True
                )
            else:
                unique_coords, inverse_indices, counts = packed
        num_voxels = unique_coords.shape[0]

        # single fused mean-scatter of (features | points | pixel RGB); the
        # per-voxel RGB mean is what the Gaussian adapter previously
        # recomputed with a second full projection pass for the SH DC term
        rgb_flat = rearrange(context["image"], "b v c h w -> (b v h w) c")
        packed_cols = torch.cat([feats_flat, points, rgb_flat], dim=1)
        aggregated = torch.zeros(
            num_voxels, packed_cols.shape[1], device=device
        )
        aggregated.scatter_add_(
            0,
            inverse_indices.unsqueeze(1).expand(-1, packed_cols.shape[1]),
            packed_cols,
        )
        aggregated = aggregated / counts.view(-1, 1).float()
        aggregated_feats, aggregated_points, voxel_rgb = aggregated.split(
            [c, 3, 3], dim=1
        )

        # --- surfel (2DGS) geometry: per-pixel normals/footprints from the
        # point map, mean-aggregated onto the same voxel anchors ---
        surfel_normals = surfel_scales = None
        if self.cfg.surfel:
            h, w = depth.shape[2:]
            normals_px, scales_px = surfel_geometry(points.reshape(b, v, h, w, 3))
            surfel_normals = torch.zeros(num_voxels, 3, device=device)
            surfel_normals.scatter_add_(
                0, inverse_indices.unsqueeze(1).expand(-1, 3),
                normals_px.reshape(-1, 3),
            )
            surfel_normals = F.normalize(
                surfel_normals / counts.view(-1, 1).float(), dim=-1
            )
            surfel_scales = torch.zeros(num_voxels, 2, device=device)
            surfel_scales.scatter_add_(
                0, inverse_indices.unsqueeze(1).expand(-1, 2),
                scales_px.reshape(-1, 2),
            )
            surfel_scales = surfel_scales / counts.view(-1, 1).float()

        # --- multi-resolution splat + query at the anchor locations ---
        level_extras = None
        pool = self.cfg.grid_coarse_pool
        if (
            pool != "mean"
            and self.cfg.grid_num_levels > 1
            and not self.cfg.grid_dup_fine
            and self.cfg.grid_coarse_source == "splat"
        ):
            if pool == "conf":
                # match_prob is the last channel of the point feature (forward);
                # detached: the confidence is used as-is, not trained via weights
                conf = feats_flat[:, -1].detach().clamp_min(1e-4)
                coarse = {"point_weights": conf}
            elif pool == "learned":
                logit = self.coarse_weight_mlp(feats_flat).squeeze(-1)
                coarse = {"point_weights": logit.clamp(-8.0, 8.0).exp()}
            elif pool == "meanvar":
                coarse = {"table_proj": self.coarse_var_proj}
            else:  # neighbor
                coarse = {"neighbor_agg": self.coarse_neighbor_mlp}
            level_extras = [{}] + [coarse] * (self.cfg.grid_num_levels - 1)

        if self.cfg.grid_base_only:
            # ablation: neither grid level is built or queried; the fusion MLP
            # below sees only aggregated_feats (0-width multiscale slot)
            multiscale = aggregated_feats.new_zeros(num_voxels, 0)
        else:
            level_feats = self.level_proj(feats_flat)
            feats_per_level = list(level_feats.split(self.cfg.grid_feat_dim, dim=-1))
        if self.cfg.grid_base_only:
            pass
        elif self.cfg.grid_fine_from_base:
            assert (
                self.cfg.grid_num_levels >= 1
                and self.cfg.grid_coarse_source == "splat"
                and self.cfg.grid_coarse_pool == "mean"
                and not self.cfg.grid_dup_fine
                and not self.cfg.grid_use_hash
            ), "grid_fine_from_base needs the mean/splat configuration"
            # nearest-splat fine level at the base voxel size collapses to the
            # per-voxel mean of the projected features (a linear map commutes
            # with the mean, and each cell's mean point stays inside the
            # cell), i.e. it is free given the base voxelization
            gfd = self.cfg.grid_feat_dim
            fine_q = torch.zeros(num_voxels, gfd, device=device)
            fine_q.scatter_add_(
                0, inverse_indices.unsqueeze(1).expand(-1, gfd), feats_per_level[0]
            )
            fine_q = fine_q / counts.view(-1, 1).float()
            if self.cfg.grid_num_levels > 1:
                # the L-1 coarse levels (voxel_sizes[1:]) are built and
                # queried exactly as in the generic path
                coarse_q = multires_splat_query(
                    points,
                    feats_per_level[1:],
                    batch_idx,
                    aggregated_points,
                    unique_coords[:, 0],
                    self.voxel_sizes[1:],
                    mode=self.cfg.grid_splat_mode,
                    use_hash=False,
                    hashmap_size_log2=self.cfg.grid_hashmap_size_log2,
                )
                multiscale = torch.cat([fine_q, coarse_q], dim=-1)
            else:
                multiscale = fine_q  # 1 level: fine only, no coarse context
        elif self.cfg.grid_coarse_source != "splat":
            multiscale = self._coarse_source_multiscale(
                points,
                feats_per_level[0],
                batch_idx,
                aggregated_points,
                unique_coords[:, 0],
                depth,
            )
        elif self.cfg.grid_dup_fine:
            # only the finest level is built; its queried feature fills all
            # L slots, so grid_decoder sees the same input width as the
            # reference but no multi-scale information
            fine = multires_splat_query(
                points,
                feats_per_level[:1],
                batch_idx,
                aggregated_points,
                unique_coords[:, 0],
                self.voxel_sizes[:1],
                mode=self._level_modes()[:1],
                use_hash=self.cfg.grid_use_hash,
                hashmap_size_log2=self.cfg.grid_hashmap_size_log2,
            )
            multiscale = fine.repeat(1, self.cfg.grid_num_levels)
        else:
            multiscale = multires_splat_query(
                points,
                feats_per_level,
                batch_idx,
                aggregated_points,
                unique_coords[:, 0],
                self.voxel_sizes,
                mode=self._level_modes(),
                use_hash=self.cfg.grid_use_hash,
                hashmap_size_log2=self.cfg.grid_hashmap_size_log2,
                level_extras=level_extras,
            )  # [num_voxels, L * grid_feat_dim]

        if self.cfg.grid_shuffle_coarse and self.cfg.grid_num_levels > 1:
            # permute each non-finest level's queried features among the
            # anchors of the same scene (fresh permutation per level and per
            # forward pass, applied at train and test time alike)
            chunks = list(multiscale.split(self.cfg.grid_feat_dim, dim=-1))
            query_batch = unique_coords[:, 0]
            for level in range(1, len(chunks)):
                perm = torch.arange(query_batch.shape[0], device=device)
                for scene in torch.unique(query_batch):
                    idx = (query_batch == scene).nonzero(as_tuple=True)[0]
                    perm[idx] = idx[torch.randperm(idx.shape[0], device=device)]
                chunks[level] = chunks[level][perm]
            multiscale = torch.cat(chunks, dim=-1)

        if self.cfg.use_triplane:
            f_triplane = self._triplane_context(
                points,
                feats_flat,
                batch_idx,
                aggregated_points,
                unique_coords[:, 0],
                b,
            )
            multiscale = torch.cat([multiscale, f_triplane], dim=-1)

        fused = self.grid_decoder(torch.cat([multiscale, aggregated_feats], dim=-1))
        fused = fused + aggregated_feats  # residual, as in the baseline

        return fused, unique_coords, aggregated_points, voxel_rgb, surfel_normals, surfel_scales

    _PLANE_AXES = ((0, 1), (0, 2), (1, 2))  # xy, xz, yz

    def _triplane_context(
        self, points, feats, batch_idx, anchors, anchor_batch, b
    ):
        """Learned scene-specific tri-plane context (docs/EXPERIMENT_NGP.md).

        Per-point projected features g = MLP(f) are bilinearly splatted
        (weight-normalized mean, same convention as the grid levels) onto
        three axis-aligned R x R planes spanning the scene's per-batch point
        bounding box, refined by a shared 3-layer CNN, bilinearly sampled at
        the anchors and fused K-Planes-style:
        f_triplane = MLP(concat(f_xy, f_xz, f_yz, f_xy*f_xz*f_yz))."""
        cfg = self.cfg
        r = cfg.triplane_resolution
        tf = cfg.triplane_feat_dim
        device = feats.device
        if cfg.triplane_zero:
            return torch.zeros(
                anchors.shape[0], tf, device=device, dtype=feats.dtype
            )

        g = self.triplane_proj(feats)  # [N, tf]

        with torch.no_grad():
            pts = points.detach()
            idx3 = batch_idx.unsqueeze(1).expand(-1, 3)
            mins = torch.full((b, 3), float("inf"), device=device)
            maxs = torch.full((b, 3), float("-inf"), device=device)
            mins.scatter_reduce_(0, idx3, pts, "amin", include_self=True)
            maxs.scatter_reduce_(0, idx3, pts, "amax", include_self=True)
            extent = (maxs - mins).clamp_min(1e-6)
            # per-point plane coordinates in [0, r-1]; i0 clamped to r-2 so
            # boundary points land with frac=1 on the last texel
            u = (pts - mins[batch_idx]) / extent[batch_idx] * (r - 1)
            i0 = u.floor().long().clamp_(0, r - 2)
            frac = (u - i0.to(u.dtype)).clamp_(0.0, 1.0)
            base = (batch_idx * 3) * r * r

        planes_f = torch.zeros(b * 3 * r * r, tf, device=device, dtype=feats.dtype)
        planes_w = torch.zeros(b * 3 * r * r, device=device, dtype=feats.dtype)
        for p, (a0, a1) in enumerate(self._PLANE_AXES):
            for d0 in (0, 1):
                for d1 in (0, 1):
                    w = (frac[:, a0] if d0 else 1.0 - frac[:, a0]) * (
                        frac[:, a1] if d1 else 1.0 - frac[:, a1]
                    )  # [N]
                    idx = (
                        base
                        + p * r * r
                        + (i0[:, a0] + d0) * r
                        + (i0[:, a1] + d1)
                    )
                    planes_f = planes_f.index_add(0, idx, g * w.unsqueeze(-1))
                    planes_w = planes_w.index_add(0, idx, w)
        planes = planes_f / (planes_w.unsqueeze(-1) + 1e-8)
        planes = planes.reshape(b * 3, r, r, tf).permute(0, 3, 1, 2)
        planes = self.triplane_cnn(planes)  # [b*3, tf, r, r]
        planes = planes.reshape(b, 3, tf, r, r)

        with torch.no_grad():
            ua = (
                (anchors.detach() - mins[anchor_batch]) / extent[anchor_batch]
            ).clamp_(0.0, 1.0) * 2.0 - 1.0  # [M, 3] in [-1, 1]
        out = torch.zeros(
            anchors.shape[0], 3 * tf, device=device, dtype=feats.dtype
        )
        for scene in range(b):
            mask = anchor_batch == scene
            if not mask.any():
                continue
            gn = ua[mask]  # [Ms, 3]
            # grid_sample grid is (x, y): x indexes width (plane axis a1),
            # y indexes height (plane axis a0)
            grid = torch.stack(
                [
                    torch.stack([gn[:, a1], gn[:, a0]], dim=-1)
                    for (a0, a1) in self._PLANE_AXES
                ],
                dim=0,
            ).unsqueeze(1)  # [3, 1, Ms, 2]
            sampled = F.grid_sample(
                planes[scene],
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )  # [3, tf, 1, Ms]
            out[mask] = sampled.squeeze(2).permute(2, 0, 1).reshape(-1, 3 * tf)
        f_xy, f_xz, f_yz = out.split(tf, dim=-1)
        return self.triplane_fuse(
            torch.cat([f_xy, f_xz, f_yz, f_xy * f_xz * f_yz], dim=-1)
        )

    def _level_modes(self) -> list[str]:
        """Per-level splat/query stencil: grid_splat_mode everywhere, except
        the finest level when grid_fine_splat_mode is set."""
        modes = [self.cfg.grid_splat_mode] * len(self.voxel_sizes)
        if self.cfg.grid_fine_splat_mode:
            modes[0] = self.cfg.grid_fine_splat_mode
        return modes

    def _coarse_source_multiscale(
        self, points, fine_feats, batch_idx, anchors, anchor_batch, depth
    ):
        """Coarse-source ablations (docs/EXPERIMENT_NGP.md): the finest level
        is built and queried exactly as in the reference, but the coarse slot
        is derived from the fine grid itself (pool / smooth / radius mean) or
        from geometric statistics — never by re-splatting learned point
        features at the coarse scale. Defined for the 2-level (fine + coarse)
        model; level_proj's coarse slice is unused (shapes and param counts
        unchanged, as in grid_dup_fine)."""
        assert self.cfg.grid_num_levels == 2, "grid_coarse_source needs 2 levels"
        source = self.cfg.grid_coarse_source
        fine_size, coarse_size = self.voxel_sizes

        keys, cell_feats, _ = build_level_table(
            points, fine_feats, batch_idx, fine_size, self._level_modes()[0]
        )
        fine_q, _ = query_level_table(
            keys, cell_feats, anchors, anchor_batch, fine_size
        )

        if source == "geom":
            coarse_q = self._geom_coarse(
                points, batch_idx, anchors, anchor_batch, depth, coarse_size
            )
        else:
            cell_pts, cell_batch = table_cell_centers(keys, fine_size)
            if source == "pool_fine":
                # hard-binned 3D average pooling of the fine grid into the
                # standard coarse grid, standard trilinear query
                ckeys, cfeats, _ = build_level_table(
                    cell_pts, cell_feats, cell_batch, coarse_size, "nearest"
                )
                coarse_q, _ = query_level_table(
                    ckeys, cfeats, anchors, anchor_batch, coarse_size
                )
            elif source == "smooth_fine":
                # fixed Gaussian low-pass, spatial support ~ coarse_size
                coarse_q = gaussian_smooth_query(
                    cell_pts, cell_feats, cell_batch, anchors, anchor_batch,
                    grid_h=coarse_size / 2.0, sigma=0.35 * coarse_size,
                )
            elif source == "radius_fine":
                # anchor-centred mean of fine cells within ~r (no coarse grid)
                coarse_q = radius_mean_query(
                    cell_pts, cell_feats, cell_batch, anchors, anchor_batch,
                    radius=0.1, bin_size=0.05,
                )
            else:
                raise ValueError(f"unknown grid_coarse_source: {source}")
        return torch.cat([fine_q, coarse_q], dim=-1)

    def _geom_coarse(
        self, points, batch_idx, anchors, anchor_batch, depth, coarse_size
    ):
        """Geometry-only coarse field: the standard coarse grid + trilinear
        splat/query, but cells hold statistics of the splatted point geometry
        (position and log-depth first/second moments, log point mass) plus
        query occupancy — no image/appearance content. Fully detached; the
        10-d descriptor is zero-padded to grid_feat_dim (the fusion decoder's
        first linear layer supplies any remapping)."""
        with torch.no_grad():
            # depth is [b, v, h, w]; flattening matches the (b v n) point order
            logd = depth.reshape(-1).clamp_min(1e-4).log().unsqueeze(-1)
            g = torch.cat(
                [points, points.square(), logd, logd.square()], dim=-1
            )
            keys, cfeats, cmass = build_level_table(
                points, g, batch_idx, coarse_size, self.cfg.grid_splat_mode
            )
            cfeats = torch.cat(
                [cfeats, torch.log1p(cmass).unsqueeze(-1) / 5.0], dim=-1
            )
            q, occ = query_level_table(
                keys, cfeats, anchors, anchor_batch, coarse_size
            )
            pos_mean, pos_sq = q[:, :3], q[:, 3:6]
            d_mean, d_sq, logcnt = q[:, 6:7], q[:, 7:8], q[:, 8:9]
            rel = (pos_mean - anchors) / coarse_size
            pos_std = (pos_sq - pos_mean.square()).clamp_min(0.0).sqrt() / coarse_size
            d_std = (d_sq - d_mean.square()).clamp_min(0.0).sqrt()
            geom = torch.cat(
                [rel, pos_std, d_mean, d_std, logcnt, occ.unsqueeze(-1)], dim=-1
            )
            return F.pad(geom, (0, self.cfg.grid_feat_dim - geom.shape[1]))

    def _sparse_to_batched(self, features, coordinates, batch_size, return_mask=False):
        device = features.device
        _, c = features.shape

        if batch_size == 1:
            # single scene: no per-batch masking/padding needed
            batched_features = features.unsqueeze(0).unsqueeze(0)
            if return_mask:
                valid_mask = torch.ones(
                    1, 1, features.shape[0], dtype=torch.bool, device=device
                )
                return batched_features, valid_mask
            return batched_features

        batch_features_list = []
        max_voxels = 0
        for batch_idx in range(batch_size):
            mask = coordinates[:, 0] == batch_idx
            batch_feats = features[mask]
            batch_features_list.append(batch_feats)
            max_voxels = max(max_voxels, batch_feats.shape[0])

        batched_features = torch.zeros(batch_size, 1, max_voxels, c, device=device)
        if return_mask:
            valid_mask = torch.zeros(
                batch_size, 1, max_voxels, dtype=torch.bool, device=device
            )

        for batch_idx, batch_feats in enumerate(batch_features_list):
            n_voxels = batch_feats.shape[0]
            batched_features[batch_idx, 0, :n_voxels, :] = batch_feats
            if return_mask:
                valid_mask[batch_idx, 0, :n_voxels] = True

        if return_mask:
            return batched_features, valid_mask
        return batched_features

    def _gaussians_from_depth(self, context, out, depth, b, v):
        """3D stage: anchors + multi-res features -> raw Gaussians (adapter
        output), shared between the final and intermediate depth branches."""
        fused, unique_coords, aggregated_points, voxel_rgb, surfel_normals, surfel_scales = (
            self._ngp_voxel_features(context, out, depth, b, v)
        )
        if self.cfg.pointwise_head:
            # per-voxel head: no sparse tensor / MinkowskiEngine involved
            raw_F = self.gaussian_head(fused)
            raw_C = unique_coords.int()
        else:
            sparse_fused = ME.SparseTensor(
                features=fused,
                coordinates=unique_coords.int(),
                tensor_stride=1,
                device=fused.device,
            )
            raw = self.gaussian_head(sparse_fused)
            raw_F, raw_C = raw.F, raw.C

        gaussian_params, valid_mask = self._sparse_to_batched(
            raw_F, raw_C, b, return_mask=True
        )
        batched_points = self._sparse_to_batched(aggregated_points, raw_C, b)

        opacity_raw = gaussian_params[..., :1]
        opacity_raw = torch.where(
            valid_mask.unsqueeze(-1),
            opacity_raw,
            torch.full_like(opacity_raw, -20.0),
        )
        opacities = opacity_raw.sigmoid().unsqueeze(-1)  # [b, 1, N_max, 1, 1]
        raw_gaussians = gaussian_params[..., 1:]
        raw_gaussians = rearrange(
            raw_gaussians, "... (srf c) -> ... srf c", srf=self.cfg.num_surfaces
        )

        surfel_kwargs = {}
        if self.cfg.surfel:
            surfel_kwargs = dict(
                normals=self._sparse_to_batched(surfel_normals, raw_C, b),
                base_scales=self._sparse_to_batched(surfel_scales, raw_C, b),
            )

        # per-voxel mean RGB from the fused voxelization scatter; the adapter's
        # point_colors path is identical to its own (second) projection pass
        point_colors = self._sparse_to_batched(voxel_rgb, raw_C, b).squeeze(1)

        return self.gaussian_adapter.forward(
            extrinsics=context["extrinsics"],
            intrinsics=context["intrinsics"],
            opacities=opacities,
            raw_gaussians=rearrange(raw_gaussians, "b v r srf c -> b v r srf () c"),
            point_colors=point_colors,
            depth=depth,
            coordinate=raw_C,
            points=batched_points,
            voxel_resolution=self.cfg.voxel_resolution,
            **surfel_kwargs,
        )

    @staticmethod
    def _flatten_gaussians(adapter_gaussians) -> Gaussians:
        scales_mul = getattr(adapter_gaussians, "scales_mul", None)
        return Gaussians(
            rearrange(
                adapter_gaussians.means, "b v r srf spp xyz -> b (v r srf spp) xyz"
            ),
            rearrange(
                adapter_gaussians.covariances,
                "b v r srf spp i j -> b (v r srf spp) i j",
            ),
            rearrange(
                adapter_gaussians.harmonics,
                "b v r srf spp c d_sh -> b (v r srf spp) c d_sh",
            ),
            rearrange(
                adapter_gaussians.opacities, "b v r srf spp -> b (v r srf spp)"
            ),
            scales_mul=None
            if scales_mul is None
            else rearrange(scales_mul, "b v r srf spp c -> b (v r srf spp) c"),
        )

    # ------------------------------------------------------------------
    def _image_side_infer(self, image, near, far, intrinsics, extrinsics):
        """Inference-only 2D image side: images -> (per-pixel feature map
        `out` fp32 [BV, C, H, W], depth fp32 [B, V, H, W]).

        Same math as the eager path in `forward` (incl. the fp16 autocast
        region when cfg.encoder_half), but restricted to pure tensor ops with
        static shapes and no host syncs, so it is CUDA-graph capturable."""
        b, v = image.shape[:2]

        if v > 3:
            xyzs = extrinsics[:, :, :3, -1]
            cameras_dist_index = torch.argsort(torch.cdist(xyzs, xyzs, p=2))
            nn_matrix = cameras_dist_index[:, :, :(self.cfg.local_mv_match + 1)]
        else:
            nn_matrix = None

        use_half = self.cfg.encoder_half and image.is_cuda
        side_stream = None
        if self.cfg.stream_parallel and image.is_cuda:
            side_stream = getattr(self, "_side_stream", None)
            if side_stream is None:
                # default priority: raising the side stream's priority
                # measured slightly worse (47.0 vs 46.7 ms full-graph)
                self._side_stream = side_stream = torch.cuda.Stream()

        def _upsample_fn(mono_intermediate, cnn_all_scales, mv_features):
            return self.feature_upsampler(
                mono_intermediate,
                cnn_features=cnn_all_scales[::-1],
                mv_features=mv_features[0]
                if self.cfg.num_scales == 1
                else mv_features[::-1],
            )

        with torch.autocast("cuda", dtype=torch.float16, enabled=use_half):
            results_dict = self.depth_predictor(
                image,
                attn_splits_list=[self.cfg.multiview_trans_attn_split],
                min_depth=1. / far,
                max_depth=1. / near,
                intrinsics=intrinsics,
                extrinsics=extrinsics,
                nn_matrix=nn_matrix,
                side_stream=side_stream,
                upsample_fn=_upsample_fn if side_stream is not None else None,
            )
            depth = results_dict['depth_preds'][-1]
            stage_timer.mark("glue_2d")

            features = results_dict.pop("features_upsampled", None)
            if features is not None:
                # join: produced on the side stream, consumed here
                torch.cuda.current_stream().wait_event(
                    results_dict.pop("features_upsampled_event")
                )
            else:
                features = _upsample_fn(
                    results_dict["features_mono_intermediate"],
                    results_dict["features_cnn_all_scales"],
                    results_dict["features_mv"],
                )
            stage_timer.mark("dpt_feature_upsampler")

            match_prob = results_dict['match_probs'][-1]
            match_prob = torch.max(match_prob, dim=1, keepdim=True)[0]
            match_prob = F.interpolate(match_prob, size=depth.shape[-2:], mode='nearest')

            img_bv = rearrange(image, "b v c h w -> (b v) c h w")
            concat = torch.cat((
                img_bv.to(features.dtype),
                rearrange(depth, "b v h w -> (b v) () h w").to(features.dtype),
                match_prob.to(features.dtype),
                features,
            ), dim=1)
            out = self.gaussian_regressor(concat)
            out = torch.cat([
                out,
                img_bv.to(out.dtype),
                features.to(out.dtype),
                match_prob.to(out.dtype),
            ], dim=1)
            stage_timer.mark("gaussian_regressor")

        return out.float(), depth.float()

    _GRAPH_INPUTS = ("image", "near", "far", "intrinsics", "extrinsics")

    def _image_side_graphed(self, context):
        """Replay the CUDA-graph-captured image side (capturing lazily on the
        first call per input shape). Returns (out, depth); the tensors are the
        graph's static output buffers — fully consumed within this forward."""
        # _graph_slot: extra key component so a caller (pipelined serving,
        # scripts/bench_throughput.py) can hold several independent graph
        # instances with separate static buffers; 0 = default single-graph
        key = (getattr(self, "_graph_slot", 0), tuple(context["image"].shape))
        cache = getattr(self, "_graph_cache", None)
        if cache is None:
            self._graph_cache = cache = {}
        entry = cache.get(key)
        if entry is None:
            static_in = {k: context[k].clone() for k in self._GRAPH_INPUTS}

            def run():
                return self._image_side_infer(
                    static_in["image"], static_in["near"], static_in["far"],
                    static_in["intrinsics"], static_in["extrinsics"],
                )

            # warm up on a side stream (cudnn autotune, autocast caches, ...)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    run()
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            # relaxed: capture-illegal ops (pageable H2D copies of constants,
            # library-internal syncs) execute unrecorded instead of aborting;
            # everything input-dependent is pure device work, and correctness
            # is validated end-to-end (parity + full-eval metrics)
            with torch.cuda.graph(graph, capture_error_mode="relaxed"):
                static_out = run()
            entry = (graph, static_in, static_out)
            cache[key] = entry

        graph, static_in, static_out = entry
        for k in self._GRAPH_INPUTS:
            static_in[k].copy_(context[k])
        graph.replay()
        return static_out

    # ------------------------------------------------------------------
    def _static_3d_supported(self, b: int) -> bool:
        cfg = self.cfg
        return (
            cfg.static_3d
            and b == 1
            and not cfg.grid_base_only
            and not cfg.surfel
            and not cfg.use_triplane
            and not cfg.grid_dup_fine
            and not cfg.grid_shuffle_coarse
            and not cfg.grid_use_hash
            and cfg.grid_coarse_pool == "mean"
            and cfg.grid_coarse_source == "splat"
        )

    def _gaussians_static(self, context, out, depth, b, v):
        """Static-shape 3D stage (numerically equivalent to
        `_gaussians_from_depth`): every per-voxel tensor is padded to
        N = B*V*H*W rows, dead rows carry finite values and exactly-zero
        opacity. No host syncs, no MinkowskiEngine — CUDA-graph capturable
        (the head calibration runs once, eagerly, on the first call)."""
        device = out.device
        c = out.shape[1]
        voxel_resolution = self.cfg.voxel_resolution

        points, batch_idx = self._unproject(context, depth, b, v)
        stage_timer.mark("unproject")
        feats_flat = rearrange(out, "(b v) c h w -> (b v) (h w) c", b=b, v=v)
        feats_flat = feats_flat.reshape(-1, c)

        with torch.no_grad():
            quantized = torch.round(points / voxel_resolution).long()
            slot_keys, unique_coords, inverse, counts, valid, _ = static_voxelize(
                quantized, batch_idx
            )
        stage_timer.mark("voxelize")
        n_pad = slot_keys.shape[0]

        rgb_flat = rearrange(context["image"], "b v c h w -> (b v h w) c")
        packed_cols = torch.cat([feats_flat, points, rgb_flat], dim=1)
        aggregated = torch.zeros(n_pad, packed_cols.shape[1], device=device)
        aggregated.scatter_add_(
            0, inverse.unsqueeze(1).expand(-1, packed_cols.shape[1]), packed_cols
        )
        aggregated = aggregated / counts.clamp_min(1).view(-1, 1).float()
        aggregated_feats, anchors, voxel_rgb = aggregated.split([c, 3, 3], dim=1)
        # park dead anchors far away: their Gaussians are invisible (exactly
        # zero opacity) but a mean at the origin can sit right in front of a
        # camera and blow up the rasterizer's tile coverage
        anchors = torch.where(
            valid.unsqueeze(-1), anchors, torch.full_like(anchors, 1e6)
        )
        stage_timer.mark("mean_pool")

        level_feats = self.level_proj(feats_flat)
        feats_per_level = list(level_feats.split(self.cfg.grid_feat_dim, dim=-1))
        anchor_batch = unique_coords[:, 0].clamp(0, b - 1)
        if self.cfg.grid_fine_from_base:
            gfd = self.cfg.grid_feat_dim
            fine_q = torch.zeros(n_pad, gfd, device=device)
            fine_q.scatter_add_(
                0, inverse.unsqueeze(1).expand(-1, gfd), feats_per_level[0]
            )
            fine_q = fine_q / counts.clamp_min(1).view(-1, 1).float()
            stage_timer.mark("fine_level")
            if self.cfg.grid_num_levels > 1:
                coarse_q = static_multires_splat_query(
                    points,
                    feats_per_level[1:],
                    batch_idx,
                    anchors,
                    anchor_batch,
                    self.voxel_sizes[1:],
                    mode=self.cfg.grid_splat_mode,
                )
                multiscale = torch.cat([fine_q, coarse_q], dim=-1)
            else:
                multiscale = fine_q
            stage_timer.mark("coarse_splat_query")
        else:
            multiscale = static_multires_splat_query(
                points,
                feats_per_level,
                batch_idx,
                anchors,
                anchor_batch,
                self.voxel_sizes,
                mode=self._level_modes(),
            )

        fused = self.grid_decoder(torch.cat([multiscale, aggregated_feats], dim=-1))
        fused = fused + aggregated_feats
        stage_timer.mark("fusion_mlp")

        if self.cfg.pointwise_head:
            raw_params = self.gaussian_head(fused)  # [n_pad, P], per-voxel MLP
        else:
            if not hasattr(self, "_static_head"):
                self._static_head = StaticSparseHead(self.gaussian_head)
            if not self._static_head._ready:
                self._static_head.calibrate(fused.shape[1], device)
            raw_params = self._static_head(fused, slot_keys, valid)  # [n_pad, P]
        stage_timer.mark("pointwise_head")

        raw = raw_params.unsqueeze(0).unsqueeze(0)  # [1, 1, n_pad, P]
        # dead rows: exactly-zero opacity (invisible to the rasterizer)
        opacities = (
            raw[..., :1].sigmoid() * valid.view(1, 1, -1, 1).to(raw.dtype)
        ).unsqueeze(-1)  # [1, 1, n_pad, 1, 1]
        raw_gaussians = rearrange(
            raw[..., 1:], "b v r (srf c) -> b v r srf () c",
            srf=self.cfg.num_surfaces,
        )

        adapter_out = self.gaussian_adapter.forward(
            extrinsics=context["extrinsics"],
            intrinsics=context["intrinsics"],
            opacities=opacities,
            raw_gaussians=raw_gaussians,
            point_colors=voxel_rgb.unsqueeze(0),  # [1, n_pad, 3]
            depth=depth,
            coordinate=None,
            points=anchors.unsqueeze(0).unsqueeze(0),  # [1, 1, n_pad, 3]
            voxel_resolution=voxel_resolution,
        )
        stage_timer.mark("adapter")
        return adapter_out

    def _encoder_graphed(self, context, b, v):
        """Replay the full encoder (image side + static 3D stage) as one CUDA
        graph. Captures lazily per input shape; the static head calibration
        (which uses MinkowskiEngine) happens during the eager warmup."""
        key = ("full", getattr(self, "_graph_slot", 0), tuple(context["image"].shape))
        cache = getattr(self, "_graph_cache", None)
        if cache is None:
            self._graph_cache = cache = {}
        entry = cache.get(key)
        if entry is None:
            static_in = {k: context[k].clone() for k in self._GRAPH_INPUTS}

            def run():
                out, depth = self._image_side_infer(
                    static_in["image"], static_in["near"], static_in["far"],
                    static_in["intrinsics"], static_in["extrinsics"],
                )
                adapter_gaussians = self._gaussians_static(
                    static_in, out, depth, b, v
                )
                gaussians = self._flatten_gaussians(adapter_gaussians)
                return gaussians, depth

            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    run()
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, capture_error_mode="relaxed"):
                static_out = run()
            entry = (graph, static_in, static_out)
            cache[key] = entry

        graph, static_in, static_out = entry
        for k in self._GRAPH_INPUTS:
            static_in[k].copy_(context[k])
        graph.replay()
        if not getattr(self, "_pipelined", False):
            # keep the harness's wall-clock attribution honest (replay is
            # async); skipped in pipelined serving (scripts/bench_throughput.py)
            torch.cuda.synchronize()
        return static_out

    # ------------------------------------------------------------------
    def forward(
        self,
        context: dict,
        global_step: int,
        deterministic: bool = False,
        visualization_dump: Optional[dict] = None,
        scene_names: Optional[list] = None,
        ues_voxelnet: bool = True,
    ):
        b, v, _, h, w = context["image"].shape

        # inference fast paths (CUDA graphs / static 3D)
        if (
            (self.cfg.cuda_graph_2d or self.cfg.cuda_graph_full or self.cfg.static_3d)
            and not torch.is_grad_enabled()
            and not self.cfg.train_depth_only
            and context["image"].is_cuda
        ):
            use_static = self._static_3d_supported(b)
            if self.cfg.cuda_graph_full and use_static:
                # ONE graph replays image side + 3D stage
                gaussians, depth = self._encoder_graphed(context, b, v)
            else:
                if self.cfg.cuda_graph_2d:
                    out, depth = self._image_side_graphed(context)
                else:
                    out, depth = self._image_side_infer(
                        context["image"], context["near"], context["far"],
                        context["intrinsics"], context["extrinsics"],
                    )
                if use_static:
                    adapter_gaussians = self._gaussians_static(context, out, depth, b, v)
                else:
                    adapter_gaussians = self._gaussians_from_depth(context, out, depth, b, v)
                gaussians = self._flatten_gaussians(adapter_gaussians)
            if self.cfg.return_depth:
                return {
                    "gaussians": gaussians,
                    "depths": depth,
                }
            return gaussians

        if v > 3:
            with torch.no_grad():
                xyzs = context["extrinsics"][:, :, :3, -1].detach()
                cameras_dist_matrix = torch.cdist(xyzs, xyzs, p=2)
                cameras_dist_index = torch.argsort(cameras_dist_matrix)
                cameras_dist_index = cameras_dist_index[:, :, :(self.cfg.local_mv_match + 1)]
        else:
            cameras_dist_index = None

        def _run_depth_predictor(image, min_depth, max_depth, intrinsics,
                                 extrinsics, nn_matrix):
            return self.depth_predictor(
                image,
                attn_splits_list=[self.cfg.multiview_trans_attn_split],
                min_depth=min_depth,
                max_depth=max_depth,
                intrinsics=intrinsics,
                extrinsics=extrinsics,
                nn_matrix=nn_matrix,
            )

        # lazily compile the static-shape 2D conv stacks (first inference
        # forward only; the checkpoint is already loaded by then)
        if (
            self.cfg.torch_compile
            and not torch.is_grad_enabled()
            and not getattr(self, "_conv_stacks_compiled", False)
        ):
            import torch._dynamo as _dynamo

            # any residual inductor codegen failure falls back to eager
            # instead of crashing inference
            _dynamo.config.suppress_errors = True
            # NOTE: the cost-volume UNet (dp.regressor) is excluded — its
            # custom checkpoint wrapper + attention trips a torch 2.4
            # inductor codegen bug (tensor ** pow with dynamic shapes)
            dp = self.depth_predictor
            # NOTE: compiling the mono ViT (whole module or per-block) was
            # measured to change nothing (47.0 ms unchanged) — its cost is
            # kernel latency that inductor does not compress here.
            dp.backbone = torch.compile(dp.backbone, dynamic=False)
            dp.upsampler = torch.compile(dp.upsampler, dynamic=False)
            dp.mono_pyramid = torch.compile(dp.mono_pyramid, dynamic=False)
            dp.mv_pyramid = torch.compile(dp.mv_pyramid, dynamic=False)
            for i in range(len(dp.depth_head)):
                dp.depth_head[i] = torch.compile(dp.depth_head[i], dynamic=False)
            self.feature_upsampler = torch.compile(
                self.feature_upsampler, dynamic=False
            )
            self.gaussian_regressor = torch.compile(
                self.gaussian_regressor, dynamic=False
            )
            if self.cfg.static_3d:
                # static shapes: fuse the adapter's elementwise chain (and
                # the pointwise head); guard cost is irrelevant under
                # cuda_graph_full (python never runs at replay)
                self.gaussian_adapter = torch.compile(
                    self.gaussian_adapter, dynamic=False
                )
                if self.cfg.pointwise_head:
                    self.gaussian_head = torch.compile(
                        self.gaussian_head, dynamic=False
                    )
            self._conv_stacks_compiled = True

        # fp16 autocast over the 2D image-side network at inference; depth
        # values are pinned to fp32 inside the depth predictor and everything
        # 3D (unprojection, voxelization, splat/query, adapter) runs after
        # this region in fp32. Training (grad enabled) stays fp32.
        use_half = (
            self.cfg.encoder_half
            and not torch.is_grad_enabled()
            and context["image"].is_cuda
        )
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_half):
            if self.cfg.grad_checkpointing and torch.is_grad_enabled():
                # Checkpoint the whole depth/matching stack (no BatchNorm/dropout
                # inside, pure autograd): identical math, activations recomputed
                # in backward. Needed to fit high view counts in 80 GB.
                results_dict = torch.utils.checkpoint.checkpoint(
                    _run_depth_predictor,
                    context["image"],
                    1. / context["far"],
                    1. / context["near"],
                    context["intrinsics"],
                    context["extrinsics"],
                    cameras_dist_index,
                    use_reentrant=False,
                )
            else:
                results_dict = _run_depth_predictor(
                    context["image"],
                    1. / context["far"],
                    1. / context["near"],
                    context["intrinsics"],
                    context["extrinsics"],
                    cameras_dist_index,
                )

            depth_preds = results_dict['depth_preds']
            depth = depth_preds[-1]

            if self.cfg.train_depth_only:
                depths = rearrange(depth, "b v h w -> b v (h w) () ()")

                if self.cfg.supervise_intermediate_depth and len(depth_preds) > 1:
                    num_depths = len(depth_preds)
                    intermediate_depths = torch.cat(depth_preds[:(num_depths - 1)], dim=0)
                    intermediate_depths = rearrange(
                        intermediate_depths, "b v h w -> b v (h w) () ()")
                    depths = torch.cat((intermediate_depths, depths), dim=0)
                    b *= num_depths

                depths = rearrange(
                    depths, "b v (h w) srf s -> b v h w srf s", h=h, w=w
                ).squeeze(-1).squeeze(-1)

                return {"gaussians": None, "depths": depths}

            # features [BV, C, H, W]
            features = self.feature_upsampler(
                results_dict["features_mono_intermediate"],
                cnn_features=results_dict["features_cnn_all_scales"][::-1],
                mv_features=results_dict["features_mv"][0]
                if self.cfg.num_scales == 1
                else results_dict["features_mv"][::-1],
            )

            match_prob = results_dict['match_probs'][-1]
            match_prob = torch.max(match_prob, dim=1, keepdim=True)[0]
            match_prob = F.interpolate(match_prob, size=depth.shape[-2:], mode='nearest')

            img_bv = rearrange(context["image"], "b v c h w -> (b v) c h w")
            concat = torch.cat((
                img_bv.to(features.dtype),
                rearrange(depth, "b v h w -> (b v) () h w").to(features.dtype),
                match_prob.to(features.dtype),
                features,
            ), dim=1)
            out = self.gaussian_regressor(concat)
            out = torch.cat([
                out,
                img_bv.to(out.dtype),
                features.to(out.dtype),
                match_prob.to(out.dtype),
            ], dim=1)  # [BV, C, H, W]

        # boundary to the fp32 3D stage
        out = out.float()
        depth = depth.float()

        adapter_gaussians = self._gaussians_from_depth(context, out, depth, b, v)
        gaussians = self._flatten_gaussians(adapter_gaussians)

        # [B, V, H*W, 1, 1]
        depths = rearrange(depth, "b v h w -> b v (h w) () ()")

        if self.cfg.supervise_intermediate_depth and len(depth_preds) > 1:
            intermediate_depth = depth_preds[0]
            intermediate_gaussians = self._flatten_gaussians(
                self._gaussians_from_depth(context, out, intermediate_depth, b, v)
            )
        else:
            intermediate_gaussians = None

        if self.cfg.return_depth:
            depths = rearrange(
                depths, "b v (h w) srf s -> b v h w srf s", h=h, w=w
            ).squeeze(-1).squeeze(-1)

            result = {"gaussians": gaussians, "depths": depths}
            if intermediate_gaussians is not None:
                result["intermediate_gaussians"] = intermediate_gaussians
            return result

        return gaussians

    def get_data_shim(self) -> DataShim:
        def data_shim(batch: BatchedExample) -> BatchedExample:
            batch = apply_patch_shim(
                batch,
                patch_size=self.cfg.shim_patch_size * self.cfg.downscale_factor,
            )
            return batch

        return data_shim

    @property
    def sampler(self):
        return None
