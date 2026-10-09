from dataclasses import dataclass

import torch
from einops import einsum, rearrange
from jaxtyping import Float
from torch import Tensor, nn
import torch.nn.functional as F

from ....geometry.projection import get_world_rays
from ....misc.sh_rotation import rotate_sh
from .gaussians import build_covariance
from .me_fea import project_features_to_me
from typing import Tuple, Optional 
from ....geometry.projection import sample_voxel_grid


@dataclass
class Gaussians:
    means: Float[Tensor, "*batch 3"]
    covariances: Float[Tensor, "*batch 3 3"]
    scales: Float[Tensor, "*batch 3"]
    rotations: Float[Tensor, "*batch 4"]
    harmonics: Float[Tensor, "*batch 3 _"]
    opacities: Float[Tensor, " *batch"]
    # surfel (2DGS) variant only: learned tangential scale multipliers and
    # geometric surface normals (used by the scale-regularization loss / export)
    scales_mul: Optional[Tensor] = None
    normals: Optional[Tensor] = None


@dataclass
class GaussianAdapterCfg:
    gaussian_scale_min: float
    gaussian_scale_max: float
    sh_degree: int
    # surfel (2DGS) variant: clamp range of the learned tangential scale
    # multiplier, scales_mul in [1/scl_mul_range, scl_mul_range]
    scl_mul_range: float = 3.0


class GaussianAdapter_depth(nn.Module):
    cfg: GaussianAdapterCfg

    def __init__(self, cfg: GaussianAdapterCfg):
        super().__init__()
        self.cfg = cfg

        # Create a mask for the spherical harmonics coefficients. This ensures that at
        # initialization, the coefficients are biased towards having a large DC
        # component and small view-dependent components.
        self.register_buffer(
            "sh_mask",
            torch.ones((self.d_sh,), dtype=torch.float32),
            persistent=False,
        )
        for degree in range(1, self.cfg.sh_degree + 1): 
            self.sh_mask[degree**2 : (degree + 1) ** 2] = 0.1 * 0.25**degree

    def forward(
        self,
        extrinsics: Tensor,
        intrinsics: Tensor | None,
        opacities: Tensor,
        raw_gaussians: Tensor, #[1, 1, N, 37]
        input_images: Tensor | None = None,
        depth : Tensor | None = None,
        coordinate: Optional[Tensor] = None,
        points: Optional[Tensor] = None,
        voxel_resolution: float = 0.01,
        point_colors: Optional[Tensor] = None,
        eps: float = 1e-8,
    ) :
    #-> Gaussians

        batch_dims = extrinsics.shape[:-2]
     
        b, v = batch_dims
        
        offset_xyz,scales, rotations, sh = raw_gaussians.split((3,3, 4, 3 * self.d_sh), dim=-1) #[1, 1, N,1, 1,c]

        scales = torch.clamp(F.softplus(scales - 4.),
            min=self.cfg.gaussian_scale_min,
            max=self.cfg.gaussian_scale_max,
            )

        # Normalize the quaternion features to yield a valid quaternion.
        rotations = rotations / (rotations.norm(dim=-1, keepdim=True) + eps)                          
        sh = rearrange(sh, "... (xyz d_sh) -> ... xyz d_sh", xyz=3)    # [1, 1, 256000, 1, 1, 3, 9]
        sh = sh.broadcast_to((*opacities.shape, 3, self.d_sh)) * self.sh_mask

        if point_colors is not None:
            # per-point SH DC injection (volume-free variant): each anchor's
            # own pixel color, no voxelization. point_colors: [b, N, 3]
            sh0 = RGB2SH(point_colors)
            sh[..., 0] = sh0.view(sh.shape[0], 1, -1, 1, 1, 3)
        elif input_images is not None :
            voxel_color, aggregated_points, counts = project_features_to_me(
                intrinsics = intrinsics,
                extrinsics = extrinsics,
                out = input_images,
                depth =  depth,
                voxel_resolution = voxel_resolution,
                b=b,v=v
            )
            # if torch.equal(coordinate, voxel_color.C):
            if coordinate.shape == voxel_color.C.shape:
                colors = voxel_color.F  # [N_total, C]

                if sh.shape[0] > 1 and sh.shape[2] != colors.shape[0]:
                    batch_size = sh.shape[0]
                    max_voxels = sh.shape[2]
                    device = colors.device

                    batched_colors = torch.zeros(batch_size, max_voxels, 3, device=device)

                    for batch_idx in range(batch_size):
                        mask = voxel_color.C[:, 0] == batch_idx
                        batch_colors = colors[mask]  # [N_i, 3]
                        n_voxels = batch_colors.shape[0]
                        batched_colors[batch_idx, :n_voxels, :] = batch_colors

                    sh0 = RGB2SH(batched_colors)  # [b, N_max, 3]
                    sh0_expanded = sh0.view(batch_size, 1, max_voxels, 1, 1, 3)  # [b, 1, N_max, 1, 1, 3]
                else:
                    sh0 = RGB2SH(colors)  
                    sh0_expanded = sh0.view(1, 1, -1, 1, 1, 3)  # [1,1,N,1,1,3]

                sh[..., 0] = sh0_expanded  
        
        
        # Create world-space covariance matrices.
        covariances = build_covariance(scales, rotations)  #[1, 1, 256000, 1, 1, 3, 3]
        
        xyz = points
        if xyz.ndim == 2:
            xyz = rearrange(xyz, "n c -> 1 1 n () () c")
        elif xyz.ndim == 4:
            xyz = rearrange(xyz, "b v n c -> b v n () () c")

        offset_xyz = offset_xyz.sigmoid() 
        offset_world = (offset_xyz - 0.5) *voxel_resolution*3  # [1,1,N,1,1, 3]

        means = xyz + offset_world  # [1,1,N, 1,1,3]
        
        return Gaussians(
            means=means,
            covariances=covariances,
            harmonics=sh,
            opacities=opacities,
            # NOTE: These aren't yet rotated into world space, but they're only used for
            # exporting Gaussians to ply files. This needs to be fixed...
            scales=scales,
            rotations=rotations.broadcast_to((*scales.shape[:-1], 4)),
        )

    def get_scale_multiplier(
        self,
        intrinsics: Float[Tensor, "*#batch 3 3"],
        pixel_size: Float[Tensor, "*#batch 2"],
        multiplier: float = 0.1,
    ) -> Float[Tensor, " *batch"]:
        xy_multipliers = multiplier * einsum(
            intrinsics[..., :2, :2].inverse(),
            pixel_size,
            "... i j, j -> ... i",
        )
        return xy_multipliers.sum(dim=-1)

    @property
    def d_sh(self) -> int:
        return (self.cfg.sh_degree + 1) ** 2

    @property
    def d_in(self) -> int:
        return 7 + 3 * self.d_sh


def RGB2SH(rgb):
    C0 = 0.28209479177387814
    return (rgb - 0.5) / C0


# ---------------------------------------------------------------------------
# Surfel (feed-forward 2DGS) variant, following external/SurfSplat: the
# Gaussian's orientation and tangential extent are derived geometrically from
# the predicted point map, the network only predicts a bounded 2-channel scale
# multiplier, and the normal-direction scale is pinned to gaussian_scale_min
# (a flat disk rendered by the standard 3DGS rasterizer).
# ---------------------------------------------------------------------------


def surfel_geometry(
    points: Float[Tensor, "b v h w 3"],
) -> Tuple[Float[Tensor, "b v h w 3"], Float[Tensor, "b v h w 2"]]:
    """Per-pixel surfel frame from the world-space point map (port of
    SurfSplat's pts2covariance): Sobel gradients of the point map span the
    local tangent plane; normal = grad_x x grad_y, flipped into the +z
    hemisphere (so per-voxel averaging cannot cancel opposite orientations);
    tangential base scales are the gradient magnitudes, i.e. roughly the
    pixel footprint on the surface."""
    b, v, h, w, c = points.shape
    assert c == 3

    sobel_x = torch.tensor(
        [[-1 / 8, 0, 1 / 8], [-2 / 8, 0, 2 / 8], [-1 / 8, 0, 1 / 8]],
        dtype=points.dtype, device=points.device,
    ).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    sobel_y = torch.tensor(
        [[-1 / 8, -2 / 8, -1 / 8], [0, 0, 0], [1 / 8, 2 / 8, 1 / 8]],
        dtype=points.dtype, device=points.device,
    ).view(1, 1, 3, 3).repeat(3, 1, 1, 1)

    pts = points.reshape(b * v, h, w, c).permute(0, 3, 1, 2)  # [(b v), 3, h, w]
    grad_x = F.conv2d(pts, sobel_x, groups=c)
    grad_y = F.conv2d(pts, sobel_y, groups=c)

    normals = torch.cross(grad_x, grad_y, dim=1)
    normals = F.pad(normals, (1, 1, 1, 1), mode="replicate")
    normals = F.normalize(normals.permute(0, 2, 3, 1), dim=-1)  # [(b v), h, w, 3]
    normals = normals * torch.where(normals[..., 2:3] < 0, -1.0, 1.0)

    grad_x = F.pad(grad_x, (1, 1, 1, 1), mode="replicate").clamp(min=-0.1, max=0.1)
    grad_y = F.pad(grad_y, (1, 1, 1, 1), mode="replicate").clamp(min=-0.1, max=0.1)
    scale_x = torch.sqrt(grad_x[:, 0] ** 2 + grad_x[:, 2] ** 2)
    scale_y = torch.sqrt(grad_y[:, 1] ** 2 + grad_y[:, 2] ** 2)
    scales = torch.stack((scale_x, scale_y), dim=-1)  # [(b v), h, w, 2]

    return normals.reshape(b, v, h, w, 3), scales.reshape(b, v, h, w, 2)


def rotation_from_normal(normal: Float[Tensor, "n 3"]) -> Float[Tensor, "n 3 3"]:
    """Rodrigues rotation taking (0, 0, 1) to the given normal (flipped into
    the +z hemisphere, so the rotation angle stays <= 90 deg and the formula
    is never singular). A zero normal (degenerate gradient) yields identity."""
    start = torch.tensor([0.0, 0.0, 1.0], device=normal.device, dtype=normal.dtype)
    start = start.expand_as(normal)
    normal = normal * torch.where(normal[:, 2:3] < 0, -1.0, 1.0)

    v = torch.cross(start, normal, dim=1)
    c = (start * normal).sum(dim=1)
    s = v.norm(dim=1)
    # normalized rotation axis (SurfSplat's original skips this normalization,
    # which makes its R only approximate; R = I + sin(t) K + (1 - cos(t)) K^2
    # requires K built from the unit axis)
    v = v / s.clamp_min(1e-12)[:, None]

    vx = torch.zeros((normal.shape[0], 3, 3), device=normal.device, dtype=normal.dtype)
    vx[:, 0, 1] = -v[:, 2]
    vx[:, 0, 2] = v[:, 1]
    vx[:, 1, 0] = v[:, 2]
    vx[:, 1, 2] = -v[:, 0]
    vx[:, 2, 0] = -v[:, 1]
    vx[:, 2, 1] = v[:, 0]

    eye = torch.eye(3, device=normal.device, dtype=normal.dtype).expand_as(vx)
    return eye + vx * s[:, None, None] + torch.bmm(vx, vx) * (1 - c)[:, None, None]


def quaternion_from_rotation(rot: Float[Tensor, "n 3 3"]) -> Float[Tensor, "n 4"]:
    """xyzw quaternion; safe for the <= 90 deg rotations produced above
    (trace >= 1). Only used for ply export."""
    w = torch.sqrt((1 + rot[:, 0, 0] + rot[:, 1, 1] + rot[:, 2, 2]).clamp_min(1e-8)) / 2
    x = (rot[:, 2, 1] - rot[:, 1, 2]) / (4 * w)
    y = (rot[:, 0, 2] - rot[:, 2, 0]) / (4 * w)
    z = (rot[:, 1, 0] - rot[:, 0, 1]) / (4 * w)
    return torch.stack((x, y, z, w), dim=1)


class SurfelAdapter_depth(GaussianAdapter_depth):
    """Feed-forward 2DGS adapter (SurfSplat recipe on the VolSplat pipeline).

    raw_gaussians = concat(offset_xyz(3), scales_mul(2), sh); rotation and
    tangential base scales come from the per-voxel surfel geometry (normals /
    base_scales, aggregated from the per-pixel point map), the normal-axis
    scale is pinned to gaussian_scale_min. SH / opacity / mean-offset handling
    is identical to GaussianAdapter_depth."""

    def forward(
        self,
        extrinsics: Tensor,
        intrinsics: Tensor | None,
        opacities: Tensor,
        raw_gaussians: Tensor,  # [b, 1, N, 1, 1, 5 + 3*d_sh]
        input_images: Tensor | None = None,
        depth: Tensor | None = None,
        coordinate: Optional[Tensor] = None,
        points: Optional[Tensor] = None,
        voxel_resolution: float = 0.01,
        point_colors: Optional[Tensor] = None,
        normals: Optional[Tensor] = None,      # [b, 1, N, 3] per-voxel unit normals
        base_scales: Optional[Tensor] = None,  # [b, 1, N, 2] per-voxel footprints
        eps: float = 1e-8,
    ):
        assert normals is not None and base_scales is not None

        batch_dims = extrinsics.shape[:-2]
        b, v = batch_dims

        offset_xyz, scales_mul, sh = raw_gaussians.split(
            (3, 2, 3 * self.d_sh), dim=-1
        )

        mul_range = self.cfg.scl_mul_range
        scales_mul = torch.clamp(
            F.softplus(scales_mul), min=1.0 / mul_range, max=mul_range
        )

        sh = rearrange(sh, "... (xyz d_sh) -> ... xyz d_sh", xyz=3)
        sh = sh.broadcast_to((*opacities.shape, 3, self.d_sh)) * self.sh_mask

        # SH DC injection from voxelized input colors, identical to the parent.
        if point_colors is not None:
            sh0 = RGB2SH(point_colors)
            sh[..., 0] = sh0.view(sh.shape[0], 1, -1, 1, 1, 3)
        elif input_images is not None:
            voxel_color, aggregated_points, counts = project_features_to_me(
                intrinsics=intrinsics,
                extrinsics=extrinsics,
                out=input_images,
                depth=depth,
                voxel_resolution=voxel_resolution,
                b=b, v=v,
            )
            if coordinate.shape == voxel_color.C.shape:
                colors = voxel_color.F

                if sh.shape[0] > 1 and sh.shape[2] != colors.shape[0]:
                    batch_size = sh.shape[0]
                    max_voxels = sh.shape[2]
                    device = colors.device

                    batched_colors = torch.zeros(batch_size, max_voxels, 3, device=device)
                    for batch_idx in range(batch_size):
                        mask = voxel_color.C[:, 0] == batch_idx
                        batch_colors = colors[mask]
                        n_voxels = batch_colors.shape[0]
                        batched_colors[batch_idx, :n_voxels, :] = batch_colors

                    sh0 = RGB2SH(batched_colors)
                    sh0_expanded = sh0.view(batch_size, 1, max_voxels, 1, 1, 3)
                else:
                    sh0 = RGB2SH(colors)
                    sh0_expanded = sh0.view(1, 1, -1, 1, 1, 3)

                sh[..., 0] = sh0_expanded

        # Geometric surfel frame: world-space rotation from the aggregated
        # normal, tangential scales = geometric footprint x learned multiplier,
        # normal-axis scale pinned to the minimum (flat disk).
        normals6 = rearrange(normals, "b v n c -> b v n () () c")
        base6 = rearrange(base_scales, "b v n c -> b v n () () c")

        scales_xy = base6 * scales_mul
        scales_z = self.cfg.gaussian_scale_min * torch.ones_like(scales_xy[..., :1])
        scales = torch.cat((scales_xy, scales_z), dim=-1)
        scales = torch.clamp(
            scales,
            min=self.cfg.gaussian_scale_min,
            max=self.cfg.gaussian_scale_max,
        )

        lead_shape = normals6.shape[:-1]
        rot_mats = rotation_from_normal(normals6.reshape(-1, 3))
        covariances = (
            rot_mats
            @ (scales.reshape(-1, 3) ** 2).diag_embed()
            @ rot_mats.transpose(-1, -2)
        ).reshape(*lead_shape, 3, 3)
        rotations = quaternion_from_rotation(rot_mats).reshape(*lead_shape, 4)

        xyz = points
        if xyz.ndim == 2:
            xyz = rearrange(xyz, "n c -> 1 1 n () () c")
        elif xyz.ndim == 4:
            xyz = rearrange(xyz, "b v n c -> b v n () () c")

        offset_xyz = offset_xyz.sigmoid()
        offset_world = (offset_xyz - 0.5) * voxel_resolution * 3
        means = xyz + offset_world

        return Gaussians(
            means=means,
            covariances=covariances,
            harmonics=sh,
            opacities=opacities,
            scales=scales,
            rotations=rotations,
            scales_mul=scales_mul,
            normals=normals6,
        )

    @property
    def d_in(self) -> int:
        return 2 + 3 * self.d_sh
