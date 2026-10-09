import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import CNNEncoder
from .vit_fpn import ViTFeaturePyramid
from .mv_transformer import (
    MultiViewFeatureTransformer,
    batch_features_camera_parameters,
)
from .fused_sweep import fused_sweep_available, fused_sweep_corr
from .matching import (
    compute_sweep_grid,
    invert_se3,
    warp_with_pose_depth_candidates,
)
from .utils import mv_feature_add_position
from .dpt_head import DPTHead
from .ldm_unet.unet import UNetModel, AttentionBlock
from einops import rearrange



def gather_ref_tgt(features_bv, intrinsics, extrinsics, nn_matrix, b, v):
    """Tensorized equivalent of `batch_features_camera_parameters`: the
    reference rows are `features_bv` itself (already batch-major (b v) order,
    which is exactly what the legacy per-view unbind/stack rebuilt), and the
    neighbor rows come from one fancy-indexing gather.

    features_bv: [BV, C, H, W]; intrinsics: [B, V, 3, 3];
    extrinsics: [B, V, 4, 4]; nn_matrix: [B, V, M+1] (column 0 = self) or
    None (-> all other views in ascending view order, as in the legacy code).
    Returns (ref_features [BV, ...], ref_intrinsics, ref_extrinsics,
    tgt_features [BV, M, ...], tgt_intrinsics, tgt_extrinsics).
    """
    device = features_bv.device
    if nn_matrix is not None:
        nbr = nn_matrix[:, :, 1:].long()  # [B, V, M]
    else:
        ar = torch.arange(v, device=device)
        nbr = ar.view(1, -1).expand(v, -1)
        nbr = nbr[~torch.eye(v, dtype=torch.bool, device=device)].view(v, v - 1)
        nbr = nbr.unsqueeze(0).expand(b, -1, -1)  # [B, V, V-1]
    m = nbr.shape[-1]
    bi = torch.arange(b, device=device).view(b, 1, 1)

    feats = rearrange(features_bv, "(b v) c h w -> b v c h w", b=b, v=v)
    c, h, w = feats.shape[-3:]
    tgt_features = feats[bi, nbr].reshape(b * v, m, c, h, w)
    tgt_intrinsics = intrinsics[bi, nbr].reshape(b * v, m, 3, 3)
    tgt_extrinsics = extrinsics[bi, nbr].reshape(b * v, m, 4, 4)
    return (
        features_bv,
        intrinsics.reshape(b * v, 3, 3),
        extrinsics.reshape(b * v, 4, 4),
        tgt_features,
        tgt_intrinsics,
        tgt_extrinsics,
    )


class MultiViewUniMatch(nn.Module):
    def __init__(
        self,
        num_scales=1,
        feature_channels=128,
        upsample_factor=8,
        lowest_feature_resolution=8,
        num_head=1,
        ffn_dim_expansion=4,
        num_transformer_layers=6,
        num_depth_candidates=128,
        vit_type="vits",
        unet_channels=128,
        unet_channel_mult=[1, 1, 1],
        unet_num_res_blocks=1,
        unet_attn_resolutions=[4],
        grid_sample_disable_cudnn=False,
        cost_volume_half=False,
        mvt_slim=False,
        fused_cost_volume=False,
        mono_input_size=0,
        mono_vits_interface=False,
        regressor_dwconv=False,
        **kwargs,
    ):
        super(MultiViewUniMatch, self).__init__()

        # gradient checkpointing for the mv transformer and cost-volume
        # blocks (set by the encoder; identical math, lower activation memory)
        self.use_grad_ckpt = False

        # build the plane-sweep cost volume in fp16 at inference (the warped
        # [BV*(V-1), C, D, H, W] volume is memory-bandwidth bound); training
        # (grad enabled) always stays fp32
        self.cost_volume_half = cost_volume_half

        # fuse sampling + correlation into one Triton kernel at inference
        # (never materializes the warped volume or the product tensor)
        self.fused_cost_volume = fused_cost_volume

        # ImageNet normalization constants (cached; not part of the ckpt)
        self.register_buffer(
            "_norm_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_norm_std",
            torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1),
            persistent=False,
        )

        # CNN
        self.feature_channels = feature_channels
        self.num_scales = num_scales
        self.lowest_feature_resolution = lowest_feature_resolution
        self.upsample_factor = upsample_factor

        # monocular backbones: final
        self.vit_type = vit_type
        # 0 = original behavior (resize input to the nearest multiple of 14,
        # 252 at 256px). >0 (multiple of 14): run the mono ViT at a reduced
        # resolution — fewer tokens, same pretrained weights ("medium mono")
        self.mono_input_size = mono_input_size

        # cost volume
        self.num_depth_candidates = num_depth_candidates

        # upsampler
        vit_feature_channel_dict = {"vits": 384, "vitb": 768, "vitl": 1024}

        vit_feature_channel = vit_feature_channel_dict[vit_type]

        # vitb backbone + vits-width interface: project the 4 intermediate
        # ViT features to 384 channels (new 1x1 convs, applied inside
        # _mono_branch so the side-stream path stays self-contained) and
        # build every downstream consumer (mono pyramid, UNet concat, DPT
        # upsampler) at vits sizes
        self.mono_vits_interface = mono_vits_interface and vit_type != "vits"
        if self.mono_vits_interface:
            backbone_channel = vit_feature_channel
            vit_feature_channel = vit_feature_channel_dict["vits"]
            self.mono_proj = nn.ModuleList(
                nn.Conv2d(backbone_channel, vit_feature_channel, 1)
                for _ in range(4)
            )

        # CNN  
        self.backbone = CNNEncoder(
            output_dim=feature_channels,
            num_output_scales=num_scales,
            downsample_factor=upsample_factor,
            lowest_scale=lowest_feature_resolution,
            return_all_scales=True,
        )

        # Transformer
        # mvt_slim (retrain-required): standard C->4C->C FFN, no shifted
        # windows (zero-init depthwise convs mix across window borders)
        self.transformer = MultiViewFeatureTransformer(
            num_layers=num_transformer_layers,
            d_model=feature_channels,
            nhead=num_head,
            ffn_dim_expansion=ffn_dim_expansion,
            use_shift=not mvt_slim,
            slim_ffn=mvt_slim,
            window_mix_dwconv=mvt_slim,
        )

        if self.num_scales > 1:
            # generate multi-scale features
            self.mv_pyramid = ViTFeaturePyramid(
                in_channels=128, scale_factors=[2**i for i in range(self.num_scales)]
            )

        # monodepth
        encoder = vit_type  # can also be 'vitb' or 'vitl'
        self.pretrained = torch.hub.load(
            "facebookresearch/dinov2", "dinov2_{:}14".format(encoder)
        )

        del self.pretrained.mask_token  # unused

        if self.num_scales > 1:
            # generate multi-scale features
            self.mono_pyramid = ViTFeaturePyramid(
                in_channels=vit_feature_channel,
                scale_factors=[2**i for i in range(self.num_scales)],
            )

        # UNet regressor
        self.regressor = nn.ModuleList()
        self.regressor_residual = nn.ModuleList()
        self.depth_head = nn.ModuleList()

        for i in range(self.num_scales):
            curr_depth_candidates = num_depth_candidates // (4**i)
            cnn_feature_channels = 128 - (32 * i)
            mv_transformer_feature_channels = 128 // (2**i)

            mono_feature_channels = vit_feature_channel // (2**i)

            # concat(cost volume, cnn feature, mv feature, mono feature)
            in_channels = (
                curr_depth_candidates
                + cnn_feature_channels
                + mv_transformer_feature_channels
                + mono_feature_channels
            )

            # unet channels
            channels = unet_channels // (2**i)

            # unet channel mult & unet_attn_resolutions
            if i > 0:
                unet_channel_mult = unet_channel_mult + [1]
                unet_attn_resolutions = [x * 2 for x in unet_attn_resolutions]

            # unet
            modules = [
                nn.Conv2d(in_channels, channels, 3, 1, 1),
                nn.GroupNorm(8, channels),
                nn.GELU(),
            ]

            modules.append(
                UNetModel(
                    image_size=None,
                    in_channels=channels,
                    model_channels=channels,
                    out_channels=channels,
                    num_res_blocks=unet_num_res_blocks,
                    attention_resolutions=unet_attn_resolutions,
                    channel_mult=unet_channel_mult,
                    num_head_channels=32,
                    dims=2,
                    postnorm=False,
                    num_frames=2,
                    use_cross_view_self_attn=True,
                    resblock_dwconv=regressor_dwconv,
                )
            )

            modules.append(nn.Conv2d(channels, channels, 3, 1, 1))

            self.regressor.append(nn.Sequential(*modules))

            # regressor residual
            self.regressor_residual.append(nn.Conv2d(in_channels, channels, 1))

            # depth head
            self.depth_head.append(
                nn.Sequential(
                    nn.Conv2d(
                        channels, channels * 2, 3, 1, 1, padding_mode="replicate"
                    ),
                    nn.GELU(),
                    nn.Conv2d(
                        channels * 2,
                        curr_depth_candidates,
                        3,
                        1,
                        1,
                        padding_mode="replicate",
                    ),
                )
            )

        # upsampler
        # concat(lowres_depth, cnn feature, mv feature, mono feature)
        in_channels = (
            1
            + cnn_feature_channels
            + mv_transformer_feature_channels
            + mono_feature_channels
        )

        model_configs = {
            "vits": {
                "in_channels": 384,
                "features": 32,
                "out_channels": [48, 96, 192, 384],
            },
            "vitb": {
                "in_channels": 768,
                "features": 48,
                "out_channels": [96, 192, 384, 768],
            },
            "vitl": {
                "in_channels": 1024,
                "features": 64,
                "out_channels": [128, 256, 512, 1024],
            },
        }

        self.upsampler = DPTHead(
            **model_configs["vits" if self.mono_vits_interface else vit_type],
            downsample_factor=upsample_factor,
            num_scales=num_scales,
        )

        self.grid_sample_disable_cudnn = grid_sample_disable_cudnn

    def normalize_images(self, images):
        """Normalize image to match the pretrained UniMatch model.
        images: (B, V, C, H, W)
        """
        shape = [*[1] * (images.dim() - 3), 3, 1, 1]
        return (images - self._norm_mean.view(shape)) / self._norm_std.view(shape)

    def extract_feature(self, images):
        # images: [B, V, C, H, W]
        b, v = images.shape[:2]
        concat = rearrange(images, "b v c h w -> (b v) c h w")
        # list of [BV, C, H, W], resolution from high to low
        features = self.backbone(concat)
        # reverse: resolution from low to high
        features = features[::-1]

        return features

    def forward(
        self,
        images,
        attn_splits_list=None,
        intrinsics=None,
        min_depth=1.0 / 0.5,  # inverse depth range
        max_depth=1.0 / 100,
        num_depth_candidates=128,
        extrinsics=None,
        nn_matrix=None,
        side_stream=None,
        upsample_fn=None,
        **kwargs,
    ):
        # side_stream (inference only): run the mono-ViT branch — and, when
        # `upsample_fn` is given, the DPT feature upsampler — on a side CUDA
        # stream, overlapped with the backbone->MVT->cost-volume chain.
        # Fork/join via events: math-identical, and legal inside CUDA-graph
        # capture (event edges are captured as graph dependencies).

        from src.misc import stage_timer

        results_dict = {}
        depth_preds = []
        match_probs = []

        stage_timer.mark("begin")
        # first normalize images
        images = self.normalize_images(images)
        b, v, _, ori_h, ori_w = images.shape

        # update the num_views in unet attention, useful for random input views
        set_num_views(self.regressor, num_views=v)

        # NOTE: in this codebase, intrinsics are normalized by image width and height
        # in unimatch's codebase: https://github.com/autonomousvision/unimatch, no normalization
        intrinsics = intrinsics.clone()    # 调整内参矩阵（从归一化坐标还原到像素坐标）
        intrinsics[:, :, 0] *= ori_w # fx *= width
        intrinsics[:, :, 1] *= ori_h # fy *= height

        # max_depth, min_depth: [B, V] -> [BV]
        max_depth = max_depth.view(-1)
        min_depth = min_depth.view(-1)

        def _mono_branch():
            # mono (DepthAnything DINOv2) features; depends only on `images`
            ori_h, ori_w = images.shape[-2:]
            if self.mono_input_size > 0:
                resize_h = resize_w = self.mono_input_size
            else:
                resize_h, resize_w = ori_h // 14 * 14, ori_w // 14 * 14
            concat = rearrange(images, "b v c h w -> (b v) c h w")
            concat = F.interpolate(
                concat, (resize_h, resize_w), mode="bilinear", align_corners=True
            )

            intermediate_layer_idx = {
                "vits": [2, 5, 8, 11],
                "vitb": [2, 5, 8, 11],
                "vitl": [4, 11, 17, 23],
            }

            mono_intermediate_features = list(
                self.pretrained.get_intermediate_layers(
                    concat, intermediate_layer_idx[self.vit_type],
                    return_class_token=False,
                )
            )

            for i in range(len(mono_intermediate_features)):
                curr_features = (
                    mono_intermediate_features[i]
                    .reshape(concat.shape[0], resize_h // 14, resize_w // 14, -1)
                    .permute(0, 3, 1, 2)
                    .contiguous()
                )
                # project to vits width at token resolution (1x1 conv and
                # bilinear resize commute, so pre-resize is the cheap spot)
                if self.mono_vits_interface:
                    curr_features = self.mono_proj[i](curr_features)
                # resize to 1/8 resolution
                curr_features = F.interpolate(
                    curr_features,
                    (ori_h // 8, ori_w // 8),
                    mode="bilinear",
                    align_corners=True,
                )
                mono_intermediate_features[i] = curr_features

            # last mono feature
            mono_features = mono_intermediate_features[-1]

            if self.lowest_feature_resolution == 4:
                mono_features = F.interpolate(
                    mono_features, scale_factor=2, mode="bilinear",
                    align_corners=True,
                )

            if self.num_scales > 1:
                features_list_mono = self.mono_pyramid(mono_features)
            else:
                features_list_mono = [mono_features]
            return mono_intermediate_features, features_list_mono

        ev_mono = None
        if side_stream is not None:
            # fork: side stream starts once the normalized images are ready.
            # (Forking after the backbone instead — to let its convs run
            # uncontended — measured worse: 48.1 vs 46.7 ms full-graph.)
            ev_images = torch.cuda.Event()
            ev_images.record()
            side_stream.wait_event(ev_images)
            with torch.cuda.stream(side_stream):
                mono_intermediate_features, features_list_mono = _mono_branch()
                ev_mono = torch.cuda.Event()
                ev_mono.record()

        # list of features, resolution low to high
        # list of [BV, C, H, W]
        features_list_cnn = self.extract_feature(images)
        stage_timer.mark("cnn_backbone")
        features_list_cnn_all_scales = features_list_cnn
        features_list_cnn = features_list_cnn[: self.num_scales]
        results_dict.update({"features_cnn_all_scales": features_list_cnn_all_scales})
        results_dict.update({"features_cnn": features_list_cnn})

        # mv transformer features
        # add position to features
        attn_splits = attn_splits_list[0]

        # [BV, C, H, W] 在CNN特征上添加位置编码
        features_cnn_pos = mv_feature_add_position(
            features_list_cnn[0], attn_splits, self.feature_channels
        )

        # list of [B, C, H, W]
        features_list = list(
            torch.unbind(
                rearrange(features_cnn_pos, "(b v) c h w -> b v c h w", b=b, v=v), dim=1
            )
        )
        features_list_mv = self.transformer(  # 多视图Transformer融合
            features_list,
            attn_num_splits=attn_splits,
            nn_matrix=nn_matrix,
            use_grad_ckpt=self.use_grad_ckpt,
        )

        features_mv = rearrange(
            torch.stack(features_list_mv, dim=1), "b v c h w -> (b v) c h w"
        )  # [BV, C, H, W]

        if self.num_scales > 1:
            # multi-scale mv features: resolution from low to high
            # list of [BV, C, H, W]
            features_list_mv = self.mv_pyramid(features_mv)
        else:
            features_list_mv = [features_mv]

        results_dict.update({"features_mv": features_list_mv})
        stage_timer.mark("mv_transformer")

        if side_stream is None:
            mono_intermediate_features, features_list_mono = _mono_branch()
        elif upsample_fn is not None:
            # the DPT feature upsampler needs mono + cnn + mv features only
            # (no depth): run it on the side stream too, overlapped with the
            # cost-volume/UNet/depth chain below
            ev_mv = torch.cuda.Event()
            ev_mv.record()
            side_stream.wait_event(ev_mv)
            with torch.cuda.stream(side_stream):
                upsampled = upsample_fn(
                    mono_intermediate_features,
                    features_list_cnn_all_scales,
                    features_list_mv,
                )
                ev_upsampled = torch.cuda.Event()
                ev_upsampled.record()
            results_dict.update({
                "features_upsampled": upsampled,
                "features_upsampled_event": ev_upsampled,
            })

        results_dict.update({"features_mono_intermediate": mono_intermediate_features})
        results_dict.update({"features_mono": features_list_mono})
        stage_timer.mark("mono_vit")

        depth = None

        for scale_idx in range(self.num_scales):
            stage_timer.mark("glue_2d")
            downsample_factor = self.upsample_factor * (
                2 ** (self.num_scales - 1 - scale_idx)
            )

            # scale intrinsics
            intrinsics_curr = intrinsics.clone()  # [B, V, 3, 3]
            intrinsics_curr[:, :, :2] = intrinsics_curr[:, :, :2] / downsample_factor

            # build cost volume
            features_mv = features_list_mv[scale_idx]  # [BV, C, H, W]

            # ref: [BV, C, H, W], [BV, 3, 3], [BV, 4, 4]
            # tgt: [BV, V-1, C, H, W], [BV, V-1, 3, 3], [BV, V-1, 4, 4]
            (
                ref_features,
                ref_intrinsics,
                ref_extrinsics,
                tgt_features,
                tgt_intrinsics,
                tgt_extrinsics,
            ) = gather_ref_tgt(
                features_mv, intrinsics_curr, extrinsics, nn_matrix, b, v
            )

            b_new, _, c, h, w = tgt_features.size()

            # relative pose
            # extrinsics: c2w (kept out of autocast: camera geometry stays fp32)
            with torch.autocast("cuda", enabled=False):
                # closed-form SE(3) inverse: torch.inverse launches cuSOLVER
                # with a host sync, which breaks CUDA-graph capture
                pose_curr = torch.matmul(
                    invert_se3(tgt_extrinsics), ref_extrinsics.unsqueeze(1)
                )  # [BV, V-1, 4, 4]

            if scale_idx > 0:
                # 2x upsample depth
                assert depth is not None
                depth = F.interpolate(   #[6, 1, 64, 112]
                    depth, scale_factor=2, mode="bilinear", align_corners=True
                ).detach()

            num_depth_candidates = self.num_depth_candidates // (4**scale_idx)

            # generate depth candidates
            if scale_idx == 0:
                # min_depth, max_depth: [BV]
                depth_interval = (max_depth - min_depth) / (
                    self.num_depth_candidates - 1
                )  # [BV]

                linear_space = (
                    torch.linspace(
                        # created on-device (capture-safe), fp32 under autocast
                        0, 1, num_depth_candidates,
                        device=min_depth.device, dtype=min_depth.dtype,
                    )
                    .view(1, num_depth_candidates, 1, 1)
                )  # [1, D, 1, 1]

                depth_candidates = min_depth.view(-1, 1, 1, 1) + linear_space * (
                    max_depth - min_depth
                ).view(
                    -1, 1, 1, 1
                )  # [BV, D, 1, 1]
                
                # results_dict.update({"depth_candidates": depth_candidates})
                
            else:
                # half interval each scale
                depth_interval = (     #间隔缩小一半
                    (max_depth - min_depth)
                    / (self.num_depth_candidates - 1)
                    / (2**scale_idx)
                )  # [BV]
                # [BV, 1, 1, 1]
                depth_interval = depth_interval.view(-1, 1, 1, 1)

                # [BV, 1, H, W]
                depth_range_min = (
                    depth - depth_interval * (num_depth_candidates // 2)
                ).clamp(min=min_depth.view(-1, 1, 1, 1))
                depth_range_max = (
                    depth + depth_interval * (num_depth_candidates // 2 - 1)
                ).clamp(max=max_depth.view(-1, 1, 1, 1))

                linear_space = (
                    torch.linspace(
                        # created on-device (capture-safe), fp32 under autocast
                        0, 1, num_depth_candidates,  # 32
                        device=min_depth.device, dtype=min_depth.dtype,
                    )
                    .view(1, num_depth_candidates, 1, 1)
                )  # [1, D, 1, 1]
                depth_candidates = depth_range_min + linear_space * (
                    depth_range_max - depth_range_min
                )  # [BV, D, H, W]

            if scale_idx == 0:
                # [BV*(V-1), D, H, W]
                depth_candidates_curr = (
                    depth_candidates.unsqueeze(1)
                    .repeat(1, tgt_features.size(1), 1, h, w)
                    .view(-1, num_depth_candidates, h, w)
                )
            else:
                depth_candidates_curr = (
                    depth_candidates.unsqueeze(1)
                    .repeat(1, tgt_features.size(1), 1, 1, 1)
                    .view(-1, num_depth_candidates, h, w)
                )

            intrinsics_input = ref_intrinsics.unsqueeze(1).repeat(
                1, tgt_features.size(1), 1, 1
            )  # [BV, V-1, 3, 3]
            # 将目标视图特征变形到参考视图坐标系
            def _build_cost_volume_impl(
                ref_features, tgt_features, intrinsics_input, pose_curr,
                depth_candidates_curr,
            ):
                b_loc, v_loc, c_loc = tgt_features.shape[:3]
                # the [BV*(V-1), C, D, H, W] warped volume is bandwidth-bound;
                # at inference, sample and correlate it in fp16 (sums
                # accumulate in fp32; the sampling grid is normalized to
                # [-1, 1] where fp16 quantization is < 0.02 px). Training
                # (grad enabled) keeps the original fp32 math.
                half = self.cost_volume_half and not torch.is_grad_enabled()
                ref = ref_features.half() if half else ref_features
                tgt = tgt_features.half() if half else tgt_features

                if (
                    self.fused_cost_volume
                    and not torch.is_grad_enabled()
                    and fused_sweep_available()
                ):
                    # one kernel: bilinear-sample + correlate + mean over
                    # neighbors; no warped volume / product materialization
                    grid = compute_sweep_grid(
                        rearrange(intrinsics_input, "b v ... -> (b v) ..."),
                        rearrange(pose_curr, "b v ... -> (b v) ..."),
                        1.0 / depth_candidates_curr,
                    )  # [BV*(V-1), D, H*W, 2]
                    return fused_sweep_corr(ref, tgt, grid)

                warped_tgt_features = warp_with_pose_depth_candidates(
                    rearrange(tgt, "b v ... -> (b v) ..."),
                    rearrange(intrinsics_input, "b v ... -> (b v) ..."),
                    rearrange(pose_curr, "b v ... -> (b v) ..."),
                    1.0 / depth_candidates_curr,  # convert inverse depth to depth
                    grid_sample_disable_cudnn=self.grid_sample_disable_cudnn,
                )  # [BV*(V-1), C, D, H, W]

                # ref: [BV, C, H, W]
                # warped: [BV*(V-1), C, D, H, W] -> [BV, V-1, C, D, H, W]
                warped_tgt_features = rearrange(
                    warped_tgt_features,
                    "(b v) ... -> b v ...",
                    b=b_loc,
                    v=v_loc,
                )
                # [BV, V-1, D, H, W] -> [BV, D, H, W]
                # average cross other views
                cost_volume = (
                    (ref.unsqueeze(-3).unsqueeze(1) * warped_tgt_features).sum(2)
                    / (c_loc**0.5)
                ).mean(1)
                return cost_volume.float() if half else cost_volume

            def _build_cost_volume(*args):
                # warping geometry (bmm on intrinsics/pose) must stay fp32;
                # the (optional) fp16 feature volume is controlled manually
                # inside, independent of the outer autocast region
                with torch.autocast("cuda", enabled=False):
                    return _build_cost_volume_impl(*args)

            if self.use_grad_ckpt and torch.is_grad_enabled():
                # The [BV*(V-1), C, D, H, W] warped volume dominates activation
                # memory at high view counts (~12 GiB per scale at 24 views).
                # Compute it in view chunks, each under its own checkpoint:
                # identical math (the correlation is per-view independent), but
                # the transient shrinks to ~2 GiB and is recomputed in backward.
                v_t = tgt_features.size(1)
                dc = depth_candidates_curr.view(
                    b_new, v_t, *depth_candidates_curr.shape[1:]
                )
                chunk = 4
                parts = []
                for s in range(0, b_new, chunk):
                    e = min(s + chunk, b_new)
                    parts.append(
                        torch.utils.checkpoint.checkpoint(
                            _build_cost_volume,
                            ref_features[s:e],
                            tgt_features[s:e],
                            intrinsics_input[s:e],
                            pose_curr[s:e],
                            dc[s:e].reshape(-1, *depth_candidates_curr.shape[1:]),
                            use_reentrant=False,
                        )
                    )
                cost_volume = torch.cat(parts, dim=0)
            else:
                cost_volume = _build_cost_volume(
                    ref_features, tgt_features, intrinsics_input, pose_curr,
                    depth_candidates_curr,
                )
            stage_timer.mark("cost_volume")

            # regressor
            features_cnn = features_list_cnn[scale_idx]  # [BV, C, H, W]

            if ev_mono is not None and scale_idx == 0:
                # join: first main-stream consumer of the mono features
                torch.cuda.current_stream().wait_event(ev_mono)
            features_mono = features_list_mono[scale_idx]  # [BV, C, H, W]

            concat = torch.cat(
                (cost_volume.to(features_mv.dtype), features_cnn, features_mv, features_mono),
                dim=1,
            )

            out = self.regressor[scale_idx](concat) + self.regressor_residual[
                scale_idx
            ](concat)
            stage_timer.mark("unet_regressor")

            # depth pred
            match_prob = F.softmax(
                self.depth_head[scale_idx](out), dim=1
            )  # [BV, D, H, W]
            match_probs.append(match_prob)
            
            ##############对深度的概率进行插值###############
            # if scale_idx == 0:
            #     pdf = F.interpolate(
            #         match_prob,
            #         scale_factor=downsample_factor,
            #         mode="bilinear",
            #         align_corners=True,
            #         )
            #     # results_dict.update({"pdf": pdf})
            #     results_dict.update({"pdf": match_prob})    #[B, 128, 32, 56]

            if scale_idx == 0:
                # [BV, D, H, W]
                depth_candidates = depth_candidates.repeat(1, 1, h, w)
            depth = (match_prob * depth_candidates).sum(
                dim=1, keepdim=True
            )  # [BV, 1, H, W]
            stage_timer.mark("depth_head")

            # upsample to the original resolution for supervison at training time only
            if self.training and scale_idx < self.num_scales - 1:
                depth_bilinear = F.interpolate(
                    depth,
                    scale_factor=downsample_factor,
                    mode="bilinear",
                    align_corners=True,
                )
                depth_preds.append(depth_bilinear)
                

            # final output, learned upsampler
            if scale_idx == self.num_scales - 1:
                residual_depth = self.upsampler(
                    mono_intermediate_features,
                    # resolution high to low
                    cnn_features=features_list_cnn_all_scales[::-1],
                    mv_features=(
                        features_mv if self.num_scales == 1 else features_list_mv[::-1]
                    ),
                    depth=depth,
                ).float()  # depth values stay fp32 under autocast

                depth_bilinear = F.interpolate(
                    depth,
                    scale_factor=self.upsample_factor,
                    mode="bilinear",
                    align_corners=True,
                )
                depth = (depth_bilinear + residual_depth).clamp(
                    min=min_depth.view(-1, 1, 1, 1), max=max_depth.view(-1, 1, 1, 1)
                )
                stage_timer.mark("dpt_depth_head")
               

                depth_preds.append(depth)

        # convert inverse depth to depth
        for i in range(len(depth_preds)):
            depth_pred = 1.0 / depth_preds[i].squeeze(1)  # [BV, H, W]
            depth_preds[i] = rearrange(
                depth_pred, "(b v) ... -> b v ...", b=b, v=v
            )  # [B, V, H, W]

        results_dict.update({"depth_preds": depth_preds})
        results_dict.update({"match_probs": match_probs})

        return results_dict


def set_num_views(module, num_views):
    if isinstance(module, AttentionBlock):
        module.attention.n_frames = num_views
    elif (
        isinstance(module, nn.ModuleList)
        or isinstance(module, nn.Sequential)
        or isinstance(module, nn.Module)
    ):
        for submodule in module.children():
            set_num_views(submodule, num_views)
