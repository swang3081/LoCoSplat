from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Float
from torch import Tensor

from ..dataset.types import BatchedExample
from ..model.decoder.decoder import DecoderOutput
from ..model.encoder.unimatch.backbone import CNNEncoder
from ..model.encoder.unimatch.matching import warp_with_pose_depth_candidates
from ..model.encoder.unimatch.mv_transformer import (
    MultiViewFeatureTransformer,
    batch_features_camera_parameters,
)
from ..model.encoder.unimatch.utils import mv_feature_add_position
from ..model.types import Gaussians
from .loss import Loss


@dataclass
class LossMatchCfg:
    weight: float
    num_depth_candidates: int
    local_mv_match: int
    feature_channels: int
    num_transformer_layers: int
    lowest_feature_resolution: int
    attn_splits: int
    pretrained_weights: Optional[str]
    grad_checkpointing: bool


@dataclass
class LossMatchCfgWrapper:
    match: LossMatchCfg


class LossMatch(Loss[LossMatchCfg, LossMatchCfgWrapper]):
    """Multi-view match-probability consistency loss.

    Both the GT target images and the rendered target images are passed
    through the same frozen GMFlow-pretrained matching feature extractor
    (CNN backbone + multi-view transformer, identical modules/weights to the
    init of the encoder's MultiViewUniMatch), and a plane-sweep correlation
    cost volume over the same inverse-depth hypotheses yields per-pixel depth
    matching distributions P(x, y, d) = softmax_d(corr). The loss is
    mean |P_render - P_gt|. Cameras, the nearest-view nn_matrix
    (local_mv_match neighbors) and depth hypotheses are shared between the
    two branches; the GT branch runs under no_grad, the rendered branch keeps
    gradients through the frozen matcher back to the renderer/encoder.
    """

    def __init__(self, cfg: LossMatchCfgWrapper) -> None:
        super().__init__(cfg)
        if self.cfg.weight == 0:
            # weight 0 must reproduce the original behavior exactly: no
            # parameters registered, forward returns a constant zero
            return
        self.backbone = CNNEncoder(
            output_dim=self.cfg.feature_channels,
            num_output_scales=1,
            lowest_scale=self.cfg.lowest_feature_resolution,
        )
        self.transformer = MultiViewFeatureTransformer(
            num_layers=self.cfg.num_transformer_layers,
            d_model=self.cfg.feature_channels,
            nhead=1,
            ffn_dim_expansion=4,
        )
        if self.cfg.pretrained_weights is not None:
            state = torch.load(self.cfg.pretrained_weights, map_location="cpu")
            if "model" in state:
                state = state["model"]
            result = self.load_state_dict(state, strict=False)
            n_loaded = len(state) - len(result.unexpected_keys)
            print(
                f"loss=match: loaded {n_loaded}/{len(state)} tensors from "
                f"{self.cfg.pretrained_weights}; "
                f"{len(result.missing_keys)} params left at init"
            )
        for p in self.parameters():
            p.requires_grad_(False)

    def _match_probs(
        self,
        images: Tensor,  # [B, V, 3, H, W], range [0, 1]
        intrinsics: Tensor,  # [B, V, 3, 3], normalized
        extrinsics: Tensor,  # [B, V, 4, 4], c2w
        near: Tensor,  # [B, V]
        far: Tensor,  # [B, V]
        nn_matrix: Optional[Tensor],  # [B, V, local_mv_match + 1]
    ) -> Tensor:
        b, v = images.shape[:2]

        # normalize as in MultiViewUniMatch.normalize_images
        mean = images.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = images.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        x = (rearrange(images, "b v c h w -> (b v) c h w") - mean) / std

        feats = self.backbone(x)[0]  # [BV, C, h, w]
        feats = mv_feature_add_position(
            feats, self.cfg.attn_splits, self.cfg.feature_channels
        )
        feats_list = list(
            torch.unbind(rearrange(feats, "(b v) c h w -> b v c h w", b=b, v=v), dim=1)
        )
        feats_mv = self.transformer(
            feats_list,
            attn_num_splits=self.cfg.attn_splits,
            nn_matrix=nn_matrix,
            use_grad_ckpt=self.cfg.grad_checkpointing,
        )  # list of [B, C, h, w]

        h, w = feats_mv[0].shape[-2:]
        # normalized intrinsics -> pixel intrinsics at the feature resolution
        intr = intrinsics.clone()
        intr[:, :, 0] = intr[:, :, 0] * w
        intr[:, :, 1] = intr[:, :, 1] * h

        (
            ref_features,
            _,
            ref_extrinsics,
            tgt_features,
            _,
            tgt_extrinsics,
        ) = batch_features_camera_parameters(
            feats_mv,
            list(torch.unbind(intr, dim=1)),
            list(torch.unbind(extrinsics, dim=1)),
            nn_matrix=nn_matrix,
        )  # ref: [BV, ...], tgt: [BV, V', ...] in (b v)-major order

        bv = ref_features.shape[0]
        n_tgt = tgt_features.shape[1]
        pose = torch.matmul(
            tgt_extrinsics.inverse(), ref_extrinsics.unsqueeze(1)
        )  # [BV, V', 4, 4]
        intr_input = (
            torch.stack(list(torch.unbind(intr, dim=1)), dim=1)
            .view(-1, 3, 3)
            .unsqueeze(1)
            .repeat(1, n_tgt, 1, 1)
        )  # [BV, V', 3, 3] (all views share intrinsics per scene, as upstream)

        # inverse-depth hypotheses: linspace(1/far, 1/near, D), as at scale 0
        # of MultiViewUniMatch
        d = self.cfg.num_depth_candidates
        min_depth = (1.0 / far).view(-1)  # [BV]
        max_depth = (1.0 / near).view(-1)  # [BV]
        linear_space = torch.linspace(
            0, 1, d, device=images.device, dtype=images.dtype
        ).view(1, d, 1, 1)
        depth_candidates = min_depth.view(-1, 1, 1, 1) + linear_space * (
            max_depth - min_depth
        ).view(-1, 1, 1, 1)  # [BV, D, 1, 1]
        depth_candidates_curr = (
            depth_candidates.unsqueeze(1).repeat(1, n_tgt, 1, h, w)
        )  # [BV, V', D, h, w]

        def _build_cost_volume(ref_f, tgt_f, intr_in, pose_in, cand):
            b_loc, v_loc, c_loc = tgt_f.shape[:3]
            warped = warp_with_pose_depth_candidates(
                rearrange(tgt_f, "b v ... -> (b v) ..."),
                rearrange(intr_in, "b v ... -> (b v) ..."),
                rearrange(pose_in, "b v ... -> (b v) ..."),
                1.0 / rearrange(cand, "b v ... -> (b v) ..."),
            )  # [BV*V', C, D, h, w]
            warped = rearrange(warped, "(b v) ... -> b v ...", b=b_loc, v=v_loc)
            return (
                (ref_f.unsqueeze(-3).unsqueeze(1) * warped).sum(2) / (c_loc**0.5)
            ).mean(1)  # [b_loc, D, h, w]

        # the [BV*V', C, D, h, w] warped volume dominates memory; compute it in
        # ref-view chunks, checkpointed when gradients are needed (identical
        # math, recomputed in backward) — same scheme as MultiViewUniMatch
        chunk = 4
        parts = []
        for s in range(0, bv, chunk):
            e = min(s + chunk, bv)
            if self.cfg.grad_checkpointing and torch.is_grad_enabled():
                parts.append(
                    torch.utils.checkpoint.checkpoint(
                        _build_cost_volume,
                        ref_features[s:e],
                        tgt_features[s:e],
                        intr_input[s:e],
                        pose[s:e],
                        depth_candidates_curr[s:e],
                        use_reentrant=False,
                    )
                )
            else:
                parts.append(
                    _build_cost_volume(
                        ref_features[s:e],
                        tgt_features[s:e],
                        intr_input[s:e],
                        pose[s:e],
                        depth_candidates_curr[s:e],
                    )
                )
        cost_volume = torch.cat(parts, dim=0)  # [BV, D, h, w]

        return F.softmax(cost_volume, dim=1)  # P(x, y, d)

    def forward(
        self,
        prediction: DecoderOutput,
        batch: BatchedExample,
        gaussians: Gaussians,
        global_step: int,
        valid_depth_mask: Tensor | None = None,
    ) -> Float[Tensor, ""]:
        if self.cfg.weight == 0:
            return torch.zeros(
                (), device=prediction.color.device, dtype=prediction.color.dtype
            )

        target = batch["target"]
        images_gt = target["image"]
        images_render = prediction.color
        b, v = images_gt.shape[:2]

        # nearest-view selection, same convention as the encoder
        if v > 3:
            with torch.no_grad():
                xyzs = target["extrinsics"][:, :, :3, -1].detach()
                dist = torch.cdist(xyzs, xyzs, p=2)
                nn_matrix = torch.argsort(dist)[:, :, : (self.cfg.local_mv_match + 1)]
        else:
            nn_matrix = None

        with torch.no_grad():
            p_gt = self._match_probs(
                images_gt,
                target["intrinsics"],
                target["extrinsics"],
                target["near"],
                target["far"],
                nn_matrix,
            )
        p_render = self._match_probs(
            images_render,
            target["intrinsics"],
            target["extrinsics"],
            target["near"],
            target["far"],
            nn_matrix,
        )

        return self.cfg.weight * (p_render - p_gt).abs().mean()
