from dataclasses import dataclass

import torch
from jaxtyping import Float
from torch import Tensor

from ..dataset.types import BatchedExample
from ..model.decoder.decoder import DecoderOutput
from ..model.types import Gaussians
from .loss import Loss


@dataclass
class LossScaleCfg:
    weight: float


@dataclass
class LossScaleCfgWrapper:
    scale: LossScaleCfg


class LossScale(Loss[LossScaleCfg, LossScaleCfgWrapper]):
    """Regularizes the surfel (2DGS) tangential scale multipliers toward 1,
    symmetrically in log-space fashion (x -> (x-1)^2 above 1, (1/x-1)^2 below),
    as in external/SurfSplat."""

    def forward(
        self,
        prediction: DecoderOutput,
        batch: BatchedExample,
        gaussians: Gaussians,
        global_step: int,
        valid_depth_mask: Tensor | None = None,
    ) -> Float[Tensor, ""]:
        assert gaussians.scales_mul is not None, (
            "loss=scale requires the surfel encoder (model.encoder.surfel=true)"
        )
        scl = gaussians.scales_mul.abs().contiguous().view(-1)

        greater_than_one = scl[scl > 1] - 1
        less_than_one = 1 / scl[scl < 1] - 1

        loss = torch.cat([greater_than_one**2, less_than_one**2])
        if loss.numel() == 0:
            return torch.zeros((), device=scl.device, dtype=scl.dtype)
        return self.cfg.weight * loss.mean()
