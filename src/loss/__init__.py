from .loss import Loss
from .loss_lpips import LossLpips, LossLpipsCfgWrapper
from .loss_match import LossMatch, LossMatchCfgWrapper
from .loss_mse import LossMse, LossMseCfgWrapper
from .loss_scale import LossScale, LossScaleCfgWrapper

LOSSES = {
    LossLpipsCfgWrapper: LossLpips,
    LossMseCfgWrapper: LossMse,
    LossScaleCfgWrapper: LossScale,
    LossMatchCfgWrapper: LossMatch,
}

LossCfgWrapper = (
    LossLpipsCfgWrapper
    | LossMseCfgWrapper
    | LossScaleCfgWrapper
    | LossMatchCfgWrapper
)


def get_losses(cfgs: list[LossCfgWrapper]) -> list[Loss]:
    return [LOSSES[type(cfg)](cfg) for cfg in cfgs]
