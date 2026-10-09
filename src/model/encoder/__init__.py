from typing import Optional, Union

from .encoder import Encoder

from .encoder_volsplat import EncoderVolSplat, EncoderVolSplatCfg
from .encoder_volsplat_ngp import EncoderVolSplatNGP, EncoderVolSplatNGPCfg


from .visualization.encoder_visualizer import EncoderVisualizer
from .visualization.encoder_visualizer_depthsplat import EncoderVisualizerVolSplat

# "volsplat":     the original VolSplat encoder (sparse 3D U-Net), kept as the
#                 retrained baseline / paired-comparison anchor.
# "volsplat_ngp": the LoCoSplat encoder (two fixed grids + pointwise fusion MLP;
#                 see config/experiment/locosplat_re10k.yaml for the recipe).
ENCODERS = {
    "volsplat": (EncoderVolSplat, EncoderVisualizerVolSplat),
    "volsplat_ngp": (EncoderVolSplatNGP, EncoderVisualizerVolSplat),
}

EncoderCfg = Union[
    EncoderVolSplatNGPCfg,
    EncoderVolSplatCfg,
]


def get_encoder(cfg: EncoderCfg) -> tuple[Encoder, Optional[EncoderVisualizer]]:
    encoder, visualizer = ENCODERS[cfg.name]
    encoder = encoder(cfg)
    if visualizer is not None:
        visualizer = visualizer(cfg.visualizer, encoder)
    return encoder, visualizer
