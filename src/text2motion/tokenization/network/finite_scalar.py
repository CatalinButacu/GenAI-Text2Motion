from __future__ import annotations

from typing import assert_never

from torch import nn

from text2motion.tokenization.contracts import (
    FiniteScalarStackLayout,
    TokenizerConfig,
)
from text2motion.tokenization.fsq_quantizer import (
    GroupedFiniteScalarQuantizer,
    ResidualFiniteScalarQuantizer,
)
from text2motion.tokenization.network.base import TokenizerNetwork
from text2motion.tokenization.network.motion_convolution import (
    MotionFeatureDecoder,
    MotionFeatureEncoder,
)
from text2motion.tokenization.quantizer_base import QuantizerStack


def finite_scalar_quantizer(config: TokenizerConfig) -> tuple[QuantizerStack, int]:
    levels = config.fsq_levels
    match FiniteScalarStackLayout(config.quantizer):
        case FiniteScalarStackLayout.GROUPED:
            quantizer = GroupedFiniteScalarQuantizer(levels, config.num_quantizers)
            return quantizer, config.num_quantizers * len(levels)
        case FiniteScalarStackLayout.RESIDUAL:
            quantizer = ResidualFiniteScalarQuantizer(
                levels, config.num_quantizers, config.quant_dropout
            )
            return quantizer, len(levels)
        case unknown:
            assert_never(unknown)


############################################################
#       FiniteScalarQuantizationTokenizer
############################################################
class FiniteScalarQuantizationTokenizer(TokenizerNetwork):
    quantizer: QuantizerStack

    def __init__(self, config: TokenizerConfig) -> None:
        super().__init__()
        self.downsample = config.downsample
        self.encoder = MotionFeatureEncoder(
            config.in_dim, config.width, config.downsample, config.n_resblocks, config.causal
        )
        self.decoder = MotionFeatureDecoder(
            config.in_dim, config.width, config.downsample, config.n_resblocks, config.causal
        )
        self.quantizer, latent_width = finite_scalar_quantizer(config)
        self.pre_q = nn.Linear(config.width, latent_width)
        self.post_q = nn.Linear(latent_width, config.width)
        self.set_heading(config.width, config.heading_correction, config.heading_weight)
