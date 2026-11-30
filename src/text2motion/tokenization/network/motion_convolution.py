from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

STAGE_STRIDES = (5, 3, 2)


def downsample_strides(downsample: int) -> tuple[int, ...]:
    if downsample < 1:
        raise ValueError(f"tokenizer downsample must be at least 1, got {downsample}")

    strides: list[int] = []
    rest = downsample

    for stride in STAGE_STRIDES:
        while rest % stride == 0:
            strides.append(stride)
            rest //= stride

    if rest != 1:
        raise ValueError(
            f"tokenizer downsample must be a product of 2, 3 and 5, got {downsample}; the encoder "
            "builds one stage for each factor"
        )

    return tuple(strides)


def upsample_layers(stride: int, width: int, causal: bool) -> list[nn.Module]:
    if causal:
        return [
            nn.Upsample(scale_factor=stride, mode="nearest"),
            frame_convolution(width, width, 3, 1, causal),
            nn.ReLU(),
        ]
    if stride == 2:
        return [nn.ConvTranspose1d(width, width, 4, stride=2, padding=1), nn.ReLU()]
    return [nn.ConvTranspose1d(width, width, stride, stride=stride), nn.ReLU()]


############################################################
#       TemporalResidualBlock
############################################################
class CausalConvolution1d(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1
    ) -> None:
        super().__init__()
        self.left_padding = kernel_size - 1
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.left_padding, 0)))


def frame_convolution(
    in_channels: int, out_channels: int, kernel_size: int, stride: int, causal: bool
) -> nn.Module:
    if causal:
        return CausalConvolution1d(in_channels, out_channels, kernel_size, stride)
    return nn.Conv1d(
        in_channels, out_channels, kernel_size, stride=stride, padding=(kernel_size - 1) // 2
    )


class TemporalResidualBlock(nn.Module):
    def __init__(self, channels: int, causal: bool = False) -> None:
        super().__init__()
        self.net = nn.Sequential(
            frame_convolution(channels, channels, 3, 1, causal),
            nn.ReLU(),
            nn.Conv1d(channels, channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


############################################################
#       FrameSequenceConvolution
############################################################
class FrameSequenceConvolution(nn.Module):
    net: nn.Sequential

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.net(frames.transpose(1, 2)).transpose(1, 2)


############################################################
#       MotionFeatureEncoder
############################################################
class MotionFeatureEncoder(FrameSequenceConvolution):
    def __init__(
        self,
        feature_count: int,
        width: int,
        downsample: int,
        residual_block_count: int,
        causal: bool = False,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            frame_convolution(feature_count, width, 3, 1, causal),
            nn.ReLU(),
        ]

        for stride in downsample_strides(downsample):
            layers += [frame_convolution(width, width, 2 * stride, stride, causal), nn.ReLU()]

        for _ in range(residual_block_count):
            layers.append(TemporalResidualBlock(width, causal))

        self.net = nn.Sequential(*layers)


############################################################
#       MotionFeatureDecoder
############################################################
class MotionFeatureDecoder(FrameSequenceConvolution):
    def __init__(
        self,
        feature_count: int,
        width: int,
        downsample: int,
        residual_block_count: int,
        causal: bool = False,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []

        for _ in range(residual_block_count):
            layers.append(TemporalResidualBlock(width, causal))

        for stride in reversed(downsample_strides(downsample)):
            layers += upsample_layers(stride, width, causal)

        layers.append(frame_convolution(width, feature_count, 3, 1, causal))
        self.net = nn.Sequential(*layers)
