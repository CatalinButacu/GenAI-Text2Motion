from __future__ import annotations

import torch
from torch import nn

from text2motion.tokenization.contracts import (
    TokenizerReconstruction,
)
from text2motion.tokenization.quantizer_base import QuantizerStack, reject_dropped_codes


############################################################
#       TokenizerNetwork
############################################################
class TokenizerNetwork(nn.Module):
    encoder: nn.Module
    decoder: nn.Module
    pre_q: nn.Module
    post_q: nn.Module
    downsample: int
    heading_weight: float = 0.0
    heading_head: nn.Linear | None

    def set_heading(self, width: int, enabled: bool, weight: float) -> None:
        self.heading_weight = weight if enabled else 0.0
        self.heading_head = zero_heading_head(width) if enabled else None

    def correct_heading(self, reconstruction: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        if self.heading_head is None:
            return reconstruction

        correction = self.heading_head(latent).repeat_interleave(self.downsample, dim=1)
        turning = reconstruction[..., :1] + correction
        return torch.cat([turning, reconstruction[..., 1:]], dim=-1)

    def checked_frame_count(self, motion: torch.Tensor) -> torch.Tensor:
        def reject_non_finite_motion(motion: torch.Tensor) -> torch.Tensor:
            if not bool(torch.isfinite(motion).all()):
                raise ValueError("the motion holds NaN or Inf values; fix the clip before encode")
            return motion

        frames = motion.shape[1]
        if frames < self.downsample or frames % self.downsample:
            raise ValueError(
                f"the motion has {frames} frames; the tokenizer needs a positive multiple of "
                f"downsample {self.downsample}, so cut the clip before encode"
            )
        return reject_non_finite_motion(motion)

    def quantizer_stack(self) -> QuantizerStack:
        quantizer = self.quantizer
        if not isinstance(quantizer, QuantizerStack):
            raise TypeError("the tokenizer network has no quantizer stack")
        return quantizer

    @property
    def codebook_size(self) -> int:
        return self.quantizer_stack().quantizers[0].codebook_size

    def encode(self, motion: torch.Tensor) -> torch.Tensor:
        checked = self.checked_frame_count(motion)
        _, indices, _ = self.quantizer_stack()(self.pre_q(self.encoder(checked)))
        if bool((indices < 0).any()):
            reject_dropped_codes(indices)
        return indices

    def decode(self, indices: torch.Tensor) -> torch.Tensor:
        return self.decode_codes(self.quantizer_stack().indices_to_codes(indices))

    def decode_with_heading(self, indices: torch.Tensor) -> torch.Tensor:
        return self.decode_codes(self.quantizer_stack().indices_to_codes(indices), True)

    def decode_codes(self, codes: torch.Tensor, with_heading: bool = False) -> torch.Tensor:
        latent = self.post_q(codes)
        if not with_heading:
            return self.decoder(latent)
        if self.heading_head is None:
            raise ValueError("heading decoding requires a trained heading head")
        return self.correct_heading(self.decoder(latent), latent)

    def forward(self, motion: torch.Tensor) -> TokenizerReconstruction:
        latent = self.pre_q(self.encoder(self.checked_frame_count(motion)))
        quantized, indices, commitment_loss = self.quantizer_stack()(latent)
        decoded_latent = self.post_q(quantized)
        return TokenizerReconstruction(
            reconstruction=self.correct_heading(self.decoder(decoded_latent), decoded_latent),
            token_indices=indices,
            commitment_loss=commitment_loss,
        )


def zero_heading_head(width: int) -> nn.Linear:
    head = nn.Linear(width, 1)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    return head
