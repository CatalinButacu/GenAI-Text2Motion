from __future__ import annotations

from collections.abc import Iterator
from typing import NamedTuple

import torch

from text2motion.generation.contracts import SamplingConfig
from text2motion.generation.model.streaming.decoding import combine_guidance
from text2motion.tokenization.network.base import TokenizerNetwork
from text2motion.tokenization.quantizer_base import ResidualQuantizerStack


############################################################
#       SampledStep
############################################################
class SampledStep(NamedTuple):
    tokens: torch.Tensor
    codes: torch.Tensor | None

    @property
    def decodable(self) -> torch.Tensor:
        return self.tokens if self.codes is None else self.codes


############################################################
#       FineCodeAverage
############################################################
class FineCodeAverage:
    def __init__(self, network: TokenizerNetwork, drawn_codes: int, sampling: SamplingConfig):
        stack = network.quantizer_stack()
        if not isinstance(stack, ResidualQuantizerStack):
            raise ValueError("averaged fine codes need a residual tokenizer")
        levels = len(stack.quantizers)
        if not 1 <= drawn_codes <= levels:
            raise ValueError(f"drawn_codes must be within 1..{levels}, got {drawn_codes}")
        if sampling.temperature <= 0:
            raise ValueError(
                f"averaged fine codes need a positive temperature, got {sampling.temperature}"
            )
        device = next(network.parameters()).device
        self.drawn_codes = drawn_codes
        self.sampling = sampling
        self.tables = torch.stack(
            [
                unit.indices_to_codes(torch.arange(unit.codebook_size, device=device))
                for unit in stack.quantizers
            ]
        )

    def codes(self, tokens: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        if self.sampling.cfg_scale != 1.0:
            logits = combine_guidance(logits, self.sampling.cfg_scale)
        drawn, vocab = self.drawn_codes, self.tables.size(1)
        fine = logits[:, drawn:, :vocab] / self.sampling.temperature
        average = torch.einsum("blv,lvd->bd", fine.softmax(-1), self.tables[drawn:])
        levels = torch.arange(drawn, device=tokens.device)
        coarse = self.tables[levels, tokens[:, :drawn].clamp(max=vocab - 1)]
        return coarse.sum(1) + average


def fine_code_average(network: TokenizerNetwork, sampling: SamplingConfig):
    if sampling.drawn_codes is None:
        return None
    return FineCodeAverage(network, sampling.drawn_codes, sampling)


def decodable_steps(steps: Iterator[SampledStep]) -> Iterator[torch.Tensor]:
    for step in steps:
        yield step.decodable
