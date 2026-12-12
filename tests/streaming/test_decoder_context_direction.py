from types import SimpleNamespace

import torch
from torch import nn

from text2motion.generation.decoder import StreamingMotionDecoder, measure_decoder_context

DOWNSAMPLE = 2
PAST_TOKENS = 3
CODEBOOK = 16


class CausalToyTokenizer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))
        self.codebook_size = CODEBOOK

    def quantizer_stack(self) -> SimpleNamespace:
        return SimpleNamespace(quantizers=[None])

    def decode(self, indices: torch.Tensor) -> torch.Tensor:
        codes = indices[..., 0].float()
        padded = torch.nn.functional.pad(codes, (PAST_TOKENS, 0))
        mixed = sum(
            padded[:, shift : shift + codes.shape[1]] * (shift + 1)
            for shift in range(PAST_TOKENS + 1)
        )
        frames = mixed.repeat_interleave(DOWNSAMPLE, dim=1).unsqueeze(-1)
        return frames * self.weight


def test_a_causal_decoder_needs_past_context_and_no_lookahead():
    left_context, lookahead = measure_decoder_context(CausalToyTokenizer(), DOWNSAMPLE)
    assert (left_context, lookahead) == (PAST_TOKENS, 0)


def test_streaming_with_the_measured_context_equals_a_full_decode():
    tokenizer = CausalToyTokenizer()
    indices = torch.randint(0, CODEBOOK, (1, 24, 1), generator=torch.Generator().manual_seed(3))
    decoder = StreamingMotionDecoder(
        tokenizer, DOWNSAMPLE, torch.zeros(1), torch.ones(1), chunk_tokens=1
    )
    streamed = torch.cat(list(decoder.stream_tokens(indices[:, step] for step in range(24))), dim=1)
    torch.testing.assert_close(streamed, tokenizer.decode(indices))
