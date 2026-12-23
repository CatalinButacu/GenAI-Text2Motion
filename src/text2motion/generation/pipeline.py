from __future__ import annotations

from collections.abc import Iterator, Sequence

import torch

from text2motion.generation.contracts import NO_ANCHORS, SamplingConfig
from text2motion.generation.model.generator import MotionTokenGenerator
from text2motion.generation.model.sampling import seeded_sampling_uniforms
from text2motion.generation.model.streaming.averaging import SampledStep, fine_code_average
from text2motion.generation.model.streaming.loop import stream_steps
from text2motion.generation.model.text_encoder import CLIPTextEncoder
from text2motion.generation.requests import TextToMotionGenerationRequest
from text2motion.motion.contracts import (
    GeneratedMotion,
    MotionClip,
    MotionTokens,
)
from text2motion.tokenization.network.frozen import FrozenMotionTokenizer


def row_uniforms(
    model: MotionTokenGenerator, seeds: Sequence[int] | None, steps: int, device: torch.device
) -> torch.Tensor | None:
    if seeds is None:
        return None
    return seeded_sampling_uniforms(seeds, steps, model.cfg.num_codebooks, device)


############################################################
#       TextToMotionGenerator
############################################################
class TextToMotionGenerator:
    def __init__(
        self,
        token_generator: MotionTokenGenerator,
        text_encoder: CLIPTextEncoder,
        tokenizer: FrozenMotionTokenizer,
    ) -> None:
        self.token_generator = token_generator
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer

    def eval(self) -> TextToMotionGenerator:
        self.token_generator.eval()
        self.text_encoder.eval()
        self.tokenizer.network.eval()
        return self

    @property
    def downsample(self) -> int:
        return self.tokenizer.downsample

    def token_steps_for(self, frames: int) -> int:
        return max(1, frames // self.downsample)

    def sample_steps(
        self,
        captions: list[str],
        token_steps: int,
        sampling: SamplingConfig,
        seeds: Sequence[int] | None = None,
    ) -> list[SampledStep]:
        text_emb = self.text_encoder(captions)
        uniforms = row_uniforms(self.token_generator, seeds, token_steps, text_emb.device)
        average = fine_code_average(self.tokenizer.network, sampling)
        if average is None:
            tokens = self.token_generator.stream_token_indices(
                text_emb, token_steps, sampling=sampling, uniforms=uniforms
            )
            return [SampledStep(step, None) for step in tokens]
        steps = stream_steps(
            self.token_generator,
            text_emb,
            token_steps,
            sampling,
            uniforms,
            NO_ANCHORS,
            None,
            average,
        )
        with torch.no_grad():
            return list(steps)

    def row_lengths(self, indices: torch.Tensor) -> list[int]:
        end_id = self.token_generator.end_id
        if end_id is None:
            return [indices.shape[1]] * indices.shape[0]
        ended = (indices == end_id).any(dim=-1)
        first_end = ended.int().argmax(dim=1)
        return torch.where(ended.any(dim=1), first_end, indices.shape[1]).tolist()

    def decode_rows(self, steps: torch.Tensor, lengths: list[int]) -> list[torch.Tensor]:
        network = self.tokenizer.network
        decode = network.decode_codes if steps.is_floating_point() else network.decode
        if len(set(lengths)) == 1:
            return list(decode(steps[:, : lengths[0]]))
        return [decode(steps[row : row + 1, :length])[0] for row, length in enumerate(lengths)]

    def generate_batch(
        self,
        captions: list[str],
        token_steps: int,
        sampling: SamplingConfig,
        seeds: Sequence[int] | None = None,
    ) -> list[GeneratedMotion] | None:
        steps = self.sample_steps(captions, token_steps, sampling, seeds)
        if not steps:
            return None
        indices = torch.stack([step.tokens for step in steps], dim=1)
        lengths = self.row_lengths(indices)
        decoded = self.decode_rows(torch.stack([step.decodable for step in steps], dim=1), lengths)
        return [
            GeneratedMotion(
                prompt=caption,
                tokens=MotionTokens(
                    indices=indices[row, : lengths[row]],
                    frame_count=int(decoded[row].shape[0]),
                ),
                motion=MotionClip(
                    features=decoded[row],
                    frame_count=int(decoded[row].shape[0]),
                    caption=caption,
                ),
            )
            for row, caption in enumerate(captions)
        ]

    def generate(self, request: TextToMotionGenerationRequest) -> GeneratedMotion | None:
        batch = self.generate_batch([request.prompt], request.token_steps, request.sampling)
        return None if batch is None else batch[0]

    def stream_token_indices(
        self, request: TextToMotionGenerationRequest
    ) -> Iterator[torch.Tensor]:
        text_emb = self.text_encoder([request.prompt])
        return self.token_generator.stream_token_indices(
            text_emb,
            request.token_steps,
            sampling=request.sampling,
        )
