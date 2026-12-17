from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from text2motion.generation.contracts import SamplingConfig
from text2motion.generation.model.mamba import MambaBackbone
from text2motion.generation.model.sampling import sample_logits
from text2motion.generation.model.streaming.mamba_prefill import prefill_mamba
from text2motion.generation.model.transformer import TransformerBackbone

if TYPE_CHECKING:
    from text2motion.generation.model.generator import MotionTokenGenerator


def with_null_rows(text: torch.Tensor, guided: bool) -> torch.Tensor:
    if guided:
        return torch.cat([text, torch.zeros_like(text)], dim=0)
    return text


def project_text(
    model: MotionTokenGenerator, text: torch.Tensor, guided: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    streamed = with_null_rows(text, guided)
    prefix = model.project_text_prefix(streamed)
    return prefix, model.per_step_text_vector(streamed, prefix)


def start_decoding(
    model: MotionTokenGenerator,
    context: list[torch.Tensor],
    prefix: torch.Tensor,
    text_vector: torch.Tensor,
    batch: int,
    device: torch.device,
):
    backbone = model.backbone
    if isinstance(backbone, TransformerBackbone) or context:
        sequence = prefix
        if context:
            embedded = model.embed_motion_tokens(torch.stack(context, dim=1))
            sequence = torch.cat((prefix, model.add_per_step_text(embedded, text_vector)), dim=1)
        if isinstance(backbone, TransformerBackbone):
            h, state = backbone.prefill(sequence)
        elif isinstance(backbone, MambaBackbone):
            h, state = prefill_mamba(backbone, sequence)
        else:
            raise TypeError(f"unsupported prefill backbone: {type(backbone).__name__}")
        return model.predict_token_logits(h), model.cuda_graph.decode_step_for(
            state, batch, text_vector
        )
    state = backbone.init_state(batch, device)
    h, state = backbone.step(prefix[:, 0], state)
    for position in range(1, prefix.size(1)):
        h, state = backbone.step(prefix[:, position], state)
    return model.predict_token_logits(h), model.cuda_graph.decode_step_for(
        state, batch, text_vector
    )


def combine_guidance(logits: torch.Tensor, cfg_scale: float) -> torch.Tensor:
    cond, uncond = logits.chunk(2, dim=0)
    return uncond + cfg_scale * (cond - uncond)


def sample_step(
    model: MotionTokenGenerator,
    logits: torch.Tensor,
    sampling: SamplingConfig,
    uniforms: torch.Tensor | None,
    index: int,
) -> torch.Tensor:
    if sampling.cfg_scale != 1.0:
        logits = combine_guidance(logits, sampling.cfg_scale)
    if model.end_id is not None and (not sampling.stop_at_end or index == 0):
        logits[..., model.end_id] = float("-inf")
    uniform = None if uniforms is None else uniforms[:, index]
    return sample_logits(logits, sampling.temperature, sampling.top_p, uniform)


def reached_end(end_id: int | None, sampling: SamplingConfig, tokens: torch.Tensor) -> bool:
    return end_id is not None and sampling.stop_at_end and bool((tokens == end_id).any(-1).all())
