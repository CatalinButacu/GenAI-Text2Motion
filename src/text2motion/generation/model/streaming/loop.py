from __future__ import annotations

from collections import deque
from itertools import count
from typing import TYPE_CHECKING

import torch

from text2motion.generation.contracts import NO_ANCHORS, SamplingConfig, StreamAnchors
from text2motion.generation.model.streaming.averaging import (
    SampledStep,
    decodable_steps,
    fine_code_average,
)
from text2motion.generation.model.streaming.budget import check_anchor_request
from text2motion.generation.model.streaming.decoding import (
    project_text,
    reached_end,
    sample_step,
    start_decoding,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from text2motion.generation.model.generator import MotionTokenGenerator
    from text2motion.generation.model.streaming.averaging import FineCodeAverage
    from text2motion.tokenization.network.base import TokenizerNetwork


class ReanchorWindow:
    def __init__(self, anchors: StreamAnchors) -> None:
        self.every = anchors.every
        self.capacity = anchors.context if anchors.every else 0
        self.recent: deque[torch.Tensor] = deque(maxlen=self.capacity)
        self.since = 0

    def record(self, feed: torch.Tensor) -> bool:
        if not self.every:
            return False
        self.recent.append(feed)
        self.since += 1
        if self.since < self.every:
            return False
        self.since = 0
        return True

    def restart(
        self,
        model: MotionTokenGenerator,
        index: int,
        anchors: StreamAnchors,
        text_emb: torch.Tensor,
        guided: bool,
        batch: int,
    ):
        text = text_emb if anchors.text_at is None else anchors.text_at(index)
        prefix, text_vector = project_text(model, text, guided)
        context = model.reset_context(self.recent, index, anchors.context, anchors.context_at)
        return start_decoding(model, context, prefix, text_vector, batch, text_emb.device)


def follow_text(
    model: MotionTokenGenerator, step, anchors: StreamAnchors, index: int, guided: bool
):
    if anchors.per_token_text and anchors.text_at is not None:
        step.load_text_vector(project_text(model, anchors.text_at(index), guided)[1])


def stream_indices(
    model: MotionTokenGenerator,
    text_emb: torch.Tensor,
    steps: int,
    sampling: SamplingConfig,
    uniforms: torch.Tensor | None,
    anchors: StreamAnchors,
    on_state: Callable[[list], None] | None = None,
):
    if sampling.drawn_codes is not None:
        raise ValueError("a token stream cannot carry averaged codes; use stream_steps")
    return decodable_steps(
        stream_steps(model, text_emb, steps, sampling, uniforms, anchors, on_state)
    )


def stream_steps(
    model: MotionTokenGenerator,
    text_emb: torch.Tensor,
    steps: int,
    sampling: SamplingConfig,
    uniforms: torch.Tensor | None,
    anchors: StreamAnchors,
    on_state: Callable[[list], None] | None = None,
    average: FineCodeAverage | None = None,
):
    guided = sampling.cfg_scale != 1.0
    check_anchor_request(anchors, model.cfg.per_step_text)
    prefix, text_vector = project_text(model, text_emb, guided)
    window = ReanchorWindow(anchors)
    model.check_stream_budget(steps, prefix.size(1), uniforms, anchors.every, window.capacity)
    batch = prefix.size(0)
    logits, decode_step = start_decoding(model, [], prefix, text_vector, batch, text_emb.device)
    report_state(on_state, decode_step)
    for index in range(steps) if steps else count():
        tokens = sample_step(model, logits, sampling, uniforms, index)
        if reached_end(model.end_id, sampling, tokens):
            return
        yield SampledStep(tokens, None if average is None else average.codes(tokens, logits))
        following = index + 1
        if following == steps:
            return
        logits, decode_step = advance(
            model, window, decode_step, tokens, following, anchors, text_emb, guided, batch
        )
        report_state(on_state, decode_step)


def stream_decodable(
    model: MotionTokenGenerator,
    network: TokenizerNetwork,
    text_emb: torch.Tensor,
    steps: int,
    sampling: SamplingConfig,
    anchors: StreamAnchors = NO_ANCHORS,
    on_state: Callable[[list], None] | None = None,
):
    average = fine_code_average(network, sampling)
    if average is None:
        return model.stream_token_indices(
            text_emb, steps, sampling=sampling, anchors=anchors, on_state=on_state
        )
    return decodable_steps(
        stream_steps(model, text_emb, steps, sampling, None, anchors, on_state, average)
    )


def advance(model, window, decode_step, tokens, following, anchors, text_emb, guided, batch):
    feed = torch.cat([tokens, tokens], dim=0) if guided else tokens
    if window.record(feed):
        return window.restart(model, following, anchors, text_emb, guided, batch)
    follow_text(model, decode_step, anchors, following, guided)
    return decode_step(feed), decode_step


def report_state(on_state, decode_step) -> None:
    if on_state is not None:
        on_state(decode_step.state)
