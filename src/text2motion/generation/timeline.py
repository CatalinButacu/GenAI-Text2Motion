from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from text2motion.dataset.training.batching import TimedMotionBatch
from text2motion.generation.contracts import GeneratorConfig

type Timeline = tuple[tuple[int, int, str], ...]


def check_timeline(timeline: Timeline, frame_count: int) -> None:
    if frame_count < 1:
        raise ValueError(f"a timeline needs a positive frame count, got {frame_count}")
    if not timeline:
        raise ValueError("a long window needs at least one labeled segment, got an empty timeline")
    for start, end, text in timeline:
        if not 0 <= start < end <= frame_count:
            raise ValueError(
                f"segment ({start}, {end}, {text!r}) must satisfy 0 <= start < end <= "
                f"{frame_count} frames"
            )
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"segment ({start}, {end}) has no text: {text!r}")


def segment_at(timeline: Timeline, frame: int) -> int:
    active = [i for i, (start, end, _) in enumerate(timeline) if start <= frame < end]
    if active:
        return max(active, key=lambda i: (timeline[i][0], i))
    ended = [i for i, (_, end, _) in enumerate(timeline) if end <= frame]
    if ended:
        return max(ended, key=lambda i: (timeline[i][1], i))
    return min(range(len(timeline)), key=lambda i: (timeline[i][0], i))


def token_segments(
    timeline: Timeline, token_count: int, downsample: int, frame_count: int
) -> list[int]:
    if downsample < 1 or token_count < 1:
        raise ValueError(
            f"downsample and token_count must be positive, got {downsample}, {token_count}"
        )
    check_timeline(timeline, frame_count)
    return [
        segment_at(timeline, min(token * downsample, frame_count - 1))
        for token in range(token_count)
    ]


def token_weights(
    frame_weights: torch.Tensor, lengths: torch.Tensor, token_count: int, downsample: int
) -> torch.Tensor:
    if frame_weights.dim() != 2 or frame_weights.size(1) < token_count * downsample:
        raise ValueError(
            f"frame weights {tuple(frame_weights.shape)} do not cover {token_count} tokens of "
            f"{downsample} frames"
        )
    if bool((frame_weights < 0).any()):
        raise ValueError("frame weights must not be negative")
    usable = frame_weights[:, : token_count * downsample]
    per_token = usable.reshape(usable.size(0), token_count, downsample).mean(-1)
    positions = torch.arange(token_count, device=per_token.device)
    valid = positions[None, :] < (lengths.to(per_token.device) // downsample)[:, None]
    return per_token * valid.to(per_token.dtype)


def check_window_fits(token_count: int, prefix_len: int, max_seq_len: int) -> None:
    if prefix_len + token_count > max_seq_len:
        raise ValueError(
            f"a window of {token_count} tokens plus a {prefix_len}-token text prefix does not "
            f"fit generator.max_seq_len {max_seq_len}; raise max_seq_len or shorten the window"
        )


############################################################
#       TimedCondition
############################################################
@dataclass(frozen=True)
class TimedCondition:
    prefix_text: torch.Tensor
    step_text: torch.Tensor
    weights: torch.Tensor

    def aligned(self, target_count: int) -> tuple[torch.Tensor, torch.Tensor]:
        count = self.step_text.size(1)
        if target_count == count:
            return self.step_text, self.weights
        if target_count != count + 1:
            raise ValueError(f"the timeline covers {count} tokens, the targets have {target_count}")
        step_text = torch.cat([self.step_text, self.step_text[:, -1:]], dim=1)
        return step_text, torch.cat([self.weights, self.weights.new_zeros(len(self.weights), 1)], 1)


def check_timed_inputs(batch: TimedMotionBatch, cfg: GeneratorConfig) -> None:
    if not cfg.per_step_text:
        raise ValueError("timeline text needs generator.per_step_text: true")
    if len(batch.timelines) != batch.features.size(0):
        raise ValueError(
            f"{len(batch.timelines)} timelines for a batch of {batch.features.size(0)} windows"
        )


def text_vectors(encoded: torch.Tensor, count: int) -> torch.Tensor:
    if encoded.dim() == 3 and encoded.size(1) == 1:
        encoded = encoded[:, 0]
    if encoded.dim() != 2 or encoded.size(0) != count:
        raise ValueError(
            f"the text encoder must give ({count}, dim) or ({count}, 1, dim), got {tuple(encoded.shape)}"
        )
    return encoded


def timed_condition(
    batch: TimedMotionBatch,
    encode: Callable[[list[str]], torch.Tensor],
    downsample: int,
    weight_frames: bool,
    cfg: GeneratorConfig,
) -> TimedCondition:
    check_timed_inputs(batch, cfg)
    frames = batch.features.size(1)
    count = frames // downsample
    check_window_fits(count, cfg.text_prefix_len, cfg.max_seq_len)
    rows = [
        [timeline[i][2] for i in token_segments(timeline, count, downsample, frames)]
        for timeline in batch.timelines
    ]
    texts = sorted({text for row in rows for text in row})
    encoded = text_vectors(encode(texts), len(texts))
    lookup = {text: i for i, text in enumerate(texts)}
    index = torch.tensor([[lookup[t] for t in row] for row in rows], device=encoded.device)
    step_text = encoded[index]
    frame_weights = batch.frame_weights if weight_frames else torch.ones_like(batch.frame_weights)
    weights = token_weights(frame_weights, batch.lengths, count, downsample)
    return TimedCondition(step_text[:, :1], step_text, weights.to(step_text.device))
