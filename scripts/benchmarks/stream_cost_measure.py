from __future__ import annotations

import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from text2motion.generation.contracts import SamplingConfig, StreamAnchors
from text2motion.generation.model.generator import MotionTokenGenerator
from text2motion.generation.model.streaming import decoding
from text2motion.generation.model.streaming.loop import ReanchorWindow
from text2motion.generation.model.transformer import TransformerBackbone


@dataclass(frozen=True)
class StreamRequest:
    sampling: SamplingConfig
    points: tuple[int, ...]
    timing_window: int
    rounds: int


def state_tensors(state) -> list[torch.Tensor]:
    if state is None:
        return []
    if isinstance(state, torch.Tensor):
        return [state]
    if isinstance(state, list | tuple):
        return [tensor for item in state for tensor in state_tensors(item)]
    raise TypeError(f"unknown decode state part {type(state).__name__}")


def state_size(state) -> dict[str, int]:
    tensors = state_tensors(state)
    numbers = sum(t.numel() for t in tensors)
    return {"numbers": numbers, "bytes": sum(t.numel() * t.element_size() for t in tensors)}


def context_tokens(model: MotionTokenGenerator, state: list) -> int | None:
    if not isinstance(model.backbone, TransformerBackbone):
        return None
    return 0 if state[0] is None else int(state[0][0].size(2))


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_peak(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def peak_bytes(device: torch.device) -> int | None:
    return torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None


def allocated_bytes(device: torch.device) -> int | None:
    return torch.cuda.memory_allocated(device) if device.type == "cuda" else None


class TimedStream:
    def __init__(
        self,
        model: MotionTokenGenerator,
        text: torch.Tensor,
        request: StreamRequest,
        anchors: StreamAnchors,
    ) -> None:
        self.model, self.text, self.request, self.anchors = model, text, request, anchors
        self.guided = request.sampling.cfg_scale != 1.0
        self.count = 0
        prefix, text_vector = decoding.project_text(model, text, self.guided)
        capacity = anchors.context if anchors.every else 0
        model.check_stream_budget(request.points[-1], prefix.size(1), None, anchors.every, capacity)
        self.rows = prefix.size(0)
        self.window = ReanchorWindow(anchors)
        self.logits, self.step = decoding.start_decoding(
            model, [], prefix, text_vector, self.rows, text.device
        )

    def advance(self) -> float:
        synchronize(self.text.device)
        started = time.perf_counter()
        tokens = decoding.sample_step(
            self.model, self.logits, self.request.sampling, None, self.count
        )
        feed = torch.cat([tokens, tokens], dim=0) if self.guided else tokens
        self.count += 1
        if self.window.record(feed):
            self.logits, self.step = self.window.restart(
                self.model, self.count, self.anchors, self.text, self.guided, self.rows
            )
        else:
            self.logits = self.step(feed)
        synchronize(self.text.device)
        return (time.perf_counter() - started) * 1000


def timed_span(stream: TimedStream, tokens: int) -> tuple[list[float], int | None]:
    reset_peak(stream.text.device)
    times = [stream.advance() for _ in range(tokens)]
    return times, peak_bytes(stream.text.device)


def point_row(stream: TimedStream, spans: list[tuple[list[float], int | None]]) -> dict:
    state = stream.step.state
    context = context_tokens(stream.model, state)
    size = state_size(state)
    peaks = [peak for _, peak in spans if peak is not None]
    return {
        "tokens": stream.count,
        "median_ms_per_token": statistics.median(t for times, _ in spans for t in times),
        "round_medians_ms": [statistics.median(times) for times, _ in spans],
        "timed_tokens": sum(len(times) for times, _ in spans),
        "state": size,
        "context_tokens": context,
        "bytes_per_context_token": size["bytes"] / context if context else None,
        "max_allocated_bytes": max(peaks) if peaks else None,
        "allocated_bytes": allocated_bytes(stream.text.device),
    }


def measure_streams(streams: Sequence[TimedStream], request: StreamRequest) -> list[list[dict]]:
    rows: list[list[dict]] = [[] for _ in streams]
    for point in request.points:
        start = point - request.rounds * request.timing_window
        if streams[0].count > start:
            raise ValueError(f"point {point} leaves no room for the timed rounds after the last")
        while streams[0].count < start:
            for stream in streams:
                stream.advance()
        spans: list[list] = [[] for _ in streams]
        for _ in range(request.rounds):
            for stream, own in zip(streams, spans, strict=True):
                own.append(timed_span(stream, request.timing_window))
        for stream, own, out in zip(streams, spans, rows, strict=True):
            out.append(point_row(stream, own))
    return rows
