from __future__ import annotations

import contextlib
import queue as queue_mod
from collections import deque
from collections.abc import Iterable, Iterator

import torch

from text2motion.generation.contracts import DEFAULT_SAMPLING, SamplingConfig
from text2motion.generation.model.generator import MotionTokenGenerator
from text2motion.generation.model.streaming.loop import stream_decodable
from text2motion.tokenization.network.base import TokenizerNetwork


def random_probe_indices(
    num_quantizers: int, codebook_size: int, probe_len: int, device: torch.device, trial: int
) -> torch.Tensor:
    generator = torch.Generator().manual_seed(trial)
    indices = torch.randint(0, codebook_size, (1, probe_len, num_quantizers), generator=generator)
    return indices.to(device)


def changed_frame_span(
    tokenizer: TokenizerNetwork, indices: torch.Tensor, centre: int, codebook_size: int
) -> tuple[int, int] | None:
    perturbed = indices.clone()
    perturbed[0, centre] = (perturbed[0, centre] + 1) % codebook_size
    delta = (tokenizer.decode(indices) - tokenizer.decode(perturbed)).abs().sum(-1)[0]
    changed = torch.nonzero(delta > 0).flatten()
    if changed.numel() == 0:
        return None
    return int(changed.min()), int(changed.max())


def trial_token_context(
    first_frame: int, last_frame: int, centre: int, downsample: int
) -> tuple[int, int]:
    left_frames = centre * downsample - first_frame
    right_frames = last_frame - ((centre + 1) * downsample - 1)
    return -(-left_frames // downsample), -(-right_frames // downsample)


@torch.no_grad()
def measure_decoder_context(
    tokenizer: TokenizerNetwork, downsample: int, probe_len: int = 32, trials: int = 4
) -> tuple[int, int]:
    num_quantizers = len(tokenizer.quantizer_stack().quantizers)
    codebook_size = tokenizer.codebook_size
    device = next(tokenizer.parameters()).device
    centre = probe_len // 2
    left_tokens = 0
    right_tokens = 0

    for trial in range(trials):
        indices = random_probe_indices(num_quantizers, codebook_size, probe_len, device, trial)
        span = changed_frame_span(tokenizer, indices, centre, codebook_size)
        if span is None:
            continue
        trial_left, trial_right = trial_token_context(span[0], span[1], centre, downsample)
        left_tokens = max(left_tokens, trial_left)
        right_tokens = max(right_tokens, trial_right)

    if left_tokens == 0 and right_tokens == 0:
        raise RuntimeError(
            "decoder context probe measured a zero receptive field; the probe failed rather than "
            "the decoder being pointwise -- check tokenizer.decode is wired and the codebook is real"
        )

    return max(right_tokens, 0), max(left_tokens, 0)


def put_drop_oldest(out_queue: queue_mod.Queue, item: object) -> None:
    try:
        out_queue.put_nowait(item)

    except queue_mod.Full:
        with contextlib.suppress(queue_mod.Empty):
            out_queue.get_nowait()

        out_queue.put_nowait(item)


############################################################
#       StreamingMotionDecoder
############################################################
class StreamingMotionDecoder:
    def __init__(
        self,
        tokenizer: TokenizerNetwork,
        downsample: int,
        mean: torch.Tensor,
        std: torch.Tensor,
        chunk_tokens: int = 4,
        left_context: int | None = None,
        lookahead: int | None = None,
        correct_heading: bool = False,
    ) -> None:
        self.tokenizer = tokenizer.eval()
        if correct_heading and self.tokenizer.heading_head is None:
            raise ValueError("stream heading correction requires a tokenizer heading head")
        self.correct_heading = correct_heading
        self.downsample = downsample
        self.mean = mean
        self.std = std
        self.chunk_tokens = chunk_tokens

        if left_context is None or lookahead is None:
            measured_left, measured_right = measure_decoder_context(tokenizer, downsample)
            left_context = measured_left if left_context is None else left_context
            lookahead = measured_right if lookahead is None else lookahead
        self.left_context = left_context
        self.lookahead = lookahead

    @property
    def lookahead_frames(self) -> int:
        return self.lookahead * self.downsample

    @property
    def state_tokens(self) -> int:
        return self.left_context + self.chunk_tokens + self.lookahead

    @torch.no_grad()
    def decode_tokens(self, token_seq: torch.Tensor) -> torch.Tensor:
        if token_seq.is_floating_point():
            decoded = self.tokenizer.decode_codes(token_seq, self.correct_heading)
        elif self.correct_heading:
            decoded = self.tokenizer.decode_with_heading(token_seq)
        else:
            decoded = self.tokenizer.decode(token_seq)
        return decoded * self.std + self.mean

    @torch.no_grad()
    def emit(self, history: deque, pending: list[torch.Tensor], emit_tokens: int) -> torch.Tensor:
        downsample = self.downsample
        past = list(history)
        window = torch.stack(past + pending, dim=1)
        frames = self.decode_tokens(window)
        start = len(past) * downsample
        emitted = frames[:, start : start + emit_tokens * downsample]

        for _ in range(emit_tokens):
            history.append(pending.pop(0))

        return emitted

    @torch.no_grad()
    def stream_tokens(self, token_iter: Iterable[torch.Tensor]) -> Iterator[torch.Tensor]:
        history: deque = deque(maxlen=self.left_context)
        pending: list[torch.Tensor] = []

        for tokens in token_iter:
            pending.append(tokens)

            while len(pending) >= self.chunk_tokens + self.lookahead:
                yield self.emit(history, pending, self.chunk_tokens)

        while pending:
            yield self.emit(history, pending, min(self.chunk_tokens, len(pending)))

    @torch.no_grad()
    def stream(
        self,
        generator: MotionTokenGenerator,
        text_emb: torch.Tensor,
        num_steps: int,
        sampling: SamplingConfig = DEFAULT_SAMPLING,
    ) -> Iterator[torch.Tensor]:
        yield from self.stream_tokens(
            stream_decodable(generator, self.tokenizer, text_emb, num_steps, sampling)
        )
