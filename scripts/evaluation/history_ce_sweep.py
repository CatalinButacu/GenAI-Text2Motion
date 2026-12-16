# $env:PYTHONPATH="src"; .\.venv\Scripts\python.exe -m scripts.evaluation.history_ce_sweep --help
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from scripts.evaluation.long_stream import SEED
from scripts.evaluation.whole_stream_data import HeldOutRecording, load_recordings, token_runs
from scripts.evaluation.whole_stream_eval import LABELS, VALIDATION, VIEW

from text2motion.app.config.parts import with_parts_config
from text2motion.app.runtime.context import ApplicationBootstrap
from text2motion.generation.contracts import Backbone
from text2motion.generation.losses import token_ce_loss
from text2motion.generation.model.generator import MotionTokenGenerator
from text2motion.generation.pipeline import TextToMotionGenerator
from text2motion.generation.timeline import text_vectors
from text2motion.motion.contracts import MotionClip
from text2motion.motion.normalization import MotionScaler
from text2motion.motion.representation import FPS

FULL = "full"
SHUFFLE = "shuffle"
HISTORIES = ("8", "35", "100", "300", FULL)
RECENT = 35
RESAMPLES = 1000


@dataclass(frozen=True)
class EncodedRecording:
    name: str
    tokens: torch.Tensor
    step_text: torch.Tensor

    def capped(self, limit: int | None) -> EncodedRecording:
        return EncodedRecording(self.name, self.tokens[:limit], self.step_text[:limit])


def parse_histories(values: Sequence[str]) -> tuple[int, ...]:
    finite = values[:-1]
    if (
        len(values) < 2
        or values[-1] != FULL
        or any(not value.isascii() or not value.isdecimal() for value in finite)
    ):
        raise ValueError("--histories needs increasing positive integers followed by full")
    histories = tuple(map(int, finite))
    if histories[0] < 1 or any(a >= b for a, b in pairwise(histories)):
        raise ValueError("--histories needs increasing positive integers followed by full")
    return histories


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="teacher-forced CE by real motion history length")
    parser.add_argument("--config", required=True)
    parser.add_argument("--backbone", type=Backbone, choices=tuple(Backbone), required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--tokenizer_ckpt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--view", type=Path, default=VIEW)
    parser.add_argument("--labels", type=Path, default=LABELS)
    parser.add_argument("--device")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--histories", nargs="+", default=HISTORIES, metavar="H")
    parser.add_argument("--max_target_exclusive", type=int)
    args = parser.parse_args(with_parts_config(argv))
    try:
        args.histories = parse_histories(args.histories)
    except ValueError as error:
        parser.error(str(error))
    if args.batch_size < 1:
        parser.error("--batch_size must be positive")
    if args.max_target_exclusive is not None and args.max_target_exclusive <= max(args.histories):
        parser.error("--max_target_exclusive must exceed the first scored target")
    if args.out.exists():
        raise FileExistsError(f"{args.out}: choose a new output path")
    return args


def encode_recording(
    pipeline: TextToMotionGenerator, scaler: MotionScaler, recording: HeldOutRecording
) -> EncodedRecording:
    frames = len(recording.features)
    features = torch.from_numpy(np.asarray(scaler.normalize(recording.features), np.float32))
    tokens = pipeline.tokenizer.encode(MotionClip(features, frames)).indices
    runs = token_runs(recording.timeline, len(tokens), pipeline.downsample, frames)
    texts = sorted({text for text, _ in runs})
    vectors = text_vectors(pipeline.text_encoder(texts), len(texts))
    lookup = dict(zip(texts, vectors, strict=True))
    step_text = torch.cat([lookup[text].expand(count, -1) for text, count in runs])
    return EncodedRecording(recording.name, tokens, step_text)


def select_donor(
    recordings: Sequence[EncodedRecording], target: EncodedRecording, rng: np.random.Generator
) -> EncodedRecording:
    others = [recording for recording in recordings if recording.name != target.name]
    if not others:
        raise ValueError("the shuffle control needs at least two distinct recordings")
    needed = len(target.tokens) - 1 - RECENT
    eligible = [recording for recording in others if len(recording.tokens) >= needed]
    if not eligible:
        return max(others, key=lambda recording: len(recording.tokens))
    return eligible[int(rng.integers(len(eligible)))]


def window_logits(
    model: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    recording: EncodedRecording,
    positions: torch.Tensor,
    history: int | None,
    donor: torch.Tensor | None,
) -> torch.Tensor:
    starts = torch.zeros_like(positions) if history is None else positions - history
    lengths = positions - starts
    offsets = torch.arange(int(lengths.max()) + 1, device=positions.device)
    indices = torch.minimum(starts[:, None] + offsets, positions[:, None])
    tokens = recording.tokens[indices]
    if donor is not None:
        old = indices < positions[:, None] - RECENT
        tokens = torch.where(old[..., None], donor[indices % len(donor)], tokens)
    prefix = recording.step_text[:1].expand(len(positions), 1, -1)
    logits = model(tokens, prefix, recording.step_text[indices])
    return logits[torch.arange(len(positions), device=positions.device), lengths]


def window_ce(
    model: MotionTokenGenerator,
    recording: EncodedRecording,
    first: int,
    batch_size: int,
    history: int | None = None,
    donor: torch.Tensor | None = None,
) -> float:
    count = len(recording.tokens)
    total = torch.zeros((), device=recording.tokens.device, dtype=torch.float64)
    for start in range(first, count, batch_size):
        positions = torch.arange(start, min(start + batch_size, count), device=total.device)
        logits = window_logits(model, recording, positions, history, donor)
        total += token_ce_loss(logits.float(), recording.tokens[positions]) * len(positions)
    return float(total / (count - first))


def recording_ce(
    model: MotionTokenGenerator,
    recording: EncodedRecording,
    histories: tuple[int, ...],
    donor: EncodedRecording,
    batch_size: int,
) -> dict[str, float]:
    first = max(histories)
    tokens, text = recording.tokens, recording.step_text
    if len(tokens) <= first:
        raise ValueError(f"{recording.name}: no target at or after position {first}")
    model.check_stream_budget(len(tokens) - 1, model.cfg.text_prefix_len, None)
    full = model(tokens[None], text[None, :1], text[None])
    scores = {str(h): window_ce(model, recording, first, batch_size, history=h) for h in histories}
    scores[FULL] = float(token_ce_loss(full[:, first:].float(), tokens[None, first:]))
    scores[SHUFFLE] = window_ce(model, recording, first, batch_size, donor=donor.tokens)
    return scores


def summarize(scores: Sequence[dict[str, float]]) -> dict[str, dict[str, float]]:
    if len(scores) < 2:
        raise ValueError("the paired bootstrap needs at least two recordings")
    results = {}
    bootstrap = partial(stats.bootstrap, method="percentile", n_resamples=RESAMPLES)
    for history in scores[0]:
        values = np.asarray([row[history] for row in scores])
        delta = values - np.asarray([row[FULL] for row in scores])
        if not np.isfinite(delta).all():
            raise ValueError(f"{history}: non-finite CE")
        ci = bootstrap((delta,), np.mean, rng=np.random.default_rng(SEED)).confidence_interval
        results[history] = {
            "mean_ce": float(values.mean()),
            "delta_mean": float(delta.mean()),
            "delta_ci_lo": float(ci.low),
            "delta_ci_hi": float(ci.high),
        }
    return results


@torch.inference_mode()
def evaluate(args: argparse.Namespace) -> list[dict]:
    app = ApplicationBootstrap.from_config(args.config, device=args.device, seed=SEED)
    if not app.config.generator.per_step_text or app.config.data.fps != FPS:
        raise ValueError(f"the sweep needs per_step_text and a {FPS} fps checkpoint config")
    tokenizer = app.models.load_tokenizer(args.tokenizer_ckpt)
    pipeline = app.models.load_text_to_motion_generator(
        args.backbone, args.ckpt, tokenizer, tokenizer_checkpoint=args.tokenizer_ckpt
    )
    first = max(args.histories)
    min_seconds = (first + 1) * tokenizer.downsample / FPS
    raw = load_recordings(args.view, args.labels, VALIDATION, min_seconds)
    scaler = app.create_motion_repository().load_scaler()
    recordings = [encode_recording(pipeline, scaler, recording) for recording in raw]
    rng = np.random.default_rng(SEED)
    rows = []
    for original in recordings:
        recording = original.capped(args.max_target_exclusive)
        donor = select_donor(recordings, recording, rng)
        scores = recording_ce(
            pipeline.token_generator, recording, args.histories, donor, args.batch_size
        )
        count = len(recording.tokens) - first
        rows.append({"name": recording.name, "donor": donor.name, "targets": count, "ce": scores})
    return rows


def main() -> None:
    args = parse_args(sys.argv[1:])
    rows = evaluate(args)
    report = {
        "backbone": args.backbone,
        "ckpt": str(args.ckpt),
        "tokenizer_ckpt": str(args.tokenizer_ckpt),
        "config": args.config,
        "data": {"view": str(args.view), "labels": str(args.labels), "split": "val_strict"},
        "seed": SEED,
        "bootstrap_resamples": RESAMPLES,
        "first_target_zero_based": max(args.histories),
        "max_target_exclusive": args.max_target_exclusive,
        "ce_weighting": "mean over codebooks and targets within each recording, then recordings",
        "conditioning": "A1 timed text; original first label prefix in every condition; "
        "truncated windows rebase positions, retaining original labels at retained positions",
        "shuffle": f"replaces history older than {RECENT} tokens with a seeded different recording; "
        "uses the longest other recording and wraps its tokens if no donor fits",
        "recordings": rows,
        "summary": summarize([row["ce"] for row in rows]),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
    for history, row in report["summary"].items():
        line = "CE {mean_ce:.4f}, delta {delta_mean:+.4f} [{delta_ci_lo:+.4f}, {delta_ci_hi:+.4f}]"
        print(f"{history:>7}: {line.format_map(row)}")


if __name__ == "__main__":
    main()
