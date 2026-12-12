# $env:PYTHONPATH="src"; .\.venv\Scripts\python.exe -m scripts.benchmarks.stream_cost --parts data/legal20 tokenizer/causal_heading_d2 generator/rotary_w320 --backbone mamba transformer --ckpt runs/checkpoints/generator/clean_base_mamba.pt runs/checkpoints/generator/clean_base_transformer.pt --tokenizer_ckpt runs/checkpoints/tokenizer/tgl_fsq_20fps_100ms.pt --out runs/outputs/stream_cost/clean_base_twins.json
from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from dataclasses import asdict
from itertools import pairwise
from pathlib import Path

import torch
from scripts.benchmarks.stream_cost_measure import StreamRequest, TimedStream, measure_streams

from text2motion.app.config.parts import with_parts_config
from text2motion.app.config.schema import Float32Precision
from text2motion.app.runtime.context import ApplicationBootstrap
from text2motion.generation.contracts import (
    NO_ANCHORS,
    Backbone,
    SamplingConfig,
    StreamAnchors,
    StudioSamplingConfig,
)

logger = logging.getLogger(__name__)
SEED = 2026
PROMPT = "a person walks forward, turns around and walks back"
DEFAULT_SECONDS = (10.0, 60.0, 600.0)
WINDOW_NOTE = "re-anchor after each token: KV = prefix + last N tokens, one full prefill each"
MEMORY_NOTE = "twins share one process: peak and allocated bytes include both twins' weights"


def stream_rate(fps: int, downsample: int) -> float:
    if fps <= 0 or downsample <= 0:
        raise ValueError(f"fps ({fps}) and downsample ({downsample}) must be positive")
    return fps / downsample


def measurement_tokens(seconds: Sequence[float], rate: float, timed: int) -> tuple[int, ...]:
    if not seconds:
        raise ValueError("give at least one measurement point in seconds")
    tokens = tuple(round(value * rate) for value in seconds)
    for value, count in zip(seconds, tokens, strict=True):
        if count <= 0 or abs(value * rate - count) > 1e-6:
            raise ValueError(f"{value} s at {rate} tokens/s is not a positive whole token count")
    if any(later <= earlier for earlier, later in pairwise(tokens)):
        raise ValueError(f"measurement points must increase strictly, got {list(seconds)}")
    if timed < 1 or any(later - earlier < timed for earlier, later in pairwise((0, *tokens))):
        raise ValueError(
            f"rounds x timing_window = {timed} tokens must be >= 1 and fit between points {tokens}"
        )
    return tokens


def twin_anchors(backbone: Backbone, window: int) -> StreamAnchors:
    if window < 0:
        raise ValueError(f"--window must be >= 0 (0 means full context), got {window}")
    if window == 0 or backbone is not Backbone.TRANSFORMER:
        return NO_ANCHORS
    return StreamAnchors(every=1, context=window)


def check_twins(backbones: list[Backbone], ckpts: list[Path], window: int) -> None:
    if len(backbones) != len(ckpts):
        raise ValueError(f"{len(backbones)} backbones but {len(ckpts)} checkpoints; give one each")
    if len(set(backbones)) != len(backbones):
        raise ValueError(f"each backbone once, got {[b.value for b in backbones]}")
    if window and Backbone.TRANSFORMER not in backbones:
        raise ValueError("--window caps the transformer KV cache; no transformer was given")


def check_downsample(configured: int, loaded: int) -> None:
    if configured != loaded:
        raise ValueError(f"tokenizer.downsample {configured} != loaded downsample {loaded}")


def check_precision(precision: Float32Precision) -> None:
    if precision is not Float32Precision.TF32:
        raise ValueError(f"benchmarks use the training precision tf32, got {precision.value}")


def check_args(args: argparse.Namespace) -> None:
    check_twins(args.backbone, args.ckpt, args.window)
    twin_anchors(Backbone.TRANSFORMER, args.window)
    if args.cfg_scale <= 0:
        raise ValueError(f"--cfg_scale must be positive, got {args.cfg_scale}")
    if args.rounds < 1:
        raise ValueError(f"--rounds must be >= 1, got {args.rounds}")
    for path in (*args.ckpt, args.tokenizer_ckpt):
        if not path.is_file():
            raise FileNotFoundError(f"{path}: checkpoint not found")
    if args.out.exists():
        raise FileExistsError(f"{args.out}: choose a new output path")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="time and memory per token as one stream grows")
    parser.add_argument("--config", required=True)
    parser.add_argument("--backbone", type=Backbone, nargs="+", required=True)
    parser.add_argument("--ckpt", type=Path, nargs="+", required=True)
    parser.add_argument("--tokenizer_ckpt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seconds", type=float, nargs="+", default=list(DEFAULT_SECONDS))
    parser.add_argument("--timing_window", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=3, help="interleaved timing rounds")
    parser.add_argument("--window", type=int, default=0, help="transformer context cap; 0 = full")
    parser.add_argument("--cfg_scale", type=float, default=StudioSamplingConfig().cfg_scale)
    parser.add_argument("--device")
    args = parser.parse_args(with_parts_config(argv))
    check_args(args)
    return args


def stream_sampling(cfg_scale: float) -> SamplingConfig:
    studio = StudioSamplingConfig()
    return SamplingConfig(studio.temperature, studio.top_p, cfg_scale, stop_at_end=False)


def twin_report(args, backbone: Backbone, ckpt: Path, rows: list[dict], rate: float) -> dict:
    window = args.window if twin_anchors(backbone, args.window).every else 0
    return {
        "backbone": backbone.value,
        "checkpoint": str(ckpt),
        "window": window,
        "window_note": WINDOW_NOTE if window else None,
        "points": [{"seconds": row["tokens"] / rate, **row} for row in rows],
    }


def summary(args, app, rate: float, request: StreamRequest, rows: list[list[dict]]) -> dict:
    twins = zip(args.backbone, args.ckpt, rows, strict=True)
    return {
        "config": args.config,
        "tokenizer_checkpoint": str(args.tokenizer_ckpt),
        "seed": SEED,
        "precision": app.config.precision.value,
        "device": torch.cuda.get_device_name() if "cuda" in str(app.device) else str(app.device),
        "decode": "eager, no cuda graph",
        "prompt": PROMPT,
        "sampling": asdict(request.sampling),
        "tokens_per_second": rate,
        "timing": f"{request.rounds} rounds x {request.timing_window} tokens per twin, interleaved",
        "memory_note": MEMORY_NOTE if len(rows) > 1 else None,
        "twins": [twin_report(args, b, c, r, rate) for b, c, r in twins],
    }


def load_streams(args, app, request: StreamRequest) -> list[TimedStream]:
    tokenizer = app.models.load_tokenizer(args.tokenizer_ckpt)
    streams = []
    for backbone, ckpt in zip(args.backbone, args.ckpt, strict=True):
        pipeline = app.models.load_text_to_motion_generator(
            backbone, ckpt, tokenizer, tokenizer_checkpoint=args.tokenizer_ckpt
        ).eval()
        check_downsample(app.config.tokenizer.downsample, pipeline.downsample)
        text = pipeline.text_encoder([PROMPT])
        anchors = twin_anchors(backbone, args.window)
        streams.append(TimedStream(pipeline.token_generator, text, request, anchors))
    return streams


def main() -> None:
    args = parse_args(sys.argv[1:])
    app = ApplicationBootstrap.from_config(args.config, device=args.device, seed=SEED)
    check_precision(app.config.precision)
    rate = stream_rate(app.config.data.fps, app.config.tokenizer.downsample)
    points = measurement_tokens(args.seconds, rate, args.rounds * args.timing_window)
    sampling = stream_sampling(args.cfg_scale)
    request = StreamRequest(sampling, points, args.timing_window, args.rounds)
    with torch.no_grad():
        rows = measure_streams(load_streams(args, app, request), request)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = summary(args, app, rate, request, rows)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
