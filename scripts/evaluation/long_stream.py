# $env:PYTHONPATH="src"; .\.venv\Scripts\python.exe -m scripts.evaluation.long_stream --parts data/view20 tokenizer/causal_heading_d2 generator/rotary_w320 --backbone mamba --ckpt runs/checkpoints/generator/r320_base_mamba.pt --tokenizer_ckpt runs/checkpoints/tokenizer/tg_fsq_20fps_100ms_e500.pt --out_path runs/outputs/long_stream/r320_base_mamba.json
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict, dataclass, replace
from functools import cache, partial
from pathlib import Path

import numpy as np
import torch
from scripts.evaluation.long_stream_timeline import (
    body_health,
    check_timeline,
    load_timeline,
    run_timeline,
    segment_frame_count,
)
from scripts.qa.long_stream_probe import (
    MemoryPolicy,
    generate,
    paired_change,
    raw_motion,
    score,
    test_prompts,
)

from text2motion.app.config.parts import with_parts_config
from text2motion.app.runtime.context import ApplicationBootstrap
from text2motion.app.runtime.run_log import start_run
from text2motion.evaluation.contracts import R_PRECISION_POOL
from text2motion.evaluation.embeddings import compute_guo_text_embeddings
from text2motion.evaluation.metrics import fid
from text2motion.generation.contracts import Backbone, StudioSamplingConfig
from text2motion.motion.contracts import Split
from text2motion.motion.recovery import recover_skeleton

logger = logging.getLogger(__name__)
SHARED_CONTEXT = 16
SEED = 2026


@dataclass(frozen=True)
class StreamSetup:
    captions: list[str]
    text_embeddings: np.ndarray
    real_embeddings: np.ndarray
    frames: int
    run_dir: Path
    sampling: StudioSamplingConfig


def memory_policies(window: int) -> tuple[MemoryPolicy, ...]:
    if window <= SHARED_CONTEXT:
        raise ValueError(f"window must exceed {SHARED_CONTEXT} tokens, got {window}")
    every = window - SHARED_CONTEXT
    return (
        MemoryPolicy("full_context", 0, 0),
        MemoryPolicy(f"window_{window}", 1, window),
        MemoryPolicy(f"reset_{every}_keep_{SHARED_CONTEXT}", every, SHARED_CONTEXT),
    )


def chosen_policies(
    window: int, names: list[str] | None, timeline: bool = False, *, per_step_text: bool = False
) -> tuple[MemoryPolicy, ...]:
    policies = tuple(
        p for p in memory_policies(window) if p.anchor_every or not timeline or per_step_text
    )
    if names is None:
        return policies
    known = {policy.name for policy in policies}
    unknown = sorted(set(names) - known)
    if unknown:
        raise ValueError(f"unknown policies {unknown}; known: {sorted(known)}")
    return tuple(policy for policy in policies if policy.name in names)


def segment_fids(
    features: list[np.ndarray], evaluator, real: np.ndarray, segments: int, frames: int
) -> list[float]:
    values = []
    for segment in range(segments):
        clips = [clip[segment * frames : (segment + 1) * frames] for clip in features]
        generated = evaluator.compute_motion_embeddings(clips)
        values.append(float(fid(real, generated, warn_rank_deficient=False)))
    return values


def real_embeddings(evaluator, frames: int) -> np.ndarray:
    resources = evaluator.resources
    clips = [raw_motion(resources, name) for name in sorted(resources.clip_ids(Split.VALIDATION))]
    crops = [clip[:frames] for clip in clips if len(clip) >= frames]
    if len(crops) < 2:
        raise ValueError(f"only {len(crops)} validation clips reach {frames} frames")
    logger.info(
        "FID reference: %s of %s validation clips, %s frames", len(crops), len(clips), frames
    )
    return evaluator.compute_motion_embeddings(crops)


def segment_health(features: list[np.ndarray], segments: int, frames: int) -> list[dict]:
    joints = [recover_skeleton(clip) for clip in features]
    return [
        body_health([j[s * frames : (s + 1) * frames] for j in joints]) for s in range(segments)
    ]


def run_policy(policy: MemoryPolicy, args, pipeline, evaluator, setup: StreamSetup) -> dict:
    tokens = args.segments * args.segment_tokens
    resources = evaluator.resources
    started = time.perf_counter()
    features = generate(
        pipeline, resources, setup.captions, tokens, args.batch_size, policy, setup.sampling
    )
    seconds = time.perf_counter() - started
    rows, measured = score(
        features,
        evaluator,
        setup.text_embeddings,
        args.segments,
        setup.frames,
        policy.name,
        setup.run_dir,
        seconds * 1000 / tokens,
    )
    fids = segment_fids(features, evaluator, setup.real_embeddings, args.segments, setup.frames)
    health = segment_health(features, args.segments, setup.frames)
    for row, value, extra in zip(rows, fids, health, strict=True):
        row.update(fid=value, **extra)
    changes = {
        "text_distance": paired_change(np.asarray(measured["text_distance"])),
        "r_top1_fixed_pool": paired_change(np.asarray(measured["r_top1"])),
    }
    return {"segments": rows, "paired_changes": changes, "decode_seconds": seconds}


def run_mode(policy: MemoryPolicy, args, pipeline, evaluator, setup: StreamSetup) -> dict:
    if args.timeline is None:
        return run_policy(policy, args, pipeline, evaluator, setup)
    reference = cache(partial(real_embeddings, evaluator))
    return run_timeline(policy, args, pipeline, evaluator, setup.sampling, reference)


def build_setup(args, app, pipeline, evaluator) -> StreamSetup:
    resources = evaluator.resources
    prompts = test_prompts(resources, args.prompts, Split.VALIDATION)
    text_inputs = [resources.build_guo_text_inputs(words) for _, words in prompts]
    frames = segment_frame_count(args.segment_tokens, pipeline.downsample)
    return StreamSetup(
        captions=[caption for caption, _ in prompts],
        text_embeddings=compute_guo_text_embeddings(
            resources.text_embedder, text_inputs, resources.device
        ),
        real_embeddings=real_embeddings(evaluator, frames),
        frames=frames,
        run_dir=start_run(
            f"long_stream_{args.backbone.value}", app.config, app.config.paths.logs_dir
        ),
        sampling=replace(StudioSamplingConfig(), cfg_scale=args.cfg_scale),
    )


def check_args(args: argparse.Namespace) -> None:
    if args.prompts < R_PRECISION_POOL or args.prompts % R_PRECISION_POOL:
        raise ValueError(f"--prompts must be a positive multiple of {R_PRECISION_POOL}")
    if args.segments < 2:
        raise ValueError("use at least two segments")
    if args.batch_size < 1:
        raise ValueError("--batch_size must be positive")
    if args.out_path.exists():
        raise FileExistsError(f"{args.out_path}: choose a new output path")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="long-stream drift test on validation captions")
    parser.add_argument("--config", required=True)
    parser.add_argument("--backbone", type=Backbone, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--tokenizer_ckpt", type=Path, required=True)
    parser.add_argument("--out_path", type=Path, required=True)
    parser.add_argument("--prompts", type=int, default=128)
    parser.add_argument("--segments", type=int, default=12)
    parser.add_argument("--segment_tokens", type=int, default=50)
    parser.add_argument("--window", type=int, default=35)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--cfg_scale", type=float, default=StudioSamplingConfig().cfg_scale)
    parser.add_argument("--device")
    parser.add_argument("--policies", nargs="+", help="memory policy names to run; default all")
    parser.add_argument("--timeline", type=Path, help='JSON list of {"text", "seconds"} entries')
    args = parser.parse_args(with_parts_config(argv))
    args.timeline = None if args.timeline is None else load_timeline(args.timeline)
    check_args(args)
    return args


def summary(args, setup: StreamSetup, results: dict, precision: str) -> dict:
    return {
        "backbone": args.backbone.value,
        "checkpoint": str(args.ckpt),
        "config": args.config,
        "split": Split.VALIDATION.value,
        "seed": SEED,
        "precision": precision,
        "prompts": len(setup.captions),
        "segments": args.segments,
        "segment_tokens": args.segment_tokens,
        "segment_frames": setup.frames,
        "window_tokens": args.window,
        "sampling": vars(setup.sampling),
        "fid_note": "FID per segment at a fixed sample count; compare only within equal counts",
        "timeline": None if args.timeline is None else [asdict(e) for e in args.timeline],
        "policies": results,
    }


def main() -> None:
    args = parse_args(sys.argv[1:])
    app = ApplicationBootstrap.from_config(args.config, device=args.device, seed=SEED)
    tokenizer = app.models.load_tokenizer(args.tokenizer_ckpt)
    pipeline = app.models.load_text_to_motion_generator(
        args.backbone, args.ckpt, tokenizer, tokenizer_checkpoint=args.tokenizer_ckpt
    ).eval()
    policies = chosen_policies(
        args.window,
        args.policies,
        args.timeline is not None,
        per_step_text=pipeline.token_generator.cfg.per_step_text,
    )
    if args.timeline is not None:
        check_timeline(args.timeline, pipeline.downsample, policies)
    evaluator = app.create_humanml3d_generation_evaluator()
    with torch.no_grad():
        setup = build_setup(args, app, pipeline, evaluator)
        results = {
            policy.name: run_mode(policy, args, pipeline, evaluator, setup) for policy in policies
        }
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    report = summary(args, setup, results, app.config.precision.value)
    args.out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("wrote %s", args.out_path)


if __name__ == "__main__":
    main()
