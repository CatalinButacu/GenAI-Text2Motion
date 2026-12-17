# $env:PYTHONPATH="src"; .\.venv\Scripts\python.exe -m scripts.evaluation.recall_probe --config configs\generator\a1\long_a1_120.yaml --backbone mamba --ckpt runs\checkpoints\generator\long_a1_120_mamba_check080.pt --tokenizer_ckpt runs\checkpoints\tokenizer\tgl_fsq_20fps_100ms.pt --out_path recall.json
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from scripts.evaluation.long_stream import SEED, chosen_policies
from scripts.evaluation.long_stream_timeline import fixed_length_sampling, text_schedule
from scripts.evaluation.whole_stream_run import decoded_streams, stream_seeds
from scripts.qa.long_stream_probe import MemoryPolicy

from text2motion.app.config.parts import with_parts_config
from text2motion.app.runtime.context import ApplicationBootstrap
from text2motion.generation.contracts import Backbone, StreamAnchors, StudioSamplingConfig
from text2motion.generation.model.sampling import seeded_sampling_uniforms
from text2motion.motion.kinematics import facing_direction_np
from text2motion.motion.recovery import recover_skeleton
from text2motion.motion.representation import JOINTS

DELAYS = (0, 35, 100, 300)
WINDOW = 35
SEGMENT_TOKENS = 40
FILLER = "a person stands still"
QUERY = "the person does the same action again"
WRISTS, SHOULDERS = (20, 21), (16, 17)
BOOTSTRAP_DRAWS = 10_000
LOGGER = logging.getLogger(__name__)


def check_joints(joints: np.ndarray, min_frames: int) -> None:
    if joints.ndim != 3 or joints.shape[1:] != (JOINTS, 3) or len(joints) < min_frames:
        raise ValueError(f"expected at least {min_frames} frames of {JOINTS} xyz joints")
    if not np.isfinite(joints).all():
        raise ValueError("joints must be finite")


def wrist_height(joints: np.ndarray, fps: float) -> float:
    check_joints(joints, 1)
    left, right = WRISTS
    return float((joints[:, left, 1] - joints[:, right, 1]).mean())


def forward_velocity(joints: np.ndarray, fps: float) -> float:
    check_joints(joints, 2)
    left, right = SHOULDERS
    across = joints[1:, right] - joints[1:, left]
    if np.any(np.linalg.norm(across[:, (0, 2)], axis=1) < 1e-6):
        raise ValueError("cannot infer facing from coincident horizontal shoulders")
    facing = facing_direction_np(across, sigma_frames=0.0)
    return float((np.diff(joints[:, 0], axis=0) * facing).sum(axis=1).mean() * fps)


@dataclass(frozen=True)
class CuePair:
    name: str
    a: str
    b: str
    feature: Callable[[np.ndarray, float], float]
    unit: str


CUES = (
    CuePair(
        "hand",
        "a person raises their left hand",
        "a person raises their right hand",
        wrist_height,
        "m",
    ),
    CuePair("walk", "a person walks forward", "a person walks backward", forward_velocity, "m/s"),
)


def token_counts(delay: int, sanity: bool) -> tuple[int, ...]:
    if type(delay) is not int or delay not in DELAYS:
        raise ValueError(f"delay must be one of {DELAYS}, got {delay!r}")
    if sanity and delay != 0:
        raise ValueError("sanity scores the cue itself and requires a delay of 0")
    if sanity:
        return (SEGMENT_TOKENS,)
    return (SEGMENT_TOKENS, *((delay,) if delay else ()), SEGMENT_TOKENS)


def paired_indices(
    pipeline,
    cue: CuePair,
    counts: tuple[int, ...],
    policy: MemoryPolicy,
    seeds: Sequence[int],
    sampling: StudioSamplingConfig,
) -> torch.Tensor:
    batch = len(seeds)
    conditions = [pipeline.text_encoder([cue.a] * batch + [cue.b] * batch)]
    shared_texts = ((), (QUERY,), (FILLER, QUERY))[len(counts) - 1]
    for text in shared_texts:
        shared = pipeline.text_encoder([text]).expand(batch * 2, -1, -1)
        conditions.append(shared)
    model = pipeline.token_generator
    first = conditions[0]
    draws = seeded_sampling_uniforms(seeds, sum(counts), model.cfg.num_codebooks, first.device)
    anchors = StreamAnchors(
        every=policy.anchor_every,
        context=policy.anchor_context,
        text_at=text_schedule(conditions, counts) if len(counts) > 1 else None,
        per_token_text=len(counts) > 1,
    )
    steps = model.stream_token_indices(
        first, sum(counts), fixed_length_sampling(sampling), torch.cat((draws, draws)), anchors
    )
    return torch.stack(list(steps), dim=1)


def cue_scores(
    pipeline, resources, cue: CuePair, counts, policy, seeds, args, sampling
) -> np.ndarray:
    batches = []
    start = sum(counts[:-1]) * pipeline.downsample
    for offset in range(0, len(seeds), args.batch_size):
        group = seeds[offset : offset + args.batch_size]
        indices = paired_indices(pipeline, cue, counts, policy, group, sampling)
        clips = decoded_streams(pipeline, resources, indices)
        values = [cue.feature(recover_skeleton(clip)[start:], args.fps) for clip in clips]
        batches.append(np.asarray(values).reshape(2, len(group)).T)
    return np.concatenate(batches)


def paired_accuracy(values: np.ndarray) -> np.ndarray:
    a, b = values[..., 0], values[..., 1]
    return (a > b) + 0.5 * (a == b)


def bootstrap_interval(hits: np.ndarray) -> list[float]:
    cues, pairs = hits.shape
    rng = np.random.default_rng(SEED)
    indices = rng.integers(pairs, size=(cues, BOOTSTRAP_DRAWS, pairs))
    replicates = hits[np.arange(cues)[:, None, None], indices].mean(axis=(0, 2))
    return np.quantile(replicates, [0.025, 0.975]).tolist()


def summarize_cue(cue: CuePair, values: np.ndarray) -> dict:
    return {
        "cue_a": cue.a,
        "cue_b": cue.b,
        "unit": cue.unit,
        "accuracy": float(paired_accuracy(values).mean()),
        "ties": int(np.count_nonzero(values[:, 0] == values[:, 1])),
        "arm_sign_accuracy": [float((values[:, 0] > 0).mean()), float((values[:, 1] < 0).mean())],
        "paired_features_a_b": values.tolist(),
    }


def run_case(pipeline, resources, policy, delay, args, sampling) -> dict:
    started = time.monotonic()
    counts = token_counts(delay, args.sanity)
    seeds = np.asarray(stream_seeds(args.pairs * len(CUES))).reshape(len(CUES), args.pairs)
    values = np.stack(
        [
            cue_scores(pipeline, resources, cue, counts, policy, group.tolist(), args, sampling)
            for cue, group in zip(CUES, seeds, strict=True)
        ]
    )
    hits = paired_accuracy(values)
    LOGGER.info(
        "recall %s delay=%d completed in %.1fs", policy.name, delay, time.monotonic() - started
    )
    return {
        "delay_tokens": delay,
        "scored_from_token": sum(counts[:-1]),
        "pairs": hits.size,
        "accuracy": float(hits.mean()),
        "chance": 0.5,
        "bootstrap_95_ci": bootstrap_interval(hits),
        "cues": {cue.name: summarize_cue(cue, row) for cue, row in zip(CUES, values, strict=True)},
    }


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Paired early-cue recall in a motion stream")
    parser.add_argument("--config", required=True)
    parser.add_argument("--backbone", type=Backbone, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--tokenizer_ckpt", type=Path, required=True)
    parser.add_argument("--out_path", type=Path, required=True)
    parser.add_argument("--device")
    parser.add_argument("--delays", type=int, nargs="+", choices=DELAYS)
    parser.add_argument("--policies", nargs="+")
    parser.add_argument("--pairs", type=int, default=32, help="pairs per cue family")
    parser.add_argument("--batch_size", type=int, default=4, help="pairs per decode batch")
    parser.add_argument("--cfg_scale", type=float, default=StudioSamplingConfig().cfg_scale)
    parser.add_argument("--sanity", action="store_true", help="score the explicit cue itself")
    args = parser.parse_args(with_parts_config(list(argv)))
    args.delays = args.delays if args.delays is not None else ((0,) if args.sanity else DELAYS)
    for delay in args.delays:
        token_counts(delay, args.sanity)
    if args.pairs < 2 or args.batch_size < 1:
        parser.error("need at least two pairs per cue and a positive batch size")
    return args


def report_metadata(args, app, sampling) -> dict:
    return {
        "config": args.config,
        "fps": args.fps,
        "batch_size": args.batch_size,
        "backbone": args.backbone.value,
        "checkpoint": str(args.ckpt),
        "tokenizer_checkpoint": str(args.tokenizer_ckpt),
        "seed": SEED,
        "precision": app.config.precision.value,
        "sampling": vars(sampling),
        "mode": "sanity" if args.sanity else "recall",
        "segment_tokens": SEGMENT_TOKENS,
        "shared_prompts": () if args.sanity else (FILLER, QUERY),
        "scoring": "A>B wins; ties count half; bootstrap resamples pairs within cue family",
        "replay": "re-anchors replay retained tokens under the current prompt",
    }


@torch.no_grad()
def main() -> None:
    args = parse_args(sys.argv[1:])
    policies = chosen_policies(WINDOW, args.policies)
    if args.out_path.exists():
        raise FileExistsError(f"{args.out_path}: choose a new output path")
    app = ApplicationBootstrap.from_config(args.config, device=args.device, seed=SEED)
    if not app.config.tokenizer.causal:
        raise ValueError("recall needs a causal motion tokenizer")
    if not args.sanity and not app.config.generator.per_step_text:
        raise ValueError("exact recall delays require generator.per_step_text (A1)")
    tokenizer = app.models.load_tokenizer(args.tokenizer_ckpt)
    pipeline = app.models.load_text_to_motion_generator(
        args.backbone, args.ckpt, tokenizer, tokenizer_checkpoint=args.tokenizer_ckpt
    ).eval()
    args.fps = app.config.data.fps
    scaler = app.create_motion_repository().load_scaler()
    sampling = replace(StudioSamplingConfig(), cfg_scale=args.cfg_scale)
    report = report_metadata(args, app, sampling)
    report["policies"] = {
        p.name: [run_case(pipeline, scaler, p, d, args, sampling) for d in args.delays]
        for p in policies
    }
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    with args.out_path.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
