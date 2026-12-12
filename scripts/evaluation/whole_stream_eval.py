# $env:PYTHONPATH="src"; .\.venv\Scripts\python.exe -m scripts.evaluation.whole_stream_eval --parts data/legal20 tokenizer/causal_heading_d2 generator/rotary_w320 --backbone mamba --ckpt_list runs/checkpoints/generator/clean_base_mamba.pt --tokenizer_ckpt runs/checkpoints/tokenizer/tgl_fsq_20fps_100ms.pt --policies reset_19_keep_16 --out_path runs/outputs/whole_stream/clean_base_mamba.json
from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import torch
from scripts.evaluation.long_stream import SEED, chosen_policies
from scripts.evaluation.long_stream_timeline import segment_frame_count
from scripts.evaluation.whole_stream_data import (
    BUCKET_EDGES,
    SELECT_FROM_SECONDS,
    SPLIT_LISTS,
    buckets,
    check_window_edges,
    load_recordings,
    select_checkpoint,
)
from scripts.evaluation.whole_stream_run import WholeSetup, reference, run_policy, text_follow

from text2motion.app.config.parts import with_parts_config
from text2motion.app.runtime.context import ApplicationBootstrap
from text2motion.generation.contracts import Backbone, StudioSamplingConfig
from text2motion.motion.representation import FPS

logger = logging.getLogger(__name__)
VIEW = Path("data/views/BABELWhole_120fps_to_20fps_stride")
LABELS = Path("data/BABELWhole_120fps/labels.json")
VALIDATION = "val"
TEXT_NOTE = "skipped: BABEL labels carry no word/POS tokens and no POS tagger is installed"
FID_NOTE = "small real-window counts differ per bucket; compare checkpoints within a bucket"
SEED_NOTE = "stream k of every recording uses seed crc32('2026:timeline:k'); paired across checks"


def check_args(args: argparse.Namespace) -> None:
    if args.samples < 1:
        raise ValueError(f"--samples must be positive, got {args.samples}")
    missing = [str(path) for path in args.ckpt_list if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"checkpoints not found: {missing}")
    if len(set(args.ckpt_list)) != len(args.ckpt_list):
        raise ValueError(f"--ckpt_list repeats a checkpoint: {[str(p) for p in args.ckpt_list]}")
    if args.split != VALIDATION and len(args.ckpt_list) != 1:
        raise ValueError(
            "--split test scores one selected checkpoint; pass exactly one in --ckpt_list"
        )
    if not args.view.is_dir():
        raise FileNotFoundError(f"view folder not found: {args.view}")
    if args.out_path.exists():
        raise FileExistsError(f"{args.out_path}: choose a new output path")


def check_selection(select: str | None, policies) -> str:
    names = [policy.name for policy in policies]
    chosen = names[0] if select is None else select
    if chosen not in names:
        raise ValueError(f"--select_policy {chosen!r} is not among the run policies {names}")
    return chosen


def check_policy_support(policies, per_step_text: bool) -> None:
    for policy in policies:
        text_follow(policy, per_step_text)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="stream held-out whole recordings, score by time")
    parser.add_argument("--config", required=True)
    parser.add_argument("--backbone", type=Backbone, required=True)
    parser.add_argument("--ckpt_list", type=Path, nargs="+", required=True)
    parser.add_argument("--tokenizer_ckpt", type=Path, required=True)
    parser.add_argument("--out_path", type=Path, required=True)
    parser.add_argument("--split", choices=sorted(SPLIT_LISTS), default=VALIDATION)
    parser.add_argument("--view", type=Path, default=VIEW)
    parser.add_argument("--labels", type=Path, default=LABELS)
    parser.add_argument("--min_seconds", type=float, default=30.0)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--window", type=int, default=35)
    parser.add_argument("--window_tokens", type=int, default=50)
    parser.add_argument("--cfg_scale", type=float, default=StudioSamplingConfig().cfg_scale)
    parser.add_argument("--device")
    parser.add_argument("--policies", nargs="+", help="memory policy names; default all")
    parser.add_argument("--select_policy", help="policy that ranks checkpoints; default the first")
    args = parser.parse_args(with_parts_config(argv))
    check_args(args)
    return args


def build_setup(args, evaluator, downsample: int) -> WholeSetup:
    if evaluator.resources.data_fps != FPS:
        raise ValueError(f"the matcher data runs at {evaluator.resources.data_fps} fps, need {FPS}")
    window_frames = segment_frame_count(args.window_tokens, downsample)
    check_window_edges(BUCKET_EDGES, window_frames)
    chosen = buckets(BUCKET_EDGES)
    recordings = load_recordings(args.view, args.labels, args.split, args.min_seconds)
    logger.info("%s recordings, %.1f min", len(recordings), sum(r.seconds for r in recordings) / 60)
    return WholeSetup(
        recordings=recordings,
        buckets=chosen,
        window_frames=window_frames,
        samples=args.samples,
        sampling=replace(StudioSamplingConfig(), cfg_scale=args.cfg_scale),
        reference=reference(evaluator, recordings, chosen, window_frames, downsample),
    )


def scored_checkpoints(args, app, tokenizer, evaluator, setup, policies) -> Iterator[dict]:
    results = {}
    for checkpoint in args.ckpt_list:
        pipeline = app.models.load_text_to_motion_generator(
            args.backbone, checkpoint, tokenizer, tokenizer_checkpoint=args.tokenizer_ckpt
        ).eval()
        per_step = pipeline.token_generator.cfg.per_step_text
        with torch.no_grad():
            results[str(checkpoint)] = {
                p.name: run_policy(p, pipeline, evaluator, setup, per_step) for p in policies
            }
        del pipeline
        gc.collect()
        torch.cuda.empty_cache()
        yield results


def summary(args, setup: WholeSetup, results: dict, select: str, precision: str) -> dict:
    report = {
        "backbone": args.backbone.value,
        "config": args.config,
        "split": args.split,
        "seed": SEED,
        "seed_note": SEED_NOTE,
        "fid_note": FID_NOTE,
        "precision": precision,
        "samples_per_recording": setup.samples,
        "window_frames": setup.window_frames,
        "buckets": [b.label for b in setup.buckets],
        "recordings": [{"name": r.name, "seconds": r.seconds} for r in setup.recordings],
        "minutes": sum(r.seconds for r in setup.recordings) / 60,
        "sampling": vars(setup.sampling),
        "text_scores": TEXT_NOTE,
        "real_health": {k: v["health"] for k, v in setup.reference.items()},
        "checkpoints": results,
    }
    if args.split == VALIDATION:
        scores = {name: found[select]["mean_fid_from_10s"] for name, found in results.items()}
        report["selection"] = {"policy": select, "from_seconds": SELECT_FROM_SECONDS}
        report["selection"].update(select_checkpoint(scores))
    return report


def main() -> None:
    args = parse_args(sys.argv[1:])
    app = ApplicationBootstrap.from_config(args.config, device=args.device, seed=SEED)
    policies = chosen_policies(args.window, args.policies)
    select = check_selection(args.select_policy, policies)
    check_policy_support(policies, app.config.generator.per_step_text)
    tokenizer = app.models.load_tokenizer(args.tokenizer_ckpt)
    evaluator = app.create_humanml3d_generation_evaluator()
    with torch.no_grad():
        setup = build_setup(args, evaluator, tokenizer.downsample)
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    precision = app.config.precision.value
    for results in scored_checkpoints(args, app, tokenizer, evaluator, setup, policies):
        report = summary(args, setup, results, select, precision)
        args.out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        logger.info("wrote %s (%s checkpoints)", args.out_path, len(results))


if __name__ == "__main__":
    main()
