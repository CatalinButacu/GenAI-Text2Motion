# $env:PYTHONPATH="src"; .\.venv\Scripts\python.exe scripts/evaluation/real_motion_ceiling.py --config configs/generator/studio_a34/rvq.yaml --out runs/outputs/A58/T1/real_ceiling_600.json
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from text2motion.app.runtime.context import ApplicationBootstrap
from text2motion.evaluation.metrics import fid
from text2motion.evaluation.reports import R_PRECISION_POOL, calculate_run_metrics
from text2motion.evaluation.samples import chosen_caption_index
from text2motion.motion.contracts import Split

SEED = 2026
RUNS = 20


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="matcher scores of real motion: the ceiling for any generator"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", type=Split, default=Split.VALIDATION)
    parser.add_argument("--max_clips", type=int, default=600)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(f"{args.out}: choose a new output path")
    return args


def caption_embeddings(evaluator, samples, run):
    resources = evaluator.resources
    from text2motion.evaluation.embeddings import compute_guo_text_embeddings

    tokens = [sample.caption_tokens[chosen_caption_index(sample, run)] for sample in samples]
    inputs = [resources.build_guo_text_inputs(t) for t in tokens]
    return compute_guo_text_embeddings(resources.text_embedder, inputs, resources.device)


def split_half_fid(motion_emb, rng):
    order = rng.permutation(len(motion_emb))
    half = len(order) // 2
    return fid(motion_emb[order[:half]], motion_emb[order[half : 2 * half]])


def main() -> None:
    args = parse_args(sys.argv[1:])
    app = ApplicationBootstrap.from_config(args.config, seed=SEED)
    evaluator = app.create_humanml3d_generation_evaluator()
    samples, dropped = evaluator.evaluation_samples(args.split, args.max_clips)
    motion_emb = evaluator.compute_motion_embeddings([s.reference for s in samples])
    rng = np.random.default_rng(SEED)
    per_clip = [np.array([index]) for index in range(len(samples))]
    runs = [
        calculate_run_metrics(
            motion_emb, motion_emb, caption_embeddings(evaluator, samples, run), per_clip, rng
        )
        for run in range(RUNS)
    ]
    halves = [split_half_fid(motion_emb, rng) for _ in range(RUNS)]
    keys = ("r_top1", "r_top2", "r_top3", "mm_dist", "diversity")
    report = {
        "split": str(args.split.value),
        "clip_ids": args.max_clips,
        "clips": len(samples),
        "dropped": dropped,
        "pool": R_PRECISION_POOL,
        "runs": RUNS,
        **{key: float(np.mean([r[key] for r in runs])) for key in keys},
        **{f"{key}_sd": float(np.std([r[key] for r in runs])) for key in keys},
        "split_half_fid": float(np.mean(halves)),
        "split_half_fid_sd": float(np.std(halves)),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
