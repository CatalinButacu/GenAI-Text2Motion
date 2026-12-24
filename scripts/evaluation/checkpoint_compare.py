# $env:PYTHONPATH="src"; .\.venv\Scripts\python.exe scripts/evaluation/checkpoint_compare.py --config configs/generator/studio_a34/heading.yaml --twin mamba --checkpoints a34_mamba_check080 a58_noise_mamba_check095 --out runs/outputs/A58/T12/compare_mamba.jsonl
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from text2motion.app.runtime.context import ApplicationBootstrap
from text2motion.evaluation.quality.rates import set_quality
from text2motion.evaluation.reports import calculate_run_metrics
from text2motion.generation.contracts import SamplingConfig
from text2motion.motion.contracts import Split

SEED = 2026
TOKENIZER = Path("runs/checkpoints/tokenizer/a34_rvq_check100.pt")
GENERATORS = Path("runs/checkpoints/generator")
KEYS = ("fid", "r_top1", "r_top3", "mm_dist", "diversity")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--twin", choices=("mamba", "transformer"), required=True)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--cfg", type=float, default=6.0)
    parser.add_argument("--temperatures", type=float, nargs="+", default=[1.0])
    parser.add_argument("--drawn_codes", type=int, default=2)
    parser.add_argument("--max_clips", type=int, default=600)
    parser.add_argument("--runs", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def score_run(evaluator, model, sampling, max_clips: int, run: int) -> dict[str, float]:
    samples = evaluator.generate_evaluation_set(
        model, Split.VALIDATION, max_clips, sampling, 32, run=run
    )
    if samples.dropped["empty_generation"]:
        raise RuntimeError(f"incomplete validation population: {samples.dropped}")
    reference = evaluator.compute_motion_embeddings(samples.reference)
    generated = evaluator.compute_motion_embeddings(samples.generated)
    captions = evaluator.caption_embeddings(samples)
    rng = np.random.default_rng(SEED + run)
    metrics = calculate_run_metrics(reference, generated, *captions, rng)
    quality = set_quality(samples, evaluator.resources.data_fps)
    return {
        "clips": len(samples.sample_ids),
        **{key: round(float(metrics[key]), 4) for key in KEYS},
        "jerk": round(quality["quality_20fps_mean_jerk_cm_per_frame3"], 4),
        "slide": round(quality["quality_20fps_foot_skate_m_per_s"], 4),
    }


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    app = ApplicationBootstrap.from_config(args.config, seed=SEED)
    evaluator = app.create_humanml3d_generation_evaluator()
    tokenizer = app.models.load_tokenizer(TOKENIZER)
    models = {
        name: app.models.load_text_to_motion_generator(
            args.twin, GENERATORS / f"{name}.pt", tokenizer, tokenizer_checkpoint=TOKENIZER
        ).eval()
        for name in args.checkpoints
    }
    for run, temperature, name in itertools.product(range(args.runs), args.temperatures, models):
        sampling = SamplingConfig(
            temperature=temperature, top_p=1.0, cfg_scale=args.cfg, drawn_codes=args.drawn_codes
        )
        scores = score_run(evaluator, models[name], sampling, args.max_clips, run)
        record = json.dumps({"checkpoint": name, "temperature": temperature, "run": run, **scores})
        with args.out.open("a", encoding="utf-8") as handle:
            handle.write(record + "\n")
        print(record, flush=True)


if __name__ == "__main__":
    main()
