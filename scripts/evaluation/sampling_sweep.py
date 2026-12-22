# $env:PYTHONPATH="src"; .\.venv\Scripts\python.exe scripts/evaluation/sampling_sweep.py --config configs/generator/studio_a34/heading.yaml --out runs/outputs/A58/T2/heading.jsonl
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from text2motion.app.runtime.context import ApplicationBootstrap
from text2motion.evaluation.metrics import clip_set_digest
from text2motion.evaluation.quality.rates import set_quality
from text2motion.evaluation.reports import calculate_run_metrics
from text2motion.generation.contracts import SamplingConfig
from text2motion.motion.contracts import Split

SEED = 2026
TWINS = (
    ("mamba", Path("runs/checkpoints/generator/a34_mamba_check080.pt")),
    ("transformer", Path("runs/checkpoints/generator/a34_transformer_check080.pt")),
)
TOKENIZER = Path("runs/checkpoints/tokenizer/a34_rvq_check100.pt")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="validation FID and R@1 per sampling setting, both twins interleaved"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--cfg", type=float, nargs="+", default=[1.0, 1.5, 2.5, 4.0])
    parser.add_argument("--temperature", type=float, nargs="+", default=[1.0, 0.8])
    parser.add_argument("--top_p", type=float, nargs="+", default=[0.9])
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--depth", type=int, nargs="+", default=[0])
    parser.add_argument("--max_clips", type=int, default=600)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(f"{args.out}: choose a new output path")
    return args


def limit_depth(tokenizer, depth: int) -> None:
    stack = tokenizer.network.quantizer_stack()
    stages = len(stack.quantizers)
    if not 0 <= depth <= stages:
        raise ValueError(f"depth {depth} outside 0..{stages}")
    used = stack.quantizers[: depth or stages]

    def indices_to_codes(indices):
        indices = stack.checked_indices(indices)
        return sum(q.indices_to_codes(indices[..., s]) for s, q in enumerate(used))

    stack.indices_to_codes = indices_to_codes


def score_cell(evaluator, model, sampling, args) -> dict:
    runs, ids, digest, quality = [], None, None, {}
    for run in range(args.runs):
        samples = evaluator.generate_evaluation_set(
            model, Split.VALIDATION, args.max_clips, sampling, args.batch_size, run=run
        )
        if samples.dropped["empty_generation"]:
            raise RuntimeError(f"incomplete validation population: {samples.dropped}")
        if ids is not None and samples.sample_ids != ids:
            raise RuntimeError("runs scored different sample sets")
        ids, digest = samples.sample_ids, clip_set_digest(samples.reference)
        if run == 0:
            quality = set_quality(samples, evaluator.resources.data_fps)
        reference = evaluator.compute_motion_embeddings(samples.reference)
        generated = evaluator.compute_motion_embeddings(samples.generated)
        captions = evaluator.caption_embeddings(samples)
        runs.append(
            calculate_run_metrics(
                reference, generated, *captions, np.random.default_rng(SEED + run)
            )
        )
    keys = ("fid", "r_top1", "r_top3", "mm_dist", "diversity")
    return {
        "clips": len(ids),
        "reference_digest": digest,
        "quality": quality,
        **{key: float(np.mean([r[key] for r in runs])) for key in keys},
        **{f"{key}_runs": [float(r[key]) for r in runs] for key in keys},
    }


@torch.inference_mode()
def main() -> None:
    args = parse_args(sys.argv[1:])
    app = ApplicationBootstrap.from_config(args.config, seed=SEED)
    evaluator = app.create_humanml3d_generation_evaluator()
    tokenizer = app.models.load_tokenizer(TOKENIZER)
    models = {
        name: app.models.load_text_to_motion_generator(
            name, path, tokenizer, tokenizer_checkpoint=TOKENIZER
        )
        for name, path in TWINS
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for depth, cfg, temperature, top_p in itertools.product(
        args.depth, args.cfg, args.temperature, args.top_p
    ):
        limit_depth(tokenizer, depth)
        sampling = SamplingConfig(temperature=temperature, top_p=top_p, cfg_scale=cfg)
        for name, model in models.items():
            started = time.perf_counter()
            cell = score_cell(evaluator, model, sampling, args)
            record = {
                "config": args.config,
                "twin": name,
                "cfg": cfg,
                "temperature": temperature,
                "top_p": top_p,
                "seconds": round(time.perf_counter() - started, 1),
                **cell,
            }
            with args.out.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            print(
                name,
                cfg,
                temperature,
                top_p,
                f"FID {cell['fid']:.3f} R@1 {cell['r_top1']:.3f} clips {cell['clips']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
