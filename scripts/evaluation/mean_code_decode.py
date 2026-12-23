# $env:PYTHONPATH="src"; .\.venv\Scripts\python.exe scripts/evaluation/mean_code_decode.py --config configs/generator/studio_a34/heading.yaml --twin transformer --out runs/outputs/A58/mean_code/transformer.jsonl
from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from text2motion.app.runtime.context import ApplicationBootstrap
from text2motion.evaluation.generated_set import collect_scorable_set, token_length_batches
from text2motion.evaluation.quality.rates import set_quality
from text2motion.evaluation.reports import calculate_run_metrics
from text2motion.evaluation.samples import chosen_caption_index, deterministic_generation_seed
from text2motion.generation.contracts import SamplingConfig
from text2motion.generation.losses import codebook_tables
from text2motion.generation.model.streaming import loop
from text2motion.generation.model.streaming.decoding import combine_guidance
from text2motion.motion.contracts import Split

SEED = 2026
TOKENIZER = Path("runs/checkpoints/tokenizer/a34_rvq_check100.pt")
KEYS = ("fid", "r_top1", "r_top3", "mm_dist", "diversity")


@contextmanager
def recorded_means(tables: list[torch.Tensor], means: list[torch.Tensor]):
    original = loop.sample_step
    stacked = torch.stack(tables)

    def sample(model, logits, sampling, uniforms, index):
        guided = combine_guidance(logits, sampling.cfg_scale)[..., : stacked.size(1)]
        means.append(torch.einsum("blv,lvd->bld", guided.softmax(-1), stacked))
        return original(model, logits, sampling, uniforms, index)

    loop.sample_step = sample
    try:
        yield
    finally:
        loop.sample_step = original


@contextmanager
def decoded_latent(network, latent: torch.Tensor):
    stack = network.quantizer_stack()
    stack.indices_to_codes = lambda indices: latent
    try:
        yield
    finally:
        del stack.indices_to_codes


def mixed_latent(tables, indices, means, sampled_levels: int) -> torch.Tensor:
    drawn = [table[indices[..., level]] for level, table in enumerate(tables[:sampled_levels])]
    return sum(drawn, means[:, :, sampled_levels:].sum(2))


def batch_motions(pipeline, resources, batch, steps: int, sampling, run: int, arms) -> dict:
    network = pipeline.tokenizer.network
    tables = codebook_tables(network, resources.device)
    captions = [sample.captions[chosen_caption_index(sample, run)] for sample in batch]
    seeds = [deterministic_generation_seed(sample.sample_id, run) for sample in batch]
    recorded: list[torch.Tensor] = []
    with recorded_means(tables, recorded):
        drawn = pipeline.sample_steps(captions, steps, sampling, seeds)
    indices = torch.stack([step.tokens for step in drawn], dim=1)
    lengths = pipeline.row_lengths(indices)
    means = torch.stack(recorded, dim=1)
    motions = {}
    for kept in arms:
        with decoded_latent(network, mixed_latent(tables, indices, means, kept)):
            rows = pipeline.decode_rows(indices, lengths)
        motions[kept] = [np.asarray(resources.denormalize(row.cpu().numpy())) for row in rows]
    return motions


def arm_metrics(evaluator, samples, chosen, motions, run: int) -> dict[str, float]:
    scored = collect_scorable_set(Split.VALIDATION, samples, chosen, motions, {})
    reference = evaluator.compute_motion_embeddings(scored.reference)
    generated = evaluator.compute_motion_embeddings(scored.generated)
    captions = evaluator.caption_embeddings(scored)
    rng = np.random.default_rng(SEED + run)
    metrics = calculate_run_metrics(reference, generated, *captions, rng)
    quality = set_quality(scored, evaluator.resources.data_fps)
    return {
        **{key: float(metrics[key]) for key in KEYS},
        "jerk": quality["quality_20fps_mean_jerk_cm_per_frame3"],
        "slide": quality["quality_20fps_foot_skate_m_per_s"],
    }


@torch.no_grad()
def run_arms(evaluator, pipeline, args, run: int) -> dict[int, dict[str, float]]:
    samples, _ = evaluator.evaluation_samples(Split.VALIDATION, args.max_clips)
    chosen = [chosen_caption_index(sample, run) for sample in samples]
    sampling = SamplingConfig(temperature=1.0, top_p=1.0, cfg_scale=args.cfg)
    motions: dict[int, list] = {kept: [None] * len(samples) for kept in args.sampled_levels}
    for steps, group in token_length_batches(samples, 32):
        batch = [samples[index] for index in group]
        decoded = batch_motions(
            pipeline, evaluator.resources, batch, steps, sampling, run, args.sampled_levels
        )
        for kept, rows in decoded.items():
            for position, row in zip(group, rows, strict=True):
                motions[kept][position] = row
    return {
        kept: arm_metrics(evaluator, samples, chosen, rows, run) for kept, rows in motions.items()
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--twin", choices=("mamba", "transformer"), required=True)
    parser.add_argument("--cfg", type=float, default=6.0)
    parser.add_argument("--sampled_levels", type=int, nargs="+", default=[8, 6, 4, 2, 1, 0])
    parser.add_argument("--max_clips", type=int, default=600)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    app = ApplicationBootstrap.from_config(args.config, seed=SEED)
    evaluator = app.create_humanml3d_generation_evaluator()
    pipeline = app.models.load_text_to_motion_generator(
        args.twin,
        Path(f"runs/checkpoints/generator/a34_{args.twin}_check080.pt"),
        app.models.load_tokenizer(TOKENIZER),
        tokenizer_checkpoint=TOKENIZER,
    ).eval()
    for run in range(args.runs):
        for kept, metrics in run_arms(evaluator, pipeline, args, run).items():
            rounded = {key: round(value, 4) for key, value in metrics.items()}
            record = {"twin": args.twin, "run": run, "sampled_levels": kept, **rounded}
            with args.out.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
