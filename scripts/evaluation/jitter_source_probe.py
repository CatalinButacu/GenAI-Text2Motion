# $env:PYTHONPATH="src"; .\.venv\Scripts\python.exe scripts/evaluation/jitter_source_probe.py --config configs/generator/studio_a34/heading.yaml --twin transformer --out runs/outputs/A58/jitter_source/transformer.jsonl
from __future__ import annotations

import argparse
import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from text2motion.app.runtime.context import ApplicationBootstrap
from text2motion.evaluation.generated_set import token_length_batches
from text2motion.evaluation.quality.rates import clip_quality
from text2motion.evaluation.samples import chosen_caption_index, deterministic_generation_seed
from text2motion.generation.contracts import SamplingConfig
from text2motion.generation.model.sampling import sample_logits, seeded_sampling_uniforms
from text2motion.generation.model.streaming import loop
from text2motion.generation.model.streaming.decoding import combine_guidance, with_null_rows
from text2motion.motion.contracts import Split

SEED = 2026
TOKENIZER = Path("runs/checkpoints/tokenizer/a34_rvq_check100.pt")
JERK = "quality_20fps_mean_jerk_cm_per_frame3"
SLIDE = "quality_20fps_foot_skate_m_per_s"


def true_levels(levels: int) -> dict[str, list[int]]:
    return {
        "all_sampled": [],
        "true_first": [0],
        "true_first_two": [0, 1],
        "true_first_four": [0, 1, 2, 3],
        "true_rest": list(range(1, levels)),
    }


@contextmanager
def forced_codes(true: torch.Tensor, kept: list[int]):
    original = loop.sample_step

    def sample(model, logits, sampling, uniforms, index):
        codes = original(model, logits, sampling, uniforms, index)
        codes[:, kept] = true[:, index, kept]
        return codes

    loop.sample_step = sample
    try:
        yield
    finally:
        loop.sample_step = original


def true_history_codes(generator, text, true, sampling, uniforms) -> torch.Tensor:
    logits = generator(torch.cat([true, true]), with_null_rows(text, True))
    logits = combine_guidance(logits, sampling.cfg_scale)
    logits[..., generator.end_id] = float("-inf")
    return sample_logits(logits, sampling.temperature, sampling.top_p, uniforms)


def free_running_codes(generator, text, true, sampling, uniforms, kept) -> torch.Tensor:
    with forced_codes(true, kept):
        steps = generator.stream_token_indices(
            text, true.size(1), sampling=sampling, uniforms=uniforms
        )
        return torch.stack(list(steps), dim=1)


def keep_true(sampled: torch.Tensor, true: torch.Tensor, kept: list[int]) -> torch.Tensor:
    mixed = sampled.clone()
    mixed[..., kept] = true[..., kept]
    return mixed


def true_codes(pipeline, resources, batch, steps: int, device) -> torch.Tensor:
    frames = steps * pipeline.downsample
    motion = np.stack([resources.normalize(sample.reference[:frames]) for sample in batch])
    return pipeline.tokenizer.network.encode(torch.as_tensor(motion).float().to(device))


@torch.no_grad()
def batch_arms(pipeline, resources, batch, steps: int, sampling, device) -> dict:
    generator = pipeline.token_generator
    levels = generator.cfg.num_codebooks
    true = true_codes(pipeline, resources, batch, steps, device)
    captions = [sample.captions[chosen_caption_index(sample, 0)] for sample in batch]
    seeds = [deterministic_generation_seed(sample.sample_id, 0) for sample in batch]
    text = pipeline.text_encoder(captions)
    uniforms = seeded_sampling_uniforms(seeds, true.size(1), levels, device)
    sampled = true_history_codes(generator, text, true, sampling, uniforms)
    codes = {"tokenizer_floor": true}
    for name, kept in true_levels(levels).items():
        codes[f"true_history/{name}"] = keep_true(sampled, true, kept)
        codes[f"free_running/{name}"] = free_running_codes(
            generator, text, true, sampling, uniforms, kept
        )
    lengths = [true.size(1)] * len(batch)
    return {
        name: [
            np.asarray(resources.denormalize(motion.cpu().numpy()))
            for motion in pipeline.decode_rows(indices, lengths)
        ]
        for name, indices in codes.items()
    }


def run_probe(app, args) -> dict[str, list[np.ndarray]]:
    evaluator = app.create_humanml3d_generation_evaluator()
    pipeline = app.models.load_text_to_motion_generator(
        args.twin,
        Path(f"runs/checkpoints/generator/a34_{args.twin}_check080.pt"),
        app.models.load_tokenizer(TOKENIZER),
        tokenizer_checkpoint=TOKENIZER,
    ).eval()
    samples, _ = evaluator.evaluation_samples(Split.VALIDATION, args.max_clips)
    sampling = SamplingConfig(temperature=1.0, top_p=1.0, cfg_scale=args.cfg)
    motions: dict[str, list[np.ndarray]] = {"real": [sample.reference for sample in samples]}
    for steps, group in token_length_batches(samples, 32):
        batch = [samples[index] for index in group]
        arms = batch_arms(pipeline, evaluator.resources, batch, steps, sampling, app.device)
        for name, clips in arms.items():
            motions.setdefault(name, []).extend(clips)
    return motions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--twin", choices=("mamba", "transformer"), required=True)
    parser.add_argument("--cfg", type=float, default=6.0)
    parser.add_argument("--max_clips", type=int, default=600)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    app = ApplicationBootstrap.from_config(args.config, seed=SEED)
    for name, clips in run_probe(app, args).items():
        quality = clip_quality(clips, app.config.data.fps)
        record = {
            "twin": args.twin,
            "cfg": args.cfg,
            "arm": name,
            "clips": len(clips),
            "jerk": round(quality[JERK], 4),
            "slide": round(quality[SLIDE], 4),
        }
        with args.out.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
    print(f"minutes {(time.perf_counter() - started) / 60:.1f}")


if __name__ == "__main__":
    main()
