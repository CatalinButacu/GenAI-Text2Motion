# $env:PYTHONPATH="src"; .\.venv\Scripts\python.exe scripts/training/depth_head_pilot.py --config configs/generator/studio_a34/heading.yaml --twin transformer --out runs/outputs/A58/depth_pilot/transformer
from __future__ import annotations

import argparse
import json
import math
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from text2motion.app.runtime.context import ApplicationBootstrap
from text2motion.evaluation.quality.rates import set_quality
from text2motion.evaluation.reports import calculate_run_metrics
from text2motion.generation.contracts import PositionEncoding, SamplingConfig
from text2motion.generation.model.sampling import sample_logits
from text2motion.generation.model.streaming import loop
from text2motion.generation.model.streaming.decoding import combine_guidance
from text2motion.generation.model.transformer import TransformerBackbone
from text2motion.generation.training.trainer import GeneratorTrainer
from text2motion.motion.contracts import Split

SEED = 2026
TOKENIZER = Path("runs/checkpoints/tokenizer/a34_rvq_check100.pt")
HEAD_LAYERS = 2


############################################################
#       DepthHead
############################################################
class DepthHead(nn.Module):
    def __init__(self, generator, sees_codes: bool) -> None:
        super().__init__()
        cfg = generator.cfg
        self.sees_codes = sees_codes
        self.levels = cfg.num_codebooks
        self.vocab = generator.heads[0].out_features
        self.backbone = TransformerBackbone(
            replace(
                cfg,
                n_layers=HEAD_LAYERS,
                position=PositionEncoding.LEARNED,
                max_seq_len=self.levels,
            )
        )
        self.embedding = nn.Embedding(self.levels * self.vocab, cfg.d_model)
        self.weight = nn.Parameter(
            torch.stack([h.weight.detach().clone() for h in generator.heads])
        )
        self.bias = nn.Parameter(torch.stack([h.bias.detach().clone() for h in generator.heads]))
        with torch.no_grad():
            self.embedding.weight.copy_(torch.cat([e.weight.detach() for e in generator.token_emb]))

    def hidden(self, h: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
        seq = h.unsqueeze(1).expand(-1, codes.size(1) + 1, -1)
        if self.sees_codes and codes.size(1):
            offsets = torch.arange(codes.size(1), device=codes.device) * self.vocab
            context = self.embedding(codes + offsets).cumsum(1)
            seq = seq + F.pad(context, (0, 0, 1, 0))
        return self.backbone(seq)

    def forward(self, h: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
        out = self.hidden(h, codes[:, :-1])
        return torch.einsum("nrd,rvd->nrv", out, self.weight) + self.bias

    def next_logits(self, h: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
        level = codes.size(1)
        return self.hidden(h, codes)[:, -1] @ self.weight[level].T + self.bias[level]


def per_level_ce(logits: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
    flat = F.cross_entropy(logits.reshape(-1, logits.size(-1)), codes.reshape(-1), reduction="none")
    return flat.view(codes.shape).mean(0)


@contextmanager
def exposed_hidden(generator, sampler):
    original = loop.sample_step
    generator.predict_token_logits = lambda h: h
    loop.sample_step = sampler
    try:
        yield
    finally:
        del generator.predict_token_logits
        loop.sample_step = original


def level_sampler(next_logits, levels: int, rest_temperature: float | None = None):
    def sample(model, h, sampling, uniforms, index):
        guided = sampling.cfg_scale != 1.0
        rows = h.size(0) // 2 if guided else h.size(0)
        codes = torch.empty(rows, 0, dtype=torch.long, device=h.device)
        for level in range(levels):
            seen = torch.cat([codes, codes]) if guided else codes
            logits = next_logits(h, seen)
            if guided:
                logits = combine_guidance(logits, sampling.cfg_scale)
            logits[..., model.end_id] = float("-inf")
            uniform = None if uniforms is None else uniforms[:, index, level : level + 1]
            cold = level > 0 and rest_temperature is not None
            temperature = rest_temperature if cold else sampling.temperature
            code = sample_logits(logits[:, None], temperature, sampling.top_p, uniform)
            codes = torch.cat([codes, code], dim=1)
        return codes

    return sample


@torch.no_grad()
def step_states(trainer, batch, device: str, noisy: bool):
    motion = batch.features.to(device)
    motion = motion[:, : motion.size(1) // trainer.downsample * trainer.downsample]
    lengths = batch.lengths.to(device).clamp(max=motion.size(1))
    target, token_lengths, inputs = trainer.batch.token_targets(motion, lengths, noisy)
    text = trainer.batch.encode(list(batch.captions))
    if noisy:
        text, _ = trainer.batch.drop_text(text)
    h = trainer.token_generator(inputs, text)
    valid = torch.arange(target.size(1), device=device)[None] < token_lengths[:, None]
    return h[valid], target[valid]


@torch.no_grad()
def validation_ce(trainer, logits_of, loader, device: str) -> list[float]:
    total, count = 0.0, 0
    for batch in loader:
        h, codes = step_states(trainer, batch, device, noisy=False)
        total = total + per_level_ce(logits_of(h, codes), codes) * len(codes)
        count += len(codes)
    return [round(v, 4) for v in (total / count).tolist()]


def train_head(trainer, head, loaders, epochs: int, device: str, report) -> None:
    train, validation = loaders
    optimizer = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=0.01)
    steps = epochs * len(train)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))),
    )
    for epoch in range(1, epochs + 1):
        started, running = time.perf_counter(), 0.0
        for batch in train:
            h, codes = step_states(trainer, batch, device, noisy=True)
            loss = per_level_ce(head(h, codes), codes).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            running += float(loss.detach())
        levels = validation_ce(trainer, head, validation, device)
        report(
            stage="train",
            epoch=epoch,
            train_ce=round(running / len(train), 4),
            val_ce=round(float(np.mean(levels)), 4),
            val_ce_levels=levels,
            minutes=round((time.perf_counter() - started) / 60, 2),
        )


def score(evaluator, pipeline, cfg_scale: float, max_clips: int, runs: int) -> dict:
    sampling = SamplingConfig(temperature=1.0, top_p=1.0, cfg_scale=cfg_scale)
    results, quality = [], {}
    for run in range(runs):
        samples = evaluator.generate_evaluation_set(
            pipeline, Split.VALIDATION, max_clips, sampling, 32, run=run
        )
        if run == 0:
            quality = set_quality(samples, evaluator.resources.data_fps)
        reference = evaluator.compute_motion_embeddings(samples.reference)
        generated = evaluator.compute_motion_embeddings(samples.generated)
        captions = evaluator.caption_embeddings(samples)
        rng = np.random.default_rng(SEED + run)
        results.append(calculate_run_metrics(reference, generated, *captions, rng))
    keys = ("fid", "r_top1", "r_top3", "mm_dist", "diversity")
    means = {key: round(float(np.mean([r[key] for r in results])), 4) for key in keys}
    return {"cfg": cfg_scale, "clips": len(samples.sample_ids), **means, "quality": quality}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--twin", choices=("mamba", "transformer"), required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--cfg", type=float, nargs="+", default=[4.0, 6.0])
    parser.add_argument("--max_clips", type=int, default=600)
    parser.add_argument("--max_batches", type=int, default=0)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    return args


def main() -> None:
    args = parse_args()
    app = ApplicationBootstrap.from_config(args.config, seed=SEED)
    evaluator = app.create_humanml3d_generation_evaluator()
    tokenizer = app.models.load_tokenizer(TOKENIZER)
    checkpoint = Path(f"runs/checkpoints/generator/a34_{args.twin}_check080.pt")
    pipeline = app.models.load_text_to_motion_generator(
        args.twin, checkpoint, tokenizer, tokenizer_checkpoint=TOKENIZER
    )
    generator = pipeline.token_generator.requires_grad_(False)
    repository = app.create_motion_repository()
    train = repository.captioned_batch_loader(Split.TRAIN, 64)
    validation = repository.captioned_batch_loader(Split.VALIDATION, 32, shuffle=False)
    if args.max_batches:
        train = [batch for batch, _ in zip(train, range(args.max_batches), strict=False)]
        validation = [batch for batch, _ in zip(validation, range(2), strict=False)]

    def report(**record) -> None:
        with (args.out / "results.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"twin": args.twin, **record}) + "\n")
        print(json.dumps(record), flush=True)

    generator.requires_grad_(True)
    trainer = GeneratorTrainer(
        generator,
        tokenizer.network,
        app.config.train,
        downsample=app.config.tokenizer.downsample,
        text_encoder=pipeline.text_encoder,
        fps=app.config.data.fps,
    )
    generator.requires_grad_(False)
    pipeline.eval()
    heads = generator.heads
    levels = generator.cfg.num_codebooks

    def parallel(h, codes):
        return torch.stack([head(h) for head in heads], dim=1)

    def parallel_next(h, codes):
        return heads[codes.size(1)](h)

    def evaluate(name: str, sampler) -> None:
        for cfg in args.cfg:
            with exposed_hidden(generator, sampler):
                cell = score(evaluator, pipeline, cfg, args.max_clips, args.runs)
            report(stage="generate", arm=name, **cell)

    with exposed_hidden(generator, loop.sample_step):
        report(
            stage="ce",
            arm="baseline",
            val_ce_levels=validation_ce(trainer, parallel, validation, app.device),
        )
    evaluate("baseline", level_sampler(parallel_next, levels))
    evaluate("baseline_argmax_residuals", level_sampler(parallel_next, levels, 0.0))
    for name, sees_codes in (("control", False), ("depth", True)):
        torch.manual_seed(SEED)
        head = DepthHead(generator, sees_codes).to(app.device)
        report(stage="setup", arm=name, parameters=sum(p.numel() for p in head.parameters()))
        with exposed_hidden(generator, loop.sample_step):
            train_head(trainer, head, (train, validation), args.epochs, app.device, report)
        torch.save(head.state_dict(), args.out / f"{name}.pt")
        evaluate(name, level_sampler(head.next_logits, levels))


if __name__ == "__main__":
    main()
