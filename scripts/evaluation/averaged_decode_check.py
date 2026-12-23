# $env:PYTHONPATH="src"; .\.venv\Scripts\python.exe scripts/evaluation/averaged_decode_check.py --config configs/generator/studio_a34/smooth.yaml --twin mamba --out runs/outputs/A58/averaged_decode/mamba.json
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from text2motion.app.runtime.context import ApplicationBootstrap
from text2motion.evaluation.quality.rates import set_quality
from text2motion.evaluation.reports import calculate_run_metrics
from text2motion.generation.contracts import SamplingConfig
from text2motion.generation.decoder import StreamingMotionDecoder
from text2motion.generation.model.streaming.loop import stream_decodable
from text2motion.motion.contracts import Split

SEED = 2026
TOKENIZER = Path("runs/checkpoints/tokenizer/a34_rvq_check100.pt")
PROMPT = "a person walks forward and then turns around"


def validation_scores(evaluator, pipeline, sampling, max_clips: int) -> dict[str, float]:
    scored = evaluator.generate_evaluation_set(pipeline, Split.VALIDATION, max_clips, sampling, 32)
    reference = evaluator.compute_motion_embeddings(scored.reference)
    generated = evaluator.compute_motion_embeddings(scored.generated)
    captions = evaluator.caption_embeddings(scored)
    metrics = calculate_run_metrics(reference, generated, *captions, np.random.default_rng(SEED))
    quality = set_quality(scored, evaluator.resources.data_fps)
    return {
        "clips": len(scored.sample_ids),
        "fid": float(metrics["fid"]),
        "r_top1": float(metrics["r_top1"]),
        "jerk": quality["quality_20fps_mean_jerk_cm_per_frame3"],
    }


@torch.no_grad()
def stream_gap(pipeline, sampling, steps: int, device: str) -> dict[str, float]:
    network, model = pipeline.tokenizer.network, pipeline.token_generator
    text = pipeline.text_encoder([PROMPT])
    unit = torch.ones(263, device=device)
    decoder = StreamingMotionDecoder(network, pipeline.downsample, unit * 0, unit)
    torch.manual_seed(SEED)
    whole = network.decode_codes(
        torch.stack(list(stream_decodable(model, network, text, steps, sampling)), dim=1)
    )
    torch.manual_seed(SEED)
    live = torch.cat(list(decoder.stream(model, text, steps, sampling)), dim=1)
    return {"frames": live.size(1), "largest_gap": float((live - whole).abs().max())}


@torch.no_grad()
def milliseconds_per_step(pipeline, sampling, steps: int) -> float:
    text = pipeline.text_encoder([PROMPT])
    network, model = pipeline.tokenizer.network, pipeline.token_generator
    source = stream_decodable(model, network, text, steps, sampling)
    spans = []
    for _ in range(steps):
        started = time.perf_counter()
        next(source)
        torch.cuda.synchronize()
        spans.append(time.perf_counter() - started)
    return float(np.median(spans[10:]) * 1e3)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--twin", choices=("mamba", "transformer"), required=True)
    parser.add_argument("--max_clips", type=int, default=600)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--speed_only", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    app = ApplicationBootstrap.from_config(args.config, seed=SEED)
    pipeline = app.models.load_text_to_motion_generator(
        args.twin,
        Path(f"runs/checkpoints/generator/a34_{args.twin}_check080.pt"),
        app.models.load_tokenizer(TOKENIZER),
        tokenizer_checkpoint=TOKENIZER,
    ).eval()
    averaged = SamplingConfig(
        temperature=1.0,
        top_p=1.0,
        cfg_scale=6.0,
        drawn_codes=app.config.tokenizer.stream_drawn_codes,
    )
    record: dict = {"twin": args.twin, "drawn_codes": averaged.drawn_codes}
    if args.speed_only:
        plain = replace(averaged, drawn_codes=None)
        rounds = [(plain, averaged), (averaged, plain), (plain, averaged)]
        timed = [(s, milliseconds_per_step(pipeline, s, args.steps)) for r in rounds for s in r]
        record["plain_ms"] = [round(ms, 3) for s, ms in timed if s is plain]
        record["averaged_ms"] = [round(ms, 3) for s, ms in timed if s is averaged]
    else:
        record["stream"] = stream_gap(pipeline, averaged, args.steps, app.device)
        evaluator = app.create_humanml3d_generation_evaluator()
        record["validation"] = validation_scores(evaluator, pipeline, averaged, args.max_clips)
    args.out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
