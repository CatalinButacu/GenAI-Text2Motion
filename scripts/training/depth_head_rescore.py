# $env:PYTHONPATH="src;scripts/training"; .\.venv\Scripts\python.exe scripts/training/depth_head_rescore.py --config configs/generator/studio_a34/heading.yaml --twin transformer --head runs/outputs/A58/depth_pilot/transformer/depth.pt --out runs/outputs/A58/depth_pilot/transformer_depth_rescore.jsonl
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from depth_head_pilot import SEED, TOKENIZER, DepthHead, exposed_hidden, level_sampler, score

from text2motion.app.runtime.context import ApplicationBootstrap


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--twin", choices=("mamba", "transformer"), required=True)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--cfg", type=float, nargs="+", default=[4.0, 6.0])
    parser.add_argument("--max_clips", type=int, default=600)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    app = ApplicationBootstrap.from_config(args.config, seed=SEED)
    evaluator = app.create_humanml3d_generation_evaluator()
    pipeline = app.models.load_text_to_motion_generator(
        args.twin,
        Path(f"runs/checkpoints/generator/a34_{args.twin}_check080.pt"),
        app.models.load_tokenizer(TOKENIZER),
        tokenizer_checkpoint=TOKENIZER,
    )
    pipeline.eval()
    generator = pipeline.token_generator.requires_grad_(False)
    head = DepthHead(generator, sees_codes=not args.control).to(app.device)
    head.load_state_dict(torch.load(args.head, map_location=app.device, weights_only=True))
    sampler = level_sampler(head.next_logits, generator.cfg.num_codebooks)
    for cfg in args.cfg:
        with torch.no_grad(), exposed_hidden(generator, sampler):
            cell = score(evaluator, pipeline, cfg, args.max_clips, args.runs)
        record = {"twin": args.twin, "head": str(args.head), "control": args.control, **cell}
        with args.out.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
